// CUDA backend: the whole forward pass (embedding, 28 layers, final norm, logits, argmax) runs on the
// GPU. The model file and the KV cache live in GPU memory. Per token the CPU uploads the RoPE tables,
// launches the kernels and reads back one int (the next token id). Qwen3-VL-2B: Q4_0 layer matrices, Q8_0
// output matrix. The vision tower stays on the CPU; an image token arrives as ready-made features.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "cuda: %s (%s:%d)\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// Model dimensions (same as engine.c).
enum { D = 2048, NH = 16, NKV = 8, HD = 128, NL = 28, FF = 6144, VOCAB = 151936, ROPE_PAIRS = 64,
       Q_DIM = NH * HD, KV_DIM = NKV * HD, QKV_ROWS = Q_DIM + 2 * KV_DIM, N_DEEPSTACK = 3, VEC_THREADS = 1024 };
enum { WARPS = 8, MAX_SCORES = 12000 };  // attention keeps one head's scores in shared memory (48 KB)
#define RMS_EPS 1e-6f
#define ATTN_SCALE 0.0883883476f

// Byte offsets inside one layer, passed in from engine.c so the file layout is defined in one place.
struct GpuLayout {
    size_t layers, layer_stride, embed, final_norm;
    size_t in_norm, q_norm, k_norm, post_norm, qkv, o, gate, up, down;
};

static GpuLayout lay;
static size_t maxpos;
static uint8_t *d_model;
static float *d_K, *d_V;                              // [layer][pos][kvh][128]
static float *d_DS;                                   // [3][D] DeepStack features of the current image token
static float *d_X, *d_XN, *d_QKV, *d_ATT, *d_GATE, *d_UP, *d_ACT, *d_logits;
static float *d_cs, *d_sn;                            // RoPE cos/sin of the current position
static int *d_best;

// ---- kernels ----

__global__ void embed_k(const uint8_t *row, float *X) {  // one block of VEC_THREADS threads
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        X[i] = (float)((const int8_t *)row)[i] * __half2float(((const __half *)(row + D))[i / 32]);
}

__global__ void add_k(float *X, const float *A) {  // X += A over D floats, grid of D / 256 blocks
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    X[i] += A[i];
}

// RMSNorm over one vector of blockDim.x floats per block: dst = src / rms(src) * w.
__device__ float block_sum(float v, float *sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0.f;
    for (int w = 0; w < blockDim.x / 32; w++) s += sh[w];
    return s;
}

__global__ void rmsnorm_k(float *dst, const float *src, const float *w, int n) {  // one block of VEC_THREADS threads
    __shared__ float sh[32];
    float part = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) part += src[i] * src[i];
    float s = block_sum(part, sh);
    float inv = rsqrtf(s / n + RMS_EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = inv * src[i] * w[i];
}

// q/k head norm + RoPE, and store k and v into the KV cache. Blocks 0..15 = q heads, 16..23 = k heads,
// 24..31 = v heads (copied to the cache only). 128 threads each.
__global__ void qk_prep_k(float *QKV, const float *qn, const float *kn, const float *cs, const float *sn,
                          float *Kc, float *Vc, int pos) {
    __shared__ float sh[32], u[HD];
    int h = blockIdx.x, i = threadIdx.x;
    float *p = QKV + h * HD;
    if (h >= NH + NKV) { Vc[(size_t)pos * KV_DIM + (h - NH - NKV) * HD + i] = p[i]; return; }
    float s = block_sum(p[i] * p[i], sh);
    u[i] = rsqrtf(s / HD + RMS_EPS) * p[i] * (h < NH ? qn : kn)[i];
    __syncthreads();
    if (i < ROPE_PAIRS) {
        float a = u[i], b = u[i + ROPE_PAIRS];
        p[i] = a * cs[i] - b * sn[i];
        p[i + ROPE_PAIRS] = b * cs[i] + a * sn[i];
    }
    if (i >= ROPE_PAIRS) {
        int j = i - ROPE_PAIRS;
        float a = u[j], b = u[j + ROPE_PAIRS];
        p[i] = b * cs[j] + a * sn[j];
    }
    __syncthreads();
    if (h >= NH) Kc[(size_t)pos * KV_DIM + (h - NH) * HD + i] = p[i];
}

// out[row] = W[row] . x (+ out[row] if resid). One warp per row; each lane reads 16 int8 weights at a time.
// A Q8_0 row is K int8 weights followed by K/32 fp16 scales.
__global__ void mv_k(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const uint8_t *r = W + (size_t)row * (K + K / 16);
    const __half *sc = (const __half *)(r + K);
    float acc = 0.f;
    for (int c = lane; c < K / 16; c += 32) {
        int4 raw = *(const int4 *)(r + c * 16);
        const int8_t *q = (const int8_t *)&raw;
        const float4 *xv = (const float4 *)(x + c * 16);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        float t = q[0] * x0.x + q[1] * x0.y + q[2] * x0.z + q[3] * x0.w
                + q[4] * x1.x + q[5] * x1.y + q[6] * x1.z + q[7] * x1.w
                + q[8] * x2.x + q[9] * x2.y + q[10] * x2.z + q[11] * x2.w
                + q[12] * x3.x + q[13] * x3.y + q[14] * x3.z + q[15] * x3.w;
        acc += t * __half2float(sc[c / 2]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) out[row] = acc + (resid ? out[row] : 0.f);
}

// Q4_0 version of mv_k. A row is K/2 bytes of nibbles followed by K/32 fp16 scales. A 32-weight block is 16 bytes:
// byte j holds weight j (low nibble) and weight j+16 (high nibble); weight = (nibble - 8) * scale.
// One warp per row; each lane reads one 16-byte block at a time.
__global__ void mv4_k(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const uint8_t *r = W + (size_t)row * (K / 2 + K / 16);
    const __half *sc = (const __half *)(r + K / 2);
    float acc = 0.f;
    for (int c = lane; c < K / 32; c += 32) {
        uint4 raw = *(const uint4 *)(r + c * 16);
        const unsigned w4[4] = {raw.x, raw.y, raw.z, raw.w};
        const float4 *xl = (const float4 *)(x + c * 32), *xh = xl + 4;  // weights 0..15 and 16..31
        float t = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            float4 a = xl[w], b = xh[w];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 4; j++)
                t += (float)((int)((w4[w] >> (8 * j)) & 15) - 8) * av[j] + (float)((int)((w4[w] >> (8 * j + 4)) & 15) - 8) * bv[j];
        }
        acc += t * __half2float(sc[c]);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) out[row] = acc + (resid ? out[row] : 0.f);
}

// One block (128 threads) per query head. Scores in shared memory, then softmax, then weighted V sum.
__global__ void attn_k(const float *QKV, const float *Kc, const float *Vc, float *ATT, int n) {
    extern __shared__ float sc[];
    __shared__ float sh[32];
    int h = blockIdx.x, kvh = h / (NH / NKV), tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const float *q = QKV + h * HD;
    float4 qv = ((const float4 *)q)[lane];
    float mx = -INFINITY;
    for (int t = warp; t < n; t += 4) {                  // each warp scores a strided subset of positions
        float4 kv = ((const float4 *)(Kc + (size_t)t * KV_DIM + kvh * HD))[lane];
        float s = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        s = __shfl_sync(0xffffffff, s, 0) * ATTN_SCALE;
        if (lane == 0) sc[t] = s;
        mx = fmaxf(mx, s);
    }
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    __syncthreads();
    float sum = 0.f;
    for (int t = tid; t < n; t += 128) { float e = __expf(sc[t] - mx); sc[t] = e; sum += e; }
    float total = block_sum(sum, sh);
    __syncthreads();
    float a = 0.f;                                       // thread d owns output dimension d
    for (int t = 0; t < n; t++) a += sc[t] * Vc[(size_t)t * KV_DIM + kvh * HD + tid];
    ATT[h * HD + tid] = a / total;
}

__global__ void swiglu_k(float *ACT, const float *G, const float *U) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ACT[i] = G[i] / (__expf(-G[i]) + 1.f) * U[i];
}

// Argmax over the logits; the lowest index wins ties (same as the CPU loop). One block of 1024 threads.
__global__ void argmax_k(const float *L, int *best) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    int t = threadIdx.x;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = t; i < VOCAB; i += 1024) if (L[i] > bv) { bv = L[i]; bi = i; }
    sv[t] = bv; si[t] = bi;
    for (int s = 512; s; s >>= 1) {
        __syncthreads();
        if (t < s && (sv[t + s] > sv[t] || (sv[t + s] == sv[t] && si[t + s] < si[t]))) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
    }
    if (t == 0) *best = si[0];
}

// ---- host side ----

static void mv(size_t woff, int K, int rows, float *out, const float *x, int resid) {  // Q8_0 matrix
    mv_k<<<(rows + WARPS - 1) / WARPS, WARPS * 32>>>(d_model + woff, K, rows, out, x, resid);
}
static void mv4(size_t woff, int K, int rows, float *out, const float *x, int resid) {  // Q4_0 matrix
    mv4_k<<<(rows + WARPS - 1) / WARPS, WARPS * 32>>>(d_model + woff, K, rows, out, x, resid);
}

extern "C" void gpu_init(const uint8_t *model, size_t size, const GpuLayout *l, size_t maxpos_) {
    lay = *l;
    maxpos = maxpos_;
    if (maxpos > MAX_SCORES) { fprintf(stderr, "gpu: at most %d positions supported\n", MAX_SCORES); exit(1); }
    CK(cudaMalloc(&d_model, size));
    CK(cudaMemcpy(d_model, model, size, cudaMemcpyHostToDevice));
    size_t kv = (size_t)NL * maxpos * KV_DIM * sizeof(float);
    CK(cudaMalloc(&d_K, kv)); CK(cudaMalloc(&d_V, kv));
    CK(cudaMalloc(&d_X, D * 4)); CK(cudaMalloc(&d_XN, D * 4)); CK(cudaMalloc(&d_QKV, QKV_ROWS * 4));
    CK(cudaMalloc(&d_ATT, Q_DIM * 4)); CK(cudaMalloc(&d_GATE, FF * 4)); CK(cudaMalloc(&d_UP, FF * 4));
    CK(cudaMalloc(&d_ACT, FF * 4)); CK(cudaMalloc(&d_logits, VOCAB * 4));
    CK(cudaMalloc(&d_DS, N_DEEPSTACK * D * 4));
    CK(cudaMalloc(&d_cs, ROPE_PAIRS * 4)); CK(cudaMalloc(&d_sn, ROPE_PAIRS * 4)); CK(cudaMalloc(&d_best, 4));
}

// Run one token into KV slot `pos`. cs/sn: RoPE tables for its mrope position. img: NULL for a text token, else
// [1 + N_DEEPSTACK][D] floats (embedding, then DeepStack features). Returns the argmax token id, or -1 if !want_logits.
extern "C" int gpu_forward(int tok, int pos, int want_logits, const float *cs, const float *sn, const float *img) {
    CK(cudaMemcpy(d_cs, cs, ROPE_PAIRS * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sn, sn, ROPE_PAIRS * 4, cudaMemcpyHostToDevice));
    if (img) {
        CK(cudaMemcpy(d_X, img, D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_DS, img + D, N_DEEPSTACK * D * 4, cudaMemcpyHostToDevice));
    } else {
        embed_k<<<1, VEC_THREADS>>>(d_model + lay.embed + (size_t)tok * (D + D / 16), d_X);
    }
    for (int l = 0; l < NL; l++) {
        size_t L = lay.layers + (size_t)l * lay.layer_stride;
        float *Kc = d_K + (size_t)l * maxpos * KV_DIM, *Vc = d_V + (size_t)l * maxpos * KV_DIM;
        rmsnorm_k<<<1, VEC_THREADS>>>(d_XN, d_X, (const float *)(d_model + L + lay.in_norm), D);
        mv4(L + lay.qkv, D, QKV_ROWS, d_QKV, d_XN, 0);
        qk_prep_k<<<NH + 2 * NKV, HD>>>(d_QKV, (const float *)(d_model + L + lay.q_norm),
                                        (const float *)(d_model + L + lay.k_norm), d_cs, d_sn, Kc, Vc, pos);
        attn_k<<<NH, 128, (pos + 1) * sizeof(float)>>>(d_QKV, Kc, Vc, d_ATT, pos + 1);
        mv4(L + lay.o, Q_DIM, D, d_X, d_ATT, 1);
        rmsnorm_k<<<1, VEC_THREADS>>>(d_XN, d_X, (const float *)(d_model + L + lay.post_norm), D);
        mv4(L + lay.gate, D, FF, d_GATE, d_XN, 0);
        mv4(L + lay.up, D, FF, d_UP, d_XN, 0);
        swiglu_k<<<FF / 256, 256>>>(d_ACT, d_GATE, d_UP);
        mv4(L + lay.down, FF, D, d_X, d_ACT, 1);
        if (img && l < N_DEEPSTACK) add_k<<<D / 256, 256>>>(d_X, d_DS + (size_t)l * D);  // DeepStack
    }
    if (!want_logits) return -1;
    rmsnorm_k<<<1, VEC_THREADS>>>(d_XN, d_X, (const float *)(d_model + lay.final_norm), D);
    mv(lay.embed, D, VOCAB, d_logits, d_XN, 0);
    argmax_k<<<1, 1024>>>(d_logits, d_best);
    int best;
    CK(cudaMemcpy(&best, d_best, 4, cudaMemcpyDeviceToHost));
    CK(cudaGetLastError());
    return best;
}
