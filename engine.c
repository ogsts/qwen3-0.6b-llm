// Qwen3-0.6B Q8_0 inference engine, recovered from build/opus/engine (sha256 c70deed1...238b).
//
// Provenance of each part:
//   - REA/Hopper pseudocode (evidence ev_f2793ae7..., 21 procedures):
//       START (0x400400) CLI + load + prefill/decode loop + stderr report
//       TOKENIZE (0x400900), EMBED (0x400f00), ROPE (0x400fc0), RMSNORM (0x401020),
//       FREQINIT (0x400e60), ROPET (0x400ea0), FWD (0x401990), output helpers
//   - objdump of code Hopper did not define as procedures (reached via `mov eax, imm; call rax`):
//       PART 0x400da0, EXP8 0x4010c0, MV 0x401180, J_MV 0x401410, J_LOGITS 0x401480,
//       J_GU 0x401540, J_ATT 0x401640
//   - Layer/tokenizer layout from FORMAT_SPEC.md (offsets cross-checked against FWD constants).
//
// Differences from the original:
//   - threads: OpenMP (spin-wait, OMP_PROC_BIND=spread) instead of raw clone() + spin barrier +
//     hard-coded per-CCX sched_setaffinity (tid mod 16) tuned for an EPYC 7642
//   - weights: anonymous MADV_HUGEPAGE buffer filled by pread, same as the original
//   - matvec: AVX2 intrinsics, 4 rows per group, prefetch 8 rows ahead (like the original)
//   - the KV cache is sized per run instead of the fixed 1024 positions
//   - tokens are flushed to stdout as they are generated (the original prints at the end)
// Arithmetic order follows the original kernels (see comments) and uses no FMA
// contraction beyond the explicit fmaf/_mm256_fmadd_ps calls; the golden token ids match exactly.
//
// Build: gcc -O3 -march=native -ffp-contract=off -fopenmp -o engine engine.c -lm

#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

// ---- Qwen3-0.6B shape (header of the .asmbin v2 file, see FORMAT_SPEC.md) ----
enum {
    D = 1024,       // hidden size
    NH = 16,        // query heads
    NKV = 8,        // key/value heads (GQA)
    HD = 128,       // head dim
    NL = 28,        // layers
    FF = 3072,      // MLP intermediate size
    VOCAB = 151936,
    GQA_GROUP = NH / NKV,      // query heads sharing one KV head (2)
    ROPE_PAIRS = HD / 2,       // split-half RoPE rotates (i, i+64): 64 frequencies
    Q_DIM = NH * HD,           // 2048: width of q, and K of o_proj
    KV_DIM = NKV * HD,         // 1024: floats of k (or v) per position
    KV_POS_BYTES = KV_DIM * 4, // 4096: bytes of k (or v) stored per position per layer
    QKV_ROWS = Q_DIM + 2 * KV_DIM,  // q,k,v are contiguous in the file: one 4096-row matvec
};

// ---- Q8_0 per-row layout: K int8 weights, then K/32 fp16 scales ----
enum { Q8_BLOCK = 32, Q8_SCALE_BYTES = 2, AVX_LANES = 8, ROWS_PER_GROUP = 4 };
#define Q8_ROW_BYTES(K) ((K) + (K) / Q8_BLOCK * Q8_SCALE_BYTES)  // 1024 -> 1088, 2048 -> 2176, 3072 -> 3264
enum {
    ROW_D = Q8_ROW_BYTES(D),
    ROW_Q = Q8_ROW_BYTES(Q_DIM),
    ROW_FF = Q8_ROW_BYTES(FF),
    MAX_BLOCKS = FF / Q8_BLOCK,  // widest row (down_proj): 96 scale blocks
    PREFETCH_ROWS_AHEAD = 8,     // matvec prefetches this many rows past the current group
};

// ---- Byte offsets inside one layer (FORMAT_SPEC.md section 4). Norms first, then 7 Q8_0 matrices. ----
enum {
    OFF_IN_NORM = 0,
    OFF_Q_NORM = OFF_IN_NORM + D * 4,    // 0x1000
    OFF_K_NORM = OFF_Q_NORM + HD * 4,    // 0x1200
    OFF_POST_NORM = OFF_K_NORM + HD * 4, // 0x1400
    OFF_QKV = OFF_POST_NORM + D * 4,     // 0x2400, 64-byte aligned
    OFF_O = OFF_QKV + QKV_ROWS * ROW_D,  // 0x442400
    OFF_GATE = OFF_O + D * ROW_Q,        // 0x662400
    OFF_UP = OFF_GATE + FF * ROW_D,      // 0x992400
    OFF_DOWN = OFF_UP + FF * ROW_D,      // 0xcc2400
};

// ---- .asmbin file header: five u64 fields starting at byte 0x40 ----
enum { HDR_U64_AT = 0x40 };
enum { H_OFF_TOKENIZER, H_OFF_EMBED, H_OFF_LAYERS, H_LAYER_STRIDE, H_OFF_FINAL_NORM };
// Tokenizer section header: u64 offsets (relative to the section) of each table.
enum { TK_BYTE_TO_TOK = 0x00, TK_TOK_OFFSETS = 0x08, TK_TOK_BYTES = 0x10, TK_MERGE_HT = 0x18 };
// BPE merge hash table: open addressing, 16-byte entries {u64 key, u32 merged_id, u32 rank}.
enum { HT_BITS = 19, HT_ENTRY_BYTES = 16, HT_OFF_MERGED = 8, HT_OFF_RANK = 12 };
#define HT_MASK ((1u << HT_BITS) - 1)
#define HT_EMPTY_RANK 0xffffffffu
#define HT_FIB_MULT 0x9E3779B97F4A7C15ULL  // Fibonacci hashing multiplier
#define HT_SHIFT (64 - HT_BITS)             // 45

// ---- Qwen3 special token ids and the chat template ----
enum {
    TOK_IM_START = 151644,
    TOK_IM_END = 151645,    // end of turn: stop generating
    TOK_ENDOFTEXT = 151643, // also stops generation
    TOK_THINK_OPEN = 151667,
    TOK_THINK_CLOSE = 151668,
    TOK_USER = 872,
    TOK_ASSISTANT = 77091,
    TOK_NL = 198,           // "\n"
    TOK_NLNL = 271,         // "\n\n"
};

// The derived values must equal the numbers the original binary hard-codes.
_Static_assert(ROW_D == 1088 && ROW_Q == 2176 && ROW_FF == 3264, "Q8_0 row strides");
_Static_assert(QKV_ROWS == 4096 && Q_DIM == 2048 && KV_DIM == 1024 && KV_POS_BYTES == 4096, "fused QKV shape");
_Static_assert(OFF_Q_NORM == 0x1000 && OFF_K_NORM == 0x1200 && OFF_POST_NORM == 0x1400, "norm offsets");
_Static_assert(OFF_QKV == 0x2400 && OFF_O == 0x442400 && OFF_GATE == 0x662400, "matrix offsets (1)");
_Static_assert(OFF_UP == 0x992400 && OFF_DOWN == 0xcc2400, "matrix offsets (2)");
_Static_assert(HT_MASK == 0x7ffff && HT_SHIFT == 45 && ROPE_PAIRS == 64 && GQA_GROUP == 2, "hash / rope / gqa");

// ---- Numeric constants (all float32 bit-exact with the original's constant pool) ----
#define RMS_EPS 1e-6f
#define ATTN_SCALE 0.0883883476f  // 1/sqrt(HD), constant at 0x400244
// RoPE: inv_freq[i] = rope_theta^(-i/64) = 2^(-i * c) with rope_theta = 1e6, so c = log2(1e6)/64.
// Kept as the original's f64 literal (at 0x400278) to stay bit-identical.
#define ROPE_LOG2_THETA_PER_PAIR 0x1.3ee7b471b3a95p-2
// expf (Cephes): clamp, n = round(x*log2e), r = x - n*ln2 (split hi/lo), degree-5 polynomial, scale by 2^n.
#define EXP_HI 88.0f
#define EXP_LO (-87.0f)
#define EXP_LOG2E 1.44269502f       // 0x3fb8aa3b
#define EXP_LN2_HI 0.693359375f     // 0x3f318000
#define EXP_LN2_LO (-2.12194440e-4f)  // 0xb95e8083
#define EXP_P0 1.9875691500e-4f
#define EXP_P1 1.3981999507e-3f
#define EXP_P2 8.3334519073e-3f
#define EXP_P3 4.1665795894e-2f
#define EXP_P4 1.6666665459e-1f
#define EXP_P5 5.0000001201e-1f
enum { F32_EXP_BIAS = 127, F32_MANT_BITS = 23 };

// ---- Runtime knobs ----
enum {
    DEFAULT_N_GEN = 64,
    DEFAULT_THREADS = 1,
    HUGEPAGE_BYTES = 2 << 20,
    PREAD_CHUNK = 1 << 24,
    OUT_INIT_BYTES = 1 << 20,
};
#define SPIN_COUNT "100000000"  // libgomp spin iterations before a waiting thread sleeps

typedef struct {
    const uint8_t *base;
    const uint8_t *layers;
    uint64_t layer_stride;
    const uint8_t *embed;
    const float *final_norm;
    const uint32_t *byte_to_tok, *tok_off;
    const uint8_t *tok_bytes;
    const uint8_t *ht;  // 16-byte entries
} Model;

static Model M;
static int g_think = 0;

// ---- EXP8 (0x4010c0): Cephes expf, per lane, with the constants at 0x400080..0x400200 ----
static float exp8(float x) {
    x = fminf(x, EXP_HI);
    x = fmaxf(x, EXP_LO);
    float n = nearbyintf(x * EXP_LOG2E);  // vroundps mode 0: round to nearest even
    x = fmaf(-n, EXP_LN2_HI, x);
    x = fmaf(-n, EXP_LN2_LO, x);
    float p = EXP_P0;
    p = fmaf(p, x, EXP_P1);
    p = fmaf(p, x, EXP_P2);
    p = fmaf(p, x, EXP_P3);
    p = fmaf(p, x, EXP_P4);
    p = fmaf(p, x, EXP_P5);
    p = fmaf(p, x * x, x);
    p += 1.0f;
    int32_t e = ((int32_t)lrintf(n) + F32_EXP_BIAS) << F32_MANT_BITS;  // 2^n as float bits
    float s;
    memcpy(&s, &e, 4);
    return p * s;
}

// ---- RMSNORM (0x401020): 8 lane FMA accumulation of x^2, then lane-reduce ----
static void rmsnorm(float *dst, const float *src, const float *w, int n) {
    float acc[AVX_LANES] = {0};
    for (int i = 0; i < n; i += AVX_LANES)
        for (int j = 0; j < AVX_LANES; j++) acc[j] = fmaf(src[i + j], src[i + j], acc[j]);
    float v[AVX_LANES / 2];
    for (int j = 0; j < AVX_LANES / 2; j++) v[j] = acc[j] + acc[j + AVX_LANES / 2];
    float s = (v[0] + v[2]) + (v[1] + v[3]);
    float inv = 1.0f / sqrtf(s / (float)n + RMS_EPS);
    for (int i = 0; i < n; i++) dst[i] = (inv * src[i]) * w[i];
}

static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// ---- MV (0x401180): Q8_0 x f32 matvec, 4 rows per group, same arithmetic order as the original.
// Per 32-wide block and lane j: t = q[j]*x[j]; t = fma(q[8+j],x[8+j],t); ... (3 fmas); acc[j] = fma(t, scale_b, acc[j]).
// Rows reduce as ((e0+e1)+(e2+e3)) + ((e4+e5)+(e6+e7)) via 3x hadd + extract, then optional residual add.
static inline __m256 blk(const int8_t *q, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q))));
    __m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + AVX_LANES))));
    __m256 t = _mm256_fmadd_ps(b, x1, _mm256_mul_ps(a, x0));
    a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 2 * AVX_LANES))));
    b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 3 * AVX_LANES))));
    t = _mm256_fmadd_ps(a, x2, t);
    return _mm256_fmadd_ps(b, x3, t);
}

static void mv_group(const uint8_t *W, size_t stride, int K, float *out, const float *x, int resid) {
    const uint8_t *r0 = W, *r1 = W + stride, *r2 = W + 2 * stride, *r3 = W + 3 * stride;
    const uint8_t *pf = W + PREFETCH_ROWS_AHEAD * stride;
    int nb = K / Q8_BLOCK;
    float sc[ROWS_PER_GROUP][MAX_BLOCKS] __attribute__((aligned(32)));
    for (int b = 0; b < nb; b += AVX_LANES) {
        _mm256_store_ps(sc[0] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r0 + K + b * Q8_SCALE_BYTES))));
        _mm256_store_ps(sc[1] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r1 + K + b * Q8_SCALE_BYTES))));
        _mm256_store_ps(sc[2] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r2 + K + b * Q8_SCALE_BYTES))));
        _mm256_store_ps(sc[3] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r3 + K + b * Q8_SCALE_BYTES))));
    }
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int b = 0; b < nb; b++) {
        size_t o = (size_t)b * Q8_BLOCK;
        // Two cache lines, 4x the block offset: copied from the original's prefetch addressing.
        _mm_prefetch((const char *)(pf + o * 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(pf + o * 4 + 64), _MM_HINT_T0);
        __m256 x0 = _mm256_loadu_ps(x + o), x1 = _mm256_loadu_ps(x + o + AVX_LANES);
        __m256 x2 = _mm256_loadu_ps(x + o + 2 * AVX_LANES), x3 = _mm256_loadu_ps(x + o + 3 * AVX_LANES);
        a0 = _mm256_fmadd_ps(blk((const int8_t *)r0 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[0] + b), a0);
        a1 = _mm256_fmadd_ps(blk((const int8_t *)r1 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[1] + b), a1);
        a2 = _mm256_fmadd_ps(blk((const int8_t *)r2 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[2] + b), a2);
        a3 = _mm256_fmadd_ps(blk((const int8_t *)r3 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[3] + b), a3);
    }
    __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    if (resid) v = _mm_add_ps(v, _mm_loadu_ps(out));
    _mm_storeu_ps(out, v);
}

// out[r] = W[r]·x (+ out[r] when resid)
static void matvec(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    size_t stride = Q8_ROW_BYTES(K);
    int groups = rows / ROWS_PER_GROUP;
#pragma omp parallel for schedule(static)
    for (int g = 0; g < groups; g++)
        mv_group(W + (size_t)g * ROWS_PER_GROUP * stride, stride, K, out + g * ROWS_PER_GROUP, x, resid);
}

// ---- RoPE tables (0x400e60 FREQINIT, 0x400ea0 ROPET) ----
static float g_freq[ROPE_PAIRS];
static void rope_init(void) {
    for (int i = 0; i < ROPE_PAIRS; i++) g_freq[i] = (float)exp2l(-(long double)i * ROPE_LOG2_THETA_PER_PAIR);
}
static void rope_head(float *u, const float *cs, const float *sn) {  // ROPE 0x400fc0
    for (int i = 0; i < ROPE_PAIRS; i++) {
        float a = u[i], b = u[i + ROPE_PAIRS];
        float na = a * cs[i] - b * sn[i];
        float nb = b * cs[i] + a * sn[i];
        u[i] = na;
        u[i + ROPE_PAIRS] = nb;
    }
}

// ---- Buffers ----
static float *Kc, *Vc;  // [layer][pos][kvh][128]
static size_t maxpos;
static float X[D], XN[D], QKV[QKV_ROWS], ATT[Q_DIM], GATE[FF], UP[FF], ACT[FF];
static float *LOGITS;

static void embed_row(int tok) {  // EMBED 0x400f00
    const uint8_t *row = M.embed + (size_t)tok * ROW_D;
    const uint16_t *sc = (const uint16_t *)(row + D);
    for (int b = 0; b < D / Q8_BLOCK; b++) {
        float s = h2f(sc[b]);
        for (int j = 0; j < Q8_BLOCK; j++) X[b * Q8_BLOCK + j] = (float)(int8_t)row[b * Q8_BLOCK + j] * s;
    }
}

// ---- J_ATT (0x401640): GQA attention for one layer, one head per iteration ----
static void attention(int layer, int pos) {
    int n = pos + 1;
    float *K = Kc + (size_t)layer * maxpos * KV_DIM;
    float *V = Vc + (size_t)layer * maxpos * KV_DIM;
    float *q = QKV;  // q heads come first in the fused QKV output
#pragma omp parallel
    {
        float *sc = malloc((size_t)n * sizeof(float));
#pragma omp for schedule(static)
        for (int h = 0; h < NH; h++) {
            const float *qh = q + h * HD;
            int kvh = h / GQA_GROUP;
            float mx = -INFINITY;
            for (int t = 0; t < n; t++) {
                const float *kt = K + (size_t)t * KV_DIM + kvh * HD;
                float a0[AVX_LANES], a1[AVX_LANES];  // ymm0 / ymm1: chunks alternate; the first two use mul, not fma
                for (int j = 0; j < AVX_LANES; j++) {
                    a0[j] = qh[j] * kt[j];
                    a1[j] = qh[AVX_LANES + j] * kt[AVX_LANES + j];
                }
                for (int c = 2; c < HD / AVX_LANES; c++) {
                    float *a = (c & 1) ? a1 : a0;
                    for (int j = 0; j < AVX_LANES; j++) a[j] = fmaf(qh[c * AVX_LANES + j], kt[c * AVX_LANES + j], a[j]);
                }
                float v[AVX_LANES];
                for (int j = 0; j < AVX_LANES; j++) v[j] = a0[j] + a1[j];
                float w[AVX_LANES / 2];
                for (int j = 0; j < AVX_LANES / 2; j++) w[j] = v[j] + v[j + AVX_LANES / 2];
                float s = (w[0] + w[2]) + (w[1] + w[3]);
                s *= ATTN_SCALE;
                sc[t] = s;
                mx = fmaxf(mx, s);
            }
            float sum = 0.0f;
            for (int t = 0; t < n; t++) {
                sc[t] = exp8(sc[t] - mx);
                sum += sc[t];
            }
            for (int t = 0; t < n; t++) sc[t] = sc[t] / sum;
            float *o = ATT + h * HD;
            for (int d = 0; d < HD; d++) {
                float a = 0.0f;
                for (int t = 0; t < n; t++) a = fmaf(sc[t], V[(size_t)t * KV_DIM + kvh * HD + d], a);
                o[d] = a;
            }
        }
        free(sc);
    }
}

// ---- FWD (0x401990): one transformer step; returns argmax token if want_logits ----
static int forward(int tok, int pos, int want_logits) {
    float cs[ROPE_PAIRS], sn[ROPE_PAIRS];
    for (int i = 0; i < ROPE_PAIRS; i++) {  // ROPET: angle in f32, sincos in x87
        float ang = (float)pos * g_freq[i];
        cs[i] = (float)cosl((long double)ang);
        sn[i] = (float)sinl((long double)ang);
    }
    embed_row(tok);
    for (int l = 0; l < NL; l++) {
        const uint8_t *L = M.layers + (size_t)l * M.layer_stride;
        const float *in_norm = (const float *)(L + OFF_IN_NORM);
        const float *q_norm = (const float *)(L + OFF_Q_NORM);
        const float *k_norm = (const float *)(L + OFF_K_NORM);
        const float *post_norm = (const float *)(L + OFF_POST_NORM);
        const uint8_t *qkv_w = L + OFF_QKV;  // q,k,v contiguous: QKV_ROWS rows
        const uint8_t *o_w = L + OFF_O;
        const uint8_t *gate_w = L + OFF_GATE;
        const uint8_t *up_w = L + OFF_UP;
        const uint8_t *down_w = L + OFF_DOWN;

        rmsnorm(XN, X, in_norm, D);
        matvec(qkv_w, D, QKV_ROWS, QKV, XN, 0);
        for (int h = 0; h < NH; h++) {
            rmsnorm(QKV + h * HD, QKV + h * HD, q_norm, HD);
            rope_head(QKV + h * HD, cs, sn);
        }
        float *kk = QKV + Q_DIM, *vv = QKV + Q_DIM + KV_DIM;
        for (int h = 0; h < NKV; h++) {
            rmsnorm(kk + h * HD, kk + h * HD, k_norm, HD);
            rope_head(kk + h * HD, cs, sn);
        }
        memcpy(Kc + ((size_t)l * maxpos + pos) * KV_DIM, kk, KV_POS_BYTES);
        memcpy(Vc + ((size_t)l * maxpos + pos) * KV_DIM, vv, KV_POS_BYTES);
        attention(l, pos);
        matvec(o_w, Q_DIM, D, X, ATT, 1);

        rmsnorm(XN, X, post_norm, D);
        matvec(gate_w, D, FF, GATE, XN, 0);
        matvec(up_w, D, FF, UP, XN, 0);
        for (int i = 0; i < FF; i++) {  // J_GU: g / (1 + exp(-g)) * up
            float g = GATE[i];
            ACT[i] = (g / (exp8(-g) + 1.0f)) * UP[i];
        }
        matvec(down_w, FF, D, X, ACT, 1);
    }
    if (!want_logits) return -1;
    rmsnorm(XN, X, M.final_norm, D);
    matvec(M.embed, D, VOCAB, LOGITS, XN, 0);
    int best = 0;  // J_LOGITS: strict >, so the lowest index wins ties
    for (int i = 1; i < VOCAB; i++)
        if (LOGITS[i] > LOGITS[best]) best = i;
    return best;
}

// ---- TOKENIZE (0x400900) ----
static int tokenize(const char *prompt, int32_t *out) {
    int n = 0;
    out[n++] = TOK_IM_START;
    out[n++] = TOK_USER;
    out[n++] = TOK_NL;
    int32_t *t = out + n;
    int len = 0;
    for (const unsigned char *p = (const unsigned char *)prompt; *p; p++) t[len++] = M.byte_to_tok[*p];
    for (; len >= 2;) {
        uint32_t best_rank = HT_EMPTY_RANK, best_id = 0;
        int best_i = -1;
        for (int i = 0; i < len - 1; i++) {
            uint64_t key = ((uint64_t)(uint32_t)t[i] << 32) | (uint32_t)t[i + 1];
            uint64_t slot = (key * HT_FIB_MULT) >> HT_SHIFT;
            for (;;) {
                const uint8_t *e = M.ht + slot * HT_ENTRY_BYTES;
                uint32_t rank = *(const uint32_t *)(e + HT_OFF_RANK);
                if (rank == HT_EMPTY_RANK) break;
                if (*(const uint64_t *)e == key) {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_i = i;
                        best_id = *(const uint32_t *)(e + HT_OFF_MERGED);
                    }
                    break;
                }
                slot = (slot + 1) & HT_MASK;
            }
        }
        if (best_i < 0) break;
        t[best_i] = (int32_t)best_id;
        for (int i = best_i + 1; i < len - 1; i++) t[i] = t[i + 1];
        len--;
    }
    n += len;
    out[n++] = TOK_IM_END;
    out[n++] = TOK_NL;
    out[n++] = TOK_IM_START;
    out[n++] = TOK_ASSISTANT;
    out[n++] = TOK_NL;
    if (!g_think) {  // empty think block: <think>\n\n</think>\n\n
        out[n++] = TOK_THINK_OPEN;
        out[n++] = TOK_NLNL;
        out[n++] = TOK_THINK_CLOSE;
        out[n++] = TOK_NLNL;
    }
    return n;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void print_ids(const char *label, const int32_t *a, int n) {
    fprintf(stderr, "%s ", label);
    for (int i = 0; i < n; i++) fprintf(stderr, "%s%d", i ? "," : "", a[i]);
    fputc('\n', stderr);
}

int main(int argc, char **argv) {
    const char *model = NULL, *prompt = "";
    int n_gen = DEFAULT_N_GEN, threads = DEFAULT_THREADS, print_tokens = 0;
    for (int i = 1; i < argc; i++) {  // START: CLI parse (-m -p -n -t --print-tokens --think)
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--print-tokens")) print_tokens = 1;
        else if (!strcmp(argv[i], "--think")) g_think = 1;
    }
    if (!model) {
        fprintf(stderr, "usage: %s -m model.asmbin -p prompt [-n N] [-t T] [--print-tokens] [--think]\n", argv[0]);
        return 2;
    }
    if (!getenv("GOMP_SPINCOUNT")) {  // libgomp reads these at load time: re-exec with spin-wait barriers
        setenv("GOMP_SPINCOUNT", SPIN_COUNT, 1);
        setenv("OMP_WAIT_POLICY", "active", 1);
        setenv("OMP_PROC_BIND", "spread", 1);
        execv("/proc/self/exe", argv);
    }
    omp_set_num_threads(threads);
    int fd = open(model, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror("model"); return 1; }
    // Like the original: anonymous MADV_HUGEPAGE buffer filled with pread, not a file mmap.
    size_t sz = (size_t)st.st_size, cap = (sz + HUGEPAGE_BYTES - 1) & ~((size_t)HUGEPAGE_BYTES - 1);
    uint8_t *buf = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(buf, cap, MADV_HUGEPAGE);
    for (size_t off = 0; off < sz;) {
        ssize_t r = pread(fd, buf + off, sz - off < PREAD_CHUNK ? sz - off : PREAD_CHUNK, off);
        if (r <= 0) { perror("pread"); return 1; }
        off += (size_t)r;
    }
    M.base = buf;
    const uint64_t *hdr = (const uint64_t *)(M.base + HDR_U64_AT);
    const uint8_t *tk = M.base + hdr[H_OFF_TOKENIZER];
    M.embed = M.base + hdr[H_OFF_EMBED];
    M.layers = M.base + hdr[H_OFF_LAYERS];
    M.layer_stride = hdr[H_LAYER_STRIDE];
    M.final_norm = (const float *)(M.base + hdr[H_OFF_FINAL_NORM]);
    M.byte_to_tok = (const uint32_t *)(tk + *(const uint64_t *)(tk + TK_BYTE_TO_TOK));
    M.tok_off = (const uint32_t *)(tk + *(const uint64_t *)(tk + TK_TOK_OFFSETS));
    M.tok_bytes = tk + *(const uint64_t *)(tk + TK_TOK_BYTES);
    M.ht = tk + *(const uint64_t *)(tk + TK_MERGE_HT);

    rope_init();
    int32_t *ptoks = malloc(sizeof(int32_t) * (strlen(prompt) + 64));
    int np = tokenize(prompt, ptoks);
    maxpos = (size_t)np + (size_t)n_gen + 1;
    Kc = calloc(NL * maxpos * KV_DIM, sizeof(float));
    Vc = calloc(NL * maxpos * KV_DIM, sizeof(float));
    LOGITS = malloc(sizeof(float) * VOCAB);
    int32_t *gen = malloc(sizeof(int32_t) * (n_gen + 1));
    char *out = malloc(OUT_INIT_BYTES);
    size_t outlen = 0, outcap = OUT_INIT_BYTES;

    double t0 = now_ms();
    int tok = -1;
    for (int i = 0; i < np; i++) tok = forward(ptoks[i], i, i == np - 1);
    double t1 = now_ms();

    int ng = 0, pos = np, ndec = 0;
    double d0 = now_ms();
    while (tok != TOK_IM_END && tok != TOK_ENDOFTEXT) {
        gen[ng++] = tok;
        uint32_t a = M.tok_off[tok], b = M.tok_off[tok + 1];
        if (outlen + (b - a) > outcap) out = realloc(out, outcap *= 2);
        memcpy(out + outlen, M.tok_bytes + a, b - a);
        outlen += b - a;
        fwrite(M.tok_bytes + a, 1, b - a, stdout);
        fflush(stdout);
        if (ng >= n_gen) break;
        tok = forward(tok, pos++, 1);
        ndec++;
    }
    double d1 = now_ms();
    (void)ndec;
    fputc('\n', stdout);
    if (print_tokens) {
        print_ids("PROMPT_TOKENS:", ptoks, np);
        print_ids("GEN_TOKENS:", gen, ng);
    }
    fprintf(stderr, "[engine] prefill: %d tok in %.2f ms (%.2f tok/s)\n", np, t1 - t0, np / ((t1 - t0) / 1e3));
    fprintf(stderr, "[engine] decode : %d tok in %.2f ms (%.2f tok/s, threads=%d)\n", ng, d1 - d0,
            ng / ((d1 - d0) / 1e3), threads);
    return 0;
}
