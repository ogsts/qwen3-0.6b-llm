// Minimal CUDA backend: the whole model file lives on the GPU, and matvec() runs there.
// Everything else (norms, RoPE, attention, sampling) stays on the CPU.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e)); exit(1); } } while (0)

enum { MAX_K = 3072, MAX_ROWS = 151936, WARPS = 8 };

static uint8_t *d_model;      // copy of the model file
static float *d_x, *d_out;    // activations in, results out

// One warp per row. Lane j handles weight j of every 32-weight block, then the warp sums its lanes.
__global__ void mv(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int nb = K / 32;
    const int8_t *q = (const int8_t *)(W + (size_t)row * (K + nb * 2));
    const __half *sc = (const __half *)(q + K);
    float acc = 0.f;
    for (int b = 0; b < nb; b++) acc += q[b * 32 + lane] * x[b * 32 + lane] * __half2float(sc[b]);
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if (lane == 0) out[row] = acc + (resid ? out[row] : 0.f);
}

extern "C" void gpu_init(const uint8_t *model, size_t size) {
    CK(cudaMalloc(&d_model, size));
    CK(cudaMemcpy(d_model, model, size, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, MAX_K * sizeof(float)));
    CK(cudaMalloc(&d_out, MAX_ROWS * sizeof(float)));
}

// W is a pointer into the host copy of the model (offset `woff` from its start).
extern "C" void gpu_matvec(size_t woff, int K, int rows, float *out, const float *x, int resid) {
    CK(cudaMemcpy(d_x, x, K * sizeof(float), cudaMemcpyHostToDevice));
    if (resid) CK(cudaMemcpy(d_out, out, rows * sizeof(float), cudaMemcpyHostToDevice));
    mv<<<(rows + WARPS - 1) / WARPS, WARPS * 32>>>(d_model + woff, K, rows, d_out, d_x, resid);
    CK(cudaMemcpy(out, d_out, rows * sizeof(float), cudaMemcpyDeviceToHost));
}
