// Qwen3-0.6B Q8_0 inference engine, recovered from build/opus/engine (sha256 c70deed1...238b).
//
// What this program does
// ----------------------
// It loads a Qwen3-0.6B model stored in the ".asmbin v2" format (Q8_0 weights, fp16 block scales),
// tokenizes a prompt, runs the transformer on the CPU with AVX2/FMA/F16C, and prints the answer
// using greedy decoding (always the highest-scoring next token, no sampling).
//
// How one token is produced (see forward()):
//   1. look up the token's embedding row                         -> x          (1024 floats)
//   2. for each of the 28 layers:
//        a. RMSNorm(x), then one fused matvec for q, k and v     -> QKV        (4096 floats)
//        b. RMSNorm each q head and each k head, rotate them with RoPE
//        c. append k, v to the KV cache; attention over all earlier positions
//        d. x += o_proj(attention output)                        (residual connection)
//        e. RMSNorm(x), gate and up projections, SiLU(gate)*up
//        f. x += down_proj(...)                                  (residual connection)
//   3. final RMSNorm, then logits = embedding_matrix . x, pick the largest -> next token id
// Prompt tokens are fed one at a time ("prefill"); logits are only needed for the last one.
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
// Run:   ./engine -m model.asmbin -p "your prompt" -n 256 -t 8

#define _GNU_SOURCE        // expose madvise(), MAP_ANONYMOUS and other GNU/Linux extensions
#include <fcntl.h>         // open, O_RDONLY
#include <math.h>          // fmaf, sqrtf, nearbyintf, exp2l, sinl, cosl, ...
#include <omp.h>           // omp_set_num_threads
#include <stdint.h>        // fixed-width integer types
#include <stdio.h>         // fprintf, fwrite, perror
#include <stdlib.h>        // malloc, calloc, realloc, getenv, setenv, atoi
#include <string.h>        // memcpy, strcmp, strlen
#include <sys/mman.h>      // mmap, madvise
#include <sys/stat.h>      // fstat
#include <time.h>          // clock_gettime
#include <unistd.h>        // pread, execv
#include <immintrin.h>     // AVX2 / FMA / F16C intrinsics

// ---- Qwen3-0.6B shape (header of the .asmbin v2 file, see FORMAT_SPEC.md) ----
enum {
    D = 1024,       // hidden size
    NH = 16,        // query heads
    NKV = 8,        // key/value heads (GQA)
    HD = 128,       // head dim
    NL = 28,        // layers
    FF = 3072,      // MLP intermediate size
    VOCAB = 151936, // number of token ids (rows of the tied embedding / output matrix)
    GQA_GROUP = NH / NKV,      // query heads sharing one KV head (2)
    ROPE_PAIRS = HD / 2,       // split-half RoPE rotates (i, i+64): 64 frequencies
    Q_DIM = NH * HD,           // 2048: width of q, and K of o_proj
    KV_DIM = NKV * HD,         // 1024: floats of k (or v) per position
    KV_POS_BYTES = KV_DIM * 4, // 4096: bytes of k (or v) stored per position per layer
    QKV_ROWS = Q_DIM + 2 * KV_DIM,  // q,k,v are contiguous in the file: one 4096-row matvec
};

// ---- Q8_0 per-row layout: K int8 weights, then K/32 fp16 scales ----
// Each group of 32 weights ("block") shares one fp16 scale: weight = int8 value * scale.
enum { Q8_BLOCK = 32, Q8_SCALE_BYTES = 2, AVX_LANES = 8, ROWS_PER_GROUP = 4 };
#define Q8_ROW_BYTES(K) ((K) + (K) / Q8_BLOCK * Q8_SCALE_BYTES)  // 1024 -> 1088, 2048 -> 2176, 3072 -> 3264
enum {
    ROW_D = Q8_ROW_BYTES(D),     // bytes per matrix row whose length is the hidden size (1088)
    ROW_Q = Q8_ROW_BYTES(Q_DIM), // bytes per row of o_proj (2176)
    ROW_FF = Q8_ROW_BYTES(FF),   // bytes per row of down_proj (3264)
    MAX_BLOCKS = FF / Q8_BLOCK,  // widest row (down_proj): 96 scale blocks
    PREFETCH_ROWS_AHEAD = 8,     // matvec prefetches this many rows past the current group
};

// ---- Byte offsets inside one layer (FORMAT_SPEC.md section 4). Norms first, then 7 Q8_0 matrices. ----
enum {
    OFF_IN_NORM = 0,                     // input RMSNorm weights, f32[1024]
    OFF_Q_NORM = OFF_IN_NORM + D * 4,    // 0x1000: per-head RMSNorm weights for q, f32[128]
    OFF_K_NORM = OFF_Q_NORM + HD * 4,    // 0x1200: per-head RMSNorm weights for k, f32[128]
    OFF_POST_NORM = OFF_K_NORM + HD * 4, // 0x1400: RMSNorm weights before the MLP, f32[1024]
    OFF_QKV = OFF_POST_NORM + D * 4,     // 0x2400, 64-byte aligned: q_proj, k_proj, v_proj back to back
    OFF_O = OFF_QKV + QKV_ROWS * ROW_D,  // 0x442400: o_proj  [1024, 2048]
    OFF_GATE = OFF_O + D * ROW_Q,        // 0x662400: gate_proj [3072, 1024]
    OFF_UP = OFF_GATE + FF * ROW_D,      // 0x992400: up_proj   [3072, 1024]
    OFF_DOWN = OFF_UP + FF * ROW_D,      // 0xcc2400: down_proj [1024, 3072]
};

// ---- .asmbin file header: five u64 fields starting at byte 0x40 ----
enum { HDR_U64_AT = 0x40 };  // byte offset of the first of those fields
// Indices into that u64 array, in file order.
enum { H_OFF_TOKENIZER, H_OFF_EMBED, H_OFF_LAYERS, H_LAYER_STRIDE, H_OFF_FINAL_NORM };
// Tokenizer section header: u64 offsets (relative to the section) of each table.
enum { TK_BYTE_TO_TOK = 0x00, TK_TOK_OFFSETS = 0x08, TK_TOK_BYTES = 0x10, TK_MERGE_HT = 0x18 };
// BPE merge hash table: open addressing, 16-byte entries {u64 key, u32 merged_id, u32 rank}.
enum { HT_BITS = 19, HT_ENTRY_BYTES = 16, HT_OFF_MERGED = 8, HT_OFF_RANK = 12 };
#define HT_MASK ((1u << HT_BITS) - 1)      // table has 2^19 slots; slot index = hash & mask
#define HT_EMPTY_RANK 0xffffffffu          // a slot with this rank is unused
#define HT_FIB_MULT 0x9E3779B97F4A7C15ULL  // Fibonacci hashing multiplier
#define HT_SHIFT (64 - HT_BITS)             // 45: keep the top 19 bits of the product

// ---- Qwen3 special token ids and the chat template ----
enum {
    TOK_IM_START = 151644,  // <|im_start|>
    TOK_IM_END = 151645,    // <|im_end|>: end of turn: stop generating
    TOK_ENDOFTEXT = 151643, // <|endoftext|>: also stops generation
    TOK_THINK_OPEN = 151667,  // <think>
    TOK_THINK_CLOSE = 151668, // </think>
    TOK_USER = 872,         // the word "user"
    TOK_ASSISTANT = 77091,  // the word "assistant"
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
#define RMS_EPS 1e-6f             // added to the mean square so RMSNorm never divides by zero
#define ATTN_SCALE 0.0883883476f  // 1/sqrt(HD), constant at 0x400244: scales q.k before softmax
// RoPE: inv_freq[i] = rope_theta^(-i/64) = 2^(-i * c) with rope_theta = 1e6, so c = log2(1e6)/64.
// Kept as the original's f64 literal (at 0x400278) to stay bit-identical.
#define ROPE_LOG2_THETA_PER_PAIR 0x1.3ee7b471b3a95p-2
// expf (Cephes): clamp, n = round(x*log2e), r = x - n*ln2 (split hi/lo), degree-5 polynomial, scale by 2^n.
#define EXP_HI 88.0f                  // larger inputs are clamped so 2^n stays finite
#define EXP_LO (-87.0f)               // smaller inputs are clamped so the result does not underflow to garbage
#define EXP_LOG2E 1.44269502f       // 0x3fb8aa3b: log2(e), turns e^x into 2^(x*log2e)
#define EXP_LN2_HI 0.693359375f     // 0x3f318000: ln(2), high part (exactly representable)
#define EXP_LN2_LO (-2.12194440e-4f)  // 0xb95e8083: ln(2) minus the high part, for extra precision
#define EXP_P0 1.9875691500e-4f     // polynomial coefficients, highest degree first
#define EXP_P1 1.3981999507e-3f
#define EXP_P2 8.3334519073e-3f
#define EXP_P3 4.1665795894e-2f
#define EXP_P4 1.6666665459e-1f
#define EXP_P5 5.0000001201e-1f
enum { F32_EXP_BIAS = 127, F32_MANT_BITS = 23 };  // IEEE-754 float: exponent bias and mantissa width

// ---- Runtime knobs ----
enum {
    DEFAULT_N_GEN = 64,        // default for -n
    DEFAULT_THREADS = 1,       // default for -t
    HUGEPAGE_BYTES = 2 << 20,  // 2 MiB transparent huge page
    PREAD_CHUNK = 1 << 24,     // read the model file in 16 MiB pieces
};
#define SPIN_COUNT "100000000"  // libgomp spin iterations before a waiting thread sleeps

// Pointers into the loaded .asmbin image. Nothing is copied: these just locate each table.
typedef struct {
    const uint8_t *base;         // start of the whole file image in memory
    const uint8_t *layers;       // layer 0
    uint64_t layer_stride;       // bytes between layer l and layer l+1
    const uint8_t *embed;        // Q8_0 embedding matrix [151936, 1024], also used as the output matrix
    const float *final_norm;     // RMSNorm weights applied before the output matrix, f32[1024]
    const uint32_t *byte_to_tok; // raw byte 0..255 -> its initial token id
    const uint32_t *tok_off;     // token id -> offset of its text in tok_bytes (vocab+1 entries)
    const uint8_t *tok_bytes;    // concatenated UTF-8 text of every token
    const uint8_t *ht;  // 16-byte entries: BPE merge table
} Model;

static Model M;          // the single loaded model
static int g_think = 0;  // set by --think: let the model emit its own <think> block

// exp8: e^x for one float, computed exactly like the original's 8-lane AVX2 routine does per lane.
// Used for softmax and for SiLU. The recipe is: e^x = 2^n * e^r with n an integer and r small.
// ---- EXP8 (0x4010c0): Cephes expf, per lane, with the constants at 0x400080..0x400200 ----
static float exp8(float x) {
    x = fminf(x, EXP_HI);                 // clamp the input range so 2^n below stays a normal float
    x = fmaxf(x, EXP_LO);
    float n = nearbyintf(x * EXP_LOG2E);  // vroundps mode 0: round to nearest even
    x = fmaf(-n, EXP_LN2_HI, x);          // r = x - n*ln2, in two steps (hi then lo) to keep precision
    x = fmaf(-n, EXP_LN2_LO, x);
    float p = EXP_P0;                     // Horner evaluation of the polynomial approximating e^r - 1 - r
    p = fmaf(p, x, EXP_P1);
    p = fmaf(p, x, EXP_P2);
    p = fmaf(p, x, EXP_P3);
    p = fmaf(p, x, EXP_P4);
    p = fmaf(p, x, EXP_P5);
    p = fmaf(p, x * x, x);                // p = poly * r^2 + r  (= e^r - 1)
    p += 1.0f;                            // p = e^r
    int32_t e = ((int32_t)lrintf(n) + F32_EXP_BIAS) << F32_MANT_BITS;  // 2^n as float bits
    float s;                              // reinterpret those bits as the float 2^n
    memcpy(&s, &e, 4);
    return p * s;                         // e^x = e^r * 2^n
}

// rmsnorm: dst[i] = src[i] / rms(src) * w[i], where rms = sqrt(mean(src^2) + eps).
// It may be called in place (dst == src). The 8-lane accumulation and reduction order below
// reproduces the original's AVX loop exactly, so results are bit-identical.
// ---- RMSNORM (0x401020): 8 lane FMA accumulation of x^2, then lane-reduce ----
static void rmsnorm(float *dst, const float *src, const float *w, int n) {
    float acc[AVX_LANES] = {0};  // eight running partial sums of src^2, one per vector lane
    for (int i = 0; i < n; i += AVX_LANES)                                        // walk 8 floats at a time
        for (int j = 0; j < AVX_LANES; j++) acc[j] = fmaf(src[i + j], src[i + j], acc[j]);  // acc += x*x
    float v[AVX_LANES / 2];                                                       // fold upper 4 lanes onto lower 4
    for (int j = 0; j < AVX_LANES / 2; j++) v[j] = acc[j] + acc[j + AVX_LANES / 2];
    float s = (v[0] + v[2]) + (v[1] + v[3]);                                      // horizontal sum of the 4 lanes
    float inv = 1.0f / sqrtf(s / (float)n + RMS_EPS);                             // 1 / rms
    for (int i = 0; i < n; i++) dst[i] = (inv * src[i]) * w[i];                   // normalize, then scale by weight
}

// h2f: convert one IEEE half-precision value (the Q8_0 block scale) to float using F16C.
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// ---- MV (0x401180): Q8_0 x f32 matvec, 4 rows per group, same arithmetic order as the original.
// Per 32-wide block and lane j: t = q[j]*x[j]; t = fma(q[8+j],x[8+j],t); ... (3 fmas); acc[j] = fma(t, scale_b, acc[j]).
// Rows reduce as ((e0+e1)+(e2+e3)) + ((e4+e5)+(e6+e7)) via 3x hadd + extract, then optional residual add.

// blk: dot product of 32 int8 weights with 32 floats, returned as 8 partial sums (one per lane).
// x0..x3 hold the 32 activation floats (8 each); q points at the 32 int8 weights of the block.
// Lane j of the result = q[j]*x0[j] + q[8+j]*x1[j] + q[16+j]*x2[j] + q[24+j]*x3[j]. The scale is
// applied by the caller, once per block, which is cheaper than scaling every weight.
static inline __m256 blk(const int8_t *q, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    // load 8 int8 -> sign-extend to 8 int32 -> convert to 8 floats (weights 0..7)
    __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q))));
    // same for weights 8..15
    __m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + AVX_LANES))));
    __m256 t = _mm256_fmadd_ps(b, x1, _mm256_mul_ps(a, x0));  // t = a*x0, then t += b*x1
    // weights 16..23
    a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 2 * AVX_LANES))));
    // weights 24..31
    b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 3 * AVX_LANES))));
    t = _mm256_fmadd_ps(a, x2, t);        // t += a*x2
    return _mm256_fmadd_ps(b, x3, t);     // t += b*x3
}

// mv_group: compute 4 consecutive output rows, out[0..3] = W[row0..row3] . x  (optionally += old out).
// W points at row 0 of the group, stride is the byte length of one row, K is the row length in weights.
// Doing 4 rows at once lets each loaded block of x be reused four times.
static void mv_group(const uint8_t *W, size_t stride, int K, float *out, const float *x, int resid) {
    const uint8_t *r0 = W, *r1 = W + stride, *r2 = W + 2 * stride, *r3 = W + 3 * stride;  // the four rows
    const uint8_t *pf = W + PREFETCH_ROWS_AHEAD * stride;  // rows we will need soon, for prefetching
    int nb = K / Q8_BLOCK;                                  // number of 32-weight blocks per row
    float sc[ROWS_PER_GROUP][MAX_BLOCKS] __attribute__((aligned(32)));  // scales of all four rows, as floats
    // Convert all fp16 scales of the four rows to float up front, 8 at a time (they follow the K weights).
    for (int b = 0; b < nb; b += AVX_LANES) {
        _mm256_store_ps(sc[0] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r0 + K + b * Q8_SCALE_BYTES))));
        _mm256_store_ps(sc[1] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r1 + K + b * Q8_SCALE_BYTES))));
        _mm256_store_ps(sc[2] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r2 + K + b * Q8_SCALE_BYTES))));
        _mm256_store_ps(sc[3] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r3 + K + b * Q8_SCALE_BYTES))));
    }
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;  // one 8-lane accumulator per row
    for (int b = 0; b < nb; b++) {                // walk the row one 32-weight block at a time
        size_t o = (size_t)b * Q8_BLOCK;          // index of this block's first weight / activation
        // Two cache lines, 4x the block offset: copied from the original's prefetch addressing.
        _mm_prefetch((const char *)(pf + o * 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(pf + o * 4 + 64), _MM_HINT_T0);
        // Load this block's 32 activations once; all four rows use them.
        __m256 x0 = _mm256_loadu_ps(x + o), x1 = _mm256_loadu_ps(x + o + AVX_LANES);
        __m256 x2 = _mm256_loadu_ps(x + o + 2 * AVX_LANES), x3 = _mm256_loadu_ps(x + o + 3 * AVX_LANES);
        // acc += (block dot product) * (block scale), for each of the four rows.
        a0 = _mm256_fmadd_ps(blk((const int8_t *)r0 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[0] + b), a0);
        a1 = _mm256_fmadd_ps(blk((const int8_t *)r1 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[1] + b), a1);
        a2 = _mm256_fmadd_ps(blk((const int8_t *)r2 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[2] + b), a2);
        a3 = _mm256_fmadd_ps(blk((const int8_t *)r3 + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[3] + b), a3);
    }
    // Horizontal sums: after two rounds of hadd, each 128-bit half holds one partial sum per row.
    __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    // Add the upper half to the lower half: lane r is now the full dot product of row r.
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    if (resid) v = _mm_add_ps(v, _mm_loadu_ps(out));  // residual connection: add to what is already there
    _mm_storeu_ps(out, v);                            // write the 4 results
}

// matvec: out[r] = W[r] . x for r in [0, rows)  (plus the old out[r] when resid != 0).
// W is a Q8_0 matrix with `rows` rows of K weights. The work is split across threads in groups of 4
// rows. Every row is computed independently with the same arithmetic, so the result does not depend
// on the thread count.
static void matvec(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    size_t stride = Q8_ROW_BYTES(K);       // bytes per row: K int8 weights + K/32 fp16 scales
    int groups = rows / ROWS_PER_GROUP;    // rows is always a multiple of 4 in this model
#pragma omp parallel for schedule(static)  // static: each thread always gets the same rows
    for (int g = 0; g < groups; g++)
        mv_group(W + (size_t)g * ROWS_PER_GROUP * stride, stride, K, out + g * ROWS_PER_GROUP, x, resid);
}

// ---- RoPE tables (0x400e60 FREQINIT, 0x400ea0 ROPET) ----
// RoPE (rotary position embedding) rotates pairs of q/k values by an angle that grows with position.
static float g_freq[ROPE_PAIRS];  // rotation speed of each of the 64 pairs
// rope_init: fill g_freq with 2^(-i*c) = 1e6^(-i/64) in extended precision, then round to float.
static void rope_init(void) {
    for (int i = 0; i < ROPE_PAIRS; i++) g_freq[i] = (float)exp2l(-(long double)i * ROPE_LOG2_THETA_PER_PAIR);
}
// rope_head: rotate one 128-value head in place. Element i is paired with element i+64 ("split-half"
// layout); cs[i] and sn[i] are the cosine and sine of the angle for pair i at the current position.
static void rope_head(float *u, const float *cs, const float *sn) {  // ROPE 0x400fc0
    for (int i = 0; i < ROPE_PAIRS; i++) {
        float a = u[i], b = u[i + ROPE_PAIRS];  // the pair to rotate
        float na = a * cs[i] - b * sn[i];       // 2D rotation: new first element
        float nb = b * cs[i] + a * sn[i];       //              new second element
        u[i] = na;
        u[i + ROPE_PAIRS] = nb;
    }
}

// ---- Buffers ----
static float *Kc, *Vc;  // [layer][pos][kvh][128]: KV cache (all past keys / values), allocated in main()
static size_t maxpos;   // number of positions the KV cache can hold (prompt length + tokens to generate)
// Per-token working vectors (static, so shared by all threads):
//   X      residual stream, the running hidden state
//   XN     RMSNorm output, the input to the next matvec
//   QKV    fused q (2048) | k (1024) | v (1024) projections
//   ATT    attention output for all 16 heads, input to o_proj
//   GATE, UP, ACT  MLP intermediates
static float X[D], XN[D], QKV[QKV_ROWS], ATT[Q_DIM], GATE[FF], UP[FF], ACT[FF];
static float *LOGITS;   // one score per vocabulary entry, allocated in main()

// embed_row: X = dequantized embedding of token `tok` (weight * its block scale).
static void embed_row(int tok) {  // EMBED 0x400f00
    const uint8_t *row = M.embed + (size_t)tok * ROW_D;       // the token's row in the embedding matrix
    const uint16_t *sc = (const uint16_t *)(row + D);          // its fp16 scales, stored after the 1024 int8 weights
    for (int b = 0; b < D / Q8_BLOCK; b++) {                   // 32 blocks of 32 weights
        float s = h2f(sc[b]);                                  // this block's scale
        for (int j = 0; j < Q8_BLOCK; j++) X[b * Q8_BLOCK + j] = (float)(int8_t)row[b * Q8_BLOCK + j] * s;
    }
}

// attention: multi-head attention for the token at position `pos` in layer `layer`.
// For each query head: score every cached key, softmax the scores, then average the cached values
// with those weights. Writes ATT[0 .. 2047]. Grouped-query attention: 2 query heads share each KV head.
// ---- J_ATT (0x401640): GQA attention for one layer, one head per iteration ----
static void attention(int layer, int pos) {
    int n = pos + 1;                                            // number of positions to attend to (0..pos)
    float *K = Kc + (size_t)layer * maxpos * KV_DIM;            // this layer's cached keys
    float *V = Vc + (size_t)layer * maxpos * KV_DIM;            // this layer's cached values
    float *q = QKV;  // q heads come first in the fused QKV output
#pragma omp parallel
    {
        float *sc = malloc((size_t)n * sizeof(float));          // this thread's score buffer, one float per position
#pragma omp for schedule(static)                                // heads are divided between threads
        for (int h = 0; h < NH; h++) {
            const float *qh = q + h * HD;                       // this head's query vector (128 floats)
            int kvh = h / GQA_GROUP;                            // the KV head it reads (0..7)
            float mx = -INFINITY;                               // running maximum score, for a stable softmax
            // Pass 1: score[t] = (q . k_t) / sqrt(128) for every cached position t.
            for (int t = 0; t < n; t++) {
                const float *kt = K + (size_t)t * KV_DIM + kvh * HD;  // key of position t for this KV head
                float a0[AVX_LANES], a1[AVX_LANES];  // ymm0 / ymm1: chunks alternate; the first two use mul, not fma
                for (int j = 0; j < AVX_LANES; j++) {
                    a0[j] = qh[j] * kt[j];                                   // chunk 0 (floats 0..7)
                    a1[j] = qh[AVX_LANES + j] * kt[AVX_LANES + j];           // chunk 1 (floats 8..15)
                }
                for (int c = 2; c < HD / AVX_LANES; c++) {                   // chunks 2..15: even ones into a0, odd into a1
                    float *a = (c & 1) ? a1 : a0;
                    for (int j = 0; j < AVX_LANES; j++) a[j] = fmaf(qh[c * AVX_LANES + j], kt[c * AVX_LANES + j], a[j]);
                }
                float v[AVX_LANES];                                          // merge the two accumulators
                for (int j = 0; j < AVX_LANES; j++) v[j] = a0[j] + a1[j];
                float w[AVX_LANES / 2];                                      // fold 8 lanes -> 4
                for (int j = 0; j < AVX_LANES / 2; j++) w[j] = v[j] + v[j + AVX_LANES / 2];
                float s = (w[0] + w[2]) + (w[1] + w[3]);                     // 4 lanes -> 1: the dot product
                s *= ATTN_SCALE;                                             // divide by sqrt(head_dim)
                sc[t] = s;
                mx = fmaxf(mx, s);
            }
            // Pass 2: softmax. Subtracting the maximum keeps exp() from overflowing.
            float sum = 0.0f;
            for (int t = 0; t < n; t++) {
                sc[t] = exp8(sc[t] - mx);                                    // unnormalized weight
                sum += sc[t];
            }
            for (int t = 0; t < n; t++) sc[t] = sc[t] / sum;                 // normalize: weights now sum to 1
            // Pass 3: output = weighted average of the cached values.
            float *o = ATT + h * HD;                                         // where this head writes
            for (int d = 0; d < HD; d++) {
                float a = 0.0f;
                for (int t = 0; t < n; t++) a = fmaf(sc[t], V[(size_t)t * KV_DIM + kvh * HD + d], a);
                o[d] = a;
            }
        }
        free(sc);
    }
}

// forward: run one token through the whole network.
//   tok          input token id
//   pos          its position in the sequence (0 for the first prompt token)
//   want_logits  non-zero for the last prompt token and every generated token
// Returns the id of the highest-scoring next token, or -1 when logits were not requested.
// ---- FWD (0x401990): one transformer step; returns argmax token if want_logits ----
#ifdef USE_CUDA
// Layout of the model file, handed to the GPU backend (must match struct GpuLayout in gpu.cu).
struct GpuLayout {
    size_t layers, layer_stride, embed, final_norm;
    size_t in_norm, q_norm, k_norm, post_norm, qkv, o, gate, up, down;
};
extern void gpu_init(const uint8_t *model, size_t size, const struct GpuLayout *l, size_t maxpos);
extern int gpu_forward(int tok, int pos, int want_logits, const float *cs, const float *sn);
#endif

static int forward(int tok, int pos, int want_logits) {
    // RoPE cos/sin for this position, one pair of values per rotation frequency.
    float cs[ROPE_PAIRS], sn[ROPE_PAIRS];
    for (int i = 0; i < ROPE_PAIRS; i++) {  // ROPET: angle in f32, sincos in x87
        float ang = (float)pos * g_freq[i];           // angle = position * frequency (rounded to float)
        cs[i] = (float)cosl((long double)ang);
        sn[i] = (float)sinl((long double)ang);
    }
#ifdef USE_CUDA
    return gpu_forward(tok, pos, want_logits, cs, sn); // the whole network runs on the GPU
#endif
    embed_row(tok);                                    // X = embedding of the input token
    for (int l = 0; l < NL; l++) {                     // the 28 transformer layers
        // Locate this layer's weights inside the file image.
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

        // --- Attention block ---
        rmsnorm(XN, X, in_norm, D);                    // XN = norm(X)
        matvec(qkv_w, D, QKV_ROWS, QKV, XN, 0);        // QKV = [q | k | v] projections in one pass
        for (int h = 0; h < NH; h++) {                 // each q head: normalize, then rotate by position
            rmsnorm(QKV + h * HD, QKV + h * HD, q_norm, HD);
            rope_head(QKV + h * HD, cs, sn);
        }
        float *kk = QKV + Q_DIM, *vv = QKV + Q_DIM + KV_DIM;  // k and v follow q in QKV
        for (int h = 0; h < NKV; h++) {                // each k head: normalize, then rotate (v is not rotated)
            rmsnorm(kk + h * HD, kk + h * HD, k_norm, HD);
            rope_head(kk + h * HD, cs, sn);
        }
        memcpy(Kc + ((size_t)l * maxpos + pos) * KV_DIM, kk, KV_POS_BYTES);  // store this position's k ...
        memcpy(Vc + ((size_t)l * maxpos + pos) * KV_DIM, vv, KV_POS_BYTES);  // ... and v in the cache
        attention(l, pos);                             // ATT = attention over positions 0..pos
        matvec(o_w, Q_DIM, D, X, ATT, 1);              // X += o_proj(ATT)  (resid = 1 adds into X)

        // --- MLP block (SwiGLU) ---
        rmsnorm(XN, X, post_norm, D);                  // XN = norm(X)
        matvec(gate_w, D, FF, GATE, XN, 0);            // GATE = gate_proj(XN)
        matvec(up_w, D, FF, UP, XN, 0);                // UP   = up_proj(XN)
        for (int i = 0; i < FF; i++) {  // J_GU: g / (1 + exp(-g)) * up
            float g = GATE[i];
            ACT[i] = (g / (exp8(-g) + 1.0f)) * UP[i];  // SiLU(g) = g * sigmoid(g), times the up projection
        }
        matvec(down_w, FF, D, X, ACT, 1);              // X += down_proj(ACT)
    }
    if (!want_logits) return -1;                       // prompt token that only needed to fill the KV cache
    rmsnorm(XN, X, M.final_norm, D);                   // final norm
    matvec(M.embed, D, VOCAB, LOGITS, XN, 0);          // logits[v] = embedding_row(v) . XN (tied output matrix)
    int best = 0;  // J_LOGITS: strict >, so the lowest index wins ties
    for (int i = 1; i < VOCAB; i++)                    // argmax over the whole vocabulary
        if (LOGITS[i] > LOGITS[best]) best = i;
    return best;
}

// tokenize: turn the user prompt into token ids wrapped in the Qwen3 chat template, written to `out`.
// Returns the number of ids. The result is:
//   <|im_start|> user \n  [BPE(prompt)]  <|im_end|> \n <|im_start|> assistant \n  [<think> \n\n </think> \n\n]
// BPE (byte-pair encoding): start with one token per byte, then repeatedly merge the adjacent pair
// that has the lowest merge rank in the table, until no pair in the sequence can be merged.
// ---- TOKENIZE (0x400900) ----
static int tokenize(const char *prompt, int32_t *out) {
    int n = 0;                          // how many ids are in `out` so far
    out[n++] = TOK_IM_START;            // template prefix: <|im_start|>user\n
    out[n++] = TOK_USER;
    out[n++] = TOK_NL;
    int32_t *t = out + n;               // the prompt's tokens live here, merged in place
    int len = 0;                        // current number of prompt tokens
    for (const unsigned char *p = (const unsigned char *)prompt; *p; p++) t[len++] = M.byte_to_tok[*p];  // one token per byte
    for (; len >= 2;) {                 // keep merging while a pair exists
        uint32_t best_rank = HT_EMPTY_RANK, best_id = 0;  // best (lowest-rank) merge found so far
        int best_i = -1;                                  // position of that pair, -1 = none
        for (int i = 0; i < len - 1; i++) {               // look up every adjacent pair
            uint64_t key = ((uint64_t)(uint32_t)t[i] << 32) | (uint32_t)t[i + 1];  // pair packed into 64 bits
            uint64_t slot = (key * HT_FIB_MULT) >> HT_SHIFT;                      // hash -> starting slot
            for (;;) {                                    // linear probing
                const uint8_t *e = M.ht + slot * HT_ENTRY_BYTES;                  // this slot's 16-byte entry
                uint32_t rank = *(const uint32_t *)(e + HT_OFF_RANK);
                if (rank == HT_EMPTY_RANK) break;         // empty slot: the pair is not in the table
                if (*(const uint64_t *)e == key) {        // found the pair
                    if (rank < best_rank) {               // keep it if it has the lowest rank so far
                        best_rank = rank;
                        best_i = i;
                        best_id = *(const uint32_t *)(e + HT_OFF_MERGED);  // id of the merged token
                    }
                    break;
                }
                slot = (slot + 1) & HT_MASK;              // collision: try the next slot
            }
        }
        if (best_i < 0) break;                            // nothing left to merge
        t[best_i] = (int32_t)best_id;                     // replace the left token with the merged one ...
        for (int i = best_i + 1; i < len - 1; i++) t[i] = t[i + 1];  // ... and close the gap on the right
        len--;
    }
    n += len;
    out[n++] = TOK_IM_END;              // template suffix: <|im_end|>\n<|im_start|>assistant\n
    out[n++] = TOK_NL;
    out[n++] = TOK_IM_START;
    out[n++] = TOK_ASSISTANT;
    out[n++] = TOK_NL;
    if (!g_think) {  // empty think block: <think>\n\n</think>\n\n
        out[n++] = TOK_THINK_OPEN;      // tells the model not to reason out loud
        out[n++] = TOK_NLNL;
        out[n++] = TOK_THINK_CLOSE;
        out[n++] = TOK_NLNL;
    }
    return n;
}

// now_ms: monotonic clock in milliseconds, for the timing lines.
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// print_ids: print "<label> id,id,id,..." to stderr (used by --print-tokens).
static void print_ids(const char *label, const int32_t *a, int n) {
    fprintf(stderr, "%s ", label);
    for (int i = 0; i < n; i++) fprintf(stderr, "%s%d", i ? "," : "", a[i]);  // comma before every id but the first
    fputc('\n', stderr);
}

// main: parse arguments, load the model file, tokenize, run prefill, then decode token by token.
int main(int argc, char **argv) {
    const char *model = NULL, *prompt = "";  // -m and -p
    int n_gen = DEFAULT_N_GEN, threads = DEFAULT_THREADS, print_tokens = 0;
    for (int i = 1; i < argc; i++) {  // START: CLI parse (-m -p -n -t --print-tokens --think)
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];           // model file
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];     // prompt text
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);    // max new tokens
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);  // threads
        else if (!strcmp(argv[i], "--print-tokens")) print_tokens = 1;           // print ids to stderr
        else if (!strcmp(argv[i], "--think")) g_think = 1;                       // allow a thinking block
    }
    if (!model) {  // the model path is the only required argument
        fprintf(stderr, "usage: %s -m model.asmbin -p prompt [-n N] [-t T] [--print-tokens] [--think]\n", argv[0]);
        return 2;
    }
    if (!getenv("GOMP_SPINCOUNT")) {  // libgomp reads these at load time: re-exec with spin-wait barriers
        setenv("GOMP_SPINCOUNT", SPIN_COUNT, 1);   // wait by spinning instead of sleeping between parallel regions
        setenv("OMP_WAIT_POLICY", "active", 1);
        setenv("OMP_PROC_BIND", "spread", 1);      // spread threads over the machine's cores
        execv("/proc/self/exe", argv);             // restart this program so the settings take effect
    }
    omp_set_num_threads(threads);
    int fd = open(model, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror("model"); return 1; }  // cannot open or size the model file
    // Like the original: anonymous MADV_HUGEPAGE buffer filled with pread, not a file mmap.
    // Round the size up to a whole number of 2 MiB pages.
    size_t sz = (size_t)st.st_size, cap = (sz + HUGEPAGE_BYTES - 1) & ~((size_t)HUGEPAGE_BYTES - 1);
    uint8_t *buf = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(buf, cap, MADV_HUGEPAGE);              // ask the kernel for huge pages: fewer TLB misses
    for (size_t off = 0; off < sz;) {              // copy the file into the buffer, 16 MiB at a time
        ssize_t r = pread(fd, buf + off, sz - off < PREAD_CHUNK ? sz - off : PREAD_CHUNK, off);
        if (r <= 0) { perror("pread"); return 1; }
        off += (size_t)r;
    }
    // Fill in the Model struct from the file header and the tokenizer section header.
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

    rope_init();                                                   // precompute the RoPE frequencies
    int32_t *ptoks = malloc(sizeof(int32_t) * (strlen(prompt) + 64));  // prompt ids (at most one per byte + template)
    int np = tokenize(prompt, ptoks);                              // np = prompt length in tokens
    maxpos = (size_t)np + (size_t)n_gen + 1;                       // KV cache must hold the prompt and everything generated
    Kc = calloc(NL * maxpos * KV_DIM, sizeof(float));              // zero-initialized keys, all layers
    Vc = calloc(NL * maxpos * KV_DIM, sizeof(float));              // zero-initialized values, all layers
    LOGITS = malloc(sizeof(float) * VOCAB);
#ifdef USE_CUDA
    struct GpuLayout lay = {(size_t)(M.layers - M.base), M.layer_stride, (size_t)(M.embed - M.base),
                            (size_t)((const uint8_t *)M.final_norm - M.base), OFF_IN_NORM, OFF_Q_NORM,
                            OFF_K_NORM, OFF_POST_NORM, OFF_QKV, OFF_O, OFF_GATE, OFF_UP, OFF_DOWN};
    gpu_init(buf, sz, &lay, maxpos);                               // upload the model, allocate the GPU KV cache
#endif
    int32_t *gen = malloc(sizeof(int32_t) * (n_gen + 1));          // generated ids

    // Prefill: feed every prompt token through the network. Only the last one needs logits;
    // its result is the first generated token.
    double t0 = now_ms();
    int tok = -1;
    for (int i = 0; i < np; i++) tok = forward(ptoks[i], i, i == np - 1);
    double t1 = now_ms();

    // Decode: print the current token, then feed it back in to get the next, until an end-of-turn
    // token or n_gen tokens.
    int ng = 0, pos = np;  // generated count, next position
    double d0 = now_ms();
    while (tok != TOK_IM_END && tok != TOK_ENDOFTEXT) {
        gen[ng++] = tok;                                           // remember the id
        uint32_t a = M.tok_off[tok], b = M.tok_off[tok + 1];       // its text is tok_bytes[a .. b)
        fwrite(M.tok_bytes + a, 1, b - a, stdout);                 // stream the token's text immediately
        fflush(stdout);
        if (ng >= n_gen) break;                                    // reached the -n limit
        tok = forward(tok, pos++, 1);                              // run this token to get the next one
    }
    double d1 = now_ms();
    fputc('\n', stdout);         // end the answer line
    if (print_tokens) {          // --print-tokens: ids on stderr, used by the verification script
        print_ids("PROMPT_TOKENS:", ptoks, np);
        print_ids("GEN_TOKENS:", gen, ng);
    }
    // Timing summary on stderr (stdout carries only the answer).
    fprintf(stderr, "[engine] prefill: %d tok in %.2f ms (%.2f tok/s)\n", np, t1 - t0, np / ((t1 - t0) / 1e3));
    fprintf(stderr, "[engine] decode : %d tok in %.2f ms (%.2f tok/s, threads=%d)\n", ng, d1 - d0,
            ng / ((d1 - d0) / 1e3), threads);
    return 0;
}
