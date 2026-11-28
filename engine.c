// Qwen3-VL-2B-Instruct inference engine (Q4_0 language model + bf16 vision tower), CPU only.
//
// Lineage: this started as a C reconstruction of the Qwen3-0.6B Q8_0 machine-code engine from
// alesha-pro/machine-code-llm-battle and was adapted to Qwen3-VL-2B. The tokenizer, the ".asmbin" container,
// RMSNorm, exp8 and the attention loop are carried over from that engine. New for Qwen3-VL-2B:
//   - Q4_0 matvec kernel for every layer matrix (the tied embedding/output matrix stays Q8_0)
//   - 2B shapes: hidden 2048, MLP 6144, rope theta 5e6
//   - interleaved multimodal RoPE (mrope): every token has a (t, h, w) position, text uses t = h = w
//   - a vision encoder (24-layer ViT with 2D RoPE, 2x2 patch merger) read from a separate ".vitbin" file
//   - DeepStack: three more ViT feature maps are added to the hidden state of image tokens after
//     decoder layers 0, 1 and 2
//
// What this program does
// ----------------------
// It loads the model, optionally encodes one image, tokenizes a prompt in the Qwen3-VL chat template,
// runs the transformer on the CPU with AVX2/FMA/F16C and prints the answer using greedy decoding.
//
// How one token is produced (see forward()):
//   1. embedding row of the token (or the vision embedding for an image token)   -> x (2048 floats)
//   2. for each of the 28 layers:
//        a. RMSNorm(x), then one fused matvec for q, k and v                     -> QKV (4096 floats)
//        b. RMSNorm each q head and each k head, rotate them with mrope RoPE
//        c. append k, v to the KV cache; attention over all earlier positions
//        d. x += o_proj(attention output)
//        e. RMSNorm(x), gate and up projections, SiLU(gate)*up
//        f. x += down_proj(...)
//        g. layers 0..2 only, image tokens only: x += DeepStack feature
//   3. final RMSNorm, then logits = embedding_matrix . x, pick the largest -> next token id
// Prompt tokens are fed one at a time ("prefill"); logits are only needed for the last one.
//
// Build: gcc -O3 -march=native -ffp-contract=off -fopenmp -o engine engine.c -lm
// Run:   ./engine -m model.asmbin -v model.vitbin --image photo.ppm -p "describe the image" -n 256 -t 8

#define _GNU_SOURCE        // expose madvise(), MAP_ANONYMOUS and other GNU/Linux extensions
#include <fcntl.h>         // open, O_RDONLY
#include <math.h>          // fmaf, sqrtf, nearbyintf, exp2l, sinl, cosl, tanhf, erff, ...
#include <omp.h>           // omp_set_num_threads
#include <stdint.h>        // fixed-width integer types
#include <stdio.h>         // fprintf, fwrite, perror
#include <stdlib.h>        // malloc, calloc, getenv, setenv, atoi
#include <string.h>        // memcpy, strcmp, strlen
#include <sys/mman.h>      // mmap, madvise
#include <sys/stat.h>      // fstat
#include <time.h>          // clock_gettime
#include <unistd.h>        // pread, execv
#include <immintrin.h>     // AVX2 / FMA / F16C intrinsics

// ---- Qwen3-VL-2B text model shape (header of the .asmbin v3 file, written by convert.py) ----
enum {
    D = 2048,       // hidden size
    NH = 16,        // query heads
    NKV = 8,        // key/value heads (GQA)
    HD = 128,       // head dim
    NL = 28,        // layers
    FF = 6144,      // MLP intermediate size
    VOCAB = 151936, // number of token ids (rows of the tied embedding / output matrix)
    GQA_GROUP = NH / NKV,      // query heads sharing one KV head (2)
    ROPE_PAIRS = HD / 2,       // split-half RoPE rotates (i, i+64): 64 frequencies
    Q_DIM = NH * HD,           // 2048: width of q, and K of o_proj
    KV_DIM = NKV * HD,         // 1024: floats of k (or v) per position
    KV_POS_BYTES = KV_DIM * 4, // 4096: bytes of k (or v) stored per position per layer
    QKV_ROWS = Q_DIM + 2 * KV_DIM,  // q,k,v are contiguous in the file: one 4096-row matvec
    N_DEEPSTACK = 3,           // ViT feature maps added to the first three decoder layers
};

// ---- Weight row layouts. Both keep the K/32 fp16 block scales after the quantized weights. ----
//   Q4_0: [K/2 bytes of nibbles][K/32 x fp16]. In block b, byte j holds weight j (low nibble) and
//         weight j+16 (high nibble); weight = (nibble - 8) * scale.
//   Q8_0: [K x int8][K/32 x fp16]. weight = int8 * scale.
enum { BLOCK = 32, SCALE_BYTES = 2, Q4_BLOCK_BYTES = BLOCK / 2, AVX_LANES = 8, ROWS_PER_GROUP = 4 };
#define Q4_ROW_BYTES(K) ((K) / 2 + (K) / BLOCK * SCALE_BYTES)  // 2048 -> 1152, 6144 -> 3456
#define Q8_ROW_BYTES(K) ((K) + (K) / BLOCK * SCALE_BYTES)      // 2048 -> 2176
enum {
    ROW4_D = Q4_ROW_BYTES(D),    // bytes per Q4_0 row whose length is the hidden size (also o_proj: Q_DIM == D)
    ROW4_FF = Q4_ROW_BYTES(FF),  // bytes per row of down_proj
    ROW8_D = Q8_ROW_BYTES(D),    // bytes per row of the embedding / output matrix
    MAX_BLOCKS = FF / BLOCK,     // widest row (down_proj): 192 scale blocks
    PREFETCH_ROWS_AHEAD = 8,     // matvec prefetches this many rows past the current group
};

// ---- Byte offsets inside one layer. Norms first, then 7 Q4_0 matrices, each 64-byte aligned. ----
enum {
    OFF_IN_NORM = 0,                      // input RMSNorm weights, f32[2048]
    OFF_Q_NORM = OFF_IN_NORM + D * 4,     // per-head RMSNorm weights for q, f32[128]
    OFF_K_NORM = OFF_Q_NORM + HD * 4,     // per-head RMSNorm weights for k, f32[128]
    OFF_POST_NORM = OFF_K_NORM + HD * 4,  // RMSNorm weights before the MLP, f32[2048]
    OFF_QKV = OFF_POST_NORM + D * 4,      // q_proj, k_proj, v_proj back to back (0x4400)
    OFF_O = OFF_QKV + QKV_ROWS * ROW4_D,  // o_proj    [2048, 2048]
    OFF_GATE = OFF_O + D * ROW4_D,        // gate_proj [6144, 2048]
    OFF_UP = OFF_GATE + FF * ROW4_D,      // up_proj   [6144, 2048]
    OFF_DOWN = OFF_UP + FF * ROW4_D,      // down_proj [2048, 6144]
    LAYER_BYTES = OFF_DOWN + D * ROW4_FF, // one layer, also the stride in the file
};

// ---- .asmbin file header: u32 fields at the start, five u64 offsets starting at byte 0x40 ----
enum { HDR_VERSION = 4, HDR_DIM = 8, HDR_FF = 12, HDR_LAYERS = 16, HDR_FLAGS = 60, HDR_U64_AT = 0x40 };
enum { ASMBIN_VERSION = 3, FLAG_Q4_0 = 8 };
// Indices into the u64 array, in file order.
enum { H_OFF_TOKENIZER, H_OFF_EMBED, H_OFF_LAYERS, H_LAYER_STRIDE, H_OFF_FINAL_NORM };
// Tokenizer section header: u64 offsets (relative to the section) of each table.
enum { TK_BYTE_TO_TOK = 0x00, TK_TOK_OFFSETS = 0x08, TK_TOK_BYTES = 0x10, TK_MERGE_HT = 0x18 };
// BPE merge hash table: open addressing, 16-byte entries {u64 key, u32 merged_id, u32 rank}.
enum { HT_BITS = 19, HT_ENTRY_BYTES = 16, HT_OFF_MERGED = 8, HT_OFF_RANK = 12 };
#define HT_MASK ((1u << HT_BITS) - 1)      // table has 2^19 slots; slot index = hash & mask
#define HT_EMPTY_RANK 0xffffffffu          // a slot with this rank is unused
#define HT_FIB_MULT 0x9E3779B97F4A7C15ULL  // Fibonacci hashing multiplier
#define HT_SHIFT (64 - HT_BITS)             // 45: keep the top 19 bits of the product

// ---- Qwen3-VL special token ids and the chat template ----
enum {
    TOK_IM_START = 151644,    // <|im_start|>
    TOK_IM_END = 151645,      // <|im_end|>: end of turn: stop generating
    TOK_ENDOFTEXT = 151643,   // <|endoftext|>: also stops generation
    TOK_VISION_START = 151652,  // <|vision_start|>
    TOK_VISION_END = 151653,    // <|vision_end|>
    TOK_IMAGE_PAD = 151655,     // <|image_pad|>: one per merged image patch, replaced by a vision embedding
    TOK_USER = 872,           // the word "user"
    TOK_ASSISTANT = 77091,    // the word "assistant"
    TOK_NL = 198,             // "\n"
};

// The derived values must equal the numbers convert.py writes.
_Static_assert(ROW4_D == 1152 && ROW4_FF == 3456 && ROW8_D == 2176, "row strides");
_Static_assert(QKV_ROWS == 4096 && Q_DIM == D && KV_DIM == 1024 && KV_POS_BYTES == 4096, "fused QKV shape");
_Static_assert(OFF_QKV == 0x4400 && LAYER_BYTES == 28328960, "layer layout");
_Static_assert(LAYER_BYTES % 64 == 0 && OFF_O % 64 == 0 && OFF_GATE % 64 == 0 && OFF_DOWN % 64 == 0, "alignment");
_Static_assert(HT_MASK == 0x7ffff && HT_SHIFT == 45 && ROPE_PAIRS == 64 && GQA_GROUP == 2, "hash / rope / gqa");

// ---- Numeric constants ----
#define RMS_EPS 1e-6f             // added to the mean square so RMSNorm never divides by zero
#define ATTN_SCALE 0.0883883476f  // 1/sqrt(HD): scales q.k before softmax
#define ROPE_THETA 5000000.0      // text RoPE base
// Interleaved mrope: of the 64 rotation frequencies, those with i % 3 == 1 (i < 60) take the h position,
// those with i % 3 == 2 (i < 60) take the w position, all others take the t position.
enum { MROPE_INTERLEAVED_SPAN = 60, MROPE_H_PHASE = 1, MROPE_W_PHASE = 2 };
// expf (Cephes): clamp, n = round(x*log2e), r = x - n*ln2 (split hi/lo), degree-5 polynomial, scale by 2^n.
#define EXP_HI 88.0f                  // larger inputs are clamped so 2^n stays finite
#define EXP_LO (-87.0f)               // smaller inputs are clamped so the result does not underflow to garbage
#define EXP_LOG2E 1.44269502f       // log2(e), turns e^x into 2^(x*log2e)
#define EXP_LN2_HI 0.693359375f     // ln(2), high part (exactly representable)
#define EXP_LN2_LO (-2.12194440e-4f)  // ln(2) minus the high part, for extra precision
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
    const uint8_t *embed;        // Q8_0 embedding matrix [151936, 2048], also used as the output matrix
    const float *final_norm;     // RMSNorm weights applied before the output matrix, f32[2048]
    const uint32_t *byte_to_tok; // raw byte 0..255 -> its initial token id
    const uint32_t *tok_off;     // token id -> offset of its text in tok_bytes (vocab+1 entries)
    const uint8_t *tok_bytes;    // concatenated UTF-8 text of every token
    const uint8_t *ht;  // 16-byte entries: BPE merge table
} Model;

static Model M;  // the single loaded model

// exp8: e^x for one float (Cephes expf). Used for softmax and for SiLU.
// The recipe is: e^x = 2^n * e^r with n an integer and r small.
static float exp8(float x) {
    x = fminf(x, EXP_HI);                 // clamp the input range so 2^n below stays a normal float
    x = fmaxf(x, EXP_LO);
    float n = nearbyintf(x * EXP_LOG2E);  // round to nearest even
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
// It may be called in place (dst == src).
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

// h2f: convert one IEEE half-precision value (a block scale) to float using F16C.
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// ---- Matvec kernels: out[r] = W[r] . x for 4 rows at a time, so each loaded piece of x is used 4 times ----
// Per 32-weight block and lane j the kernels compute t = q[j]*x[j] + q[8+j]*x[8+j] + q[16+j]*x[16+j] + q[24+j]*x[24+j]
// and then acc[j] += t * block_scale. The scale is applied once per block, cheaper than scaling every weight.

// blk8: dot product of 32 int8 weights with 32 floats, as 8 partial sums (one per lane).
static inline __m256 blk8(const int8_t *q, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    // load 8 int8 -> sign-extend to 8 int32 -> convert to 8 floats (weights 0..7)
    __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q))));
    // same for weights 8..15
    __m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + AVX_LANES))));
    __m256 t = _mm256_fmadd_ps(b, x1, _mm256_mul_ps(a, x0));  // t = a*x0, then t += b*x1
    a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 2 * AVX_LANES))));  // 16..23
    b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 3 * AVX_LANES))));  // 24..31
    t = _mm256_fmadd_ps(a, x2, t);        // t += a*x2
    return _mm256_fmadd_ps(b, x3, t);     // t += b*x3
}

// nib8: 8 consecutive nibbles (the low 8 bytes of v, each 0..15) -> 8 floats with the zero point 8 removed.
static inline __m256 nib8(__m128i v) {
    return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(v), _mm256_set1_epi32(8)));
}

// blk4: same as blk8 for one Q4_0 block (16 bytes = 32 nibbles). Low nibbles are weights 0..15, high nibbles 16..31.
static inline __m256 blk4(const uint8_t *q, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128i v = _mm_loadu_si128((const __m128i *)q);
    __m128i lo = _mm_and_si128(v, mask);                     // weights 0..15
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);  // weights 16..31
    __m256 t = _mm256_mul_ps(nib8(lo), x0);                  // weights 0..7
    t = _mm256_fmadd_ps(nib8(_mm_srli_si128(lo, 8)), x1, t); // weights 8..15
    t = _mm256_fmadd_ps(nib8(hi), x2, t);                    // weights 16..23
    return _mm256_fmadd_ps(nib8(_mm_srli_si128(hi, 8)), x3, t);  // weights 24..31
}

// reduce4: horizontal sums of the four row accumulators into out[0..3] (optionally += old out).
static inline void reduce4(__m256 a0, __m256 a1, __m256 a2, __m256 a3, float *out, int resid) {
    // after two rounds of hadd, each 128-bit half holds one partial sum per row
    __m256 h = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
    // add the upper half to the lower half: lane r is now the full dot product of row r
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    if (resid) v = _mm_add_ps(v, _mm_loadu_ps(out));  // residual connection: add to what is already there
    _mm_storeu_ps(out, v);
}

// scales4: convert the fp16 scales of four rows to float, 8 at a time. `sc_at` is where row r's scales start.
static inline void scales4(float sc[ROWS_PER_GROUP][MAX_BLOCKS], const uint8_t *sc_at[ROWS_PER_GROUP], int nb) {
    for (int b = 0; b < nb; b += AVX_LANES)
        for (int r = 0; r < ROWS_PER_GROUP; r++)
            _mm256_store_ps(sc[r] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sc_at[r] + b * SCALE_BYTES))));
}

// mv_group4: 4 consecutive output rows of a Q4_0 matrix. W points at row 0, K is the row length in weights.
static void mv_group4(const uint8_t *W, size_t stride, int K, float *out, const float *x, int resid) {
    const uint8_t *r[ROWS_PER_GROUP] = {W, W + stride, W + 2 * stride, W + 3 * stride};
    const uint8_t *sc_at[ROWS_PER_GROUP] = {r[0] + K / 2, r[1] + K / 2, r[2] + K / 2, r[3] + K / 2};
    const uint8_t *pf = W + PREFETCH_ROWS_AHEAD * stride;  // rows we will need soon, for prefetching
    int nb = K / BLOCK;
    float sc[ROWS_PER_GROUP][MAX_BLOCKS] __attribute__((aligned(32)));
    scales4(sc, sc_at, nb);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;  // one 8-lane accumulator per row
    for (int b = 0; b < nb; b++) {
        _mm_prefetch((const char *)(pf + b * Q4_BLOCK_BYTES), _MM_HINT_T0);
        const float *xb = x + (size_t)b * BLOCK;  // this block's 32 activations, loaded once for all four rows
        __m256 x0 = _mm256_loadu_ps(xb), x1 = _mm256_loadu_ps(xb + AVX_LANES);
        __m256 x2 = _mm256_loadu_ps(xb + 2 * AVX_LANES), x3 = _mm256_loadu_ps(xb + 3 * AVX_LANES);
        size_t o = (size_t)b * Q4_BLOCK_BYTES;
        a0 = _mm256_fmadd_ps(blk4(r[0] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[0] + b), a0);
        a1 = _mm256_fmadd_ps(blk4(r[1] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[1] + b), a1);
        a2 = _mm256_fmadd_ps(blk4(r[2] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[2] + b), a2);
        a3 = _mm256_fmadd_ps(blk4(r[3] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[3] + b), a3);
    }
    reduce4(a0, a1, a2, a3, out, resid);
}

// mv_group8: the same for a Q8_0 matrix (only the output matrix uses it).
static void mv_group8(const uint8_t *W, size_t stride, int K, float *out, const float *x, int resid) {
    const uint8_t *r[ROWS_PER_GROUP] = {W, W + stride, W + 2 * stride, W + 3 * stride};
    const uint8_t *sc_at[ROWS_PER_GROUP] = {r[0] + K, r[1] + K, r[2] + K, r[3] + K};
    const uint8_t *pf = W + PREFETCH_ROWS_AHEAD * stride;
    int nb = K / BLOCK;
    float sc[ROWS_PER_GROUP][MAX_BLOCKS] __attribute__((aligned(32)));
    scales4(sc, sc_at, nb);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int b = 0; b < nb; b++) {
        size_t o = (size_t)b * BLOCK;
        _mm_prefetch((const char *)(pf + o), _MM_HINT_T0);
        __m256 x0 = _mm256_loadu_ps(x + o), x1 = _mm256_loadu_ps(x + o + AVX_LANES);
        __m256 x2 = _mm256_loadu_ps(x + o + 2 * AVX_LANES), x3 = _mm256_loadu_ps(x + o + 3 * AVX_LANES);
        a0 = _mm256_fmadd_ps(blk8((const int8_t *)r[0] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[0] + b), a0);
        a1 = _mm256_fmadd_ps(blk8((const int8_t *)r[1] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[1] + b), a1);
        a2 = _mm256_fmadd_ps(blk8((const int8_t *)r[2] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[2] + b), a2);
        a3 = _mm256_fmadd_ps(blk8((const int8_t *)r[3] + o, x0, x1, x2, x3), _mm256_broadcast_ss(sc[3] + b), a3);
    }
    reduce4(a0, a1, a2, a3, out, resid);
}

// matvec4 / matvec8: out[r] = W[r] . x for r in [0, rows) (plus the old out[r] when resid != 0).
// The work is split across threads in groups of 4 rows. Every row is computed independently with the same
// arithmetic, so the result does not depend on the thread count.
static void matvec4(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    size_t stride = Q4_ROW_BYTES(K);
#pragma omp parallel for schedule(static)
    for (int g = 0; g < rows / ROWS_PER_GROUP; g++)
        mv_group4(W + (size_t)g * ROWS_PER_GROUP * stride, stride, K, out + g * ROWS_PER_GROUP, x, resid);
}
static void matvec8(const uint8_t *W, int K, int rows, float *out, const float *x, int resid) {
    size_t stride = Q8_ROW_BYTES(K);
#pragma omp parallel for schedule(static)
    for (int g = 0; g < rows / ROWS_PER_GROUP; g++)
        mv_group8(W + (size_t)g * ROWS_PER_GROUP * stride, stride, K, out + g * ROWS_PER_GROUP, x, resid);
}

// ---- RoPE ----
// RoPE (rotary position embedding) rotates pairs of q/k values by an angle that grows with position.
static float g_freq[ROPE_PAIRS];  // rotation speed of each of the 64 pairs: theta^(-i/64)
static void rope_init(void) {
    for (int i = 0; i < ROPE_PAIRS; i++) g_freq[i] = (float)pow(ROPE_THETA, -(double)i / ROPE_PAIRS);
}
// rope_head: rotate one 128-value head in place. Element i is paired with element i+64 ("split-half"
// layout); cs[i] and sn[i] are the cosine and sine of the angle for pair i at the current position.
static void rope_head(float *u, const float *cs, const float *sn) {
    for (int i = 0; i < ROPE_PAIRS; i++) {
        float a = u[i], b = u[i + ROPE_PAIRS];  // the pair to rotate
        float na = a * cs[i] - b * sn[i];       // 2D rotation: new first element
        float nb = b * cs[i] + a * sn[i];       //              new second element
        u[i] = na;
        u[i + ROPE_PAIRS] = nb;
    }
}

// One input to the network: a token, its position on the three mrope axes, and, for an image token,
// the vision features to use instead of the token embedding.
typedef struct {
    int tok;               // token id (the embedding row, unless `img` is set)
    int pos[3];            // mrope position: t, h, w. Text tokens have t == h == w.
    const float *img;      // NULL for text; else [1 + N_DEEPSTACK][D]: embedding, then DeepStack features 0..2
} Input;

// ---- Buffers ----
static float *Kc, *Vc;  // [layer][slot][kvh][128]: KV cache (all past keys / values), allocated in main()
static size_t maxpos;   // number of slots the KV cache can hold (prompt length + tokens to generate)
// Per-token working vectors (static, so shared by all threads):
//   X residual stream; XN RMSNorm output; QKV fused q (2048) | k (1024) | v (1024); ATT attention output;
//   GATE, UP, ACT MLP intermediates
static float X[D], XN[D], QKV[QKV_ROWS], ATT[Q_DIM], GATE[FF], UP[FF], ACT[FF];
static float *LOGITS;   // one score per vocabulary entry, allocated in main()

// embed_row: X = dequantized embedding of token `tok` (weight * its block scale).
static void embed_row(int tok) {
    const uint8_t *row = M.embed + (size_t)tok * ROW8_D;       // the token's row in the embedding matrix
    const uint16_t *sc = (const uint16_t *)(row + D);          // its fp16 scales, stored after the int8 weights
    for (int b = 0; b < D / BLOCK; b++) {
        float s = h2f(sc[b]);                                  // this block's scale
        for (int j = 0; j < BLOCK; j++) X[b * BLOCK + j] = (float)(int8_t)row[b * BLOCK + j] * s;
    }
}

// attention: multi-head attention for the token stored in KV slot `slot` in layer `layer`.
// For each query head: score every cached key, softmax the scores, then average the cached values
// with those weights. Writes ATT[0 .. 2047]. Grouped-query attention: 2 query heads share each KV head.
static void attention(int layer, int slot) {
    int n = slot + 1;                                           // number of positions to attend to (0..slot)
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
                float a0[AVX_LANES], a1[AVX_LANES];  // chunks alternate between two accumulators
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

#ifdef USE_CUDA
// Layout of the model file, handed to the GPU backend (must match struct GpuLayout in gpu.cu).
struct GpuLayout {
    size_t layers, layer_stride, embed, final_norm;
    size_t in_norm, q_norm, k_norm, post_norm, qkv, o, gate, up, down;
};
extern void gpu_init(const uint8_t *model, size_t size, const struct GpuLayout *l, size_t maxpos);
extern int gpu_forward(int tok, int pos, int want_logits, const float *cs, const float *sn, const float *img);
#endif

// forward: run one input through the whole network and store its k/v in KV slot `slot`.
//   slot         index in the KV cache (0 for the first prompt token). Not the same as the rope position:
//                an image occupies many slots but advances the rope position by only max(rows, cols).
//   want_logits  non-zero for the last prompt token and every generated token
// Returns the id of the highest-scoring next token, or -1 when logits were not requested.
static int forward(const Input *in, int slot, int want_logits) {
    // mrope cos/sin for this token, one pair of values per rotation frequency.
    float cs[ROPE_PAIRS], sn[ROPE_PAIRS];
    for (int i = 0; i < ROPE_PAIRS; i++) {
        int axis = 0;  // t
        if (i < MROPE_INTERLEAVED_SPAN && i % 3 == MROPE_H_PHASE) axis = 1;       // h
        else if (i < MROPE_INTERLEAVED_SPAN && i % 3 == MROPE_W_PHASE) axis = 2;  // w
        float ang = (float)in->pos[axis] * g_freq[i];  // angle = position * frequency (rounded to float)
        cs[i] = (float)cosl((long double)ang);
        sn[i] = (float)sinl((long double)ang);
    }
#ifdef USE_CUDA
    return gpu_forward(in->tok, slot, want_logits, cs, sn, in->img);  // the whole network runs on the GPU
#endif
    if (in->img) memcpy(X, in->img, D * sizeof(float));  // an image token enters as its vision embedding
    else embed_row(in->tok);                             // X = embedding of the input token
    for (int l = 0; l < NL; l++) {                       // the 28 transformer layers
        // Locate this layer's weights inside the file image.
        const uint8_t *L = M.layers + (size_t)l * M.layer_stride;
        const float *in_norm = (const float *)(L + OFF_IN_NORM);
        const float *q_norm = (const float *)(L + OFF_Q_NORM);
        const float *k_norm = (const float *)(L + OFF_K_NORM);
        const float *post_norm = (const float *)(L + OFF_POST_NORM);

        // --- Attention block ---
        rmsnorm(XN, X, in_norm, D);                    // XN = norm(X)
        matvec4(L + OFF_QKV, D, QKV_ROWS, QKV, XN, 0); // QKV = [q | k | v] projections in one pass
        for (int h = 0; h < NH; h++) {                 // each q head: normalize, then rotate by position
            rmsnorm(QKV + h * HD, QKV + h * HD, q_norm, HD);
            rope_head(QKV + h * HD, cs, sn);
        }
        float *kk = QKV + Q_DIM, *vv = QKV + Q_DIM + KV_DIM;  // k and v follow q in QKV
        for (int h = 0; h < NKV; h++) {                // each k head: normalize, then rotate (v is not rotated)
            rmsnorm(kk + h * HD, kk + h * HD, k_norm, HD);
            rope_head(kk + h * HD, cs, sn);
        }
        memcpy(Kc + ((size_t)l * maxpos + slot) * KV_DIM, kk, KV_POS_BYTES);  // store this position's k ...
        memcpy(Vc + ((size_t)l * maxpos + slot) * KV_DIM, vv, KV_POS_BYTES);  // ... and v in the cache
        attention(l, slot);                            // ATT = attention over slots 0..slot
        matvec4(L + OFF_O, Q_DIM, D, X, ATT, 1);       // X += o_proj(ATT)  (resid = 1 adds into X)

        // --- MLP block (SwiGLU) ---
        rmsnorm(XN, X, post_norm, D);                  // XN = norm(X)
        matvec4(L + OFF_GATE, D, FF, GATE, XN, 0);     // GATE = gate_proj(XN)
        matvec4(L + OFF_UP, D, FF, UP, XN, 0);         // UP   = up_proj(XN)
        for (int i = 0; i < FF; i++) {
            float g = GATE[i];
            ACT[i] = (g / (exp8(-g) + 1.0f)) * UP[i];  // SiLU(g) = g * sigmoid(g), times the up projection
        }
        matvec4(L + OFF_DOWN, FF, D, X, ACT, 1);       // X += down_proj(ACT)

        // --- DeepStack: image tokens get a ViT feature map added after each of the first three layers ---
        if (in->img && l < N_DEEPSTACK)
            for (int i = 0; i < D; i++) X[i] += in->img[(size_t)(1 + l) * D + i];
    }
    if (!want_logits) return -1;                       // prompt token that only needed to fill the KV cache
    rmsnorm(XN, X, M.final_norm, D);                   // final norm
    matvec8(M.embed, D, VOCAB, LOGITS, XN, 0);         // logits[v] = embedding_row(v) . XN (tied output matrix)
    int best = 0;
    for (int i = 1; i < VOCAB; i++)                    // argmax over the whole vocabulary, lowest index wins ties
        if (LOGITS[i] > LOGITS[best]) best = i;
    return best;
}

// =====================================================================================================
// Vision encoder (Qwen3-VL ViT). Weights come from the .vitbin file written by convert.py and are expanded
// from bf16 to f32 at load time. Everything is computed in f32 with plain blocked GEMMs.
// =====================================================================================================
enum {
    V_DIM = 1024,        // ViT hidden size
    V_HEADS = 16,        // ViT attention heads
    V_HD = V_DIM / V_HEADS,   // 64
    V_FF = 4096,         // ViT MLP width
    V_DEPTH = 24,        // ViT blocks
    V_PATCH = 16,        // pixels per patch side
    V_MERGE = 2,         // patches merged 2x2 into one LLM token
    V_MERGE_DIM = V_DIM * V_MERGE * V_MERGE,  // 4096: width of one merged token before the merger MLP
    V_POS_SIDE = 48,     // learned position table is 48 x 48
    V_PATCH_PIX = 3 * V_PATCH * V_PATCH,  // 768: input values per patch (the two temporal frames are folded)
    V_ROT_PAIRS = V_HD / 2,   // 32 rotated pairs per head: 16 for the row position, 16 for the column
    V_ROT_FREQS = V_ROT_PAIRS / 2,
    IMG_FACTOR = V_PATCH * V_MERGE,  // image sides must be a multiple of 32
};
#define V_ROPE_THETA 10000.0
#define V_LN_EPS 1e-6f
#define V_ATTN_SCALE 0.125f   // 1/sqrt(64)
static const int V_DEEPSTACK_AFTER[N_DEEPSTACK] = {5, 11, 17};  // ViT blocks whose output feeds DeepStack

// Tensor order in the .vitbin file. Must match vision_tensor_list() in convert.py.
enum { VT_PATCH_W, VT_PATCH_B, VT_POS, VT_BLOCKS, VT_PER_BLOCK = 12,
       VT_MERGERS = VT_BLOCKS + V_DEPTH * VT_PER_BLOCK, VT_PER_MERGER = 6, VT_COUNT = VT_MERGERS + 4 * VT_PER_MERGER };

typedef struct { float *ln1w, *ln1b, *qkvw, *qkvb, *projw, *projb, *ln2w, *ln2b, *fc1w, *fc1b, *fc2w, *fc2b; } VitBlock;
typedef struct { float *nw, *nb, *fc1w, *fc1b, *fc2w, *fc2b; int norm_n; } VitMerger;
static struct {
    float *patch_w, *patch_b, *pos;  // patch_w: [1024][768]
    VitBlock blk[V_DEPTH];
    VitMerger merger;                // final merger: LayerNorm over 1024, then 2x2 merge
    VitMerger deep[N_DEEPSTACK];     // DeepStack mergers: 2x2 merge, then LayerNorm over 4096
} V;

// load_vit: read the .vitbin file and expand every tensor to f32.
static int load_vit(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    struct { char magic[4]; uint32_t n; } h;
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "QVIT", 4) || h.n != VT_COUNT) {
        fprintf(stderr, "%s: not a Qwen3-VL-2B .vitbin (expected %d tensors)\n", path, (int)VT_COUNT);
        return -1;
    }
    uint64_t ent[VT_COUNT][2];  // {file offset, element count} per tensor
    if (fread(ent, sizeof ent, 1, f) != 1) { perror(path); return -1; }
    float *t[VT_COUNT];
    for (int i = 0; i < VT_COUNT; i++) {
        uint16_t *raw = malloc(ent[i][1] * 2);
        t[i] = malloc(ent[i][1] * sizeof(float));
        if (fseek(f, (long)ent[i][0], SEEK_SET) || fread(raw, 2, ent[i][1], f) != ent[i][1]) { perror(path); return -1; }
        for (uint64_t j = 0; j < ent[i][1]; j++) { uint32_t u = (uint32_t)raw[j] << 16; memcpy(&t[i][j], &u, 4); }  // bf16 -> f32
        free(raw);
    }
    fclose(f);
    // The patch embedding is a Conv3d over 2 frames. A still image repeats its frame, so the two kernel
    // slices act on identical pixels and can be added into one 768-wide slice.
    V.patch_w = malloc((size_t)V_DIM * V_PATCH_PIX * sizeof(float));
    for (int o = 0; o < V_DIM; o++)
        for (int c = 0; c < 3; c++)
            for (int p = 0; p < V_PATCH * V_PATCH; p++)
                V.patch_w[(size_t)o * V_PATCH_PIX + c * V_PATCH * V_PATCH + p] =
                    t[VT_PATCH_W][(size_t)o * 2 * V_PATCH_PIX + c * 2 * V_PATCH * V_PATCH + p] +
                    t[VT_PATCH_W][(size_t)o * 2 * V_PATCH_PIX + c * 2 * V_PATCH * V_PATCH + V_PATCH * V_PATCH + p];
    free(t[VT_PATCH_W]);
    V.patch_b = t[VT_PATCH_B];
    V.pos = t[VT_POS];
    for (int b = 0; b < V_DEPTH; b++) {
        float **p = &t[VT_BLOCKS + b * VT_PER_BLOCK];
        V.blk[b] = (VitBlock){p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]};
    }
    for (int m = 0; m < 4; m++) {
        float **p = &t[VT_MERGERS + m * VT_PER_MERGER];
        VitMerger vm = {p[0], p[1], p[2], p[3], p[4], p[5], m == 0 ? V_DIM : V_MERGE_DIM};
        if (m == 0) V.merger = vm; else V.deep[m - 1] = vm;
    }
    return 0;
}

// gemm: C[i][j] (+)= sum_k A[i][k] * W[j][k] + bias[j] for i < N, j < M. A is [N][K], W is [M][K], C is [N][M].
// With accumulate the result is added to what C holds (residual connection) instead of replacing it.
// M must be a multiple of 2 and K of 8. A 4x2 register tile reuses every loaded vector 2 or 4 times.
static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
enum { GEMM_IB = 32, GEMM_JB = 64 };  // tile of C handled by one thread task: A rows are reused across the JB columns
static void gemm(float *C, const float *A, int N, int K, const float *W, int M, const float *bias, int accumulate) {
    int nib = (N + GEMM_IB - 1) / GEMM_IB, njb = M / GEMM_JB;
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int ib = 0; ib < nib; ib++)
        for (int jb = 0; jb < njb; jb++)
            for (int i = ib * GEMM_IB; i < N && i < (ib + 1) * GEMM_IB; i += 4)
                for (int j = jb * GEMM_JB; j < (jb + 1) * GEMM_JB; j += 2) {
                    const float *a[4], *w0 = W + (size_t)j * K, *w1 = w0 + K;
                    for (int r = 0; r < 4; r++) a[r] = A + (size_t)(i + r < N ? i + r : N - 1) * K;  // tail rows repeat the last row
                    __m256 c[4][2] = {{_mm256_setzero_ps(), _mm256_setzero_ps()}, {_mm256_setzero_ps(), _mm256_setzero_ps()},
                                      {_mm256_setzero_ps(), _mm256_setzero_ps()}, {_mm256_setzero_ps(), _mm256_setzero_ps()}};
                    for (int k = 0; k < K; k += AVX_LANES) {
                        __m256 v0 = _mm256_loadu_ps(w0 + k), v1 = _mm256_loadu_ps(w1 + k);
                        for (int r = 0; r < 4; r++) {
                            __m256 av = _mm256_loadu_ps(a[r] + k);
                            c[r][0] = _mm256_fmadd_ps(av, v0, c[r][0]);
                            c[r][1] = _mm256_fmadd_ps(av, v1, c[r][1]);
                        }
                    }
                    for (int r = 0; r < 4 && i + r < N; r++) {
                        float *o = C + (size_t)(i + r) * M + j;
                        float s0 = hsum(c[r][0]) + (bias ? bias[j] : 0.0f), s1 = hsum(c[r][1]) + (bias ? bias[j + 1] : 0.0f);
                        o[0] = accumulate ? o[0] + s0 : s0;
                        o[1] = accumulate ? o[1] + s1 : s1;
                    }
                }
}

// layernorm: y = (x - mean) / sqrt(var + eps) * w + b over n values, for each of N rows.
static void layernorm(float *dst, const float *src, const float *w, const float *b, int N, int n) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < N; r++) {
        const float *x = src + (size_t)r * n;
        float *y = dst + (size_t)r * n;
        float mean = 0.0f, var = 0.0f;
        for (int i = 0; i < n; i++) mean += x[i];
        mean /= n;
        for (int i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
        float inv = 1.0f / sqrtf(var / n + V_LN_EPS);
        for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

// vit_rope: rotate one 64-value head. Pair d (0..31) is (u[d], u[d+32]); pairs 0..15 turn with the row
// position and pairs 16..31 with the column position, using cos/sin tables of 32 entries per patch.
static void vit_rope(float *u, const float *cs, const float *sn) {
    for (int d = 0; d < V_ROT_PAIRS; d++) {
        float a = u[d], b = u[d + V_ROT_PAIRS];
        u[d] = a * cs[d] - b * sn[d];
        u[d + V_ROT_PAIRS] = b * cs[d] + a * sn[d];
    }
}

// vit_attention: full (non-causal) multi-head attention over all N patches, QKV is [N][3][heads][64].
static void vit_attention(float *out, const float *qkv, int N) {
    int stride = 3 * V_DIM;
#pragma omp parallel
    {
        float *sc = malloc((size_t)N * sizeof(float));
#pragma omp for collapse(2) schedule(static)
        for (int h = 0; h < V_HEADS; h++)
            for (int i = 0; i < N; i++) {
                const float *q = qkv + (size_t)i * stride + h * V_HD;
                float mx = -INFINITY;
                for (int j = 0; j < N; j++) {
                    const float *k = qkv + (size_t)j * stride + V_DIM + h * V_HD;
                    __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(q), _mm256_loadu_ps(k));
                    for (int d = AVX_LANES; d < V_HD; d += AVX_LANES)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), acc);
                    sc[j] = hsum(acc) * V_ATTN_SCALE;
                    mx = fmaxf(mx, sc[j]);
                }
                float sum = 0.0f;
                for (int j = 0; j < N; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                float *o = out + (size_t)i * V_DIM + h * V_HD;
                __m256 acc[V_HD / AVX_LANES];
                for (int d = 0; d < V_HD / AVX_LANES; d++) acc[d] = _mm256_setzero_ps();
                for (int j = 0; j < N; j++) {
                    const float *v = qkv + (size_t)j * stride + 2 * V_DIM + h * V_HD;
                    __m256 w = _mm256_set1_ps(sc[j] / sum);
                    for (int d = 0; d < V_HD / AVX_LANES; d++) acc[d] = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + d * AVX_LANES), acc[d]);
                }
                for (int d = 0; d < V_HD / AVX_LANES; d++) _mm256_storeu_ps(o + d * AVX_LANES, acc[d]);
            }
        free(sc);
    }
}

// gelu_tanh: the tanh approximation, used inside the ViT blocks. gelu_exact: erf form, used by the mergers.
static inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
static inline float gelu_exact(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

// vit_merge: tokens of one 2x2 block are 4 consecutive rows of H, so reshaping [N][1024] to [N/4][4096] is free.
// A merger is LayerNorm, Linear(4096, 4096), GELU, Linear(4096, 2048). The final merger normalizes per patch
// before merging (norm_n = 1024); the DeepStack mergers normalize the merged 4096-vector (norm_n = 4096).
// Writes out[token][0..2047] with row stride `out_stride`.
static void vit_merge(const VitMerger *m, const float *H, int N, float *out, int out_stride) {
    int T = N / (V_MERGE * V_MERGE);
    float *nrm = malloc((size_t)N * V_DIM * sizeof(float)), *mid = malloc((size_t)T * V_MERGE_DIM * sizeof(float));
    layernorm(nrm, H, m->nw, m->nb, N * V_DIM / m->norm_n, m->norm_n);
    gemm(mid, nrm, T, V_MERGE_DIM, m->fc1w, V_MERGE_DIM, m->fc1b, 0);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < T * V_MERGE_DIM; i++) mid[i] = gelu_exact(mid[i]);
    float *res = malloc((size_t)T * D * sizeof(float));
    gemm(res, mid, T, V_MERGE_DIM, m->fc2w, D, m->fc2b, 0);
    for (int t = 0; t < T; t++) memcpy(out + (size_t)t * out_stride, res + (size_t)t * D, D * sizeof(float));
    free(nrm); free(mid); free(res);
}

// vit_encode: rgb is H x W x 3 floats already normalized to [-1, 1] (H, W multiples of 32).
// Writes out[token][4][2048] for every merged token (row-major over the (H/32) x (W/32) grid):
// slot 0 is the embedding that replaces <|image_pad|>, slots 1..3 are the DeepStack features.
static void vit_encode(const float *rgb, int H, int W, float *out) {
    int gh = H / V_PATCH, gw = W / V_PATCH, N = gh * gw;
    float *X0 = malloc((size_t)N * V_DIM * sizeof(float)), *XN0 = malloc((size_t)N * V_DIM * sizeof(float));
    float *qkv = malloc((size_t)N * 3 * V_DIM * sizeof(float)), *att = malloc((size_t)N * V_DIM * sizeof(float));
    float *mlp = malloc((size_t)N * V_FF * sizeof(float));
    float *patches = malloc((size_t)N * V_PATCH_PIX * sizeof(float));
    float *cs = malloc((size_t)N * V_ROT_PAIRS * sizeof(float)), *sn = malloc((size_t)N * V_ROT_PAIRS * sizeof(float));
    int *row = malloc(N * sizeof(int)), *col = malloc(N * sizeof(int));
    // Patch order follows the 2x2 merge blocks: (block row, block col, row in block, col in block).
    for (int n = 0, br = 0; br < gh / V_MERGE; br++)
        for (int bc = 0; bc < gw / V_MERGE; bc++)
            for (int ir = 0; ir < V_MERGE; ir++)
                for (int ic = 0; ic < V_MERGE; ic++, n++) { row[n] = br * V_MERGE + ir; col[n] = bc * V_MERGE + ic; }
    // Patch values: channel-major, then pixel row, then pixel column inside the 16x16 patch.
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++)
        for (int c = 0; c < 3; c++)
            for (int py = 0; py < V_PATCH; py++)
                for (int px = 0; px < V_PATCH; px++)
                    patches[(size_t)n * V_PATCH_PIX + c * V_PATCH * V_PATCH + py * V_PATCH + px] =
                        rgb[((size_t)(row[n] * V_PATCH + py) * W + col[n] * V_PATCH + px) * 3 + c];
    gemm(X0, patches, N, V_PATCH_PIX, V.patch_w, V_DIM, V.patch_b, 0);
    // Learned position embedding: bilinear resample of the 48x48 table to the gh x gw grid (align_corners).
#pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        float fy = gh > 1 ? row[n] * (float)(V_POS_SIDE - 1) / (gh - 1) : 0.0f;
        float fx = gw > 1 ? col[n] * (float)(V_POS_SIDE - 1) / (gw - 1) : 0.0f;
        int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
        int y1 = y0 + 1 < V_POS_SIDE ? y0 + 1 : V_POS_SIDE - 1, x1 = x0 + 1 < V_POS_SIDE ? x0 + 1 : V_POS_SIDE - 1;
        float wy = fy - y0, wx = fx - x0;
        const float *p00 = V.pos + (size_t)(y0 * V_POS_SIDE + x0) * V_DIM, *p01 = V.pos + (size_t)(y0 * V_POS_SIDE + x1) * V_DIM;
        const float *p10 = V.pos + (size_t)(y1 * V_POS_SIDE + x0) * V_DIM, *p11 = V.pos + (size_t)(y1 * V_POS_SIDE + x1) * V_DIM;
        for (int d = 0; d < V_DIM; d++)
            X0[(size_t)n * V_DIM + d] += (1 - wy) * (1 - wx) * p00[d] + (1 - wy) * wx * p01[d] + wy * (1 - wx) * p10[d] + wy * wx * p11[d];
    }
    // Rotary tables: pairs 0..15 use the row, pairs 16..31 the column, frequency 10000^(-2j/32).
    for (int n = 0; n < N; n++)
        for (int d = 0; d < V_ROT_PAIRS; d++) {
            float inv = (float)pow(V_ROPE_THETA, -(double)(2 * (d % V_ROT_FREQS)) / V_ROT_PAIRS);
            float ang = (float)(d < V_ROT_FREQS ? row[n] : col[n]) * inv;
            cs[(size_t)n * V_ROT_PAIRS + d] = cosf(ang);
            sn[(size_t)n * V_ROT_PAIRS + d] = sinf(ang);
        }
    int next_deep = 0;
    for (int b = 0; b < V_DEPTH; b++) {
        const VitBlock *w = &V.blk[b];
        layernorm(XN0, X0, w->ln1w, w->ln1b, N, V_DIM);
        gemm(qkv, XN0, N, V_DIM, w->qkvw, 3 * V_DIM, w->qkvb, 0);
#pragma omp parallel for collapse(2) schedule(static)
        for (int n = 0; n < N; n++)
            for (int h = 0; h < V_HEADS; h++) {
                vit_rope(qkv + (size_t)n * 3 * V_DIM + h * V_HD, cs + (size_t)n * V_ROT_PAIRS, sn + (size_t)n * V_ROT_PAIRS);          // q
                vit_rope(qkv + (size_t)n * 3 * V_DIM + V_DIM + h * V_HD, cs + (size_t)n * V_ROT_PAIRS, sn + (size_t)n * V_ROT_PAIRS);  // k
            }
        vit_attention(att, qkv, N);
        gemm(X0, att, N, V_DIM, w->projw, V_DIM, w->projb, 1);      // X += proj(attention)
        layernorm(XN0, X0, w->ln2w, w->ln2b, N, V_DIM);
        gemm(mlp, XN0, N, V_DIM, w->fc1w, V_FF, w->fc1b, 0);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)N * V_FF; i++) mlp[i] = gelu_tanh(mlp[i]);
        gemm(X0, mlp, N, V_FF, w->fc2w, V_DIM, w->fc2b, 1);         // X += mlp(norm(X))
        if (next_deep < N_DEEPSTACK && b == V_DEEPSTACK_AFTER[next_deep]) {
            vit_merge(&V.deep[next_deep], X0, N, out + (size_t)(1 + next_deep) * D, (1 + N_DEEPSTACK) * D);
            next_deep++;
        }
    }
    vit_merge(&V.merger, X0, N, out, (1 + N_DEEPSTACK) * D);
    free(X0); free(XN0); free(qkv); free(att); free(mlp); free(patches); free(cs); free(sn); free(row); free(col);
}

// read_ppm: load a binary PPM (P6, 8 bit) and return H x W x 3 floats normalized the way the model expects:
// (v / 255 - 0.5) / 0.5. Use tools/to_ppm.py to resize any image to a multiple of 32 on each side.
static float *read_ppm(const char *path, int *H, int *W) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    int maxv = 0;
    if (fscanf(f, "P6 %d %d %d", W, H, &maxv) != 3 || maxv != 255 || fgetc(f) == EOF) {
        fprintf(stderr, "%s: need a binary P6 PPM with maxval 255\n", path);
        return NULL;
    }
    if (*W % IMG_FACTOR || *H % IMG_FACTOR || *W < IMG_FACTOR || *H < IMG_FACTOR) {
        fprintf(stderr, "%s: size %dx%d must be a multiple of %d (see tools/to_ppm.py)\n", path, *W, *H, IMG_FACTOR);
        return NULL;
    }
    size_t n = (size_t)*W * *H * 3;
    uint8_t *raw = malloc(n);
    float *img = malloc(n * sizeof(float));
    if (fread(raw, 1, n, f) != n) { fprintf(stderr, "%s: truncated\n", path); return NULL; }
    for (size_t i = 0; i < n; i++) img[i] = (raw[i] * (1.0f / 255.0f) - 0.5f) / 0.5f;
    free(raw);
    fclose(f);
    return img;
}

// tokenize: turn the user prompt into token ids wrapped in the Qwen3-VL chat template, written to `out`.
// With an image (n_img > 0) the user turn starts with <|vision_start|> <|image_pad|> x n_img <|vision_end|>.
// Returns the number of ids. The result is:
//   <|im_start|> user \n  [vision]  [BPE(prompt)]  <|im_end|> \n <|im_start|> assistant \n
// BPE (byte-pair encoding): start with one token per byte, then repeatedly merge the adjacent pair
// that has the lowest merge rank in the table, until no pair in the sequence can be merged.
static int tokenize(const char *prompt, int n_img, int32_t *out) {
    int n = 0;                          // how many ids are in `out` so far
    out[n++] = TOK_IM_START;            // template prefix: <|im_start|>user\n
    out[n++] = TOK_USER;
    out[n++] = TOK_NL;
    if (n_img > 0) {
        out[n++] = TOK_VISION_START;
        for (int i = 0; i < n_img; i++) out[n++] = TOK_IMAGE_PAD;
        out[n++] = TOK_VISION_END;
    }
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

// load_model: read the whole .asmbin into an anonymous huge-page buffer and fill in M. Returns the size or 0.
static size_t load_model(const char *path) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); return 0; }
    // Anonymous MADV_HUGEPAGE buffer filled with pread, not a file mmap. Size rounded up to 2 MiB pages.
    size_t sz = (size_t)st.st_size, cap = (sz + HUGEPAGE_BYTES - 1) & ~((size_t)HUGEPAGE_BYTES - 1);
    uint8_t *buf = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 0; }
    madvise(buf, cap, MADV_HUGEPAGE);              // ask the kernel for huge pages: fewer TLB misses
    for (size_t off = 0; off < sz;) {              // copy the file into the buffer, 16 MiB at a time
        ssize_t r = pread(fd, buf + off, sz - off < PREAD_CHUNK ? sz - off : PREAD_CHUNK, off);
        if (r <= 0) { perror("pread"); return 0; }
        off += (size_t)r;
    }
    const uint32_t *h32 = (const uint32_t *)buf;
    if (memcmp(buf, "ASML", 4) || h32[HDR_VERSION / 4] != ASMBIN_VERSION || !(h32[HDR_FLAGS / 4] & FLAG_Q4_0) ||
        h32[HDR_DIM / 4] != D || h32[HDR_FF / 4] != FF || h32[HDR_LAYERS / 4] != NL) {
        fprintf(stderr, "%s: not a Qwen3-VL-2B Q4_0 .asmbin v3 (run convert.py)\n", path);
        return 0;
    }
    M.base = buf;
    const uint64_t *hdr = (const uint64_t *)(M.base + HDR_U64_AT);
    if (hdr[H_LAYER_STRIDE] != LAYER_BYTES) { fprintf(stderr, "%s: unexpected layer stride\n", path); return 0; }
    const uint8_t *tk = M.base + hdr[H_OFF_TOKENIZER];
    M.embed = M.base + hdr[H_OFF_EMBED];
    M.layers = M.base + hdr[H_OFF_LAYERS];
    M.layer_stride = hdr[H_LAYER_STRIDE];
    M.final_norm = (const float *)(M.base + hdr[H_OFF_FINAL_NORM]);
    M.byte_to_tok = (const uint32_t *)(tk + *(const uint64_t *)(tk + TK_BYTE_TO_TOK));
    M.tok_off = (const uint32_t *)(tk + *(const uint64_t *)(tk + TK_TOK_OFFSETS));
    M.tok_bytes = tk + *(const uint64_t *)(tk + TK_TOK_BYTES);
    M.ht = tk + *(const uint64_t *)(tk + TK_MERGE_HT);
    return sz;
}

int main(int argc, char **argv) {
    const char *model = NULL, *vit = NULL, *image = NULL, *dump_vision = NULL, *prompt = "";  // -m, -v, --image, --dump-vision, -p
    int n_gen = DEFAULT_N_GEN, threads = DEFAULT_THREADS, print_tokens = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];           // language model file
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) vit = argv[++i];        // vision tower file
        else if (!strcmp(argv[i], "--image") && i + 1 < argc) image = argv[++i]; // image (PPM)
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];     // prompt text
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);    // max new tokens
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);  // threads
        else if (!strcmp(argv[i], "--print-tokens")) print_tokens = 1;           // print ids to stderr
        else if (!strcmp(argv[i], "--dump-vision") && i + 1 < argc) dump_vision = argv[++i];  // raw f32 vision features
    }
    if (!model || (image && !vit)) {
        fprintf(stderr, "usage: %s -m model.asmbin [-v model.vitbin --image img.ppm] -p prompt [-n N] [-t T] [--print-tokens] [--dump-vision f]\n", argv[0]);
        return 2;
    }
    if (!getenv("GOMP_SPINCOUNT")) {  // libgomp reads these at load time: re-exec with spin-wait barriers
        setenv("GOMP_SPINCOUNT", SPIN_COUNT, 1);   // wait by spinning instead of sleeping between parallel regions
        setenv("OMP_WAIT_POLICY", "active", 1);
        setenv("OMP_PROC_BIND", "spread", 1);      // spread threads over the machine's cores
        execv("/proc/self/exe", argv);             // restart this program so the settings take effect
    }
    omp_set_num_threads(threads);
    size_t model_size = load_model(model);
    if (!model_size) return 1;
    (void)model_size;  // only the CUDA build uploads the file
    rope_init();                                                   // precompute the RoPE frequencies

    // Encode the image first: its token count decides the prompt layout.
    float *IMG = NULL;                 // [merged tokens][4][2048] vision features
    int n_img = 0, grid_h = 0, grid_w = 0;  // merged-token grid
    double v0 = now_ms();
    if (image) {
        int H, W;
        float *rgb = read_ppm(image, &H, &W);
        if (!rgb || load_vit(vit)) return 1;
        grid_h = H / IMG_FACTOR;
        grid_w = W / IMG_FACTOR;
        n_img = grid_h * grid_w;
        IMG = malloc((size_t)n_img * (1 + N_DEEPSTACK) * D * sizeof(float));
        vit_encode(rgb, H, W, IMG);
        free(rgb);
        if (dump_vision) {  // [tokens][4][2048] float32, for comparing against tools/reference.py --dump-vision
            FILE *df = fopen(dump_vision, "wb");
            if (!df || fwrite(IMG, sizeof(float), (size_t)n_img * (1 + N_DEEPSTACK) * D, df) != (size_t)n_img * (1 + N_DEEPSTACK) * D) {
                perror(dump_vision);
                return 1;
            }
            fclose(df);
        }
    }
    double v1 = now_ms();

    int32_t *ptoks = malloc(sizeof(int32_t) * (strlen(prompt) + n_img + 64));  // prompt ids (at most one per byte + template)
    int np = tokenize(prompt, n_img, ptoks);                       // np = prompt length in tokens
    Input *pin = calloc(np, sizeof(Input));                        // per-token position and vision features
    int cur = 0, img_k = 0;                                        // next rope position, index among image tokens
    for (int i = 0; i < np; i++) {
        pin[i].tok = ptoks[i];
        if (ptoks[i] == TOK_IMAGE_PAD) {
            // An image token sits on a grid: t is the position where the image starts, h and w count rows and
            // columns from there. After the image the position advances by max(rows, cols), not by the token count.
            int start = img_k == 0 ? cur : pin[i - 1].pos[0];
            pin[i].pos[0] = start;
            pin[i].pos[1] = start + img_k / grid_w;
            pin[i].pos[2] = start + img_k % grid_w;
            pin[i].img = IMG + (size_t)img_k * (1 + N_DEEPSTACK) * D;
            if (++img_k == n_img) cur = start + (grid_h > grid_w ? grid_h : grid_w);
        } else {
            pin[i].pos[0] = pin[i].pos[1] = pin[i].pos[2] = cur++;
        }
    }
    maxpos = (size_t)np + (size_t)n_gen + 1;                       // KV cache must hold the prompt and everything generated
    Kc = calloc(NL * maxpos * KV_DIM, sizeof(float));              // zero-initialized keys, all layers
    Vc = calloc(NL * maxpos * KV_DIM, sizeof(float));              // zero-initialized values, all layers
    LOGITS = malloc(sizeof(float) * VOCAB);
#ifdef USE_CUDA
    struct GpuLayout lay = {(size_t)(M.layers - M.base), M.layer_stride, (size_t)(M.embed - M.base),
                            (size_t)((const uint8_t *)M.final_norm - M.base), OFF_IN_NORM, OFF_Q_NORM,
                            OFF_K_NORM, OFF_POST_NORM, OFF_QKV, OFF_O, OFF_GATE, OFF_UP, OFF_DOWN};
    gpu_init(M.base, model_size, &lay, maxpos);                    // upload the model, allocate the GPU KV cache
#endif
    int32_t *gen = malloc(sizeof(int32_t) * (n_gen + 1));          // generated ids

    // Prefill: feed every prompt token through the network. Only the last one needs logits;
    // its result is the first generated token.
    double t0 = now_ms();
    int tok = -1;
    for (int i = 0; i < np; i++) tok = forward(&pin[i], i, i == np - 1);
    double t1 = now_ms();

    // Decode: print the current token, then feed it back in to get the next, until an end-of-turn
    // token or n_gen tokens. Generated tokens are text: their three positions are equal and keep counting.
    int ng = 0, slot = np;  // generated count, next KV slot
    double d0 = now_ms();
    while (tok != TOK_IM_END && tok != TOK_ENDOFTEXT) {
        gen[ng++] = tok;                                           // remember the id
        uint32_t a = M.tok_off[tok], b = M.tok_off[tok + 1];       // its text is tok_bytes[a .. b)
        fwrite(M.tok_bytes + a, 1, b - a, stdout);                 // stream the token's text immediately
        fflush(stdout);
        if (ng >= n_gen) break;                                    // reached the -n limit
        Input next = {.tok = tok, .pos = {cur, cur, cur}};
        cur++;
        tok = forward(&next, slot++, 1);                           // run this token to get the next one
    }
    double d1 = now_ms();
    fputc('\n', stdout);         // end the answer line
    if (print_tokens) {          // --print-tokens: ids on stderr, used by the verification script
        print_ids("PROMPT_TOKENS:", ptoks, np);
        print_ids("GEN_TOKENS:", gen, ng);
    }
    // Timing summary on stderr (stdout carries only the answer).
    if (image) fprintf(stderr, "[engine] vision : %d tok in %.2f ms\n", n_img, v1 - v0);
    fprintf(stderr, "[engine] prefill: %d tok in %.2f ms (%.2f tok/s)\n", np, t1 - t0, np / ((t1 - t0) / 1e3));
    fprintf(stderr, "[engine] decode : %d tok in %.2f ms (%.2f tok/s, threads=%d)\n", ng, d1 - d0,
            ng / ((d1 - d0) / 1e3), threads);
    return 0;
}
