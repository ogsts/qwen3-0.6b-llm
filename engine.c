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

enum { D = 1024, NH = 16, NKV = 8, HD = 128, NL = 28, FF = 3072, VOCAB = 151936 };
enum { QKV_ROWS = 4096, ROW1K = 1088, ROW2K = 2176, ROW3K = 3264 };
#define EOS1 151645
#define EOS2 151643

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
    x = fminf(x, 88.0f);
    x = fmaxf(x, -87.0f);
    float n = nearbyintf(x * 1.44269502f);               // 0x3fb8aa3b, vroundps mode 0
    x = fmaf(-n, 0.693359375f, x);                       // 0x3f318000
    x = fmaf(-n, -2.12194440e-4f, x);                    // 0xb95e8083
    float p = 1.9875691500e-4f;
    p = fmaf(p, x, 1.3981999507e-3f);
    p = fmaf(p, x, 8.3334519073e-3f);
    p = fmaf(p, x, 4.1665795894e-2f);
    p = fmaf(p, x, 1.6666665459e-1f);
    p = fmaf(p, x, 5.0000001201e-1f);
    p = fmaf(p, x * x, x);
    p += 1.0f;
    int32_t e = ((int32_t)lrintf(n) + 127) << 23;
    float s;
    memcpy(&s, &e, 4);
    return p * s;
}

// ---- RMSNORM (0x401020): 8 lane FMA accumulation of x^2, then lane-reduce ----
static void rmsnorm(float *dst, const float *src, const float *w, int n) {
    float acc[8] = {0};
    for (int i = 0; i < n; i += 8)
        for (int j = 0; j < 8; j++) acc[j] = fmaf(src[i + j], src[i + j], acc[j]);
    float v[4];
    for (int j = 0; j < 4; j++) v[j] = acc[j] + acc[j + 4];
    float s = (v[0] + v[2]) + (v[1] + v[3]);
    float inv = 1.0f / sqrtf(s / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) dst[i] = (inv * src[i]) * w[i];
}

static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// ---- MV (0x401180): Q8_0 x f32 matvec, 4 rows per group, same arithmetic order as the original.
// Per 32-wide block and lane j: t = q[j]*x[j]; t = fma(q[8+j],x[8+j],t); ... (3 fmas); acc[j] = fma(t, scale_b, acc[j]).
// Rows reduce as ((e0+e1)+(e2+e3)) + ((e4+e5)+(e6+e7)) via 3x hadd + extract, then optional residual add.
static inline __m256 blk(const int8_t *q, __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q))));
    __m256 b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 8))));
    __m256 t = _mm256_fmadd_ps(b, x1, _mm256_mul_ps(a, x0));
    a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 16))));
    b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 24))));
    t = _mm256_fmadd_ps(a, x2, t);
    return _mm256_fmadd_ps(b, x3, t);
}

static void mv_group(const uint8_t *W, size_t stride, int K, float *out, const float *x, int resid) {
    const uint8_t *r0 = W, *r1 = W + stride, *r2 = W + 2 * stride, *r3 = W + 3 * stride;
    const uint8_t *pf = W + 8 * stride;
    int nb = K / 32;
    float sc[4][96] __attribute__((aligned(32)));
    for (int b = 0; b < nb; b += 8) {
        _mm256_store_ps(sc[0] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r0 + K + b * 2))));
        _mm256_store_ps(sc[1] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r1 + K + b * 2))));
        _mm256_store_ps(sc[2] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r2 + K + b * 2))));
        _mm256_store_ps(sc[3] + b, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r3 + K + b * 2))));
    }
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int b = 0; b < nb; b++) {
        size_t o = (size_t)b * 32;
        _mm_prefetch((const char *)(pf + o * 4), _MM_HINT_T0);
        _mm_prefetch((const char *)(pf + o * 4 + 64), _MM_HINT_T0);
        __m256 x0 = _mm256_loadu_ps(x + o), x1 = _mm256_loadu_ps(x + o + 8);
        __m256 x2 = _mm256_loadu_ps(x + o + 16), x3 = _mm256_loadu_ps(x + o + 24);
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
    size_t stride = K + (K / 32) * 2;
    int groups = rows / 4;
#pragma omp parallel for schedule(static)
    for (int g = 0; g < groups; g++) mv_group(W + (size_t)g * 4 * stride, stride, K, out + g * 4, x, resid);
}

// ---- RoPE tables (0x400e60 FREQINIT, 0x400ea0 ROPET) ----
static float g_freq[64];
static void rope_init(void) {
    const double c = 0x1.3ee7b471b3a95p-2;  // f64 at 0x400278 = log2(1e6)/64
    for (int i = 0; i < 64; i++) g_freq[i] = (float)exp2l(-(long double)i * c);
}
static void rope_head(float *u, const float *cs, const float *sn) {  // ROPE 0x400fc0
    for (int i = 0; i < 64; i++) {
        float a = u[i], b = u[i + 64];
        float na = a * cs[i] - b * sn[i];
        float nb = b * cs[i] + a * sn[i];
        u[i] = na;
        u[i + 64] = nb;
    }
}

// ---- Buffers ----
static float *Kc, *Vc;  // [layer][pos][kvh][128]
static size_t maxpos;
static float X[D], XN[D], QKV[QKV_ROWS], ATT[NH * HD], GATE[FF], UP[FF], ACT[FF];
static float *LOGITS;

static void embed_row(int tok) {  // EMBED 0x400f00
    const uint8_t *row = M.embed + (size_t)tok * ROW1K;
    const uint16_t *sc = (const uint16_t *)(row + 1024);
    for (int b = 0; b < 32; b++) {
        float s = h2f(sc[b]);
        for (int j = 0; j < 32; j++) X[b * 32 + j] = (float)(int8_t)row[b * 32 + j] * s;
    }
}

// ---- J_ATT (0x401640): GQA attention for one layer, one head per iteration ----
static void attention(int layer, int pos) {
    int n = pos + 1;
    float *K = Kc + (size_t)layer * maxpos * 1024;
    float *V = Vc + (size_t)layer * maxpos * 1024;
    float *q = QKV;  // roots at 0x1005000: q heads 16 x 128
#pragma omp parallel
    {
        float *sc = malloc((size_t)n * sizeof(float));
#pragma omp for schedule(static)
        for (int h = 0; h < NH; h++) {
            const float *qh = q + h * HD;
            int kvh = h / 2;
            float mx = -INFINITY;
            for (int t = 0; t < n; t++) {
                const float *kt = K + (size_t)t * 1024 + kvh * HD;
                float a0[8], a1[8];  // ymm0 / ymm1: chunks alternate; the first two use mul, not fma
                for (int j = 0; j < 8; j++) {
                    a0[j] = qh[j] * kt[j];
                    a1[j] = qh[8 + j] * kt[8 + j];
                }
                for (int c = 2; c < 16; c++) {
                    float *a = (c & 1) ? a1 : a0;
                    for (int j = 0; j < 8; j++) a[j] = fmaf(qh[c * 8 + j], kt[c * 8 + j], a[j]);
                }
                float v[8];
                for (int j = 0; j < 8; j++) v[j] = a0[j] + a1[j];
                float w[4];
                for (int j = 0; j < 4; j++) w[j] = v[j] + v[j + 4];
                float s = (w[0] + w[2]) + (w[1] + w[3]);
                s *= 0.0883883476f;  // 0x400244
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
                for (int t = 0; t < n; t++) a = fmaf(sc[t], V[(size_t)t * 1024 + kvh * HD + d], a);
                o[d] = a;
            }
        }
        free(sc);
    }
}

// ---- FWD (0x401990): one transformer step; returns argmax token if want_logits ----
static int forward(int tok, int pos, int want_logits) {
    float cs[64], sn[64];
    for (int i = 0; i < 64; i++) {  // ROPET: angle in f32, sincos in x87
        float ang = (float)pos * g_freq[i];
        cs[i] = (float)cosl((long double)ang);
        sn[i] = (float)sinl((long double)ang);
    }
    embed_row(tok);
    for (int l = 0; l < NL; l++) {
        const uint8_t *L = M.layers + (size_t)l * M.layer_stride;
        const float *in_norm = (const float *)(L + 0);
        const float *q_norm = (const float *)(L + 0x1000);
        const float *k_norm = (const float *)(L + 0x1200);
        const float *post_norm = (const float *)(L + 0x1400);
        const uint8_t *qkv_w = L + 0x2400;                 // q,k,v contiguous: 4096 rows
        const uint8_t *o_w = L + 0x442400;
        const uint8_t *gate_w = L + 0x662400;
        const uint8_t *up_w = L + 0x992400;
        const uint8_t *down_w = L + 0xcc2400;

        rmsnorm(XN, X, in_norm, D);
        matvec(qkv_w, D, QKV_ROWS, QKV, XN, 0);
        for (int h = 0; h < NH; h++) {
            rmsnorm(QKV + h * HD, QKV + h * HD, q_norm, HD);
            rope_head(QKV + h * HD, cs, sn);
        }
        float *kk = QKV + 2048, *vv = QKV + 3072;
        for (int h = 0; h < NKV; h++) {
            rmsnorm(kk + h * HD, kk + h * HD, k_norm, HD);
            rope_head(kk + h * HD, cs, sn);
        }
        memcpy(Kc + ((size_t)l * maxpos + pos) * 1024, kk, 4096);
        memcpy(Vc + ((size_t)l * maxpos + pos) * 1024, vv, 4096);
        attention(l, pos);
        matvec(o_w, 2048, D, X, ATT, 1);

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
    out[n++] = 151644;
    out[n++] = 872;
    out[n++] = 198;
    int32_t *t = out + n;
    int len = 0;
    for (const unsigned char *p = (const unsigned char *)prompt; *p; p++) t[len++] = M.byte_to_tok[*p];
    for (; len >= 2;) {
        uint32_t best_rank = 0xffffffffu, best_id = 0;
        int best_i = -1;
        for (int i = 0; i < len - 1; i++) {
            uint64_t key = ((uint64_t)(uint32_t)t[i] << 32) | (uint32_t)t[i + 1];
            uint64_t slot = (key * 0x9E3779B97F4A7C15ULL) >> 45;
            for (;;) {
                const uint8_t *e = M.ht + slot * 16;
                uint32_t rank = *(const uint32_t *)(e + 12);
                if (rank == 0xffffffffu) break;
                if (*(const uint64_t *)e == key) {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_i = i;
                        best_id = *(const uint32_t *)(e + 8);
                    }
                    break;
                }
                slot = (slot + 1) & 0x7ffff;
            }
        }
        if (best_i < 0) break;
        t[best_i] = (int32_t)best_id;
        for (int i = best_i + 1; i < len - 1; i++) t[i] = t[i + 1];
        len--;
    }
    n += len;
    out[n++] = 151645;
    out[n++] = 198;
    out[n++] = 151644;
    out[n++] = 77091;
    out[n++] = 198;
    if (!g_think) {
        out[n++] = 151667;
        out[n++] = 271;
        out[n++] = 151668;
        out[n++] = 271;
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
    int n_gen = 64, threads = 1, print_tokens = 0;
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
        setenv("GOMP_SPINCOUNT", "100000000", 1);
        setenv("OMP_WAIT_POLICY", "active", 1);
        setenv("OMP_PROC_BIND", "spread", 1);
        execv("/proc/self/exe", argv);
    }
    omp_set_num_threads(threads);
    int fd = open(model, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror("model"); return 1; }
    // Like the original: anonymous MADV_HUGEPAGE buffer filled with pread, not a file mmap.
    size_t sz = (size_t)st.st_size, cap = (sz + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1);
    uint8_t *buf = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(buf, cap, MADV_HUGEPAGE);
    for (size_t off = 0; off < sz;) {
        ssize_t r = pread(fd, buf + off, sz - off < (1u << 24) ? sz - off : (1u << 24), off);
        if (r <= 0) { perror("pread"); return 1; }
        off += (size_t)r;
    }
    M.base = buf;
    const uint64_t *h64 = (const uint64_t *)(M.base + 0x40);
    const uint8_t *tk = M.base + h64[0];
    M.embed = M.base + h64[1];
    M.layers = M.base + h64[2];
    M.layer_stride = h64[3];
    M.final_norm = (const float *)(M.base + h64[4]);
    M.byte_to_tok = (const uint32_t *)(tk + *(const uint64_t *)(tk + 0x00));
    M.tok_off = (const uint32_t *)(tk + *(const uint64_t *)(tk + 0x08));
    M.tok_bytes = tk + *(const uint64_t *)(tk + 0x10);
    M.ht = tk + *(const uint64_t *)(tk + 0x18);

    rope_init();
    int32_t *ptoks = malloc(sizeof(int32_t) * (strlen(prompt) + 64));
    int np = tokenize(prompt, ptoks);
    maxpos = (size_t)np + (size_t)n_gen + 1;
    Kc = calloc(NL * maxpos * 1024, sizeof(float));
    Vc = calloc(NL * maxpos * 1024, sizeof(float));
    LOGITS = malloc(sizeof(float) * VOCAB);
    int32_t *gen = malloc(sizeof(int32_t) * (n_gen + 1));
    char *out = malloc(1 << 20);
    size_t outlen = 0, outcap = 1 << 20;

    double t0 = now_ms();
    int tok = -1;
    for (int i = 0; i < np; i++) tok = forward(ptoks[i], i, i == np - 1);
    double t1 = now_ms();

    int ng = 0, pos = np, ndec = 0;
    double d0 = now_ms();
    while (tok != EOS1 && tok != EOS2) {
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
