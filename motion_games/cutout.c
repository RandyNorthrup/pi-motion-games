/* Cuts the people out of the camera picture, so that they can stand in front of a scene instead of their room.
 *
 * A network finds the people in a small copy of the picture. It is MediaPipe Selfie Segmentation (landscape). The camera
 * does not move, so the program also gets to know the empty room, and brings back fast hands that the network has missed.
 * Then follows what the graphics chip needs to draw clean edges in the size of the camera picture.
 *
 * About the network: a row holds its channels in groups of four: first all points with channels 0 to 3, then all points with 4 to 7.
 * So four points of a group fill one line of the cache, which is what the 1x1 layers read and write at a time. The
 * large layers at the beginning and at the end run row by row, so that only a few rows leave the fast memory.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define ALWAYS static inline __attribute__((always_inline))
#if defined(__clang__)
#define APART _Pragma("clang loop vectorize(assume_safety)")
#else
#define APART _Pragma("GCC ivdep")        /* the planes of the next loop do not overlap */
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
typedef float32x4_t v4;
#define LOAD(p) vld1q_f32(p)
#define STORE(p, v) vst1q_f32(p, v)
#define SPLAT(x) vdupq_n_f32(x)
#define MAXV(a, b) vmaxq_f32(a, b)
#define MINV(a, b) vminq_f32(a, b)
#if defined(__aarch64__)
#define LANE(acc, w, x, i) vfmaq_laneq_f32(acc, w, x, i)
#define MLA(acc, a, b) vfmaq_f32(acc, a, b)
#else
#define LANE(acc, w, x, i) vmlaq_lane_f32(acc, w, (i) < 2 ? vget_low_f32(x) : vget_high_f32(x), (i) & 1)
#define MLA(acc, a, b) vmlaq_f32(acc, a, b)
#endif
#else
typedef float v4 __attribute__((vector_size(16)));
typedef int32_t i4 __attribute__((vector_size(16)));
ALWAYS v4 LOAD(const float *p) { v4 v; memcpy(&v, p, 16); return v; }
ALWAYS void STORE(float *p, v4 v) { memcpy(p, &v, 16); }
#define SPLAT(x) ((v4){(x), (x), (x), (x)})
ALWAYS v4 MAXV(v4 a, v4 b) { i4 m = a > b; return (v4)((m & (i4)a) | (~m & (i4)b)); }
ALWAYS v4 MINV(v4 a, v4 b) { i4 m = a < b; return (v4)((m & (i4)a) | (~m & (i4)b)); }
#define LANE(acc, w, x, i) ((acc) + (w) * SPLAT((x)[i]))
#define MLA(acc, a, b) ((acc) + (a) * (b))
#endif

#if defined(STAMP)
API const char cut_stamp[] = "cutout.c " STAMP;   /* the program compares it with its cutout.c */
#endif

enum { PLAIN, RELU, SWISH };
enum { EDGE = 2 };                       /* empty points on both sides of a row */

ALWAYS v4 bend(v4 v, int act) {
    if (act == RELU) return MAXV(v, SPLAT(0.f));
    if (act == SWISH) return v * MINV(MAXV(v * SPLAT(1.f / 6) + SPLAT(.5f), SPLAT(0.f)), SPLAT(1.f));
    return v;
}

typedef struct { int in, out; float *w; } Mix;           /* 1x1: for 8 results at a time their offsets, then their weights */
typedef struct { int n, k; float *w; } Look;             /* k x k in each channel: for 4 channels at a time offsets, then weights */
typedef struct { int n; Mix a, b; } Gate;                /* weighs channels by their averages */
typedef struct { int k, s, in, wide, out, act, gated; Mix grow, shrink; Look look; Gate gate; } Block;
typedef struct { Mix low; Gate gate; Mix mix; Look look; } Up;

typedef struct {
    int w, h, many, failed;
    void *owned[64];
    Mix first, start, start_mix, last, wide, wide_gate; Look start_look; Gate start_gate; Block block[7]; Up up[3];
    float half_sums[16], *half, *quarter, *eighth, *deep, *deeper, *rings, *spare, *nothing;
    uint8_t bend[1024];
} Net;

/* -- weights ------------------------------------------------------------------------------------------ */
typedef struct { const float *at; Net *net; } Reader;

static void release(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

/* Memory for ``n`` numbers. The 1x1 layers read ahead, by a group of the longest row at most. */
static float *room(Net *net, long n) {
    void *p = NULL;
    size_t size = (size_t)(n + 2 * net->w + 64) * 4;
#if defined(_WIN32)
    p = _aligned_malloc(size, 64);
#else
    if (posix_memalign(&p, 64, size)) p = NULL;
#endif
    if (!p || net->many == 64) { net->failed = 1; release(p); return NULL; }
    memset(p, 0, size);
    net->owned[net->many++] = p;
    return p;
}

static const float *take(Reader *r, int n) { const float *p = r->at; r->at += n; return p; }

static Mix read_mix(Reader *r, int in, int out) {
    const float *w = take(r, in * out), *b = take(r, out);
    int wide = (out + 7) / 8 * 8;
    Mix m = {in, out, room(r->net, (long)(in + 1) * wide)};
    if (!m.w) return m;
    float *p = m.w;
    for (int o = 0; o < wide; o += 8) {
        for (int j = 0; j < 8; j++) *p++ = o + j < out ? b[o + j] : 0;
        for (int i = 0; i < in; i++) for (int j = 0; j < 8; j++) *p++ = o + j < out ? w[(o + j) * in + i] : 0;
    }
    return m;
}

static Look read_look(Reader *r, int n, int k) {
    const float *w = take(r, n * k * k), *b = take(r, n);
    Look m = {n, k, room(r->net, (long)n * (k * k + 1))};
    if (!m.w) return m;
    float *p = m.w;
    for (int c = 0; c < n; c += 4) {
        for (int j = 0; j < 4; j++) *p++ = b[c + j];
        for (int i = 0; i < k * k; i++) for (int j = 0; j < 4; j++) *p++ = w[(c + j) * k * k + i];
    }
    return m;
}

static Gate read_gate(Reader *r, int n, int few) { Gate g; g.n = n; g.a = read_mix(r, n, few); g.b = read_mix(r, few, n); return g; }

/* -- 1x1 --------------------------------------------------------------------------------------------- */
/* Four neighboring points, eight results each. ``xs`` and ``ys`` are the numbers between two groups of channels. */
ALWAYS void mix_points(const float *x, long xs, const float *w, int in, float *y, long ys, int act) {
#if defined(__ARM_NEON) && !defined(__aarch64__)
    register float32x4_t a0 __asm__("q8"), a1 __asm__("q10"), a2 __asm__("q12"), a3 __asm__("q14");
    register float32x4_t b0 __asm__("q9"), b1 __asm__("q11"), b2 __asm__("q13"), b3 __asm__("q15");
    long left = in, next = xs * 4, p, q;
    /* The order suits the Cortex-A53, as in the kernels of XNNPACK: it cannot load 128 bits beside a multiplication, but 32
     * bits into an ordinary register. So of every 128 bits, half take that way, and four cycles have three multiplications. */
    __asm__ volatile(
        "vld1.32 {d16-d17}, [%[w]]!\n vld1.32 {d18-d19}, [%[w]]!\n"
        "vmov q10, q8\n vmov q11, q9\n vmov q12, q8\n vmov q13, q9\n vmov q14, q8\n vmov q15, q9\n"
        "vldr d0, [%[x]]\n vldr d1, [%[x], #16]\n vldr d2, [%[x], #32]\n vldr d3, [%[x], #48]\n"
        "vldm %[w], {d8-d11}\n ldr %[p], [%[w], #56]\n ldr %[q], [%[w], #60]\n vldr d13, [%[w], #40]\n"
        ".p2align 3\n 1:\n"
        "vldr d4, [%[x], #8]\n vmov d15, %[p], %[q]\n vmla.f32 q8, q4, d0[0]\n ldr %[p], [%[x], #24]\n vmla.f32 q10, q4, d1[0]\n ldr %[q], [%[x], #28]\n vmla.f32 q12, q4, d2[0]\n"
        "vldr d12, [%[w], #32]\n vmov d5, %[p], %[q]\n vmla.f32 q14, q4, d3[0]\n ldr %[p], [%[w], #72]\n vmla.f32 q9, q5, d0[0]\n ldr %[q], [%[w], #76]\n vmla.f32 q11, q5, d1[0]\n"
        "vldr d6, [%[x], #40]\n vmov d9, %[p], %[q]\n vmla.f32 q13, q5, d2[0]\n ldr %[p], [%[x], #56]\n vmla.f32 q15, q5, d3[0]\n ldr %[q], [%[x], #60]\n vmla.f32 q8, q6, d0[1]\n add %[x], %[x], %[next]\n"
        "vldr d14, [%[w], #48]\n vmov d7, %[p], %[q]\n vmla.f32 q10, q6, d1[1]\n ldr %[p], [%[w], #88]\n vmla.f32 q12, q6, d2[1]\n ldr %[q], [%[w], #92]\n vmla.f32 q14, q6, d3[1]\n"
        "vldr d8, [%[w], #64]\n vmov d11, %[p], %[q]\n vmla.f32 q9, q7, d0[1]\n ldr %[p], [%[w], #104]\n vmla.f32 q11, q7, d1[1]\n ldr %[q], [%[w], #108]\n vmla.f32 q13, q7, d2[1]\n"
        "vldr d10, [%[w], #80]\n vmov d13, %[p], %[q]\n vmla.f32 q15, q7, d3[1]\n ldr %[p], [%[w], #120]\n nop\n ldr %[q], [%[w], #124]\n nop\n"
        "vldr d0, [%[x], #0]\n vmov d15, %[p], %[q]\n vmla.f32 q8, q4, d4[0]\n ldr %[p], [%[x], #16]\n vmla.f32 q10, q4, d5[0]\n ldr %[q], [%[x], #20]\n vmla.f32 q12, q4, d6[0]\n"
        "vldr d12, [%[w], #96]\n vmov d1, %[p], %[q]\n vmla.f32 q14, q4, d7[0]\n ldr %[p], [%[w], #136]\n vmla.f32 q9, q5, d4[0]\n ldr %[q], [%[w], #140]\n vmla.f32 q11, q5, d5[0]\n"
        "vldr d2, [%[x], #32]\n vmov d9, %[p], %[q]\n vmla.f32 q13, q5, d6[0]\n ldr %[p], [%[x], #48]\n vmla.f32 q15, q5, d7[0]\n ldr %[q], [%[x], #52]\n vmla.f32 q8, q6, d4[1]\n"
        "vldr d14, [%[w], #112]\n vmov d3, %[p], %[q]\n vmla.f32 q10, q6, d5[1]\n ldr %[p], [%[w], #152]\n vmla.f32 q12, q6, d6[1]\n ldr %[q], [%[w], #156]\n vmla.f32 q14, q6, d7[1]\n subs %[left], %[left], #4\n"
        "vldr d8, [%[w], #128]\n vmov d11, %[p], %[q]\n vmla.f32 q9, q7, d4[1]\n ldr %[p], [%[w], #168]\n vmla.f32 q11, q7, d5[1]\n ldr %[q], [%[w], #172]\n vmla.f32 q13, q7, d6[1]\n"
        "vldr d10, [%[w], #144]\n vmov d13, %[p], %[q]\n vmla.f32 q15, q7, d7[1]\n ldr %[p], [%[w], #184]\n nop\n ldr %[q], [%[w], #188]\n add %[w], %[w], #128\n bne 1b\n"
        : [x] "+r"(x), [w] "+r"(w), [left] "+r"(left), [p] "=&r"(p), [q] "=&r"(q),
          "=w"(a0), "=w"(a1), "=w"(a2), "=w"(a3), "=w"(b0), "=w"(b1), "=w"(b2), "=w"(b3)
        : [next] "r"(next)
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "cc", "memory");
#else
    v4 a0 = LOAD(w), b0 = LOAD(w + 4), a1 = a0, b1 = b0, a2 = a0, b2 = b0, a3 = a0, b3 = b0;
    w += 8;
    for (int i = 0; i < in; i += 4, w += 32, x += xs) {
        v4 p0 = LOAD(x), p1 = LOAD(x + 4), p2 = LOAD(x + 8), p3 = LOAD(x + 12);
#define STEP(k) { \
        v4 u = LOAD(w + 8 * k), v = LOAD(w + 8 * k + 4); \
        a0 = LANE(a0, u, p0, k); a1 = LANE(a1, u, p1, k); a2 = LANE(a2, u, p2, k); a3 = LANE(a3, u, p3, k); \
        b0 = LANE(b0, v, p0, k); b1 = LANE(b1, v, p1, k); b2 = LANE(b2, v, p2, k); b3 = LANE(b3, v, p3, k); }
        STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
    }
#endif
    STORE(y, bend(a0, act)); STORE(y + 4, bend(a1, act)); STORE(y + 8, bend(a2, act)); STORE(y + 12, bend(a3, act));
    y += ys;
    STORE(y, bend(b0, act)); STORE(y + 4, bend(b1, act)); STORE(y + 8, bend(b2, act)); STORE(y + 12, bend(b3, act));
}

#define MIX(name, act) static __attribute__((noinline)) void name(const Mix *m, const float *x, long xs, float *y, long ys, int n) { \
    const float *w = m->w; \
    for (int o = 0; o < m->out; o += 8, w += 8 * (m->in + 1), y += 2 * ys) \
        for (int p = 0; p < n; p += 4) mix_points(x + p * 4, xs, w, m->in, y + p * 4, ys, act); }
MIX(mix_plain, PLAIN) MIX(mix_relu, RELU) MIX(mix_swish, SWISH)
static void mix(const Mix *m, const float *x, long xs, float *y, long ys, int n, int act) {
    (act == PLAIN ? mix_plain : act == RELU ? mix_relu : mix_swish)(m, x, xs, y, ys, n);
}

/* The same for a single point, whose channels lie side by side. */
static void mix_one(const Mix *m, const float *x, float *y, int act) {
    const float *w = m->w;
    for (int o = 0; o < m->out; o += 8) {
        v4 a = LOAD(w), b = LOAD(w + 4);
        w += 8;
        for (int i = 0; i < m->in; i++, w += 8) { v4 v = SPLAT(x[i]); a = MLA(a, LOAD(w), v); b = MLA(b, LOAD(w + 4), v); }
        STORE(y + o, bend(a, act)); STORE(y + o + 4, bend(b, act));
    }
}

/* -- k x k in each channel ----------------------------------------------------------------------------- */
/* All of them make one group of a row from ``k`` rows. The rows point at the first point that counts. */

#if defined(__ARM_NEON) && !defined(__aarch64__)
#define A53 1
/* Loads 128 bits in two halves around multiplications, see ``mix_points``: ``FIRST`` begins with the upper half, ``THEN`` brings
 * the rest. */
#define FIRST(from, at) "ldr %[a], [%[" from "], #" at "+8]\n"
#define SECOND(from, at) "ldr %[b], [%[" from "], #" at "+12]\n"
#define THEN(low, high, from, at) "vldr " low ", [%[" from "], #" at "]\n vmov " high ", %[a], %[b]\n"
#define VMLA(to, x, y) "vmla.f32 " to ", " x ", " y "\n"
#define ALL "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14", "q15", "cc", "memory"
#endif

/* Each column counts for three results: so it is loaded once, and three unfinished sums wait. */
static __attribute__((noinline)) void look31(const float *w, const float *p, const float *q, const float *r, float *y, int n) {
#if A53
    long a, b, n1 = n;
    __asm__ volatile(
        "vld1.32 {d26-d27}, [%[w]]!\n vldm %[w]!, {d8-d23}\n vldm %[w], {d24-d25}\n"
        "vld1.32 {d0-d1}, [%[p]]!\n vld1.32 {d2-d3}, [%[q]]!\n vld1.32 {d4-d5}, [%[r]]!\n vmov q3, q13\n vmov q14, q13\n"
        VMLA("q3", "q0", "q4") VMLA("q3", "q1", "q7") VMLA("q3", "q2", "q10")
        "vld1.32 {d0-d1}, [%[p]]!\n vld1.32 {d2-d3}, [%[q]]!\n vld1.32 {d4-d5}, [%[r]]!\n"
        VMLA("q3", "q0", "q5") VMLA("q14", "q0", "q4") VMLA("q3", "q1", "q8") VMLA("q14", "q1", "q7") VMLA("q3", "q2", "q11") VMLA("q14", "q2", "q10")
        "vld1.32 {d0-d1}, [%[p]]!\n vld1.32 {d2-d3}, [%[q]]!\n vld1.32 {d4-d5}, [%[r]]!\n"
        ".p2align 3\n 1:\n"
        "vmov q15, q13\n"
        VMLA("q3", "q0", "q6") FIRST("p", "0") VMLA("q14", "q0", "q5") SECOND("p", "0") VMLA("q15", "q0", "q4") THEN("d0", "d1", "p", "0")
        VMLA("q3", "q1", "q9") FIRST("q", "0") VMLA("q14", "q1", "q8") SECOND("q", "0") VMLA("q15", "q1", "q7") THEN("d2", "d3", "q", "0")
        VMLA("q3", "q2", "q12") FIRST("r", "0") VMLA("q14", "q2", "q11") SECOND("r", "0") VMLA("q15", "q2", "q10")
        "vmov.i32 q2, #0\n subs %[n], %[n], #1\n vmax.f32 q3, q3, q2\n" THEN("d4", "d5", "r", "0")
        "vst1.32 {d6, d7}, [%[y]]!\n"
        "beq 2f\n"
        "vmov q3, q13\n"
        VMLA("q14", "q0", "q6") FIRST("p", "16") VMLA("q15", "q0", "q5") SECOND("p", "16") VMLA("q3", "q0", "q4") THEN("d0", "d1", "p", "16")
        VMLA("q14", "q1", "q9") FIRST("q", "16") VMLA("q15", "q1", "q8") SECOND("q", "16") VMLA("q3", "q1", "q7") THEN("d2", "d3", "q", "16")
        VMLA("q14", "q2", "q12") FIRST("r", "16") VMLA("q15", "q2", "q11") SECOND("r", "16") VMLA("q3", "q2", "q10")
        "vmov.i32 q2, #0\n subs %[n], %[n], #1\n vmax.f32 q14, q14, q2\n" THEN("d4", "d5", "r", "16")
        "vst1.32 {d28, d29}, [%[y]]!\n"
        "beq 2f\n"
        "vmov q14, q13\n"
        VMLA("q15", "q0", "q6") FIRST("p", "32") VMLA("q3", "q0", "q5") SECOND("p", "32") VMLA("q14", "q0", "q4") THEN("d0", "d1", "p", "32")
        VMLA("q15", "q1", "q9") FIRST("q", "32") VMLA("q3", "q1", "q8") SECOND("q", "32") VMLA("q14", "q1", "q7") THEN("d2", "d3", "q", "32")
        VMLA("q15", "q2", "q12") FIRST("r", "32") VMLA("q3", "q2", "q11") SECOND("r", "32") VMLA("q14", "q2", "q10")
        "vmov.i32 q2, #0\n subs %[n], %[n], #1\n vmax.f32 q15, q15, q2\n" THEN("d4", "d5", "r", "32")
        "vst1.32 {d30, d31}, [%[y]]!\n"
        "add %[p], %[p], #48\n add %[q], %[q], #48\n add %[r], %[r], #48\n bne 1b\n 2:\n"
        : [w] "+r"(w), [p] "+r"(p), [q] "+r"(q), [r] "+r"(r), [y] "+r"(y), [n] "+r"(n1), [a] "=&r"(a), [b] "=&r"(b) : : ALL);
#else
    const v4 w0 = LOAD(w + 4), w1 = LOAD(w + 8), w2 = LOAD(w + 12), w3 = LOAD(w + 16), w4 = LOAD(w + 20), w5 = LOAD(w + 24);
    const v4 w6 = LOAD(w + 28), w7 = LOAD(w + 32), w8 = LOAD(w + 36);
    v4 a = LOAD(p), b = LOAD(q), c = LOAD(r), s = LOAD(w), t = s;
    s = MLA(s, a, w0); s = MLA(s, b, w3); s = MLA(s, c, w6);
    a = LOAD(p + 4); b = LOAD(q + 4); c = LOAD(r + 4);
    s = MLA(s, a, w1); t = MLA(t, a, w0); s = MLA(s, b, w4); t = MLA(t, b, w3); s = MLA(s, c, w7); t = MLA(t, c, w6);
    p += 8; q += 8; r += 8;
    for (int x = 0; x < n; x++, p += 4, q += 4, r += 4, y += 4) {
        v4 u = LOAD(w), d = LOAD(p);
        s = MLA(s, d, w2); t = MLA(t, d, w1); u = MLA(u, d, w0);
        d = LOAD(q);
        s = MLA(s, d, w5); t = MLA(t, d, w4); u = MLA(u, d, w3);
        d = LOAD(r);
        s = MLA(s, d, w8); t = MLA(t, d, w7); u = MLA(u, d, w6);
        STORE(y, MAXV(s, SPLAT(0.f)));
        s = t; t = u;
    }
#endif
}

static __attribute__((noinline)) void look32(const float *w, const float *p, const float *q, const float *r, float *y, int n) {
#if A53
    long a, b, n1 = n;
    __asm__ volatile(
        "vld1.32 {d26-d27}, [%[w]]!\n vldm %[w]!, {d8-d23}\n vldm %[w], {d24-d25}\n"
        "vld1.32 {d0-d1}, [%[p]]!\n vld1.32 {d2-d3}, [%[q]]!\n vld1.32 {d4-d5}, [%[r]]!\n vmov q3, q13\n"
        VMLA("q3", "q0", "q4") VMLA("q3", "q1", "q7") VMLA("q3", "q2", "q10")
        "vld1.32 {d0-d1}, [%[p]]\n vld1.32 {d2-d3}, [%[q]]\n vld1.32 {d4-d5}, [%[r]]\n"
        ".p2align 3\n 1:\n"
        VMLA("q3", "q0", "q5") FIRST("p", "16") "vmov q14, q13\n" SECOND("p", "16") THEN("d0", "d1", "p", "16")
        VMLA("q3", "q1", "q8") FIRST("q", "16") "vmov.i32 q15, #0\n" SECOND("q", "16") THEN("d2", "d3", "q", "16")
        VMLA("q3", "q2", "q11") FIRST("r", "16") SECOND("r", "16") THEN("d4", "d5", "r", "16")
        VMLA("q3", "q0", "q6") FIRST("p", "32") VMLA("q14", "q0", "q4") SECOND("p", "32") THEN("d0", "d1", "p", "32")
        VMLA("q3", "q1", "q9") FIRST("q", "32") VMLA("q14", "q1", "q7") SECOND("q", "32") THEN("d2", "d3", "q", "32")
        VMLA("q3", "q2", "q12") FIRST("r", "32") VMLA("q14", "q2", "q10") SECOND("r", "32") THEN("d4", "d5", "r", "32")
        "add %[p], %[p], #32\n add %[q], %[q], #32\n vmax.f32 q3, q3, q15\n add %[r], %[r], #32\n subs %[n], %[n], #1\n"
        "vst1.32 {d6-d7}, [%[y]]!\n vmov q3, q14\n bne 1b\n"
        : [w] "+r"(w), [p] "+r"(p), [q] "+r"(q), [r] "+r"(r), [y] "+r"(y), [n] "+r"(n1), [a] "=&r"(a), [b] "=&r"(b) : : ALL);
#else
    const v4 w0 = LOAD(w + 4), w1 = LOAD(w + 8), w2 = LOAD(w + 12), w3 = LOAD(w + 16), w4 = LOAD(w + 20), w5 = LOAD(w + 24);
    const v4 w6 = LOAD(w + 28), w7 = LOAD(w + 32), w8 = LOAD(w + 36);
    v4 s = LOAD(w);
    s = MLA(s, LOAD(p), w0); s = MLA(s, LOAD(q), w3); s = MLA(s, LOAD(r), w6);
    p += 4; q += 4; r += 4;
    for (int x = 0; x < n; x++, p += 8, q += 8, r += 8, y += 4) {
        v4 u = LOAD(w), d = LOAD(p + 4);
        s = MLA(s, LOAD(p), w1); u = MLA(u, d, w0); s = MLA(s, d, w2);
        d = LOAD(q + 4);
        s = MLA(s, LOAD(q), w4); u = MLA(u, d, w3); s = MLA(s, d, w5);
        d = LOAD(r + 4);
        s = MLA(s, LOAD(r), w7); u = MLA(u, d, w6); s = MLA(s, d, w8);
        STORE(y, MAXV(s, SPLAT(0.f)));
        s = u;
    }
#endif
}

/* Four results at a time share what they load. */
static __attribute__((noinline)) void look51(const float *w, const float *const *rows, float *y, int n) {
#if A53
#define ROW(from) \
    "vld1.32 {d0-d3}, [%[" from "]]!\n vld1.32 {d24-d27}, [%[w]]!\n vld1.32 {d4-d7}, [%[" from "]]!\n" \
    VMLA("q8", "q0", "q12") VMLA("q9", "q1", "q12") VMLA("q10", "q2", "q12") VMLA("q11", "q3", "q12") \
    VMLA("q8", "q1", "q13") VMLA("q9", "q2", "q13") VMLA("q10", "q3", "q13") \
    "vld1.32 {d8-d11}, [%[" from "]]!\n vld1.32 {d28-d31}, [%[w]]!\n" \
    VMLA("q11", "q4", "q13") VMLA("q8", "q2", "q14") VMLA("q9", "q3", "q14") VMLA("q10", "q4", "q14") VMLA("q11", "q5", "q14") \
    "vld1.32 {d12-d15}, [%[" from "]]!\n vld1.32 {d24-d25}, [%[w]]!\n" \
    VMLA("q8", "q3", "q15") VMLA("q9", "q4", "q15") VMLA("q10", "q5", "q15") VMLA("q11", "q6", "q15") \
    VMLA("q8", "q4", "q12") VMLA("q9", "q5", "q12") VMLA("q10", "q6", "q12") VMLA("q11", "q7", "q12")
    const float *r0 = rows[0], *r1 = rows[1], *r2 = rows[2], *r3 = rows[3], *r4 = rows[4];
    for (int x = 0; x < n; x += 4, y += 16) {
        register float32x4_t a __asm__("q8"), b __asm__("q9"), c __asm__("q10"), d __asm__("q11");
        const float *q = w;
        __asm__ volatile(
            "vld1.32 {d16-d17}, [%[w]]!\n vmov q9, q8\n vmov q10, q8\n vmov q11, q8\n"
            ROW("p") ROW("q") ROW("r") ROW("s") ROW("t")
            : [w] "+r"(q), [p] "+r"(r0), [q] "+r"(r1), [r] "+r"(r2), [s] "+r"(r3), [t] "+r"(r4), "=w"(a), "=w"(b), "=w"(c), "=w"(d)
            : : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q12", "q13", "q14", "q15", "cc", "memory");
        r0 -= 16; r1 -= 16; r2 -= 16; r3 -= 16; r4 -= 16;
        STORE(y, bend(a, SWISH)); STORE(y + 4, bend(b, SWISH)); STORE(y + 8, bend(c, SWISH)); STORE(y + 12, bend(d, SWISH));
    }
#else
    for (int x = 0; x < n; x += 4, y += 16) {
        v4 a = LOAD(w), b = a, c = a, d = a;
        const float *q = w + 4;
        for (int j = 0; j < 5; j++) {
            const float *p = rows[j] + x * 4;
            v4 e = LOAD(p), f = LOAD(p + 4), g = LOAD(p + 8), h, u;
#define STEP(e, f, g, h, i) h = LOAD(p + 12 + 4 * i); u = LOAD(q + 4 * i); a = MLA(a, e, u); b = MLA(b, f, u); c = MLA(c, g, u); d = MLA(d, h, u);
            STEP(e, f, g, h, 0) STEP(f, g, h, e, 1) STEP(g, h, e, f, 2) STEP(h, e, f, g, 3) STEP(e, f, g, h, 4)
#undef STEP
            q += 20;
        }
        STORE(y, bend(a, SWISH)); STORE(y + 4, bend(b, SWISH)); STORE(y + 8, bend(c, SWISH)); STORE(y + 12, bend(d, SWISH));
    }
#endif
}

static __attribute__((noinline)) void look52(const float *w, const float *const *rows, float *y, int n) {
    for (int x = 0; x < n; x += 2, y += 8) {
        v4 a = LOAD(w), b = a;
        const float *q = w + 4;
        for (int j = 0; j < 5; j++, q += 20) {
            const float *p = rows[j] + x * 8;
            v4 e = LOAD(p + 8), f = LOAD(p + 12), g = LOAD(p + 16), u = LOAD(q), v = LOAD(q + 4);
            a = MLA(a, LOAD(p), u); b = MLA(b, e, u); a = MLA(a, LOAD(p + 4), v); b = MLA(b, f, v);
            u = LOAD(q + 8); v = LOAD(q + 12);
            a = MLA(a, e, u); b = MLA(b, g, u); a = MLA(a, f, v); b = MLA(b, LOAD(p + 20), v);
            u = LOAD(q + 16);
            a = MLA(a, g, u); b = MLA(b, LOAD(p + 24), u);
        }
        STORE(y, bend(a, SWISH)); STORE(y + 4, bend(b, SWISH));
    }
}

/* A row of results. ``rs`` and ``ys`` are the numbers between two groups. */
static void look(const Look *l, const float *const *rows, const long *rs, float *y, long ys, int n, int s) {
    for (int g = 0; g < l->n / 4; g++, y += ys) {
        const float *w = l->w + g * 4 * (l->k * l->k + 1), *at[5];
        for (int j = 0; j < l->k; j++) at[j] = rows[j] + g * rs[j];
        if (l->k == 3) (s == 1 ? look31 : look32)(w, at[0], at[1], at[2], y, n);
        else (s == 1 ? look51 : look52)(w, at, y, n);
    }
}

/* -- gates --------------------------------------------------------------------------------------------- */
static void sums(const float *x, float *to, int n, int c) {
    for (int g = 0; g < c; g += 4, x += 4 * n) {
        v4 a = LOAD(to + g), b = SPLAT(0.f);
        for (int i = 0; i < n; i += 2) { a = a + LOAD(x + 4 * i); b = b + LOAD(x + 4 * i + 4); }
        STORE(to + g, a + b);
    }
}

static void weigh(float *x, const float *by, int n, int c) {
    for (int g = 0; g < c; g += 4) {
        const v4 v = LOAD(by + g);
        for (int i = 0; i < n; i++, x += 4) STORE(x, LOAD(x) * v);
    }
}

static void add(float *y, const float *a, const float *b, int n) { for (int i = 0; i < n; i += 4) STORE(y + i, LOAD(a + i) + LOAD(b + i)); }

static void share(float *x, int n) { for (int j = 0; j < n; j++) x[j] = 1.f / (1.f + expf(-x[j])); }

/* Turns averages into weights from 0 to 1. */
static void gate(const Gate *g, float *average) {
    float few[40];
    mix_one(&g->a, average, few, RELU);
    mix_one(&g->b, few, average, PLAIN);
    share(average, g->n);
}

/* -- rows that wait --------------------------------------------------------------------------------------- */
/* The last ``k`` rows with empty points on both sides. */
typedef struct { float *at; long group, row; int k; } Ring;

static Ring ring_new(float *at, int w, int c, int k) {
    Ring r = {at, (w + 2 * EDGE) * 4, (long)(w + 2 * EDGE) * c, k};
    for (int i = 0; i < k * c / 4; i++) {
        memset(at + i * r.group, 0, EDGE * 16);
        memset(at + i * r.group + (EDGE + w) * 4, 0, EDGE * 16);
    }
    return r;
}
ALWAYS float *ring_row(const Ring *r, int y) { return r->at + (y % r->k) * r->row + EDGE * 4; }

/* -- blocks: grow, look around, weigh, shrink ------------------------------------------------------------ */
static void block(const Net *net, const Block *b, const float *x, float *y, int w, int h, int residual) {
    int k = b->k, s = b->s, c = b->wide, ow = w / s, oh = h / s, before = s == 1 ? k / 2 : k / 2 - 1, ready = 0;
    Ring ring = ring_new(net->rings, w, c, k);
    float *spare = net->spare, *whole = b->gated ? net->deeper : NULL, average[128] = {0};
    long in_row = (long)w * b->in, out_row = (long)ow * b->out;
    for (int r = 0; r < oh; r++) {
        const float *rows[5];
        long steps[5];
        for (int j = 0; j < k; j++) {
            int at = r * s - before + j, there = at >= 0 && at < h;
            for (; ready <= at && ready < h; ready++) mix(&b->grow, x + ready * in_row, 4 * w, ring_row(&ring, ready), ring.group, w, b->act);
            rows[j] = there ? ring_row(&ring, at) - before * 4 : net->nothing;
            steps[j] = there ? ring.group : 0;
        }
        float *to = whole ? whole + r * ow * c : spare;
        look(&b->look, rows, steps, to, 4 * ow, ow, s);
        if (whole) sums(to, average, ow, c);
        else {
            mix_plain(&b->shrink, to, 4 * ow, y + r * out_row, 4 * ow, ow);
            if (residual) add(y + r * out_row, y + r * out_row, x + r * out_row, out_row);
        }
    }
    if (!whole) return;
    for (int j = 0; j < c; j++) average[j] /= ow * oh;
    gate(&b->gate, average);
    for (int r = 0; r < oh; r++) {
        float *row = whole + r * ow * c;
        weigh(row, average, ow, c);
        mix_plain(&b->shrink, row, 4 * ow, y + r * out_row, 4 * ow, ow);
        if (residual) add(y + r * out_row, y + r * out_row, x + r * out_row, out_row);
    }
}

/* -- up again: twice the size, together with what was there on the way down --------------------------------- */
/* A row of the enlarged picture plus the weighed row ``skip``. */
static void enlarge(const float *low, const float *skip, const float *by, float *y, int w, int h, int c, int row) {
    int a = row / 2, b = row & 1 ? a + 1 : a - 1;
    if (b < 0) b = 0;
    if (b >= h) b = h - 1;
    const float *p = low + (long)a * w * c, *q = low + (long)b * w * c;
    const v4 most = SPLAT(.75f), less = SPLAT(.25f);
    for (int g = 0; g < c; g += 4, p += 4 * w, q += 4 * w) {
        const v4 v = LOAD(by + g);
        v4 last = LOAD(p) * most + LOAD(q) * less;
        STORE(y, MLA(last, LOAD(skip), v));
        y += 4; skip += 4;
        for (int x = 4; x < 4 * w; x += 4, y += 8, skip += 8) {
            v4 now = LOAD(p + x) * most + LOAD(q + x) * less;
            STORE(y, MLA(last * most + now * less, LOAD(skip), v));
            STORE(y + 4, MLA(last * less + now * most, LOAD(skip + 4), v));
            last = now;
        }
        STORE(y, MLA(last, LOAD(skip), v));
        y += 4; skip += 4;
    }
}

typedef void (*Finish)(const Net *, const float *, uint8_t *, int);

/* ``x`` (w x h) becomes 2w x 2h. Each finished row goes to ``finish``, or to ``y``. */
static void rise(const Net *net, const Up *u, const float *x, const float *skip, const float *skip_sums, float *y, int w, int h, Finish finish, uint8_t *mask) {
    int c = u->low.out, ow = 2 * w, oh = 2 * h, ready = 0;
    long row = (long)ow * c;
    float *low = net->deeper, *spare = net->spare, average[128] = {0};
    Ring ring = ring_new(net->rings, ow, c, 3);
    /* This layer comes after the enlargement. Before it the result is the same, for a quarter of the work. */
    for (int r = 0; r < h; r++) mix_plain(&u->low, x + (long)r * w * u->low.in, 4 * w, low + (long)r * w * c, 4 * w, w);
    for (int r = 0; r < h; r++) sums(low + (long)r * w * c, average, w, c);
    for (int j = 0; j < c; j++) average[j] = average[j] / (w * h) + skip_sums[j] / (ow * oh);
    gate(&u->gate, average);
    for (int r = 0; r < oh; r++) {
        const float *rows[3];
        long steps[3];
        for (int j = 0; j < 3; j++) {
            int at = r - 1 + j, there = at >= 0 && at < oh;
            for (; ready <= at && ready < oh; ready++) {
                enlarge(low, skip + ready * row, average, spare, w, h, c, ready);
                mix_relu(&u->mix, spare, 4 * ow, ring_row(&ring, ready), ring.group, ow);
            }
            rows[j] = there ? ring_row(&ring, at) - 4 : net->nothing;
            steps[j] = there ? ring.group : 0;
        }
        float *to = finish ? spare + 2 * row : y + r * row;
        look(&u->look, rows, steps, to, 4 * ow, ow, 1);
        for (int g = 0; g < c / 4; g++) add(to + g * 4 * ow, to + g * 4 * ow, rows[1] + 4 + g * ring.group, 4 * ow);
        if (finish) finish(net, to, mask, r);
    }
}

/* -- the picture in, the mask out ------------------------------------------------------------------------ */
static void read_row(const uint8_t *rgb, float *to, int n) {
    int i = 0;
#if defined(__ARM_NEON)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(rgb + i);
        uint16x8_t a = vmovl_u8(vget_low_u8(v)), b = vmovl_u8(vget_high_u8(v));
        vst1q_f32(to + i, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a))), 1.f / 255));
        vst1q_f32(to + i + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(a))), 1.f / 255));
        vst1q_f32(to + i + 8, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b))), 1.f / 255));
        vst1q_f32(to + i + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b))), 1.f / 255));
    }
#endif
    for (; i < n; i++) to[i] = rgb[i] * (1.f / 255);
}

/* The first layer looks at 3x3 points with 3 channels, at every other point. These 27 numbers become the channels of a 1x1 layer. */
static void gather(const float *const *rows, float *y, int n) {
    for (int j = 0; j < 3; j++) {
        const float *p = rows[j];
        for (int x = 0; x < n; x++, p += 6, y += 4) { STORE(y, LOAD(p)); STORE(y + 4 * n, LOAD(p + 4)); y[24 * n - (8 * n - 1) * j] = p[8]; }
        y += 4 * n;
    }
}

/* The last layer: every point becomes 2 x 2. */
static void last_row(const Net *net, const float *x, uint8_t *mask, int row) {
    int n = net->w / 2;
    uint8_t *top = mask + (long)2 * row * net->w, *low = top + net->w;
    float *to = net->spare;                /* free by now */
    mix_plain(&net->last, x, 4 * n, to, 4 * n, n);
    const v4 least = SPLAT(0.f), most = SPLAT(1023.f);
    for (int i = 0; i < n; i++, to += 4) {
#if defined(__ARM_NEON)
        uint32x4_t v = vcvtq_u32_f32(vminq_f32(vmaxq_f32(vld1q_f32(to), least), most));
        uint16x4_t at = vmovn_u32(v);
        uint64_t four = vget_lane_u64(vreinterpret_u64_u16(at), 0);
        top[2 * i] = net->bend[four & 1023]; top[2 * i + 1] = net->bend[four >> 16 & 1023];
        low[2 * i] = net->bend[four >> 32 & 1023]; low[2 * i + 1] = net->bend[four >> 48];
#else
        float at[4];
        STORE(at, MINV(MAXV(LOAD(to), least), most));
        top[2 * i] = net->bend[(int)at[0]]; top[2 * i + 1] = net->bend[(int)at[1]];
        low[2 * i] = net->bend[(int)at[2]]; low[2 * i + 1] = net->bend[(int)at[3]];
#endif
    }
}

/* -- everything ------------------------------------------------------------------------------------------- */
static void net_free(Net *n) {
    if (!n) return;
    for (int i = 0; i < n->many; i++) release(n->owned[i]);
    free(n);
}

static Net *net_new(const float *weights, int count, int w, int h) {
    static const int shape[7][7] = {     /* size, step, in, wide, out, bend, few of its gate (0: none) */
        {3, 2, 16, 72, 24, RELU, 0}, {3, 1, 24, 88, 24, RELU, 0}, {5, 2, 24, 96, 32, SWISH, 24}, {5, 1, 32, 128, 32, SWISH, 32},
        {5, 1, 32, 128, 32, SWISH, 32}, {5, 1, 32, 96, 32, SWISH, 24}, {5, 1, 32, 96, 32, SWISH, 24}};
    static const int up[3][2] = {{128, 24}, {24, 16}, {16, 16}};
    if (count != 106401 || w % 64 || h % 16 || w < 64 || h < 32) return NULL;
    Net *n = calloc(1, sizeof *n);
    if (!n) return NULL;
    Reader r = {weights, n};
    n->w = w; n->h = h;
    const float *a = take(&r, 16 * 27), *b = take(&r, 16);
    float first[16 * 28 + 16] = {0};
    for (int o = 0; o < 16; o++) {
        for (int i = 0; i < 27; i++) first[o * 28 + (i % 9 < 8 ? i / 9 * 8 + i % 9 : 24 + i / 9)] = a[o * 27 + i % 3 * 9 + i / 3];
        first[16 * 28 + o] = b[o];
    }
    n->first = read_mix(&(Reader){first, n}, 28, 16);
    n->start = read_mix(&r, 16, 16);
    n->start_look = read_look(&r, 16, 3);
    n->start_gate = read_gate(&r, 16, 8);
    n->start_mix = read_mix(&r, 16, 16);
    for (int i = 0; i < 7; i++) {
        const int *s = shape[i];
        Block *z = &n->block[i];
        z->k = s[0]; z->s = s[1]; z->in = s[2]; z->wide = s[3]; z->out = s[4]; z->act = s[5]; z->gated = s[6];
        z->grow = read_mix(&r, s[2], s[3]);
        z->look = read_look(&r, s[3], s[0]);
        if (s[6]) z->gate = read_gate(&r, s[3], s[6]);
        z->shrink = read_mix(&r, s[3], s[4]);
    }
    n->wide = read_mix(&r, 32, 128);
    n->wide_gate = read_mix(&r, 32, 128);
    for (int i = 0; i < 3; i++) {
        int in = up[i][0], c = up[i][1];
        n->up[i].low = read_mix(&r, in, c);
        n->up[i].gate = read_gate(&r, c, c);
        n->up[i].mix = read_mix(&r, c, c);
        n->up[i].look = read_look(&r, c, 3);
    }
    a = take(&r, 64); b = take(&r, 1);
    float last[4 * 16 + 4];                  /* its results are places in ``bend`` */
    for (int o = 0; o < 4; o++) {
        for (int i = 0; i < 16; i++) last[o * 16 + i] = a[i * 4 + o] * 64;
        last[64 + o] = b[0] * 64 + 512;
    }
    n->last = read_mix(&(Reader){last, n}, 16, 4);
    for (int i = 0; i < 1024; i++) n->bend[i] = (uint8_t)(255.f / (1.f + expf(-(i + .5f - 512) / 64)) + .5f);
    long half = (long)(w / 2) * (h / 2), quarter = half / 4, eighth = half / 16, sixteenth = half / 64;
    n->rings = room(n, 5L * (w / 4 + 2 * EDGE) * 128 + 3L * (w / 2 + 2 * EDGE) * 16 + 3L * (w + 4) * 3);
    n->spare = room(n, 3L * (w / 2) * 16 + (w / 4) * 128L);
    n->nothing = room(n, (w + 8) * 4L);
    n->half = room(n, half * 16);
    n->quarter = room(n, quarter * 16 * 2);
    n->eighth = room(n, eighth * 24 * 3);
    n->deep = room(n, sixteenth * (32 * 2 + 128));
    n->deeper = room(n, sixteenth * 128 + quarter * 24);
    if (n->failed) { net_free(n); return NULL; }
    return n;
}

/* ``rgb`` has 3 bytes per point, the mask gets one: how likely this is a person. */
static void net_run(Net *n, const uint8_t *rgb, uint8_t *mask) {
    int w = n->w, h = n->h, hw = w / 2, hh = h / 2, qw = w / 4, qh = h / 4, ready = 0, wide = (w + 4) * 3;
    /* half the size, and at once a quarter */
    Ring ring = ring_new(n->rings, hw, 16, 3);
    float *picture = ring.at + 3 * ring.row, average[128] = {0}, *quarter = n->quarter;
    memset(picture, 0, (size_t)wide * 12);
    memset(n->half_sums, 0, sizeof n->half_sums);
    for (int r = 0; r < qh; r++) {
        const float *rows[3];
        long steps[3];
        for (int j = 0; j < 3; j++) {
            int at = 2 * r + j;
            for (; ready <= at && ready < hh; ready++) {
                const float *in[3];
                for (int i = 0; i < 3; i++) {
                    int y = 2 * ready + i;
                    float *line = picture + (y % 3) * wide;
                    if (y < h && (i > 0 || !ready)) read_row(rgb + (long)y * w * 3, line, w * 3);
                    in[i] = y < h ? line : n->nothing;
                }
                float *half = n->half + (long)ready * hw * 16;
                gather(in, n->spare, hw);
                mix_swish(&n->first, n->spare, 4 * hw, half, 4 * hw, hw);
                sums(half, n->half_sums, hw, 16);
                mix_relu(&n->start, half, 4 * hw, ring_row(&ring, ready), ring.group, hw);
            }
            rows[j] = at < hh ? ring_row(&ring, at) : n->nothing;
            steps[j] = at < hh ? ring.group : 0;
        }
        float *row = quarter + (long)r * qw * 16;
        look(&n->start_look, rows, steps, row, 4 * qw, qw, 2);
        sums(row, average, qw, 16);
    }
    for (int j = 0; j < 16; j++) average[j] /= qw * qh;
    gate(&n->start_gate, average);
    float *skip = quarter + (long)qw * qh * 16;
    for (int r = 0; r < qh; r++) {
        float *row = quarter + (long)r * qw * 16;
        weigh(row, average, qw, 16);
        mix_plain(&n->start_mix, row, 4 * qw, skip + (long)r * qw * 16, 4 * qw, qw);
    }
    /* an eighth, a sixteenth */
    int ew = w / 8, eh = h / 8, dw = w / 16, dh = h / 16;
    float *e0 = n->eighth, *e1 = e0 + ew * eh * 24, *up1 = e1 + ew * eh * 24, *d0 = n->deep, *d1 = d0 + dw * dh * 32, *all = d1 + dw * dh * 32;
    const Block *b = n->block;
    block(n, b, skip, e0, qw, qh, 0);
    block(n, b + 1, e0, e1, ew, eh, 1);
    block(n, b + 2, e1, d0, ew, eh, 0);
    block(n, b + 3, d0, d1, dw, dh, 1);
    block(n, b + 4, d1, d0, dw, dh, 1);
    block(n, b + 5, d0, d1, dw, dh, 1);
    block(n, b + 6, d1, d0, dw, dh, 1);
    float mean[32] = {0};
    for (int r = 0; r < dh; r++) sums(d0 + r * dw * 32, mean, dw, 32);
    for (int j = 0; j < 32; j++) mean[j] /= dw * dh;
    mix_one(&n->wide_gate, mean, average, PLAIN);
    share(average, 128);
    for (int r = 0; r < dh; r++) {
        mix_relu(&n->wide, d0 + r * dw * 32, 4 * dw, all + r * dw * 128, 4 * dw, dw);
        weigh(all + r * dw * 128, average, dw, 128);
    }
    /* and back */
    float e1_sums[24] = {0}, skip_sums[16] = {0};
    for (int r = 0; r < eh; r++) sums(e1 + r * ew * 24, e1_sums, ew, 24);
    for (int r = 0; r < qh; r++) sums(skip + r * qw * 16, skip_sums, qw, 16);
    rise(n, &n->up[0], all, e1, e1_sums, up1, dw, dh, NULL, NULL);
    rise(n, &n->up[1], up1, skip, skip_sums, quarter, ew, eh, NULL, NULL);
    rise(n, &n->up[2], quarter, n->half, n->half_sums, NULL, qw, qh, last_row, mask);
}

/* -- the room -----------------------------------------------------------------------------------------------
 * The network alone is not good enough for whole people a few steps away: it loses hands, feet and arms next to the head,
 * and takes the wall between two legs for a part of them. But the camera stands still. So each place remembers two views of
 * it, for example a wall and a sleeve, and how much of a person the network has seen in each of them so far. The view with
 * less of a person is the room. What looks like the room is no person, and what differs from it and hangs together with
 * somebody is. All opinions are added up as evidence: above 0 speaks for a person, below 0 against one. */
enum { NET_W = 256, NET_H = 144, NET_N = NET_W * NET_H };       /* what the network sees */
enum { W = NET_W / 2, H = NET_H / 2, N = W * H };               /* everything else. The edges come from the large picture */
enum { ARM = 30, PATIENCE = 90, GAPS = 64 }; /* how far a hand can be from a person, for how many pictures they stay without the network, how many wrists there may be */
enum { LONG = 300, START = 60, NOW = 15, LOOK = 5 };   /* pictures: a thing has not moved for so long, the camera starts, just now, how often this looks */
enum { STRANGERS = 20 };                                /* so many places of somebody new are worth a look at once */
enum { ACROSS = 5, FULL_W = ACROSS * W, FULL_H = ACROSS * H, FULL_N = FULL_W * FULL_H };   /* the camera picture for the display */
/* A color, how much of a person it was, in how many pictures, and whether it was there when the camera started. ``person``
 * below 0: a thing that the network takes for a person. */
typedef struct { float *y, *cb, *cr, *person, *seen, *first; } View;
typedef struct {
    Net *net;
    int pictures;                           /* since the camera has started */
    float *memory;
    float *y, *cb, *cr;                     /* the small picture */
    View empty, other;                      /* the room, and what else has been there */
    float steady;                           /* takes the changes of the exposure out of the brightness */
    float light, noise, shift[2];           /* of the whole picture, in comparison with the room that has been learned */
    float *local;                           /* the light at each place */
    float *before, *mask, *sum;             /* the last brightness, the mask and its evidence */
    float *anchor, *still;                  /* the brightness since something has moved here, and for how many pictures that is */
    float *recent;                          /* for how many more pictures somebody whom the network has seen here may stay */
    float *p, *evidence, *known, *box[6];
    float *from_other, *hit, *held;
    float opinion[256];
    uint8_t rgb[NET_N * 3], found[NET_N], part[N];
    uint8_t alive[N], near_life[N];         /* here, or close to here, is something that has moved like a person */
    uint8_t woken[N];                       /* here is something that has begun to move at a thing, and still touches it */
    uint8_t news[N];                        /* here is something else than the room */
    float answer[N];                        /* what the network says now, without its former opinion */
    uint8_t looked[N], fresh[N];                       /* 1 where ``p`` is what the network says of this very picture */
    int gap[GAPS], gaps;                    /* places between a sleeve and a hand that look like a shadow */
    float gap_is[GAPS];
    int upset;                              /* in how many pictures in a row the room does not fit */
    int restless;                           /* in how many looks in a row, every ``LOOK`` pictures, something has moved in a good part of the picture */
    int looks, search, turn, lost;          /* how often the network has looked, where next, and how often in a row it has overlooked somebody */
    int next[2];                            /* the left side and the width of the part where it looks next */
    int vague;                              /* it has looked at the whole picture this time, in which it overlooks a lot */
    uint8_t detail[FULL_N];                 /* the empty room in the size of the camera picture: 128 and what it is brighter than the small room */
    uint8_t fine[N];                        /* how often that has been looked at here */
    int todo[N], also[N];
} Cut;

/* A loop over many planes of ``N`` places. By itself a Raspberry Pi 3 reads ahead in few of them, and waits for the memory most of the time. So
 * this goes in pieces of 16 places, which is a line of its cache, and asks for the lines of all these planes two pieces early. There a loop
 * over 16 planes took 2.0 ms, and now takes 0.7. */
ALWAYS int early(const float *const *planes, int many, int i) { for (int k = 0; k < many; k++) __builtin_prefetch(planes[k] + i); return 1; }
#define EARLY(i, ...) early((const float *const[]){__VA_ARGS__}, (int)(sizeof (const float *const[]){__VA_ARGS__} / sizeof(float *)), i)
#define PLACES(i, ...) for (int piece_ = 0; piece_ < N; piece_ += 16) for (int once_ = EARLY(piece_ + 32, __VA_ARGS__); once_; once_ = 0) \
    APART for (int i = piece_; i < piece_ + 16; i++)
#define NEXT_ROW(...) for (int x_ = W; x_ < 2 * W; x_ += 16) EARLY(x_, __VA_ARGS__)       /* the same for a loop that goes row by row */

ALWAYS float least(float a, float b) { return a < b ? a : b; }
ALWAYS float most(float a, float b) { return a > b ? a : b; }
ALWAYS float within(float x, float low, float high) { return least(most(x, low), high); }
/* Yes is 1 and no is 0. Without branches the compiler works on four places at a time. */
ALWAYS float above(float a, float b) { return a > b ? 1.f : 0.f; }
ALWAYS float pick(float yes, float a, float b) { return yes > 0.f ? a : b; }
/* From 0 at ``low`` to 1 at ``high``, in a straight line, and softly. */
ALWAYS float ramp(float x, float low, float high) { return within((x - low) * (1.f / (high - low)), 0.f, 1.f); }
ALWAYS float ease(float x, float low, float high) { x = ramp(x, low, high); return x * x * (3.f - 2.f * x); }

/* Row ``y`` of a plane in the size ``tw`` x ``th``. Each point is the average of those that it covers. The plane is ``w`` x ``h``
 * large, its rows are ``row`` apart. */
static void shrink(const uint8_t *from, int row, int w, int h, uint8_t *to, int tw, int th, int y) {
    uint16_t line[2049];
    int top = y * h / th, end = (y + 1) * h / th;
    if (end == top) end++;
    memset(line, 0, sizeof line);
    for (int r = top; r < end; r++) {
        const uint8_t *p = from + (long)r * row;
        for (int x = 0; x < w; x++) line[x] += p[x];
    }
    uint32_t share[17] = {0};
    for (int i = 1; i < 17; i++) share[i] = 65536 / (i * (end - top));
    for (int x = 0, a = 0, at = 0; x < tw; x++) {
        uint32_t all = line[a++], many = 1;
        for (at += w; a * tw < at; a++, many++) all += line[a];
        to[x] = (uint8_t)((all * share[many & 15] + 32768) >> 16);
        if (a * tw > at) a--;                   /* the next one covers this point too: the plane is smaller than the result */
    }
}

/* The average around each point, ``r`` to all sides. At the border the last point counts for those that are missing. */
static void blur(const float *from, float *to, int r) {
    float column[W], row[W + 64], share = 1.f / ((2 * r + 1) * (2 * r + 1));
    for (int x = 0; x < W; x++) column[x] = from[x] * (r + 1);
    for (int y = 0; y < r; y++) for (int x = 0; x < W; x++) column[x] += from[y * W + x];
    for (int y = 0; y < H; y++, to += W) {
        const float *in = from + (y + r < H ? y + r : H - 1) * W, *out = from + (y > r ? y - r - 1 : 0) * W;
        NEXT_ROW(in, to);
        for (int x = 0; x < W; x++) column[x] += in[x] - (y ? out[x] : from[x]);
        for (int x = 0; x < r; x++) { row[x] = column[0]; row[W + r + x] = column[W - 1]; }
        memcpy(row + r, column, sizeof column);
        float sum = 0.f;
        for (int x = 0; x < 2 * r; x++) sum += row[x];
        for (int x = 0; x < W; x++) { sum += row[x + 2 * r]; to[x] = sum * share; sum -= row[x]; }
    }
}

/* Marks in ``part`` what hangs together with somebody who lives and of whom the network is sure, and is no further away than an arm is long. */
static void connect(Cut *c, const float *evidence) {
    enum { SOME = 1, SURE = 2, SEEN = 4 };
    static const int step[4] = {-1, 1, -W, W};
    uint8_t at[N + 2 * W + 2] = {0}, *in = at + W + 1, *part = c->part;
    int many = 0;
    PLACES(i, c->p, c->held, evidence) {
        const int sure = ((c->p[i] > .6f) & c->near_life[i]) | (c->held[i] > 0.f);
        in[i] = (uint8_t)(sure | (evidence[i] > -.4f) | sure << 1);
    }
    /* The way leads over small gaps, so each place includes its neighbors. */
    for (int i = 0; i < N; i++) part[i] = (in[i - W - 1] | in[i - W] | in[i - W + 1] | in[i - 1] | in[i] | in[i + 1] | in[i + W - 1] | in[i + W] | in[i + W + 1]) & SOME;
    for (int i = 0; i < N; i++) if (in[i] & SURE) { part[i] |= SEEN; c->todo[many++] = i; }
    for (int next = 0, far = 0, ring = many; next < many && far < ARM; next++) {
        if (next == ring) { far++; ring = many; }
        const int i = c->todo[next];
        for (int j = 0; j < 4; j++) {
            const int k = i + step[j];
            if (k < 0 || k >= N || part[k] != SOME) continue;
            part[k] |= SEEN;
            c->todo[many++] = k;
        }
    }
    for (int i = 0; i < N; i++) part[i] = part[i] >> 2;
}

/* Something has begun to move right at a thing, in ``many`` places of ``todo``. Nobody has come there from elsewhere. So it
 * may be somebody who has only sat very still so far, and now moves an arm. Then a part of the thing is gone, and the
 * network sees nobody in its place. In this case it was no thing: forget that. Returns whether there still is one. */
static int wake(Cut *c, int many, uint8_t *in) {
    uint8_t seen[N] = {0};
    int all = 0, gone = 0;
    for (int next = -many; next < all; next++) {
        const int i = next < 0 ? c->todo[next + many] : c->also[next];
        for (int y = -W; y <= W; y += W) for (int x = -1; x <= 1; x++) {
            const int k = i + y + x;
            if (k >= 0 && k < N && !seen[k] && (c->empty.person[k] < 0.f || c->other.person[k] < 0.f)) { seen[k] = 1; c->also[all++] = k; }
        }
        if (next >= 0) gone += c->p[i] < .4f && (c->hit[i] == 0.f || (c->from_other[i] > 0.f ? c->other : c->empty).person[i] >= 0.f);
    }
    if (gone * 25 < all || !all) return all > 0;
    for (int next = 0; next < all; next++) {
        const int i = c->also[next];
        for (int k = 0; k < 2; k++) {
            const View v = k ? c->other : c->empty;
            if (v.person[i] < 0.f) { v.person[i] = 1.f; v.seen[i] = 0.f; }
        }
        in[i] = 4;
    }
    return 0;
}

/* Has something moved in the ``many`` places of ``todo``, in ``moves`` of them, that has not moved in the whole picture? If the
 * light goes on or off, something changes everywhere. But whoever stands close to the camera and swings both arms also
 * uncovers a lot of the room, so only what is further away than that counts for the rest. And in a game everybody moves at the same
 * time: where others are, and right beside them, nothing speaks against somebody new. */
static int moves_alone(const Cut *c, int many, int moves, const uint8_t *in) {
    int left = W, right = 0, top = H, rest = 0, others = 0;
    if (moves * 20 <= many) return 0;
    for (int next = 0; next < many; next++) {
        const int x = c->todo[next] % W, y = c->todo[next] / W;
        left = x < left ? x : left; right = x > right ? x : right; top = y < top ? y : top;
    }
    left -= ARM / 2; right += ARM / 2; top -= ARM / 3;
    for (int r = 0; r < H; r++) for (int x = 0; x < W; x++) if ((r < top || x < left || x > right) && !(in[r * W + x] | in[r * W + x - 3] | in[r * W + x + 3] | in[r * W + x - 6] | in[r * W + x + 6])) { rest++; others += c->still[r * W + x] < NOW; }
    if (rest < N / 10) return moves * 4 > many;
    return moves * (long)rest > 3L * others * many;
}

/* The network takes some things for people: a coat on a hook, a poster, a tree. But people move, at least a little. So
 * somebody new counts only after the first movement, and stays from then on, also without any further movement. A thing that
 * was there when the camera started and has not moved for a long time belongs to the room, also if somebody touches it later. */
static void find_things(Cut *c) {
    uint8_t at[N + 2 * W + 2] = {0}, *in = at + W + 1, woken[N] = {0};
    int all = 0;
    for (int i = 0; i < N; i++) { in[i] = (c->mask[i] > .5f) | (c->p[i] > .5f); all += c->still[i] < NOW; }
    /* A camera that shakes or is held in a hand. Nobody can tell what moves by itself, but whoever plays must not stay invisible. */
    if (c->pictures % LOOK == 0) c->restless = all * 4 > N ? c->restless + 1 : 0;
    for (int from = 0; from < N; from++) {
        if (in[from] != 1) continue;
        int many = 1, moves = 0, moved = 0, first = 0, alive = 0, awake = 0;
        c->todo[0] = from; in[from] = 2;
        for (int next = 0; next < many; next++) {
            const int i = c->todo[next];
            moves += c->still[i] < NOW; moved += c->still[i] < LONG; alive += c->alive[i]; awake |= c->woken[i];
            first += (c->from_other[i] > 0.f ? c->other : c->empty).first[i] > 0.f;
            for (int y = -W; y <= W; y += W) for (int x = -1; x <= 1; x++) {
                const int k = i + y + x;
                if (k >= 0 && k < N && in[k] == 1) { in[k] = 2; c->todo[many++] = k; }
            }
        }
        const int living = alive * 4 >= many || c->restless > 5 || moves_alone(c, many, moves, in);
        for (int next = 0; next < many; next++) in[c->todo[next]] = living ? 4 : 2;
        if (living && (awake || alive * 4 < many) && wake(c, many, in)) for (int next = 0; next < many; next++) woken[c->todo[next]] = 1;
        if (living || moved * 100 > many || first * 10 < many * 9) continue;
        for (int next = 0; next < many; next++) for (int y = -W; y <= W; y += W) for (int x = -1; x <= 1; x++) {
            const int k = c->todo[next] + y + x;
            if (k >= 0 && k < N && c->still[k] >= LONG && c->hit[k] > 0.f) (c->from_other[k] > 0.f ? c->other : c->empty).person[k] = -1.f;
        }
    }
    for (int i = 0; i < N; i++) c->alive[i] = in[i] == 4;
    memcpy(c->woken, woken, N);
    memset(c->near_life, 0, N);
    for (int r = 0; r < H; r++) for (int x = 0; x < W; x++) if (c->alive[r * W + x])
        for (int y = r > 2 ? r - 2 : 0; y < H && y <= r + 2; y++) memset(c->near_life + y * W + (x > 2 ? x - 2 : 0), 1, (size_t)(x > 2 ? (x < W - 2 ? 5 : W + 2 - x) : x + 3));
}

/* A color in full light. In less light it is not only darker, but paler too. */
ALWAYS float full(float color, float light) { return 128.f + (color - 128.f) / light; }

/* The light may change, and with it the whole room: for all of it, and a little different in each corner. */
static void compare_light(Cut *c) {
    const float *restrict y = c->y, *restrict cb = c->cb, *restrict cr = c->cr, *restrict p = c->p, *restrict mask = c->mask, *restrict known = c->known;
    const View room = c->empty;
    float *restrict now = c->box[0], *restrict then = c->box[1], *restrict local = c->local;
    float many = 0.f, all_now = 0.f, all_then = 0.f, blue = 0.f, red = 0.f, off = 0.f;
    PLACES(i, p, known, mask, y, room.y, now, then) {
        const float sure = above(.1f, p[i]) * above(known[i], .5f) * above(.3f, mask[i]), a = sure * y[i], b = sure * room.y[i];
        now[i] = a; then[i] = b;
        many += sure; all_now += a; all_then += b;
    }
    const int enough = many > N / 18.f;
    const float light = c->light = enough ? within(all_now / most(all_then, 1.f), .4f, 2.5f) : 1.f;
    PLACES(i, p, known, mask, cb, cr, room.cb, room.cr) {
        const float sure = above(.1f, p[i]) * above(known[i], .5f) * above(.3f, mask[i]);
        blue += sure * (full(cb[i], light) - room.cb[i]); red += sure * (full(cr[i], light) - room.cr[i]);
    }
    c->shift[0] = enough ? blue / many : 0.f; c->shift[1] = enough ? red / many : 0.f;
    if (!enough) { for (int i = 0; i < N; i++) local[i] = 1.f; return; }
    blur(now, c->box[2], 7); blur(then, c->box[3], 7); blur(c->box[2], now, 7); blur(c->box[3], then, 7);
    PLACES(i, local, now, then) local[i] = within((now[i] + 2.f) / (then[i] * light + 2.f), .6f, 1.6f) * light;
    PLACES(i, p, known, mask, y, cb, cr, room.y, room.cb, room.cr, local) off += above(.1f, p[i]) * above(known[i], .5f) * above(.3f, mask[i]) * least(fabsf(y[i] - room.y[i] * local[i]) + fabsf(full(cb[i], local[i]) - room.cb[i] - c->shift[0]) + fabsf(full(cr[i], local[i]) - room.cr[i] - c->shift[1]), 12.f);
    c->noise += (off / many - c->noise) * .1f;
}

/* Many cameras change their exposure again and again. This follows how bright the whole picture gets, from one picture to
 * the next, without whatever moves in it. The brightness times the result stays the same. */
static float follow_light(Cut *c) {
    const float *restrict y = c->y, *restrict before = c->before;
    float gain = 1.f;
    for (int turn = 0; turn < 3; turn++) {
        const float near = turn ? 6.f : 999.f;
        float now = 1.f, then = 1.f;
        for (int i = 0; i < N; i++) {
            const float same = above(near, fabsf(y[i] - before[i] * gain));
            now += same * y[i]; then += same * before[i];
        }
        gain = now / then;
    }
    return c->steady = within(c->steady / gain, .1f, 10.f);
}

/* Remembers what has been seen. Close to a person the network overlooks feet and hands, so its no counts less there. But where
 * somebody has been, and now is something else that is not a person, that is what was behind them. */
static void learn_views(Cut *c) {
    const View a = c->empty, b = c->other;
    const float *restrict y = c->y, *restrict cb = c->cb, *restrict cr = c->cr, *restrict p = c->p, *restrict held = c->held, *restrict local = c->local;
    const float *restrict hit = c->hit, *restrict from_other = c->from_other;
    const float blue = c->shift[0], red = c->shift[1], start = c->pictures <= START;
    float *restrict near = c->box[0], *restrict small = c->box[1], *restrict other = c->box[2];
    blur(near, other, 4);
    PLACES(i, a.y, a.cb, a.cr, a.person, a.seen, a.first, b.y, b.cb, b.cr, b.person, b.seen, b.first, y, cb, cr, local, hit, from_other, held, p, small, other) {
        const float ay = a.y[i], au = a.cb[i], av = a.cr[i], ap = a.person[i], as = a.seen[i], by = b.y[i], bu = b.cb[i], bv = b.cr[i], bp = b.person[i], bs = b.seen[i], af = a.first[i], bf = b.first[i];
        const float yy = y[i] / local[i], u = full(cb[i], local[i]) - blue, v = full(cr[i], local[i]) - red, same = hit[i];
        /* A new view takes the place of the second one, or of the first one as long as there is none. */
        const float in_b = pick(same, from_other[i], above(as, 0.f)), in_a = 1.f - in_b, na = as * most(same, in_b), nb = bs * most(same, in_a), learn = 1.f - held[i];
        const float behind = pick(in_b, ramp(ap, .6f, .9f), ramp(bp, .6f, .9f)), person = most(p[i], .45f * ramp(other[i], .02f, .2f) * (1.f - behind));
        const float share_a = pick(above(na, 3.5f), pick(above(na, 9.5f), .05f, .14f), pick(above(na, .5f), .35f, 1.f)) * in_a;
        const float share_b = pick(above(nb, 3.5f), pick(above(nb, 9.5f), .05f, .14f), pick(above(nb, .5f), .35f, 1.f)) * in_b;
        const float ay2 = ay + (yy - ay) * share_a, au2 = au + (u - au) * share_a, av2 = av + (v - av) * share_a, as2 = least(na + in_a, 250.f);
        const float by2 = by + (yy - by) * share_b, bu2 = bu + (u - bu) * share_b, bv2 = bv + (v - bv) * share_b, bs2 = least(nb + in_b, 250.f);
        const float ap1 = most(ap, 0.f), ap2 = pick(above(0.f, ap) * above(na, .5f), ap, ap1 + (person - ap1) * learn * most((float)c->fresh[i], pick(above(.5f, na), 1.f, (float)c->looked[i])) * least(share_a, pick(above(na, 25.f), .03f, 1.f)));
        /* What has a new look here is told by nobody but the network itself. */
        const float seen_now = (float)c->looked[i], fresh = (float)c->fresh[i], new_b = in_b * above(.5f, nb), told = pick(fresh, person, pick(seen_now, c->answer[i], .5f));
        const float bp1 = most(bp, 0.f), bp2 = pick(above(0.f, bp) * above(nb, .5f), bp, pick(new_b, told, bp1 + (person - bp1) * learn * most(fresh, seen_now) * least(share_b, pick(above(nb, 25.f), .03f, 1.f))));
        const float af2 = pick(in_a * above(.5f, na), start, af), bf2 = pick(in_b * above(.5f, nb), start, bf);
        /* The view with less of a person is the room. A thing that has been moved belongs to the room after a moment. */
        const float turn = most(above(bs2, 5.5f) * above(ap2 - .1f, bp2), above(bs2, 45.f) * above(.1f, bp2) * in_b);
        a.y[i] = pick(turn, by2, ay2); a.cb[i] = pick(turn, bu2, au2); a.cr[i] = pick(turn, bv2, av2); a.person[i] = pick(turn, bp2, ap2); a.seen[i] = pick(turn, bs2, as2); a.first[i] = pick(turn, bf2, af2);
        b.y[i] = pick(turn, ay2, by2); b.cb[i] = pick(turn, au2, bu2); b.cr[i] = pick(turn, av2, bv2); b.person[i] = pick(turn, ap2, bp2); b.seen[i] = pick(turn, as2, bs2); b.first[i] = pick(turn, af2, bf2);
        small[i] = turn;
    }
    for (int i = 0; i < N; i++) if (small[i] > 0.f) c->fine[i] = 0;
}

/* A blue sleeve and a pale hand add up to the gray of the wall where they meet, and look like its shadow. So a gap that narrow between
 * two things of different colors belongs to the arm. Between two legs of the same color there is wall. */
static int joins(const Cut *c, int i) {
    static const int across[4] = {1, W, W + 1, W - 1};
    for (int k = 0; k < 4; k++) {
        const int j = i - across[k], l = i + across[k];
        if ((c->news[j] & c->news[l]) && fabsf(c->cb[j] - c->cb[l]) + fabsf(c->cr[j] - c->cr[l]) > 10.f) return across[k];
    }
    return 0;
}

/* Joins the opinion of the network, in ``p``, with what each place has looked like so far. The result is in ``mask``. */
static void compare(Cut *c) {
    const float *restrict y = c->y, *restrict cb = c->cb, *restrict cr = c->cr;
    float *restrict p = c->p, *restrict mask = c->mask, *restrict known = c->known, *restrict evidence = c->evidence, *restrict sum = c->sum;
    float *restrict held = c->held, *restrict recent = c->recent, *restrict local = c->local, *restrict before = c->before;
    float *restrict hit = c->hit, *restrict from_other = c->from_other, *restrict differs = c->box[3], *restrict anchor = c->anchor, *restrict still = c->still;
    const View a = c->empty, b = c->other;
    PLACES(i, known, a.person, a.seen) known[i] = (1.f - ramp(a.person[i], .05f, .5f)) * ramp(a.seen[i], 4.f, 16.f);
    compare_light(c);
    const float blue = c->shift[0], red = c->shift[1], calm = 1.f / most(1.f, c->noise / 2.5f), overall = c->light;
    float *restrict near = c->box[0], *restrict small = c->box[1], *restrict other = c->box[2];
    blur(p, near, 3);
    PLACES(i, a.y, a.cb, a.cr, a.person, a.seen, b.y, b.cb, b.cr, b.person, b.seen, local, y, cb, cr, p, near, known, differs, evidence, from_other, hit, other) {
        const float seen_a = a.seen[i], seen_b = b.seen[i], person_a = a.person[i], person_b = b.person[i], light = local[i], yy = y[i], u = full(cb[i], light) - blue, v = full(cr[i], light) - red;
        /* The shadow of an arm goes away with the arm, and faster than the light around here is known. So the wall may have any
         * light between the one around here and the one of the whole room. */
        const float should = a.y[i] * light, whole = a.y[i] * overall, dy = least(yy - least(should, whole), 0.f) + most(yy - most(should, whole), 0.f), dc = fabsf(u - a.cb[i]) + fabsf(v - a.cr[i]), off = fabsf(dy) + 1.5f * dc;
        /* A shadow is somewhat darker than the room and has the same color. */
        /* And where somebody steps aside, their shadow goes: somewhat brighter, the same color, and the network sees nobody. */
        const float ratio = (yy + 4.f) / (should + 4.f), gone = (1.f - ramp(dc, 4.f, 10.f)) * above(dy, 0.f) * above(.1f, p[i]) * (1.f - ramp(ratio, 1.2f, 1.35f));
        const float shadow = most((1.f - ramp(dc, 8.f, 18.f)) * above(0.f, dy) * within(5.f * ratio - 2.25f, 0.f, 1.f), gone);
        const float d = off * (1.f - shadow) * calm;
        differs[i] = ramp(d, 6.f, 14.f) * known[i];
        float e = 4.f * ramp(d, 4.f, 12.f) - 4.f + 4.5f * ramp(d, 12.f, 30.f);
        /* Exactly the room, and that is well known: not even a network that is sure can make a person of it. Except in the
         * middle of a person, where clothes may have the color of the wall. */
        const float exact = 1.f - ramp(off * calm, 4.f, 8.f), thing = above(0.f, person_a) * exact;
        e -= 4.f * exact * (1.f - ramp(person_a, .02f, .2f)) * ramp(seen_a, 10.f, 30.f) * most(1.f - ramp(near[i], .95f, .99f), thing);
        p[i] *= 1.f - thing;
        evidence[i] = (e - above(shadow, .5f) * most(e + 1.f, 0.f)) * known[i];
        /* Which of the two views is this? What the network thought of it before counts too. */
        const float db = fabsf(yy - b.y[i] * light) + 1.5f * (fabsf(u - b.cb[i]) + fabsf(v - b.cr[i]));
        const float da = off + 999.f * above(.5f, seen_a), dd = db + 999.f * above(.5f, seen_b), second = above(da, dd), same = above(14.f, least(da, dd) * calm);
        from_other[i] = second;
        hit[i] = same;
        other[i] = same * 3.f * ((1.f - second) * above(seen_a, 4.5f) * ramp(person_a, .55f, .9f) + second * above(seen_b, 4.5f) * ramp(person_b, .55f, .9f));
    }
    /* A former opinion does not count where the room can be seen again. */
    for (int i = 0; i < N; i++) near[i] = c->opinion[(int)((evidence[i] < -.5f ? least(p[i], c->answer[i]) : p[i]) * 255.f)];
    PLACES(i, recent, near, y, before, differs, held, mask, p, evidence, other, hit, from_other, a.seen, b.seen, small) {
        const float now = most(recent[i] - 1.f, 0.f), net = near[i];
        /* A fast hand is blurred and pale. The network does not know it, but something moves there and it is not the room. */
        const float fast = 3.f * ramp(fabsf(y[i] - before[i]), 5.f, 15.f) * differs[i];
        recent[i] = now;
        held[i] = above(mask[i], .6f) * above(.4f, p[i]) * most(above(evidence[i], 2.f), above(other[i], 1.5f)) * above(now, 0.f);
        /* Close to a person the network often overlooks something. A no may not count more than a yes, or thin arms get lost
         * between their neighbors. It counts even less where a moment ago was the well known room and now is something else: a hand. */
        const float fresh = most(1.f - hit[i], from_other[i] * (1.f - ramp(b.seen[i], 10.f, 30.f))) * differs[i] * ramp(a.seen[i], 20.f, 60.f);
        small[i] = most(least(net, 0.f) * (.45f - .35f * fresh) + most(net, 0.f) + evidence[i] + other[i] + fast, -3.f);
    }
    for (int i = 0; i < N; i++) c->news[i] = differs[i] > .5f;
    c->gaps = 0;
    for (int r = 1; r < H - 1; r++) for (int i = r * W + 1; i < r * W + W - 1; i++) {
        if (c->news[i] || known[i] < .5f) continue;
        const int way = joins(c, i);
        if (way && least(small[i - way], small[i + way]) > 0.f && c->gaps < GAPS) { c->gap[c->gaps] = i; c->gap_is[c->gaps++] = least(small[i - way], small[i + way]); }
    }
    for (int k = 0; k < c->gaps; k++) small[c->gap[k]] = c->gap_is[k];
    connect(c, small);
    /* The network overlooks an arm or a leg, but not most of what is there. If that much differs from the room, or something in
     * most corners of the picture, it is not the room any more: somebody has moved the camera. Then only the network counts,
     * and the room is learned again. Where the network has not looked this time, or not closely, its silence says nothing. */
    int spread = 0;
    for (int r = 0; r < H; r += H / 2) for (int x = 0; x < W; x += 8) {
        int many = 0;
        for (int y = r; y < r + H / 2; y++) for (int k = x; k < x + 8; k++) many += c->news[y * W + k];
        spread += many > 3;
    }
    float sure = 0.f, alone = 0.f;
    PLACES(i, small, p, recent, mask) {
        const float there = above(small[i], 0.f) * (float)(c->part[i] & c->looked[i] & !c->vague), known_as = most(above(p[i], .5f), above(recent[i], 0.f) * above(mask[i], .5f));
        sure += there * known_as; alone += there * (1.f - known_as);
    }
    const int upset = alone > 60.f + .5f * sure || spread > 16;
    c->upset = upset ? c->upset + 1 : c->vague ? c->upset : 0;
    /* In a single picture the network may overlook somebody who is nevertheless there, and they must not fall apart. */
    const float doubtful = (float)(spread > 16 || c->upset > 1);
    PLACES(i, small, near, evidence) {
        const float with = pick(doubtful, least(small[i], near[i]), small[i]), without = least(near[i] + least(evidence[i], 0.f), -3.f);
        small[i] = pick((float)c->part[i], with, without);
    }
    blur(small, other, 1);
    float *restrict news = c->box[3];
    for (int i = 0; i < N; i++) news[i] = c->news[i];
    const float settled = least(1.f, c->pictures / 60.f), steady = follow_light(c);
    PLACES(i, news, small, y, before, other, sum, evidence, mask, anchor, still, near, p) {
        /* What stays the same keeps its mask. That takes the flicker out of the edges, and leaves no trail behind a movement. But
         * nobody may lose a hand. It is small, and in front of a wall it may be as bright as the wall and only have another color. */
        const float hand = news[i] * (float)c->part[i] * above(small[i], 0.f), change = fabsf(y[i] - before[i]);
        const float smooth = .6f * other[i] + .4f * small[i], now = pick(hand, most(smooth, .8f * small[i]), smooth), appears = hand * above(0.f, sum[i]);
        /* Where an arm has just been and the well known room is back, nothing stays behind. */
        const float back = above(-2.9f, small[i]) * above(-3.5f, evidence[i]);
        const float keep = .6f * (1.f - most(ramp(change, 2.f, 8.f), most(appears, back))) * settled;
        sum[i] = now + (within(sum[i], -6.f, 6.f) - now) * keep;
        mask[i] = ease(sum[i], -2.2f, 2.2f);
        before[i] = y[i];
        const float even = y[i] * steady, moved = above(fabsf(even - anchor[i]) * calm, 5.f);
        anchor[i] = pick(moved, even, anchor[i]);
        still[i] = pick(moved, 0.f, still[i] + 1.f);
        near[i] = most(p[i], mask[i]);
    }
    learn_views(c);
    /* What still looks the same may stay. Perhaps it was only somebody who has come in and whom the network has not recognized yet. */
    if (c->upset == 3) {
        memset(c->fine, 0, sizeof c->fine);
        for (int i = 0; i < N; i++) if (hit[i] == 0.f || from_other[i] > 0.f) { a.seen[i] = b.seen[i] = 0.f; a.person[i] = b.person[i] = 1.f; }
    }
    /* The network has just seen somebody whom nobody knows yet, and they move: nobody has to wait for the next look. */
    int strangers = 0;
    for (int i = 0; i < N; i++) strangers += c->fresh[i] & !c->near_life[i] & (p[i] > .6f) & (still[i] < NOW);
    if (c->pictures % LOOK == 0 || strangers > STRANGERS) find_things(c);
}

/* Learns what the room looks like in the size of the camera picture, where nobody is. One part of the picture after the other: the room
 * does not run away. */
static void learn_detail(Cut *c, const uint8_t *y) {
    enum { PARTS = 8, HALF = ACROSS / 2 };
    const int part = c->pictures % PARTS * (H / PARTS);
    for (int r = most(part, 1); r < part + H / PARTS && r < H - 1; r++) for (int x = 1; x < W - 1; x++) {
        const int i = r * W + x;
        int quiet = c->known[i] > .9f && c->empty.seen[i] > 8.f;
        for (int k = -1; k < 2 && quiet; k++) for (int j = i + k * W - 1; j < i + k * W + 2; j++) quiet &= !c->news[j] & (c->mask[j] < .05f);
        if (!quiet) continue;
        const float rate = c->fine[i] < 4 ? 1.f / (1 + c->fine[i]) : .25f;
        for (int py = 0; py < ACROSS; py++) {
            const int above_ = i + (py < HALF ? -W : 0);
            const float down = (py - HALF + (py < HALF ? ACROSS : 0)) * (1.f / ACROSS);
            uint8_t *to = c->detail + (r * ACROSS + py) * FULL_W + x * ACROSS;
            const uint8_t *from = y + (r * ACROSS + py) * FULL_W + x * ACROSS;
            float line[3];
            for (int k = 0; k < 3; k++) line[k] = c->y[above_ + k - 1] + (c->y[above_ + W + k - 1] - c->y[above_ + k - 1]) * down;
            for (int px = 0; px < ACROSS; px++) {
                const int left = px < HALF ? 0 : 1;
                const float smooth = line[left] + (line[left + 1] - line[left]) * (px - HALF + (px < HALF ? ACROSS : 0)) * (1.f / ACROSS);
                to[px] = (uint8_t)(within(to[px] + (128.f + from[px] - smooth - to[px]) * rate, 0.f, 255.f) + .5f);
            }
        }
        if (c->fine[i] < 4) c->fine[i]++;
    }
}

/* The network does not see the gap between two legs, and whoever always stands at the same place never shows what is behind it. But
 * the wall and the floor go on to the left and to the right. So what looks like the room beside them in the lower half of a person,
 * with legs of another color on both sides, is that room. */
static void between_legs(const Cut *c, uint8_t *edges, uint8_t *room) {
    enum { WIDEST = 12, ASIDE = 2, FAR = 8 };
    const float *plane[3] = {c->y, c->cb, c->cr};
    int up[W] = {0};
    uint8_t down[N];                            /* how far the person goes on below each place */
    for (int i = N - 1; i >= 0; i--) down[i] = c->mask[i] > .5f ? (i + W < N ? down[i + W] : 0) + 1 : 0;
    for (int r = 0; r < H; r++) {
        const int row = r * W;
        for (int x = 0; x < W; x++) up[x] = c->mask[row + x] > .5f ? up[x] + 1 : 0;
        /* The mask may already have a hole here, but a small one with soft edges. */
        for (int x = 2; x < W - 2; x++) if (!up[x] && up[x - 1] > 1 && (up[x + 1] > 1 || up[x + 2] > 1)) up[x] = 1;
        for (int first = 0, end; first < W; first = end + 1) {
            while (first < W && !up[first]) first++;
            for (end = first; end < W && up[end]; end++);
            if (end - first < 5) continue;
            /* Legs have most of the person above them. A face between dark hair is as bright as the wall and must stay. */
            int above = 0, below = 0;
            for (int x = first; x < end; x++) { above = above > up[x] ? above : up[x]; below = below > down[row + x] ? below : down[row + x]; }
            if (above < below) continue;
            /* The room beside this person, on each side at the first place where it is known. */
            int left = -1, right = -1;
            for (int k = ASIDE; k < FAR && left < 0; k++) if (first - k >= 0 && c->known[row + first - k] > .5f) left = row + first - k;
            for (int k = ASIDE; k < FAR && right < 0; k++) if (end - 1 + k < W && c->known[row + end - 1 + k] > .5f) right = row + end - 1 + k;
            if (left < 0 && right < 0) continue;
            if (left < 0) left = right;
            if (right < 0) right = left;
            float wall[W][3], leg[3] = {0}, like[W];
            int legs = 0;
            for (int x = first; x < end; x++) {
                const float share = (x - first + .5f) / (end - first);
                float off = 0.f;
                for (int p = 0; p < 3; p++) {
                    wall[x][p] = room[4 * left + p] + (room[4 * right + p] - room[4 * left + p]) * share;
                    off += (p ? 1.5f : 1.f) * fabsf(plane[p][row + x] - wall[x][p]);
                }
                if (off < 40.f) continue;
                for (int p = 0; p < 3; p++) leg[p] += plane[p][row + x];
                legs++;
            }
            if (legs * 5 < (end - first) * 2) continue;
            for (int p = 0; p < 3; p++) leg[p] /= legs;
            for (int x = first; x < end; x++) {
                /* How much of the way from the leg to the wall is this? A narrow gap is a mixture of both. */
                float along = 0.f, all = 1.f, aside = 0.f;
                for (int p = 0; p < 3; p++) { const float way = wall[x][p] - leg[p]; along += way * (plane[p][row + x] - leg[p]); all += way * way; }
                along /= all;
                for (int p = 0; p < 3; p++) aside += fabsf(plane[p][row + x] - leg[p] - along * (wall[x][p] - leg[p]));
                like[x] = ramp(along, .2f, .5f) * (1.f - ramp(aside, 20.f, 45.f));
            }
            for (int x = first; x < end; x++) {
                if (like[x] <= 0.f) continue;
                int from = x, to = x;
                while (to < end - 1 && like[to + 1] > 0.f) to++;
                x = to;
                if (from == first || to == end - 1 || to - from >= WIDEST) continue;
                for (int k = from - 1; k <= to + 1; k++) {
                    const float sure = like[k < from ? from : k > to ? to : k], step = (leg[0] - wall[k][0]) * (1.f / 255);
                    uint8_t *here = room + 4 * (row + k), *edge = edges + 4 * (row + k);
                    if (fabsf(step) > .09f) {       /* the brightness tells them apart, as in a guided filter */
                        edge[0] = (uint8_t)(255.f * (1.f - .5f * sure));
                        edge[1] = (uint8_t)(128.5f + 8.f * within(1.4f * sure / step, -15.9f, 15.9f));
                        edge[2] = (uint8_t)(.5f * (leg[0] + wall[k][0]));
                        here[3] = 0;
                    } else {                        /* the color has to */
                        for (int p = 0; p < 3; p++) here[p] = (uint8_t)wall[k][p];
                        here[3] = (uint8_t)(255.f * sure);
                        edge[0] = (uint8_t)(255.f * (1.f - .5f * sure)); edge[1] = 128;
                    }
                }
            }
        }
    }
}

/* What the graphics chip needs for the edges, as four numbers for each point of the small picture. Close to an edge the
 * mask is a straight line of the brightness: mask = first + (second - 128) / 8 * (brightness - third). The brightness comes
 * from the large picture, so its edges become the edges of the mask (a guided filter). The fourth is the mask, very soft.
 * ``room`` gets the empty room in the light of now, and how well it is known. */
/* Whether this place has the color of a neighbor, only weaker: then it is the rim of a sleeve, with half of the wall in it. Such a
 * place stays below what the shader takes for certain, so that the wall goes. */
static int faded(const Cut *c, int i) {
    static const int around[8] = {-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1};
    const float u = c->cb[i] - c->empty.cb[i], v = c->cr[i] - c->empty.cr[i], own = u * u + v * v;
    for (int k = 0; k < 8; k++) {
        const int j = i + around[k];
        const float s = c->cb[j] - c->empty.cb[j], t = c->cr[j] - c->empty.cr[j], more = s * s + t * t, both = u * s + v * t;
        if (more > 1.7f * own && both > 0.f && both * both > .8f * own * more) return 1;
    }
    return 0;
}

/* This place belongs to somebody for certain, whatever color it has. */
static void certain(uint8_t *to, uint8_t *room, int i) {
    to[4 * i] = to[4 * i] > 215 ? to[4 * i] : 215; to[4 * i + 1] = 128; room[4 * i + 3] = 0;
}
static int between(int whole, int k, int steps) { return (int)lroundf((float)(whole * k) / steps); }
static int first_of(uint16_t *root, int k) { while (root[k] != k) k = root[k] = root[root[k]]; return k; }

/* Where a blue sleeve and a hand blur into each other they add up to the gray of the wall, only darker. The shader would take that for a
 * shadow, and the hand would be in the air beside its arm. And the wrist of a fast arm is so thin a veil that nothing at all is left of
 * it. So a piece that is so close to somebody gets a way there. */
static void wrists(Cut *c, uint8_t *to, uint8_t *room) {
    enum { REACH = 7, SMALL = 80, LONGEST = 4, COLOR = 150 };
    static const int across[4] = {1, W, W + 1, W - 1}, beside[3][2] = {{1, 1}, {1, 2}, {2, 1}};
    const float *mask = c->mask;
    float *restrict u = c->box[0], *restrict v = c->box[1], *restrict strong = c->box[2];
    uint8_t piece[N], vivid[N];                 /* piece: 0 nobody, 2 a large one, 3 a small one */
    PLACES(i, u, v, strong, c->cb, c->cr, mask) {
        u[i] = c->cb[i] - room[4 * i + 1]; v[i] = c->cr[i] - room[4 * i + 2]; strong[i] = u[i] * u[i] + v[i] * v[i];
        vivid[i] = (mask[i] >= .5f) & (strong[i] >= 40.f);
    }
    for (int r = 2; r < H - 2; r++) for (int i = r * W + 2; i < r * W + W - 2; i++) {
        if (strong[i] > COLOR || !c->part[i]) continue;
        for (int k = 0; k < 12; k++) {
            const int j = i - beside[k % 3][0] * across[k / 3], l = i + beside[k % 3][1] * across[k / 3];
            if (!(vivid[j] & vivid[l])) continue;
            /* The color turns into another one here, or there is less of it than on both sides, and those are of different colors. */
            const int turns = k % 3 == 0 && mask[i] > .5f && strong[i] < 60.f && u[j] * u[l] + v[j] * v[l] < 0.f;
            const int weak = (k % 3 == 0 || mask[i] > .25f) && least(strong[j], strong[l]) > 2.5f * strong[i] && fabsf(u[j] - u[l]) + fabsf(v[j] - v[l]) > 10.f;
            if (turns | weak) { certain(to, room, i); break; }
        }
    }
    /* The pieces, from the runs of places in each row. */
    uint16_t from[N / 2], upto[N / 2], root[N / 2], many[N / 2];
    int runs = 0, above = 0;
    memset(piece, 0, N);
    for (int r = 0; r < H; r++) {
        const int first = runs, end = r * W + W;
        for (int i = r * W; i < end; i++) {
            if (mask[i] <= .5f) continue;
            from[runs] = (uint16_t)i;
            while (i < end && mask[i] > .5f) i++;
            upto[runs] = (uint16_t)i; root[runs] = (uint16_t)runs; many[runs] = 0;
            while (above < first && upto[above] + W < from[runs]) above++;
            for (int q = above; q < first && from[q] + W <= i; q++) {
                const int one = first_of(root, q), other = first_of(root, runs);
                root[one > other ? one : other] = (uint16_t)(one > other ? other : one);
            }
            runs++;
        }
        above = first;
    }
    for (int k = 0; k < runs; k++) many[first_of(root, k)] += upto[k] - from[k];
    for (int k = 0; k < runs; k++) memset(piece + from[k], many[first_of(root, k)] > SMALL ? 2 : 3, upto[k] - from[k]);
    /* The way to somebody with the fewest places that look like the wall. Along an arm it may be longer, past a head it would show the wall. */
    for (int one = 0; one < runs; one++) {
        if (root[one] != one || many[one] > SMALL) continue;
        int places = 0;
        float color = 0.f, best = LONGEST + 1.f;
        for (int k = one; k < runs; k++) if (first_of(root, k) == one) for (int i = from[k]; i < upto[k]; i++) { c->todo[places++] = i; color += strong[i]; }
        if (color < 60.f * places) continue;    /* nothing but a piece of the wall */
        int start = 0, dx = 0, dy = 0;
        for (int k = 0; k < places; k++) {
            const int i = c->todo[k], x = i % W, r = i / W;
            for (int y = r < REACH ? -r : -REACH; y <= REACH && r + y < H; y++) for (int e = x < REACH ? -x : -REACH; e <= REACH && x + e < W; e++) {
                if (piece[i + y * W + e] != 2) continue;
                const int steps = abs(e) > abs(y) ? abs(e) : abs(y);
                float cost = .01f * (y * y + e * e) + .3f * (steps - 1);
                for (int q = 1; q < steps && cost < best; q++) if (strong[i + between(y, q, steps) * W + between(e, q, steps)] < COLOR) cost += .7f;
                if (cost < best) { best = cost; start = i; dx = e; dy = y; }
            }
        }
        if (best > LONGEST) continue;
        const int steps = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
        /* Two places wide, as an arm is: on the side where more of it can be seen. And everything beside it that has a color. */
        const int side = abs(dx) > abs(dy) ? W : 1;
        float before = 0.f, behind = 0.f;
        for (int pass = 0; pass < 2; pass++) for (int k = 0; k <= steps; k++) {
            const int i = start + between(dy, k, steps) * W + between(dx, k, steps), j = i - side, l = i + side;
            if (!pass) { if (j >= 0 && l < N) { before += strong[j]; behind += strong[l]; } continue; }
            certain(to, room, i);
            if (k == steps || j < 0 || l >= N) continue;
            certain(to, room, before > behind ? j : l);
            if (strong[j] > COLOR) certain(to, room, j);
            if (strong[l] > COLOR) certain(to, room, l);
        }
    }
}

static void refine(Cut *c, uint8_t *to, uint8_t *room) {
    enum { AROUND = 1 };
    const float *restrict y = c->y, *restrict mask = c->mask;
    float *restrict a = c->evidence, *restrict b = c->held, **box = c->box;
    for (int i = 0; i < N; i++) a[i] = y[i] * (1.f / 255);
    blur(a, box[0], AROUND);
    blur(mask, box[1], AROUND);
    PLACES(i, a, b, mask) { b[i] = a[i] * mask[i]; a[i] *= a[i]; }
    blur(a, box[2], AROUND);
    blur(b, box[3], AROUND);
    const float *restrict my = box[0], *restrict mm = box[1], *restrict yy = box[2], *restrict ym = box[3];
    PLACES(i, a, b, my, mm, yy, ym) {
        a[i] = (ym[i] - my[i] * mm[i]) / (yy[i] - my[i] * my[i] + .0006f);
        b[i] = mm[i] - a[i] * my[i];
    }
    blur(a, box[4], AROUND);
    blur(b, box[5], AROUND);
    const float *restrict slope = box[4], *restrict start = box[5];
    blur(mask, box[2], 5);
    blur(box[2], box[3], 5);
    const float *restrict soft = box[3];
    PLACES(i, slope, my, start, soft) {
        const float s = within(slope[i], -15.9f, 15.9f);
        to[4 * i] = (uint8_t)(255.f * within(slope[i] * my[i] + start[i], 0.f, 1.f) + .5f);
        to[4 * i + 1] = (uint8_t)(128.5f + 8.f * s);
        to[4 * i + 2] = (uint8_t)(255.f * my[i] + .5f);
        to[4 * i + 3] = (uint8_t)(255.f * least(soft[i], 1.f) + .5f);
    }
    const View e = c->empty;
    PLACES(i, e.y, e.cb, e.cr, c->local, c->known) {
        room[4 * i] = (uint8_t)(within(e.y[i] * c->local[i], 0.f, 255.f) + .5f);
        room[4 * i + 1] = (uint8_t)(within(128.f + (e.cb[i] + c->shift[0] - 128.f) * c->local[i], 0.f, 255.f) + .5f);
        room[4 * i + 2] = (uint8_t)(within(128.f + (e.cr[i] + c->shift[1] - 128.f) * c->local[i], 0.f, 255.f) + .5f);
        room[4 * i + 3] = (uint8_t)(255.f * c->known[i] + .5f);
    }
    /* The frame of a picture on the wall is finer than this room. As long as its ``detail`` is not known the large picture differs
     * from it, and that says nothing. The colors are never known in detail. */
    static const int beside[4] = {-1, 1, -W, W};
    for (int r = 1; r < H - 1; r++) for (int x = 1; x < W - 1; x++) {
        const int i = r * W + x;
        if (!room[4 * i + 3]) continue;
        float light = 0.f, color = 0.f;
        for (int k = 0; k < 4; k++) {
            const int j = i + beside[k];
            light = most(light, fabsf(e.y[i] - e.y[j])); color = most(color, fabsf(e.cb[i] - e.cb[j]) + fabsf(e.cr[i] - e.cr[j]));
        }
        room[4 * i + 3] = (uint8_t)(room[4 * i + 3] * (1.f - most(ramp(color, 10.f, 25.f), c->fine[i] ? 0.f : ramp(light, 8.f, 24.f))));
    }
    /* A hand may be as bright as the wall and only have another color. The brightness has no edge to offer there, so the mask itself
     * counts: rather a little too much than a lost finger. */
    for (int r = 1; r < H - 1; r++) for (int x = 1; x < W - 1; x++) {
        const int i = r * W + x;
        if (!(c->news[i] & c->part[i]) || mask[i] < .3f || fabsf(y[i] - e.y[i] * c->local[i]) > 20.f) continue;
        const uint8_t own = (uint8_t)((faded(c, i) ? 190.f : 255.f) * mask[i]);
        if (own > to[4 * i]) { to[4 * i] = own; to[4 * i + 1] = 128; }
    }
    for (int k = 0; k < c->gaps; k++) if (c->part[c->gap[k]]) {
        const int i = c->gap[k];
        to[4 * i] = (uint8_t)most(to[4 * i], 255.f * mask[i]); to[4 * i + 1] = 128; room[4 * i + 3] = 0;
    }
    wrists(c, to, room);
    between_legs(c, to, room);
}

/* Does somebody stand in the columns around ``x``? */
static int crossed(const Cut *c, int x) {
    int many = 0;
    for (int r = 0; r < H; r++) for (int k = -2; k < 2; k++) many += c->mask[r * W + x + k] > .5f;
    return many > 2;
}
/* The first column behind the person who is cut at ``x``, on the way inside. That is ``x`` if nobody is cut. */
static int reaches(const Cut *c, int x, int step) {
    if (!crossed(c, step > 0 ? x : x + 1)) return x;
    for (int far = 0; far < ARM; far++, x += step) {
        int many = 0;
        for (int r = 0; r < H; r++) many += c->mask[r * W + x] > .5f;
        if (far > 2 && many < 2) break;
    }
    return x;
}

/* What the network has ``found``, 0 where it has not looked. There its last opinion stays, also if the part that it has seen
 * ends in the middle of somebody, or if it has seen the whole picture, in which it overlooks a lot. */
static void adopt(Cut *c, const uint8_t *found) {
    enum { TRIES = 6 };
    int first = 0, end = W;
    while (first < W && !found[first]) first++;
    if (first == W) return;
    while (!found[end - 1]) end--;
    const int whole = c->vague = end - first == W;
    /* Whoever stands at the border of this part is cut there, and the network does not see them well. */
    const int from = first > 1 && !whole ? reaches(c, first, 1) : first, to = end < W - 1 && !whole ? reaches(c, end - 1, -1) + 1 : end;
    const int cut = whole || from > first || to < end;
    int people = 0, again = 0;
    for (int r = 0; r < H; r++) for (int x = first; x < end; x++) {
        const int i = r * W + x, was = c->mask[i] > .5f;
        people += was; again += was & (found[i] > 128);
    }
    /* If somebody is gone at once, the network has probably overlooked them. It gets some more tries. */
    if (!cut) c->lost = again * 2 < people ? c->lost + 1 : 0;
    memcpy(c->answer, c->p, sizeof c->answer);
    memset(c->looked, 0, sizeof c->looked);
    memset(c->fresh, 0, sizeof c->fresh);
    const int keep = whole || (c->lost > 0 && c->lost <= TRIES && !c->upset);
    for (int r = 0; r < H; r++) for (int x = first; x < end; x++) {
        const int i = r * W + x;
        const float now = (found[i] - 1) * (1.f / 254);
        c->p[i] = keep || x < from || x >= to ? most(now, c->p[i] * .9f) : now;
        c->answer[i] = now;
        c->looked[i] = 1;
        c->fresh[i] = !(keep || x < from || x >= to) || now >= c->p[i];
        if (now > .6f) c->recent[i] = PATIENCE + 1;
    }
}

/* Often the last opinion of the network has to do: it looks at two groups of people in turns, and what it overlooks from far away it
 * may have seen before. But an arm moves on, and the wall behind it must not be taken for the arm. So an old opinion counts no more
 * than what is known of the look that the place has now. If it has a new one, that may be the room, which nobody has seen behind
 * this person so far. It goes on in a straight line between the next places to the left and to the right where it is known. */
static void doubt(Cut *c) {
    const View a = c->empty, b = c->other;
    const float calm = 1.f / most(1.f, c->noise / 2.5f), blue = c->shift[0], red = c->shift[1];
    blur(c->p, c->box[0], 3);
    for (int r = 0; r < H; r++) {
        const int row = r * W;
        int next[W + 1], wall[W], before = -1;
        next[W] = -1;
        NEXT_ROW(c->known + row, a.seen + row, a.person + row, c->box[0] + row, c->p + row);
        /* In the first second nothing is known well yet, but where twice nobody has been anywhere near, that is the wall. */
        for (int x = 0; x < W; x++) wall[x] = c->known[row + x] > .5f || (c->pictures < NOW && a.seen[row + x] > 1.5f && a.person[row + x] < .05f && c->box[0][row + x] < .01f);
        for (int x = W - 1; x >= 0; x--) next[x] = wall[x] ? x : next[x + 1];
        for (int x = 0; x < W; x++) {
            const int i = row + x;
            if (wall[x]) before = x;
            if (c->fresh[i] || c->p[i] < .1f) continue;
            const float light = c->local[i], yy = c->y[i] / light, u = full(c->cb[i], light) - blue, v = full(c->cr[i], light) - red;
            const float da = a.seen[i] > .5f ? fabsf(yy - a.y[i]) + 1.5f * (fabsf(u - a.cb[i]) + fabsf(v - a.cr[i])) : 999.f;
            const float db = b.seen[i] > .5f ? fabsf(yy - b.y[i]) + 1.5f * (fabsf(u - b.cb[i]) + fabsf(v - b.cr[i])) : 999.f;
            float limit = least(da, db) * calm < 14.f ? most(da < db ? a.person[i] : b.person[i], 0.f) : 1.f;
            /* The rim of somebody who steps aside: the network takes a little of the wall for them, so the wall has been a person here too. */
            const int left = before < 0 ? next[x] : before, right = next[x] < 0 ? before : next[x];
            if (left >= 0 && limit > 0.f && c->box[0][i] < .9f) {
                const float share = right > left ? (float)(x - left) / (right - left) : 0.f;
                const int l = row + left, q = row + right;
                const float dy = yy - a.y[l] - (a.y[q] - a.y[l]) * share;
                const float dc = fabsf(u - a.cb[l] - (a.cb[q] - a.cb[l]) * share) + fabsf(v - a.cr[l] - (a.cr[q] - a.cr[l]) * share);
                /* A shadow has the color of the wall too. */
                const float off = (dc * calm < 7.f && dy < 0.f && dy > -.3f * yy ? 0.f : fabsf(dy)) + 1.5f * dc;
                if (off * calm < 14.f) limit = 0.f;
            }
            const float now = c->looked[i] ? c->answer[i] : 0.f;
            c->p[i] = most(now, least(c->p[i], limit));
            if (limit < .5f) c->answer[i] = least(c->answer[i], c->p[i]);
        }
    }
}

/* The network overlooks people who are small in what it sees, for example children, or players on both sides of a room. So
 * it looks only at the part of the picture with the people, in turns if they stand far apart. In between it looks for new
 * ones. Says so in ``next``, in points of the small picture. */
static void aim(Cut *c) {
    static const int sizes[] = {56, 72, 96, W}, search[][2] = {{0, 72}, {56, 72}, {28, 72}, {0, W}};
    enum { MARGIN = 9, EVERY = 10, NEWS = 3, SOMETHING = 40, FAR = 8 };
    int first[2] = {W, W}, last[2] = {-1, -1}, column[W], gap = 0, split = W;
    for (int x = 0; x < W; x++) {
        column[x] = 0;
        for (int r = 0; r < H; r++) column[x] += c->mask[r * W + x] > .5f;
        if (column[x] < 2) continue;
        if (last[0] >= 0 && x - last[0] > gap) { gap = x - last[0]; split = x; }
        if (last[0] < 0) first[0] = x;
        last[0] = x;
    }
    int many = last[0] >= 0;
    if (many && last[0] - first[0] + 1 + 2 * MARGIN > sizes[0] && gap > FAR) {     /* two groups */
        many = 2;
        last[1] = last[0]; first[1] = split; last[0] = split - gap;
    }
    int place[2][2] = {{0, W}, {0, W}};
    for (int k = 0; k < many; k++) {
        const int wanted = last[k] - first[k] + 1 + 2 * MARGIN;
        int i = 0;
        while (sizes[i] < W && sizes[i] < wanted) i++;
        /* It has just overlooked somebody: another part may help. */
        if (c->lost % 3 == 1 && sizes[i] < W) i++;
        const int left = (first[k] + last[k] + 1 - sizes[i]) / 2 + (c->lost % 3 == 2 ? 6 : 0);
        place[k][0] = left < 0 ? 0 : left > W - sizes[i] ? W - sizes[i] : left;
        place[k][1] = sizes[i];
    }
    /* Something new outside of these parts? */
    int news = 0, at = 0;
    for (int x = 0; x < W; x++) {
        int seen = 0;
        for (int k = 0; k < many; k++) seen |= x >= place[k][0] && x < place[k][0] + place[k][1];
        if (seen) continue;
        for (int r = 0; r < H; r++) if (c->news[r * W + x]) { news++; at += x; }
    }
    if (many && news > SOMETHING && c->looks % NEWS == 0) {
        const int left = at / news - sizes[1] / 2;
        c->next[0] = left < 0 ? 0 : left > W - sizes[1] ? W - sizes[1] : left;
        c->next[1] = sizes[1];
    } else if (!many || c->looks % (c->looks < START ? 3 : EVERY) == 0) {
        const int *next = search[c->search++ & 3];
        c->next[0] = next[0]; c->next[1] = next[1];
    } else {
        c->turn = many == 2 && !c->turn;
        c->next[0] = place[c->turn][0]; c->next[1] = place[c->turn][1];
    }
}

/* How dark and how bright the people are, in hundredths: what 3, 25, 50 and 97 of a hundred places stay below. -1 if there are too few. */
static void brightness(const Cut *c, const uint8_t *people, int *to) {
    enum { SOMEBODY = 24 };
    static const float share[4] = {.03f, .25f, .5f, .97f};
    int many = 0, tone[257] = {0};
    for (int i = 0; i < N; i++) if (people[i] > 200) { tone[(int)c->y[i]]++; many++; }
    for (int k = 0; k < 4; k++) {
        if (many < SOMEBODY) { to[k] = -1; continue; }
        const float at = share[k] * (many - 1);
        int value = 0, below = tone[0];
        while (below <= (int)at) below += tone[++value];
        int next = value;
        while (next < 255 && below <= (int)at + 1) below += tone[++next];
        to[k] = (int)(100.f * (value + (next - value) * (at - (int)at)) + .5f);
    }
}

/* One point for each column of the small picture, and what is beside them. */
typedef struct { uint64_t left, right; } Row;
_Static_assert(W == 128, "a row has two halves");
ALWAYS Row both(Row a, Row b) { return (Row){a.left | b.left, a.right | b.right}; }
ALWAYS Row wider(Row a) { return (Row){a.left | a.left << 1 | a.left >> 1 | a.right << 63, a.right | a.right >> 1 | a.right << 1 | a.left >> 63}; }
static void grow(const Row *from, Row *to) {
    for (int r = 0; r < H; r++) to[r] = wider(both(from[r], both(from[r ? r - 1 : 0], from[r < H - 1 ? r + 1 : r])));
}

/* Rectangles of two by two points that hold everything, as shares: left, top, right and bottom. Neighbors in a row are one. */
static int rectangles(const Row *there, float *to) {
    const double down = 1. / (H / 2);           /* the same last digit with every compiler */
    int many = 0;
    for (int r = 0; r < H / 2; r++) {
        const Row row = both(there[2 * r], there[2 * r + 1]);
        int from = -1;
        for (int x = 0; x <= W / 2; x++) {
            const int on = x < W / 2 && ((x < 32 ? row.left >> 2 * x : row.right >> (2 * x - 64)) & 3);
            if (on && from < 0) from = x;
            if (on || from < 0) continue;
            to[0] = (float)from / (W / 2); to[1] = (float)(r * down); to[2] = (float)x / (W / 2); to[3] = (float)((r + 1) * down);
            to += 4; many++; from = -1;
        }
    }
    return many;
}

/* Where on the display something has to be drawn for these ``edges``, as ``framing.cells`` says it in far more time. The shadow falls ``right`` and
 * ``down``, in points, and begins at ``faint``. ``alone`` and ``around`` have room for a rectangle in every second place of each row. */
API void cut_cells(const uint8_t *edges, int flip, int right, int down, int faint, float *alone, float *around, int *many) {
    Row people[H], shadow[H], more[H], falls[H];
    for (int r = 0; r < H; r++) {
        uint64_t a[2] = {0}, b[2] = {0};
        for (int x = 0; x < W; x++, edges += 4) {
            const int to = flip ? W - 1 - x : x;
            a[to >> 6] |= (uint64_t)(edges[0] || edges[1] != 128) << (to & 63);
            b[to >> 6] |= (uint64_t)(edges[3] >= faint) << (to & 63);
        }
        people[r] = (Row){a[0], a[1]}; shadow[r] = (Row){b[0], b[1]};
    }
    grow(people, more);
    many[0] = rectangles(more, alone);
    grow(more, people);
    grow(shadow, falls);
    for (int r = 0; r < H; r++) {
        Row s = falls[r > down ? r - down : 0];
        for (int k = 0; k < right; k++) { s.right = s.right << 1 | s.left >> 63; s.left = s.left << 1 | (s.left & 1); }
        people[r] = both(people[r], s);
    }
    many[1] = rectangles(people, around);
}

API void cut_free(Cut *c) {
    if (!c) return;
    net_free(c->net);
    release(c->memory);
    free(c);
}

enum { PLANES = 33, ROW = N + 80 };           /* planes at the same place of the cache would push each other out */

/* The camera has changed: forget the room. */
API void cut_forget(Cut *c) {
    memset(c->memory, 0, (size_t)PLANES * ROW * sizeof(float));
    for (int i = 0; i < N; i++) { c->empty.person[i] = c->other.person[i] = c->local[i] = 1.f; }
    memset(c->alive, 0, sizeof c->alive);
    memset(c->near_life, 0, sizeof c->near_life);
    memset(c->woken, 0, sizeof c->woken);
    memset(c->news, 0, sizeof c->news);
    memset(c->detail, 128, sizeof c->detail);
    memset(c->fine, 0, sizeof c->fine);
    c->looks = c->search = c->turn = c->lost = c->upset = c->restless = 0;
    c->next[0] = 0; c->next[1] = W;
    c->pictures = 0;
    c->light = c->steady = 1.f;
    c->noise = 3.f;
    c->shift[0] = c->shift[1] = 0.f;
}

API Cut *cut_new(const float *weights, int count) {
    Cut *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->net = net_new(weights, count, NET_W, NET_H);
    float **all[] = {&c->y, &c->cb, &c->cr, &c->empty.y, &c->empty.cb, &c->empty.cr, &c->empty.person, &c->empty.seen, &c->empty.first, &c->other.y, &c->other.cb, &c->other.cr,
                     &c->other.person, &c->other.seen, &c->other.first, &c->local, &c->before, &c->anchor, &c->still, &c->mask, &c->sum, &c->recent, &c->p, &c->evidence, &c->known, &c->from_other, &c->hit, &c->held,
                     &c->box[0], &c->box[1], &c->box[2], &c->box[3], &c->box[4], &c->box[5]};
    _Static_assert(sizeof all / sizeof *all == PLANES + 1, "one place for each");
    c->memory = c->net ? room(c->net, (long)(PLANES + 1) * ROW) : NULL;
    if (!c->memory) { c->memory = NULL; cut_free(c); return NULL; }
    c->net->many--;                             /* it belongs to us */
    for (int i = 0; i <= PLANES; i++) *all[i] = c->memory + (long)i * ROW;
    for (int i = 0; i < 256; i++) { const float p = within(i / 255.f, .0067f, .9933f); c->opinion[i] = logf(p / (1.f - p)); }
    cut_forget(c);
    return c;
}

static int wrong(int w, int h, int cw, int ch) { return w > 1920 || w < NET_W || h < NET_H || cw * 2 < w || ch * 2 < h || cw > w || ch > h; }

/* First step: the network looks at a camera picture in three planes, brightness ``w`` x ``h`` and colors ``cw`` x ``ch``, or
 * only at the part of it that starts at ``left`` and is ``wide``. ``found`` gets how sure it is of a person at each point of
 * the small picture, from 1 to 255, and 0 where it has not looked. This may run while ``cut_look`` works on the picture before. */
API int cut_find(Cut *c, const uint8_t *y, const uint8_t *cb, const uint8_t *cr, int w, int h, int cw, int ch, int left, int wide, uint8_t *found) {
    if (wrong(w, h, cw, ch) || left < 0 || wide < W / 4 || left + wide > W) return -1;
    const int first = left * w / W, all = wide * w / W, cfirst = left * cw / W, call = wide * cw / W;
    for (int r = 0; r < H; r++) {
        uint8_t l[NET_W], u[W], v[W];
        int16_t red[NET_W], green[NET_W], blue[NET_W];
        shrink(cb + cfirst, cw, call, ch, u, W, H, r);
        shrink(cr + cfirst, cw, call, ch, v, W, H, r);
        for (int x = 0; x < W; x++) {
            const int16_t a = u[x] - 128, b = v[x] - 128;
            red[2 * x] = red[2 * x + 1] = (int16_t)((179 * b) >> 7);
            green[2 * x] = green[2 * x + 1] = (int16_t)((-44 * a - 91 * b) >> 7);
            blue[2 * x] = blue[2 * x + 1] = (int16_t)((227 * a) >> 7);
        }
        for (int i = 0; i < 2; i++) {
            uint8_t *restrict rgb = c->rgb + (2 * r + i) * NET_W * 3;
            shrink(y + first, w, all, h, l, NET_W, NET_H, 2 * r + i);
            for (int x = 0; x < NET_W; x++) {
                const int16_t f = l[x] + red[x], g = l[x] + green[x], b = l[x] + blue[x];
                rgb[3 * x] = (uint8_t)(f < 0 ? 0 : f > 255 ? 255 : f);
                rgb[3 * x + 1] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
                rgb[3 * x + 2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
            }
        }
    }
    net_run(c->net, c->rgb, c->found);
    memset(found, 0, N);
    for (int r = 0; r < H; r++) {
        uint8_t *to = found + r * W + left;
        shrink(c->found, NET_W, NET_W, NET_H, to, wide, H, r);
        for (int x = 0; x < wide; x++) to[x] = (uint8_t)(1 + to[x] * 254 / 255);
    }
    return 0;
}

/* Second step: everything else, for the same picture and what has been ``found`` in it. ``colors`` gets both colors side by
 * side at half the size, ``edges`` and ``room`` what ``refine`` says, ``detail`` what the room looks like in the size of the display
 * (only for pictures of that size), ``people`` the mask, and ``facts`` the left, top, right and
 * bottom of the people, the noise of the camera in hundredths, their ``brightness``, and where to look next. Returns how
 * many points of the small picture are people. */
API int cut_look(Cut *c, const uint8_t *y, const uint8_t *cb, const uint8_t *cr, int w, int h, int cw, int ch, const uint8_t *found, uint8_t *colors, uint8_t *edges,
                 uint8_t *room, uint8_t *detail, uint8_t *people, int *facts) {
    if (wrong(w, h, cw, ch)) return -1;
    for (int r = 0; r < H; r++) {
        uint8_t line[3][W];
        shrink(y, w, w, h, line[0], W, H, r);
        shrink(cb, cw, cw, ch, line[1], W, H, r);
        shrink(cr, cw, cw, ch, line[2], W, H, r);
        for (int x = 0; x < W; x++) { c->y[r * W + x] = line[0][x]; c->cb[r * W + x] = line[1][x]; c->cr[r * W + x] = line[2][x]; }
    }
    const int down = ch / (h / 2), across = cw / (w / 2);
    for (int r = 0; r < h / 2; r++) {
        const uint8_t *p = cb + (long)r * down * cw, *q = cr + (long)r * down * cw;
        if (across == 1) for (int x = 0; x < w / 2; x++) { colors[2 * x] = p[x]; colors[2 * x + 1] = q[x]; }
        else for (int x = 0; x < w / 2; x++) { colors[2 * x] = p[x * across]; colors[2 * x + 1] = q[x * across]; }
        colors += w / 2 * 2;
    }
    adopt(c, found);
    doubt(c);
    if (!c->pictures) for (int i = 0; i < N; i++) { c->before[i] = c->anchor[i] = c->y[i]; c->still[i] = NOW; c->sum[i] = -6.f; }
    c->pictures++;
    compare(c);
    if (w == FULL_W && h == FULL_H) { learn_detail(c, y); memcpy(detail, c->detail, FULL_N); }
    refine(c, edges, room);
    int many = 0, left = W, top = H, right = 0, bottom = 0;
    for (int r = 0, i = 0; r < H; r++) {
        int first = W, last = -1;
        for (int x = 0; x < W; x++, i++) {
            people[i] = (uint8_t)(255.f * c->mask[i]);
            many += people[i] > 127;
            if (edges[4 * i] > 40) { if (first == W) first = x; last = x; }
        }
        if (last < 0) continue;
        if (first < left) left = first;
        if (last >= right) right = last + 1;
        if (top == H) top = r;
        bottom = r + 1;
    }
    facts[0] = left; facts[1] = top; facts[2] = right; facts[3] = bottom; facts[4] = (int)(c->noise * 100.f);
    brightness(c, people, facts + 5);
    c->looks++;
    aim(c);
    facts[9] = c->next[0]; facts[10] = c->next[1];
    return many;
}
