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

/* -- the room ----------------------------------------------------------------------------------------------- */
enum { NET_W = 256, NET_H = 144, NET_N = NET_W * NET_H };       /* what the network sees */
enum { W = NET_W / 2, H = NET_H / 2, N = W * H };               /* everything else. The edges come from the large picture */
typedef struct {
    Net *net;
    int pictures;                               /* since the camera has started */
    float *memory;
    float *y, *cb, *cr;                         /* the small picture */
    float *room_y, *room_cb, *room_cr, *known;  /* what the empty room looks like, and how well that is known */
    float *before, *calm, *mask;                /* the last brightness, for how many pictures it stays, the last mask */
    float *alone;                               /* for how many pictures something is there that the network does not take for a person */
    float *p, *other, *near, *box[6];
    uint8_t rgb[NET_N * 3], found[NET_N], part[N];
    int todo[N];
} Cut;

ALWAYS float least(float a, float b) { return a < b ? a : b; }
ALWAYS float most(float a, float b) { return a > b ? a : b; }
/* From 0 at ``low`` to 1 at ``low + 1 / slope``, softly. */
ALWAYS float ease(float x, float low, float slope) { x = least(most((x - low) * slope, 0.f), 1.f); return x * x * (3.f - 2.f * x); }

/* Row ``y`` of a plane in the size ``tw`` x ``th``. Each point is the average of those that it covers. */
static void shrink(const uint8_t *from, int w, int h, uint8_t *to, int tw, int th, int y) {
    uint16_t line[2049];
    int top = y * h / th, end = (y + 1) * h / th;
    if (end == top) end++;
    memset(line, 0, sizeof line);
    for (int r = top; r < end; r++) {
        const uint8_t *p = from + (long)r * w;
        for (int x = 0; x < w; x++) line[x] += p[x];
    }
    uint32_t share[17] = {0};
    for (int i = 1; i < 17; i++) share[i] = 65536 / (i * (end - top));
    for (int x = 0, a = 0, at = 0; x < tw; x++) {
        uint32_t all = line[a++], many = 1;
        for (at += w; a * tw < at; a++, many++) all += line[a];
        to[x] = (uint8_t)((all * share[many & 15] + 32768) >> 16);
    }
}

/* The average around each point, ``r`` to all sides. At the border the last point counts for those that are missing. */
static void blur(const float *from, float *to, int r) {
    float column[W], row[W + 64], share = 1.f / ((2 * r + 1) * (2 * r + 1));
    for (int x = 0; x < W; x++) column[x] = from[x] * (r + 1);
    for (int y = 0; y < r; y++) for (int x = 0; x < W; x++) column[x] += from[y * W + x];
    for (int y = 0; y < H; y++, to += W) {
        const float *in = from + (y + r < H ? y + r : H - 1) * W, *out = from + (y > r ? y - r - 1 : 0) * W;
        for (int x = 0; x < W; x++) column[x] += in[x] - (y ? out[x] : from[x]);
        for (int x = 0; x < r; x++) { row[x] = column[0]; row[W + r + x] = column[W - 1]; }
        memcpy(row + r, column, sizeof column);
        float sum = 0.f;
        for (int x = 0; x < 2 * r; x++) sum += row[x];
        for (int x = 0; x < W; x++) { sum += row[x + 2 * r]; to[x] = sum * share; sum -= row[x]; }
    }
}

/* Marks in ``part`` what hangs together with somebody the network is sure of, and is no further away than an arm is long. */
static void connect(Cut *c, const float *differs) {
    enum { SOME = 1, SURE = 2, SEEN = 4, ARM = 30 };
    static const int step[4] = {-1, 1, -W, W};
    uint8_t at[N + 2 * W + 2] = {0}, *in = at + W + 1, *part = c->part;
    int many = 0;
    for (int i = 0; i < N; i++) in[i] = (uint8_t)((c->p[i] > .5f || differs[i] > .4f) | (c->p[i] > .6f) << 1);
    /* The way leads over gaps, so each place includes its neighbors. */
    for (int i = 0; i < N; i++) part[i] = (in[i - W - 1] | in[i - W] | in[i - W + 1] | in[i - 1] | in[i] | in[i + 1] | in[i + W - 1] | in[i + W] | in[i + W + 1]) & SOME;
    for (int i = 0; i < N; i++) if (in[i] & SURE) { part[i] |= SEEN; c->todo[many++] = i; }
    for (int next = 0, far = 0, ring = many; next < many && far < ARM; next++) {
        int i = c->todo[next];
        if (next == ring) { far++; ring = many; }
        for (int j = 0; j < 4; j++) {
            int k = i + step[j];
            if (k < 0 || k >= N || part[k] != SOME) continue;
            part[k] |= SEEN;
            c->todo[many++] = k;
        }
    }
    for (int i = 0; i < N; i++) part[i] = part[i] >> 2;
}

/* Joins the opinion of the network, in ``p``, with what is different from the empty room. The result is in ``mask``. */
static void compare(Cut *c) {
    const float *restrict y = c->y, *restrict cb = c->cb, *restrict cr = c->cr;
    float *restrict p = c->p, *restrict mask = c->mask, *restrict known = c->known, *restrict differs = c->other, *restrict near = c->near;
    float *restrict ry = c->room_y, *restrict rcb = c->room_cb, *restrict rcr = c->room_cr;
    /* The light may change, and with it the whole room. */
    float now = 0.f, then = 0.f, sure = 0.f;
    for (int i = 0; i < N; i++) { float s = p[i] < .1f && known[i] > .3f ? 1.f : 0.f; now += s * y[i]; then += s * ry[i]; sure += s; }
    const float light = sure > N / 18.f ? least(most(now / most(then, 1.f), .5f), 2.f) : 1.f;
    for (int i = 0; i < N; i++) {
        float should = ry[i] * light, dy = fabsf(y[i] - should), dc = fabsf(cb[i] - rcb[i]) + fabsf(cr[i] - rcr[i]);
        /* A shadow is somewhat darker than the room and has the same color. */
        float shadow = (y[i] < should ? 1.f : 0.f) * ease((y[i] + 4.f) / (should + 4.f), .45f, 5.f) * (1.f - ease(dc, 10.f, 1.f / 12));
        differs[i] = ease((dy + 1.5f * dc) * (1.f - shadow), 16.f, 1.f / 28) * known[i];
    }
    connect(c, differs);
    float people = 0.f, more = 0.f;
    float *restrict extra = c->box[0];
    for (int i = 0; i < N; i++) {
        extra[i] = differs[i] * c->part[i];
        people += p[i] > .5f ? 1.f : 0.f;
        more += extra[i] > .5f ? 1.f : 0.f;
    }
    /* A hand does not stay for long in one place without being seen. Then it is a thing that has been moved, or a door. */
    float *restrict alone = c->alone;
    for (int i = 0; i < N; i++) {
        alone[i] = extra[i] > .3f && p[i] < .2f ? alone[i] + 1.f : 0.f;
        extra[i] *= ease(alone[i], 12.f, -1.f / 6);
    }
    /* So much at once is no hand. Somebody has moved the camera, or a lamp. */
    const float trust = more > .7f * people + 80.f ? 0.f : 1.f, settled = least(1.f, c->pictures / 60.f);
    for (int i = 0; i < N; i++) near[i] = most(differs[i], 1.f - known[i]);
    blur(near, c->box[1], 1);
    float *restrict around = c->box[1], *restrict join = c->box[2];
    for (int i = 0; i < N; i++) {
        float m = p[i];
        m += (1.f - known[i]) * (ease(m, .2f, 1.f / .3f) - m) * settled;
        m = most(m, extra[i] * trust);
        /* Where the network is not sure and nothing differs from the empty room, there is nobody. */
        join[i] = m * (1.f - (1.f - ease(around[i], .05f, 1.f / .3f)) * (1.f - ease(m, .6f, 1.f / .35f)));
    }
    /* Small holes */
    blur(join, c->box[1], 1);
    for (int i = 0; i < N; i++) join[i] = most(join[i], ease(around[i], .55f, 1.f / .25f));
    /* What stays the same keeps its mask. That takes the flicker out of the edges, and leaves no trail behind a movement. */
    float *restrict before = c->before, *restrict calm = c->calm;
    for (int i = 0; i < N; i++) {
        float change = fabsf(y[i] - before[i]), keep = .6f * (1.f - ease(change, 2.f, 1.f / 6)) * settled;
        near[i] = most(p[i], extra[i] * trust);
        mask[i] = join[i] + (mask[i] - join[i]) * keep;
        calm[i] = change < 4.f ? least(calm[i] + 1.f, 250.f) : 0.f;
        before[i] = y[i];
    }
    /* Learn the room, but not close to somebody. */
    blur(near, c->box[1], 1);
    for (int i = 0; i < N; i++) {
        float still = alone[i] > 11.f && calm[i] > 2.f ? 1.f : 0.f;
        float learn = (around[i] < .05f && calm[i] >= 3.f) || (calm[i] > 150.f && p[i] < .7f) || still > 0.f ? 1.f : 0.f;
        float fast = known[i] < .7f || still > 0.f ? 1.f : 0.f, share = learn * most(.06f, fast * .3f), step = fast > 0.f ? 255.f : 1.f;
        ry[i] += least(most((y[i] - ry[i]) * share, -step), step);
        rcb[i] += least(most((cb[i] - rcb[i]) * share, -step), step);
        rcr[i] += least(most((cr[i] - rcr[i]) * share, -step), step);
        known[i] = least(1.f, known[i] * (1.f - .5f * still) + .06f * learn);
    }
}

/* What the graphics chip needs for the edges, as four numbers for each point of the small picture. Close to an edge the
 * mask is a straight line of the brightness: mask = first + (second - 128) / 8 * (brightness - third). The brightness comes
 * from the large picture, so its edges become the edges of the mask (a guided filter). The fourth is the mask, very soft. */
static void refine(Cut *c, uint8_t *to) {
    enum { AROUND = 1 };
    const float *restrict y = c->y, *restrict mask = c->mask;
    float *restrict a = c->near, *restrict b = c->other, **box = c->box;
    for (int i = 0; i < N; i++) { a[i] = y[i] * (1.f / 255); }
    blur(a, box[0], AROUND);
    blur(mask, box[1], AROUND);
    for (int i = 0; i < N; i++) { b[i] = a[i] * mask[i]; a[i] *= a[i]; }
    blur(a, box[2], AROUND);
    blur(b, box[3], AROUND);
    const float *restrict my = box[0], *restrict mm = box[1], *restrict yy = box[2], *restrict ym = box[3];
    for (int i = 0; i < N; i++) {
        a[i] = (ym[i] - my[i] * mm[i]) / (yy[i] - my[i] * my[i] + .0006f);
        b[i] = mm[i] - a[i] * my[i];
    }
    blur(a, box[4], AROUND);
    blur(b, box[5], AROUND);
    const float *restrict slope = box[4], *restrict start = box[5];
    blur(mask, box[2], 5);
    blur(box[2], box[3], 5);
    const float *restrict soft = box[3];
    for (int i = 0; i < N; i++) {
        float s = least(most(slope[i], -15.9f), 15.9f);
        to[4 * i] = (uint8_t)(255.f * least(most(slope[i] * my[i] + start[i], 0.f), 1.f) + .5f);
        to[4 * i + 1] = (uint8_t)(128.5f + 8.f * s);
        to[4 * i + 2] = (uint8_t)(255.f * my[i] + .5f);
        to[4 * i + 3] = (uint8_t)(255.f * least(soft[i], 1.f) + .5f);
    }
}

API void cut_free(Cut *c) {
    if (!c) return;
    net_free(c->net);
    release(c->memory);
    free(c);
}

/* The camera has changed: forget the room. */
API void cut_forget(Cut *c) {
    memset(c->known, 0, N * sizeof(float));
    memset(c->mask, 0, N * sizeof(float));
    memset(c->calm, 0, N * sizeof(float));
    memset(c->alone, 0, N * sizeof(float));
    c->pictures = 0;
}

API Cut *cut_new(const float *weights, int count) {
    Cut *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->net = net_new(weights, count, NET_W, NET_H);
    float **all[] = {&c->y, &c->cb, &c->cr, &c->room_y, &c->room_cb, &c->room_cr, &c->known, &c->before, &c->calm, &c->alone, &c->mask, &c->p, &c->other, &c->near,
                     &c->box[0], &c->box[1], &c->box[2], &c->box[3], &c->box[4], &c->box[5]};
    enum { PLANES = sizeof all / sizeof *all, ROW = N + 80 };   /* planes at the same place of the cache would push each other out */
    c->memory = c->net ? room(c->net, (long)PLANES * ROW) : NULL;
    if (!c->memory) { c->memory = NULL; cut_free(c); return NULL; }
    c->net->many--;                             /* it belongs to us */
    for (int i = 0; i < PLANES; i++) *all[i] = c->memory + (long)i * ROW;
    return c;
}

/* A camera picture in three planes, brightness ``w`` x ``h`` and colors ``cw`` x ``ch``.
 * ``colors`` gets both colors side by side at half the size, ``edges`` what ``refine`` says, ``people`` the mask, and
 * ``place`` the left, top, right and bottom of the people, and how bright they are. Returns how many points of the small picture are people. */
API int cut_look(Cut *c, const uint8_t *y, const uint8_t *cb, const uint8_t *cr, int w, int h, int cw, int ch, uint8_t *colors, uint8_t *edges, uint8_t *people, int *place) {
    if (w > 1920 || w < NET_W || h < NET_H || cw * 2 < w || ch * 2 < h || cw > w || ch > h) return -1;
    for (int r = 0; r < H; r++) {
        uint8_t l[2][NET_W], u[W], v[W];
        int16_t red[NET_W], green[NET_W], blue[NET_W];
        shrink(y, w, h, l[0], NET_W, NET_H, 2 * r);
        shrink(y, w, h, l[1], NET_W, NET_H, 2 * r + 1);
        shrink(cb, cw, ch, u, W, H, r);
        shrink(cr, cw, ch, v, W, H, r);
        for (int x = 0; x < W; x++) {
            int16_t a = u[x] - 128, b = v[x] - 128;
            red[2 * x] = red[2 * x + 1] = (int16_t)((179 * b) >> 7);
            green[2 * x] = green[2 * x + 1] = (int16_t)((-44 * a - 91 * b) >> 7);
            blue[2 * x] = blue[2 * x + 1] = (int16_t)((227 * a) >> 7);
        }
        for (int i = 0; i < 2; i++) {
            uint8_t *restrict rgb = c->rgb + (2 * r + i) * NET_W * 3;
            const uint8_t *restrict p = l[i];
            for (int x = 0; x < NET_W; x++) {
                int16_t f = p[x] + red[x], g = p[x] + green[x], b = p[x] + blue[x];
                rgb[3 * x] = (uint8_t)(f < 0 ? 0 : f > 255 ? 255 : f);
                rgb[3 * x + 1] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
                rgb[3 * x + 2] = (uint8_t)(b < 0 ? 0 : b > 255 ? 255 : b);
            }
        }
        float *restrict my = c->y + r * W, *restrict mu = c->cb + r * W, *restrict mv = c->cr + r * W;
        for (int x = 0; x < W; x++) {
            my[x] = .25f * (l[0][2 * x] + l[0][2 * x + 1] + l[1][2 * x] + l[1][2 * x + 1]);
            mu[x] = u[x];
            mv[x] = v[x];
        }
    }
    const int down = ch / (h / 2), across = cw / (w / 2);
    for (int r = 0; r < h / 2; r++) {
        const uint8_t *p = cb + (long)r * down * cw, *q = cr + (long)r * down * cw;
        if (across == 1) for (int x = 0; x < w / 2; x++) { colors[2 * x] = p[x]; colors[2 * x + 1] = q[x]; }
        else for (int x = 0; x < w / 2; x++) { colors[2 * x] = p[x * across]; colors[2 * x + 1] = q[x * across]; }
        colors += w / 2 * 2;
    }
    net_run(c->net, c->rgb, c->found);
    for (int r = 0; r < H; r++) {
        const uint8_t *p = c->found + 2 * r * NET_W, *q = p + NET_W;
        for (int x = 0; x < W; x++) c->p[r * W + x] = (p[2 * x] + p[2 * x + 1] + q[2 * x] + q[2 * x + 1]) * (1.f / 1020);
    }
    if (!c->pictures++) { memcpy(c->before, c->y, N * sizeof(float)); memcpy(c->mask, c->p, N * sizeof(float)); }
    compare(c);
    refine(c, edges);
    int many = 0, left = W, top = H, right = 0, bottom = 0;
    float bright = 0.f, all = 1.f;
    for (int i = 0; i < N; i++) { bright += c->mask[i] * c->y[i]; all += c->mask[i]; }
    for (int r = 0, i = 0; r < H; r++) {
        int first = W, last = -1;
        for (int x = 0; x < W; x++, i++) {
            people[i] = (uint8_t)(255.f * least(c->mask[i], 1.f));
            many += people[i] > 127;
            if (edges[4 * i] > 40) { if (first == W) first = x; last = x; }
        }
        if (last < 0) continue;
        if (first < left) left = first;
        if (last >= right) right = last + 1;
        if (top == H) top = r;
        bottom = r + 1;
    }
    place[0] = left; place[1] = top; place[2] = right; place[3] = bottom; place[4] = (int)(bright / all);
    return many;
}
