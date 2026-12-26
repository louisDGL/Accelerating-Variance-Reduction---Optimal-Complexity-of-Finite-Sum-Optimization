/* RampNewton ("quad" in the programs), two classes, dense rows, one core (AVX2 + FMA). Rules: grit_rules.md, second part; reference: grit_ref_quad.py. Made from the code of the study's agent for two classes by exact replacements.
   Every row keeps a quadratic model c + h A of its own slope as a function of its score A = t w.x (t = +-1 its label, W = [-w ; w]); w is the minimizer of the sum of the models and of the ridge. A block of rows is visited at one point: the row's
   model is taken out (u = 1 - h s, s = x'(S + mu)^-1 x its leverage), its true loss put in at the point where the row would settle, a new model made there; then one linear system gives the new w.
   Rows: copied once in the order of the visits, 8 rows side by side (panels: one vector per column), single precision (-DDBL: double). S, slope g, w: double. Factor of S + mu: single precision, pivots not below mu, what the solution leaves of g
   computed in double and carried to the next block; double for the rest of the run as soon as a pivot falls below 1e-5 of its diagonal entry. The clock contains everything (memory, order, copy, all blocks). */
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <x86intrin.h>
#define SECOND_FORM
#include "grit.h"
#define INL static inline __attribute__((always_inline))
#define NOI static __attribute__((noinline))
#define AL32 __attribute__((aligned(32)))
typedef int64_t i64; typedef int32_t i32; typedef uint64_t u64;
#ifdef DBL
typedef double R; typedef __m256d V;
#define VL 4
#define P(op) _mm256_##op##_pd
#define LIM 100.0
#else
typedef float R; typedef __m256 V;
#define VL 8
#define P(op) _mm256_##op##_ps
#define LIM 40.0f
#endif
#define LD P(load)
#define LU P(loadu)
#define ST P(store)
#define SU P(storeu)
#define FM P(fmadd)
#define FN P(fnmadd)
#define FS P(fmsub)
#define ADD P(add)
#define SUB P(sub)
#define MUL P(mul)
#define DIV P(div)
#define S1(x) P(set1)((R)(x))
#define Z0 P(setzero)()
#define ABSV(x) P(andnot)(S1(-0.0), x)
#ifdef DBL
#define BC _mm256_broadcast_sd
#else
#define BC _mm256_broadcast_ss
#endif
#define GT(a, b) P(movemask)(P(cmp)(a, b, _CMP_GT_OQ))
#define CS 264                                    /* rows of the buffer of changed rows (one column = CS numbers) */
static __thread char *pool; static __thread size_t pool_at;
static void *take(size_t b) { void *p = pool + pool_at; pool_at += (b + 127) / 64 * 64; return p; }

/* ---------- exponentials: exp(x) for x <= LIM; lo: relative error 1e-4 (for the Newton steps), else 1e-7 (double build: 1e-15) */
#ifdef DBL
INL V vexp(V x, const int lo) {
    x = P(max)(P(min)(x, S1(LIM)), S1(-700.0)); (void)lo;
    const V k = _mm256_round_pd(MUL(x, S1(1.4426950408889634)), 8); V r = FN(k, S1(6.93147180369123816490e-01), x), p; r = FN(k, S1(1.90821492927058770002e-10), r);
    p = S1(1 / 6227020800.0); static const double c[] = {1 / 479001600.0, 1 / 39916800.0, 1 / 3628800.0, 1 / 362880.0, 1 / 40320.0, 1 / 5040.0, 1 / 720.0, 1 / 120.0, 1 / 24.0, 1 / 6.0, .5, 1, 1};
    for (int i = 0; i < 13; i++) p = FM(p, r, S1(c[i]));
    const __m256i e = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k)), 52); return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(p), e));
}
#else
INL V vexp(V x, const int lo) {
    x = P(max)(P(min)(x, S1(LIM)), S1(-80.0f));
    const V t = FM(x, S1(1.44269504f), S1(12582912.0f)), k = SUB(t, S1(12582912.0f)); V r = FN(k, S1(0.693145752f), x), p;                /* t: the integer in the low bits */
    if (lo) { p = FM(S1(0.1717f), r, S1(0.5050f)); p = FM(p, r, S1(0.99994f)); p = FM(p, r, S1(0.99995f)); }
    else { r = FN(k, S1(1.42860677e-6f), r); p = FM(S1(8.3334519073e-3f), r, S1(4.1665795894e-2f)); p = FM(FM(S1(1.3981999507e-3f), MUL(r, r), p), r, S1(1.6666665459e-1f)); p = FM(p, r, S1(5.0000001201e-1f)); p = FM(p, r, S1(1.0f)); p = FM(p, r, S1(1.0f)); }
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_castps_si256(t), 23)));
}
#endif
/* natural logarithm of v >= 1 (for the test of the returned point): exact at 2, a row whose score is 0 gains nothing */
INL V vlog(V v) {
#ifdef DBL
    double u[VL] AL32; ST(u, v); for (int l = 0; l < VL; l++) u[l] = log(u[l]); return LD(u);
#else
    const __m256i i = _mm256_castps_si256(v), k = _mm256_srai_epi32(_mm256_sub_epi32(i, _mm256_set1_epi32(0x3f3504f3)), 23); const V f = SUB(_mm256_castsi256_ps(_mm256_sub_epi32(i, _mm256_slli_epi32(k, 23))), S1(1)), z = MUL(f, f);      /* v = 2^k (1 + f), sqrt(1/2) <= 1 + f < sqrt(2) */
    static const float c[] = {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f}; V p = S1(7.0376836292e-2f); _Pragma("GCC unroll 8") for (int l = 0; l < 8; l++) p = FM(p, f, S1(c[l]));
    return FM(_mm256_cvtepi32_ps(k), S1(0.69314718056f), FM(MUL(f, z), p, FN(S1(.5f), z, f)));
#endif
}
/* ---------- sums over the lanes, to double */
#ifdef DBL
INL double hsum(V v) { __m128d a = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1)); return _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a))); }
INL __m256d hs4(V a, V b, V c, V d) { const V u = _mm256_hadd_pd(a, b), v = _mm256_hadd_pd(c, d); return _mm256_add_pd(_mm256_permute2f128_pd(u, v, 0x20), _mm256_permute2f128_pd(u, v, 0x31)); }
#else
INL double hsum(V v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a))); }
INL __m256d hs4(V a, V b, V c, V d) { const V u = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d)); return _mm256_cvtps_pd(_mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1))); }
#endif
/* ---------- scores and leverages: B[8 j] = w_j, B[8 j + l] = column j of the vector l - 1 (l = 1 .. 7): a = w.x, s = sum of (b_v . x)^2; further groups of 8 vectors: more8 */
#define ADD8(b, y) _Pragma("GCC unroll 8") for (int v = 0; v <= r; v++) u[v] = FM(BC((b) + v), y, u[v]);
#define OUT8(a, s) { V q_ = MUL(u[1], u[1]); _Pragma("GCC unroll 8") for (int v = 2; v <= r; v++) q_ = FM(u[v], u[v], q_); ST(a, u[0]); ST(s, q_); }
/* ---------- copy of VL rows (pointers p) into one panel: out[j * VL + lane]; r > 0: scores and leverages (r vectors) on the way */
INL void pack_(const int r, const double *const *p, i64 d, R *out, const R *B, R *a, R *s) {
    V u[8]; _Pragma("GCC unroll 8") for (int v = 0; v < 8; v++) u[v] = Z0; i64 j = 0;
#ifndef DBL
#define HALVES(load) V e[4]; _Pragma("GCC unroll 4") for (int c = 0; c < 4; c++) e[c] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(load(p[c] + j))), _mm256_cvtpd_ps(load(p[c + 4] + j)), 1); \
        const V t0 = _mm256_unpacklo_ps(e[0], e[1]), t1 = _mm256_unpackhi_ps(e[0], e[1]), t2 = _mm256_unpacklo_ps(e[2], e[3]), t3 = _mm256_unpackhi_ps(e[2], e[3]), y0 = _mm256_shuffle_ps(t0, t2, 0x44), y1 = _mm256_shuffle_ps(t0, t2, 0xEE), y2 = _mm256_shuffle_ps(t1, t3, 0x44), y3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    for (; j + 4 <= d; j += 4) { HALVES(_mm256_loadu_pd) ST(out + 8 * j, y0); ST(out + 8 * j + 8, y1); ST(out + 8 * j + 16, y2); ST(out + 8 * j + 24, y3); if (r) { const R *b = B + 8 * j; ADD8(b, y0) ADD8(b + 8, y1) ADD8(b + 16, y2) ADD8(b + 24, y3) } }
    if (j < d) { const __m256i k = _mm256_setr_epi64x(-1, d - j > 1 ? -1 : 0, d - j > 2 ? -1 : 0, 0);
#define PART(x) _mm256_maskload_pd(x, k)
        HALVES(PART) const R *b = B + 8 * j; ST(out + 8 * j, y0); if (r) ADD8(b, y0) if (j + 1 < d) { ST(out + 8 * j + 8, y1); if (r) ADD8(b + 8, y1) } if (j + 2 < d) { ST(out + 8 * j + 16, y2); if (r) ADD8(b + 16, y2) } }
#else
    for (; j < d; j++) { for (int c = 0; c < VL; c++) out[VL * j + c] = p[c][j]; if (r) { const V y = LD(out + VL * j); ADD8(B + 8 * j, y) } }
#endif
    if (r) OUT8(a, s)
}
NOI void pack(const double *const *p, i64 d, R *out) { pack_(0, p, d, out, NULL, NULL, NULL); }
NOI void pack7(const double *const *p, i64 d, R *out, const R *B, R *a, R *s) { pack_(7, p, d, out, B, a, s); }
/* the same with the centre c taken away (in double) and a last column of ones */
NOI void pack_c(const double *const *r, i64 d, const double *c, R *out) { for (i64 j = 0; j < d; j++) for (int l = 0; l < VL; l++) out[VL * j + l] = (R)(r[l][j] - c[j]); for (int l = 0; l < VL; l++) out[VL * d + l] = 1; }
INL void look_(const int r, const R *x, i64 np, i64 d, const R *B, R *a, R *s) { for (i64 p = 0; p < np; p++, x += VL * d) { V u[8]; _Pragma("GCC unroll 8") for (int v = 0; v < 8; v++) u[v] = Z0; for (i64 j = 0; j < d; j++) { const V y = LD(x + VL * j); ADD8(B + 8 * j, y) } OUT8(a + VL * p, s + VL * p) } }
NOI void look7(const R *x, i64 np, i64 d, const R *B, R *a, R *s) { look_(7, x, np, d, B, a, s); }
/* scores alone */
NOI void look0(const R *x, i64 np, i64 d, const R *B, R *a) { for (i64 p = 0; p < np; p++, x += VL * d) { V u = Z0, v = Z0; i64 j = 0; for (; j + 2 <= d; j += 2) { u = FM(BC(B + 8 * j), LD(x + VL * j), u); v = FM(BC(B + 8 * j + 8), LD(x + VL * j + VL), v); } if (j < d) u = FM(BC(B + 8 * j), LD(x + VL * j), u); ST(a + VL * p, ADD(u, v)); } }
NOI void more8(const R *x, i64 np, i64 d, const R *B, R *s) {
    for (i64 p = 0; p < np; p++, x += VL * d) { V u[8]; _Pragma("GCC unroll 8") for (int v = 0; v < 8; v++) u[v] = Z0; const R *b = B;
        for (i64 j = 0; j < d; j++, b += 8) { const V y = LD(x + VL * j);
#pragma GCC unroll 8
            for (int v = 0; v < 8; v++) u[v] = FM(BC(b + v), y, u[v]); }
        V q = LD(s + VL * p);
#pragma GCC unroll 8
        for (int v = 0; v < 8; v++) q = FM(u[v], u[v], q);
        ST(s + VL * p, q); }
}
/* ---------- S (upper triangle, rows ld apart) += sum over the panels of Y_j X_k; panels sp numbers apart, columns sc apart. One tile: mr rows, nk columns */
INL void tile(const int mr, const int nk, const R *x, const R *y, i64 np, const i64 sp, const i64 sc, double *S, i64 ld) {
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0, c0 = Z0, c1 = Z0, c2 = Z0, c3 = Z0;
    for (i64 p = 0; p < np; p++, x += sp, y += sp) {
        const V y0 = LD(y), y1 = mr > 1 ? LD(y + sc) : Z0, y2 = mr > 2 ? LD(y + 2 * sc) : Z0; V v = LD(x);
        a0 = FM(y0, v, a0); if (mr > 1) b0 = FM(y1, v, b0); if (mr > 2) c0 = FM(y2, v, c0);
        if (nk > 1) { v = LD(x + sc); a1 = FM(y0, v, a1); if (mr > 1) b1 = FM(y1, v, b1); if (mr > 2) c1 = FM(y2, v, c1); }
        if (nk > 2) { v = LD(x + 2 * sc); a2 = FM(y0, v, a2); if (mr > 1) b2 = FM(y1, v, b2); if (mr > 2) c2 = FM(y2, v, c2); }
        if (nk > 3) { v = LD(x + 3 * sc); a3 = FM(y0, v, a3); if (mr > 1) b3 = FM(y1, v, b3); if (mr > 2) c3 = FM(y2, v, c3); }
    }
#define PUT(S_, u0, u1, u2, u3) if (nk == 4) _mm256_storeu_pd(S_, _mm256_add_pd(_mm256_loadu_pd(S_), hs4(u0, u1, u2, u3))); else { (S_)[0] += hsum(u0); if (nk > 1) (S_)[1] += hsum(u1); if (nk > 2) (S_)[2] += hsum(u2); }
    PUT(S, a0, a1, a2, a3) if (mr > 1) { PUT(S + ld, b0, b1, b2, b3) } if (mr > 2) { PUT(S + 2 * ld, c0, c1, c2, c3) }
}
/* S += sum over the np panels of the buffer of D x x' (column j of x at X + j CS); the products D x are made three columns at a time, in the first cache */
NOI void gram(const R *X, const R *D, i64 np, i64 d, double *S, i64 ld) {
    static R Y[3 * CS] AL32; i64 j = 0;
    for (; j < d; j += 3) { const int mr = d - j < 3 ? (int)(d - j) : 3; const R *x = X + j * CS; double *s = S + j * ld + j; i64 k = d - j;
        for (int c = 0; c < mr; c++) { const R *u = x + c * CS; R *y = Y + c * CS; for (i64 p = 0; p < np * VL; p += VL) ST(y + p, MUL(LD(u + p), LD(D + p))); }
        if (mr == 2) { tile(2, 2, x, Y, np, VL, CS, s, ld); break; } if (mr == 1) { tile(1, 1, x, Y, np, VL, CS, s, ld); break; }
        const int r = (int)(k & 3); if (r == 1) tile(3, 1, x, Y, np, VL, CS, s, ld); else if (r == 2) tile(3, 2, x, Y, np, VL, CS, s, ld); else if (r == 3) tile(3, 3, x, Y, np, VL, CS, s, ld);
        for (x += r * CS, s += r, k -= r; k > 0; k -= 4, x += 4 * CS, s += 4) tile(3, 4, x, Y, np, VL, CS, s, ld); }
}
/* g += sum over the panels of e x_j */
NOI void slope(const R *x, i64 np, i64 d, const R *e, double *g) {
    const i64 sp = VL * d; i64 j = 0;
    for (; j + 8 <= d; j += 8) { V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, a4 = Z0, a5 = Z0, a6 = Z0, a7 = Z0; const R *q = x + VL * j;
        for (i64 p = 0; p < np; p++, q += sp) { const V v = LD(e + VL * p); a0 = FM(v, LD(q), a0); a1 = FM(v, LD(q + VL), a1); a2 = FM(v, LD(q + 2 * VL), a2); a3 = FM(v, LD(q + 3 * VL), a3); a4 = FM(v, LD(q + 4 * VL), a4); a5 = FM(v, LD(q + 5 * VL), a5); a6 = FM(v, LD(q + 6 * VL), a6); a7 = FM(v, LD(q + 7 * VL), a7); }
        _mm256_storeu_pd(g + j, _mm256_add_pd(_mm256_loadu_pd(g + j), hs4(a0, a1, a2, a3))); _mm256_storeu_pd(g + j + 4, _mm256_add_pd(_mm256_loadu_pd(g + j + 4), hs4(a4, a5, a6, a7))); }
    for (; j + 4 <= d; j += 4) { V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0; const R *q = x + VL * j;
        for (i64 p = 0; p < np; p++, q += sp) { const V v = LD(e + VL * p); a0 = FM(v, LD(q), a0); a1 = FM(v, LD(q + VL), a1); a2 = FM(v, LD(q + 2 * VL), a2); a3 = FM(v, LD(q + 3 * VL), a3); }
        _mm256_storeu_pd(g + j, _mm256_add_pd(_mm256_loadu_pd(g + j), hs4(a0, a1, a2, a3))); }
    for (; j < d; j++) { V a = Z0; const R *q = x + VL * j; for (i64 p = 0; p < np; p++, q += sp) a = FM(LD(e + VL * p), LD(q), a); g[j] += hsum(a); }
}
/* ---------- linear algebra in both precisions (T, W numbers per vector). A = upper triangle by rows (ld apart, ld a multiple of W, at least d + 1), column d = right-hand side; after ldl: A = D L' (rows), iD = 1 / D, column d = L^-1 g.
   Pivots not below lo; returns the smallest pivot / diagonal entry (<= 0 or not a number: the matrix is not positive in this precision). Four rows at a time, trailing rows two at a time. */
#define LINALG(F, T, W) \
typedef T F __attribute__((vector_size(32), may_alias)); \
/* np pairs of rows from q: n vectors from column k on; l: the numbers of the scaled rows for the first row (the four rows are 1104 apart) */ \
INL void F##_pairs(const int n, T *q, i64 ld, i64 np, i64 k, const T *l, const T *u0, const T *u1, const T *u2, const T *u3) { \
    u0 += k; u1 += k; u2 += k; u3 += k; q += k; \
    for (i64 r = 0; r < np; r++, q += 2 * ld, l += 2) { T *v = q + ld; const F a0 = l[0] - (F){0}, a1 = l[1104] - (F){0}, a2 = l[2208] - (F){0}, a3 = l[3312] - (F){0}, b0 = l[1] - (F){0}, b1 = l[1105] - (F){0}, b2 = l[2209] - (F){0}, b3 = l[3313] - (F){0}; \
        for (int h = 0; h < n * W; h += W) { const F x0 = *(F *)(u0 + h), x1 = *(F *)(u1 + h), x2 = *(F *)(u2 + h), x3 = *(F *)(u3 + h); F y = *(F *)(q + h), z = *(F *)(v + h); \
            y -= a0 * x0; z -= b0 * x0; y -= a1 * x1; z -= b1 * x1; y -= a2 * x2; z -= b2 * x2; y -= a3 * x3; z -= b3 * x3; *(F *)(q + h) = y; *(F *)(v + h) = z; } } } \
NOI T F##_ldl(T *A, i64 d, i64 ld, T *iD, T lo) { \
    T L_[4 * 1104] AL32, worst = 1; T dg[4]; const i64 M = ~(i64)(W - 1); for (i64 j = 0; j < d; j++) iD[j] = A[j * ld + j]; \
    for (i64 j = 0; j < d; j += 4) { const int nb = d - j < 4 ? (int)(d - j) : 4; T *r[4]; const i64 k0 = j & M; for (int c = 0; c < nb; c++) { r[c] = A + (j + c) * ld; dg[c] = iD[j + c]; } \
        for (int c = 0; c < nb; c++) { T p = r[c][j + c]; const T q = p / dg[c]; if (!(q >= worst)) worst = q; if (!(p > lo)) p = lo; const T ip = iD[j + c] = 1 / p; \
            for (int e = c + 1; e < nb; e++) { const T f = r[c][j + e] * ip; for (i64 k = k0; k <= d; k += W) *(F *)(r[e] + k) -= f * *(F *)(r[c] + k); } } \
        if (nb < 4) break; \
        const T *u0 = r[0], *u1 = r[1], *u2 = r[2], *u3 = r[3]; const i64 k1 = (j + 4) & M, n4 = d - k1 + 1; T *l0 = L_ - k1, *l1 = L_ + 1104 - k1, *l2 = L_ + 2208 - k1, *l3 = L_ + 3312 - k1; (void)n4; \
        for (i64 k = k1; k < d; k += W) { *(F *)(l0 + k) = iD[j] * *(F *)(u0 + k); *(F *)(l1 + k) = iD[j + 1] * *(F *)(u1 + k); *(F *)(l2 + k) = iD[j + 2] * *(F *)(u2 + k); *(F *)(l3 + k) = iD[j + 3] * *(F *)(u3 + k); } \
        i64 i = j + 4; \
        while (i + 2 <= d) { const i64 k = i & M, n = (d - k) / W + 1; i64 e = k + W; if (e > d) e = d; const i64 np = (e - i) / 2; if (np < 1) break;            /* np pairs of rows of n vectors */ \
            switch (n) { case 1: F##_pairs(1, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; case 2: F##_pairs(2, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; case 3: F##_pairs(3, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; \
                case 4: F##_pairs(4, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; case 5: F##_pairs(5, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; case 6: F##_pairs(6, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; \
                case 7: F##_pairs(7, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; case 8: F##_pairs(8, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); break; default: F##_pairs((int)n, A + i * ld, ld, np, k, l0 + i, u0, u1, u2, u3); } \
            i += 2 * np; } \
        for (; i < d; i++) { T *q = A + i * ld; for (i64 k = i & M; k <= d; k += W) *(F *)(q + k) = *(F *)(q + k) - l0[i] * *(F *)(u0 + k) - l1[i] * *(F *)(u1 + k) - l2[i] * *(F *)(u2 + k) - l3[i] * *(F *)(u3 + k); } \
    } \
    return worst; \
} \
INL void F##_dots(const T *u0, const T *u1, const T *u2, const T *u3, const T *b, i64 k, i64 d, T *o) {       /* four sums over k .. d-1 (k a multiple of W; b is 0 from d on) */ \
    F a0 = {0}, a1 = a0, a2 = a0, a3 = a0; for (; k < d; k += W) { const F x = *(F *)(b + k); a0 += x * *(F *)(u0 + k); a1 += x * *(F *)(u1 + k); a2 += x * *(F *)(u2 + k); a3 += x * *(F *)(u3 + k); } \
    if (W == 8) { const __m256 u = _mm256_hadd_ps(_mm256_hadd_ps((__m256)a0, (__m256)a1), _mm256_hadd_ps((__m256)a2, (__m256)a3)); _mm_storeu_ps((float *)o, _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1))); } \
    else { const __m256d u = _mm256_hadd_pd((__m256d)a0, (__m256d)a1), v = _mm256_hadd_pd((__m256d)a2, (__m256d)a3); _mm256_storeu_pd((double *)o, _mm256_add_pd(_mm256_permute2f128_pd(u, v, 0x20), _mm256_permute2f128_pd(u, v, 0x31))); } } \
/* b = (D L')^-1 y; b has ld numbers and is cleared first: the sums may then start at the beginning of a vector (numbers not yet known count 0) */ \
NOI void F##_back(const T *A, i64 d, i64 ld, const T *iD, const T *y, T *b) { \
    for (i64 j = 0; j < ld; j += W) *(F *)(b + j) = (F){0}; \
    for (i64 j = (d - 1) & ~(i64)3; j >= 0; j -= 4) { const T *r = A + j * ld, *r1 = r + ld, *r2 = r1 + ld, *r3 = r2 + ld; const int nb = d - j < 4 ? (int)(d - j) : 4; \
        if (nb == 4) { T o[4] AL32; F##_dots(r, r1, r2, r3, b, (j + 4) & ~(i64)(W - 1), d, o); const T b3 = (y[j + 3] - o[3]) * iD[j + 3], b2 = (y[j + 2] - o[2] - r2[j + 3] * b3) * iD[j + 2], b1 = (y[j + 1] - o[1] - r1[j + 2] * b2 - r1[j + 3] * b3) * iD[j + 1]; \
            b[j] = (y[j] - o[0] - r[j + 1] * b1 - r[j + 2] * b2 - r[j + 3] * b3) * iD[j]; b[j + 1] = b1; b[j + 2] = b2; b[j + 3] = b3; } \
        else for (int c = nb - 1; c >= 0; c--) { T v = y[j + c]; for (int e = c + 1; e < nb; e++) v -= r[c * ld + j + e] * b[j + e]; b[j + c] = v * iD[j + c]; } } \
} \
/* W right-hand sides side by side (vector j of z and b: their numbers in column j): b_j = z_j - iD_j sum over i > j of A_ji b_i */ \
NOI void F##_backs(const T *A, i64 d, i64 ld, const T *iD, const T *z_, T *b_) { \
    const F *z = (const F *)z_; F *b = (F *)b_; i64 j = (d - 1) & ~(i64)3; \
    if (d & 3) { const T *r = A + j * ld; for (int c = (int)(d - j) - 1; c >= 0; c--) { F v = {0}; for (i64 e = j + c + 1; e < d; e++) v += r[c * ld + e] * b[e]; b[j + c] = z[j + c] - iD[j + c] * v; } j -= 4; } \
    for (; j >= 0; j -= 4) { const T *r = A + j * ld, *r1 = r + ld, *r2 = r1 + ld, *r3 = r2 + ld; F a0 = {0}, a1 = a0, a2 = a0, a3 = a0, c0 = a0, c1 = a0, c2 = a0, c3 = a0; i64 i = j + 4; \
        for (; i + 2 <= d; i += 2) { const F v = b[i], w = b[i + 1]; a0 += r[i] * v; a1 += r1[i] * v; a2 += r2[i] * v; a3 += r3[i] * v; c0 += r[i + 1] * w; c1 += r1[i + 1] * w; c2 += r2[i + 1] * w; c3 += r3[i + 1] * w; } \
        if (i < d) { const F v = b[i]; a0 += r[i] * v; a1 += r1[i] * v; a2 += r2[i] * v; a3 += r3[i] * v; } a0 += c0; a1 += c1; a2 += c2; a3 += c3; \
        const F b3 = z[j + 3] - iD[j + 3] * a3; a2 += r2[j + 3] * b3; a1 += r1[j + 3] * b3; a0 += r[j + 3] * b3; const F b2 = z[j + 2] - iD[j + 2] * a2; a1 += r1[j + 2] * b2; a0 += r[j + 2] * b2; const F b1 = z[j + 1] - iD[j + 1] * a1; a0 += r[j + 1] * b1; \
        b[j] = z[j] - iD[j] * a0; b[j + 1] = b1; b[j + 2] = b2; b[j + 3] = b3; } \
} \
/* b <- L^-1 b with the kept factor */ \
NOI void F##_forward(const T *A, i64 d, i64 ld, const T *iD, T *b) { \
    for (i64 j = 0; j < d; j += 4) { const int nb = d - j < 4 ? (int)(d - j) : 4; const T *r = A + j * ld; T f[4]; \
        for (int c = 0; c < nb; c++) { f[c] = b[j + c] * iD[j + c]; for (int e = c + 1; e < nb; e++) b[j + e] -= f[c] * r[c * ld + j + e]; } if (nb < 4) break; \
        i64 k = j + 4; for (; k < d && (k & (W - 1)); k++) b[k] -= f[0] * r[k] + f[1] * r[ld + k] + f[2] * r[2 * ld + k] + f[3] * r[3 * ld + k]; \
        for (; k < d; k += W) *(F *)(b + k) = *(F *)(b + k) - f[0] * *(F *)(r + k) - f[1] * *(F *)(r + ld + k) - f[2] * *(F *)(r + 2 * ld + k) - f[3] * *(F *)(r + 3 * ld + k); \
        for (i64 z = d; z < ld; z++) b[z] = 0; } \
}
LINALG(dbl, double, 4)
LINALG(flt, float, 8)
/* the factorization in single precision, eight pivots at a time (rows of A aligned, j a multiple of 8): the 8 x 8 triangle in registers, then the eight rows to the right of it, then the rows below, four rows of three vectors at a time.
   Same output as flt_ldl; returns the smallest pivot / diagonal entry (a pivot below lo is replaced by lo) */
#define U8 _Pragma("GCC unroll 8")
INL void tri8(const int nb, float *A, i64 ld, float lo, float (*f)[8], float *pv) {
    __m256 r[8]; U8 for (int c = 0; c < nb; c++) r[c] = _mm256_load_ps(A + c * ld);
    U8 for (int c = 0; c < nb; c++) { __m256 p = _mm256_permutevar8x32_ps(r[c], _mm256_set1_epi32(c)); if (__builtin_expect(!(_mm256_cvtss_f32(p) > lo), 0)) p = _mm256_set1_ps(lo); _mm_store_ss(pv + c, _mm256_castps256_ps128(p)); const __m256 l = _mm256_div_ps(r[c], p); _mm256_store_ps(f[c], l);
        U8 for (int e = c + 1; e < nb; e++) r[e] = _mm256_fnmadd_ps(_mm256_permutevar8x32_ps(l, _mm256_set1_epi32(e)), r[c], r[e]); }
    U8 for (int c = 1; c < nb; c++) _mm256_store_ps(A + c * ld, r[c]);
}
/* mr rows of nv vectors: C -= sum over the eight pivots of l (numbers 1104 apart) times u (rows ld apart); n vectors: turns of nv vectors */
INL void less(const int mr, const int nv, float *C, i64 ld, const float *l, const float *u) {
    float *C1 = C + ld, *C2 = C1 + ld, *C3 = C2 + ld; __m256 a[4][3]; U8 for (int v = 0; v < nv; v++) { a[0][v] = _mm256_load_ps(C + 8 * v); if (mr > 1) a[1][v] = _mm256_load_ps(C1 + 8 * v); if (mr > 2) a[2][v] = _mm256_load_ps(C2 + 8 * v); if (mr > 3) a[3][v] = _mm256_load_ps(C3 + 8 * v); }
    int c = 8; do { __m256 x[3]; U8 for (int v = 0; v < nv; v++) x[v] = _mm256_load_ps(u + 8 * v); U8 for (int i = 0; i < mr; i++) { const __m256 b = _mm256_broadcast_ss(l + i); U8 for (int v = 0; v < nv; v++) a[i][v] = _mm256_fnmadd_ps(b, x[v], a[i][v]); } u += ld; l += 1104; __asm__ volatile("" : "+r"(u), "+r"(l)); } while (--c);
    U8 for (int v = 0; v < nv; v++) { _mm256_store_ps(C + 8 * v, a[0][v]); if (mr > 1) _mm256_store_ps(C1 + 8 * v, a[1][v]); if (mr > 2) _mm256_store_ps(C2 + 8 * v, a[2][v]); if (mr > 3) _mm256_store_ps(C3 + 8 * v, a[3][v]); }
}
INL void lessrow(const int mr, float *C, i64 ld, const float *l, const float *u, i64 n) { for (; n >= 3; n -= 3, C += 24, u += 24) less(mr, 3, C, ld, l, u); if (n == 2) less(mr, 2, C, ld, l, u); else if (n == 1) less(mr, 1, C, ld, l, u); }
NOI void less4(float *C, i64 ld, const float *l, const float *u, i64 n) { lessrow(4, C, ld, l, u, n); }
NOI void less3(float *C, i64 ld, const float *l, const float *u, i64 n) { lessrow(3, C, ld, l, u, n); }
NOI void less2(float *C, i64 ld, const float *l, const float *u, i64 n) { lessrow(2, C, ld, l, u, n); }
NOI void less1(float *C, i64 ld, const float *l, const float *u, i64 n) { lessrow(1, C, ld, l, u, n); }
/* the eight pivot rows to the right of the triangle, one vector per turn; q: first row, L: scaled rows (1104 apart) */
NOI void right8(float *q, i64 ld, const float (*f)[8], const float *ip, float *L, i64 n) {
    for (; n > 0; n--, q += 8, L += 8) { __m256 x[8]; float *p = q; U8 for (int e = 0; e < 8; e++) { __m256 y = _mm256_load_ps(p); U8 for (int c = 0; c < e; c++) y = _mm256_fnmadd_ps(_mm256_broadcast_ss(&f[c][e]), x[c], y); x[e] = y; if (e) _mm256_store_ps(p, y); _mm256_store_ps(L + e * 1104, _mm256_mul_ps(y, _mm256_broadcast_ss(ip + e))); p += ld; __asm__ volatile("" : "+r"(p)); } }
}
NOI void tri8_8(float *A, i64 ld, float lo, float (*f)[8], float *pv) { tri8(8, A, ld, lo, f, pv); }
NOI float flt_ldl8(float *A, i64 d, i64 ld, float *iD, float lo) {
    float L_[8 * 1104] AL32, f[8][8] AL32, pv[8] AL32, dg[1104] AL32; const __m256 one = _mm256_set1_ps(1); __m256 most = _mm256_setzero_ps(); for (i64 j = 0; j < d; j++) dg[j] = A[j * ld + j];
    i64 J = 0;
    for (; J + 8 <= d; J += 8) { float *r = A + J * ld + J; tri8_8(r, ld, lo, f, pv); const __m256 ip = _mm256_div_ps(one, _mm256_load_ps(pv)); _mm256_store_ps(iD + J, ip); most = _mm256_max_ps(most, _mm256_mul_ps(ip, _mm256_load_ps(dg + J)));
        right8(A + J * ld + J + 8, ld, (const float (*)[8])f, iD + J, L_ + J + 8, (d - J) / 8);
        for (i64 i = J + 8; i < d; i += 4) { const i64 k = i & ~(i64)7; ((void (*const[])(float *, i64, const float *, const float *, i64)){less4, less1, less2, less3})[d - i >= 4 ? 0 : d - i](A + i * ld + k, ld, L_ + i, A + J * ld + k, (d - k) / 8 + 1); } }
    if (J < d) { float *r = A + J * ld + J; U8 for (int c = 0; c < 8; c++) pv[c] = 1; switch (d - J) { case 1: tri8(1, r, ld, lo, f, pv); break; case 2: tri8(2, r, ld, lo, f, pv); break; case 3: tri8(3, r, ld, lo, f, pv); break; case 4: tri8(4, r, ld, lo, f, pv); break; case 5: tri8(5, r, ld, lo, f, pv); break; case 6: tri8(6, r, ld, lo, f, pv); break; default: tri8(7, r, ld, lo, f, pv); }
        for (i64 j = J; j < d; j++) { iD[j] = 1 / pv[j - J]; most = _mm256_max_ps(most, _mm256_set1_ps(iD[j] * dg[j])); } }
    float m[8] AL32; _mm256_store_ps(m, most); float w = 1; for (int c = 0; c < 8; c++) if (m[c] > w) w = m[c]; return 1 / w;
}
/* A <- upper triangle of S + add, right-hand side g in column d (S holds zeros from column d on) */
NOI void load_d(const double *S, i64 d, i64 ld, double add, const double *g, double *A) {
    for (i64 j = 0; j < d; j++, S += ld, A += ld) { for (i64 k = j & ~(i64)3; k < ld; k += 4) _mm256_store_pd(A + k, _mm256_load_pd(S + k)); A[j] += add; A[d] = g[j]; } }
NOI void load_f(const double *S, i64 d, i64 ld, double add, const double *g, float *A) {
    for (i64 j = 0; j < d; j++, S += ld, A += ld) { for (i64 k = j & ~(i64)7; k < ld; k += 8) _mm256_store_ps(A + k, _mm256_set_m128(_mm256_cvtpd_ps(_mm256_load_pd(S + k + 4)), _mm256_cvtpd_ps(_mm256_load_pd(S + k)))); A[j] = (float)(S[j] + add); A[d] = (float)g[j]; } }
/* g <- g - (S + mu) x: four rows at a time; x has ld numbers, 0 from d on. The 4 x 4 blocks on the diagonal of S are completed below the diagonal first */
NOI void residual(double *S, i64 d, i64 ld, double mu, const double *x, double *g) {
    const __m256d m = _mm256_set1_pd(mu);
    for (i64 i = 0; i < d; i += 4) { double *s0 = S + i * ld; const int nb = d - i < 4 ? (int)(d - i) : 4;
        if (nb < 4) { for (int c = 0; c < nb; c++) { const double *s = s0 + c * ld; double t = (s[i + c] + mu) * x[i + c]; for (int e = c + 1; e < nb; e++) { t += s[i + e] * x[i + e]; g[i + e] -= s[i + e] * x[i + c]; } g[i + c] -= t; } break; }
        double *s1 = s0 + ld, *s2 = s1 + ld, *s3 = s2 + ld; s1[i] = s0[i + 1]; s2[i] = s0[i + 2]; s3[i] = s0[i + 3]; s2[i + 1] = s1[i + 2]; s3[i + 1] = s1[i + 3]; s3[i + 2] = s2[i + 3];
        const __m256d x0 = _mm256_broadcast_sd(x + i), x1 = _mm256_broadcast_sd(x + i + 1), x2 = _mm256_broadcast_sd(x + i + 2), x3 = _mm256_broadcast_sd(x + i + 3), h = _mm256_load_pd(x + i);
        __m256d y = _mm256_fnmadd_pd(m, h, _mm256_load_pd(g + i)), a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0; y = _mm256_fnmadd_pd(x0, _mm256_loadu2_m128d(&s0[i + 2], &s0[i]), y); y = _mm256_fnmadd_pd(x1, _mm256_loadu2_m128d(&s1[i + 2], &s1[i]), y); y = _mm256_fnmadd_pd(x2, _mm256_loadu2_m128d(&s2[i + 2], &s2[i]), y); y = _mm256_fnmadd_pd(x3, _mm256_loadu2_m128d(&s3[i + 2], &s3[i]), y);
        for (i64 k = i + 4; k < d; k += 4) { const __m256d u0 = _mm256_load_pd(s0 + k), u1 = _mm256_load_pd(s1 + k), u2 = _mm256_load_pd(s2 + k), u3 = _mm256_load_pd(s3 + k), z = _mm256_load_pd(x + k); __m256d v = _mm256_load_pd(g + k);
            a0 = _mm256_fmadd_pd(u0, z, a0); a1 = _mm256_fmadd_pd(u1, z, a1); a2 = _mm256_fmadd_pd(u2, z, a2); a3 = _mm256_fmadd_pd(u3, z, a3);
            v = _mm256_fnmadd_pd(u0, x0, v); v = _mm256_fnmadd_pd(u1, x1, v); v = _mm256_fnmadd_pd(u2, x2, v); _mm256_store_pd(g + k, _mm256_fnmadd_pd(u3, x3, v)); }
        const __m256d u = _mm256_hadd_pd(a0, a1), v = _mm256_hadd_pd(a2, a3); _mm256_store_pd(g + i, _mm256_sub_pd(y, _mm256_add_pd(_mm256_permute2f128_pd(u, v, 0x20), _mm256_permute2f128_pd(u, v, 0x31)))); }
}
/* ---------- the implicit points. e = exp(2 z), v = 1 + e: Newton step on r + q(z) - (z - A) k = 0, k = u / s, with one division: dz = v [r v + 1 - (z - A) k v] / (k v^2 + 2 e) (no overflow in single precision for any leverage) */
INL V newton(V z, V A, V k, V r) { const V e = vexp(ADD(z, z), 1), v = ADD(e, S1(1)); return DIV(MUL(v, FN(MUL(SUB(z, A), k), v, FM(r, v, S1(1)))), FM(MUL(k, v), v, ADD(e, e))); }
/* the new points of the rows `on` (all bits set) whose first Newton step from the present score is not short: the root lies in [lo, lo + s / u]; Newton is monotone from lo if lo >= 0, else from min(0, lo + s / u). Each row stops after its first step of at most tol */
NOI V far(V A, V S, V r, V u, V on, R tol, i64 *extra) {
    const V mt = S1(tol), su = DIV(S, u), k = DIV(u, S), lo = FM(su, r, A), hi = ADD(lo, su); V y = P(blendv)(P(min)(Z0, hi), lo, P(cmp)(lo, Z0, _CMP_GE_OQ));
    for (int it = 0; it < 60; it++) { const V d = P(and)(newton(y, A, k, r), on); y = P(min)(P(max)(ADD(y, d), lo), hi); ++*extra; on = P(and)(on, P(cmp)(ABSV(d), mt, _CMP_GT_OQ)); if (!P(movemask)(on)) break; }
    return y;
}
/* ---------- one visit of np panels (first row p0 VL): scores a and leverages s known, t = signs. New points, new models:
   exact model c, h (kept for the next visit), its slope r = c + h A at the present score. Model in the sums: slope r at A, curvature M: h, or, for a part of the rows, h / p with probability p = min(1, C h s) and 0 else:
   a row is kept iff its number u (golden-ratio sequence, fixed for the run) is < p, so h / p = max(h, 1 / (C s)); later visits: p never decreases (M = min(M0 h / h0, max(h, 1 / (C s)))), and M is left alone while it moves by less than the fraction hy.
   e = change of slope at w (sign of the row included), dm = change of M. Returns the sum of |dm| s. */
#ifdef DBL
INL V numbers(i64 p) { double u[VL] AL32; for (int l = 0; l < VL; l++) u[l] = (double)((uint32_t)((uint32_t)(p * VL + l) * 2654435769u) >> 9) * 0x1p-23; return LD(u); }
#else
INL V numbers(i64 p) { const __m256i u = _mm256_add_epi32(_mm256_set1_epi32((int)((uint32_t)(p * VL) * 2654435769u)), _mm256_setr_epi32(0, (int)2654435769u, (int)(2 * 2654435769u), (int)(3 * 2654435769u), (int)(4 * 2654435769u), (int)(5 * 2654435769u), (int)(6 * 2654435769u), (int)(7 * 2654435769u)));
    return _mm256_sub_ps(_mm256_castsi256_ps(_mm256_or_si256(_mm256_srli_epi32(u, 9), _mm256_set1_epi32(0x3f800000))), _mm256_set1_ps(1.0f)); }
#endif
typedef struct { R *a, *s, *t, *c, *h, *cs, *hm, *e, *dm, *z; double sec, near, tol, hy, part, cap, D, E; i64 extra; } rows_t;                      /* D, E: sum and sum of squares of log 2 - loss at the scores a */
/* log(1 + exp(-2 |x|)) / 2 */
INL V soft(V x) { const V u = vexp(MUL(ABSV(x), S1(-2)), 0); return MUL(S1(.5), P(blendv)(vlog(ADD(u, S1(1))), FN(MUL(S1(.5), u), u, u), P(cmp)(u, S1(sizeof(R) == 8 ? 1e-5 : .01), _CMP_LT_OQ))); }
/* curvature of the chord of f(x) = log(1 + exp(-2 x)) / 2 from y to v: the model that touches f at y (slope -q) has the right value at v too: 2 (f(v) - f(y) + q (v - y)) / (v - y)^2; the difference is lowered by its rounding error */
NOI V secant(V v, V y, V q) { const V e = SUB(v, y), a = SUB(SUB(P(max)(Z0, SUB(Z0, v)), P(max)(Z0, SUB(Z0, y))), MUL(S1(1e-6), ADD(ABSV(v), ABSV(y)))), D = P(max)(Z0, FM(q, e, ADD(a, SUB(soft(v), soft(y))))); return DIV(ADD(D, D), P(max)(MUL(e, e), S1(1e-30))); }
INL double visit_(rows_t *restrict o, i64 p0, i64 np, const int first, const int part) {
    const V one = S1(1), nv = S1(o->near), hv = S1(o->hy), cv = S1(o->part), tiny = S1(1e-30), cap = S1(o->cap), chord = S1(o->sec); const V lg2 = S1(0.693147180559945309417); V tot = Z0, D1 = Z0, D2 = Z0; const R *a = o->a, *s = o->s, *t = o->t + p0 * VL; R *c = o->c + p0 * VL, *h = o->h + p0 * VL, *cs = o->cs + p0 * VL, *hm = o->hm + p0 * VL, *e = o->e, *dm = o->dm; const R tol = (R)o->tol; const int hy = o->hy > 0;
    for (i64 p = 0; p < np; p++, a += VL, s += VL, t += VL, c += VL, h += VL, cs += VL, hm += VL, e += VL, dm += VL) {
        const V T = LD(t), A = P(xor)(LD(a), T); V S = P(min)(LD(s), S1(1e17)), r = Z0, u = one, h0 = Z0, y = A;
        if (!first) { h0 = LD(h); r = FM(h0, A, LD(c)); S = P(min)(S, DIV(cap, P(max)(h0, tiny))); u = FN(h0, S, one); }                             /* the row's own model taken out; cheap leverages: h s at most .9 */
        V x = vexp(ADD(A, A), 0), q = DIV(one, ADD(one, x)), H = MUL(ADD(q, q), MUL(q, x)); const V gain = SUB(lg2, P(max)(Z0, SUB(vlog(ADD(one, x)), ADD(A, A)))); D1 = ADD(D1, gain); D2 = FM(gain, gain, D2); const V num = MUL(S, ADD(r, q)), den = FM(S, H, u);
        const V on = P(cmp)(ABSV(num), MUL(nv, den), _CMP_GT_OQ);
        if (P(movemask)(on)) { y = P(blendv)(A, far(A, S, r, u, on, tol, &o->extra), on); x = vexp(ADD(y, y), 0); q = DIV(one, ADD(one, x)); H = MUL(ADD(q, q), MUL(q, x)); }
        { R *z = o->z + (p0 + p) * VL; if (!first) { const V v0 = LD(z), away = P(cmp)(ABSV(SUB(v0, y)), chord, _CMP_GT_OQ); if (P(movemask)(away)) H = P(blendv)(H, P(max)(H, secant(v0, y, q)), away); } ST(z, y); }      /* the point of the model has moved by more than chord: curvature of the chord */
        const V C = FN(H, y, SUB(Z0, q)), r1 = FM(H, A, C); V M = H, m0 = Z0, r0 = Z0;
        if (part) { const V f = P(max)(MUL(cv, S), tiny), full = P(max)(H, DIV(one, f)); M = P(and)(P(cmp)(numbers(p0 + p), MUL(f, H), _CMP_LT_OQ), full);
            if (!first) { m0 = LD(hm); M = P(blendv)(M, P(min)(MUL(m0, DIV(H, P(max)(h0, tiny))), full), P(and)(P(cmp)(m0, Z0, _CMP_GT_OQ), P(cmp)(h0, S1(1e-12), _CMP_GT_OQ))); } }
        else if (!first) m0 = LD(hm);
        if (!first) { r0 = FM(m0, A, LD(cs)); if (hy) M = P(blendv)(M, m0, P(cmp)(ABSV(SUB(M, m0)), MUL(hv, P(max)(M, m0)), _CMP_LE_OQ)); }
        const V D = SUB(M, m0); ST(c, C); ST(h, H); ST(cs, FN(M, A, r1)); ST(hm, M); ST(e, P(xor)(SUB(r1, r0), T)); ST(dm, D); if (!first) tot = FM(ABSV(D), S, tot); }
    o->D += hsum(D1); o->E += hsum(D2); return hsum(tot);
}
NOI double visit(rows_t *o, i64 p0, i64 np, int first) { return first ? o->part > 0 ? visit_(o, p0, np, 1, 1) : visit_(o, p0, np, 1, 0) : o->part > 0 ? visit_(o, p0, np, 0, 1) : visit_(o, p0, np, 0, 0); }
/* ---------- buffer of the rows whose curvature has changed: X, one column after the other (CS apart), and the changes */
static i32 LUT[256][8] AL32;
static void lut(void) { static int ok; if (ok) return; for (int m = 0; m < 256; m++) { int c = 0; for (int b = 0; b < 8; b++) if (m >> b & 1) LUT[m][c++] = b; for (; c < 8; c++) LUT[m][c] = 0; } ok = 1; }
INL i64 keep(const R *x, i64 d, const R *dh, i64 k, R *BX, R *BD) {
    const V D = LD(dh); const int m = P(movemask)(P(cmp)(D, Z0, _CMP_NEQ_OQ)); if (!m) return k;
#ifdef DBL
    for (int l = 0; l < VL; l++) if (m >> l & 1) { for (i64 j = 0; j < d; j++) BX[j * CS + k] = x[j * VL + l]; BD[k++] = dh[l]; } return k;
#else
    if (m == 255) { SU(BD + k, D); BX += k; for (i64 j = 0; j < d; j++) SU(BX + j * CS, LD(x + 8 * j)); return k + 8; }
    const __m256i i = _mm256_load_si256((const __m256i *)LUT[m]); SU(BD + k, _mm256_permutevar8x32_ps(D, i)); BX += k;
    for (i64 j = 0; j < d; j++) SU(BX + j * CS, _mm256_permutevar8x32_ps(LD(x + 8 * j), i)); return k + __builtin_popcount(m);
#endif
}
/* ---------- the linear algebra of a run. d columns; D1 = d, or d + 1 when the rows are centred (x = x~ + c, last column of x~ = 1): St = sum of M x~ x~', S = sum of M x x' (same array when not centred) */
typedef struct { i64 d, D1, ld, G, r; int exact, cen, flt, last; u64 rs; double mu; double *St, *S, *A, *iD, *g, *gt, *w, *dw, *c, *zz; float *bF; R *B; double nfac, nkept, V; } lin_t;
/* after a factorization: the solution dw = L^-T D^-1 (L^-1 g) and the vectors of the leverages b_v = L^-T D^-1/2 e_v, eight right-hand sides at a time: lane l of group G = vector v = 8 G + l - 1, lane 0 of group 0 = the solution.
   e_v = random signs / sqrt(r): one word of 64 bits per 8 columns j and per group: bit 8 (j mod 8) + l set: minus; or the unit vectors (exact leverages) */
NOI void vectors(lin_t *o) {
    const i64 d = o->d, ld = o->ld; const double sc = o->exact ? 1 : 1 / sqrt((double)o->r);
    for (i64 G = 0; G < o->G; G++) { R *to = o->B + 8 * o->D1 * G; const i64 e = o->exact && G && 8 * G + 7 < d ? 8 * G + 7 : d; u64 wd = 0;
        if (o->last) {                                                                                                       /* single precision */
            const float *A = (float *)o->A, *iD = (float *)o->iD; float *z = (float *)o->zz, *b = z + 8 * (d + 1), *q = b + 8 * (d + 1); const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24), top = _mm256_set1_epi32((int)0x80000000u);
            for (i64 j = 0; j < d; j += 8) _mm256_store_ps(q + j, _mm256_mul_ps(_mm256_set1_ps((float)sc), _mm256_sqrt_ps(_mm256_load_ps(iD + j))));
            if (o->exact) { memset(z, 0, 32 * e); for (i64 j = G ? 8 * G - 1 : 0; j < e && j < 8 * G + 7; j++) z[8 * j + j + 1 - 8 * G] = q[j]; if (!G) for (i64 j = 0; j < d; j++) z[8 * j] = iD[j] * A[j * ld + d]; }
            else for (i64 j = 0; j < d; j++) { if (!(j & 7)) wd = wy(&o->rs); __m256 y = _mm256_xor_ps(_mm256_broadcast_ss(q + j), _mm256_castsi256_ps(_mm256_and_si256(top, _mm256_sllv_epi32(_mm256_set1_epi32((int)(wd & 255)), sh)))); wd >>= 8; if (!G) y = _mm256_blend_ps(y, _mm256_castps128_ps256(_mm_mul_ss(_mm_load_ss(iD + j), _mm_load_ss(A + j * ld + d))), 1); _mm256_store_ps(z + 8 * j, y); }
            flt_backs(A, e, ld, iD, z, b); for (i64 j = 0; j < e; j++) _mm256_storeu_ps((float *)to + 8 * j, _mm256_load_ps(b + 8 * j)); for (i64 j = e; j < d; j++) _mm256_storeu_ps((float *)to + 8 * j, _mm256_setzero_ps());
            if (!G) for (i64 j = 0; j < d; j++) o->dw[j] = b[8 * j];
        } else {
            double *z = o->zz, *b = z + 4 * (d + 1); u64 W_[(d + 7) / 8]; if (!o->exact) for (i64 j = 0; j < d; j += 8) W_[j >> 3] = wy(&o->rs);
            for (int h = 0; h < 8; h += 4) {
                for (i64 j = 0; j < e; j++) { const double q = sqrt(o->iD[j]) * sc; for (int l = 0; l < 4; l++) z[4 * j + l] = o->exact ? (j == 8 * G + h + l - 1 ? q : 0) : W_[j >> 3] >> (8 * (j & 7) + h + l) & 1 ? -q : q; if (!G && !h) z[4 * j] = o->iD[j] * o->A[j * ld + d]; }
                dbl_backs(o->A, e, ld, o->iD, z, b); for (i64 j = 0; j < d; j++) for (int l = 0; l < 4; l++) to[8 * j + h + l] = j < e ? (R)b[4 * j + l] : 0; if (!G && !h) for (i64 j = 0; j < d; j++) o->dw[j] = b[4 * j]; } }
        if (o->cen) for (int l = 0; l < 8; l++) { double t = 0; for (i64 j = 0; j < d; j++) t += o->c[j] * to[8 * j + l]; to[8 * d + l] = (R)t; }
    }
}
/* one factorization of S + mu with the right-hand side g (fresh), or the kept factor; w <- w - dw, g <- what is left; w and the vectors of the leverages for the next block */
NOI void solve(lin_t *o, int fresh, int draws) {
    const i64 d = o->d, ld = o->ld; double *S = o->S, *A = o->A, *iD = o->iD, *g = o->g, *dw = o->dw; const double mu = o->mu; float *F_ = (float *)A, *bF = o->bF, *yF = (float *)o->zz; double *y = o->zz;                          /* zz: free here */
    if (o->cen) { const double *T = o->St, *c = o->c, *gt = o->gt, s0 = T[d * ld + d]; for (i64 j = 0; j < d; j++) { const double vj = T[j * ld + d]; for (i64 k = j; k < d; k++) S[j * ld + k] = T[j * ld + k] + vj * c[k] + c[j] * T[k * ld + d] + s0 * c[j] * c[k]; g[j] += gt[j] + c[j] * gt[d]; } memset(o->gt, 0, ld * 8); }
    if (fresh) { o->nfac++; int ok = 0;
        if (o->flt) { load_f(S, d, ld, mu, g, F_); ok = flt_ldl8(F_, d, ld, (float *)iD, (float)mu) > 1e-5f; o->flt = ok; }
        o->last = ok; double q = 1;
        if (!ok) { load_d(S, d, ld, mu, g, A); q = dbl_ldl(A, d, ld, iD, mu); }
        if (draws) vectors(o);
        else if (ok) { for (i64 j = 0; j < d; j++) yF[j] = F_[j * ld + d]; flt_back(F_, d, ld, (float *)iD, yF, bF); for (i64 j = 0; j < d; j++) dw[j] = bF[j]; }
        else { for (i64 j = 0; j < d; j++) y[j] = A[j * ld + d]; dbl_back(A, d, ld, iD, y, dw); }
        for (i64 j = 0; j < d; j++) o->V += dw[j] * g[j];
        if (!ok && q > 1e-9) memset(g, 0, ld * 8); else residual(S, d, ld, mu, dw, g);                                           /* double, no weak pivot: nothing is left */
    } else { o->nkept++;
        if (o->last) { for (i64 j = 0; j < ld; j++) yF[j] = j < d ? (float)g[j] : 0; flt_forward(F_, d, ld, (float *)iD, yF); flt_back(F_, d, ld, (float *)iD, yF, bF); for (i64 j = 0; j < ld; j++) dw[j] = bF[j]; }
        else { for (i64 j = 0; j < ld; j++) y[j] = j < d ? g[j] : 0; dbl_forward(A, d, ld, iD, y); dbl_back(A, d, ld, iD, y, dw); }
        for (i64 j = 0; j < d; j++) o->V += dw[j] * g[j]; residual(S, d, ld, mu, dw, g); for (i64 j = 0; j < d; j++) o->V -= dw[j] * g[j]; }
    double t = 0; for (i64 j = 0; j < d; j++) { o->w[j] -= dw[j]; o->B[8 * j] = (R)o->w[j]; } if (o->cen) { for (i64 j = 0; j < d; j++) t += o->c[j] * o->w[j]; o->B[8 * d] = (R)t; }
}
/* ---------- the run: returns the number of snapshots (one after each block): W = the returned points, clock (seconds), reads */
#ifdef DBL
i64 gritq2_d(args_t *o) {
#else
i64 gritq2_s(args_t *o) {
#endif
    if (o->n < 1 || o->d < 1 || o->d > 1080) return -1;                                                          /* the work arrays of the factorization hold 1080 columns */
    const double t0 = now(); const i64 n = o->n, d = o->d, np = (n + VL - 1) / VL, ld = (d + 9) & ~(i64)7; const double *X = o->X; lut(); const unsigned csr = _mm_getcsr(); rec_t rec = {.t0 = t0, .csr = csr}; _mm_setcsr(csr | 0x8040);
    lin_t L = {.d = d, .D1 = d, .ld = ld, .exact = o->vectors == 0 || d <= o->vectors, .flt = o->single && VL == 8, .rs = o->seed * 0x9E3779B97F4A7C15ull + 7654321}; L.r = o->vectors; L.G = L.exact ? (d + 8) / 8 : (o->vectors + 8) / 8;
    i64 CH = 32768 / (d * (i64)sizeof(R) * VL); CH = CH < 4 ? 4 : CH > 32 ? 32 : CH; if (VL == 4) CH = CH / 2 * 2;
    const size_t bytes = np * (d + 1) * VL * sizeof(R) + 7 * (np + 2) * VL * sizeof(R) + (d + 4) * CS * sizeof(R) + 3 * (d + 1) * ld * 8 + (8 * L.G + 2) * (d + 1) * sizeof(R) + 4 * (CH + 1) * VL * sizeof(R) + 8 * (ld + 8) * 8 + 8 * (d + 2) * 16 + 4 * (n + 8) + 8192; pool = memory(bytes); pool_at = 0; double *whole = NULL;
    double *S = L.St = L.S = take((d + 1) * ld * 8); L.A = take(d * ld * 8); double **q8[] = {&L.iD, &L.g, &L.gt, &L.w, &L.dw, &L.c}; for (int i = 0; i < 6; i++) { *q8[i] = take(ld * 8); memset(*q8[i], 0, ld * 8); } L.zz = take(8 * (d + 1) * 16 + 256); L.bF = take(ld * 4); L.B = take(8 * L.G * (d + 1) * sizeof(R));
    double *nul = take((d + 8) * 8), *sum = take((d + 8) * 8); memset(nul, 0, d * 8); R *BX = take((d + 1) * CS * sizeof(R)), *BD = take(CS * sizeof(R)); i32 *idx = take(4 * (n + 8));
    rows_t v = {.near = o->near, .tol = o->near, .hy = o->still, .part = o->pay, .cap = L.exact ? o->cut_few : o->cut, .sec = o->chord, .z = take(np * VL * sizeof(R))}; { R **u[] = {&v.a, &v.s, &v.e, &v.dm}; for (int i = 0; i < 4; i++) *u[i] = take(CH * VL * sizeof(R)); } { R **u[] = {&v.t, &v.c, &v.h, &v.cs, &v.hm}; for (int i = 0; i < 5; i++) *u[i] = take(np * VL * sizeof(R)); }
    R *Xp = take(np * (d + 1) * VL * sizeof(R)), *a = v.a, *s = v.s, *dm = v.dm, *lk = take(np * VL * sizeof(R));
    memset(S, 0, (d + 1) * ld * 8); u64 rs = o->seed * 0x9E3779B97F4A7C15ull + 1234567; i64 drawn = 0, m = 0, k = 0; double chg = 0, ngram = 0, hD = 0, hE = 0; int ok = 0;
    { __m256i u = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); const __m256i u8 = _mm256_set1_epi32(8); for (i64 i = 0; i < n; i += 8, u = _mm256_add_epi32(u, u8)) _mm256_store_si256((__m256i *)(idx + i), u); }
#define ORDER(upto) drawn = draw(&rs, idx, drawn, upto, n);
#ifdef DBL
#define SIGN(to, lab) *(u64 *)(to) = (u64)((lab) ^ 1) << 63
#else
#define SIGN(to, lab) *(uint32_t *)(to) = (uint32_t)((lab) ^ 1) << 31
#endif
    /* the returned point: the new point if the points before it pass a test, else 0. The scores of a block test the point before the visit: D = sum of log 2 - loss over the block, E = sum of its squares.
       First pass (rows not yet seen), with memory: hD <- .75 hD + D, hE <- .5625 hE + E: passed if better than 0 by three standard errors, hD > 3 sqrt hE (never at the first block). Later passes, block by block: passed unless worse than 0 by three standard errors, D < - 3 sqrt E */
#define TEST(first, start) { if (first) { hD = o->memory * hD + v.D; hE = o->memory * o->memory * hE + v.E; ok = !(start) && hD > o->errors * sqrt(hE); if (start) hD = hE = 0; } else ok = v.D >= -o->errors * sqrt(v.E); v.D = v.E = 0; }
/* a checkpoint: the point returned is w, or 0 when it has not passed the test (0 * w: a number that is not finite must be seen) */
#define CHECK(rows, looked) if (due(o, &rec, rows)) { o->info[3] = (double)(ngram + k) / n; if (o->snap) for (i64 j = 0; j < d; j++) { o->snap[d + j] = ok ? L.w[j] : 0 * L.w[j] + 0; o->snap[j] = 0 - o->snap[d + j]; } told(o, &rec, rows, MULTS(rows, looked)); }
/* multiplications so far: a row costs 8 per column for its score and seven leverages (one from the third pass on, when they are known), one for the slope, about 40 for its own equation and test, 22 per further step of it;
   a row that enters S: half a square and 2.5 per column; a factor: d^3 / 6, eight solutions and the products of g; a kept factor: two triangles and S dw */
#define MULTS(rows, looked) ((double)(rows) * (2 * D1 + 40) + (double)(looked) * 7 * D1 + 22.0 * VL * v.extra + (ngram + k) * (0.5 * D1 * D1 + 2.5 * D1) + L.nfac * (d * (d * (d / 6.0 + 6) + 8)) + L.nkept * 2.0 * d * d)
#define LOOK(x, q) { look7(x, q, D1, L.B, a, s); MORE(x, q) }
#define MORE(x, q) for (i64 G = 1; G < L.G; G++) more8(x, q, D1, L.B + 8 * D1 * G, s);
    /* rows whose curvature has changed: into the buffer, and from there into S */
#define CURVE(x, q) for (i64 i = 0; i < q; i++) { k = keep((x) + i * sp, D1, dm + i * VL, k, BX, BD); if (k > CS - VL) { const i64 f = k / VL * VL; gram(BX, BD, k / VL, D1, S, ld); ngram += f; k -= f; if (k) { for (i64 j = 0; j < D1; j++) SU(BX + j * CS, LU(BX + j * CS + f)); SU(BD, LU(BD + f)); } } }
#define FLUSH if (k) { const i64 f = (k + VL - 1) / VL; for (i64 l = k; l < f * VL; l++) BD[l] = 0; if (k % VL) for (i64 j = 0; j < D1; j++) for (i64 l = k; l < f * VL; l++) BX[j * CS + l] = 0; gram(BX, BD, f, D1, S, ld); ngram += k; k = 0; }
#define SIZE(b, m) i64 b = (i64)(o->grow * (m)); if (o->largest > 0 && b > o->largest * n) b = (i64)(o->largest * n); if (b < o->block) b = o->block; b = (b + 7) / 8 * 8; if ((m) + b + b / 4 >= n) b = n - (m);
    /* ===== centre: means of the first block, if a column has a mean above 100 times its spread there */
    { SIZE(b, (i64)0) ORDER(b) memset(sum, 0, d * 8); double *sq = L.dw; for (i64 i = 0; i < b; i++) { const double *x = X + idx[i] * d; for (i64 j = 0; j < d; j++) { sum[j] += x[j]; sq[j] += x[j] * x[j]; } }
      for (i64 j = 0; j < d; j++) { const double e = sum[j] / b, q = sq[j] / b - e * e; if (q > 1e-12 * e * e && e * e > 1e4 * q) L.cen = 1; } if (o->centre < 0) L.cen = 0; if (o->centre > 0) L.cen = 1;
      if (L.cen) { for (i64 j = 0; j < d; j++) { const double e = sum[j] / b, q = sq[j] / b - e * e; L.c[j] = q > 1e-12 * e * e && e * e > 1e2 * q ? e : 0; } L.D1 = d + 1; whole = memory(d * ld * 8); memset(whole, 0, d * ld * 8); L.S = whole; } }
    const i64 D1 = L.D1, sp = VL * D1; double *G_ = L.cen ? L.gt : L.g;
    memset(L.B, 0, 8 * L.G * (d + 1) * sizeof(R));
    /* ===== first pass */
    while (m < n && !rec.stop) {
        SIZE(b, m) const i64 m1 = m + b, p1 = (m1 + VL - 1) / VL; const double mu1 = m1 * o->lam;
        for (i64 p = m / VL; p < p1; p += CH) {
            const i64 q = p + CH < p1 ? CH : p1 - p; R *x = Xp + p * sp; ORDER((p + q) * VL < n ? (p + q) * VL : n)
            const double *row[32 * VL]; const i64 f = p * VL, e1 = f + q * VL <= n ? q * VL : n - f; R *tt = v.t + f;                        /* rows of the chunk: where they are, sign of their label */
            for (i64 l = 0; l < e1; l++) { const i64 i = idx[f + l]; row[l] = X + i * d; SIGN(tt + l, o->y[i]); }
            for (i64 l = e1; l < q * VL; l++) { row[l] = nul; tt[l] = 0; }
            
            for (i64 i = 0; i < q; i++) { if (L.cen) pack_c(row + i * VL, d, L.c, x + i * sp); else if (!m) pack(row + i * VL, d, x + i * sp); else pack7(row + i * VL, d, x + i * sp, L.B, a + i * VL, s + i * VL); }
            if (L.cen && e1 < q * VL) for (i64 l = e1; l < q * VL; l++) for (i64 j = 0; j < D1; j++) x[(l / VL) * sp + j * VL + l % VL] = 0;                    /* empty places at the end of the table */
            
            if (m == 0) { const V u = S1(1 / mu1); for (i64 i = 0; i < q; i++) { V z = Z0; const V one = L.cen ? LD(x + i * sp + d * VL) : Z0; for (i64 j = 0; j < d; j++) { const V y = FM(S1(L.c[j]), one, LD(x + i * sp + j * VL)); z = FM(y, y, z); } ST(s + i * VL, MUL(z, u)); ST(a + i * VL, Z0); } }
            else if (L.cen) LOOK(x, q) else MORE(x, q)
            visit(&v, p, q, 1); slope(x, q, D1, v.e, G_); CURVE(x, q) 
        }
        FLUSH for (i64 j = 0; j < d; j++) L.g[j] += (mu1 - L.mu) * L.w[j];
        L.mu = mu1; TEST(1, m == 0) solve(&L, 1, 1); m = m1; CHECK(m, m)
    }
    
    const double c1 = now() - t0 - rec.hold, gram1 = ngram, fac1 = L.nfac;
    /* ===== later passes */
    double Ck = o->pay; i64 step = (np + o->later - 1) / o->later, p = 0, pass = 1; if (VL == 4) step = (step + 1) / 2 * 2; if (step < 1) step = 1;
    while (!rec.stop) {
        if (p == 0) { Ck *= o->more; if (Ck > 1e12) Ck = 1e12; v.part = Ck; }      /* the curvature in S becomes more exact from pass to pass */
        const i64 p1 = p + step < np ? p + step : np;
        for (; p < p1; p += CH) { const i64 q = p + CH < p1 ? CH : p1 - p; const R *x = Xp + p * sp; if (pass > 1) { look0(x, q, D1, L.B, a); v.s = lk + p * VL; } else { LOOK(x, q) memcpy(lk + p * VL, s, q * VL * sizeof(R)); } chg += visit(&v, p, q, 0); slope(x, q, D1, v.e, G_); CURVE(x, q) }
        FLUSH p = p1; TEST(0, 0) const i64 rows = p == np ? (pass + 1) * n : pass * n + p * VL; if (p == np) { p = 0; pass++; }
        const int fresh = chg > o->kept || o->kept <= 0; solve(&L, fresh, 0); if (fresh) chg = 0;
        CHECK(rows, rows < 2 * n ? rows : 2 * n)
    }
    { const double u[] = {L.nfac, L.nkept, v.extra, ngram / n, gram1 / n, fac1, c1, (double)(bytes + (whole ? d * ld * 8 : 0)), L.flt, L.cen}; memcpy(o->info, u, sizeof u); }      /* factors, factors kept, further steps (groups of rows), changes of S per row, those of the first pass, its factors, its seconds, bytes */
    free(whole); free(pool); _mm_setcsr(csr); return o->done;
}
i64 gritq2_args(void) { return sizeof(args_t); }      /* checked by grit.py against its own description of the arguments */
