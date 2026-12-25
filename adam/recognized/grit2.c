/* HEAD */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <x86intrin.h>
#define INL static inline __attribute__((always_inline))
#define NOI static __attribute__((noinline))
#define AL32 __attribute__((aligned(32)))
#ifdef DBL
typedef double REAL;
#define V __m256d
#define VL 4
#define P(op) _mm256_##op##_pd
#define LIM 150.0
#else
typedef float REAL;
#define V __m256
#define VL 8
#define P(op) _mm256_##op##_ps
#define LIM 20.0f
#endif
#define NV (8 / VL)                    /* vectors for eight lanes */
#define EACH for (int l = 0; l < NV; l++)
#define S1(x) P(set1)((REAL)(x))
#define LD P(loadu)
#define ST P(storeu)
#define FM P(fmadd)
#define FN P(fnmadd)
#define ADD P(add)
#define SUB P(sub)
#define MUL P(mul)
#define Z0 P(setzero)()
#define ABSV(x) P(andnot)(S1(-0.0), x)
#define R4(F) F(0) F(1) F(2) F(3)
#define R8(F) R4(F) F(4) F(5) F(6) F(7)
#define MAXIT 6
#include "grit.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs;
INL uint64_t wy(void) { rs += 0xa0761d6478bd642full; __uint128_t p = (__uint128_t)rs * (rs ^ 0xe7037ed1a0b428dbull); return (uint64_t)(p >> 64) ^ (uint64_t)p; }
static char *pool; static size_t pool_size, pool_at; static int32_t *big; static int64_t room;
static void reserve(size_t b) {
    pool = memory(b); pool_size = b; pool_at = 0;
}
static void *take(size_t b) { void *p = pool + pool_at; pool_at += (b + 127) / 64 * 64; return p; }

/* exp(-2 m), |2 m| limited to LIM (minimax polynomials on |r| <= log(2)/2 of adam/recognized/cadam.c). Single precision: rounding by a magic constant, one-constant reduction (|k| <= 29), exponent added to the bits. */
#ifdef DBL
INL V vexpm2(V m) {
    const V x = P(max)(S1(-LIM), P(min)(S1(LIM), MUL(m, S1(-2))));
    V k = P(round)(MUL(x, S1(1.4426950408889634)), 8);
    V r = FN(k, S1(1.90821492927058770002e-10), FN(k, S1(6.93147180369123816490e-01), x)), p = S1(2.748836060143443767e-07);
    static const double c[10] = {1.0, 1.0000000000000064459e+00, 4.9999999999997282323e-01, 1.6666666666557655194e-01, 4.1666666668428505783e-02,
        8.3333333846953608875e-03, 1.3888888498665703827e-03, 1.9841171347339172349e-04, 2.4801918036670990732e-05, 2.7639783565121895811e-06};
    for (int i = 9; i >= 0; i--) p = FM(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(ADD(k, S1(6755399441055744.0))), _mm256_set1_epi64x(1023)), 52);
    return MUL(p, _mm256_castsi256_pd(e));
}
#else
INL V vexpm2(V m) {
    const __m256i sg = _mm256_set1_epi32((int)0x80000000), mi = _mm256_castps_si256(m);
    const V mc = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(mi, sg), _mm256_min_epu32(_mm256_andnot_si256(sg, mi), _mm256_castps_si256(_mm256_set1_ps(0.5f * LIM)))));
    const V big_ = S1(12582912.0f), kb = FM(mc, S1(-2.88539008f), big_), k = SUB(kb, big_);
    const V r = FN(k, S1(0.693147182464599609f), MUL(mc, S1(-2))), r2 = MUL(r, r), r4 = MUL(r2, r2);
    const V p01 = FM(S1(1.0000000363e+00f), r, S1(1)), p23 = FM(S1(1.6666420072e-01f), r, S1(4.9999992075e-01f)), p45 = FM(S1(8.3748240340e-03f), r, S1(4.1668226264e-02f));
    const V p = FM(FM(S1(1.3836831538e-03f), r2, p45), r4, FM(p23, r2, p01));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_castps_si256(kb), 23)));
}
#endif
/* the sums of the lanes of eight vectors: half for four of them, join puts two halves together */
INL V half(V a, V b, V c, V e) {
#ifdef DBL
    const V s = P(hadd)(a, b), t = P(hadd)(c, e); return ADD(_mm256_permute2f128_pd(s, t, 0x20), _mm256_permute2f128_pd(s, t, 0x31));
#else
    return P(hadd)(P(hadd)(a, b), P(hadd)(c, e));
#endif
}
INL void join(V s, V t, V *z) {
#ifdef DBL
    z[0] = s; z[1] = t;
#else
    z[0] = ADD(_mm256_permute2f128_ps(s, t, 0x20), _mm256_permute2f128_ps(s, t, 0x31));
#endif
}
INL REAL hsum(V a) {
#ifdef DBL
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
#else
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); s = _mm_add_ps(s, _mm_movehl_ps(s, s)); return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
#endif
}
INL REAL dot8(const V *a, const V *b) { return hsum(NV == 1 ? MUL(a[0], b[0]) : FM(a[0], b[0], MUL(a[NV - 1], b[NV - 1]))); }
INL void axpy(REAL a, const REAL *x, REAL *y, int64_t m) { const V a_ = S1(a); for (int64_t j = 0; j < m; j += VL) ST(y + j, FM(a_, LD(x + j), LD(y + j))); }
/* a row of the data in the precision of the build, zeros up to ld = d rounded up to 8 (the end of the row by masked loads) */
static __m256i tail0, tail1;
static void tails(int64_t d) { int64_t t[8]; for (int c = 0; c < 8; c++) t[c] = c < d % 8 ? -1 : 0; tail0 = _mm256_loadu_si256((const __m256i *)t); tail1 = _mm256_loadu_si256((const __m256i *)(t + 4)); }
INL void conv(const double *restrict xd, REAL *restrict x, int64_t d) {
    int64_t j = 0;
#ifdef DBL
    for (; j + 8 <= d; j += 8) { ST(x + j, LD(xd + j)); ST(x + j + 4, LD(xd + j + 4)); }
    if (j < d) { ST(x + j, _mm256_maskload_pd(xd + j, tail0)); ST(x + j + 4, _mm256_maskload_pd(xd + j + 4, tail1)); }
#else
#pragma GCC unroll 4
    for (; j + 8 <= d; j += 8) { _mm_storeu_ps(x + j, _mm256_cvtpd_ps(_mm256_loadu_pd(xd + j))); _mm_storeu_ps(x + j + 4, _mm256_cvtpd_ps(_mm256_loadu_pd(xd + j + 4))); }
    if (j < d) { _mm_storeu_ps(x + j, _mm256_cvtpd_ps(_mm256_maskload_pd(xd + j, tail0))); _mm_storeu_ps(x + j + 4, _mm256_cvtpd_ps(_mm256_maskload_pd(xd + j + 4, tail1))); }
#endif
}
INL void ask(const void *p, int lines) { const char *c = (const char *)p; for (int l = 0; l < lines; l++) _mm_prefetch(c + 64 * l, _MM_HINT_T0); }
/* is there a row twice among eight? */
INL int twice(const int32_t *q) {
    const __m256i v = _mm256_loadu_si256((const __m256i *)q), a = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0)), b = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 0, 1)),
        c = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(3, 4, 5, 6, 7, 0, 1, 2)), e = _mm256_permute2x128_si256(v, v, 1);
    return _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(_mm256_cmpeq_epi32(v, a), _mm256_cmpeq_epi32(v, b)), _mm256_or_si256(_mm256_cmpeq_epi32(v, c), _mm256_cmpeq_epi32(v, e))));
}
/* the records of eight rows (c: twice their numbers), field by field, and back for eight records in a row at r */
#define TWO(i, j) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(rec + 2 * c[i])), _mm_loadu_ps(rec + 2 * c[j]), 1)
INL void get8(const REAL *rec, const int64_t *c, V *f0, V *f1, V *f2, V *f3) {
#ifdef DBL
    EACH {
        const V a = LD(rec + 2 * c[4 * l]), b = LD(rec + 2 * c[4 * l + 1]), g = LD(rec + 2 * c[4 * l + 2]), e = LD(rec + 2 * c[4 * l + 3]), t0 = P(unpacklo)(a, b), t1 = P(unpackhi)(a, b), t2 = P(unpacklo)(g, e), t3 = P(unpackhi)(g, e);
        f0[l] = _mm256_permute2f128_pd(t0, t2, 0x20); f2[l] = _mm256_permute2f128_pd(t0, t2, 0x31); f1[l] = _mm256_permute2f128_pd(t1, t3, 0x20); f3[l] = _mm256_permute2f128_pd(t1, t3, 0x31);
    }
#else
    const V a = TWO(0, 4), b = TWO(1, 5), g = TWO(2, 6), e = TWO(3, 7), t0 = P(unpacklo)(a, b), t1 = P(unpackhi)(a, b), t2 = P(unpacklo)(g, e), t3 = P(unpackhi)(g, e);
    f0[0] = P(shuffle)(t0, t2, 0x44); f1[0] = P(shuffle)(t0, t2, 0xEE); f2[0] = P(shuffle)(t1, t3, 0x44); f3[0] = P(shuffle)(t1, t3, 0xEE);
#endif
}
INL void put8(REAL *r, const V *f0, const V *f1, const V *f2, const V *f3) {
#ifdef DBL
    EACH {
        const V a = f0[l], b = f1[l], c = f2[l], e = f3[l], t0 = P(unpacklo)(a, b), t1 = P(unpackhi)(a, b), t2 = P(unpacklo)(c, e), t3 = P(unpackhi)(c, e); REAL *q = r + 16 * l;
        ST(q, _mm256_permute2f128_pd(t0, t2, 0x20)); ST(q + 4, _mm256_permute2f128_pd(t1, t3, 0x20)); ST(q + 8, _mm256_permute2f128_pd(t0, t2, 0x31)); ST(q + 12, _mm256_permute2f128_pd(t1, t3, 0x31));
    }
#else
    const V a = f0[0], b = f1[0], c = f2[0], e = f3[0], t0 = P(unpacklo)(a, b), t1 = P(unpackhi)(a, b), t2 = P(unpacklo)(c, e), t3 = P(unpackhi)(c, e);
    const V r04 = P(shuffle)(t0, t2, 0x44), r15 = P(shuffle)(t0, t2, 0xEE), r26 = P(shuffle)(t1, t3, 0x44), r37 = P(shuffle)(t1, t3, 0xEE);
    ST(r, _mm256_permute2f128_ps(r04, r15, 0x20)); ST(r + 8, _mm256_permute2f128_ps(r26, r37, 0x20)); ST(r + 16, _mm256_permute2f128_ps(r04, r15, 0x31)); ST(r + 24, _mm256_permute2f128_ps(r26, r37, 0x31));
#endif
}
/* the four sums of the lanes of a, b, c, e in double precision */
INL __m256d sums4(V a, V b, V c, V e) {
#ifdef DBL
    return half(a, b, c, e);
#else
    const V s = half(a, b, c, e); return _mm256_cvtps_pd(_mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
#endif
}
/* The drift with its ridge out of a sweep: w <- w + c ut (part left from the last group), then t = sh o (w - g fd M o J) into w, with the constants for g = eta b n / N:
   sh = 1 / (1 + g lam M), gM = g fd M, ush = sh o ut, k1, k2, k3 (see the head). Returns cc = k2 ut.J + k3 ut.t (the part cc ush of the drift is added by the next sweep). */
typedef struct { double k1, k2, k3; } drift_t;
NOI double opening(double g, double fd, double lam, double a, const REAL *M, const REAL *ut, const REAL *J, REAL c, REAL *w, REAL *sh, REAL *gM, REAL *ush, int64_t ld, drift_t *R) {
    const V gl = S1(g * lam), gf = S1(g * fd), one = S1(1), c_ = S1(c); V q = Z0, d2 = Z0, d3 = Z0;
    for (int64_t j = 0; j < ld; j += VL) {
        const V m = LD(M + j), u = LD(ut + j), s = P(div)(one, FM(gl, m, one)), us = MUL(s, u), f = MUL(gf, m), jj = LD(J + j), t = MUL(s, FN(f, jj, FM(c_, u, LD(w + j))));
        ST(sh + j, s); ST(gM + j, f); ST(ush + j, us); ST(w + j, t); q = FM(us, u, q); d2 = FM(u, jj, d2); d3 = FM(u, t, d3);
    }
    double z[4] AL32; _mm256_store_pd(z, sums4(q, d2, d3, Z0)); const double rden = 1 / (1 - g * lam * z[0] * a), ga = g * a;
    R->k1 = a * (1 + ga * lam * rden * z[0]); R->k2 = fd * ga * (1 + lam * rden * g * z[0] * a); R->k3 = ga * lam * rden; return R->k2 * z[1] + R->k3 * z[2];
}
/* Safeguarded scalar solve of x = 1 / (1 + exp(-2 (z + s (P0 - x)))) (rare): Newton inside a bracket, bisection when the Newton step leaves the bracket or does not halve the last step. */
NOI double slow2(double z, double s, double P0) {
    double lo = 0, hi = 1, x = P0 < 0 ? 0 : P0 > 1 ? 1 : P0, last = 1;
    for (int it = 0; it < 200; it++) {
        const double u = -2 * (z + s * (P0 - x)), p = u > 700 ? 0 : 1 / (1 + exp(u)), f = x - p; if (f > 0) hi = x; else lo = x;
        double y = x - f / (1 + s * 2 * p * (1 - p)); if (!(y > lo && y < hi) || fabs(y - x) > 0.5 * last) y = 0.5 * (lo + hi);
        const double m = fabs(y - x); x = y; last = m; if (m < 1e-15) break;
    }
    return x;
}
/* Eight row equations x = p(z + S (P0 - x)), p(m) = 1 / (1 + exp(-2 m)), from x = P0 (score m = z). With E = exp(-2 m), t = 1 + E, u = x t - 1, D = t^2 + 2 S E: Halley's step (third order) is t u D / (D^2 + q), q = 2 S^2 E (E - 1) u, used when
   |q| <= D^2 / 2 (else Newton's, t u / D): one exp and one division per step. The step is limited to a change of 2 of the score; the loop ends when every lane changes its score by less than tol (that step is taken); lanes still moving after MAXIT
   steps: slow2. Returns the number of evaluations of the exp (lanes). */
INL int solve8(const int guess, const V *z, const V *P0, const V *S_, V tol, V *X) {
    int ev = 0; const V one = S1(1), ab = S1(-0.0);
    EACH {
        const V Pv = P0[l], S = S_[l], S2x = ADD(S, S); V x = Pv, m = z[l];
        if (guess) {                                     /* start from the solution of the same equation with p(m) replaced by 1/2 + 0.4 m limited to [0, 1] */
            const V hf = S1(0.5), lin = P(div)(FM(S, SUB(Pv, hf), m), FM(S, S1(0.4), one)); x = P(max)(Z0, P(min)(one, FM(S1(0.4), lin, hf))); m = FM(S, SUB(Pv, x), m);
        }
        for (int it = 0; ; it++) {
            const V E = vexpm2(m), t = ADD(one, E), u = P(fmsub)(x, t, one), SE2 = MUL(S2x, E), D = FM(t, t, SE2), D2 = MUL(D, D);
            const V q = MUL(MUL(S, SE2), P(fmsub)(E, u, u)), ok = P(cmp)(P(andnot)(ab, q), MUL(S1(0.5), D2), _CMP_LE_OQ);
            V st = P(div)(MUL(MUL(t, u), D), ADD(D2, P(and)(q, ok)));
            const V mv = P(andnot)(ab, MUL(S, st)); ev += VL;
            const int far = P(movemask)(P(cmp)(mv, tol, _CMP_GT_OQ));
            if (__builtin_expect(!far, 1)) { x = SUB(x, st); break; }
            if (it == MAXIT - 1) {
                REAL a[VL] AL32, b[VL] AL32, c[VL] AL32, f[VL] AL32; ST(a, z[l]); ST(b, Pv); ST(c, SUB(x, st)); ST(f, S);
                for (int r = 0; r < VL; r++) if (far >> r & 1) c[r] = (REAL)slow2(a[r], f[r], b[r]);
                x = LD(c); break;
            }
            st = MUL(st, P(min)(one, P(div)(S1(2), mv))); x = SUB(x, st); m = FM(S, st, m);
        }
        X[l] = P(max)(Z0, P(min)(one, x));
    }
    return ev;
}
void psa_solve_test(int guess, const REAL *z, const REAL *P0, const REAL *S_, REAL tol, REAL *X, int64_t blocks, double *ev) {
    for (int64_t b = 0; b < 8 * blocks; b += 8) { V a[NV], p[NV], s[NV], x[NV]; EACH { a[l] = LD(z + b + l * VL); p[l] = LD(P0 + b + l * VL); s[l] = LD(S_ + b + l * VL); } *ev += solve8(guess, a, p, s, S1(tol), x); EACH ST(X + b + l * VL, x[l]); }
}
double psa_slow_test(double z, double s, double p) { return slow2(z, s, p); }
/* sweep (1) of a later pass: w <- w + c pv, then the eight scores */
INL void fwd8(const REAL *const *x, REAL *w, const REAL *pv, REAL c, int64_t ld, V *z) {
#define D_(r) const REAL *x##r = x[r]; V a##r = Z0;
    R8(D_)
#undef D_
    const V c_ = S1(c);
    for (int64_t j = 0; j < ld; j += VL) {
        const V u = FM(c_, LD(pv + j), LD(w + j)); ST(w + j, u);
#define F_(r) a##r = FM(u, LD(x##r + j), a##r);
        R8(F_)
#undef F_
    }
    join(half(a0, a1, a2, a3), half(a4, a5, a6, a7), z);
}
/* sweep (1) with |x|_P^2, four rows: the scores, sum_c M_c x_c^2 and ut.x, as halves; (hasc) after w <- w + c pv */
INL void fwd4(const int hasc, const REAL *x0, const REAL *x1, const REAL *x2, const REAL *x3, REAL *w, const REAL *pv, REAL c, const REAL *M, const REAL *ut, int64_t ld, V *h) {
    const V c_ = S1(c);
#define D_(r) V a##r = Z0, b##r = Z0, e##r = Z0;
    R4(D_)
#undef D_
    for (int64_t j = 0; j < ld; j += VL) {
        V u = LD(w + j); if (hasc) { u = FM(c_, LD(pv + j), u); ST(w + j, u); }
#define F_(r) { const V s = LD(x##r + j); a##r = FM(u, s, a##r); e##r = FM(s, LD(ut + j), e##r); b##r = FM(MUL(s, s), LD(M + j), b##r); }
        R4(F_)
#undef F_
    }
    h[0] = half(a0, a1, a2, a3); h[1] = half(b0, b1, b2, b3); h[2] = half(e0, e1, e2, e3);
}
INL void fwd44(const REAL *const *x, REAL *w, const REAL *pv, REAL c, const REAL *M, const REAL *ut, REAL a, int64_t ld, V *z, V *x2) {
    V g[3], h[3], ux[NV]; fwd4(1, x[0], x[1], x[2], x[3], w, pv, c, M, ut, ld, g); fwd4(0, x[4], x[5], x[6], x[7], w, pv, 0, M, ut, ld, h); join(g[0], h[0], z); join(g[1], h[1], x2); join(g[2], h[2], ux);
    EACH x2[l] = P(max)(Z0, FN(S1(a), MUL(ux[l], ux[l]), x2[l]));
}
/* sweep (2) of a later pass: E = sum e_r x_r, G = sum f_r x_r (f: minus the row steps);  J += E / n;  wm = w + M o G;  (av) A0 += qa (wm - A0);  w <- sh o (wm - gM o J) (drift) or wm.  Returns sum M G^2, ut.G, ut.J, ut.w */
INL __m256d bwd(const int drift, const int av, const REAL *const *x, const REAL *f, const REAL *e, REAL *w, REAL *J, REAL *A0, const REAL *M, const REAL *ut, const REAL *sh, const REAL *gM, REAL ninv, REAL qa, int64_t ld) {
#define D_(r) const REAL *x##r = x[r]; const V e##r = S1(e[r]), f##r = S1(f[r]);
    R8(D_)
#undef D_
    const V n_ = S1(ninv), q_ = S1(qa); V d0 = Z0, d1 = Z0, d2 = Z0, d3 = Z0;
    for (int64_t c = 0; c < ld; c += VL) {
        V y = LD(x0 + c), E = MUL(e0, y), G = MUL(f0, y);
#define L_(r) y = LD(x##r + c); E = FM(e##r, y, E); G = FM(f##r, y, G);
        L_(1) L_(2) L_(3) L_(4) L_(5) L_(6) L_(7)
#undef L_
        const V jn = FM(n_, E, LD(J + c)), MG = MUL(G, LD(M + c)), u = LD(ut + c), wm = ADD(MG, LD(w + c)); ST(J + c, jn); d0 = FM(MG, G, d0); d1 = FM(u, G, d1);
        if (av) { const V a = LD(A0 + c); ST(A0 + c, FM(q_, SUB(wm, a), a)); }
        if (drift) { const V t = MUL(LD(sh + c), FN(LD(gM + c), jn, wm)); ST(w + c, t); d2 = FM(u, jn, d2); d3 = FM(u, t, d3); } else ST(w + c, wm);
    }
    return sums4(d0, d1, d2, d3);
}
/* the same in the first pass (rows in a row in memory from x on, one step eta: G = - eta E), with the column sums c1 += x, c2 += x^2; (hasj) the drift with J. Returns sum M E^2, ut.E, ut.J, ut.w */
INL __m256d bwd1(const int drift, const int av, const int hasj, const REAL *x, const REAL *e, REAL *w, REAL *J, REAL *A0, const REAL *M, const REAL *ut, const REAL *sh, const REAL *gM, REAL *c1, REAL *c2, REAL ninv, REAL qa, REAL eta, int64_t ld) {
#define D_(r) const REAL *x##r = x + r * ld; const V e##r = S1(e[r]);
    R8(D_)
#undef D_
    const V n_ = S1(ninv), q_ = S1(qa), eta_ = S1(eta); V d0 = Z0, d1 = Z0, d2 = Z0, d3 = Z0;
    for (int64_t c = 0; c < ld; c += VL) {
        V y = LD(x0 + c), E = MUL(e0, y), s1 = ADD(y, LD(c1 + c)), s2 = FM(y, y, LD(c2 + c));
#define L_(r) y = LD(x##r + c); E = FM(e##r, y, E); s1 = ADD(s1, y); s2 = FM(y, y, s2);
        L_(1) L_(2) L_(3) L_(4) L_(5) L_(6) L_(7)
#undef L_
        ST(c1 + c, s1); ST(c2 + c, s2);
        const V jn = FM(n_, E, LD(J + c)), ME = MUL(E, LD(M + c)), u = LD(ut + c), wm = FN(eta_, ME, LD(w + c)); ST(J + c, jn); d0 = FM(ME, E, d0); d1 = FM(u, E, d1);
        if (av) { const V a = LD(A0 + c); ST(A0 + c, FM(q_, SUB(wm, a), a)); }
        if (drift) { const V t = MUL(LD(sh + c), hasj ? FN(LD(gM + c), jn, wm) : wm); ST(w + c, t); if (hasj) d2 = FM(u, jn, d2); d3 = FM(u, t, d3); } else ST(w + c, wm);
    }
    return sums4(d0, d1, d2, d3);
}
static void shuffle(int32_t *p, int64_t n) {
    for (int64_t i = n - 1; i > 0; i -= 2) {
        const uint64_t r = wy(); uint32_t j = (uint32_t)(((r & 0xffffffffu) * (uint64_t)(i + 1)) >> 32); int32_t q = p[i]; p[i] = p[j]; p[j] = q;
        if (i > 1) { j = (uint32_t)(((r >> 32) * (uint64_t)i) >> 32); q = p[i - 1]; p[i - 1] = p[j]; p[j] = q; }
    }
}
typedef struct { double a, mu, x2bar, k, tot; } met_t;
/* Rule 1 from the column sums s1 = sum x, s2 = sum x^2 of the m rows read: M = 1 / (s + ridge lam) with prior virtual rows at the mean second moment (not when final), ut = D u with u the direction of the mean of the scaled rows,
   iM = 1 / M, uiM = ut / M; a from e = |mean of D x|^2 (coh = 1) or the mean of (u.D x)^2 over the ms rows of the sample (coh = 0). s64: sums of x^2 over the sample, whose rows are the first of Xs.
   Also mu (lam min M, or lam / mean(1 / M) when mumode = 0), the mean of |x|_P^2 over the sample, k = sum |x|_P^2 / sum |D x|^2 over it (1 when it is zero) and tot = k sum_c M_c s2_c, the sum of |x|_P^2 over the rows read. */
NOI void metric(const double *restrict s1, const double *restrict s2, const double *restrict s64, int64_t m, int final, const args_t *A, const REAL *Xs, int64_t ms, int64_t ld, REAL *restrict M, REAL *restrict ut, REAL *restrict iM, REAL *restrict uiM, met_t *R) {
    const int64_t d = A->d, n = A->n; const double lam = A->lam, im1 = 1.0 / m; double sbar = 0, im = 0, nu2 = 0, top = 0, all = 0, q64 = 0, c64 = 0, a = 0;
#pragma omp simd reduction(+:sbar)
    for (int64_t c = 0; c < d; c++) sbar += s2[c];
    sbar *= im1 / d;
    const double f = final ? 1 : m / (m + A->prior), g = (final ? 0 : A->prior * sbar / (m + A->prior)) + A->ridge * lam;
#pragma omp simd reduction(+:im, nu2, all, q64) reduction(max:top)
    for (int64_t c = 0; c < d; c++) { const double i = s2[c] * im1 * f + g, inv = 1 / i, mean = s1[c] * im1; im += i; top = top > i ? top : i; nu2 += mean * mean * inv; all += s2[c] * inv; q64 += s64[c] * inv; iM[c] = (REAL)i; M[c] = (REAL)inv; }
    im /= d; const double nui = nu2 > 0 ? im1 / sqrt(nu2) : 0;
#pragma omp simd
    for (int64_t c = 0; c < d; c++) { const REAL u = (REAL)(s1[c] * nui); uiM[c] = u; ut[c] = u * M[c]; }
    for (int64_t r = 0; r + 4 <= ms; r += 4) {
        const REAL *x0 = Xs + r * ld, *x1 = x0 + ld, *x2 = x1 + ld, *x3 = x2 + ld; V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0; double z[4] AL32;
        for (int64_t c = 0; c < ld; c += VL) { const V u = LD(ut + c); a0 = FM(u, LD(x0 + c), a0); a1 = FM(u, LD(x1 + c), a1); a2 = FM(u, LD(x2 + c), a2); a3 = FM(u, LD(x3 + c), a3); }
        _mm256_store_pd(z, sums4(a0, a1, a2, a3)); c64 += z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3];
    }
    for (int64_t r = ms & ~3L; r < ms; r++) { double z = 0; for (int64_t c = 0; c < d; c++) z += (double)ut[c] * Xs[r * ld + c]; c64 += z * z; }
    const double e = A->coh ? nu2 : c64 / ms, rest = (A->coh ? all * im1 - e : (q64 - c64) / ms) + n * lam / im;
    if (e > 0 && A->lev < 1) a = 1 - fmin(1.0, A->lev / (1 - A->lev) * rest / e);
    R->a = a; R->mu = lam / (A->mumode ? top : im); R->x2bar = fmax(q64 - a * c64, 0) / ms; R->k = q64 > 0 ? fmax(q64 - a * c64, 0) / q64 : 1; R->tot = R->k * all;
}
/* weight of the average for the b visits after t visits: 1 - prod_{r=1..b} (1 - min(1, max(3 / (t + r + 3), wa))); lnw = log(1 - wa) */
INL double avgw(double t, int64_t b, double wa, double q32) {
    if (3.0 <= wa * (t + 4)) { if (b == 32) return q32; double q = 1, u = 1 - wa; for (int64_t k = b; k; k >>= 1, u *= u) if (k & 1) q *= u; return 1 - q; }
    if (3.0 >= wa * (t + b + 3)) return 1 - (t + 1) * (t + 2) * (t + 3) / ((t + b + 1) * (t + b + 2) * (t + b + 3));
    double q = 0; for (int64_t r = 1; r <= b; r++) { double v = 3.0 / (t + r + 3.0); if (v < wa) v = wa; if (v > 1) v = 1; q = 1 - (1 - q) * (1 - v); }
    return q;
}
/* ---------------------------------------------------------------- the run ---------------------------------------------------------------- */
typedef struct {
    const args_t *A; int64_t n, d, ld, ms, t, tav, k; REAL *w, *J, *A0, *M, *ut, *sh, *gM, *ush, *iM, *uiM, *c1, *c2, *zero, *Xs, *rec, *ta, *lab; int32_t *cn, *ord, *o; float *tm; double *sd1, *sd2, *s64;
    double lam, wa, q32, a, eta, Brun, alpha, c, sumL, F, S2, sxs, far, ev, mul, hold, t0; drift_t D; met_t met; int64_t due; int nfl, stop, ls, fresh; int64_t ps; __m256i vs; uint64_t tsc;
} run_t;
#ifdef PROF
#define TICK(k) { const uint64_t c_ = __rdtsc(); ((args_t *)A)->info[8 + k] += (double)(c_ - S->tsc); S->tsc = c_; }
#else
#define TICK(k)
#endif
#define LIMIT(Lb) (A->acc / sqrt(S->n * S->met.mu * (Lb)))
#define START(x0) ((x0) > 0 ? fmin(A->init / (0.5 * (x0)), LIMIT(0.5 * (x0))) : 0.0)       /* first step: init / (mean curvature of the rows at W = 0), from the rows read */
/* checkpoints: the first update of the average at or after each of them; the clock stops meanwhile */
static double part_;                                                                 /* multiplications of the chunk or pass under way */
NOI void check(run_t *S) {
    args_t *A = (args_t *)S->A; const double s0 = now(); const int64_t d = S->d;
    while (S->k < A->ngrid && S->t >= A->grid[S->k]) {
        const int64_t k = S->k; A->clock[k] = s0 - S->t0 - S->hold; A->at[k] = (double)S->t;
        if (A->snap) { double *Sn = A->snap + (A->tell ? 0 : k * 2 * d); for (int64_t c = 0; c < d; c++) { const double v = (double)S->A0[c] + S->alpha * (double)S->ut[c]; Sn[d + c] = v; Sn[c] = -v; } }
        A->info[14] = S->mul + part_; if (A->tell && A->tell(S->t, A->clock[k])) S->stop = 1;
        S->k++;
    }
    if (S->k >= A->ngrid || (A->tmax > 0 && s0 - S->t0 - S->hold > A->tmax)) S->stop = 1;
    S->hold += now() - s0; S->tsc = __rdtsc();
}
/* the eight rows of the first pass from place q0 on are read from the data (those after the sample), converted and written to Xs (asking for them in advance does not help: the reading is limited by the bandwidth of the third cache) */
INL void convert(run_t *S, const int64_t q0) {
    const args_t *A = S->A; const int64_t n = S->n, d = S->d, ld = S->ld, ms = S->ms; const int32_t *ord = S->ord; const double *X = A->X;
    if (__builtin_expect(q0 >= ms && q0 + 8 <= n, 1)) for (int r = 0; r < 8; r++) conv(X + (int64_t)ord[q0 + r] * d, S->Xs + (q0 + r) * ld, d);
    else for (int64_t i = q0 > ms ? q0 : ms; i < q0 + 8 && i < n; i++) conv(X + (int64_t)ord[i] * d, S->Xs + i * ld, d);
}
static void flush(run_t *S) {        /* the column sums go to double */
    const int64_t d = S->d; REAL *restrict c1 = S->c1, *restrict c2 = S->c2; double *restrict s1 = S->sd1, *restrict s2 = S->sd2;
#pragma omp simd
    for (int64_t c = 0; c < d; c++) { s1[c] += c1[c]; s2[c] += c2[c]; c1[c] = 0; c2[c] = 0; }
    S->nfl = 0;
}
/* what changes from group to group: the part c pv left for the next sweep (after a drift pv = ush, inside a block pv = ut), sum of |sum of the row steps|_P^2, rank-one part of the average, visits, visits at its last update */
typedef struct { double c, sm0, alpha; const REAL *pv; int64_t t, tav; V s1v, s2v, s3v, s4v; REAL be, iF; double ev; } loc_t;
INL void after(run_t *S, loc_t *L, const int drift, const int av, const double *z, const double g2, const double ug, const double qa) {      /* z: ut.J, ut.w; ug = - ut.G */
    const double cG = S->a * ug; L->sm0 += g2 - cG * ug; if (av) L->alpha += qa * (cG - L->alpha);
    if (drift) { L->c = S->D.k1 * ug + S->D.k2 * z[0] + S->D.k3 * z[1]; L->pv = S->ush; } else { L->c = cG; L->pv = S->ut; }
}
/* one group of the first pass, from place p on (bb visits, one step eta) */
INL void group1(run_t *S, loc_t *L, const int drift, const int av, const int hasj, const int64_t p, const int bb) {
    const args_t *A = S->A; const int64_t ld = S->ld; const REAL *x = S->Xs + p * ld, *x8[8]; REAL e[8] AL32; V Pg[NV], z[NV], x2[NV], St[NV], Pn[NV], er[NV], Lq[NV], un[NV]; double s[4] AL32;
    L->t += bb; const double qa = av ? avgw((double)L->tav, L->t - L->tav, S->wa, S->q32) : 0; for (int r = 0; r < 8; r++) x8[r] = x + r * ld;
    TICK(1)
    fwd44(x8, S->w, L->pv, (REAL)L->c, S->M, S->ut, (REAL)S->a, ld, z, x2);
    EACH { Pg[l] = LD(S->lab + p + l * VL); St[l] = MUL(S1(L->be), x2[l]); }
    TICK(2)
    L->ev += solve8(1, z, Pg, St, S1(A->tol1), Pn);
    EACH {
        const V pn = Pn[l], lq = MUL(MUL(ADD(pn, pn), SUB(S1(1), pn)), x2[l]); er[l] = SUB(pn, Pg[l]); ST(e + l * VL, er[l]); un[l] = S1(1); Lq[l] = MUL(lq, S1(L->iF));
        L->s2v = FM(MUL(er[l], er[l]), x2[l], L->s2v); L->s3v = ADD(L->s3v, lq); L->s4v = ADD(L->s4v, x2[l]);
    }
    put8(S->rec + 4 * p, Pn, Lq, x2, un);
    TICK(3)
    _mm256_store_pd(s, bwd1(drift, av, hasj, x, e, S->w, S->J, S->A0, S->M, S->ut, S->sh, S->gM, S->c1, S->c2, (REAL)(1.0 / S->n), (REAL)qa, (REAL)S->eta, ld));
    after(S, L, drift, av, s + 2, S->eta * S->eta * s[0], S->eta * s[1], qa); if (av) L->tav = L->t;
    TICK(4)
}
NOI void group1_d(run_t *S, loc_t *L, int64_t p) { group1(S, L, 1, 0, 0, p, 8); }
NOI void group1_da(run_t *S, loc_t *L, int64_t p) { group1(S, L, 1, 1, 0, p, 8); }
NOI void group1_a(run_t *S, loc_t *L, int64_t p, int bb) { group1(S, L, 0, 1, 0, p, bb); }
NOI void group1_m(run_t *S, loc_t *L, int64_t p) { group1(S, L, 0, 0, 0, p, 8); }
NOI void group1_j(run_t *S, loc_t *L, int64_t p) { group1(S, L, 1, 0, 1, p, 8); }
NOI void group1_ja(run_t *S, loc_t *L, int64_t p) { group1(S, L, 1, 1, 1, p, 8); }
#define SYNC { S->t = L.t; S->tav = L.tav; S->alpha = L.alpha; }
/* the rows p .. end of the first pass: one chunk, one step eta */
static void first_chunk(run_t *S, int64_t p, const int64_t end) {
    const args_t *A = S->A; const double eta = S->eta; const int64_t B = A->B; loc_t L; L.c = S->c; L.sm0 = 0; L.s2v = L.s3v = L.s4v = Z0; L.be = (REAL)(fmax(S->Brun, A->beta0) * eta); L.iF = (REAL)(1 / S->F); L.ev = 0; L.t = S->t; L.tav = S->tav; L.alpha = S->alpha; int pre = 1, ng = 0; S->mul += (end - p + 7) / 8 * (56.25 * S->ld + 100) + 11.0 * S->ld;
    for (; p < end; p += 8) {
        const int64_t q = p + 8, rest = end - q; const int bb = rest < 0 ? (int)(8 + rest) : 8, edge = !(q & (B - 1)), drift = edge && rest >= B, av = ++ng >= A->every || rest <= 0; if (av) ng = 0;
        if (pre) { L.c = opening(eta * (end - p < B ? end - p : B), A->fd1, S->lam, S->a, S->M, S->ut, S->J, (REAL)L.c, S->w, S->sh, S->gM, S->ush, S->ld, &S->D); L.pv = S->ush; pre = 0; }
        convert(S, q);
        if (!drift) { if (av) group1_a(S, &L, p, bb); else group1_m(S, &L, p); } else if (__builtin_expect(A->fd1 != 0, 0)) { if (av) group1_ja(S, &L, p); else group1_j(S, &L, p); } else if (av) group1_da(S, &L, p); else group1_d(S, &L, p);
        pre = edge && !drift;
        if (++S->nfl >= 256) flush(S);
        if (L.tav == L.t && __builtin_expect(L.t >= A->grid[S->k], 0)) { SYNC part_ = 26 * (S->ev + L.ev) - (end - q + 7) / 8 * (56.25 * S->ld + 100); check(S); if (S->stop) break; }
    }
    SYNC S->c = L.c; S->ev += L.ev;
    const double s2 = hsum(L.s2v), s3 = hsum(L.s3v); if (eta * eta * s2 > 0) S->Brun = 0.5 * S->Brun + 0.5 * L.sm0 / (eta * eta * s2);
    S->sumL += s3; S->sxs += hsum(L.s4v); S->S2 += s2;
}
/* one group of a later pass, from place p of the order on. Record of a row: probability of class 1, curvature L kept, |x|_P^2 (sign bit: to be computed again, in hand now), eta / v */
INL void group(run_t *S, loc_t *L, const int drift, const int av, const int32_t *o, const int bb, const int64_t pf, const int lines) {
    const args_t *A = S->A; const int64_t ld = S->ld; REAL *const rec = S->rec, *const Xs = S->Xs; const V one = S1(1), hf = S1(0.5), cut = S1(A->cut);
    const REAL *x[8]; int64_t c[8]; REAL e[8] AL32, f[8] AL32; V Pg[NV], Lo[NV], x2[NV], gi[NV], z[NV], St[NV], own[NV], Pn[NV], ev[NV], fv[NV], Ln[NV]; double s[4] AL32; int skip = 0, stale = 0;
    L->t += bb; const double qa = av ? avgw((double)L->tav, L->t - L->tav, S->wa, S->q32) : 0;
#define I_(r) { const int64_t i = bb == 8 || r < bb ? o[r] : 0; c[r] = 2 * i; x[r] = Xs + i * ld; }
    R8(I_)
#undef I_
    if (pf) for (int r = 0; r < 8; r++) { const int64_t q = o[pf + r]; _mm_prefetch((const char *)(rec + 4 * q), _MM_HINT_T0); ask(Xs + q * ld, lines); }
    get8(rec, c, Pg, Lo, x2, gi);
    if (__builtin_expect(bb < 8 || twice(o), 0)) {        /* the last group of a pass may be shorter; a row met twice in a group is treated once */
        REAL t4[4][8] AL32; for (int r = 1; r < bb; r++) for (int l = 0; l < r; l++) if (c[l] == c[r]) skip |= 1 << r;
        for (int r = bb; r < 8; r++) skip |= 1 << r;
        EACH { ST(t4[0] + l * VL, Pg[l]); ST(t4[1] + l * VL, Lo[l]); ST(t4[2] + l * VL, x2[l]); ST(t4[3] + l * VL, gi[l]); }
        for (int r = 0; r < 8; r++) if (skip >> r & 1) { x[r] = S->zero; t4[0][r] = (REAL)0.5; t4[1][r] = t4[2][r] = t4[3][r] = 0; }
        EACH { Pg[l] = LD(t4[0] + l * VL); Lo[l] = LD(t4[1] + l * VL); x2[l] = LD(t4[2] + l * VL); gi[l] = LD(t4[3] + l * VL); }
    }
    EACH {
        stale |= P(movemask)(x2[l]) << (l * VL); const V g = gi[l];                                      /* own step of the row, fitted to its curvature at its last visit */
        if (__builtin_expect(A->fit == 4, 1)) own[l] = P(max)(MUL(hf, g), SUB(g, P(div)(cut, Lo[l])));
        else if (A->fit) { const V y = MUL(Lo[l], g); own[l] = MUL(g, P(div)(ADD(S1(3), y), ADD(S1(6), y))); } else own[l] = g;
    }
    TICK(1)
    if (__builtin_expect(stale, 0)) { fwd44(x, S->w, L->pv, (REAL)L->c, S->M, S->ut, (REAL)S->a, ld, z, x2); S->mul += 24.0 * ld; } else fwd8(x, S->w, L->pv, (REAL)L->c, ld, z);
    EACH St[l] = MUL(MUL(S1(L->be), own[l]), x2[l]);
    TICK(2)
    L->ev += solve8(0, z, Pg, St, S1(A->tol), Pn);
    EACH {
        const V pn = Pn[l]; ev[l] = SUB(pn, Pg[l]); fv[l] = MUL(own[l], SUB(Pg[l], pn)); ST(e + l * VL, ev[l]); ST(f + l * VL, fv[l]);
        Ln[l] = P(max)(MUL(MUL(ADD(pn, pn), SUB(one, pn)), x2[l]), MUL(S1(A->mem), Lo[l]));
        L->s1v = FM(MUL(fv[l], fv[l]), x2[l], L->s1v); L->s3v = ADD(L->s3v, SUB(Ln[l], Lo[l]));
    }
    if (__builtin_expect(!skip, 1)) {
#ifdef DBL
        EACH { const V a = P(unpacklo)(Pn[l], Ln[l]), b = P(unpackhi)(Pn[l], Ln[l]); _mm_storeu_pd(rec + 2 * c[4 * l], _mm256_castpd256_pd128(a)); _mm_storeu_pd(rec + 2 * c[4 * l + 1], _mm256_castpd256_pd128(b)); _mm_storeu_pd(rec + 2 * c[4 * l + 2], _mm256_extractf128_pd(a, 1)); _mm_storeu_pd(rec + 2 * c[4 * l + 3], _mm256_extractf128_pd(b, 1)); }
#else
        const V a = P(unpacklo)(Pn[0], Ln[0]), b = P(unpackhi)(Pn[0], Ln[0]); const __m128 a0 = _mm256_castps256_ps128(a), b0 = _mm256_castps256_ps128(b), a1 = _mm256_extractf128_ps(a, 1), b1 = _mm256_extractf128_ps(b, 1);
#define O_(r, v) _mm_storel_pi((__m64 *)(rec + 2 * c[r]), v); _mm_storeh_pi((__m64 *)(rec + 2 * c[r + 1]), v);
        O_(0, a0) O_(2, b0) O_(4, a1) O_(6, b1)
#undef O_
#endif
    } else { REAL p8[8] AL32, l8[8] AL32; EACH { ST(p8 + l * VL, Pn[l]); ST(l8 + l * VL, Ln[l]); } for (int r = 0; r < 8; r++) if (!(skip >> r & 1)) { rec[2 * c[r]] = p8[r]; rec[2 * c[r] + 1] = l8[r]; } }
    if (__builtin_expect(stale, 0)) { REAL t8[8] AL32; EACH ST(t8 + l * VL, x2[l]); for (int r = 0; r < 8; r++) if (!(skip >> r & 1)) rec[2 * c[r] + 2] = t8[r]; }
    TICK(3)
    _mm256_store_pd(s, bwd(drift, av, x, f, e, S->w, S->J, S->A0, S->M, S->ut, S->sh, S->gM, (REAL)(1.0 / S->n), (REAL)qa, ld));
    after(S, L, drift, av, s + 2, s[0], -s[1], qa); if (av) L->tav = L->t;
    TICK(4)
}
NOI void group_d(run_t *S, loc_t *L, const int32_t *o, int64_t pf, int lines) { group(S, L, 1, 0, o, 8, pf, lines); }
NOI void group_da(run_t *S, loc_t *L, const int32_t *o, int64_t pf, int lines) { group(S, L, 1, 1, o, 8, pf, lines); }
NOI void group_m(run_t *S, loc_t *L, const int32_t *o, int64_t pf, int lines) { group(S, L, 0, 0, o, 8, pf, lines); }
NOI void group_a(run_t *S, loc_t *L, const int32_t *o, int bb) { group(S, L, 0, 1, o, bb, 0, 0); }
NOI void later_pass(run_t *S, const int64_t N) {
    const args_t *A = S->A; const int64_t n = S->n, ld = S->ld, B = A->B, part = n / 20 > 1 ? n / 20 : 1, step = (part + B - 1) / B * B, every = A->every; const int32_t *o = S->o;
    loc_t L; L.c = S->c; L.sm0 = 0; L.ev = 0; L.alpha = S->alpha; L.t = S->t; L.tav = S->tav; L.s1v = L.s3v = Z0; L.be = (REAL)fmax(S->Brun, A->beta0); int pre = 1; int64_t ng = 0;
    for (int64_t p = 0, end = step < N ? step : N; p < N; p += 8) {
        const int64_t q = p + 8, rest = N - q; const int edge = !(q & (B - 1)), drift = edge && rest >= B, av = ++ng >= every || q >= end; if (av) ng = 0;
        if (__builtin_expect(pre, 0)) { L.c = opening(S->eta * n / N * (N - p < B ? N - p : B), 1, S->lam, S->a, S->M, S->ut, S->J, (REAL)L.c, S->w, S->sh, S->gM, S->ush, ld, &S->D); L.pv = S->ush; S->mul += 11.0 * ld; }
        pre = edge && !drift; const int64_t pf = S->ps && q + S->ps <= N ? S->ps : 0;
        if (__builtin_expect(rest < 0, 0)) group_a(S, &L, o + p, (int)(8 + rest));
        else if (drift) { if (av) group_da(S, &L, o + p, pf, S->ls); else group_d(S, &L, o + p, pf, S->ls); } else if (av) group_a(S, &L, o + p, 8); else group_m(S, &L, o + p, pf, S->ls);
        if (av && __builtin_expect(L.t >= A->grid[S->k], 0)) { SYNC part_ = 26 * (S->ev + L.ev) + (double)(p / 8 + 1) * (33.25 * ld + 130); check(S); if (S->stop) break; }
        if (q >= end) {                                   /* end of a chunk: the measured overlap */
            const double s1 = hsum(L.s1v); if (s1 > 0) S->Brun = 0.5 * S->Brun + 0.5 * L.sm0 / s1;
            L.be = (REAL)fmax(S->Brun, A->beta0); L.sm0 = 0; L.s1v = Z0; S->sumL += hsum(L.s3v); L.s3v = Z0; end = end + step < N ? end + step : N;
        }
    }
    SYNC S->c = L.c; S->ev += L.ev; S->mul += (double)((N + 7) / 8) * (33.25 * ld + 130);
}
/* rule 4: the visits of pass T and their order; returns their number. Row i: v = 1/(2T) + sqrt(1/(4T^2) + L_i / Lbar) limited to [vfloor, most]; running count a_i; m = floor(a_i + v) visits, the j-th at the time |1 - |1 - |t||| with
   t = (j - a_i + w (U - 1/2)) / v, U uniform (spread = 1), or at a random place (spread = 0); a_i <- a_i + v - m. The visits are taken bucket after bucket of the time (n / 8 buckets), in any order inside a bucket. Here v >= vfloor >= w / 2, so that |t| <= 2
   and the reflection is min(|t|, 2 - |t|). */
INL __m256 unif(__m256i *s) {      /* eight numbers in [1, 2): four generators xorshift64 */
    __m256i x = *s; x = _mm256_xor_si256(x, _mm256_slli_epi64(x, 13)); x = _mm256_xor_si256(x, _mm256_srli_epi64(x, 7)); x = _mm256_xor_si256(x, _mm256_slli_epi64(x, 17)); *s = x;
    return _mm256_castsi256_ps(_mm256_or_si256(_mm256_srli_epi32(x, 9), _mm256_set1_epi32(0x3f800000)));
}
NOI int64_t plan(run_t *S, int64_t T, double Lb) {
    const args_t *A = S->A; const int64_t n = S->n; const double h2 = 1.0 / (2 * T); const V h2v = S1(h2), h4v = S1(h2 * h2), iL = S1(1 / Lb), lo = S1(A->vfloor), hi = S1(A->most), one = S1(1), et = S1(S->eta), Fv = S1(S->F), sg = S->fresh ? S1(-0.0) : Z0;
    REAL *restrict ta = S->ta; int32_t *restrict cn = S->cn; REAL *rec = S->rec; static const int64_t c8[8] = {0, 2, 4, 6, 8, 10, 12, 14}; int64_t m = 0, N = 0; double *ex = A->plan ? malloc(16 * (n + 8)) : NULL;
    const int nb = (int)(n / 8 > 0 ? n / 8 : 1); const float w = (float)A->w; const V nbf = S1(nb), b0 = S1(1 - 1.5 * A->w); float *restrict ts = S->tm, *restrict tb = ts + n + 16;      /* time of the visit 1 + r, in buckets: tb + ts (r + w U), U in [1, 2) */
    for (int64_t i = 0; i < n; i += 8) {                 /* after the first pass (fresh) the L_i go to the last metric and the |x|_P^2 are marked */
        V p[NV], L[NV], x2[NV], gi[NV]; get8(rec + 4 * i, c8, p, L, x2, gi);
        EACH {
            const int j = l * VL; L[l] = MUL(L[l], Fv); x2[l] = P(xor)(x2[l], sg); const V v = P(min)(hi, P(max)(ADD(h2v, P(sqrt)(FM(L[l], iL, h4v))), lo)), a0 = LD(ta + i + j), ac = ADD(a0, v), fl = P(floor)(ac), iv = P(div)(one, v);
            gi[l] = MUL(et, iv); ST(ta + i + j, SUB(ac, fl));
#ifdef DBL
            _mm_storeu_si128((__m128i *)(cn + i + j), _mm256_cvttpd_epi32(fl)); _mm_storeu_ps(ts + i + j, _mm256_cvtpd_ps(MUL(iv, nbf))); _mm_storeu_ps(tb + i + j, _mm256_cvtpd_ps(MUL(MUL(iv, nbf), SUB(b0, a0))));
#else
            const V sn = MUL(iv, nbf); _mm256_storeu_si256((__m256i *)(cn + i), _mm256_cvttps_epi32(fl)); ST(ts + i, sn); ST(tb + i, MUL(sn, SUB(b0, a0)));
#endif
            if (ex) { REAL t[VL], u[VL]; ST(t, v); ST(u, a0); for (int r = 0; r < VL; r++) { ex[i + j + r] = t[r]; ex[n + 8 + i + j + r] = u[r]; } }
        }
        put8(rec + 4 * i, p, L, x2, gi);
    }
    S->F = 1; S->fresh = 0; for (int64_t i = 0; i < n; i++) m += cn[i];
    if (m + 64 > room) { free(big); room = m + m / 4 + 64; big = malloc(16 * room + 4 * (n / 8 + 64)); }
    int32_t *o = S->o = big; S->mul += 14.0 * n;
    if (A->plan) { A->plan(T, m, cn, ex, ex + n + 8, o); free(ex); return m; }
    if (!A->spread) {
        for (int64_t i = 0; i < n; i++) { const int c = cn[i]; _mm256_storeu_si256((__m256i *)(o + N), _mm256_set1_epi32((int)i)); if (__builtin_expect(c > 8, 0)) for (int q = 8; q < c; q++) o[N + q] = (int32_t)i; N += c; }
        shuffle(o, N); return N;
    }
    uint32_t *restrict id = (uint32_t *)big + room, *restrict key = id + room, *restrict at = key + 2 * room; float *restrict un = (float *)(key + room); __m256i st = S->vs, ii = _mm256_setzero_si256(); const __m256i i1 = _mm256_set1_epi32(1);
    const __m256 ramp = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), w_ = _mm256_set1_ps(w), nb2 = _mm256_set1_ps(2.0f * nb), sg_ = _mm256_set1_ps(-0.0f);
    for (int64_t j = 0; j < m; j += 8) _mm256_storeu_ps(un + j, unif(&st));
#define KEY_(r, rr) { const __m256 a = _mm256_andnot_ps(sg_, _mm256_fmadd_ps(s, _mm256_fmadd_ps(w_, _mm256_loadu_ps(un + N + r), rr), b)); _mm256_storeu_si256((__m256i *)(key + N + r), _mm256_cvttps_epi32(_mm256_min_ps(a, _mm256_sub_ps(nb2, a)))); _mm256_storeu_si256((__m256i *)(id + N + r), ii); }
#pragma GCC unroll 4
    for (int64_t i = 0; i < n; i++) {
        const int64_t c = cn[i]; const __m256 s = _mm256_broadcast_ss(ts + i), b = _mm256_broadcast_ss(tb + i); KEY_(0, ramp)
        if (__builtin_expect(c > 8, 0)) for (int64_t r = 8; r < c; r += 8) KEY_(r, _mm256_add_ps(ramp, _mm256_set1_ps((float)r)))
        ii = _mm256_add_epi32(ii, i1); N += c;
    }
#undef KEY_
    S->vs = st; memset(at, 0, 4 * (nb + 1));
#pragma GCC unroll 4
    for (int64_t j = 0; j < N; j++) at[key[j]]++;
    uint32_t sum = 0; for (int64_t b = 0; b <= nb; b++) { const uint32_t c = at[b]; at[b] = sum; sum += c; }
#pragma GCC unroll 4
    for (int64_t j = 0; j < N; j++) { const uint64_t k = key[j]; const uint32_t q = at[k]; at[k] = q + 1; o[q] = (int32_t)id[j]; }
    return N;
}
/* w <- w + c ut; the distance |w|_{P^-1} from the start */
NOI double distance(run_t *S) {
    const V c_ = S1(S->c); V q0 = Z0, q1 = Z0; for (int64_t c = 0; c < S->ld; c += VL) { const V w = FM(c_, LD(S->ut + c), LD(S->w + c)); ST(S->w + c, w); q0 = FM(MUL(w, w), LD(S->iM + c), q0); q1 = FM(w, LD(S->uiM + c), q1); }
    S->c = 0; double z[4] AL32; _mm256_store_pd(z, sums4(q0, q1, Z0, Z0)); return sqrt(z[0] + S->a / (1 - S->a) * z[1] * z[1]);
}
/* new metric from the first m rows; the L_i, their sum and the sum of |r|^2 |x|_P^2 are multiplied by the ratio of the mean |x|_P^2 in the new and in the old metric (plain column sums of the rows read, k from the sample) */
static void renew(run_t *S, int64_t m, int final) {
    const args_t *A = S->A; const int64_t d = S->d, ld = S->ld; double old = 0; flush(S); axpy((REAL)S->alpha, S->ut, S->A0, ld); S->alpha = 0; axpy((REAL)S->c, S->ut, S->w, ld); S->c = 0;
    for (int64_t c = 0; c < d; c++) old += (double)S->M[c] * S->sd2[c];
    old *= S->met.k; metric(S->sd1, S->sd2, S->s64, m, final, A, S->Xs, S->ms, ld, S->M, S->ut, S->iM, S->uiM, &S->met); S->a = S->met.a;
    const double f = old > 0 ? S->met.tot / old : 1; S->F *= f; S->sumL *= f; S->S2 *= f; S->mul += 13.0 * d + S->ms * ld;
}
#ifdef DBL
void grit2_d(args_t *A) {
#else
void grit2_s(args_t *A) {
#endif
    run_t R, *S = &R; memset(S, 0, sizeof R); S->t0 = now(); S->A = A;
    const int64_t n = S->n = A->n, d = S->d = A->d, ld = S->ld = (d + 7) & ~7L, ms = S->ms = A->ms < n ? A->ms : n, B = A->B; S->lam = A->lam;
    S->wa = fmin(1.0, 1 / (A->avg * n)); S->q32 = 1 - pow(1 - S->wa, 32); S->F = 1; S->fresh = 1;
    S->ps = n * ld * (int64_t)sizeof(REAL) > 1 << 20 ? 8 * A->pf : 0; S->ls = (int)((sizeof(REAL) * ld + 63) / 64) + (sizeof(REAL) * ld % 64 ? 1 : 0);      /* rows of the later passes asked for in advance when the copy does not fit in the second cache */
    const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040); S->tsc = __rdtsc(); tails(d); for (int i = 0; i < 16; i++) A->info[i] = 0;
    reserve(sizeof(REAL) * (13 * ld + (n + 8) * ld + 6 * (n + 16)) + 24 * d + 16 * (n + 16) + 64 * 40);
    REAL *b = take(sizeof(REAL) * 13 * ld); memset(b, 0, sizeof(REAL) * 13 * ld);
    S->w = b; S->J = b + ld; S->A0 = b + 2 * ld; S->M = b + 3 * ld; S->ut = b + 4 * ld; S->sh = b + 5 * ld; S->gM = b + 6 * ld; S->ush = b + 7 * ld; S->iM = b + 8 * ld; S->uiM = b + 9 * ld; S->c1 = b + 10 * ld; S->c2 = b + 11 * ld; S->zero = b + 12 * ld;
    S->Xs = take(sizeof(REAL) * (n + 8) * ld); S->rec = take(sizeof(REAL) * 4 * (n + 16)); S->ta = take(sizeof(REAL) * (n + 16)); S->lab = take(sizeof(REAL) * (n + 16)); S->cn = take(4 * (n + 16)); S->ord = take(4 * n); S->tm = take(8 * (n + 16));
    S->sd1 = take(24 * d); S->sd2 = S->sd1 + d; S->s64 = S->sd2 + d; memset(S->sd1, 0, 24 * d);
    int32_t *ord = S->ord; const int64_t *y = A->y;
    rs = (uint64_t)A->seed * 0x9e3779b97f4a7c15ull + 0x1234567; S->vs = _mm256_setr_epi64x((long long)(wy() | 1), (long long)(wy() | 1), (long long)(wy() | 1), (long long)(wy() | 1));
    if (A->first) { for (int64_t i = 0; i < n; i++) ord[i] = (int32_t)A->first[i]; } else for (int64_t i = 0; i < n; i++) { const int64_t jx = ((wy() >> 32) * (uint64_t)(i + 1)) >> 32; ord[i] = ord[jx]; ord[jx] = (int32_t)i; }   /* random order of the first pass */
    for (int64_t i = 0; i < n; i++) S->lab[i] = (REAL)y[ord[i]];
    for (int64_t i = n; i < n + 8; i++) S->lab[i] = (REAL)0.5;                       /* the lanes after the last row: a row of zeros, no residual */
    memset(S->Xs + n * ld, 0, sizeof(REAL) * 8 * ld);
    /* the sample: ms rows read in advance, their column sums, the first metric */
    for (int64_t r = 0; r < ms; r += 8) {
        const int m = ms - r < 8 ? (int)(ms - r) : 8; for (int q = 0; q < 8; q++) if (q < m) conv(A->X + (int64_t)ord[r + q] * d, S->Xs + (r + q) * ld, d); else memset(S->Xs + (r + q) * ld, 0, sizeof(REAL) * ld);
        const REAL *x = S->Xs + r * ld;
        for (int64_t c = 0; c < ld; c += VL) { V s1 = LD(S->c1 + c), s2 = LD(S->c2 + c); for (int q = 0; q < 8; q++) { const V v = LD(x + q * ld + c); s1 = ADD(s1, v); s2 = FM(v, v, s2); } ST(S->c1 + c, s1); ST(S->c2 + c, s2); }
    }
    for (int64_t c = 0; c < d; c++) { S->sd1[c] = S->c1[c]; S->s64[c] = S->c2[c]; }
    memset(S->c1, 0, sizeof(REAL) * 2 * ld);
    metric(S->sd1, S->s64, S->s64, ms, ms >= n, A, S->Xs, ms, ld, S->M, S->ut, S->iM, S->uiM, &S->met); memset(S->sd1, 0, 8 * d); S->mul = 2.0 * ms * d + 12.0 * d + ms * ld;
    S->a = S->met.a; S->eta = START(S->met.x2bar); S->Brun = A->beta0; S->due = 2 * ms; double cone = 0; int64_t pos = 0, T = 1;
    convert(S, 0);
    TICK(0)
    if (A->ngrid <= 0) goto done;
    while (pos < n) {                  /* the first pass, by chunks */
        int64_t part = n / 20 > 1 ? n / 20 : 1; const int64_t q = pos / 8 > 24 ? pos / 8 : 24; if (q < part) part = q;
        int64_t cnt = (part + B - 1) / B * B; if (cnt > n - pos) cnt = n - pos;
        first_chunk(S, pos, pos + cnt); if (S->stop) goto done;
        pos += cnt; TICK(1)
        if (pos >= S->due && pos < n) { S->due = 2 * pos; S->far = 0; renew(S, pos, 0); }
        const double dist = distance(S); if (dist > S->far) S->far = dist;
        S->eta = S->far > 0 ? fmin(A->kappa * S->far / sqrt(fmax(S->S2, 1e-300)), LIMIT(fmax(S->sumL / pos, 1e-300))) : START(S->sxs / pos); S->mul += 5.0 * ld;
        TICK(5)
    }
    cone = fmin(S->eta * (S->sumL / n) / A->slope, 1.0); renew(S, n, 1);          /* the last metric, from all the rows, fixed from now on */
    if (A->acc0) for (int64_t i = 0; i < n; i++) S->ta[i] = (REAL)A->acc0[ord[i]];
    else for (int64_t i = 0; i < n; i += 8) {
        const __m256 u = _mm256_sub_ps(unif(&S->vs), _mm256_set1_ps(1));
#ifdef DBL
        ST(S->ta + i, _mm256_cvtps_pd(_mm256_castps256_ps128(u))); ST(S->ta + i + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(u, 1)));
#else
        ST(S->ta + i, u);
#endif
    }
    A->info[5] = now() - S->t0 - S->hold;
    TICK(5)
    for (int64_t empty = 0; !S->stop && empty < 1000; ) {
        T++; const double Lb = S->sumL > 0 ? fmax(S->sumL / n, 1e-30) : 1; S->eta = S->sumL > 0 ? fmin(A->slope * (cone + T - 1) / Lb, LIMIT(Lb)) : 0; const int64_t N = plan(S, T, Lb);
        TICK(6)
        if (N) { later_pass(S, N); empty = 0; } else empty++;
    }
done:
    A->visits = (double)S->t; A->evals = S->ev; A->info[0] = (double)S->k; A->info[1] = (double)T; A->info[2] = S->Brun; A->info[3] = S->eta; A->info[4] = S->a; A->info[6] = now() - S->t0 - S->hold;
    A->info[7] = (double)pool_at + 16.0 * (double)room + 4.0 * (double)(n / 8 + 64); A->info[15] = S->mul + 26.0 * S->ev;      /* bytes beyond the data; multiplications */
    free(pool); free(big); pool = NULL; big = NULL; room = 0; _mm_setcsr(csr);
}
int64_t grit2_args(void) { return sizeof(args_t); }      /* checked by grit.py against its own description of the arguments */
