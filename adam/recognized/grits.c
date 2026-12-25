/* RampSAGA for rows stored in CSR form, one row at a time, at a cost proportional to the nonzero numbers of the row. Rules: grit_rules.md, Section 7; called by grit.py.
   Between two visits of a column its entries of W and of the average A follow   W = P (U - C J),   A = Q (B + E U - F J)   with U, J, B fixed and five scalars P, C, Q, E, F common to all
   the columns that have the same scale M (at most 16 groups), so a visit writes only the columns of its row. Proof, for a visit with step g and weight w in the average:
   old gradients and ridge: W becomes (W - g M J)/(1 + g lam M) = P' (U - C' J) with P' = P/(1 + g lam M), C' = C + g M/P;   row: J += j x, W += v x, that is U += (v/P' + C' j) x;
   average: A becomes (1 - w) A + w W = Q' (B + E' U - F' J) with Q' = (1 - w) Q, E' = E + w P'/Q', F' = F + w P' C'/Q';   a change of U and J leaves A as it was if B -= E dU - F dJ.
   When P or Q becomes too small the columns are written out and the scalars start again at P = Q = 1, C = E = F = 0.
   The file includes itself twice (double, float). AVX2 + FMA. State: d x 4 numbers (U, J, B, 0) for two classes; d x 3 Kp (U, J, B of all classes) for K > 2, Kp = 4 (K <= 4) or a multiple of 8. */
#ifndef REAL
#define _GNU_SOURCE
#define CUT (A->cut)      /* own step of a row: max(eta_i / 2, eta_i - CUT / L_i); cut + slope <= 1 in the theorem for a growing step (slope 1/3) */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#define INL static inline __attribute__((always_inline))
#define SLOW 8                                      /* evaluations after which the fast row solver gives way to the safeguarded one */
#define GMAX 16                                     /* groups of columns with the same scale */
#define AHEAD 2                                     /* prefetching: the row of the visit after the next one, its first MOST entries; the columns of the next row when the state has more than WIDE bytes (the second cache holds 2 MB) */
#define MOST 64
#define WIDE 1500000
typedef double vg __attribute__((vector_size(8 * GMAX), aligned(32)));
typedef struct {
    int64_t n, d, K, seed; const int64_t *ptr; const int32_t *ind; const double *val; const void *work; const int64_t *y;   /* work: val in the working precision, or NULL */
    double lam, slope, kappa, avg, fl, vmax, ridge, prior, met, delta, pmin, acc, first, least, part, cap, look, fit, low, mem, unit, full, ord, jit, cut, power, mults; int64_t ms;      /* the constants: grit.py */
    int64_t ngrid; const int64_t *grid;                            /* checkpoints: numbers of rows read, increasing */
    int64_t eval; double fstop; int64_t maxrows, maxpass;          /* eval: the objective at A is computed at the checkpoints (outside the clock); stop below fstop, after maxrows rows, after maxpass passes */
    double *out;                                                   /* ngrid x 5: rows read, seconds, F(A), nonzero numbers read, evaluations of the softmax */
    double *Aout, *Wout; int32_t *olog; double *elog; int64_t *mlog; int64_t (*tell)(int64_t, double); /* final A and W (Ke x d); log (or NULL): row of each visit; own step, step of the drift; visits of each pass */
} args_t;
int64_t grits_args(void) { return sizeof(args_t); }      /* checked by grit.py against its own description of the arguments */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs;                                 /* wyrand; bounded integers: Lemire (as in cadam.c) */
INL uint64_t wy(void) { rs += 0xa0761d6478bd642full; __uint128_t p = (__uint128_t)rs * (rs ^ 0xe7037ed1a0b428dbull); return (uint64_t)(p >> 64) ^ (uint64_t)p; }
static void shuffle(int32_t *p, int64_t n) {
    for (int64_t i = n - 1; i > 0; i--) { uint32_t j = ((wy() >> 32) * (uint64_t)(i + 1)) >> 32; int32_t s = p[i]; p[i] = p[j]; p[j] = s; }
}
static void *al(size_t b) {                         /* aligned; huge pages when large (as in cadam.c) */
    void *p; const size_t a = b >= 1 << 21 ? 1 << 21 : 64; b = (b + 2 * a - 1) / a * a; if (posix_memalign(&p, a, b)) abort(); if (a > 64) madvise(p, b, MADV_HUGEPAGE); return p;
}
static void *zal(size_t b) { void *p = al(b); memset(p, 0, b); return p; }
/* curvature of a row tr(C^2) / tr(C), C = diag(p) - p p^T, from e = 1 - p_lab and the sums of the squares and of the cubes of the residual r = p - e_lab: no loss of digits when p_lab is near 1 */
INL double curv(double e, double q2, double q3) { const double p = 1 - e, s2 = q2 - e * e, s3 = q3 + e * e * e, t = e * (1 + p) - s2; return t > 0 ? (p * p * (e * e + 2 * s2) + s2 + s2 * s2 - 2 * s3) / t : 0; }
/* w with w + log w = y */
static double omega(double y) {
    if (y < -40) return exp(y);
    double w = y > 1.5 ? y - log(y) : y > -2 ? log1p(exp(y)) * (y > 0 ? 0.75 : 0.85) + 1e-3 : exp(y) * (1 - exp(y) * 0.8);
    for (int it = 0; it < 8; it++) { const double r = y - w - log(w), a = 1 + w, s = r / a; w *= 1 + s * (1 + s * 0.5 / a); if (fabs(s) < 1e-9) break; if (!(w > 0)) w = 1e-3; }
    return w;
}
/* safe row solver: r = p(v - s r) - e_lab to rounding for any s >= 0 and v; r on input: start; returns the curvature of the row. K = 1 (one row kept of two classes): Newton, bisection when it leaves the bracket or does
   not halve the error. K > 2: Newton with halved steps on the convex function log sum exp(v - s r) - (v - s r)_lab + s |r|^2 / 2; after 14 rounds the same equation by its one unknown l = log sum exp of the new margins
   p_k = omega(c_k - l + log s) / s, c = v + s e_lab, sum p = 1; the sum is convex and decreasing in l, so Newton from l = max c - s goes up to the solution */
static double solve(int64_t K, const double *v, double s, int lab, double *r) {
    if (K == 1) {
        double lo = -lab, hi = 1 - lab, q = r[0], p, was = 1e300; if (q < lo) q = lo;
        if (q > hi) q = hi;
        for (int it = 0; it < 80; it++) {
            p = 1 / (1 + exp(-2 * (v[0] - s * q))); const double h = 2 * p * (1 - p), f = q - (p - lab); if (f > 0) hi = q; else lo = q;
            double nq = q - f / (1 + s * h); if (!(nq > lo && nq < hi) || fabs(f) > 0.5 * was) nq = 0.5 * (lo + hi);
            const double st = fabs(nq - q); was = fabs(f); q = nq; if (st < 1e-14) break;
        }
        r[0] = q; p = q + lab; return 2 * p * (1 - p);
    }
    double p[K], z[K], st[K], rr[K], old = 1e300, step = 1, e = 1; for (int64_t k = 0; k < K; k++) st[k] = 0;
    for (int it = 0; it < 14; it++) {
        double mx = -1e300, sm = 0, q2 = 0;
        for (int64_t k = 0; k < K; k++) { rr[k] = r[k] - step * st[k]; z[k] = v[k] - s * rr[k]; if (z[k] > mx) mx = z[k]; q2 += rr[k] * rr[k]; }
        for (int64_t k = 0; k < K; k++) { p[k] = exp(z[k] - mx); sm += p[k]; }
        const double phi = mx + log(sm) - z[lab] + 0.5 * s * q2;
        if (e > 1e-12 && phi > old + 1e-14 * fabs(old) && step > 1e-6) { step *= 0.5; continue; }      /* no test once the step is at the level of rounding */
        old = phi; step = 1; double a = 0, b = 0; e = 0;
        for (int64_t k = 0; k < K; k++) { r[k] = rr[k]; p[k] /= sm; st[k] = r[k] - p[k]; }
        st[lab] += 1;
        for (int64_t k = 0; k < K; k++) { const double D = p[k] / (1 + s * p[k]); a += D * st[k]; b += D; }
        for (int64_t k = 0; k < K; k++) { st[k] = (st[k] + p[k] * s * a / b) / (1 + s * p[k]); e += st[k] * st[k]; }      /* 1 - s sum p D = sum D */
        if (e < 1e-28) break;
    }
    if (!(e < 1e-28)) {
        double top = -1e300, l = -s, S = 1; const double ls = log(s); for (int64_t k = 0; k < K; k++) { const double c = v[k] + (k == lab ? s : 0); if (c > top) top = c; }
        for (int it = 0; it < 200; it++) {
            double g = 0; S = 0; for (int64_t k = 0; k < K; k++) { const double w = omega((v[k] - top) + (k == lab ? s : 0) - l + ls); p[k] = w / s; S += p[k]; g += w / (1 + w) / s; }
            const double c = (S - 1) / g; l += c; if (fabs(c) <= 4e-16 * (fabs(l) + 1) || S - 1 <= 1e-15) break;
        }
        for (int64_t k = 0; k < K; k++) r[k] = p[k] / S - (k == lab);
    }
    double q2 = 0, q3 = 0; for (int64_t k = 0; k < K; k++) { q2 += r[k] * r[k]; q3 += r[k] * r[k] * r[k]; }
    return curv(-r[lab], q2, q3);
}
/* F at A (Ke x d, doubles) */
static double objective(const args_t *a, const double *A) {
    const int64_t K = a->K, Ke = K == 2 ? 1 : K, d = a->d; double s = 0, r = 0, z[Ke]; double *T = al(8 * d * Ke);
    for (int64_t k = 0; k < Ke; k++) for (int64_t j = 0; j < d; j++) { T[j * Ke + k] = A[k * d + j]; r += A[k * d + j] * A[k * d + j]; }
    for (int64_t i = 0; i < a->n; i++) {
        for (int64_t k = 0; k < Ke; k++) z[k] = 0;
        for (int64_t p = a->ptr[i]; p < a->ptr[i + 1]; p++) { const double *t = T + (int64_t)a->ind[p] * Ke, v = a->val[p]; for (int64_t k = 0; k < Ke; k++) z[k] += v * t[k]; }
        if (K == 2) { double u = a->y[i] ? -2 * z[0] : 2 * z[0]; s += u > 0 ? u + log1p(exp(-u)) : log1p(exp(u)); }
        else { double m = z[0], q = 0; for (int64_t k = 1; k < K; k++) if (z[k] > m) m = z[k]; for (int64_t k = 0; k < K; k++) q += exp(z[k] - m); s += m + log(q) - z[a->y[i]]; }
    }
    free(T); return s / a->n + 0.5 * a->lam * r * (K == 2 ? 2 : 1);
}
#define CAT_(a, b) a##_##b
#define CAT(a, b) CAT_(a, b)
#define REAL double
#define N(f) CAT(f, d)
#define V __m256d
#define VL 4
#define P(op) _mm256_##op##_pd
#include "grits.c"
#undef REAL
#undef N
#undef V
#undef VL
#undef P
#define REAL float
#define N(f) CAT(f, s)
#define V __m256
#define VL 8
#define P(op) _mm256_##op##_ps
#define SINGLE
#include "grits.c"
#else
#undef S1
#undef LD
#undef ST
#undef FM
#undef FN
#define S1 P(set1)
#define LD P(loadu)
#define ST P(storeu)
#define FM P(fmadd)
#define FN P(fnmadd)
typedef REAL N(v4) __attribute__((vector_size(4 * sizeof(REAL)), aligned(4 * sizeof(REAL))));
typedef REAL N(v8) __attribute__((vector_size(8 * sizeof(REAL)), aligned(sizeof(REAL))));
#ifndef SINGLE
INL V N(vexp)(V x) {                                /* from cadam.c */
    V k = P(round)(P(mul)(x, S1(1.4426950408889634)), 8);
    V r = FN(k, S1(1.90821492927058770002e-10), FN(k, S1(6.93147180369123816490e-01), x)), p = S1(2.748836060143443767e-07);
    static const double c[10] = {1.0, 1.0000000000000064459e+00, 4.9999999999997282323e-01, 1.6666666666557655194e-01, 4.1666666668428505783e-02,
        8.3333333846953608875e-03, 1.3888888498665703827e-03, 1.9841171347339172349e-04, 2.4801918036670990732e-05, 2.7639783565121895811e-06};
    for (int i = 9; i >= 0; i--) p = FM(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(P(add)(k, S1(6755399441055744.0))), _mm256_set1_epi64x(1023)), 52);
    return P(mul)(p, _mm256_castsi256_pd(e));
}
INL REAL N(hsum)(V a) { __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s))); }
INL REAL N(hmax)(V a) { __m128d s = _mm_max_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_max_sd(s, _mm_unpackhi_pd(s, s))); }
#define EMX 700.0
#else
INL V N(vexp)(V x) {
    V k = P(round)(P(mul)(x, S1(1.44269504f)), 8);
    V r = FN(k, S1(-2.12194440e-4f), FN(k, S1(0.693359375f), x)), p = S1(1.3836831538e-03f);
    static const float c[6] = {1.0f, 1.0000000363e+00f, 4.9999992075e-01f, 1.6666420072e-01f, 4.1668226264e-02f, 8.3748240340e-03f};
    for (int i = 5; i >= 0; i--) p = FM(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return P(mul)(p, _mm256_castsi256_ps(e));
}
INL REAL N(hsum)(V a) { __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); s = _mm_add_ps(s, _mm_movehl_ps(s, s)); return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1))); }
INL REAL N(hmax)(V a) { __m128 s = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); s = _mm_max_ps(s, _mm_movehl_ps(s, s)); return _mm_cvtss_f32(_mm_max_ss(s, _mm_shuffle_ps(s, s, 1))); }
#undef EMX
#define EMX 86.0
#endif
/* fast row solver (that of acc_fast.c): Newton with steps of at most two units of logit, until the last step is below delta units of logit; after SLOW evaluations: solve(); r is replaced; returns the curvature */
INL REAL N(prox2)(REAL z, REAL s, REAL lab, REAL *r, REAL delta, double *ev) {
    REAL q = *r, p, h, st, m; const REAL z0 = z;
    for (int it = 0; ; it++) {
        if (__builtin_expect(it == SLOW, 0)) { double v = (double)z0 + (double)s * *r, u = *r, g = solve(1, &v, s, (int)lab, &u); *r = u; return g; }
        REAL u = -2 * z; u = u > (REAL)EMX ? (REAL)EMX : u < (REAL)-EMX ? (REAL)-EMX : u; V e = N(vexp)(S1(u));
#ifdef SINGLE
        p = 1 / (1 + _mm256_cvtss_f32(e));
#else
        p = 1 / (1 + _mm256_cvtsd_f64(e));
#endif
        h = 2 * p * (1 - p); st = (q - (p - lab)) / (1 + s * h); m = s * st; m = m < 0 ? -m : m; *ev += 1;
        if (__builtin_expect(m <= delta, 1)) { q -= st; break; }
        if (m > 2) st *= 2 / m;
        q -= st; z += s * st;
    }
    if (q > 1 - lab) q = 1 - lab;
    if (q < -lab) q = -lab;
    *r = q; p = q + lab; return 2 * p * (1 - p);
}
INL REAL N(proxk)(int64_t K, REAL *z, REAL s, int lab, REAL *r, int64_t Kp, REAL delta, double *ev) {
    const V one = S1(1), s_ = S1(s), sg = S1((REAL)-0.0); REAL p_[Kp], D_[Kp], f_[Kp];
    double v0[Kp], r0[Kp]; for (int64_t k = 0; k < K; k++) { v0[k] = (double)z[k] + (double)s * r[k]; r0[k] = r[k]; }
    r[lab] += 1;                                    /* the probabilities r + e_lab */
    for (int it = 0; ; it++) {
        if (__builtin_expect(it == SLOW, 0)) { double g = solve(K, v0, s, lab, r0); for (int64_t k = 0; k < K; k++) r[k] = r0[k]; return g; }
        V m = LD(z), sm = P(setzero)(), a = sm, b = sm, big = sm;
        for (int64_t k = VL; k < Kp; k += VL) m = P(max)(m, LD(z + k));
        m = S1(N(hmax)(m));
        for (int64_t k = 0; k < Kp; k += VL) { V e = N(vexp)(P(max)(S1((REAL)-EMX), P(sub)(LD(z + k), m))); sm = P(add)(sm, e); ST(p_ + k, e); }
        V i_ = S1(1 / N(hsum)(sm));
        for (int64_t k = 0; k < Kp; k += VL) {
            V p = P(mul)(LD(p_ + k), i_), D = P(div)(one, FM(s_, p, one)), f = P(sub)(LD(r + k), p), pd = P(mul)(p, D);
            ST(p_ + k, p); ST(D_ + k, D); ST(f_ + k, f); a = FM(pd, f, a); b = P(add)(b, pd);
        }
        V c = S1(s * N(hsum)(a) / N(hsum)(b));
        for (int64_t k = 0; k < Kp; k += VL) { V st = P(mul)(FM(LD(p_ + k), c, LD(f_ + k)), LD(D_ + k)); ST(f_ + k, st); big = P(max)(big, P(andnot)(sg, st)); }
        REAL g = s * N(hmax)(big); *ev += 1;
        if (__builtin_expect(g <= delta, 1)) { for (int64_t k = 0; k < Kp; k += VL) ST(r + k, P(sub)(LD(r + k), LD(f_ + k))); break; }
        V q = S1(g > 2 ? 2 / g : 1), qs = S1((g > 2 ? 2 / g : 1) * s);
        for (int64_t k = 0; k < Kp; k += VL) { V st = LD(f_ + k); ST(r + k, FN(q, st, LD(r + k))); ST(z + k, FM(qs, st, LD(z + k))); }
    }
    r[lab] -= 1; V q2 = P(setzero)(), q3 = q2;
    for (int64_t k = 0; k < Kp; k += VL) { V p = LD(r + k), t = P(mul)(p, p); q2 = P(add)(q2, t); q3 = FM(t, p, q3); }
    return curv(-r[lab], N(hsum)(q2), N(hsum)(q3));
}
/* squared length of a row in the metric of the groups */
INL REAL N(length)(const int32_t *c, const REAL *x, int64_t m, const uint8_t *grp, const REAL *mf, const int G) {
    if (!G) { REAL s = 0; _Pragma("omp simd reduction(+:s)") for (int64_t q = 0; q < m; q++) s += x[q] * x[q]; return mf[0] * s; }
    REAL a[4] = {0}; int64_t j = 0;
    for (; j + 4 <= m; j += 4) for (int q = 0; q < 4; q++) a[q] += mf[grp[c[j + q]]] * x[j + q] * x[j + q];
    for (; j < m; j++) a[0] += mf[grp[c[j]]] * x[j] * x[j];
    return (a[0] + a[1]) + (a[2] + a[3]);
}
/* the same at the first visit of a row, whose numbers v go to the working precision (x) */
INL REAL N(bring)(const double *restrict v, REAL *restrict x, const int32_t *c, int64_t m, const uint8_t *grp, const REAL *mf, const int G) {
    REAL a[4] = {0}; int64_t j = 0;
#ifdef SINGLE
    __m128 s = _mm_setzero_ps();
    for (; j + 4 <= m; j += 4) {
        const __m128 q = _mm256_cvtpd_ps(_mm256_loadu_pd(v + j)); _mm_storeu_ps(x + j, q);
        s = _mm_add_ps(s, _mm_mul_ps(q, G ? _mm_mul_ps(q, _mm_setr_ps(mf[grp[c[j]]], mf[grp[c[j + 1]]], mf[grp[c[j + 2]]], mf[grp[c[j + 3]]])) : q));
    }
    _mm_storeu_ps(a, s);
#endif
    for (; j < m; j++) { x[j] = v[j]; a[0] += (G ? mf[grp[c[j]]] : 1) * x[j] * x[j]; }
    return ((a[0] + a[1]) + (a[2] + a[3])) * (G ? 1 : mf[0]);
}
/* products of a row with the state, and the write; two classes: one vector of four numbers per column; G: groups (co: P, -P C, 0, 0 of each) */
INL N(v4) N(read2)(const N(v4) *S, const int32_t *ix, const REAL *x, int64_t m, const N(v4) *co, const uint8_t *grp, const int G) {
    N(v4) a = {0}, b = a, c = a, e = a; int64_t j = 0;
#define T1(o) (G ? x[j + o] * (S[ix[j + o]] * co[grp[ix[j + o]]]) : x[j + o] * S[ix[j + o]])
    for (; j + 4 <= m; j += 4) { a += T1(0); b += T1(1); c += T1(2); e += T1(3); }
    for (; j < m; j++) a += T1(0);
#undef T1
    return (a + b) + (c + e);
}
INL void N(write2)(N(v4) *S, const int32_t *ix, const REAL *x, int64_t m, const N(v4) *w, const uint8_t *grp, const int G) {
    for (int64_t j = 0; j < m; j++) S[ix[j]] += x[j] * w[G ? grp[ix[j]] : 0];
}
/* the write of the first pass: the fourth number of the state collects the sum of x_ic^2 */
INL void N(first2)(N(v4) *S, const int32_t *ix, const REAL *x, int64_t m, const N(v4) *w, const uint8_t *grp, const int G) {
    const N(v4) q = {0, 0, 0, 1}; for (int64_t j = 0; j < m; j++) S[ix[j]] += x[j] * (w[G ? grp[ix[j]] : 0] + x[j] * q);
}
/* K > 2: per column U (Kp), J (Kp), B (Kp). z = sum x (P U - P C J) with groups; without: the two sums, combined at the end */
#define KERNELS(name, VT, W, nv) \
INL void N(read##name)(const REAL *S, const int32_t *ix, const REAL *x, int64_t m, const REAL *pu, const REAL *pj, const uint8_t *grp, const int G, REAL *z) { \
    VT a[nv], b[nv]; for (int v = 0; v < nv; v++) a[v] = b[v] = (VT){0}; \
    for (int64_t j = 0; j < m; j++) { \
        const VT *s = (const VT *)(S + (int64_t)ix[j] * 3 * W * nv); const REAL xx = x[j]; \
        if (G) { const REAL p = xx * pu[grp[ix[j]]], q = xx * pj[grp[ix[j]]]; for (int v = 0; v < nv; v++) a[v] += p * s[v] + q * s[nv + v]; } \
        else for (int v = 0; v < nv; v++) { a[v] += xx * s[v]; b[v] += xx * s[nv + v]; } } \
    for (int v = 0; v < nv; v++) *(VT *)(z + v * W) = G ? a[v] : pu[0] * a[v] + pj[0] * b[v]; \
} \
INL void N(write##name)(REAL *S, const int32_t *ix, const REAL *x, int64_t m, const REAL *w, const uint8_t *grp, const int G) { \
    for (int64_t j = 0; j < m; j++) { VT *s = (VT *)(S + (int64_t)ix[j] * 3 * W * nv); const VT *u = (const VT *)(w + (G ? grp[ix[j]] * 3 * W * nv : 0)); const REAL xx = x[j]; \
        for (int v = 0; v < 3 * nv; v++) s[v] += xx * u[v]; } \
}
KERNELS(4, N(v4), 4, 1)
KERNELS(8, N(v8), 8, 1)
KERNELS(16, N(v8), 8, 2)
KERNELS(24, N(v8), 8, 3)
KERNELS(32, N(v8), 8, 4)
#undef KERNELS
static void N(readk)(int64_t Kp, const REAL *S, const int32_t *ix, const REAL *x, int64_t m, const REAL *pu, const REAL *pj, const uint8_t *grp, int G, REAL *z) {
#define CASE(k) case k: if (G) N(read##k)(S, ix, x, m, pu, pj, grp, 1, z); else N(read##k)(S, ix, x, m, pu, pj, grp, 0, z); break;
    switch (Kp) { CASE(4) CASE(8) CASE(16) CASE(24) CASE(32) default: abort(); }
#undef CASE
}
static void N(writek)(int64_t Kp, REAL *S, const int32_t *ix, const REAL *x, int64_t m, const REAL *w, const uint8_t *grp, int G) {
#define CASE(k) case k: if (G) N(write##k)(S, ix, x, m, w, grp, 1); else N(write##k)(S, ix, x, m, w, grp, 0); break;
    switch (Kp) { CASE(4) CASE(8) CASE(16) CASE(24) CASE(32) default: abort(); }
#undef CASE
}
#undef REFRESH
#undef OUTPUT
#undef METRIC
#undef STEP
#undef RENEW
/* all columns up to date: U = W, B = A, scalars back to their start */
#define REFRESH { \
    if (two) { N(v4) k0[GMAX], k1[GMAX], k2[GMAX], *u = (N(v4) *)S; \
        for (int g_ = 0; g_ < GMAX; g_++) { const double p = P_[g_]; k0[g_] = (N(v4)){p, 0, Q_ * E_[g_], 0}; k1[g_] = (N(v4)){-p * C_[g_], 0, -Q_ * F_[g_], 0}; k2[g_] = (N(v4)){0, 1, Q_, 1}; } \
        for (int64_t j = 0; j < d; j++) { const int g_ = grp[j]; const N(v4) v = u[j]; u[j] = v[0] * k0[g_] + v[1] * k1[g_] + v * k2[g_]; } } \
    else for (int64_t j = 0; j < d; j++) { \
        const int g_ = grp[j]; const REAL p = P_[g_], pc = P_[g_] * C_[g_], q = Q_, e = Q_ * E_[g_], f = Q_ * F_[g_]; REAL *restrict u = S + j * st, *restrict J = u + kb, *restrict b = J + kb; \
        for (int64_t q_ = 0; q_ < kb; q_++) { const REAL u0 = u[q_]; u[q_] = p * u0 - pc * J[q_]; b[q_] = q * b[q_] + (e * u0 - f * J[q_]); } } \
    for (int g_ = 0; g_ < GMAX; g_++) { P_[g_] = I_[g_] = 1; C_[g_] = E_[g_] = F_[g_] = 0; } Q_ = 1; ops += 7.0 * Ke * d; }
#define OUTPUT { for (int64_t q = 0; q < Ke; q++) for (int64_t j = 0; j < d; j++) { A->Aout[q * d + j] = S[j * st + 2 * kb + q]; A->Wout[q * d + j] = S[j * st + q]; } }
/* The scales of the columns: M_c = (s_c + ridge lam)^-p, s_c = mean of x_ic^2 over the rows read (with `prior` virtual rows of the mean kind as long as rows are missing), p = met, or when met < 0 the p in {0, 1/4, 1/2, 3/4, 1} with the
   smallest product (sum M_c s_c) (sum |a_c|^2 / M_c), a = kb numbers per column of S; then rounded to a power of two, or to a power of a larger number when GMAX groups do not suffice. Columns without entry so far: first group.
   sum: the sums of x_ic^2, one number in `by`. Z: working room, and the result: group g and scale m of each column, scale M of each group. Returns sum M_c s_c, new / old: the factor of the squared lengths of the rows. */
typedef struct { REAL *s, *m; float *a; uint8_t *g; double M[GMAX], sum, power; int64_t groups; } N(scale_t);
static __attribute__((noinline)) double N(scales)(N(scale_t) *restrict Z, const args_t *A, const REAL *restrict sum, int64_t by, const REAL *restrict S, int64_t st, int64_t kb, int64_t rows, double met) {
    enum { BL = 1024 }; const int64_t n = A->n, d = A->d; double all = 0, old = 0, new = 0, pr[5][2] = {{0}}; float lo = 1e38f, hi = 0; int best = 4;
    for (int64_t j0 = 0; j0 < d; j0 += BL) {
        const int64_t m = d - j0 < BL ? d - j0 : BL; const REAL *restrict q = sum + j0 * by, *restrict w = S + j0 * st; REAL *restrict s = Z->s + j0, *restrict M = Z->m + j0, x = 0, y = 0; float *restrict a = Z->a + j0;
        if (by == 4 && kb == 1) _Pragma("omp simd") for (int64_t j = 0; j < m; j++) { s[j] = q[4 * j]; a[j] = w[4 * j] * w[4 * j]; }
        else { memcpy(s, q, sizeof(REAL) * m); if (met < 0) for (int64_t j = 0; j < m; j++) { REAL v = 0; _Pragma("omp simd reduction(+:v)") for (int64_t k = 0; k < kb; k++) v += w[j * st + k] * w[j * st + k]; a[j] = v; } }
        _Pragma("omp simd reduction(+:x,y)") for (int64_t j = 0; j < m; j++) { x += s[j]; y += s[j] * M[j]; }
        all += x; old += y;
    }
    const float add = rows < n ? A->prior * all / d / rows : 0, iR = 1 / (rows + (rows < n ? A->prior : 0)), rl = A->ridge * A->lam;
    if (met < 0) {
        for (int64_t j0 = 0; j0 < d; j0 += BL) {
            const int64_t m = d - j0 < BL ? d - j0 : BL; const REAL *restrict s = Z->s + j0; const float *restrict a = Z->a + j0; float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
            _Pragma("omp simd reduction(+:s0,s1,s2,s3,s4,a0,a1,a2,a3,a4)") for (int64_t j = 0; j < m; j++) {      /* t^(1/4), t^(1/2), t^(3/4) and 1 / t give the five metrics and their inverses */
                const float q = ((float)s[j] + add) * iR, t = q + rl, h = sqrtf(t), r = sqrtf(h), g = h * r, p = q / t, b = a[j];
                s0 += q; s1 += p * g; s2 += p * h; s3 += p * r; s4 += p; a0 += b; a1 += b * r; a2 += b * h; a3 += b * g; a4 += b * t;
            }
            const float u[5][2] = {{s0, a0}, {s1, a1}, {s2, a2}, {s3, a3}, {s4, a4}}; for (int k = 0; k < 5; k++) for (int l = 0; l < 2; l++) pr[k][l] += u[k][l];
        }
        for (int k = 3; k >= 0; k--) if (pr[k][0] * pr[k][1] < pr[best][0] * pr[best][1]) best = k;
    } else best = (int)(4 * met + 0.5);
    { const REAL *restrict s = Z->s; float *restrict a = Z->a; const float c0 = best == 0, c1 = best == 1, c2 = best == 2, c3 = best == 3, c4 = best == 4;
      _Pragma("omp simd reduction(min:lo) reduction(max:hi)") for (int64_t j = 0; j < d; j++) {
          const float q = ((float)s[j] + add) * iR, t = q + rl, h = sqrtf(t), r = sqrtf(h), v = (c0 * t + c1 * (h * r) + c2 * h + c3 * r + c4) / t, x = q > 0 ? v : 0, y = q > 0 ? v : 1e38f; a[j] = x; lo = y < lo ? y : lo; hi = x > hi ? x : hi; } }
    const float e0 = floorf(log2f(lo) + 0.5f), wide = log2f(hi) - e0, unit = wide > GMAX - 0.6f ? 0.125f * ceilf(8 * wide / (GMAX - 1)) : 1, f0 = exp2f(0.5f - e0); int32_t top = 0; for (int k = 0; k < GMAX; k++) Z->M[k] = pow(2, (double)e0 + k * (double)unit);
    if (unit != 1) for (int64_t j = 0; j < d; j++) { int32_t e = Z->a[j] > 0 ? (int)floorf((log2f(Z->a[j]) - e0) / unit + 0.5f) : 0; e = e < 0 ? 0 : e < GMAX ? e : GMAX - 1; Z->g[j] = e; Z->m[j] = Z->M[e]; top = e > top ? e : top; }
    else { const float *restrict a = Z->a; uint8_t *restrict g = Z->g; REAL *restrict M = Z->m; const int32_t up = (int32_t)e0 + 127;      /* the exponents alone */
        _Pragma("omp simd reduction(max:top)") for (int64_t j = 0; j < d; j++) { union { float f; int32_t i; } b, c; b.f = a[j] * f0; int32_t e = (b.i >> 23) - 127; e = e < 0 ? 0 : e; c.i = (e + up) << 23; g[j] = e; M[j] = c.f; top = e > top ? e : top; } }
    for (int64_t j0 = 0; j0 < d; j0 += BL) { const int64_t m = d - j0 < BL ? d - j0 : BL; const REAL *restrict s = Z->s + j0, *restrict M = Z->m + j0; REAL y = 0; _Pragma("omp simd reduction(+:y)") for (int64_t j = 0; j < m; j++) y += s[j] * M[j]; new += y; }
    Z->groups = top + 1; Z->sum = new; Z->power = best * 0.25; return old > 0 ? new / old : 1;
}
/* the scales from the rows read so far (rows of them), taken over by the loops */
#define METRIC(sum, by, rows, off, met) { const double q_ = N(scales)(&Z, A, sum, by, S + (off), st, kb, rows, met); ratio = q_; for (int q = 0; q < GMAX; q++) { mg[q] = Z.M[q]; mf[q] = mg[q]; } G = Z.groups; top = G - 1; hm = 1 / mg[0]; A->power = Z.power; ops += 20.0 * d; }
/* a new metric after `rows` rows; the sums of the first pass and the L_i (stored divided by unit_) go to the new lengths */
#define RENEW(rows) { METRIC(two ? S + 3 : sq, two ? 4 : 1, rows, (rows) < n ? 0 : 2 * kb, A->met) S2 *= ratio; curv_ *= ratio; unit_ *= ratio; far = 0; }
/* what a step of the drift does to the scalars, for the present step g and the present metric */
#define STEP { for (int q = 0; q < GMAX; q++) { gm_.a[q] = g * mg[q]; up_.a[q] = 1 + gm_.a[q] * lam; dn_.a[q] = 1 / up_.a[q]; } }
/* one row equation (for the tests): margins v, step s, start r; delta < 0: the safe solver */
double N(row)(int64_t K, const double *v, double s, int lab, double *r, double delta) {
    if (delta < 0) return solve(K, v, s, lab, r);
    double ev = 0; if (K == 1) { REAL q = r[0]; const double h = N(prox2)(v[0] - s * r[0], s, lab, &q, delta, &ev); r[0] = q; return h; }
    REAL z[40] __attribute__((aligned(64))), q[40] = {0}; for (int64_t k = 0; k < 40; k++) z[k] = k < K ? v[k] - s * r[k] : (REAL)-1e30;
    for (int64_t k = 0; k < K; k++) q[k] = r[k];
    const double h = N(proxk)(K, z, s, lab, q, (K + 7) & ~7L, delta, &ev); for (int64_t k = 0; k < K; k++) r[k] = q[k]; return h;
}
void N(run)(args_t *A) {
    double t0 = now(), hold = 0, ev = 0;
    const int64_t n = A->n, d = A->d, K = A->K, two = K == 2, Ke = two ? 1 : K, Kp = K <= 4 ? 4 : (K + 7) & ~7L, Kt = two ? 1 : (K + 7) & ~7L, st = two ? 4 : 3 * Kp, kb = two ? 1 : Kp, nnz = A->ptr[n];
    if (Kp > 32) abort();
    const int wide = d * st * sizeof(REAL) > WIDE;
    if (A->met < 0 && nnz > A->full * d * n) A->met = 1;             /* full rows: the scale of the dense rules */
    const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
    int64_t G = 1, top = 0, room = n, m = n, T = 0, t = 0, k = 0; double nz = 0, hm = 1, L1 = 0, c1 = 1, ratio = 1;
    REAL *S = zal(sizeof(REAL) * d * st), *x_ = A->work ? (REAL *)A->work : al(sizeof(REAL) * nnz), *tab = zal(sizeof(REAL) * n * Kt), *n2 = al(sizeof(REAL) * n), *sq = zal(sizeof(REAL) * d);
    REAL *L = al(sizeof(REAL) * n), *acc = al(sizeof(REAL) * n), *vis = al(sizeof(REAL) * n), mf[GMAX]; uint8_t *grp = zal(d); int32_t *o = al(4 * n); N(scale_t) Z = {al(sizeof(REAL) * d), zal(sizeof(REAL) * d), al(4 * d), grp};
    union { vg v; double a[GMAX]; } p_, c_, e_, f_, m_, u_, b_, i_, gm_, up_, dn_; double *P_ = p_.a, *C_ = c_.a, *E_ = e_.a, *F_ = f_.a, *mg = m_.a, *I_ = i_.a, Q_ = 1; for (int g = 0; g < GMAX; g++) { P_[g] = I_[g] = mg[g] = mf[g] = 1; C_[g] = E_[g] = F_[g] = 0; }
    N(v4) co[GMAX], w2[GMAX]; REAL pu[GMAX], pj[GMAX], wk[GMAX * 96] __attribute__((aligned(64))), z[40] __attribute__((aligned(64))) = {0}; memset(wk, 0, sizeof wk);
    const REAL delta = A->delta < 0 ? 0 : A->delta; const int exact = A->delta < 0;
    const double lam = A->lam, h0 = two ? 0.5 : 1.0 / K, wa = 1 / (A->avg * n); double eta = 0, far = 0, S2 = 0, curv_ = 0, unit_ = 1, ops = 0;
    rs = (uint64_t)A->seed * 0x9e3779b97f4a7c15ull + 0x1234567;
    for (int64_t i = 0; i < n; i++) { o[i] = i; vis[i] = 1; }
#define LIMIT(Lb) (A->acc / sqrt(n * lam * (Lb) / hm))             /* the accelerated step */
    while (k < A->ngrid && t < A->maxrows && T < A->maxpass) {      /* a pass: m visits */
        T++;
        if (T > 1) {
            double s = 0;
            if (T == 2) {                           /* the metric of the later passes: all the rows have been read */
                REFRESH
                if (A->met != 0) {
                    RENEW(n) for (int64_t i = 0; i < n; i++) { L[i] *= unit_; n2[i] = -1; }      /* lengths: again at the next visit of each row */
                }
                c1 = eta * L1 / n / A->slope; if (c1 > 1 || A->kappa == 0) c1 = 1;
                for (int64_t i = 0; i < n; i++) acc[i] = (wy() >> 40) * 0x1p-24f;
            }
            for (int64_t i = 0; i < n; i++) s += L[i];
            s /= n; eta = A->slope * (c1 + T - 1) / s; if (eta > LIMIT(s)) eta = LIMIT(s); const REAL a = 0.5 / T, b = a * a, f = 1 / s, lo = A->fl, hi = A->vmax; m = 0;
            int64_t tot = 0;
            for (int64_t i = 0; i < n; i++) { REAL v = a + (REAL)sqrt(b + f * L[i]); v = !(v > lo) ? lo : v > hi ? hi : v; vis[i] = v; tot += (int32_t)(acc[i] + v); }
            if (tot > room) { free(o); room = tot + tot / 2; o = al(4 * room); }
            if (A->ord) {                           /* evenly spaced: visit j = 1 ... c of row i at the time (j - acc + jit (U - 1/2)) / vis of the pass [0, 1], reflected at its ends; sorted into buckets of eight visits */
                const int64_t nb = tot / 8 + 1; int32_t *at = zal(4 * (nb + 2)), *bk = al(4 * tot + 4), *who = al(4 * tot + 4); const float jt = A->jit, f_ = nb;
                for (int64_t i = 0; i < n; i++) {
                    const REAL a_ = acc[i], q = a_ + vis[i]; const int32_t c = (int32_t)q; const float iv = 1 / vis[i]; acc[i] = q - c;
                    for (int32_t j = 1; j <= c; j++) { float u = fabsf((j - (float)a_ + jt * ((wy() >> 40) * 0x1p-24f - 0.5f)) * iv); u = u > 1 ? 2 - u : u; int32_t b_ = (int32_t)(u * f_); b_ = b_ < 0 ? 0 : b_ < nb ? b_ : nb - 1; bk[m] = b_; who[m++] = i; at[b_ + 2]++; }
                }
                for (int64_t b_ = 2; b_ < nb + 2; b_++) at[b_] += at[b_ - 1];
                for (int64_t l = 0; l < m; l++) o[at[bk[l] + 1]++] = who[l];
                free(at); free(bk); free(who);
            } else for (int64_t i = 0; i < n; i++) { REAL q = acc[i] + vis[i]; int32_t c = (int32_t)q; acc[i] = q - c; for (; c > 0; c--) o[m++] = i; }
        }
        if (T == 1 || !A->ord) shuffle(o, m);
         if (A->mlog) A->mlog[T - 1] = m; const double dens = (double)n / m; double g = eta * dens;
        STEP int64_t next = 0, cols = d * n / nnz, due = cols > 2 * A->ms ? cols : 2 * A->ms;
        if (T == 1) {                               /* first scales: ms rows read in advance (charged by the caller) */
            const int64_t ms = A->ms < n ? A->ms : n; for (int64_t r = 0; r < ms; r++) for (int64_t p = A->ptr[o[r]]; p < A->ptr[o[r] + 1]; p++) { const REAL v = A->val[p]; sq[A->ind[p]] += v * v; }
            METRIC(sq, 1, ms, 0, A->met < 0 ? 1 : A->met)
            const double x2 = h0 * Z.sum / ms; eta = x2 > 0 ? A->first / x2 : 0; if (x2 > 0 && eta > LIMIT(x2)) eta = LIMIT(x2); g = eta; STEP memset(sq, 0, sizeof(REAL) * d); next = A->cap * n > 1 ? (int64_t)(A->cap * n) : 1; if (next > A->least) next = A->least; if (next < cols) next = cols; if (next > n) next = n;
        }
        for (int64_t pos = 0; pos < m; pos++) {
            const int64_t i = o[pos], a0 = A->ptr[i], len = A->ptr[i + 1] - a0; const int32_t *ix = A->ind + a0; const REAL *x = x_ + a0; REAL *ro = tab + i * Kt;
            if (pos + AHEAD < m) {                      /* the row of a coming visit: its columns, its numbers, its residual */
                const int64_t r = o[pos + AHEAD], q = A->ptr[r], e = q + MOST < A->ptr[r + 1] ? q + MOST : A->ptr[r + 1]; __builtin_prefetch(tab + r * Kt);
                for (int64_t p = q; p < e; p += 16) __builtin_prefetch(A->ind + p);
                if (T == 1 && !A->work) for (int64_t p = q; p < e; p += 8) __builtin_prefetch(A->val + p); else for (int64_t p = q; p < e; p += 64 / sizeof(REAL)) __builtin_prefetch(x_ + p);
            }
            if (wide && pos + 1 < m) { const int64_t r = o[pos + 1]; for (int64_t p = A->ptr[r]; p < A->ptr[r + 1]; p++) for (int64_t l = 0; l < st; l += 64 / sizeof(REAL)) __builtin_prefetch(S + A->ind[p] * st + l); }      /* state larger than the second cache: the columns of the next row */
            if (T == 1 && !A->work) { n2[i] = N(bring)(A->val + a0, x_ + a0, ix, len, grp, mf, G > 1); ops += 2 * len; }
            else if (T == 1 || n2[i] < 0) { n2[i] = N(length)(ix, x, len, grp, mf, G > 1); ops += 2 * len; }
            const double y_ = eta * L[i] / vis[i], own = (T == 1 || A->fit == 0 ? 1 : A->fit == 4 ? (y_ > 2 * CUT ? 1 - CUT / y_ : 0.5) : (3 + y_) / (6 + y_)) * (eta / vis[i]), s = own * n2[i], fd = T > 1; REAL h; double low = 1;      /* fd: the stored gradients J are left out of the drift in the first pass */
            if (__builtin_expect(A->olog != NULL, 0)) { A->olog[t] = i; A->elog[2 * t] = own; A->elog[2 * t + 1] = g; }
            if (G == 1) { C_[0] += gm_.a[0] * fd * I_[0]; I_[0] *= up_.a[0]; P_[0] *= dn_.a[0]; low = P_[0]; }
            else { c_.v += fd * gm_.v * i_.v; i_.v *= up_.v; p_.v *= dn_.v; low = P_[top]; }
            t++; double qa = 3.0 / (t + 3.0); if (qa < wa) qa = wa < 1 ? wa : 1 - 1e-12; const double Q0 = Q_; Q_ = Q0 * (1 - qa);
            if (two) {
                double z0; if (G > 1) { for (int64_t q = 0; q < G; q++) co[q] = (N(v4)){P_[q], -P_[q] * C_[q], 0, 0}; N(v4) r = N(read2)((N(v4) *)S, ix, x, len, co, grp, 1); z0 = r[0] + r[1]; }
                else { N(v4) r = N(read2)((N(v4) *)S, ix, x, len, co, grp, 0); z0 = P_[0] * (r[0] - C_[0] * r[1]); }
                const REAL old = ro[0];
                if (exact) { double v = z0 + s * old, r = old; h = solve(1, &v, s, A->y[i], &r); ro[0] = r; ev += 1; } else h = N(prox2)(z0, s, A->y[i], ro, delta, &ev);
                const double e = (double)ro[0] - old, f = own * e, hh = e / n;
                if (G == 1) { const double u = C_[0] * hh - f * mg[0] * I_[0]; w2[0] = (N(v4)){u, hh, F_[0] * hh - E_[0] * u, 0}; }
                else { u_.v = c_.v * hh - f * m_.v * i_.v; b_.v = f_.v * hh - e_.v * u_.v; for (int q = 0; q < G; q++) w2[q] = (N(v4)){u_.a[q], hh, b_.a[q], 0}; }
                if (T == 1) { if (G > 1) N(first2)((N(v4) *)S, ix, x, len, w2, grp, 1); else N(first2)((N(v4) *)S, ix, x, len, w2, grp, 0); }
                else if (G > 1) N(write2)((N(v4) *)S, ix, x, len, w2, grp, 1); else N(write2)((N(v4) *)S, ix, x, len, w2, grp, 0);
            } else {
                REAL old[40]; for (int64_t q = 0; q < G; q++) { pu[q] = P_[q]; pj[q] = -P_[q] * C_[q]; }
                N(readk)(Kp, S, ix, x, len, pu, pj, grp, G > 1, z);
                memcpy(old, ro, sizeof(REAL) * Kt);
                if (exact) { double v[K], r[K]; for (int64_t q = 0; q < K; q++) { r[q] = ro[q]; v[q] = z[q] + s * r[q]; } h = solve(K, v, s, A->y[i], r); for (int64_t q = 0; q < K; q++) ro[q] = r[q]; ev += 1; }
                else { for (int64_t q = K; q < Kt; q++) z[q] = (REAL)-1e30; h = N(proxk)(K, z, s, A->y[i], ro, Kt, delta, &ev); for (int64_t q = K; q < Kt; q++) ro[q] = 0; }
                for (int64_t g_ = 0; g_ < G; g_++) {
                    const double c1 = C_[g_] / n - own * mg[g_] * I_[g_]; const REAL hn = 1.0 / n, cu = c1, cb = F_[g_] / n - E_[g_] * c1; REAL *w = wk + g_ * 3 * Kp;
                    for (int64_t q = 0; q < K; q++) { const REAL e = ro[q] - old[q]; w[q] = cu * e; w[Kp + q] = hn * e; w[2 * Kp + q] = cb * e; }
                }
                N(writek)(Kp, S, ix, x, len, wk, grp, G > 1); if (T == 1) for (int64_t j = 0; j < len; j++) sq[ix[j]] += x[j] * x[j];
            }
            if (G == 1) { const double e = qa * P_[0] / Q_; E_[0] += e; F_[0] += e * C_[0]; } else { const vg e = (qa / Q_) * p_.v; e_.v += e; f_.v += e * c_.v; }
            { const REAL l_ = h * n2[i], k_ = T > 1 ? (REAL)A->mem * L[i] : 0; L[i] = l_ > k_ ? l_ : k_; } nz += len; ops += 5.0 * Ke * len;
            const int stop = t >= A->maxrows, check = t >= A->grid[k] || stop;
            if (T == 1) { double r2 = 0; for (int64_t q = 0; q < Ke; q++) r2 += (double)ro[q] * ro[q]; S2 += r2 * n2[i]; curv_ += L[i]; L[i] /= unit_; if (pos + 1 == m) L1 = curv_; }
            const int end1 = T == 1 && t >= next;   /* first pass: end of a chunk, the step is set again */
            if (__builtin_expect(low < A->pmin || Q_ < A->pmin || check || end1, 0)) {
                const int renew = end1 && A->met != 0 && t >= due && t < n; if (low < A->pmin || Q_ < A->pmin || check || renew) REFRESH      /* the end of a chunk alone needs only the length of W, below */
                if (check) {
                    const double s0 = now(); int end = stop; A->out[5 * k] = t; A->out[5 * k + 1] = s0 - t0 - hold; A->out[5 * k + 3] = nz; A->out[5 * k + 4] = ev;      /* the point is ready */
                    if (A->tell) { OUTPUT; A->mults = ops + 22.0 * Ke * ev; if (A->tell(t, A->out[5 * k + 1])) end = 1; }          /* a checkpoint: Aout is ready */
                    if (A->eval) { OUTPUT; double F = objective(A, A->Aout); A->out[5 * k + 2] = F; if (F <= A->fstop || !(F < 1e300)) end = 1; }
                    while (k < A->ngrid && t >= A->grid[k]) k++;
                    hold += now() - s0; if (end || k >= A->ngrid) { if (end) A->maxrows = t; goto done; }
                }
                if (end1) {
                    if (renew) { due = 2 * t; RENEW(t) }          /* the scales again; the sums S2 and curv_ go to the new units */
                    /* |W| in the metric P^-1: in the first pass W = P_ U, column by column */
                    double im[GMAX], w4[4] = {0}, w = 0; for (int q = 0; q < GMAX; q++) im[q] = P_[q] * P_[q] / mf[q];
                    if (two) { int64_t j = 0; for (; j + 4 <= d; j += 4) for (int l = 0; l < 4; l++) { const double q = S[4 * (j + l)]; w4[l] += q * q * im[grp[j + l]]; } for (; j < d; j++) w += (double)S[4 * j] * S[4 * j] * im[grp[j]]; w += (w4[0] + w4[1]) + (w4[2] + w4[3]); }
                    else for (int64_t j = 0; j < d; j++) { REAL q = 0; _Pragma("omp simd reduction(+:q)") for (int64_t r = 0; r < kb; r++) q += S[j * st + r] * S[j * st + r]; w += q * im[grp[j]]; }
                    ops += 2.0 * Ke * d;
                    w = sqrt(w); if (w > far) far = w;
                    const double li = LIMIT(curv_ / t); if (A->kappa == 0) eta = A->slope * t / curv_; else eta = far > 0 ? A->kappa * far / sqrt(S2) : curv_ > 0 ? A->first * t / curv_ : 0;
                    if (eta > li) eta = li; g = eta; STEP
                    const int64_t top_ = A->cap * n > 1 ? (int64_t)(A->cap * n) : 1; int64_t part = A->part * t; if (part < A->least) part = A->least; if (part > top_) part = top_; if (part < cols) part = cols; next = t + part < n ? t + part : n;
                }
            }
        }
    }
done:
    REFRESH OUTPUT A->mults = ops + 22.0 * Ke * ev;
    free(S); if (!A->work) free(x_); free(tab); free(grp); free(sq); free(Z.s); free(Z.m); free(Z.a); free(n2); free(L); free(acc); free(vis); free(o); _mm_setcsr(csr); A->ngrid = k;
}
#endif
