/* The row method for MORE THAN TWO classes, final definition of 25 December: rules R2 (RULES_R2.md) with coh = 1, mem = 0.1, plain = 1, groups of eight rows at the same point, own step max(eta_i / 2, eta_i - 0.6 / L_i),
   evenly spaced visits, drift once per 16 visits and average once per 32. Reference code: psa_r6.{c,py} with ord = 8, cut = 0.6, B = 16, grp = 8, every = 2. Dense data, one core, AVX2 + FMA. Single precision inside; compiled with -DDOUBLE the same source gives the double precision build (checks).
   Python side, with every constant and knob: psa_kn_final.py.

   WHAT IS KEPT. Columns multiplied by D = sqrt(M) (the metric), as in the reference; ld = d rounded up to 8, Kp = K rounded up to 8.
     WJ   K x 2 x ld: W_k (the iterate) next to J_k = (1/n) sum_i r_ik x_i (mean of the last gradient of every row), so that one kernel moves both;    A   K x ld, the average (the point returned);
     tab  (n + 1) x Kp: the last residual p - e_y of every row (row n: dummy);    R: record of a row: |x|_P^2, x . u, L = h |x|_P^2 of the last visit, 1 / (visits of the pass), label, stretch;
     Xs   n x ld: the rows in the precision of the build, in the order of the first pass (a row is named by its place in it), times D of the moment of their visit; the first visit after the first pass
          multiplies the row by D_final / D (no other look at the rows).
     Short rows (ld <= 48, Kp <= 16, mode 0; knob o3) are PACKED: a row, its line of tab and its record side by side, so that a visit reads one place of the memory; they are all rescaled together at the end of the first pass.
   ONE BLOCK of B visits (default 16): drift and ridge once (every second time the average too), in one sweep over W, J and A, then its rows by groups of 8. P = I - a u u' : a row step is W_k -= g_i e_k (x_i - a (u . x_i) u); the part
     along u is kept as one number per class, c_k, and added to W at the next sweep: margins = W_k . x_i + c_k (u . x_i). In the first pass J is not moved by the rows: its change is read off the change of W at the next sweep (jt = 1).
   THE EIGHT ROWS OF A GROUP (argument mode):
     0  (default) at the same point, with the damping factor beta measured: S0 = |sum of the steps|_P^2 = |change of W|^2 - a sum_k (sum_r f_rk u . x_r)^2, taken inside the kernel of the steps from the new and the old W (one subtraction
        and one product per number and per group), S1 = sum |step|_P^2; beta <- (beta + S0 / S1) / 2 after each chunk, as in the reference; the groups of a block one after the other;
     (modes 1 to 3 are not in the final definition; they are kept for the comparison)
     1  one after the other, exactly (rule 2 of R2), solved together: the row r moves the scores of a later row s of the group by - g_r (x_r P x_s) e_r, with the 28 products x_r P x_s of the group (function gram8);
        the triangular system is solved by Newton steps on the eight rows at once, each followed by one sweep of the coupling (more when the rows are strongly coupled);
     2  the same rule, one equation at a time (margins at the start of the group, corrected by the same products);     3  the same rule, one row at a time (margins, equation, update).
   TWO GROUPS IN FLIGHT: the rows of the next group are gathered between the row equations and the steps of the present one, so that their loads overlap with its arithmetic.
   KERNELS of short rows and few classes: products and steps with two or four chains of sums (the next group waits for W, so the latency counts), sweeps and coefficients four classes at a time, the weight of the average in closed
     form. A run that ends at the end of a pass does not prepare the next one (order of the visits, scales).
   CHUNKS (n / 20 visits) end with the update of beta; after the first pass the sweep goes through their ends when no checkpoint is there (the iterates do not change).
   WHAT DIFFERS FROM THE REFERENCE: the random numbers (a generator in C, same laws; exact = 1: those of the reference), the order of the visits inside one small part of a pass (function plan; exact = 1: an exact sort),
   the tolerance of the row equation (tol), rounding. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define INL static inline __attribute__((always_inline))
#define CH 8
#ifdef DOUBLE
typedef double REAL;
typedef int64_t INT;
#define V __m256d
#define VL 4
#define P(op) _mm256_##op##_pd
#define EMX 700.0
#define TINY 1e-300
#define TRMIN 1e-12
#else
typedef float REAL;
typedef int32_t INT;
#define V __m256
#define VL 8
#define P(op) _mm256_##op##_ps
#define SINGLE
#define EMX 86.0
#define TINY 1e-30
#define TRMIN 1e-5
#endif
#define NV (CH / VL)
#define FV for (int i = 0; i < NV; i++)
#define S1 P(set1)
#define LD P(loadu)
#define ST P(storeu)
#define FM P(fmadd)
#define FN P(fnmadd)
#define Z0 P(setzero)()
#define AL32 __attribute__((aligned(32)))
#include "grit.h"
#ifdef PROF
#include <x86intrin.h>
static double prof[16]; static uint64_t pt;
#define TS(i) { const uint64_t t_ = __rdtsc(); prof[i] += (double)(t_ - pt); pt = t_; }
void prof_get(double *out) { for (int i = 0; i < 16; i++) { out[i] = prof[i]; prof[i] = 0; } }
#else
#define TS(i)
#endif
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs;
INL uint64_t wy(void) { rs += 0xa0761d6478bd642full; __uint128_t p = (__uint128_t)rs * (rs ^ 0xe7037ed1a0b428dbull); return (uint64_t)(p >> 64) ^ (uint64_t)p; }
/* uniform random order (Fisher-Yates, two swaps per random number) */
static void shuffle(int32_t *p, int64_t n) {
    for (int64_t i = n - 1; i > 0; i -= 2) {
        uint64_t r = wy(); uint32_t j = ((r & 0xffffffffu) * (uint64_t)(i + 1)) >> 32; int32_t s = p[i]; p[i] = p[j]; p[j] = s;
        if (i > 1) { j = ((r >> 32) * (uint64_t)i) >> 32; s = p[i - 1]; p[i - 1] = p[j]; p[j] = s; }
    }
}
/* The scalar solver of the reference (K > 2), in double: q with q = p(v - s q) - e_lab; q on input: start. Twelve rounds of Newton with halved steps on log sum exp(v - s q) + s |q|^2 / 2 + s q_lab; if they
   do not end, `level`: the same equation by its one unknown l = log sum exp of the new scores, p_k = omega(c_k - l + log s) / s with c = v + s e_lab and sum p = 1 (convex and decreasing in l: Newton from the
   left goes up to the solution without any test). omega(y): w with w + log w = y. wk: work array of 4 K numbers. */
static double omega(double y) {
    if (y < -40) return exp(y);
    double w = y > 1.5 ? y - log(y) : y > -2 ? log1p(exp(y)) * (y > 0 ? 0.75 : 0.85) + 1e-3 : exp(y) * (1 - exp(y) * 0.8);
    for (int it = 0; it < 8; it++) { const double r = y - w - log(w), a = 1 + w, s = r / a; w *= 1 + s * (1 + s * 0.5 / a); if (fabs(s) < 1e-9) break; if (!(w > 0)) w = 1e-3; }
    return w;
}
static void level(int64_t K, const double *v, double s, int lab, double *q) {
    double top = -1e300, ls = log(s); for (int64_t k = 0; k < K; k++) { const double c = v[k] + (k == lab ? s : 0); if (c > top) top = c; }
    double l = -s, S = 0;
    for (int it = 0; it < 200; it++) {
        double g = 0; S = 0;
        for (int64_t k = 0; k < K; k++) { const double w = omega((v[k] - top) + (k == lab ? s : 0) - l + ls); q[k] = w / s; S += q[k]; g += w / (1 + w) / s; }
        const double e = (S - 1) / g; l += e; if (fabs(e) <= 4e-16 * (fabs(l) + 1) || S - 1 <= 1e-15) break;
    }
    for (int64_t k = 0; k < K; k++) q[k] = q[k] / S - (k == lab);
}
static __attribute__((noinline)) void solve1(int64_t K, const double *v, double s, int lab, double *q, double *wk) {
    double *p = wk, *z = p + K, *st = z + K, *rr = st + K, old = 1e300, step = 1, e = 1;
    for (int64_t k = 0; k < K; k++) st[k] = 0;
    for (int it = 0; it < 12; it++) {
        double mx = -1e300, sm = 0, q2 = 0;
        for (int64_t k = 0; k < K; k++) { rr[k] = q[k] - step * st[k]; z[k] = v[k] - s * rr[k]; if (z[k] > mx) mx = z[k]; q2 += rr[k] * rr[k]; }
        for (int64_t k = 0; k < K; k++) { p[k] = exp(z[k] - mx); sm += p[k]; }
        const double phi = mx + log(sm) - z[lab] + 0.5 * s * q2;
        if (e > 1e-12 && phi > old + 1e-13 * fabs(old) && step > 1e-6) { step *= 0.5; continue; }
        old = phi; step = 1; double a = 0, b = 0; e = 0;
        for (int64_t k = 0; k < K; k++) { q[k] = rr[k]; p[k] /= sm; st[k] = q[k] - p[k]; }
        st[lab] += 1;
        for (int64_t k = 0; k < K; k++) { const double D = p[k] / (1 + s * p[k]); a += D * st[k]; b += D; }
        for (int64_t k = 0; k < K; k++) { st[k] = (st[k] + p[k] * s * a / b) / (1 + s * p[k]); e += st[k] * st[k]; }
        if (e < 1e-28) break;
    }
    if (!(e < 1e-28) && s > 0) level(K, v, s, lab, q);
}
/* exp(x), |x| <= EMX: x = k log 2 + r, polynomial on |r| <= log(2)/2 */
#ifdef SINGLE
INL V vexp(V x) {                                             /* relative error 2e-7 for -86 <= x <= 86; the integer k + 127 is in the low bits of t */
    const V big = S1(12583039.0f), t = FM(x, S1(1.44269504f), big), k = P(sub)(t, big), r = FN(k, S1(0.69314718056f), x);
    const V r2 = P(mul)(r, r), p = FM(FM(FM(S1(0.008312501013278961f), r, S1(0.041890330612659454f)), r2, FM(S1(0.16667115688323975f), r, S1(0.499992311000824f))), r2, FM(S1(1.0f), r, S1(1.0f)));
    return P(mul)(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(t), 23)));
}
INL REAL hsum(V a) { __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); s = _mm_add_ps(s, _mm_movehl_ps(s, s)); return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1))); }
typedef __m128 H4;
#define HP(op) _mm_##op##_ps
INL H4 hsum4x(V a, V b, V c, V e) { V s = P(hadd)(P(hadd)(a, b), P(hadd)(c, e)); return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)); }      /* sums of the lanes of four vectors */
INL void hsum4(V a, V b, V c, V e, REAL *z) { _mm_storeu_ps(z, hsum4x(a, b, c, e)); }
INL void put8(REAL *z, H4 a, H4 b) { ST(z, _mm256_insertf128_ps(_mm256_castps128_ps256(a), b, 1)); }
#else
INL V vexp(V x) {
    V k = P(round)(P(mul)(x, S1(1.4426950408889634)), 8);
    V r = FN(k, S1(1.90821492927058770002e-10), FN(k, S1(6.93147180369123816490e-01), x)), p = S1(2.748836060143443767e-07);
    static const double c[10] = {1.0, 1.0000000000000064459e+00, 4.9999999999997282323e-01, 1.6666666666557655194e-01, 4.1666666668428505783e-02,
        8.3333333846953608875e-03, 1.3888888498665703827e-03, 1.9841171347339172349e-04, 2.4801918036670990732e-05, 2.7639783565121895811e-06};
    for (int i = 9; i >= 0; i--) p = FM(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(P(add)(k, S1(6755399441055744.0))), _mm256_set1_epi64x(1023)), 52);
    return P(mul)(p, _mm256_castsi256_pd(e));
}
INL REAL hsum(V a) { __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s))); }
typedef __m256d H4;
#define HP(op) _mm256_##op##_pd
INL H4 hsum4x(V a, V b, V c, V e) { V s = P(hadd)(a, b), t = P(hadd)(c, e); return P(add)(_mm256_permute2f128_pd(s, t, 0x20), _mm256_permute2f128_pd(s, t, 0x31)); }
INL void hsum4(V a, V b, V c, V e, REAL *z) { ST(z, hsum4x(a, b, c, e)); }
INL void put8(REAL *z, H4 a, H4 b) { ST(z, a); ST(z + 4, b); }
#endif

/* ---------------------------------------------------------------- kernels of the products: four rows at a time, all sums in registers.
   z[c] = the four numbers x_r . w_c */
INL void fwd43(const REAL *const *x, const REAL *w, int64_t ldw, int64_t d, H4 *z) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *v = w + ldw, *u = w + 2 * ldw;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0, c0 = Z0, c1 = Z0, c2 = Z0, c3 = Z0;
    for (int64_t j = 0; j < d; j += VL) {
        V p = LD(w + j), q = LD(v + j), r = LD(u + j), s;
        s = LD(x0 + j); a0 = FM(p, s, a0); b0 = FM(q, s, b0); c0 = FM(r, s, c0);
        s = LD(x1 + j); a1 = FM(p, s, a1); b1 = FM(q, s, b1); c1 = FM(r, s, c1);
        s = LD(x2 + j); a2 = FM(p, s, a2); b2 = FM(q, s, b2); c2 = FM(r, s, c2);
        s = LD(x3 + j); a3 = FM(p, s, a3); b3 = FM(q, s, b3); c3 = FM(r, s, c3);
    }
    z[0] = hsum4x(a0, a1, a2, a3); z[1] = hsum4x(b0, b1, b2, b3); z[2] = hsum4x(c0, c1, c2, c3);
}
INL void fwd42(const REAL *const *x, const REAL *w, int64_t ldw, int64_t d, H4 *z) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *v = w + ldw;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0;
    for (int64_t j = 0; j < d; j += VL) {
        V p = LD(w + j), q = LD(v + j), s;
        s = LD(x0 + j); a0 = FM(p, s, a0); b0 = FM(q, s, b0);
        s = LD(x1 + j); a1 = FM(p, s, a1); b1 = FM(q, s, b1);
        s = LD(x2 + j); a2 = FM(p, s, a2); b2 = FM(q, s, b2);
        s = LD(x3 + j); a3 = FM(p, s, a3); b3 = FM(q, s, b3);
    }
    z[0] = hsum4x(a0, a1, a2, a3); z[1] = hsum4x(b0, b1, b2, b3);
}
/* Eight rows, K >= 2 rows of W. Long rows are cut in pieces of DB numbers, so that the rows and the classes in use stay in the first cache. */
#define DB (4096 / (int64_t)sizeof(REAL))
static REAL *WK; static double *WD;                          /* work arrays of a group, 5 x Kp x CH numbers and 12 K doubles, in the pool */
static void fwd_all(const REAL *const *x, const REAL *W, int64_t ldw, int64_t K, int64_t d, REAL *z) {
    if (d > DB + DB / 2) {
        REAL *t = WK; const REAL *q[CH];
        memset(z, 0, sizeof(REAL) * K * CH);
        for (int64_t j = 0; j < d; j += DB) {
            for (int r = 0; r < CH; r++) q[r] = x[r] + j;
            fwd_all(q, W + j, ldw, K, d - j < DB ? d - j : DB, t);
            for (int64_t k = 0; k < K * CH; k++) z[k] += t[k];
        }
        return;
    }
    int64_t k = 0; H4 a[3], b[3];
    for (; K - k >= 5 || K - k == 3; k += 3) { fwd43(x, W + k * ldw, ldw, d, a); fwd43(x + 4, W + k * ldw, ldw, d, b); for (int l = 0; l < 3; l++) put8(z + (k + l) * CH, a[l], b[l]); }
    for (; k < K; k += 2) { fwd42(x, W + k * ldw, ldw, d, a); fwd42(x + 4, W + k * ldw, ldw, d, b); for (int l = 0; l < 2; l++) put8(z + (k + l) * CH, a[l], b[l]); }
}
/* of four rows: s[r] = sum_c M_c x_rc^2, t[r] = x_r . u */
static void norm4(const REAL *const *x, const REAL *M, const REAL *u, int64_t d, REAL *s, REAL *t) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0;
    for (int64_t j = 0; j < d; j += VL) {
        V m = LD(M + j), w = LD(u + j), v;
        v = LD(x0 + j); a0 = FM(P(mul)(v, m), v, a0); b0 = FM(v, w, b0);
        v = LD(x1 + j); a1 = FM(P(mul)(v, m), v, a1); b1 = FM(v, w, b1);
        v = LD(x2 + j); a2 = FM(P(mul)(v, m), v, a2); b2 = FM(v, w, b2);
        v = LD(x3 + j); a3 = FM(P(mul)(v, m), v, a3); b3 = FM(v, w, b3);
    }
    hsum4(a0, a1, a2, a3, s); hsum4(b0, b1, b2, b3, t);
}
INL void stream(const REAL *x, REAL *y, int64_t ld) { for (int64_t j = 0; j < ld; j += VL) P(stream)(y + j, LD(x + j)); }
#ifdef SINGLE
/* 8 x 8 transposition: row r at SRC(r), column l to DST(l) */
#define HALF_(SRC, r, h) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(SRC(r) + h)), _mm_loadu_ps(SRC(r + 4) + h), 1)
#define FOUR_(SRC, DST, h) { const V r0 = HALF_(SRC, 0, h), r1 = HALF_(SRC, 1, h), r2 = HALF_(SRC, 2, h), r3 = HALF_(SRC, 3, h), t0 = P(unpacklo)(r0, r1), t1 = P(unpackhi)(r0, r1), t2 = P(unpacklo)(r2, r3), t3 = P(unpackhi)(r2, r3); \
        ST(DST(h), P(shuffle)(t0, t2, 0x44)); ST(DST(h + 1), P(shuffle)(t0, t2, 0xEE)); ST(DST(h + 2), P(shuffle)(t1, t3, 0x44)); ST(DST(h + 3), P(shuffle)(t1, t3, 0xEE)); }
#define TRANS(SRC, DST) { FOUR_(SRC, DST, 0) FOUR_(SRC, DST, 4) }
INL void trans(const REAL *const *a, REAL *b) {              /* a[r] -> b[c 8 + r] */
#define A_(r) a[r]
#define B_(l) (b + 8 * (l))
    TRANS(A_, B_)
}
#endif

/* 1 / x for the Newton steps of the row equations (they only have to be good directions: the equation itself is evaluated exactly); twelve bits in single precision */
#ifdef SINGLE
INL V rcp(V x) { return _mm256_rcp_ps(x); }
#else
INL V rcp(V x) { return P(div)(S1(1), x); }
#endif
/* ---------------------------------------------------------------- a row met for the first time: the doubles of the data times D, |x|^2 and x . u; four rows */
static __m256i M1, M2;                                       /* masks of the last (partial) piece of a row of d numbers */
static void masks(int64_t d) { const int64_t r = d & 7; int64_t a[8]; for (int i = 0; i < 8; i++) a[i] = r == 0 || i < r ? -1 : 0; M1 = _mm256_loadu_si256((__m256i *)a); M2 = _mm256_loadu_si256((__m256i *)(a + 4)); }
static void conv4(const double *const *xd, REAL *const *x, const REAL *D, const REAL *u, int64_t ld, int64_t d_, H4 *s, H4 *t, REAL *cs) {      /* cs: + sum_r x_r, + sum_r x_r^2 (column sums, VL numbers of each in turn) */
    V a[4] = {Z0, Z0, Z0, Z0}, b[4] = {Z0, Z0, Z0, Z0};
    for (int64_t j = 0; j < ld; j += 8) {
        const int last = j + 8 >= ld;
#ifdef SINGLE
        const V D_ = LD(D + j), u_ = LD(u + j); V e = LD(cs + 2 * j), f = LD(cs + 2 * j + VL);
        if (last && ld - d_ >= 4) {                          /* at most four numbers left */
#pragma GCC unroll 4
            for (int r = 0; r < 4; r++) { const V v = P(mul)(_mm256_zextps128_ps256(_mm256_cvtpd_ps(_mm256_maskload_pd(xd[r] + j, M1))), D_), v2 = P(mul)(v, v); ST(x[r] + j, v); a[r] = P(add)(a[r], v2); f = P(add)(f, v2); e = P(add)(e, v); b[r] = FM(v, u_, b[r]); }
        } else if (!last) {
#pragma GCC unroll 4
            for (int r = 0; r < 4; r++) { const V v = P(mul)(_mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_loadu_pd(xd[r] + j))), _mm256_cvtpd_ps(_mm256_loadu_pd(xd[r] + j + 4)), 1), D_), v2 = P(mul)(v, v); ST(x[r] + j, v); a[r] = P(add)(a[r], v2); f = P(add)(f, v2); e = P(add)(e, v); b[r] = FM(v, u_, b[r]); }
        } else
#pragma GCC unroll 4
        for (int r = 0; r < 4; r++) {
            const __m256d lo = last ? _mm256_maskload_pd(xd[r] + j, M1) : _mm256_loadu_pd(xd[r] + j), hi = last ? _mm256_maskload_pd(xd[r] + j + 4, M2) : _mm256_loadu_pd(xd[r] + j + 4);
            const V v = P(mul)(_mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1), D_);
            const V v2 = P(mul)(v, v); ST(x[r] + j, v); a[r] = P(add)(a[r], v2); f = P(add)(f, v2); e = P(add)(e, v); b[r] = FM(v, u_, b[r]);
        }
        ST(cs + 2 * j, e); ST(cs + 2 * j + VL, f);
#else
        for (int h = 0; h < 8; h += 4) { const V D_ = LD(D + j + h), u_ = LD(u + j + h); V e = LD(cs + 2 * (j + h)), f = LD(cs + 2 * (j + h) + VL);
            for (int r = 0; r < 4; r++) { const V v = P(mul)(last ? _mm256_maskload_pd(xd[r] + j + h, h ? M2 : M1) : LD(xd[r] + j + h), D_), v2 = P(mul)(v, v); ST(x[r] + j + h, v); a[r] = P(add)(a[r], v2); f = P(add)(f, v2); e = P(add)(e, v); b[r] = FM(v, u_, b[r]); }
            ST(cs + 2 * (j + h), e); ST(cs + 2 * (j + h) + VL, f); }
#endif
    }
    *s = hsum4x(a[0], a[1], a[2], a[3]); *t = hsum4x(b[0], b[1], b[2], b[3]);
}
/* first visit after the first pass: x <- x D_final / D (of the first visit), |x|^2, x . u */
INL void rescale(REAL *x, const REAL *f, const REAL *u, int64_t ld, REAL *s, REAL *t) {
    V a = Z0, b = Z0; for (int64_t j = 0; j < ld; j += VL) { const V v = P(mul)(LD(x + j), LD(f + j)); ST(x + j, v); a = FM(v, v, a); b = FM(v, LD(u + j), b); }
    REAL z[4]; hsum4(a, b, a, b, z); *s = z[0]; *t = z[1];
}
/* the same for four rows, each with its own ratios */
INL void rescale4(const REAL *const *x, const REAL *const *f, const REAL *u, int64_t ld, REAL *s, REAL *t) {
    V a[4] = {Z0, Z0, Z0, Z0}, b[4] = {Z0, Z0, Z0, Z0};
    for (int64_t j = 0; j < ld; j += VL) { const V u_ = LD(u + j);
#pragma GCC unroll 4
        for (int r = 0; r < 4; r++) { const V v = P(mul)(LD(x[r] + j), LD(f[r] + j)); ST((REAL *)x[r] + j, v); a[r] = FM(v, v, a[r]); b[r] = FM(v, u_, b[r]); } }
    hsum4(a[0], a[1], a[2], a[3], s); hsum4(b[0], b[1], b[2], b[3], t);
}
/* column sums weighted by the results of the visit (first pass, plain = 0 only): sh += sum_r h_r x_r^2 (h: curvature factor), sq += sum_r g_r x_r^2 (g = |r|^2) */
static void stat8(const REAL *const *x, const REAL *h, const REAL *g, int64_t d, REAL *s) {
    for (int64_t j = 0; j < d; j += VL) {
        V c = Z0, e = Z0; for (int r = 0; r < CH; r++) { const V v = LD(x[r] + j), v2 = P(mul)(v, v); c = FM(v2, S1(h[r]), c); e = FM(v2, S1(g[r]), e); }
        REAL *q = s + 2 * j; ST(q, P(add)(LD(q), c)); ST(q + VL, P(add)(LD(q + VL), e));
    }
}
/* products of eight rows: G[r 8 + s] += x_r . x_s for r < s (28 products) */
static void gram_part(const REAL *const *x, int64_t j0, int64_t j1, REAL *G) {
    REAL z[4]; const REAL *x1 = x[1], *x2 = x[2], *x3 = x[3], *x5 = x[5], *x6 = x[6], *x7 = x[7];
    { V a = Z0, b = Z0, c = Z0, d = Z0, e = Z0, f = Z0, g = Z0, h = Z0, k = Z0, l = Z0, m = Z0, n = Z0;
      for (int64_t j = j0; j < j1; j += VL) {
        V v = LD(x[0] + j); a = FM(v, LD(x1 + j), a); b = FM(v, LD(x2 + j), b); c = FM(v, LD(x3 + j), c); v = LD(x1 + j); d = FM(v, LD(x2 + j), d); e = FM(v, LD(x3 + j), e); v = LD(x2 + j); f = FM(v, LD(x3 + j), f);
        v = LD(x[4] + j); g = FM(v, LD(x5 + j), g); h = FM(v, LD(x6 + j), h); k = FM(v, LD(x7 + j), k); v = LD(x5 + j); l = FM(v, LD(x6 + j), l); m = FM(v, LD(x7 + j), m); v = LD(x6 + j); n = FM(v, LD(x7 + j), n);
      }
      hsum4(a, b, c, d, z); G[1] += z[0]; G[2] += z[1]; G[3] += z[2]; G[10] += z[3]; hsum4(e, f, g, h, z); G[11] += z[0]; G[19] += z[1]; G[37] += z[2]; G[38] += z[3];
      hsum4(k, l, m, n, z); G[39] += z[0]; G[46] += z[1]; G[47] += z[2]; G[55] += z[3]; }
    for (int r = 0; r < 4; r += 2) {
        const REAL *y0 = x[r], *y1 = x[r + 1], *x4 = x[4]; V a = Z0, b = Z0, c = Z0, d = Z0, e = Z0, f = Z0, g = Z0, h = Z0;
        for (int64_t j = j0; j < j1; j += VL) {
            const V v = LD(y0 + j), w = LD(y1 + j); V t = LD(x4 + j); a = FM(v, t, a); e = FM(w, t, e); t = LD(x5 + j); b = FM(v, t, b); f = FM(w, t, f);
            t = LD(x6 + j); c = FM(v, t, c); g = FM(w, t, g); t = LD(x7 + j); d = FM(v, t, d); h = FM(w, t, h);
        }
        hsum4(a, b, c, d, z); for (int l = 0; l < 4; l++) G[r * 8 + 4 + l] += z[l]; hsum4(e, f, g, h, z); for (int l = 0; l < 4; l++) G[r * 8 + 12 + l] += z[l];
    }
}
static const REAL UP[16] AL32 = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
/* C[r 8 + s] = g_r (x_r . x_s - a xu_r xu_s) for s > r, 0 otherwise */
static void gram8(const REAL *const *x, const REAL *xu, const REAL *own, REAL a, int64_t ld, const REAL *Y, int64_t d, REAL *C) {
    if (Y) FV {
        V g0 = Z0, g1 = Z0, g2 = Z0, g3 = Z0, g4 = Z0, g5 = Z0, g6 = Z0;
        for (int64_t c = 0; c < d; c++) { const REAL *y = Y + c * CH; const V v = LD(y + i * VL); g0 = FM(S1(y[0]), v, g0); g1 = FM(S1(y[1]), v, g1); g2 = FM(S1(y[2]), v, g2); g3 = FM(S1(y[3]), v, g3); g4 = FM(S1(y[4]), v, g4); g5 = FM(S1(y[5]), v, g5); g6 = FM(S1(y[6]), v, g6); }
        ST(C + i * VL, g0); ST(C + 8 + i * VL, g1); ST(C + 16 + i * VL, g2); ST(C + 24 + i * VL, g3); ST(C + 32 + i * VL, g4); ST(C + 40 + i * VL, g5); ST(C + 48 + i * VL, g6); ST(C + 56 + i * VL, Z0);
    } else { memset(C, 0, sizeof(REAL) * 64); for (int64_t j = 0; j < ld; j += DB) gram_part(x, j, ld - j < DB ? ld : j + DB, C); }
    for (int r = 0; r < 8; r++) { const V ax = S1(a * xu[r]), g = S1(own[r]); FV { const V c = P(mul)(P(mul)(g, FN(ax, LD(xu + i * VL), LD(C + r * 8 + i * VL))), LD(UP + 7 - r + i * VL)); ST(C + r * 8 + i * VL, c); } }
}
#define L6(F) F(0) F(1) F(2) F(3) F(4) F(5)
#define L12(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11)
/* the steps of a group: W_k += sum_r E[k 8 + r] x_r for K2 rows of W, ldw apart; tiles of 4 rows of W and 3 vectors, all eight rows of the group in one loop */
/* ob = 1: also acc[0] + acc[1] += sum of the squares of the change of the rows of W, ob = 2: of the rows 0, 2, ... only (W and J in turn): the overlap of the rows of a group, with one subtraction and one product per number and per group */
INL void tile(const int nk, const int nv, const int ob, const REAL *const *x, const REAL *E, REAL *W, int64_t ldw, int64_t j, V *acc) {
    REAL *w0 = W + j, *w1 = w0 + ldw, *w2 = w1 + ldw, *w3 = w2 + ldw;
    V a0 = LD(w0), a1 = nv > 1 ? LD(w0 + VL) : Z0, a2 = nv > 2 ? LD(w0 + 2 * VL) : Z0, b0 = nk > 1 ? LD(w1) : Z0, b1 = nk > 1 && nv > 1 ? LD(w1 + VL) : Z0, b2 = nk > 1 && nv > 2 ? LD(w1 + 2 * VL) : Z0;
    V c0 = nk > 2 ? LD(w2) : Z0, c1 = nk > 2 && nv > 1 ? LD(w2 + VL) : Z0, c2 = nk > 2 && nv > 2 ? LD(w2 + 2 * VL) : Z0, d0 = nk > 2 ? LD(w3) : Z0, d1 = nk > 2 && nv > 1 ? LD(w3 + VL) : Z0, d2 = nk > 2 && nv > 2 ? LD(w3 + 2 * VL) : Z0;
#pragma GCC unroll 8
    for (int r = 0; r < CH; r++) {
        const REAL *y = x[r] + j; const V x0 = LD(y), x1 = nv > 1 ? LD(y + VL) : x0, x2 = nv > 2 ? LD(y + 2 * VL) : x0; V f = S1(E[r]);
        a0 = FM(f, x0, a0); if (nv > 1) a1 = FM(f, x1, a1); if (nv > 2) a2 = FM(f, x2, a2);
        if (nk > 1) { f = S1(E[CH + r]); b0 = FM(f, x0, b0); if (nv > 1) b1 = FM(f, x1, b1); if (nv > 2) b2 = FM(f, x2, b2); }
        if (nk > 2) { f = S1(E[2 * CH + r]); c0 = FM(f, x0, c0); if (nv > 1) c1 = FM(f, x1, c1); if (nv > 2) c2 = FM(f, x2, c2); f = S1(E[3 * CH + r]); d0 = FM(f, x0, d0); if (nv > 1) d1 = FM(f, x1, d1); if (nv > 2) d2 = FM(f, x2, d2); }
    }
    if (ob) {
#define SQ(s_, a_, w_) { const V t_ = P(sub)(a_, LD(w_)); s_ = FM(t_, t_, s_); }
        V p = acc[0], q = acc[1]; SQ(p, a0, w0) if (nv > 1) SQ(p, a1, w0 + VL) if (nv > 2) SQ(p, a2, w0 + 2 * VL)
        if (ob == 1 && nk > 1) { SQ(q, b0, w1) if (nv > 1) SQ(q, b1, w1 + VL) if (nv > 2) SQ(q, b2, w1 + 2 * VL) }
        if (nk > 2) { SQ(q, c0, w2) if (nv > 1) SQ(q, c1, w2 + VL) if (nv > 2) SQ(q, c2, w2 + 2 * VL) }
        if (ob == 1 && nk > 2) { SQ(p, d0, w3) if (nv > 1) SQ(p, d1, w3 + VL) if (nv > 2) SQ(p, d2, w3 + 2 * VL) }
        acc[0] = p; acc[1] = q;
#undef SQ
    }
    ST(w0, a0); if (nv > 1) ST(w0 + VL, a1); if (nv > 2) ST(w0 + 2 * VL, a2); if (nk > 1) { ST(w1, b0); if (nv > 1) ST(w1 + VL, b1); if (nv > 2) ST(w1 + 2 * VL, b2); }
    if (nk > 2) { ST(w2, c0); if (nv > 1) ST(w2 + VL, c1); if (nv > 2) ST(w2 + 2 * VL, c2); ST(w3, d0); if (nv > 1) ST(w3 + VL, d1); if (nv > 2) ST(w3 + 2 * VL, d2); }
}
INL void tiles(const int nv, const int ob, const REAL *const *x, const REAL *E, int64_t K2, REAL *W, int64_t ldw, int64_t j, V *acc) {
    int64_t k = 0; for (; k + 4 <= K2; k += 4) tile(4, nv, ob, x, E + k * CH, W + k * ldw, ldw, j, acc);
    if (k + 2 <= K2) { tile(2, nv, ob, x, E + k * CH, W + k * ldw, ldw, j, acc); k += 2; } if (k < K2) tile(1, nv, ob, x, E + k * CH, W + k * ldw, ldw, j, acc);
}
/* few classes and short rows (at most six vectors of W): two chains of sums per vector, the rows 0 to 3 and the rows 4 to 7: the next group waits for W only half as long */
INL REAL steps2(const int nk, const int nv, const int ob, const REAL *const *x, const REAL *E, REAL *W, int64_t ldw) {
    V a[6], b[6], s = Z0;
#pragma GCC unroll 6
    for (int l = 0; l < nk * nv; l++) { a[l] = LD(W + l / nv * ldw + l % nv * VL); b[l] = Z0; }
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++)
#pragma GCC unroll 6
        for (int k = 0; k < nk; k++) { const V f = S1(E[k * CH + r]), g = S1(E[k * CH + r + 4]);
#pragma GCC unroll 2
            for (int v = 0; v < nv; v++) { a[k * nv + v] = FM(f, LD(x[r] + v * VL), a[k * nv + v]); b[k * nv + v] = FM(g, LD(x[r + 4] + v * VL), b[k * nv + v]); } }
#pragma GCC unroll 6
    for (int l = 0; l < nk * nv; l++) { REAL *w = W + l / nv * ldw + l % nv * VL; const V t = P(add)(a[l], b[l]); if (ob) { const V o = P(sub)(t, LD(w)); s = FM(o, o, s); } ST(w, t); }
    return ob ? hsum(s) : 0;
}
INL REAL steps_(const int ob, const REAL *const *x, const REAL *E, int64_t K2, int64_t ld, REAL *W, int64_t ldw) {
#ifdef SINGLE
    if (ld == 8) { if (K2 == 3) return steps2(3, 1, ob, x, E, W, ldw); if (K2 == 4) return steps2(4, 1, ob, x, E, W, ldw); if (K2 == 5) return steps2(5, 1, ob, x, E, W, ldw); if (K2 == 6) return steps2(6, 1, ob, x, E, W, ldw); }
    if (ld == 16 && K2 == 3) return steps2(3, 2, ob, x, E, W, ldw);
#endif
    V acc[2] = {Z0, Z0}; int64_t j = 0; for (; j + 3 * VL <= ld; j += 3 * VL) tiles(3, ob, x, E, K2, W, ldw, j, acc);
    if (j + 2 * VL <= ld) { tiles(2, ob, x, E, K2, W, ldw, j, acc); j += 2 * VL; } if (j < ld) tiles(1, ob, x, E, K2, W, ldw, j, acc);
    return ob ? hsum(P(add)(acc[0], acc[1])) : 0;
}
static void steps8(const REAL *const *x, const REAL *E, int64_t K2, int64_t ld, REAL *W, int64_t ldw) { steps_(0, x, E, K2, ld, W, ldw); }
static REAL steps8w(const REAL *const *x, const REAL *E, int64_t K2, int64_t ld, REAL *W, int64_t ldw) { return steps_(1, x, E, K2, ld, W, ldw); }      /* also returns the square of the change of W */
/* The eight rows by columns, Y[c 8 + r] = x_r[c], for the products of short rows with many classes: z_k = sum_c W_kc Y_c, no sum over the lanes, no padding */
static void columns(const REAL *const *x, int64_t d, REAL *Y) {
#ifdef SINGLE
    for (int64_t c = 0; c < d; c += 8) {
        if (d - c > 4) { const REAL *a[8]; for (int r = 0; r < 8; r++) a[r] = x[r] + c; trans(a, Y + c * 8); continue; }
#define TWO(r) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x[r] + c)), _mm_loadu_ps(x[r + 4] + c), 1)
        const V a = TWO(0), b = TWO(1), e = TWO(2), f = TWO(3), t0 = P(unpacklo)(a, b), t1 = P(unpackhi)(a, b), t2 = P(unpacklo)(e, f), t3 = P(unpackhi)(e, f); REAL *y = Y + c * 8;
        ST(y, P(shuffle)(t0, t2, 0x44)); ST(y + 8, P(shuffle)(t0, t2, 0xEE)); ST(y + 16, P(shuffle)(t1, t3, 0x44)); ST(y + 24, P(shuffle)(t1, t3, 0xEE));
#undef TWO
    }
#else
    for (int64_t c = 0; c < d; c++) for (int r = 0; r < CH; r++) Y[c * CH + r] = x[r][c];
#endif
}
INL void prodT(const int nk, const REAL *Y, const REAL *W, int64_t s, int64_t d, int i, REAL *z) {
    const REAL *w0 = W, *w3 = W + 3 * s, *w6 = W + 6 * s, *w9 = W + 9 * s; V a[12]; for (int l = 0; l < 12; l++) a[l] = Z0;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, a4 = Z0, a5 = Z0, a6 = Z0, a7 = Z0, a8 = Z0, a9 = Z0, b0 = Z0, b1 = Z0;
    for (int64_t c = 0; c < d; c++, w0++, w3++, w6++, w9++) {
        const V y = LD(Y + c * CH + i * VL); a0 = FM(S1(w0[0]), y, a0); if (nk > 1) a1 = FM(S1(w0[s]), y, a1); if (nk > 2) a2 = FM(S1(w0[2 * s]), y, a2); if (nk > 3) a3 = FM(S1(w3[0]), y, a3); if (nk > 4) a4 = FM(S1(w3[s]), y, a4);
        if (nk > 5) a5 = FM(S1(w3[2 * s]), y, a5); if (nk > 6) a6 = FM(S1(w6[0]), y, a6); if (nk > 7) a7 = FM(S1(w6[s]), y, a7); if (nk > 8) a8 = FM(S1(w6[2 * s]), y, a8); if (nk > 9) a9 = FM(S1(w9[0]), y, a9); if (nk > 10) b0 = FM(S1(w9[s]), y, b0); if (nk > 11) b1 = FM(S1(w9[2 * s]), y, b1);
    }
    a[0] = a0; a[1] = a1; a[2] = a2; a[3] = a3; a[4] = a4; a[5] = a5; a[6] = a6; a[7] = a7; a[8] = a8; a[9] = a9; a[10] = b0; a[11] = b1;
    for (int l = 0; l < nk; l++) ST(z + l * CH + i * VL, a[l]);
}
/* few classes: two (nk <= 6) or four (nk <= 3) chains of sums per class: short latency. The sum l belongs to the class l % nk and to the chain l / nk */
INL void prodM(const int nk, const int nc, const REAL *Y, const REAL *W, int64_t s, int64_t d, int i, REAL *z) {
    const int m = nk * nc; V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, a4 = Z0, a5 = Z0, a6 = Z0, a7 = Z0, a8 = Z0, a9 = Z0, a10 = Z0, a11 = Z0; int64_t c = 0; const REAL *y = Y + i * VL, *w = W;
#define ALL_(l) if (l < m) a##l = FM(S1(w[(l % nk) * s + l / nk]), LD(y + (l / nk) * CH), a##l);
#define ONE_(l) if (l < nk) a##l = FM(S1(w[l * s]), LD(y), a##l);
#define SUM_(l) (nc == 4 ? P(add)(P(add)(PICK(l), PICK(l + nk)), P(add)(PICK(l + 2 * nk), PICK(l + 3 * nk))) : P(add)(PICK(l), PICK(l + nk)))
#define PICK(l) ((l) == 0 ? a0 : (l) == 1 ? a1 : (l) == 2 ? a2 : (l) == 3 ? a3 : (l) == 4 ? a4 : (l) == 5 ? a5 : (l) == 6 ? a6 : (l) == 7 ? a7 : (l) == 8 ? a8 : (l) == 9 ? a9 : (l) == 10 ? a10 : a11)
#define OUT_(l) if (l < nk) ST(z + l * CH + i * VL, SUM_(l));
    for (; c + nc <= d; c += nc, y += nc * CH, w += nc) { L12(ALL_) }
    for (; c < d; c++, y += CH, w++) { L12(ONE_) }
    OUT_(0) OUT_(1) OUT_(2) OUT_(3) OUT_(4) OUT_(5)
}
static void products(const REAL *Y, const REAL *W, int64_t s, int64_t K, int64_t d, REAL *z) {
    if (K == 3) { FV prodM(3, 4, Y, W, s, d, i, z); return; } if (K == 4) { FV prodM(4, 2, Y, W, s, d, i, z); return; } if (K == 5) { FV prodM(5, 2, Y, W, s, d, i, z); return; } if (K == 6) { FV prodM(6, 2, Y, W, s, d, i, z); return; }
    const int64_t parts = (K + 11) / 12;
    for (int64_t q = 0, k = 0; q < parts; q++) {
        const int64_t m = (K - k + parts - q - 1) / (parts - q); const REAL *w = W + k * s; REAL *t = z + k * CH;
#define CASE(m_) case m_: FV prodT(m_, Y, w, s, d, i, t); break;
        switch (m) { CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(9) CASE(10) CASE(11) default: FV prodT(12, Y, w, s, d, i, t); }
        k += m;
    }
}
/* one row: z_k = x . W_k, and W_k -= f_k x */
static void fwd1(const REAL *x, const REAL *W, int64_t ldw, int64_t K, int64_t ld, REAL *z) {
    for (int64_t k = 0; k < K; k += 4) {
        const REAL *w0 = W + k * ldw, *w1 = k + 1 < K ? w0 + ldw : w0, *w2 = k + 2 < K ? w0 + 2 * ldw : w0, *w3 = k + 3 < K ? w0 + 3 * ldw : w0; V a = Z0, b = Z0, c = Z0, d = Z0;
        for (int64_t j = 0; j < ld; j += VL) { const V v = LD(x + j); a = FM(v, LD(w0 + j), a); b = FM(v, LD(w1 + j), b); c = FM(v, LD(w2 + j), c); d = FM(v, LD(w3 + j), d); }
        hsum4(a, b, c, d, z + k);
    }
}
static void bwd1(const REAL *x, const REAL *f, REAL *W, int64_t ldw, int64_t K, int64_t ld) {
    int64_t k = 0;
    for (; k + 1 < K; k += 2) { REAL *w = W + k * ldw, *v = w + ldw; const V a = S1(f[k]), b = S1(f[k + 1]); for (int64_t j = 0; j < ld; j += VL) { const V t = LD(x + j); ST(w + j, FN(a, t, LD(w + j))); ST(v + j, FN(b, t, LD(v + j))); } }
    if (k < K) { REAL *w = W + k * ldw; const V a = S1(f[k]); for (int64_t j = 0; j < ld; j += VL) ST(w + j, FN(a, LD(x + j), LD(w + j))); }
}
/* ---------------------------------------------------------------- the row equations of a group of eight rows: q_r = p(z_r - s_r (q_r - o_r) - sum_{l < r} C_lr (q_l - o_l)) - e_y(r)
   (C = NULL: no coupling, the rows at the same point). z[k 8 + r]: scores at the start (overwritten); o: old residuals; s = g |x|^2. Out: q, e = q - o, h = tr(C^2)/tr(C) at p = q + e_y, r2 = |q|^2.
   Newton: f = q - (p - e_y); (I + s (diag p - p p'))^-1 f = D f + w s (sum w f) / (sum w), D = 1 / (1 + s p), w = p D; coupling, one sweep: t_r = sum_{l < r} C_lr st_l moves the scores of the row r and its residual
   by w (t - (sum w t) / (sum w)). A group is done when the last step moves the scores by less than tol. */
static __attribute__((noinline)) void hard8(const REAL *z, const REAL *o, REAL *q, REAL *e, const REAL *s, const REAL *lab, const REAL *C, int64_t K, double *cnt) {
    double *v = WD, *y = v + K, *wk = y + K;                  /* rows one after the other by the solver of the reference; (z, q) is any consistent state: z = scores for these q */
    REAL *d = WK;                                             /* old value of q - o */
    for (int64_t k = 0; k < K * CH; k++) d[k] = q[k] - o[k];
    for (int r = 0; r < CH; r++) {
        for (int64_t k = 0; k < K; k++) {
            double c = (double)z[k * CH + r] + (double)s[r] * q[k * CH + r];
            if (C) for (int l = 0; l < r; l++) c -= (double)C[l * 8 + r] * (((double)q[k * CH + l] - o[k * CH + l]) - d[k * CH + l]);
            v[k] = c; y[k] = q[k * CH + r];
        }
        solve1(K, v, s[r], (int)lab[r], y, wk); cnt[1] += 1; for (int64_t k = 0; k < K; k++) q[k * CH + r] = (REAL)y[k];
    }
    for (int64_t k = 0; k < K * CH; k++) e[k] = q[k] - o[k];
}
INL V tri(const REAL *C, const REAL *st, int i, V t) { for (int r = 0; r < 7; r++) t = FM(S1(st[r]), LD(C + r * 8 + i * VL), t); return t; }
/* curvature tr(C^2) / tr(C) of C = diag(p) - p p' from the sums s1, s2, s3 of m, m^2, m^3, m = |p - e_y|: the residuals sum to zero, so that m_y = s1 / 2; tr(C) = s1 - s2, tr(C^2) = s2 - 2 s3 + m_y^4 + 2 (1 - m_y)^2 S + S^2 with
   S = s2 - m_y^2: no cancellation when the row is well classified (the floor of tr(C) is for rows wrongly classified with certainty, where rounding dominates) */
INL V curvature(V s1, V s2, V s3) {
    const V my = P(mul)(S1((REAL)0.5), s1), y2 = P(mul)(my, my), S = P(sub)(s2, y2), py = P(sub)(S1(1), my), num = FM(S1(-2), s3, FM(y2, y2, FM(P(mul)(S1(2), P(mul)(py, py)), S, FM(S, S, s2))));
    return P(min)(S1((REAL)0.5), P(div)(P(max)(Z0, num), P(max)(P(sub)(s1, s2), S1((REAL)TRMIN))));
}
INL REAL hmax(V a) { REAL b[VL] AL32; ST(b, a); REAL m = b[0]; for (int l = 1; l < VL; l++) m = b[l] > m ? b[l] : m; return m; }
INL void prox8_(const int cpl, REAL *wk, REAL *restrict z, const REAL *restrict o, REAL *restrict q, REAL *restrict e, const REAL *s, const REAL *lab, const REAL *C, int sweeps_, int64_t K, REAL tol, REAL numax, int maxit, REAL *h, REAL *r2, double *cnt) {
    const V one = S1(1), nul = Z0, two = S1(2), sg = S1((REAL)-0.0), tl = S1(tol), lo = S1((REAL)-EMX);
    const int64_t un = ((K + 7) & ~7L) * CH; REAL *restrict y_ = wk, *restrict w_ = y_ + un, *restrict f_ = w_ + un, *restrict t_ = f_ + un, *restrict u_1 = t_ + un;
    V S[NV], s1[NV], s2[NV], s3[NV]; FV S[i] = LD(s + i * VL);
    for (int64_t k = 0; k < K; k++) FV ST(y_ + k * CH + i * VL, P(and)(one, P(cmp)(S1((REAL)k), LD(lab + i * VL), _CMP_EQ_OQ)));      /* 1 for the class of the label, 0 for the others */
    for (int it = 0;; it++) {
        const REAL *qr = it ? q : o; V m[NV], tot[NV], a[NV], b[NV], inv[NV], ab[NV], ka[NV], big[NV], tot_[NV], a_[NV], b_[NV], big_[NV], s1_[NV], s2_[NV], s3_[NV];
        FV {                                                  /* largest score, in four chains */
            const REAL *y = z + i * VL; V m0 = LD(y), m1 = LD(y + CH), m2 = LD(y + 2 * CH), m3 = m0; int64_t k = 3;
            for (; k + 4 <= K; k += 4) { m0 = P(max)(m0, LD(y + k * CH)); m1 = P(max)(m1, LD(y + (k + 1) * CH)); m2 = P(max)(m2, LD(y + (k + 2) * CH)); m3 = P(max)(m3, LD(y + (k + 3) * CH)); }
            for (; k < K; k++) m0 = P(max)(m0, LD(y + k * CH)); m[i] = P(max)(P(max)(m0, m1), P(max)(m2, m3));
        }
        FV tot[i] = a[i] = b[i] = ka[i] = big[i] = s1[i] = s2[i] = s3[i] = tot_[i] = a_[i] = b_[i] = big_[i] = s1_[i] = s2_[i] = s3_[i] = nul;
#define TWICE(LOOP) { int64_t k_ = 0; for (; k_ + 1 < K; k_ += 2) FV { LOOP(k_, tot, a, b, big, s1, s2, s3) LOOP(k_ + 1, tot_, a_, b_, big_, s1_, s2_, s3_) } if (k_ < K) FV { LOOP(k_, tot, a, b, big, s1, s2, s3) } }      /* two chains of sums */
#define EXPS(k, tot, a, b, big, s1, s2, s3) { const int64_t c = (k) * CH + i * VL; const V x = vexp(P(max)(lo, P(sub)(LD(z + c), m[i]))); tot[i] = P(add)(tot[i], x); ST(w_ + c, x); }
        TWICE(EXPS)
        FV inv[i] = P(div)(one, P(add)(tot[i], tot_[i]));
        /* f = (q + e_y) - p */
#define NEWT(k, tot, a, b, big, s1, s2, s3) { const int64_t c = (k) * CH + i * VL; const V x = LD(w_ + c), p = P(mul)(x, inv[i]), D = rcp(FM(S[i], p, one)), w = P(mul)(p, D), f = FN(x, inv[i], P(add)(LD(qr + c), LD(y_ + c))); \
            a[i] = FM(w, f, a[i]); b[i] = P(add)(b[i], w); ST(w_ + c, w); ST(f_ + c, P(mul)(f, D)); }
        TWICE(NEWT)
        FV { a[i] = P(add)(a[i], a_[i]); b[i] = P(add)(b[i], b_[i]); }
        cnt[0] += CH;
        FV { b[i] = P(div)(one, b[i]); ab[i] = P(mul)(P(mul)(S[i], a[i]), b[i]); }
        if (cpl) {                                            /* st = f_ - w (t - ka), t = C st (strictly triangular): `sweeps` sweeps from st = f_; up to 7 (exact) while the others move the scores of a row by more than numax x its own move */
            V b0[NV], bt[NV]; FV b0[i] = bt[i] = nul;
            for (int64_t k = 0; k < K; k++) FV { const int64_t c = k * CH + i * VL; const V x = FM(LD(w_ + c), ab[i], LD(f_ + c)); ST(f_ + c, x); b0[i] = P(max)(b0[i], P(andnot)(sg, x)); }
            for (int64_t k = 0; k < K; k++) FV { const int64_t c = k * CH + i * VL; const V t = tri(C, f_ + k * CH, i, nul); ST(t_ + c, t); ka[i] = FM(LD(w_ + c), t, ka[i]); bt[i] = P(max)(bt[i], P(andnot)(sg, t)); }
            FV ka[i] = P(mul)(ka[i], b[i]);
            REAL lim = 0, top = 0; FV { const REAL u = hmax(P(mul)(b0[i], S[i])), v = hmax(bt[i]); lim = u > lim ? u : lim; top = v > top ? v : top; } lim *= numax;
            if (__builtin_expect(sweeps_ > 1 || top > lim, 0)) {
                cnt[2] += CH;
                for (int j = 1; j < 7 && (j < sweeps_ || top > lim); j++) {
                    FV bt[i] = nul;
                    for (int64_t k = 0; k < K; k++) FV { const int64_t c = k * CH + i * VL; ST(u_1 + c, FN(LD(w_ + c), P(sub)(LD(t_ + c), ka[i]), LD(f_ + c))); }
                    FV ka[i] = nul;
                    for (int64_t k = 0; k < K; k++) FV { const int64_t c = k * CH + i * VL; const V t = tri(C, u_1 + k * CH, i, nul); bt[i] = P(max)(bt[i], P(andnot)(sg, P(sub)(t, LD(t_ + c)))); ST(t_ + c, t); ka[i] = FM(LD(w_ + c), t, ka[i]); }
                    FV ka[i] = P(mul)(ka[i], b[i]);
                    top = 0; FV { const REAL v = hmax(bt[i]); top = v > top ? v : top; }
                }
            }
        }
        /* the step, the new residuals and the sums of their curvature */
#define STEP(k, tot, a, b, big, s1, s2, s3) { const int64_t c = (k) * CH + i * VL; V st, dz; \
            if (cpl) { const V t = LD(t_ + c); st = FN(LD(w_ + c), P(sub)(t, ka[i]), LD(f_ + c)); dz = FM(S[i], st, t); } else dz = st = FM(LD(w_ + c), ab[i], LD(f_ + c)); \
            const V qn = P(sub)(LD(qr + c), st), mm = P(andnot)(sg, qn), m2 = P(mul)(mm, mm); ST(q + c, qn); ST(e + c, P(sub)(qn, LD(o + c))); big[i] = P(max)(big[i], P(andnot)(sg, dz)); ST(f_ + c, st); \
            s1[i] = P(add)(s1[i], mm); s2[i] = P(add)(s2[i], m2); s3[i] = FM(m2, mm, s3[i]); }
        TWICE(STEP)
        FV { big[i] = P(max)(big[i], big_[i]); s1[i] = P(add)(s1[i], s1_[i]); s2[i] = P(add)(s2[i], s2_[i]); s3[i] = P(add)(s3[i], s3_[i]); }
        int far = 0; FV { if (!cpl) big[i] = P(mul)(big[i], S[i]); far |= P(movemask)(P(cmp)(big[i], tl, _CMP_NLE_UQ)); }
        if (__builtin_expect(!far, 1)) break;
        /* the scores for the new residuals; they move by at most about 2 in one step */
        V gd[NV]; FV gd[i] = P(min)(one, P(div)(two, P(max)(big[i], S1((REAL)TINY))));
        for (int64_t k = 0; k < K; k++) FV { const int64_t c = k * CH + i * VL; const V st = LD(f_ + c), g = P(mul)(gd[i], st); ST(q + c, FM(P(sub)(one, gd[i]), st, LD(q + c))); ST(f_ + c, g); ST(z + c, FM(S[i], g, LD(z + c))); }
        if (cpl) for (int64_t k = 0; k < K; k++) FV ST(z + k * CH + i * VL, tri(C, f_ + k * CH, i, LD(z + k * CH + i * VL)));
        if (it + 1 >= maxit) {
            hard8(z, o, q, e, s, lab, cpl ? C : NULL, K, cnt); FV s1[i] = s2[i] = s3[i] = nul;
            for (int64_t k = 0; k < K; k++) FV { const V mm = P(andnot)(sg, LD(q + k * CH + i * VL)), m2 = P(mul)(mm, mm); s1[i] = P(add)(s1[i], mm); s2[i] = P(add)(s2[i], m2); s3[i] = FM(m2, mm, s3[i]); }
            break;
        }
    }
    FV { ST(h + i * VL, curvature(s1[i], s2[i], s3[i])); ST(r2 + i * VL, s2[i]); }
}
static void prox8c(REAL *z, const REAL *o, REAL *q, REAL *e, const REAL *s, const REAL *lab, const REAL *C, int sw, int64_t K, REAL tol, REAL numax, int maxit, REAL *h, REAL *r2, double *cnt) { prox8_(1, WK, z, o, q, e, s, lab, C, sw, K, tol, numax, maxit, h, r2, cnt); }
#define PROX(K_) static __attribute__((noinline)) void prox_##K_(REAL *z, const REAL *o, REAL *q, REAL *e, const REAL *s, const REAL *lab, REAL tol, int maxit, REAL *h, REAL *r2, double *cnt) { \
    REAL w[3 * 8 * CH] AL32; prox8_(0, w, z, o, q, e, s, lab, NULL, 1, K_, tol, 0, maxit, h, r2, cnt); }
#ifdef SINGLE
PROX(3) PROX(4) PROX(5) PROX(6) PROX(7) PROX(8)
#endif
static void prox8u(REAL *z, const REAL *o, REAL *q, REAL *e, const REAL *s, const REAL *lab, int64_t K, REAL tol, int maxit, REAL *h, REAL *r2, double *cnt) {
#ifdef SINGLE
#define ONE(K_) if (K == K_) { prox_##K_(z, o, q, e, s, lab, tol, maxit, h, r2, cnt); return; }
    ONE(3) ONE(4) ONE(5) ONE(6) ONE(7) ONE(8)
#endif
    prox8_(0, WK, z, o, q, e, s, lab, NULL, 1, K, tol, 0, maxit, h, r2, cnt);
}
/* One row, the classes in the vectors (modes 2 and 3): the same equation without coupling. z, o, q, e: K numbers, padded to a multiple of 8. */
static void prox1(REAL *restrict z, const REAL *restrict o, REAL *restrict q, REAL *restrict e, REAL s, REAL lab, int64_t K, REAL tol, int maxit, REAL *h, REAL *r2, double *cnt) {
    static const REAL IX[8] AL32 = {0, 1, 2, 3, 4, 5, 6, 7};
    const int64_t Kp = (K + 7) & ~7L; const V one = S1(1), nul = Z0, sg = S1((REAL)-0.0), S = S1(s), lb = S1(lab); REAL *restrict w_ = WK, *restrict f_ = w_ + Kp; V s1, s2, s3; REAL t4[4];
    for (int64_t k = K; k < Kp; k++) z[k] = (REAL)-1e30;
#define MASK(k) P(cmp)(P(add)(S1((REAL)((k) & ~7L)), LD(IX + ((k) & 7))), lb, _CMP_EQ_OQ)
    for (int it = 0;; it++) {
        const REAL *qr = it ? q : o; V m = LD(z), so = nul, tot = nul, a = nul, b = nul, big = nul; for (int64_t k = VL; k < Kp; k += VL) m = P(max)(m, LD(z + k));
        { REAL b_[VL] AL32; ST(b_, m); REAL v = b_[0]; for (int l = 1; l < VL; l++) v = b_[l] > v ? b_[l] : v; m = S1(v); }
        for (int64_t k = 0; k < Kp; k += VL) { const V x = vexp(P(max)(S1((REAL)-EMX), P(sub)(LD(z + k), m))); so = P(add)(so, P(andnot)(MASK(k), x)); tot = P(add)(tot, x); ST(w_ + k, x); }
        hsum4(so, tot, so, tot, t4); const REAL iv = 1 / t4[1]; const V inv = S1(iv), gy = S1(-t4[0] * iv);
        for (int64_t k = 0; k < Kp; k += VL) { const V p = P(mul)(LD(w_ + k), inv), D = rcp(FM(S, p, one)), w = P(mul)(p, D), f = P(sub)(LD(qr + k), P(blendv)(p, gy, MASK(k))); a = FM(w, f, a); b = P(add)(b, w); ST(w_ + k, w); ST(f_ + k, P(mul)(f, D)); }
        cnt[0] += 1; hsum4(a, b, a, b, t4); const V ab = S1(s * t4[0] / t4[1]); s1 = s2 = s3 = nul;
        for (int64_t k = 0; k < Kp; k += VL) {
            const V st = FM(LD(w_ + k), ab, LD(f_ + k)), qn = P(sub)(LD(qr + k), st), mm = P(andnot)(sg, qn), m2 = P(mul)(mm, mm); big = P(max)(big, P(andnot)(sg, st)); ST(f_ + k, st); ST(q + k, qn);
            s1 = P(add)(s1, mm); s2 = P(add)(s2, m2); s3 = FM(m2, mm, s3);
        }
        if (!P(movemask)(P(cmp)(P(mul)(big, S), S1(tol), _CMP_NLE_UQ))) break;
        REAL b_[VL] AL32, v = (REAL)TINY; ST(b_, P(mul)(big, S)); for (int l = 0; l < VL; l++) v = b_[l] > v ? b_[l] : v;
        const REAL g = 2 / v < 1 ? 2 / v : 1; const V g1 = S1(1 - g), gs = S1(g * s);
        for (int64_t k = 0; k < Kp; k += VL) { const V st = LD(f_ + k); ST(q + k, FM(g1, st, LD(q + k))); ST(z + k, FM(gs, st, LD(z + k))); }
        for (int64_t k = K; k < Kp; k++) z[k] = (REAL)-1e30, q[k] = 0;
        if (it + 1 >= maxit) {
            double *v_ = WD, *y = v_ + K; for (int64_t k = 0; k < K; k++) { v_[k] = (double)z[k] + (double)s * q[k]; y[k] = q[k]; }
            solve1(K, v_, s, (int)lab, y, y + K); cnt[1] += 1; s1 = s2 = s3 = nul; for (int64_t k = 0; k < K; k++) q[k] = (REAL)y[k];
            for (int64_t k = 0; k < Kp; k += VL) { const V mm = P(andnot)(sg, LD(q + k)), m2 = P(mul)(mm, mm); s1 = P(add)(s1, mm); s2 = P(add)(s2, m2); s3 = FM(m2, mm, s3); }
            break;
        }
    }
    for (int64_t k = 0; k < Kp; k += VL) ST(e + k, P(sub)(LD(q + k), LD(o + k)));
    hsum4(s1, s2, s3, s3, t4); *r2 = t4[1]; { REAL b_[VL] AL32; ST(b_, curvature(S1(t4[0]), S1(t4[1]), S1(t4[2]))); *h = b_[0]; }
#undef MASK
}
/* ---------------------------------------------------------------- memory of a run */
static char *pool; static size_t pool_size, pool_at;
static void *take(size_t b) { void *p = pool + pool_at; pool_at += (b + 127) / 64 * 64; return p; }
static void reserve(size_t b) { pool = memory(b); pool_size = b; pool_at = 0; }
typedef struct { REAL x2, xu, L, f, lab, pad; INT st, no; } row_t;
#define ROW(R, i, str) ((row_t *)((REAL *)(R) + (i) * (str)))        /* the records are `str` numbers apart: 8, or more when the rows are stored with them (short rows) */
/* |x|_P^2, x . u, curvature of the last visit, 1 / (visits of the pass), label, stretch of the first visit + 1 (0: scales up to date) */
typedef struct {                                            /* the metric (rule 1) */
    REAL *M, *D, *u, *um, *uD; double *Md, *iD;             /* M_c, sqrt(M_c), unit mean direction of the scaled rows, u o M, u o D; in double: M_c, 1 / D_c */
    double a, mu, x2mean, k, tr;                            /* weight of the mean direction, strong convexity of the ridge, mean |x|_P^2 of the rows read in advance, sum |x|_P^2 / sum |D x|^2 over these rows, mean |D x|^2 of the rows read */
} metric_t;
#ifdef SINGLE
INL void put4(REAL *p, __m256d v) { _mm_storeu_ps(p, _mm256_cvtpd_ps(v)); }
INL __m256d get4(const REAL *p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
#else
INL void put4(REAL *p, __m256d v) { _mm256_storeu_pd(p, v); }
INL __m256d get4(const REAL *p) { return _mm256_loadu_pd(p); }
#endif
INL double sum4(__m256d a) { __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s))); }
static double wsum(const double *a, const double *b, int64_t ld) { __m256d s = _mm256_setzero_pd(), t = s; for (int64_t j = 0; j < ld; j += 8) { s = _mm256_fmadd_pd(_mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j), s); t = _mm256_fmadd_pd(_mm256_loadu_pd(a + j + 4), _mm256_loadu_pd(b + j + 4), t); } return sum4(_mm256_add_pd(s, t)); }
/* column sums of the scaled rows (single precision, VL numbers of each in turn) added to the sums of the raw data */
static void flush(REAL *s, double *c1, double *c2, double *hq, double *rq, const double *iD, int64_t ld, int plain) {
    for (int64_t j = 0; j < ld; j += 4) {
        const REAL *q = s + 2 * (j & ~(int64_t)(VL - 1)) + (j & (VL - 1)); const __m256d r = _mm256_loadu_pd(iD + j), r2 = _mm256_mul_pd(r, r);
        _mm256_storeu_pd(c1 + j, _mm256_fmadd_pd(get4(q), r, _mm256_loadu_pd(c1 + j))); _mm256_storeu_pd(c2 + j, _mm256_fmadd_pd(get4(q + VL), r2, _mm256_loadu_pd(c2 + j)));
        if (!plain) { q += 2 * ld; _mm256_storeu_pd(hq + j, _mm256_fmadd_pd(get4(q), r2, _mm256_loadu_pd(hq + j))); _mm256_storeu_pd(rq + j, _mm256_fmadd_pd(get4(q + VL), r2, _mm256_loadu_pd(rq + j))); }
    }
    memset(s, 0, sizeof(REAL) * 4 * ld);
}
/* Rule 1 from the column sums c1 (of x) and c2 (of x^2) over the first m rows read; S: the ms rows read in advance (raw). */
static void metric(metric_t *G, const double *c1, const double *c2, int64_t m, int final, const REAL *S, int64_t ms, int64_t n, int64_t d, int64_t ld, const args_t *A) {
    const double w = 1.0 / m; double al = w, be = A->ridge * A->lam;                                       /* 1 / M_c = al c2_c + be */
    if (!final) { double t = 0; for (int64_t c = 0; c < d; c++) t += c2[c]; al = 1 / (m + A->prior); be += al * A->prior * t * w / d; }      /* virtual rows at the mean second moment */
    __m256d si = _mm256_setzero_pd(), mx = si, nn = si, tr = si, id = _mm256_setr_pd(0, 1, 2, 3); const __m256d dd = _mm256_set1_pd((double)d), av = _mm256_set1_pd(al), bv = _mm256_set1_pd(be), wv = _mm256_set1_pd(w), one = _mm256_set1_pd(1);
    for (int64_t j = 0; j < ld; j += 4) {
        const __m256d in = _mm256_cmp_pd(id, dd, _CMP_LT_OQ), q = _mm256_loadu_pd(c2 + j), i = _mm256_and_pd(in, _mm256_fmadd_pd(av, q, bv)), v = _mm256_and_pd(in, _mm256_div_pd(one, i)), D = _mm256_sqrt_pd(v), t = _mm256_mul_pd(_mm256_mul_pd(wv, _mm256_loadu_pd(c1 + j)), D);
        id = _mm256_add_pd(id, _mm256_set1_pd(4)); si = _mm256_add_pd(si, i); mx = _mm256_max_pd(mx, i); nn = _mm256_fmadd_pd(t, t, nn); tr = _mm256_fmadd_pd(v, q, tr);
        _mm256_storeu_pd(G->Md + j, v); _mm256_storeu_pd(G->iD + j, _mm256_mul_pd(i, D)); put4(G->M + j, v); put4(G->D + j, D); put4(G->u + j, t);
    }
    double mx_[4]; _mm256_storeu_pd(mx_, mx); const double im = sum4(si) / d, top = fmax(fmax(mx_[0], mx_[1]), fmax(mx_[2], mx_[3])), nu2 = sum4(nn); G->tr = sum4(tr) * w;
    const V r = S1((REAL)(nu2 > 0 ? 1 / sqrt(nu2) : 0)); for (int64_t j = 0; j < ld; j += VL) { const V u = P(mul)(LD(G->u + j), r); ST(G->u + j, u); ST(G->um + j, P(mul)(u, LD(G->M + j))); ST(G->uD + j, P(mul)(u, LD(G->D + j))); }
    double e = 0, tq = 0;
    for (int64_t r = 0; r < ms; r += 4) {
        const REAL *x[4]; REAL q[4], c[4]; for (int l = 0; l < 4; l++) x[l] = S + (r + l < ms ? r + l : r) * ld;
        norm4(x, G->M, G->uD, ld, q, c); for (int l = 0; l < 4 && r + l < ms; l++) { e += (double)c[l] * c[l]; tq += (double)q[l]; }
    }
    e /= ms; tq /= ms;
    const double q = A->coh ? nu2 : e, rest = (A->coh ? G->tr : tq) - q + n * A->lam / im;      /* coh = 1: the energy of the mean direction is the squared norm of the mean of the scaled rows read; 0: the mean square along it of the rows read in advance */
    G->a = q > 0 && A->lev < 1 ? 1 - fmin(1.0, A->lev / (1 - A->lev) * rest / q) : 0; G->mu = A->lam / (A->mumode ? top : im); G->x2mean = tq - G->a * e; G->k = tq > 0 ? G->x2mean / tq : 1;
}
/* |W|_{P^-1} (rule 3, first pass); W: rows 2 ld apart */
static double dist(const REAL *W, const metric_t *G, int64_t K, int64_t ld) {
    double s = 0, t = 0;
    for (int64_t k = 0; k < K; k++) { V a = Z0, b = Z0; const REAL *w = W + 2 * k * ld; for (int64_t j = 0; j < ld; j += VL) { const V v = LD(w + j); a = FM(v, v, a); b = FM(v, LD(G->u + j), b); } const double c = hsum(b); s += hsum(a); t += c * c; }
    return sqrt(s + G->a / (1 - G->a) * t);
}
/* drift and ridge of a block (g = eta b n / N, gf = g x weight of J): sh = 1 / (1 + g lam M), vt = u o sh; with Q = sum u^2 M sh and den = 1 - g lam Q a: h' = (h + g Q a uj) / den */
typedef struct { REAL *sh, *vt; double gf, ch, cu; } drift_t;      /* ch, cu: g a (uj + lam h') = ch h + cu (u . J) */
static void drift(drift_t *R, const metric_t *G, double g, double fd, double lam, int64_t ld) {
    V qs = Z0; const V gl = S1((REAL)(g * lam)), one = S1(1);
    for (int64_t j = 0; j < ld; j += VL) { const V s = P(div)(one, FM(gl, LD(G->M + j), one)), v = P(mul)(LD(G->u + j), s); ST(R->sh + j, s); ST(R->vt + j, v); qs = FM(LD(G->um + j), v, qs); }
    const double Q = hsum(qs), ga = g * G->a, den = 1 - ga * lam * Q; R->gf = g * fd; R->ch = ga * lam / den; R->cu = ga * fd * (1 + lam * ga * Q / den);
}
/* nk <= 4 classes: W + c u (the rows of the block just done), its average (av = 1), then drift and ridge of the next block: t = (W + c u - gf J) o sh, h = (u o M) . t, W = t + g a (uj + lam h') vt with
   uj = fd u . J, h' = (h + g Q a uj) / den (function drift). jt = 1 (first pass): J += jc (Z - W), Z = W after the last sweep: the rows of the block moved W by - eta sum_r e_r x_r and J moves by + sum_r e_r x_r / n. */
INL void sweep(const int nk, const int av, const int usej, const int jt, REAL *W, REAL *A, REAL *Z, const REAL *cu, const int64_t ld, const metric_t *G, const drift_t *R, REAL qa, REAL jc) {
    const V q = S1(qa), gf = S1((REAL)R->gf), jv = S1(jc); V h0 = Z0, h1 = Z0, h2 = Z0, h3 = Z0, u0 = Z0, u1 = Z0, u2 = Z0, u3 = Z0;
#define CLASS_(k, h, uu) if (nk > k) { REAL *w = W + 2 * k * ld + j; const V o = LD(w); V t = FM(S1(cu[k]), u, o); if (av) { REAL *a = A + k * ld + j; const V v = LD(a); ST(a, FM(q, P(sub)(t, v), v)); } \
            if (jt) ST(w + ld, FM(jv, P(sub)(LD(Z + k * ld + j), o), LD(w + ld))); if (usej) { const V J = LD(w + ld); t = FN(gf, J, t); uu = FM(u, J, uu); } t = P(mul)(t, sh); h = FM(um, t, h); ST(w, t); }
    for (int64_t j = 0; j < ld; j += VL) { const V u = LD(G->u + j), sh = LD(R->sh + j), um = LD(G->um + j); CLASS_(0, h0, u0) CLASS_(1, h1, u1) CLASS_(2, h2, u2) CLASS_(3, h3, u3) }
    REAL z[4]; { H4 s = HP(mul)(HP(set1)((REAL)R->ch), hsum4x(h0, h1, h2, h3)); if (usej) s = HP(fmadd)(HP(set1)((REAL)R->cu), hsum4x(u0, u1, u2, u3), s); HP(storeu)(z, s); }
#define BACK_(k) if (nk > k) { REAL *w = W + 2 * k * ld + j; const V t = FM(S1(z[k]), v, LD(w)); ST(w, t); if (jt) ST(Z + k * ld + j, t); }
    for (int64_t j = 0; j < ld; j += VL) { const V v = LD(R->vt + j); BACK_(0) BACK_(1) BACK_(2) BACK_(3) }
}
INL void sweeps_(const int av, const int usej, const int jt, REAL *W, REAL *A, REAL *Z, REAL *cu, int64_t K, const int64_t ld, const metric_t *G, const drift_t *R, REAL qa, REAL jc) {
    int64_t k = 0;
#define SW(nk) sweep(nk, av, usej, jt, W + 2 * k * ld, A + k * ld, Z + k * ld, cu + k, ld, G, R, qa, jc)
    for (; k + 4 <= K; k += 4) SW(4);
    if (K - k == 3) SW(3); else if (K - k == 2) SW(2); else if (K - k == 1) SW(1);
    for (k = 0; k < K; k += 4) HP(storeu)(cu + k, HP(setzero)());
}
#define SWEEPS(ld_) { if (jt) { if (usej) sweeps_(1, 1, 1, W, A, Z, cu, K, ld_, G, R, av ? qa : 0, jc); else if (av) sweeps_(1, 0, 1, W, A, Z, cu, K, ld_, G, R, qa, jc); else sweeps_(0, 0, 1, W, A, Z, cu, K, ld_, G, R, qa, jc); } \
        else if (!usej) sweeps_(1, 0, 0, W, A, Z, cu, K, ld_, G, R, av ? qa : 0, jc); else if (av) sweeps_(1, 1, 0, W, A, Z, cu, K, ld_, G, R, qa, jc); else sweeps_(0, 1, 0, W, A, Z, cu, K, ld_, G, R, qa, jc); }
static __attribute__((noinline)) void sweeps(int av, int usej, int jt, REAL *W, REAL *A, REAL *Z, REAL *cu, int64_t K, int64_t ld, const metric_t *G, const drift_t *R, REAL qa, REAL jc) {      /* av = 0: the average is left as it is */
    if (ld == 8) SWEEPS(8) else if (ld == 16) SWEEPS(16) else SWEEPS(ld)
}
/* last block of a chunk: W + c u and the average only */
static void settle(int jt, REAL *W, REAL *A, const REAL *Z, REAL *cu, int64_t K, int64_t ld, const metric_t *G, REAL qa, REAL jc) {
    const V q = S1(qa), jv = S1(jc);
    for (int64_t k = 0; k < K; k++) {
        REAL *w = W + 2 * k * ld, *a = A + k * ld, *J = w + ld; const REAL *z = Z + k * ld; const V c = S1(cu[k]);
        for (int64_t j = 0; j < ld; j += VL) { const V o = LD(w + j), t = FM(c, LD(G->u + j), o), v = LD(a + j); if (jt) ST(J + j, FM(jv, P(sub)(LD(z + j), o), LD(J + j))); ST(w + j, t); ST(a + j, FM(q, P(sub)(t, v), v)); }
        cu[k] = 0;
    }
}
/* numbers uniform in (0, 1), VL at a time (single precision: four generators xorshift128+ side by side) */
#ifdef SINGLE
typedef struct { __m256i s, t; } gen_t;
static gen_t gen(void) { return (gen_t){_mm256_set_epi64x(wy(), wy(), wy(), wy()), _mm256_set_epi64x(wy(), wy(), wy(), wy())}; }
INL V uni(gen_t *g) {
    __m256i x = g->s; const __m256i y = g->t, r = _mm256_add_epi64(x, y); g->s = y; x = _mm256_xor_si256(x, _mm256_slli_epi64(x, 23)); g->t = _mm256_xor_si256(_mm256_xor_si256(x, y), _mm256_xor_si256(_mm256_srli_epi64(x, 18), _mm256_srli_epi64(y, 5)));
    return P(sub)(_mm256_castsi256_ps(_mm256_or_si256(_mm256_srli_epi32(r, 9), _mm256_castps_si256(S1(1)))), S1(1));
}
#else
typedef struct { int none; } gen_t;
static gen_t gen(void) { return (gen_t){0}; }
INL V uni(gen_t *g) { REAL u[VL]; for (int l = 0; l < VL; l++) u[l] = (wy() >> 11) * 0x1.0p-53; return LD(u); }
#endif
static void uniforms(REAL *a, int64_t n) { gen_t g = gen(); for (int64_t i = 0; i < n; i += VL) ST(a + i, uni(&g)); }      /* room for a multiple of 8 */
/* Rule 4: the visits of the next pass and their order. Row i has v_i = 1 / (2 T) + sqrt(1 / (4 T^2) + L_i / mean L) visits, between floor and most, and a counter a_i: it is due when a_i + v_i t crosses an integer, at the times
   (j - a_i) / v_i, j = 1 .. m_i; every visit is moved by jit (U - 1/2) / v_i, U uniform in (0, 1), and reflected into [0, 1]; the visits are taken in the order of their times (even = 0: in a uniform random order).
   One counting sort on nb equal parts of the pass (n / 4 parts, at least 256, n / 8 above 65,536 rows; inside a part the order is free): the first visits of all the rows, eight rows at a time, those of the rows without a visit in a part nb that is
   not used; then the visits j >= 2, kept in a list. sum v_i <= n (1 / (2 T) + sqrt(1 / (4 T^2) + 1) + floor), hence at most MOREV n of these. */
#define MOREV (1.2809 + A->floor)
typedef int32_t __attribute__((may_alias)) key_t_;
typedef struct { int32_t *o, *k1, *idx, *hist; REAL *acc, *tt, *ff; double *ex; int64_t str; } order_t;      /* order; part of the first visit of a row (or its number of visits); list: row, time, 1 / v; parts; counters */
#ifdef SINGLE
#define PUT(p, v) _mm256_storeu_si256((__m256i *)(p), _mm256_cvttps_epi32(v))
#else
#define PUT(p, v) _mm_storeu_si128((__m128i *)(p), _mm256_cvttpd_epi32(v))
#endif
INL V place(V t, V nb, V top) { const V sg = S1((REAL)-0.0), one = S1(1); t = P(andnot)(sg, t); t = P(andnot)(sg, P(sub)(one, t)); t = P(andnot)(sg, P(sub)(one, t)); return P(min)(P(mul)(t, nb), top); }
static int64_t plan(const args_t *A, const order_t *p, row_t *R, int64_t n, double Lb, int64_t T) {
    const int even = A->spread && !A->plan; const int64_t nb = n <= 256 ? n : n <= 1024 ? 256 : n <= 32768 ? n / 4 : n <= 65536 ? 8192 : n / 8; const double i2 = 1.0 / (2 * T); int64_t N = 0, E = 0, i = 0; const int64_t str = p->str;
    int32_t *k1 = p->k1, *idx = p->idx, *hist = p->hist, *o = p->o; REAL *acc = p->acc, *tt = p->tt, *ff = p->ff; const V nb_ = S1((REAL)nb), top = S1((REAL)(nb - 1)), jit = S1((REAL)A->w), hf = S1((REAL)0.5); gen_t g = gen();
#ifdef SINGLE
    if (!A->plan) {                                          /* eight rows at a time; acc keeps the fraction only */
        const V i2v = S1((REAL)i2), i22 = S1((REAL)(i2 * i2)), il = S1((REAL)(1 / Lb)), flo = S1((REAL)A->floor), mst = S1((REAL)A->most), one = S1(1), two = S1(1.5f); __m256i nv = _mm256_setzero_si256(); const __m256i no = _mm256_set1_epi32((int)nb);
        for (; i + 8 <= n; i += 8) {
            row_t *const r0 = ROW(R, i, str); 
#define LF(l) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps((const float *)r0 + l * str)), _mm_loadu_ps((const float *)r0 + (l + 4) * str), 1)
            const V L = _mm256_shuffle_ps(_mm256_unpackhi_ps(LF(0), LF(1)), _mm256_unpackhi_ps(LF(2), LF(3)), 0x44);
            const V v = P(min)(P(max)(P(add)(i2v, P(sqrt)(FM(L, il, i22))), flo), mst), a0 = LD(acc + i), nw = P(add)(a0, v), tm = P(floor)(nw), iv = P(div)(one, v); const __m256i ti = _mm256_cvtps_epi32(tm);
            REAL f8[8] AL32; ST(f8, iv); for (int l = 0; l < 8; l++) ROW(r0, l, str)->f = f8[l];
            ST(acc + i, P(sub)(nw, tm)); nv = _mm256_add_epi32(nv, ti);
            if (!even) { _mm256_storeu_si256((__m256i *)(k1 + i), ti); continue; }
            const __m256i k = _mm256_cvttps_epi32(place(P(mul)(FM(jit, P(sub)(uni(&g), hf), P(sub)(one, a0)), iv), nb_, top)); _mm256_storeu_si256((__m256i *)(k1 + i), _mm256_blendv_epi8(k, no, _mm256_cmpeq_epi32(ti, _mm256_setzero_si256())));
            /* the visits j = 2, 3, .. of the rows that have them, packed at the end of the list */
            V j_ = S1(2); int m = _mm256_movemask_ps(_mm256_cmp_ps(tm, two, _CMP_GT_OQ)); const __m256i row = _mm256_add_epi32(_mm256_set1_epi32((int)i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            do {
                const __m256i pm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((int64_t)_pext_u64(0x0706050403020100ull, _pdep_u64((uint64_t)m, 0x0101010101010101ull) * 0xFF)));
                _mm256_storeu_si256((__m256i *)(idx + E), _mm256_permutevar8x32_epi32(row, pm)); ST(tt + E, _mm256_permutevar8x32_ps(P(mul)(P(sub)(j_, a0), iv), pm)); ST(ff + E, _mm256_permutevar8x32_ps(iv, pm)); E += __builtin_popcount((unsigned)m);
                m = _mm256_movemask_ps(_mm256_cmp_ps(tm, P(add)(j_, hf), _CMP_GT_OQ)); j_ = P(add)(j_, one);
            } while (__builtin_expect(m, 0));
        }
        { int32_t t8[8]; _mm256_storeu_si256((__m256i *)t8, nv); for (int l = 0; l < 8; l++) N += t8[l]; }
    }
#endif
    for (; i < n; i++) {
        row_t *const ri = ROW(R, i, str); double v = i2 + sqrt(i2 * i2 + (double)ri->L / Lb); v = !(v > A->floor) ? A->floor : v > A->most ? A->most : v; const double a0 = acc[i], nw = a0 + v, f = 1 / v, b = 1 - (a0 - floor(a0));
#ifdef SINGLE
        const double tm = floor(nw); acc[i] = (REAL)(nw - tm);
#else
        const double tm = floor(nw) - floor(a0); acc[i] = nw;
#endif
        const int c = (int)tm; ri->f = (REAL)f; N += c; k1[i] = c; if (p->ex) { p->ex[i] = v; p->ex[n + i] = a0 - floor(a0); }
        if (even) {
            REAL t[VL]; int32_t k[VL]; ST(t, place(P(mul)(FM(jit, P(sub)(uni(&g), hf), S1((REAL)b)), S1((REAL)f)), nb_, top)); PUT(k, LD(t)); k1[i] = c ? k[0] : (int32_t)nb;
            for (int j = 1; j < c; j++) { idx[E] = (int32_t)i; tt[E] = (REAL)((b + j) * f); ff[E++] = (REAL)f; }
        }
    }
    TS(2)
    if (!even || N == 0) return N;
    key_t_ *k2 = (key_t_ *)tt; for (int64_t e = 0; e < E; e += VL) PUT(k2 + e, place(FM(P(mul)(jit, LD(ff + e)), P(sub)(uni(&g), hf), LD(tt + e)), nb_, top));
    memset(hist, 0, 4 * (nb + 1)); 
#pragma GCC unroll 4
    for (int64_t e = 0; e < n; e++) hist[k1[e]]++;
    for (int64_t e = 0; e < E; e++) hist[k2[e]]++;
    { int32_t s = 0; for (int64_t b = 0; b <= nb; b++) { const int32_t c = hist[b]; hist[b] = s; s += c; } }
#pragma GCC unroll 4
    for (int64_t e = 0; e < n; e++) o[hist[k1[e]]++] = (int32_t)e;
    for (int64_t e = 0; e < E; e++) o[hist[k2[e]]++] = idx[e];
    TS(3)
    return N;
}
/* one group of eight visits: the rows, their data, old residuals (classes x rows) and columns */
typedef struct { REAL x2[CH] AL32, xu[CH] AL32, own[CH] AL32, lb[CH] AL32, sv[CH] AL32, Lo[CH] AL32; const REAL *x[CH]; REAL *t[CH], *rc[CH], *const *tp, *const *rp; int64_t to, ro; int32_t id[CH]; REAL *o, *Y, *buf; } grp_t;
/* the lines of a row asked for in advance: hint 0: to the first cache, 1: to the second, 2: to the third */
INL void ask(const char *f, int64_t lines, int hint) { for (int64_t l = 0; l < lines; l++, f += 64) { if (hint == 0) _mm_prefetch(f, _MM_HINT_T0); else if (hint == 1) _mm_prefetch(f, _MM_HINT_T1); else _mm_prefetch(f, _MM_HINT_T2); } }
typedef struct { const args_t *A; int64_t n, d, ld, K, Kp, N, lines, nren; const int32_t *ord, *o; REAL *Xs, *tab, *ratio; row_t *R; const metric_t *G; double eta, mul; int first, pfx, pfs, copy, cols, packed; const double *xzero; REAL *cs; int64_t stx, stk, str, old; } ctx_t;      /* old: rows that have not been visited since the end of the first pass */
INL void prep_(const int first, ctx_t *c, grp_t *g, int64_t p, int b) {
    const args_t *A = c->A; const int64_t n = c->n, d = c->d, ld = c->ld, Kp = c->Kp; const REAL ar = (REAL)c->G->a, eta = (REAL)c->eta; const REAL **x = g->x; int32_t *id = g->id;
    const int64_t stx = c->stx, stk = c->stk, str = c->str;
#define PLACE(r) { const int64_t i_ = id[r]; g->t[r] = c->tab + i_ * stk; g->rc[r] = (REAL *)c->R + i_ * str; }
    g->tp = g->t; g->rp = g->rc; g->to = g->ro = 0;      /* line of the table of the row r: tp[r] + to, record: rp[r] + ro */
    if (first) {
        const double *xd[CH]; REAL *y[CH];
        const int64_t far = A->opt[0] ? A->opt[0] : 2, near = A->opt[2]; if (c->pfx && p + (far + 1) * CH <= c->N) for (int r = 0; r < CH; r++) ask((const char *)(A->X + (int64_t)c->ord[p + r + far * CH] * d), d / 8 + 1, (int)A->opt[1]);
        if (c->pfx && near && p + (near + 1) * CH <= c->N) for (int r = 0; r < CH; r++) ask((const char *)(A->X + (int64_t)c->ord[p + r + near * CH] * d), d / 8 + 1, 0);
        for (int r = 0; r < CH; r++) {
            const int64_t i = r < b ? p + r : p; xd[r] = r < b ? A->X + (int64_t)c->ord[i] * d : c->xzero; y[r] = r < b && c->copy != 2 ? c->Xs + i * stx : g->buf + r * ld;
            x[r] = y[r]; id[r] = (int32_t)(r < b ? i : n); PLACE(r)
            if (b < CH) { g->lb[r] = r < b ? (REAL)A->y[c->ord[i]] : 0; g->own[r] = r < b ? eta : 0; }
        }
#ifdef SINGLE
        if (b == CH) { ST(g->lb, _mm256_cvtepi32_ps(_mm256_i32gather_epi32((const int *)A->y, _mm256_loadu_si256((const __m256i *)(c->ord + p)), 8)));      /* the lower halves of the 64-bit labels */ ST(g->own, S1(eta)); }
#else
        if (b == CH) for (int r = 0; r < CH; r++) { g->lb[r] = (REAL)A->y[c->ord[p + r]]; g->own[r] = eta; }
#endif
        { H4 s0, s1, t0, t1; conv4(xd, y, c->G->D, c->G->u, ld, d, &s0, &t0, c->cs); conv4(xd + 4, y + 4, c->G->D, c->G->u, ld, d, &s1, &t1, c->cs); put8(g->x2, s0, s1); put8(g->xu, t0, t1); } FV ST(g->Lo + i * VL, Z0);
        FV { const V t = LD(g->xu + i * VL); ST(g->x2 + i * VL, P(max)(Z0, FN(P(mul)(S1(ar), t), t, LD(g->x2 + i * VL)))); }
        for (int r = b; r < CH; r++) g->x2[r] = g->xu[r] = 0;
        if (c->copy == 2) for (int r = 0; r < b; r++) stream(y[r], c->Xs + (p + r) * stx, ld);
    } else {
        const int32_t *o = c->o;
        const int64_t far = A->opt[0] ? A->opt[0] : 2, near = A->opt[2];
        const int64_t ltab = c->packed ? 0 : (Kp * (int64_t)sizeof(REAL) + 63) / 64;          /* short rows: their line of the table and their record come with them */
        if (c->pfs && p + (far + 1) * CH <= c->N) for (int r = 0; r < CH; r++) { const int64_t i = o[p + r + far * CH]; ask((const char *)(c->Xs + i * stx), c->lines, (int)A->opt[1]); if (ltab) { ask((const char *)(c->tab + i * stk), ltab, (int)A->opt[1]); ask((const char *)ROW(c->R, i, str), 1, 0); } }
        if (c->pfs && near && p + (near + 1) * CH <= c->N) for (int r = 0; r < CH; r++) { const int64_t i = o[p + r + near * CH]; ask((const char *)(c->Xs + i * stx), c->lines, 0); if (ltab) ask((const char *)(c->tab + i * stk), ltab, 0); }
        /* a row met twice in a group is treated once: the second time it is a row of zeros */
        if (__builtin_expect(b == CH, 1)) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(o + p)); _mm256_storeu_si256((__m256i *)id, v);
#define TURN(l) _mm256_cmpeq_epi32(v, _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(l, l + 1, l + 2, l + 3, (l + 4) & 7, (l + 5) & 7, (l + 6) & 7, (l + 7) & 7)))
            if (__builtin_expect(_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(TURN(1), TURN(2)), _mm256_or_si256(TURN(3), TURN(4)))), 0)) for (int r = 1; r < CH; r++) for (int l = 0; l < r; l++) if (id[l] == id[r]) { id[r] = (int32_t)n; break; }
#undef TURN
        } else for (int r = 0; r < CH; r++) { id[r] = r < b ? o[p + r] : (int32_t)n; for (int l = 0; l < r; l++) if (id[l] == id[r]) { id[r] = (int32_t)n; break; } }
        if (c->packed) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)id), st = _mm256_set1_epi64x(stx * (int64_t)sizeof(REAL)), bs = _mm256_set1_epi64x((int64_t)c->Xs);
            _mm256_storeu_si256((__m256i *)x, _mm256_add_epi64(bs, _mm256_mul_epu32(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)), st))); _mm256_storeu_si256((__m256i *)(x + 4), _mm256_add_epi64(bs, _mm256_mul_epu32(_mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)), st)));
            g->tp = g->rp = (REAL *const *)x; g->to = ld; g->ro = ld + Kp;
        } else for (int r = 0; r < CH; r++) { x[r] = c->Xs + (int64_t)id[r] * stx; PLACE(r) }
        /* first visit after the first pass: the row takes the final scales and gets its new norm now, while it is read (no look at the rows between two visits) */
#define REC_(r) ((row_t *)(g->rp[r] + g->ro))
#define SET_(r, a_, b_) { row_t *t = REC_(r); const REAL v = (a_) - ar * (b_) * (b_); t->x2 = v > 0 ? v : 0; t->xu = (b_); t->st = 0; c->mul += 4 * ld; }
        if (c->old) for (int h = 0; h < CH; h += 4) {
            const int64_t t0 = REC_(h)->st, t1 = REC_(h + 1)->st, t2 = REC_(h + 2)->st, t3 = REC_(h + 3)->st; const int m = (t0 != 0) + (t1 != 0) + (t2 != 0) + (t3 != 0); if (!m) continue;
            c->old -= m;
            if (m == 4) { const REAL *f[4] = {c->ratio + (t0 - 1) * ld, c->ratio + (t1 - 1) * ld, c->ratio + (t2 - 1) * ld, c->ratio + (t3 - 1) * ld}; REAL a_[4], b_[4]; rescale4(x + h, f, c->G->u, ld, a_, b_); for (int r = 0; r < 4; r++) SET_(h + r, a_[r], b_[r]) }
            else for (int r = h; r < h + 4; r++) if (REC_(r)->st) { REAL a_, b_; rescale((REAL *)x[r], c->ratio + ((int64_t)REC_(r)->st - 1) * ld, c->G->u, ld, &a_, &b_); SET_(r, a_, b_) }
        }
#undef SET_
#undef REC_
        REAL *Lo = g->Lo, f_[CH] AL32;
#ifdef SINGLE
            REAL *const *tp = g->tp, *const *rp = g->rp; const int64_t to = g->to, ro = g->ro;
#define RC_(r) (rp[r] + ro)
#define TO_(l) (t_ + 8 * (l))
#define TB_(r) (tp[r] + to + k)
#define OL_(l) (g->o + (k + (l)) * CH)
        { REAL t_[64] AL32; TRANS(RC_, TO_) ST(g->x2, LD(t_)); ST(g->xu, LD(t_ + 8)); ST(Lo, LD(t_ + 16)); ST(f_, LD(t_ + 24)); ST(g->lb, LD(t_ + 32)); }
        if (c->K <= 4) { const int64_t k = 0; FOUR_(TB_, OL_, 0) } else for (int64_t k = 0; k < Kp; k += 8) TRANS(TB_, OL_)
#else
        for (int r = 0; r < CH; r++) { const row_t *t = (const row_t *)(g->rp[r] + g->ro); g->x2[r] = t->x2; g->xu[r] = t->xu; Lo[r] = t->L; f_[r] = t->f; g->lb[r] = t->lab; }
        for (int r = 0; r < CH; r++) { const REAL *t = g->tp[r] + g->to; for (int64_t k = 0; k < c->K; k++) g->o[k * CH + r] = t[k]; }
#endif
        /* own step of the row: theta(y) eta_i, eta_i = eta / v, y = eta_i L; fit = 4: max(eta_i / 2, eta_i - cut / L) */
        if (A->fit == 1) for (int r = 0; r < CH; r++) { const double y = c->eta * Lo[r] * f_[r]; g->own[r] = (REAL)(c->eta * f_[r] * (y < 1e-4 ? 0.5 + y / 12 : 1 / (1 - exp(-y)) - 1 / y)); }
        else if (A->fit == 4) { const V hf = S1((REAL)0.5), ct = S1((REAL)A->cut); FV { const V ef = P(mul)(S1(eta), LD(f_ + i * VL)); ST(g->own + i * VL, P(max)(P(mul)(hf, ef), P(sub)(ef, P(div)(ct, LD(Lo + i * VL))))); } }      /* L = 0: half of the step */
        else FV { const V ef = P(mul)(S1(eta), LD(f_ + i * VL)), y = P(mul)(ef, LD(Lo + i * VL)); ST(g->own + i * VL, A->fit ? P(div)(P(mul)(ef, P(add)(S1(3), y)), P(add)(S1(6), y)) : ef); }
    }
    if (c->cols) columns(x, d, g->Y);
}
static __attribute__((noinline)) void prep1(ctx_t *c, grp_t *g, int64_t p, int b) { prep_(1, c, g, p, b); }
static __attribute__((noinline)) void prep2(ctx_t *c, grp_t *g, int64_t p, int b) { prep_(0, c, g, p, b); }
INL void prep(ctx_t *c, grp_t *g, int64_t p, int b) { if (c->first) prep1(c, g, p, b); else prep2(c, g, p, b); }
#ifdef DOUBLE
void gritk_d(args_t *A) {
#else
void gritk_s(args_t *A) {
#endif
    const double t0 = now(); double hold = 0, cnt[3] = {0, 0, 0}, mul = 0;
    const int64_t n = A->n, d = A->d, K = A->K, ld = (d + 7) & ~7L, Kp = (K + 7) & ~7L, size = K * ld, ms = A->ms < n ? A->ms : n, B = A->B < 1 ? 1 : A->B;
#define mode_(A) (A)->mode
    const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040); masks(d);
#ifdef PROF
    pt = __rdtsc();
#endif
    int64_t most = 3; for (int64_t m = 2 * ms; m < n; m *= 2) most++;                       /* stretches of the first pass between two renewals of the scales */
    const size_t bytes = sizeof(REAL) * (5 * size + (12 + 2 * most + 4) * ld + (n + 1 + ms + 4 * CH) * ld + (n + 1) * Kp + 24 * Kp * CH + n + 16) + sizeof(row_t) * (n + 1) + 4 * n + 12 * n + (8 + 2 * sizeof(REAL)) * (size_t)(1.001 * MOREV * n + 80) + 8 * (7 * ld + 12 * K) + 16384;
    reserve(bytes);
    REAL *WJ = take(sizeof(REAL) * (5 * size + (12 + 2 * most + 4) * ld)), *Av = WJ + 2 * size, *Zs = Av + size, *Gb = Zs + size, *vec = Gb + size;
    memset(WJ, 0, sizeof(REAL) * (5 * size + (12 + 2 * most + 4) * ld));
    metric_t G = {vec, vec + ld, vec + 2 * ld, vec + 3 * ld, vec + 4 * ld, NULL, NULL, 0, 0, 0, 1, 0}; drift_t dr = {vec + 5 * ld, vec + 6 * ld, 0, 0, 0};
    REAL *sfs = vec + 8 * ld, *Ds = sfs + 4 * ld, *ratio = Ds + most * ld;
    /* short rows (packed): a row, its line of the table and its record side by side, so that a visit reads one place of the memory; long rows: three arrays. Row n: zeros, for the empty places of a group */
    const int packed = A->opt[3] ? A->opt[3] == 1 : mode_(A) == 0 && ld <= 48 && Kp <= 16; const int64_t stx = packed ? ld + Kp + 8 : ld, stk = packed ? stx : Kp, str = packed ? stx : 8;
    REAL *Xs = take(sizeof(REAL) * (n + 1) * stx), *tab = packed ? Xs + ld : take(sizeof(REAL) * (n + 1) * Kp), *S0 = take(sizeof(REAL) * ms * ld), *buf = take(sizeof(REAL) * 4 * CH * ld); row_t *R = packed ? (row_t *)(tab + Kp) : take(sizeof(row_t) * (n + 1));
#define AT(i) ROW(R, i, str)
    int32_t *ord = take(4 * n); const int64_t more = (int64_t)(1.001 * MOREV * n) + 64; REAL *acc = take(sizeof(REAL) * (n + 8));
    const order_t pl = {take(4 * (n + more)), take(4 * (n + 8)), take(4 * more), take(4 * (n + 2)), acc, take(sizeof(REAL) * more), take(sizeof(REAL) * more), A->plan ? malloc(16 * n) : NULL, str};
    double *c1 = take(8 * 6 * ld), *c2 = c1 + ld, *hq = c2 + ld, *rq = hq + ld; G.Md = rq + ld; G.iD = G.Md + ld; 
    memset(buf, 0, sizeof(REAL) * 4 * CH * ld); memset(c1, 0, 8 * 6 * ld); memset(Xs + n * stx, 0, sizeof(REAL) * ld); memset(tab + n * stk, 0, sizeof(REAL) * Kp); memset(AT(n), 0, sizeof(row_t));
    REAL *z = take(sizeof(REAL) * 24 * Kp * CH), *q = z + Kp * CH, *e = q + Kp * CH, *nul = e + Kp * CH, *E2 = nul + Kp * CH, *oo = E2 + 2 * Kp * CH, *zr_ = oo + 2 * Kp * CH; WK = zr_ + 2 * Kp * CH; WD = take(8 * 12 * K); double *xzero = take(8 * ld); memset(xzero, 0, 8 * ld);      /* WK: 6 Kp CH */
    memset(z, 0, sizeof(REAL) * 24 * Kp * CH); REAL *cu = take(sizeof(REAL) * Kp); memset(cu, 0, sizeof(REAL) * Kp); grp_t gs[2];
    for (int l = 0; l < 2; l++) { gs[l].o = oo + l * Kp * CH; gs[l].buf = buf + l * CH * ld; gs[l].Y = buf + (2 + l) * CH * ld; }
    rs = (uint64_t)A->seed * 0x9e3779b97f4a7c15ull + 0x1234567;
    if (A->first) for (int64_t i = 0; i < n; i++) ord[i] = (int32_t)A->first[i]; else { for (int64_t i = 0; i < n; i++) ord[i] = i; shuffle(ord, n); }
    /* the ms rows read in advance (charged by the caller: ms / n reads): first scales, first step. They stay in memory. */
    for (int64_t r = 0; r < ms; r++) {
        REAL *x = S0 + r * ld; const double *xd = A->X + (int64_t)ord[r] * d;
        for (int64_t j = 0; j < ld; j += 4) {
            const __m256d v = j + 8 < ld ? _mm256_loadu_pd(xd + j) : _mm256_maskload_pd(xd + j, j + 8 == ld ? M1 : M2); put4(x + j, v);
            _mm256_storeu_pd(c1 + j, _mm256_add_pd(_mm256_loadu_pd(c1 + j), v)); _mm256_storeu_pd(c2 + j, _mm256_fmadd_pd(v, v, _mm256_loadu_pd(c2 + j)));
        }
    }
    metric(&G, c1, c2, ms, ms >= n, S0, ms, n, d, ld, A);
    memset(c1, 0, 8 * 4 * ld); memcpy(Ds, G.D, sizeof(REAL) * ld);            /* from here on: sums over the rows visited (the rows read in advance are visited first) */
    const double lam = A->lam, h0 = 1.0 / K, wa = 1 / (A->avg * n); const REAL ni = (REAL)(1.0 / n); const int maxit = A->maxit, mode = A->mode; double keepB = 1; for (int64_t r = 0; r < B; r++) keepB *= 1 - fmin(1, wa);
    /* rows asked for in advance (first pass: doubles of the data; later: stored rows): when they are not in the second cache; long stored rows only when they are not in the third either (the processor sees them coming by itself) */
    const int64_t b1 = n * d * 8, b2 = n * stx * (int64_t)sizeof(REAL); const int pfx = A->pf >= 0 ? (int)A->pf == 1 || A->pf == 2 : b1 > (1 << 20), pfs = A->pf >= 0 ? (int)A->pf == 1 || A->pf == 3 : b2 > (1 << 20) && (ld < 120 || b2 > (16 << 20));
    const int cols_ = mode == 0 ? 13 * K + K * (ld - d) / 2 > 2 * d : mode < 3 && 13 * K + 56 + K * (ld - d) / 2 + 7 * ld / 4 > 11 * d / 2;      /* counts of operations: sums over the lanes and padding against the transposition */
    ctx_t cx = {A, n, d, ld, K, Kp, n, (ld * (int64_t)sizeof(REAL) + 63) / 64 < 24 ? (ld * (int64_t)sizeof(REAL) + 63) / 64 : 24, 1, ord, NULL, Xs, tab, ratio, R, &G, 0, 0, 1, pfx, pfs, packed ? 1 : (int)A->copy, A->cols >= 0 ? (int)A->cols : cols_, packed, xzero, sfs, stx, stk, str, n};
    if (packed) cx.lines = (stx * (int64_t)sizeof(REAL) + 63) / 64 + 1;
#define LIMIT(Lb) (A->acc / sqrt(n * G.mu * (Lb)))
#define START(x0) ((x0) > 0 ? fmin(A->step0 / (h0 * (x0)), LIMIT(h0 * (x0))) : 0.0)
    double eta = START(G.x2mean), beta = A->beta, far = 0, S2 = 0, curv = 0, SL = 0, sx = 0, tv = 0, Lsum = 0, glast = -1, rho = 1, fac[72];
    int64_t T = 1, pos = 0, N = n, due = 2 * ms, k = 0, grads = 0, ren[72], nren = 1; int32_t *o = NULL; ren[0] = 0; fac[0] = 1; A->info[13] = eta;
#define DRIFT(b_) { const double g_ = eta * dens * (double)(b_); if (g_ != glast) { glast = g_; drift(&dr, &G, g_, fdw, lam, ld); } }
#define RENEW(m, fin) { flush(sfs, c1, c2, hq, rq, G.iD, ld, (int)A->plain); REAL *Dn = Ds + nren * ld; const double mo = G.k * wsum(G.Md, c2, ld); memcpy(Gb, G.D, sizeof(REAL) * ld); metric(&G, c1, c2, m, fin, S0, ms, n, d, ld, A); memcpy(Dn, G.D, sizeof(REAL) * ld); glast = -1; \
        for (int64_t j = 0; j < ld; j += VL) { const V a_ = LD(Gb + j), b_ = LD(G.D + j), un_ = P(cmp)(b_, Z0, _CMP_EQ_OQ), f_ = P(blendv)(P(div)(a_, b_), S1(1), un_), g_ = P(blendv)(P(div)(b_, a_), S1(1), un_); \
            for (int64_t c = 0; c < K; c++) { REAL *w = WJ + 2 * c * ld + j, *a = Av + c * ld + j; ST(w, P(mul)(LD(w), f_)); ST(w + ld, P(mul)(LD(w + ld), g_)); ST(a, P(mul)(LD(a), f_)); } } \
        memset(Gb, 0, sizeof(REAL) * ld); rho = 1; { const double *h_ = A->plain ? c2 : hq, b_ = A->plain ? mo : SL; if (b_ > 0) { rho = G.k * wsum(G.Md, h_, ld) / b_; SL *= rho; } } \
        ren[nren] = m; fac[nren] = rho; mul += (double)ms * 3 * ld + 3.0 * K * ld + 12.0 * d; }
    TS(11)
    grp_t *g = gs, *h = gs + 1; int open = 0;                    /* open = 1: W has already moved to the next block and its first group is in g */
    while (k < A->ngrid) {
        /* chunks (rule 3): n / 20 visits, in the first pass at most max(24, visits so far / 8); whole blocks; they do not depend on the checkpoints */
        int64_t part = n / 20 > 1 ? n / 20 : 1; if (T == 1) { const int64_t c = pos / 8 > 24 ? pos / 8 : 24; if (c < part) part = c; }
        int64_t cnt_ = (part + B - 1) / B * B; if (cnt_ > N - pos) cnt_ = N - pos;
        const int first = T == 1, jt = first && A->jt && eta > 0; const double dens = (double)n / N, be = mode == 0 && beta > 1 ? beta : 1, a = G.a, fdw = first ? A->fd1 : 1.0; const int usej = fdw != 0;
        const REAL tol = (REAL)(first ? A->tol1 : A->tol), jc = (REAL)(jt ? 1 / (n * eta) : 0), ar = (REAL)a; double sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0, sm4 = 0; const int64_t end = pos + cnt_;
#define BLOCK(left) ((left) < B ? (left) : B)
#define GROUP(left) ((int)((left) < CH ? (left) : CH))
#define VISIT_ (ld * (K + (jt ? K : 2 * K) + (first ? (A->plain ? 3 : 6) : 0) + (mode == 1 || mode == 2 ? 3.5 : mode == 0 ? K / 8.0 : 0)))
        if (!open) {
            DRIFT(BLOCK(cnt_)) sweeps(0, usej, jt, WJ, Av, Zs, cu, K, ld, &G, &dr, 0, 0); mul += (double)size * (4 + jt + 2 * usej);
            TS(0)
            cx.N = N; cx.o = o; cx.eta = eta; cx.first = first; prep(&cx, g, pos, GROUP(BLOCK(cnt_)));
            TS(1)
        }
        open = !first && end < N;                                    /* after the first pass a chunk only ends with the update of beta: the next one goes on in the same sweep */
        double qa = 0; int64_t blocks = 0; V dL = Z0;
        for (int64_t p0 = pos; p0 < end; p0 += B) {
            const int64_t b = end - p0 < B ? end - p0 : B;
            for (int64_t p = p0; p < p0 + b; p += CH) {
                const REAL *const *x = g->x, *x2 = g->x2, *xu = g->xu, *own = g->own; const int32_t *id = g->id; REAL hh[CH] AL32, r2[CH] AL32, Ln[CH] AL32, Cm[64] AL32; FV ST(g->sv + i * VL, P(mul)(P(mul)(S1((REAL)be), LD(own + i * VL)), LD(x2 + i * VL)));
                /* scores, row equations, table */
                if (mode < 3) {
                    if (cx.cols) products(g->Y, WJ, 2 * ld, K, d, z); else fwd_all(x, WJ, 2 * ld, K, ld, z);
                    for (int64_t c = 0; c < K; c++) FV ST(z + c * CH + i * VL, FM(S1(cu[c]), LD(xu + i * VL), LD(z + c * CH + i * VL)));
                }
                TS(4)
                if (mode == 1 || mode == 2) gram8(x, xu, own, ar, ld, cx.cols ? g->Y : NULL, d, Cm);
                TS(5)
                if (mode < 2) {
                    if (mode == 1) prox8c(z, first ? nul : g->o, q, e, g->sv, g->lb, Cm, (int)A->sweeps, K, tol, (REAL)A->numax, maxit, hh, r2, cnt); else prox8u(z, first ? nul : g->o, q, e, g->sv, g->lb, K, tol, maxit, hh, r2, cnt);
                    TS(6)
#ifdef SINGLE
#define Q_(r) (q + (c + (r)) * CH)
#define T_(l) (tp[l] + to + c)
                    { REAL *const *tp = g->tp; const int64_t to = g->to;
                      if (K <= 4) {
                        const V r0 = LD(q), r1 = LD(q + CH), r2 = LD(q + 2 * CH), r3 = LD(q + 3 * CH), t0 = P(unpacklo)(r0, r1), t1 = P(unpackhi)(r0, r1), t2 = P(unpacklo)(r2, r3), t3 = P(unpackhi)(r2, r3);
                        const V s0 = P(shuffle)(t0, t2, 0x44), s1 = P(shuffle)(t0, t2, 0xEE), s2 = P(shuffle)(t1, t3, 0x44), s3 = P(shuffle)(t1, t3, 0xEE);
#define PAIR(l, s) _mm_storeu_ps(tp[l] + to, _mm256_castps256_ps128(s)); _mm_storeu_ps(tp[l + 4] + to, _mm256_extractf128_ps(s, 1));
                        PAIR(0, s0) PAIR(1, s1) PAIR(2, s2) PAIR(3, s3)
                      } else for (int64_t c = 0; c < Kp; c += 8) TRANS(Q_, T_) }
#else
                    for (int r = 0; r < CH; r++) { REAL *t = g->tp[r] + g->to; for (int64_t c = 0; c < K; c++) t[c] = q[c * CH + r]; }
#endif
                } else {                                            /* one equation at a time; zr, er: the rows of the group as rows */
                    REAL *zr = zr_, *er = q, *qr = zr + CH * Kp, *f_ = qr + Kp;
                    if (mode < 3) for (int64_t c = 0; c < K; c++) for (int r = 0; r < CH; r++) zr[r * Kp + c] = z[c * CH + r];
                    for (int r = 0; r < CH; r++) {
                        REAL *zz = zr + r * Kp, *ee = er + r * Kp, *t = g->tp[r] + g->to;
                        if (id[r] == n) { memset(ee, 0, sizeof(REAL) * Kp); hh[r] = r2[r] = 0; continue; }
                        if (mode < 3) for (int l = 0; l < r; l++) { const V v = S1(Cm[l * 8 + r]); for (int64_t c = 0; c < Kp; c += VL) ST(zz + c, FN(v, LD(er + l * Kp + c), LD(zz + c))); }
                        else { fwd1(x[r], WJ, 2 * ld, K, ld, zz); const V v = S1(xu[r]); for (int64_t c = 0; c < Kp; c += VL) ST(zz + c, FM(v, LD(cu + c), LD(zz + c))); }
                        if (first) memset(t, 0, sizeof(REAL) * Kp);
                        prox1(zz, t, qr, ee, own[r] * x2[r], g->lb[r], K, tol, maxit, hh + r, r2 + r, cnt); for (int64_t c = 0; c < Kp; c += VL) ST(t + c, LD(qr + c));
                        if (mode == 3) { const V v = S1(own[r]), w = S1(ar * own[r] * xu[r]); for (int64_t c = 0; c < Kp; c += VL) { ST(f_ + c, P(mul)(v, LD(ee + c))); ST(cu + c, FM(w, LD(ee + c), LD(cu + c))); } bwd1(x[r], f_, WJ, 2 * ld, K, ld); }
                    }
#ifdef SINGLE
                    for (int64_t c = 0; c < Kp; c += 8) { const REAL *a_[8]; for (int r = 0; r < 8; r++) a_[r] = er + r * Kp + c; trans(a_, e + c * CH); }
#else
                    for (int r = 0; r < CH; r++) for (int64_t c = 0; c < K; c++) e[c * CH + r] = er[r * Kp + c];
#endif
                    TS(6)
                }
                FV ST(Ln + i * VL, P(max)(P(mul)(LD(hh + i * VL), LD(x2 + i * VL)), P(mul)(S1((REAL)A->mem), LD(g->Lo + i * VL))));
                if (first) {
#ifdef SINGLE
                    { const V o1 = S1(1), sv_ = _mm256_castsi256_ps(_mm256_set1_epi32((int)nren)); REAL a_[64] AL32, b_[64] AL32; const REAL *c_[8]; for (int l = 0; l < 8; l++) c_[l] = a_ + 8 * l;
                      ST(a_, LD(x2)); ST(a_ + 8, LD(xu)); ST(a_ + 16, LD(Ln)); ST(a_ + 24, o1); ST(a_ + 32, LD(g->lb)); ST(a_ + 40, Z0); ST(a_ + 48, sv_); ST(a_ + 56, Z0); trans(c_, b_); for (int r = 0; r < CH; r++) if (id[r] < n) ST(g->rc[r], LD(b_ + 8 * r)); }
#else
                    for (int r = 0; r < CH; r++) if (id[r] < n) *(row_t *)g->rc[r] = (row_t){x2[r], xu[r], Ln[r], 1, g->lb[r], 0, nren, 0};
#endif
                } else {
                    V t = Z0; FV t = P(add)(t, P(sub)(LD(Ln + i * VL), LD(g->Lo + i * VL))); dL = P(add)(dL, t);
#pragma GCC unroll 8
                    for (int r = 0; r < CH; r++) ((row_t *)(g->rp[r] + g->ro))->L = Ln[r];
                }
                TS(7)
                /* the rows of the next group (their gathering does not depend on the results of this one, except for a row met in both: its table row and its L are written above) */
                if (p + CH < p0 + b) prep(&cx, h, p + CH, GROUP(p0 + b - p - CH)); else if (p0 + B < end || open) { const int64_t p1 = p0 + b; prep(&cx, h, p1, GROUP(BLOCK((open ? N : end) - p1))); }
                TS(1)
                if (first) {
                    V t2 = Z0, t3 = Z0, t4 = Z0; FV { const V a_ = LD(x2 + i * VL); t2 = FM(LD(r2 + i * VL), a_, t2); t3 = P(add)(t3, LD(Ln + i * VL)); t4 = P(add)(t4, a_); }
                    sm2 += hsum(t2); sm3 += hsum(t3); sm4 += hsum(t4);
                    if (!A->plain) { REAL hw[CH] AL32; FV ST(hw + i * VL, P(and)(P(cmp)(LD(x2 + i * VL), Z0, _CMP_GT_OQ), LD(hh + i * VL))); for (int r = 0; r < CH; r++) if (id[r] == n) hw[r] = r2[r] = 0; stat8(x, hw, r2, ld, sfs + 2 * ld); }
                }
                /* the steps: W_k -= sum_r g_r e_rk x_r (the part along u kept in c_k), J_k += sum_r e_rk x_r / n */
                if (mode < 3) {
                    const V nn = S1(ni); H4 g4 = HP(setzero)(); const H4 ar4 = HP(set1)(ar); V sq[NV]; FV sq[i] = Z0;
#define COEF(l, s) if (c + l < K) FV { const V ev = LD(e + (c + l) * CH + i * VL), v = FN(ev, LD(own + i * VL), Z0); if (mode == 0) sq[i] = FM(v, v, sq[i]); ST(E2 + (c + l) * CH + i * VL, v); if (!jt) ST(E2 + (K + c + l) * CH + i * VL, P(mul)(ev, nn)); s = FM(v, LD(xu + i * VL), s); }
                    for (int64_t c = 0; c < K; c += 4) {
                        V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0; COEF(0, a0) COEF(1, a1) COEF(2, a2) COEF(3, a3)
                        const H4 su = hsum4x(a0, a1, a2, a3); HP(storeu)(cu + c, HP(fnmadd)(ar4, su, HP(loadu)(cu + c))); g4 = HP(fmadd)(su, su, g4);
                    }
                    REAL gv[4]; HP(storeu)(gv, g4); const double gu = (double)gv[0] + gv[1] + gv[2] + gv[3];
                    if (mode == 0) {                                 /* overlap of the rows of the group: |sum of the steps|^2 / sum |step|^2 in the metric P, the first from the change of W */
                        V s = Z0; FV s = FM(sq[i], LD(x2 + i * VL), s);
                        sm0 += steps8w(x, E2, K, ld, WJ, 2 * ld) - a * gu; sm1 += hsum(s);
                    } else steps8(x, E2, K, ld, WJ, 2 * ld);
                    if (!jt) steps8(x, E2 + K * CH, K, ld, WJ + ld, 2 * ld);      /* W first: the next group waits for it, not for J */
                } else if (!jt) { const V nn = S1(ni); for (int64_t c = 0; c < K * CH; c += VL) ST(E2 + c, P(mul)(nn, LD(e + c))); steps8(x, E2, K, ld, WJ + ld, 2 * ld); }
                { grp_t *t = g; g = h; h = t; }
                TS(8)
            }
            /* weight of the average over the visits since the last one (each at most 1); the average once every `every` blocks and at the end of a chunk, in the same sweep as the drift of the next block */
            { double f; if (3.0 / (tv + b + 3.0) >= wa) f = (tv + 1) * (tv + 2) * (tv + 3) / ((tv + b + 1) * (tv + b + 2) * (tv + b + 3));      /* product of the 1 - 3 / (t + 3), t = tv + 1 .. tv + b */
              else if (3.0 / (tv + 4.0) <= wa && b == B) f = keepB; else { f = 1; for (int64_t r = 1; r <= b; r++) f *= 1 - fmin(1, fmax(3.0 / (tv + r + 3.0), wa)); }
              tv += b; qa = 1 - (1 - qa) * f; }
            const int av = ++blocks * B % (CH * A->every) == 0 || p0 + B >= end;
            if (p0 + B < end || open) { DRIFT(BLOCK((open ? N : end) - p0 - b)) sweeps(av, usej, jt, WJ, Av, Zs, cu, K, ld, &G, &dr, (REAL)qa, jc); mul += (double)size * (4 + av + jt + 2 * usej); } else { settle(jt, WJ, Av, Zs, cu, K, ld, &G, (REAL)qa, jc); mul += (double)size * (2 + jt); }
            if (av) qa = 0;
            TS(0)
            if (av && grads + p0 + b - pos >= A->grid[k]) {                                /* checkpoints: the first update of the average at or after each of them; the clock stops while it is copied */
                const double s0 = now(); const int64_t kk = k, t_ = grads + p0 + b - pos; int end_ = 0;
                while (k < A->ngrid && t_ >= A->grid[k]) { A->at[k] = t_; A->clock[k++] = s0 - t0 - hold; }
                if (A->snap) for (int64_t l = kk; l < k; l++) { double *S = A->snap + (A->tell ? 0 : l * K * d); for (int64_t c = 0; c < K; c++) for (int64_t j = 0; j < d; j++) S[c * d + j] = (double)Av[c * ld + j] * G.D[j]; }
                A->info[11] = mul + (double)(p0 + b - pos) * VISIT_ + cx.mul + cnt[0] * K * (sizeof(REAL) == 4 ? 22.0 : 26.0);      /* + the row equations: about 22 (single) or 26 (double) multiplications per class and evaluation */
                for (int64_t l = kk; A->tell && !end_ && l < k; l++) end_ = A->tell(t_, A->clock[l]) != 0;
                hold += now() - s0; if (end_ || k >= A->ngrid || (A->tmax > 0 && s0 - t0 - hold > A->tmax)) { grads = t_; goto done; }
            }
        }
        /* multiplications of the chunk (counted, not measured): products K d per visit, steps of W and J 2 K d (K d in the first pass with jt), 28 products per group of eight (modes 1, 2), column sums 3 d and norms 3 d (first pass); sweeps per block */
        mul += (double)cnt_ * VISIT_;
        pos += cnt_; grads += cnt_; Lsum += hsum(dL);            /* sum of the L_i, kept up to date by the visits */
        if (mode == 0 && sm1 > 0) beta = 0.5 * beta + 0.5 * sm0 / sm1;                      /* overlap of the rows of a group, measured */
        if (first) {
            SL += sm3; sx += sm4;
            if (pos >= due && pos < n) {
                /* Scales of all the rows read so far, each time their number has doubled. No second look at the rows: all the L_i are multiplied by ONE number, so that their sum becomes k sum_c M_c hq_c, hq_c = sum_i h_i x_ic^2
                   (added up at the visits), k = sum |x|_P^2 / sum |D x|^2 over the rows read in advance (applied to the rows at the end of the pass); the sums of the step rule in the new metric in the same way (conv = 1). */
                due = 2 * pos; RENEW(pos, 0) nren++; far = 0;
                if (A->plain) { S2 = (S2 + sm2) * rho; curv = SL; sm2 = sm3 = 0; } else if (A->conv) { S2 = G.k * wsum(G.Md, rq, ld); curv = SL; sm2 = sm3 = 0; }
            }
            S2 += sm2; curv += sm3; { const double f = dist(WJ, &G, K, ld); if (f > far) far = f; mul += 2.0 * K * ld; }
            eta = far > 0 ? fmin(A->kappa * far / sqrt(fmax(S2, 1e-300)), LIMIT(fmax(curv / pos, 1e-300))) : START(sx / pos);
        }
        TS(9)
        if (pos == N) {
            if (T == 1) {
                const double Lold = SL / n, c = eta * Lold / A->slope; A->info[6] = eta; A->info[9] = Lold; A->info[5] = c < 1 ? c : 1;
                RENEW(n, 1)
                for (int64_t s = 0; s < nren; s++) for (int64_t j = 0; j < ld; j += VL) { const V a_ = LD(Ds + s * ld + j), b_ = LD(G.D + j); ST(ratio + s * ld + j, P(blendv)(P(div)(b_, a_), Z0, P(cmp)(b_, Z0, _CMP_EQ_OQ))); }
                /* the rows met between the renewals s and s + 1 get the numbers of the renewals after their visit */
                { double f = 1; for (int64_t s = nren - 1; s >= 0; s--) { f *= fac[s + 1]; const REAL g = (REAL)f; double t = 0; for (int64_t i = ren[s]; i < ren[s + 1]; i++) t += AT(i)->L *= g; Lsum += t; } }
                if (A->acc0) for (int64_t i = 0; i < n; i++) acc[i] = (REAL)A->acc0[ord[i]]; else uniforms(acc, n);
            }
            T++; pos = 0;
            const double Lb = Lsum > 0 ? fmax(Lsum / n, 1e-30) : 1; eta = Lsum > 0 ? fmin(A->slope * (A->info[5] + T - 1) / Lb, LIMIT(Lb)) : 0;
            if (T == 2) A->info[10] = Lb;
            /* rule 4: visits of the pass and their order (several tries: a very small data set may have no visit in a pass) */
            for (int tries = 0; tries < 1000 && (N = plan(A, &pl, R, n, Lb, T)) == 0; tries++) { T++; eta = Lsum > 0 ? fmin(A->slope * (A->info[5] + T - 1) / Lb, LIMIT(Lb)) : 0; }      /* a pass without any visit is skipped */
            o = pl.o;
            mul += 14.0 * n; if (A->plan) A->plan(T, N, pl.k1, pl.ex, pl.ex + n, o);
            else if (!A->spread) { int64_t w = 0; for (int64_t i = 0; i < n; i++) { const int c = pl.k1[i]; o[w] = (int32_t)i; o[w + 1] = (int32_t)i; w += c < 2 ? c : 2; if (__builtin_expect(c > 2, 0)) for (int l = 2; l < c; l++) o[w++] = (int32_t)i; } shuffle(o, N); }
            TS(10)
        }
    }
done:
    A->done = k; A->evals = cnt[0]; A->visits = grads; A->info[0] = cnt[1]; A->info[1] = beta; A->info[2] = G.a; A->info[3] = T; A->info[4] = nren - 1; A->info[7] = eta; A->info[8] = Lsum / n; A->info[14] = cnt[2];
    A->info[12] = (double)bytes;                    /* bytes of memory beyond the data (the rows in the precision of the build are in it) */
    free(pl.ex); free(pool); pool = NULL; _mm_setcsr(csr);
}
int64_t gritk_args(void) { return sizeof(args_t); }      /* checked by grit.py against its own description of the arguments */
