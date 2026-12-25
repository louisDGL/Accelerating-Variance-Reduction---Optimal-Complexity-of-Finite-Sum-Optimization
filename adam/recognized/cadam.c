/* Minibatch Adam for softmax regression with a ridge, one core: the loops behind cadam.py (read its docstring first).
   Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), with the two bias corrections moved into scalars as in the last
   paragraph of Section 2 (page 2): alpha_t = alpha sqrt(1 - beta2^t) / (1 - beta1^t), eps_t = eps sqrt(1 - beta2^t).

   The file includes itself twice, with REAL = double and REAL = float. Needs AVX2 and FMA.
   Rows of W kept ("Ke"): 1 for two classes (row 1; row 0 is its opposite, because W starts at 0 and the residuals of the two
   classes are opposite), K otherwise.
   Layouts of W, m, v, the gradient G and the average A:   dense data  Ke x ldw (one class after the other), ldw = d rounded up to 8
                                                          sparse data d x Kp  (one column after the other), Kp = Ke rounded up to 8 (1 if Ke = 1) */
#ifndef REAL
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#define INL static inline __attribute__((always_inline))
#define CH 8                                                /* rows treated together; also the padding of W */
#define ROUND8(x) (((x) + 7) & ~7L)

typedef void (*gemm_t)(char *, char *, int *, int *, int *, void *, void *, int *, void *, int *, void *, void *, int *);
typedef void (*perm_t)(int32_t *);

typedef struct {
    int64_t n, d, K, b, seed;
    const void *X;                                          /* dense rows (REAL), ldx numbers apart; or NULL */
    int64_t ldx;
    const void *val;                                        /* CSR values (REAL) */
    const int32_t *ind;
    const int64_t *ptr;
    const double *Xe, *vale;                                /* the same data in double, for the objective */
    int64_t ldxe;
    const int32_t *y;
    double lam, lr, b1, b2, eps, a, warm, upp;              /* upp: updates per pass seen by the schedule */
    double tau, grow;                                       /* time constant of the average, in passes; passes between two doublings of the batch (0: none) */
    int64_t sched, avg, blas, wait, lazy, unit;             /* wait: idle columns are brought up to date when needed (sparse data) */
    const double *reach;                                    /* lazy variant: probability that a column is in a batch */
    double fstop;                                           /* the run stops when F is at or below this for every iterate looked at */
    double fscreen;
    int64_t eval, maxupd, ngrid;                            /* eval: 0 none, 1 double, 2 single precision when F > fscreen */
    const double *grid;                                     /* rows read at the checkpoints, increasing */
    perm_t perm;                                            /* NULL: generator below */
    gemm_t dgemm, sgemm;
    double *Wout, *Aout;                                    /* K x d, last iterate and its average */
} args_t;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static void *zeros(size_t bytes) {                          /* aligned, huge pages when large */
    size_t al = bytes >= (1u << 21) ? (1u << 21) : 64;
    void *p = NULL;
    bytes = (bytes + al - 1) / al * al;
    if (posix_memalign(&p, al, bytes)) abort();
    if (al > 64) madvise(p, bytes, MADV_HUGEPAGE);
    memset(p, 0, bytes);
    return p;
}

/* Random numbers: wyrand (Wang Yi, public domain); integers below m without bias: Lemire, arXiv:1805.10941, Algorithm 5 (32 bits).
   The array of the previous pass is shuffled again (Fisher-Yates): uniform and independent whatever its content. */
static uint64_t rs;
static uint64_t seed_state(int64_t seed) { return (uint64_t)seed * 0x9e3779b97f4a7c15ull + 0x1234567; }
INL uint64_t wy(void) { rs += 0xa0761d6478bd642full; __uint128_t p = (__uint128_t)rs * (rs ^ 0xe7037ed1a0b428dbull); return (uint64_t)(p >> 64) ^ (uint64_t)p; }
INL uint32_t below(uint32_t r, uint32_t m) {
    uint64_t p = (uint64_t)r * m;
    if (__builtin_expect((uint32_t)p < m, 0)) { uint32_t t = -m % m; while ((uint32_t)p < t) p = (uint64_t)(uint32_t)wy() * m; }
    return p >> 32;
}
static void shuffle(int32_t *p, int64_t n) {
    for (int64_t i = n - 1; i > 0; i -= 2) {
        uint64_t r = wy();
        uint32_t j = below((uint32_t)r, i + 1);
        int32_t s = p[i]; p[i] = p[j]; p[j] = s;
        if (i > 1) { j = below(r >> 32, i); s = p[i - 1]; p[i - 1] = p[j]; p[j] = s; }
    }
}

/* the m-th permutation of a run (check) */
void permutation(int64_t seed, int32_t *p, int64_t n, int64_t m) {
    rs = seed_state(seed);
    for (int64_t i = 0; i < n; i++) p[i] = i;
    while (m--) shuffle(p, n);
}

/* Steps of the updates t0 .. t0 + cnt - 1 (t = updates already made), bias corrections included. Returns how many are before the horizon. */
enum { INV = -1, CONST, SQRT, EXP, COS, LIN };              /* from COS on: the run ends at the horizon */
static int64_t steps(const args_t *A, double upp, int64_t made, int64_t t0, int64_t cnt, double *lr, double *ep) {   /* t0: place in the schedule, in updates of 1/upp pass; made: updates already made */
    double T = A->a * upp, x = 0, c = 0, s = 0, rc = 0, rs_ = 0, p1 = pow(A->b1, made), p2 = pow(A->b2, made);
    int64_t live = cnt;
    if (A->sched == EXP) { x = pow(A->a, t0 / upp); rc = pow(A->a, 1 / upp); }
    if (A->sched == COS) { c = cos(M_PI * t0 / T); s = sin(M_PI * t0 / T); rc = cos(M_PI / T); rs_ = sin(M_PI / T); }
    for (int64_t i = 0; i < cnt; i++) {
        double t = t0 + i, l = A->lr;
        switch (A->sched) {
        case SQRT: l /= sqrt(made + i + 1.0); break;
        case INV: l /= 1 + t / T; break;
        case EXP: l *= x; x *= rc; break;
        case COS: l *= 0.5 * (1 + c); x = c * rc - s * rs_; s = s * rc + c * rs_; c = x; break;
        case LIN: l *= 1 - t / T; break;
        }
        if (A->sched >= COS && t >= T * (1 - 1e-14)) { live = i; break; }
        if (A->warm > 0 && (t + 1) < A->warm * upp) l *= (t + 1) / (A->warm * upp);
        p1 *= A->b1; p2 *= A->b2;
        if (p1 < 1e-18) p1 = 0;
        if (p2 < 1e-18) p2 = 0;
        double q = p2 ? sqrt(1 - p2) : 1.0;
        lr[i] = l * q / (1 - p1);
        ep[i] = A->eps * q;
    }
    return live;
}

/* Conversions, counted as preparation of the data. */
void to_float(const double *x, int64_t n, int64_t d, float *out, int64_t ld) {
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < d; j++) out[i * ld + j] = x[i * d + j];
        for (int64_t j = d; j < ld; j++) out[i * ld + j] = 0;
    }
}
#define TO_CSR(name, R) int64_t name(const double *x, int64_t n, int64_t d, R *val, int32_t *ind, int64_t *ptr) { \
    int64_t c = 0; ptr[0] = 0; \
    for (int64_t i = 0; i < n; i++) { \
        const double *r = x + i * d; int64_t j = 0; \
        for (; j + 4 <= d; j += 4) \
            for (int m = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(r + j), _mm256_setzero_pd(), _CMP_NEQ_UQ)); m; m &= m - 1) { \
                int64_t q = j + __builtin_ctz(m); val[c] = r[q]; ind[c++] = q; } \
        for (; j < d; j++) if (r[j] != 0) { val[c] = r[j]; ind[c++] = j; } \
        ptr[i + 1] = c; } \
    return c; }
TO_CSR(to_csr_d, double)
TO_CSR(to_csr_s, float)

#define CAT_(a, b) a##_##b
#define CAT(a, b) CAT_(a, b)
#define REAL double
#define N(f) CAT(f, d)
#define V __m256d
#define VL 4
#define P(op) _mm256_##op##_pd
#include "cadam.c"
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
#include "cadam.c"

#else  /* ------------------------------------------------------------------ the part compiled for each precision */

#define S1 P(set1)
#define LD P(loadu)
#define ST P(storeu)

/* exp(x) for |x| <= 700 (double), 86 (float): x = k log 2 + r, minimax polynomial of exp on |r| <= log(2)/2 (own fit, Lawson's
   iteration in long double: relative error 2.1e-16 for degree 10, 1.9e-9 for degree 6, before rounding). */
#ifndef SINGLE
INL V N(vexp)(V x) {
    V k = P(round)(P(mul)(x, S1(1.4426950408889634)), 8);
    V r = P(fnmadd)(k, S1(1.90821492927058770002e-10), P(fnmadd)(k, S1(6.93147180369123816490e-01), x)), p = S1(2.748836060143443767e-07);
    static const double c[10] = {1.0, 1.0000000000000064459e+00, 4.9999999999997282323e-01, 1.6666666666557655194e-01, 4.1666666668428505783e-02,
        8.3333333846953608875e-03, 1.3888888498665703827e-03, 1.9841171347339172349e-04, 2.4801918036670990732e-05, 2.7639783565121895811e-06};
    for (int i = 9; i >= 0; i--) p = P(fmadd)(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(P(add)(k, S1(6755399441055744.0))), _mm256_set1_epi64x(1023)), 52);
    return P(mul)(p, _mm256_castsi256_pd(e));
}
#define EMAX 700.0
#else
INL V N(vexp)(V x) {
    V k = P(round)(P(mul)(x, S1(1.44269504f)), 8);
    V r = P(fnmadd)(k, S1(-2.12194440e-4f), P(fnmadd)(k, S1(0.693359375f), x)), p = S1(1.3836831538e-03f);
    static const float c[6] = {1.0f, 1.0000000363e+00f, 4.9999992075e-01f, 1.6666420072e-01f, 4.1668226264e-02f, 8.3748240340e-03f};
    for (int i = 5; i >= 0; i--) p = P(fmadd)(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return P(mul)(p, _mm256_castsi256_ps(e));
}
#undef EMAX
#define EMAX 86.0
#endif

/* sums of the lanes of four vectors, written at z[0..3] */
INL void N(hsum4)(V a, V b, V c, V e, REAL *z) {
#ifndef SINGLE
    V s = P(hadd)(a, b), t = P(hadd)(c, e);
    ST(z, P(add)(_mm256_permute2f128_pd(s, t, 0x20), _mm256_permute2f128_pd(s, t, 0x31)));
#else
    V s = P(hadd)(P(hadd)(a, b), P(hadd)(c, e));
    _mm_storeu_ps(z, _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
#endif
}

/* Kernels of the dense products. z[c CH + r] = x_r . w_c, and G_c += sum_r R[c CH + r] x_r. All the sums stay in registers (written out by hand:
   gcc 11 keeps part of them in memory when they form an array). */
#define FM P(fmadd)
#define Z0 P(setzero)()
static void N(fwd81)(const REAL *const *x, const REAL *w, int64_t d, REAL *z) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *x4 = x[4], *x5 = x[5], *x6 = x[6], *x7 = x[7];
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, a4 = Z0, a5 = Z0, a6 = Z0, a7 = Z0;
    for (int64_t j = 0; j < d; j += VL) {
        V u = LD(w + j);
        a0 = FM(u, LD(x0 + j), a0); a1 = FM(u, LD(x1 + j), a1); a2 = FM(u, LD(x2 + j), a2); a3 = FM(u, LD(x3 + j), a3);
        a4 = FM(u, LD(x4 + j), a4); a5 = FM(u, LD(x5 + j), a5); a6 = FM(u, LD(x6 + j), a6); a7 = FM(u, LD(x7 + j), a7);
    }
    N(hsum4)(a0, a1, a2, a3, z); N(hsum4)(a4, a5, a6, a7, z + 4);
}
static void N(bwd81)(const REAL *const *x, const REAL *R, int64_t d, REAL *G) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *x4 = x[4], *x5 = x[5], *x6 = x[6], *x7 = x[7];
    V r0 = S1(R[0]), r1 = S1(R[1]), r2 = S1(R[2]), r3 = S1(R[3]), r4 = S1(R[4]), r5 = S1(R[5]), r6 = S1(R[6]), r7 = S1(R[7]);
    for (int64_t j = 0; j < d; j += VL) {
        V g = FM(r0, LD(x0 + j), LD(G + j)), h = P(mul)(r1, LD(x1 + j));     /* two sums: shorter chains */
        g = FM(r2, LD(x2 + j), g); h = FM(r3, LD(x3 + j), h); g = FM(r4, LD(x4 + j), g); h = FM(r5, LD(x5 + j), h);
        g = FM(r6, LD(x6 + j), g); h = FM(r7, LD(x7 + j), h);
        ST(G + j, P(add)(g, h));
    }
}
static void N(fwd43)(const REAL *const *x, const REAL *w, int64_t ldw, int64_t d, REAL *z) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *v = w + ldw, *u = w + 2 * ldw;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0, c0 = Z0, c1 = Z0, c2 = Z0, c3 = Z0;
    for (int64_t j = 0; j < d; j += VL) {
        V p = LD(w + j), q = LD(v + j), r = LD(u + j), s;
        s = LD(x0 + j); a0 = FM(p, s, a0); b0 = FM(q, s, b0); c0 = FM(r, s, c0);
        s = LD(x1 + j); a1 = FM(p, s, a1); b1 = FM(q, s, b1); c1 = FM(r, s, c1);
        s = LD(x2 + j); a2 = FM(p, s, a2); b2 = FM(q, s, b2); c2 = FM(r, s, c2);
        s = LD(x3 + j); a3 = FM(p, s, a3); b3 = FM(q, s, b3); c3 = FM(r, s, c3);
    }
    N(hsum4)(a0, a1, a2, a3, z); N(hsum4)(b0, b1, b2, b3, z + CH); N(hsum4)(c0, c1, c2, c3, z + 2 * CH);
}
static void N(fwd42)(const REAL *const *x, const REAL *w, int64_t ldw, int64_t d, REAL *z) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *v = w + ldw;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0;
    for (int64_t j = 0; j < d; j += VL) {
        V p = LD(w + j), q = LD(v + j), s;
        s = LD(x0 + j); a0 = FM(p, s, a0); b0 = FM(q, s, b0);
        s = LD(x1 + j); a1 = FM(p, s, a1); b1 = FM(q, s, b1);
        s = LD(x2 + j); a2 = FM(p, s, a2); b2 = FM(q, s, b2);
        s = LD(x3 + j); a3 = FM(p, s, a3); b3 = FM(q, s, b3);
    }
    N(hsum4)(a0, a1, a2, a3, z); N(hsum4)(b0, b1, b2, b3, z + CH);
}
static void N(bwd42)(const REAL *const *x, const REAL *R, int64_t d, REAL *G, int64_t ldw) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    REAL *H = G + ldw;
    V r0 = S1(R[0]), r1 = S1(R[1]), r2 = S1(R[2]), r3 = S1(R[3]), q0 = S1(R[CH]), q1 = S1(R[CH + 1]), q2 = S1(R[CH + 2]), q3 = S1(R[CH + 3]);
    for (int64_t j = 0; j < d; j += VL) {
        V s = LD(x0 + j), g = FM(r0, s, LD(G + j)), h = FM(q0, s, LD(H + j));
        s = LD(x1 + j); g = FM(r1, s, g); h = FM(q1, s, h);
        s = LD(x2 + j); g = FM(r2, s, g); h = FM(q2, s, h);
        s = LD(x3 + j); g = FM(r3, s, g); h = FM(q3, s, h);
        ST(G + j, g); ST(H + j, h);
    }
}
static void N(bwd41)(const REAL *const *x, const REAL *R, int64_t d, REAL *G) {
    const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    V r0 = S1(R[0]), r1 = S1(R[1]), r2 = S1(R[2]), r3 = S1(R[3]);
    for (int64_t j = 0; j < d; j += VL)
        ST(G + j, FM(r3, LD(x3 + j), FM(r2, LD(x2 + j), FM(r1, LD(x1 + j), FM(r0, LD(x0 + j), LD(G + j))))));
}

/* Eight rows, K classes. Long rows are cut in pieces of DB numbers, so that the rows and the classes in use stay in the first cache. */
#define DB (4096 / (int64_t)sizeof(REAL))
static void N(fwd_all)(const REAL *const *x, const REAL *W, int64_t ldw, int64_t K, int64_t d, REAL *z) {
    if (K == 1) { N(fwd81)(x, W, d, z); return; }
    if (d > DB + DB / 2) {
        REAL t[K * CH];
        const REAL *q[CH];
        memset(z, 0, sizeof(REAL) * K * CH);
        for (int64_t j = 0; j < d; j += DB) {
            for (int r = 0; r < CH; r++) q[r] = x[r] + j;
            N(fwd_all)(q, W + j, ldw, K, d - j < DB ? d - j : DB, t);
            for (int64_t k = 0; k < K * CH; k++) z[k] += t[k];
        }
        return;
    }
    for (int h = 0; h < CH; h += 4) {
        int64_t k = 0;
        for (; K - k >= 5 || K - k == 3; k += 3) N(fwd43)(x + h, W + k * ldw, ldw, d, z + k * CH + h);
        for (; k < K; k += 2) N(fwd42)(x + h, W + k * ldw, ldw, d, z + k * CH + h);
    }
}
static void N(bwd_all)(const REAL *const *x, const REAL *R, int64_t K, int64_t d, REAL *G, int64_t ldw) {
    if (K == 1) { N(bwd81)(x, R, d, G); return; }
    if (d > DB + DB / 2) {
        const REAL *q[CH];
        for (int64_t j = 0; j < d; j += DB) {
            for (int r = 0; r < CH; r++) q[r] = x[r] + j;
            N(bwd_all)(q, R, K, d - j < DB ? d - j : DB, G + j, ldw);
        }
        return;
    }
    for (int h = 0; h < CH; h += 4) {
        int64_t k = 0;
        for (; k + 1 < K; k += 2) N(bwd42)(x + h, R + k * CH + h, d, G + k * ldw, ldw);
        if (k < K) N(bwd41)(x + h, R + k * CH + h, d, G + k * ldw);
    }
}
#undef DB

/* residuals in place of the scores z[k ld + i], i < m (a multiple of 8): softmax minus indicator; two classes: 1/(1 + exp(-2 z)) - y */
INL void N(resid)(REAL *z, int64_t K, int64_t ld, int64_t m, const int32_t *lab, int nlab) {
    for (int64_t i = 0; i < m; i += VL) {
        if (K == 1) {
            V t = P(mul)(LD(z + i), S1(-2));
            t = P(max)(S1(-EMAX), P(min)(S1(EMAX), t));
            ST(z + i, P(div)(S1(1), P(add)(S1(1), N(vexp)(t))));
        } else {
            V m_ = LD(z + i), s = P(setzero)();
            for (int64_t k = 1; k < K; k++) m_ = P(max)(m_, LD(z + k * ld + i));
            for (int64_t k = 0; k < K; k++) {
                V e = N(vexp)(P(max)(S1(-EMAX), P(sub)(LD(z + k * ld + i), m_)));
                s = P(add)(s, e);
                ST(z + k * ld + i, e);
            }
            s = P(div)(S1(1), s);
            for (int64_t k = 0; k < K; k++) ST(z + k * ld + i, P(mul)(s, LD(z + k * ld + i)));
        }
    }
    if (K == 1) for (int i = 0; i < nlab; i++) z[i] -= lab[i];
    else for (int i = 0; i < nlab; i++) z[lab[i] * ld + i] -= 1;
}

/* One Adam update of the entries 0 .. m - 1 (multiple of VL). G: sum of the gradients of the rows, set back to zero; NULL: no row (only
   the ridge). A: average, or NULL. plain: divisions and square roots of the processor; otherwise approximations refined by Newton steps:
   double: from single precision, relative error of 1 / (sqrt(v) + eps) about 1e-14, at worst 1.5e-8 where sqrt(v) is near eps
   (used for eps <= 1e-8 only); float: from the 12-bit approximations, a few 1e-7. */
typedef struct { V ib, lam, b1, c1, b2, c2, lr, ep, wa; } N(con);
INL void N(upd)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t n, const N(con) *C, int hasG, int hasA, int plain) {
    const N(con) c = *C;
#pragma GCC unroll 1
    for (int64_t j = 0; j < n; j += VL) {
        V w = LD(W + j), g = P(mul)(c.lam, w), D, q;
        if (hasG) { g = P(fmadd)(c.ib, LD(G + j), g); ST(G + j, P(setzero)()); }
        V mm = P(fmadd)(c.b1, LD(m + j), P(mul)(c.c1, g)), vv = P(fmadd)(c.b2, LD(v + j), P(mul)(P(mul)(c.c2, g), g));
        ST(m + j, mm); ST(v + j, vv);
        if (plain) {
            w = P(fnmadd)(c.lr, P(div)(mm, P(add)(P(sqrt)(vv), c.ep)), w);
        } else {
#ifndef SINGLE
            __m128 s0 = _mm_sqrt_ps(_mm256_cvtpd_ps(vv));
            V s = _mm256_cvtps_pd(s0);
            q = _mm256_cvtps_pd(_mm_div_ps(_mm_set1_ps(1), _mm_add_ps(s0, _mm256_cvtpd_ps(c.ep))));
            s = P(fmadd)(P(fnmadd)(s, s, vv), P(mul)(S1(0.5), q), s);
            D = P(add)(s, c.ep);
            q = P(fmadd)(q, P(fnmadd)(q, D, S1(1)), q);
#else
            V u = P(add)(vv, S1(1e-30f)), r = _mm256_rsqrt_ps(u);
            r = P(mul)(r, P(fnmadd)(P(mul)(P(mul)(S1(0.5f), u), r), r, S1(1.5f)));
            D = P(fmadd)(u, r, c.ep);
            q = _mm256_rcp_ps(D);
            q = P(mul)(q, P(fnmadd)(D, q, S1(2)));
#endif
            w = P(fnmadd)(P(mul)(c.lr, mm), q, w);
        }
        ST(W + j, w);
        if (hasA) { V a = LD(A + j); ST(A + j, P(fmadd)(c.wa, P(sub)(w, a), a)); }
    }
}
static void N(update)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t n, const N(con) *c, int plain) {
    if (plain) { if (A) N(upd)(W, m, v, G, A, n, c, 1, 1, 1); else N(upd)(W, m, v, G, A, n, c, 1, 0, 1); }
    else { if (A) N(upd)(W, m, v, G, A, n, c, 1, 1, 0); else N(upd)(W, m, v, G, A, n, c, 1, 0, 0); }
}
/* the updates i0 .. i1 - 1 of the current pass for entries that no row of these batches touches */
static void N(idle)(REAL *W, REAL *m, REAL *v, REAL *A, int64_t n, N(con) c, const double *lr, const double *ep, int64_t i0, int64_t i1, int plain) {
    for (int64_t i = i0; i < i1; i++) {
        c.lr = S1(lr[i]); c.ep = S1(ep[i]);
        if (plain) { if (A) N(upd)(W, m, v, 0, A, n, &c, 0, 1, 1); else N(upd)(W, m, v, 0, A, n, &c, 0, 0, 1); }
        else { if (A) N(upd)(W, m, v, 0, A, n, &c, 0, 1, 0); else N(upd)(W, m, v, 0, A, n, &c, 0, 0, 0); }
    }
}

/* One sparse row: z (Kp numbers) = sum val W[ind], and G[ind] += val z. nv vectors per column, ns independent sums. */
INL void N(sfwd_)(const REAL *val, const int32_t *ind, int64_t c, const REAL *W, int64_t Kp, REAL *z, int nv, int ns) {
    V a[8];
    int64_t i = 0;
    for (int q = 0; q < nv * ns; q++) a[q] = P(setzero)();
#pragma GCC unroll 1
    for (; i + ns <= c; i += ns)
        for (int s = 0; s < ns; s++) {
            V x = S1(val[i + s]);
            const REAL *w = W + ind[i + s] * Kp;
            for (int q = 0; q < nv; q++) a[s * nv + q] = P(fmadd)(x, LD(w + q * VL), a[s * nv + q]);
        }
#pragma GCC unroll 1
    for (; i < c; i++) for (int q = 0; q < nv; q++) a[q] = P(fmadd)(S1(val[i]), LD(W + ind[i] * Kp + q * VL), a[q]);
    for (int s = 1; s < ns; s++) for (int q = 0; q < nv; q++) a[q] = P(add)(a[q], a[s * nv + q]);
    for (int q = 0; q < nv; q++) ST(z + q * VL, a[q]);
}
static void N(sfwd)(const REAL *val, const int32_t *ind, int64_t c, const REAL *W, int64_t Kp, REAL *z) {
    if (Kp == 1) {
        REAL a[4] = {0, 0, 0, 0};
        int64_t i = 0;
        for (; i + 4 <= c; i += 4) for (int s = 0; s < 4; s++) a[s] += val[i + s] * W[ind[i + s]];
        for (; i < c; i++) a[0] += val[i] * W[ind[i]];
        z[0] = (a[0] + a[1]) + (a[2] + a[3]);
        return;
    }
    int64_t q = 0, nv = Kp / VL;
    for (; nv - q >= 4; q += 4) N(sfwd_)(val, ind, c, W + q * VL, Kp, z + q * VL, 4, 2);
    if (nv - q == 3) N(sfwd_)(val, ind, c, W + q * VL, Kp, z + q * VL, 3, 2);
    if (nv - q == 2) N(sfwd_)(val, ind, c, W + q * VL, Kp, z + q * VL, 2, 4);
    if (nv - q == 1) N(sfwd_)(val, ind, c, W + q * VL, Kp, z + q * VL, 1, 4);
}
INL void N(sbwd_)(const REAL *val, const int32_t *ind, int64_t c, REAL *G, int64_t Kp, const REAL *r, int nv) {
    for (int64_t i = 0; i < c; i++) {
        REAL *g = G + ind[i] * Kp;
        V x = S1(val[i]);
#pragma GCC unroll 4
        for (int q = 0; q < nv; q++) ST(g + q * VL, P(fmadd)(x, LD(r + q * VL), LD(g + q * VL)));
    }
}
static void N(sbwd)(const REAL *val, const int32_t *ind, int64_t c, REAL *G, int64_t Kp, const REAL *r) {
    if (Kp == 1) { REAL x = r[0]; for (int64_t i = 0; i < c; i++) G[ind[i]] += val[i] * x; }
    else if (Kp == VL) N(sbwd_)(val, ind, c, G, Kp, r, 1);
    else if (Kp == 2 * VL) N(sbwd_)(val, ind, c, G, Kp, r, 2);
    else N(sbwd_)(val, ind, c, G, Kp, r, Kp / VL);
}
/* residual of one row, classes side by side */
static void N(resid1)(REAL *z, int64_t K, int64_t Kp, int32_t lab) {
    V m = LD(z), s = P(setzero)();
    REAL t[VL], u = 0;
    for (int64_t k = K; k < Kp; k++) z[k] = -INFINITY;
    for (int64_t k = 0; k < Kp; k += VL) m = P(max)(m, LD(z + k));
    ST(t, m);
    for (int i = 1; i < VL; i++) if (t[i] > t[0]) t[0] = t[i];
    m = S1(t[0]);
    for (int64_t k = 0; k < Kp; k += VL) ST(z + k, N(vexp)(P(max)(S1(-EMAX), P(sub)(LD(z + k), m))));
    for (int64_t k = K; k < Kp; k++) z[k] = 0;
    for (int64_t k = 0; k < Kp; k += VL) s = P(add)(s, LD(z + k));
    ST(t, s);
    for (int i = 0; i < VL; i++) u += t[i];
    for (int64_t k = 0; k < Kp; k += VL) ST(z + k, P(mul)(S1(1 / u), LD(z + k)));
    z[lab] -= 1;
}

/* F at M iterates (layout of the run) in one reading of the data. X or val: the data in the precision of the scores; everything after the scores is
   in double. Logarithms of products of up to 32 numbers between 1 and K. */
static void N(objective_)(const args_t *A, const REAL *X, int64_t ldx, const REAL *val, REAL *const *Ws, int M, double *F) {
    const int64_t n = A->n, d = A->d, K = A->K == 2 ? 1 : A->K, ldw = ROUND8(d), Kp = K == 1 ? 1 : ROUND8(K);
    REAL *z = zeros(sizeof(REAL) * CH * (Kp + 8)), *zero = zeros(sizeof(REAL) * (ldw + 8)), *zr = zeros(sizeof(REAL) * (Kp + 8)), *last = NULL;
    double *u = zeros(8 * CH * (K + 1)), loss[2] = {0, 0}, t[4];
    const int64_t safe = X ? n - 1 - 8 / ldx : 0;            /* from this row on, reading up to a multiple of 8 could leave the array */
    const __m256d one = _mm256_set1_pd(1), low = _mm256_set1_pd(-700), nul = _mm256_setzero_pd();
    __m256d L[2] = {nul, nul}, prod[2] = {one, one};
    if (X) { last = zeros(sizeof(REAL) * ldw * 10); for (int64_t i = safe < 0 ? 0 : safe; i < n; i++) memcpy(last + (i - safe) * ldw, X + i * ldx, sizeof(REAL) * d); }
    for (int64_t i = 0; i < n; i += CH) {
        const int m = n - i < CH ? n - i : CH;
        const int32_t *lab = A->y + i;
        const REAL *x[CH];
        if (X) for (int r = 0; r < CH; r++) x[r] = r >= m ? zero : i + r >= safe ? last + (i + r - safe) * ldw : X + (i + r) * ldx;
        for (int w = 0; w < M; w++) {
            if (X) N(fwd_all)(x, Ws[w], ldw, K, d, z);
            else for (int r = 0; r < m; r++) {
                int64_t p = A->ptr[i + r];
                N(sfwd)(val + p, A->ind + p, A->ptr[i + r + 1] - p, Ws[w], Kp, zr);
                for (int64_t k = 0; k < K; k++) z[k * CH + r] = zr[k];
            }
            if (K == 1) {                                    /* log(1 + exp(u)), u = -2 z if y = 1, 2 z if y = 0 */
                for (int r = 0; r < CH; r++) u[r] = r >= m ? -700 : lab[r] ? -2.0 * z[r] : 2.0 * z[r];
                for (int q = 0; q < CH; q += 4) {
                    __m256d v = _mm256_loadu_pd(u + q);
                    L[w] = _mm256_add_pd(L[w], _mm256_max_pd(v, nul));
                    prod[w] = _mm256_mul_pd(prod[w], _mm256_add_pd(one, vexp_d(_mm256_max_pd(low, _mm256_min_pd(v, _mm256_sub_pd(nul, v))))));
                }
            } else {
                double mx[CH], e[CH];
                for (int64_t k = 0; k < K * CH; k++) u[k] = z[k];
                for (int q = 0; q < CH; q += 4) {
                    __m256d mm = _mm256_loadu_pd(u + q), ss = nul;
                    for (int64_t k = 1; k < K; k++) mm = _mm256_max_pd(mm, _mm256_loadu_pd(u + k * CH + q));
                    for (int64_t k = 0; k < K; k++) ss = _mm256_add_pd(ss, vexp_d(_mm256_max_pd(low, _mm256_sub_pd(_mm256_loadu_pd(u + k * CH + q), mm))));
                    _mm256_storeu_pd(mx + q, mm); _mm256_storeu_pd(e + q, ss);
                }
                for (int r = 0; r < m; r++) loss[w] += mx[r] - u[lab[r] * CH + r];
                for (int r = m; r < CH; r++) e[r] = 1;
                for (int q = 0; q < CH; q += 4) prod[w] = _mm256_mul_pd(prod[w], _mm256_loadu_pd(e + q));
            }
            if ((i / CH) % 16 == 15 || i + CH >= n) {
                _mm256_storeu_pd(t, prod[w]);
                for (int q = 0; q < 4; q++) loss[w] += log(t[q]);
                prod[w] = one;
            }
        }
    }
    for (int w = 0; w < M; w++) {
        double w2 = 0;
        _mm256_storeu_pd(t, L[w]);
        for (int q = 0; q < 4; q++) loss[w] += t[q];
        for (int64_t j = 0, e = X ? K * ldw : ldw * Kp; j < e; j++) w2 += (double)Ws[w][j] * Ws[w][j];
        F[w] = loss[w] / n + 0.5 * A->lam * (K == 1 ? 2 : 1) * w2;
    }
    free(z); free(zero); free(zr); free(last); free(u);
}

/* The run. out: lines [rows, seconds, F of the last iterate, F of the average, updates]. Returns the number of lines; the clock stops during
   the evaluations. status: 0 budget or horizon, 1 target reached, 2 not finite. */
int64_t N(run)(const args_t *A, double *out, int64_t *status) {
    double t0 = now(), clock = 0;
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);                                /* denormal numbers are zero: moments of unused columns shrink to them */
    const int64_t n = A->n, d = A->d, K = A->K == 2 ? 1 : A->K;
    int64_t b = A->b < n ? A->b : n, nupd = (n + b - 1) / b;   /* they change when the batch grows */
    const int dense = A->X != NULL, wait = !dense && A->wait, lazy = !dense && A->lazy, plain0 = A->eps > 1.001e-8 || A->eps <= 0;
    const int64_t ldw = ROUND8(d), Kp = K == 1 ? 1 : ROUND8(K), size = dense ? K * ldw : ldw * Kp;
    int sh = 0;                                              /* wait: a unit is 2^sh columns that move together */
    if (wait) while (((int64_t)1 << sh) * Kp < A->unit && (1 << sh) < 8) sh++;
    if (wait && Kp == 1) while ((1 << sh) < A->unit || (1 << sh) < 8) sh++;
    const int64_t ue = Kp << sh, nu = (ldw + ((int64_t)1 << sh) - 1) >> sh, asize = wait ? nu * ue : size;
    const int plain = plain0 || size < 256;                  /* short arrays: measured, no gain */
    REAL *W = zeros(sizeof(REAL) * asize), *m = zeros(sizeof(REAL) * asize), *v = zeros(sizeof(REAL) * asize), *G = zeros(sizeof(REAL) * asize);
    REAL *Av = A->avg ? zeros(sizeof(REAL) * asize) : NULL, *zero = zeros(sizeof(REAL) * (ldw + 8)), *lastrow = NULL;
    double *We = NULL, *lr = zeros(8 * nupd), *ep = zeros(8 * nupd);
    int32_t *perm = zeros(4 * (n + 1)), *lab, *seen = NULL, *list = NULL, *at = NULL;
    const REAL *X = A->X, *val = A->val;
    const int64_t safe = dense ? n - 1 - 8 / A->ldx : 0;      /* as in objective_ */
    int64_t blk = CH;                                        /* rows per call of the BLAS */
    if (A->blas) { blk = (1 << 18) / (d * sizeof(REAL)); blk = blk < 32 ? 32 : ROUND8(blk); if (blk > ROUND8(b) && !(A->grow > 0)) blk = ROUND8(b); }
    REAL *z = zeros(sizeof(REAL) * (blk + 8) * (Kp + 8)), *buf = A->blas ? zeros(sizeof(REAL) * blk * ldw) : NULL;
    lab = zeros(4 * (blk + 8));
    if (dense) { lastrow = zeros(sizeof(REAL) * ldw * 10); for (int64_t i = safe < 0 ? 0 : safe; i < n; i++) memcpy(lastrow + (i - safe) * ldw, X + i * A->ldx, sizeof(REAL) * d); }
    if (wait || lazy) { seen = zeros(4 * nu); list = zeros(4 * nu); at = zeros(4 * nu); }
    REAL *sub = lazy ? zeros(sizeof(REAL) * 5 * asize) : NULL; /* lazy: the columns of the batch, side by side */
    int32_t *lastt = lazy ? zeros(4 * nu) : NULL;
    if (wait) for (int64_t u = 0; u < nu; u++) at[u] = -1;    /* -1: never touched, all its state is zero */
    for (int64_t i = 0; i < n; i++) perm[i] = i;
    rs = seed_state(A->seed);
    double beta = A->tau * nupd > 1 ? 1 - 1.0 / (A->tau * nupd) : 0, kept = 1;      /* average of the iterates over tau passes; kept: weight left to the start at the beginning of the pass */
    N(con) c = {S1(1.0 / b), S1(A->lam), S1(A->b1), S1(1 - A->b1), S1(A->b2), S1(1 - A->b2), S1(0), S1(0), S1(1 - beta)};
    const int lines = (d * sizeof(REAL) + 63) / 64 < 16 ? (d * sizeof(REAL) + 63) / 64 : 16;
    int64_t t = 0, rows = 0, k = 0, npt = 0, stamp = 0, stop = 0;
    *status = 0;
    while (!stop) {
        if (A->perm) A->perm(perm); else if (b < n) shuffle(perm, n);
        const int64_t pass = rows / n;
        double upp = A->upp;
        int64_t place = t;
        if (A->grow > 0) {
            double f = floor(pass / A->grow + 1e-9);
            b = f > 40 || (double)A->b * pow(2, f) >= n ? n : A->b * (int64_t)pow(2, f);
            nupd = (n + b - 1) / b; upp = nupd; place = pass * nupd;
            beta = A->tau * nupd > 1 ? 1 - 1.0 / (A->tau * nupd) : 0;
            c.ib = S1(1.0 / b); c.wa = S1(1 - beta);
        }
        int64_t live = steps(A, upp, t, place, nupd, lr, ep);
        for (int64_t i = 0; i < live && !stop; i++) {
            const int64_t s0 = i * b, nb = n - s0 < b ? n - s0 : b;
            const int32_t *ix = perm + s0;
            const int64_t left = n - s0;
            c.ib = S1(1.0 / nb); c.lr = S1(lr[i]); c.ep = S1(ep[i]);
            if (dense && !A->blas) {
                for (int64_t r0 = 0; r0 < nb; r0 += CH) {
                    const REAL *x[CH];
                    int mr = nb - r0 < CH ? nb - r0 : CH;
                    for (int r = 0; r < mr; r++) {
                        int32_t e = ix[r0 + r];
                        x[r] = e >= safe ? lastrow + (e - safe) * ldw : X + e * A->ldx;
                        lab[r] = A->y[e];
                        if (r0 + r + 2 * CH < left) {
                            const char *q = (const char *)(X + ix[r0 + r + 2 * CH] * A->ldx);
                            for (int l = 0; l < lines; l++) _mm_prefetch(q + 64 * l, _MM_HINT_T0);
                        }
                    }
                    for (int r = mr; r < CH; r++) x[r] = zero;
                    N(fwd_all)(x, W, ldw, K, d, z);
                    N(resid)(z, K, CH, CH, lab, mr);
                    if (mr < CH) for (int64_t q = 0; q < K; q++) for (int r = mr; r < CH; r++) z[q * CH + r] = 0;
                    N(bwd_all)(x, z, K, d, G, ldw);
                }
                if (ldw > d) for (int64_t q = 0; q < K; q++) for (int64_t j = d; j < ldw; j++) G[q * ldw + j] = 0;   /* end of the next row */
                N(update)(W, m, v, G, Av, size, &c, plain);
            } else if (dense) {
                for (int64_t r0 = 0; r0 < nb; r0 += blk) {
                    int64_t mr = nb - r0 < blk ? nb - r0 : blk;
                    for (int64_t r = 0; r < mr; r++) {
                        int32_t e = ix[r0 + r];
                        memcpy(buf + r * ldw, X + e * A->ldx, sizeof(REAL) * d);
                        lab[r] = A->y[e];
                        if (r0 + r + 4 < left) {
                            const char *q = (const char *)(X + ix[r0 + r + 4] * A->ldx);
                            for (int l = 0; l < lines; l++) _mm_prefetch(q + 64 * l, _MM_HINT_T0);
                        }
                    }
                    int bb = mr, kk = K, dd = d, lb = blk, lw = ldw;
                    REAL one = 1, zer = 0;
                    gemm_t gemm = sizeof(REAL) == 8 ? A->dgemm : A->sgemm;
                    gemm("T", "N", &bb, &kk, &dd, &one, buf, &lw, W, &lw, &zer, z, &lb);
                    N(resid)(z, K, blk, ROUND8(mr), lab, mr);
                    gemm("N", "N", &dd, &kk, &bb, &one, buf, &lw, z, &lb, &one, G, &lw);
                }
                N(update)(W, m, v, G, Av, size, &c, plain);
            } else {
                int64_t nl = 0;
                REAL *Wb = W, *Gb = G;
                if (wait || lazy) {                          /* list of the units of the batch */
                    stamp++;
                    for (int64_t r = 0; r < nb; r++)
                        for (int64_t p = A->ptr[ix[r]], e = A->ptr[ix[r] + 1]; p < e; p++) {
                            int32_t u = A->ind[p] >> sh;
                            if (seen[u] != stamp) { seen[u] = stamp; list[nl++] = u; }
                        }
                }
                if (wait) for (int64_t l = 0; l < nl; l++) {
                    int64_t u = list[l], o = u * ue;
                    if (l + 4 < nl) { int64_t f = list[l + 4] * ue; for (int64_t q = 0; q < ue; q += 64 / sizeof(REAL)) {
                        _mm_prefetch((char *)(W + f + q), _MM_HINT_T0); _mm_prefetch((char *)(m + f + q), _MM_HINT_T0); _mm_prefetch((char *)(v + f + q), _MM_HINT_T0); } }
                    if (at[u] >= 0) N(idle)(W + o, m + o, v + o, Av ? Av + o : NULL, ue, c, lr, ep, at[u], i, plain);
                }
                for (int64_t r0 = 0; r0 < nb; r0 += CH) {     /* eight rows: scores, residuals, gradient */
                    const int mr = nb - r0 < CH ? nb - r0 : CH;
                    for (int r = 0; r < mr; r++) {
                        int32_t e = ix[r0 + r];
                        int64_t p = A->ptr[e], cnt = A->ptr[e + 1] - p;
                        if (r0 + r + CH < left) {
                            int64_t f = A->ptr[ix[r0 + r + CH]], g = A->ptr[ix[r0 + r + CH] + 1];
                            g = g - f > 128 ? f + 128 : g;
                            for (; f < g; f += 8) { _mm_prefetch((char *)(val + f), _MM_HINT_T0); if (!(f & 8)) _mm_prefetch((char *)(A->ind + f), _MM_HINT_T0); }
                        }
                        lab[r] = A->y[e];
                        N(sfwd)(val + p, A->ind + p, cnt, Wb, Kp, z + r * Kp);
                        if (K > 1) N(resid1)(z + r * Kp, K, Kp, lab[r]);
                    }
                    if (K == 1) N(resid)(z, 1, CH, CH, lab, mr);
                    for (int r = 0; r < mr; r++) { int64_t p = A->ptr[ix[r0 + r]]; N(sbwd)(val + p, A->ind + p, A->ptr[ix[r0 + r] + 1] - p, Gb, Kp, z + r * Kp); }
                }
                if (wait) for (int64_t l = 0; l < nl; l++) {
                    int64_t u = list[l], o = u * ue;
                    N(update)(W + o, m + o, v + o, G + o, Av ? Av + o : NULL, ue, &c, plain);
                    at[u] = i + 1;
                } else if (lazy) {
                    int64_t w = ROUND8(nl * Kp);
                    REAL *s[4] = {sub, sub + w, sub + 2 * w, sub + 3 * w}, *f[4] = {W, m, v, G};
                    for (int q = 0; q < 4; q++) memset(s[q] + nl * Kp, 0, sizeof(REAL) * (w - nl * Kp));
                    for (int64_t l = 0; l < nl; l++) {       /* the ridge is divided by the probability of the column: put in G */
                        int64_t o = list[l] * Kp;
                        REAL q = nb * A->lam / A->reach[list[l]];
                        for (int64_t h = 0; h < Kp; h++) {
                            s[0][l * Kp + h] = W[o + h]; s[1][l * Kp + h] = m[o + h]; s[2][l * Kp + h] = v[o + h];
                            s[3][l * Kp + h] = G[o + h] + q * W[o + h]; G[o + h] = 0;
                        }
                        if (Av) {                            /* the column was constant since its last update */
                            REAL q0 = pow(beta, t - lastt[list[l]]);
                            for (int64_t h = 0; h < Kp; h++) Av[o + h] = W[o + h] + q0 * (Av[o + h] - W[o + h]);
                            lastt[list[l]] = t;
                        }
                    }
                    c.lam = S1(0);
                    N(update)(s[0], s[1], s[2], s[3], NULL, w, &c, plain);
                    for (int q = 0; q < 3; q++) for (int64_t l = 0; l < nl; l++) for (int64_t h = 0; h < Kp; h++) f[q][list[l] * Kp + h] = s[q][l * Kp + h];
                } else N(update)(W, m, v, G, Av, size, &c, plain);
            }
            t++; rows += nb;
            const int due = k < A->ngrid && rows >= A->grid[k], end = t >= A->maxupd || (A->ngrid && rows >= A->grid[A->ngrid - 1]) || (i + 1 == live && live < nupd);
            /* the horizon may fall exactly at the end of a pass */
            const int over = end || (i + 1 == nupd && A->sched >= COS && place + i + 1 >= A->a * upp * (1 - 1e-14));
            if (wait && (due || over || i + 1 == nupd)) {     /* bring every unit up to date */
                for (int64_t u = 0; u < nu; u++) if (at[u] >= 0) {
                    int64_t o = u * ue;
                    if (at[u] < i + 1) N(idle)(W + o, m + o, v + o, Av ? Av + o : NULL, ue, c, lr, ep, at[u], i + 1, plain);
                    at[u] = i + 1 == nupd ? 0 : i + 1;
                }
            }
            if (lazy && Av && (due || over)) for (int64_t u = 0; u < nu; u++) {
                REAL q0 = pow(beta, t - lastt[u]);
                for (int64_t h = 0; h < Kp; h++) Av[u * Kp + h] = W[u * Kp + h] + q0 * (Av[u * Kp + h] - W[u * Kp + h]);
                lastt[u] = t;
            }
            if (due || over) {
                clock += now() - t0;
                double F = NAN, Fa = NAN;
                if (A->eval) {
                    if (!We) We = zeros(16 * asize);
                    const double q = 1 / (1 - kept * pow(beta, i + 1));
                    double Fs[2] = {NAN, NAN}, *Ws[2] = {We, We + asize};
                    int need = 1;
                    if (sizeof(REAL) == 4 && A->eval == 2) { /* tuning: scores in single precision while F is far above the reference */
                        REAL *Wr[2] = {W, (REAL *)We};
                        if (Av) for (int64_t j = 0; j < size; j++) Wr[1][j] = q * Av[j];
                        N(objective_)(A, X, A->ldx, val, Wr, Av ? 2 : 1, Fs);
                        need = !(Fs[0] > A->fscreen && (!Av || Fs[1] > A->fscreen));
                    }
                    if (need) {
                        for (int64_t j = 0; j < size; j++) We[j] = W[j];
                        if (Av) for (int64_t j = 0; j < size; j++) Ws[1][j] = q * Av[j];
                        objective__d(A, A->Xe, A->ldxe, A->vale, Ws, Av ? 2 : 1, Fs);
                    }
                    F = Fs[0]; Fa = Fs[1];
                    if (!isfinite(F)) { *status = 2; stop = 1; }
                    if ((F <= A->fstop || A->avg == 2) && (!Av || Fa <= A->fstop)) { *status = 1; stop = 1; }
                }
                double *o = out + 5 * npt++;
                o[0] = rows; o[1] = clock; o[2] = F; o[3] = Fa; o[4] = t;
                while (k < A->ngrid && rows >= A->grid[k]) k++;
                if (over) stop = 1;
                t0 = now();
            }
            if (stop || i + 1 == live) kept *= pow(beta, i + 1);
        }
        if (live == 0) stop = 1;
    }
    for (int w = 0; w < 2; w++) {
        double *o = w ? A->Aout : A->Wout, q = w ? 1 / (1 - kept) : 1;
        const REAL *f = w ? Av : W;
        if (!o || !f) continue;
        for (int64_t e = 0; e < K; e++) for (int64_t j = 0; j < d; j++) {
            double x = q * (dense ? f[e * ldw + j] : f[j * Kp + e]);
            if (A->K == 2) { o[d + j] = x; o[j] = -x; } else o[e * d + j] = x;
        }
    }
    void *all[] = {W, m, v, G, Av, zero, lastrow, We, lr, ep, perm, lab, seen, list, at, z, buf, sub, lastt};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) free(all[i]);
    _mm_setcsr(csr);
    return npt;
}

#ifndef SINGLE
/* F at a K x d matrix (check) */
double objective(const args_t *A, const double *W0) {
    int64_t d = A->d, K = A->K == 2 ? 1 : A->K, ldw = ROUND8(d), Kp = K == 1 ? 1 : ROUND8(K);
    double *W = zeros(8 * (A->Xe ? K * ldw : ldw * Kp));
    for (int64_t e = 0; e < K; e++) for (int64_t j = 0; j < d; j++) W[A->Xe ? e * ldw + j : j * Kp + e] = W0[(A->K == 2 ? 1 : e) * d + j];
    double F;
    objective__d(A, A->Xe, A->ldxe, A->vale, &W, 1, &F);
    free(W);
    return F;
}
#endif
#endif
