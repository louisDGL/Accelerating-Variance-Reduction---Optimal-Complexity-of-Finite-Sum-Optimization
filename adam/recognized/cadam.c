/* Minibatch Adam for softmax regression with a ridge, one core: the loops behind cadam.py (read its docstring first).
   Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), with the two bias corrections moved into scalars as in the last
   paragraph of Section 2 (page 2): alpha_t = alpha sqrt(1 - beta2^t) / (1 - beta1^t), eps_t = eps sqrt(1 - beta2^t); and its Nesterov form
   (Dozat 2016, NAdam without his schedule of beta1): beta1 m_t / (1 - beta1^(t+1)) + (1 - beta1) g_t / (1 - beta1^t) in place of m_t / (1 - beta1^t).
   The moments are kept as m / (1 - beta1) and v / (1 - beta2), the constants go into alpha_t and eps_t: two multiplications less per number.

   The file includes itself twice, with REAL = double and REAL = float. Needs AVX2 and FMA.
   Rows of W kept ("Ke"): 1 for two classes (row 1; row 0 is its opposite, because W starts at 0 and the residuals of the two
   classes are opposite), K otherwise.
   Layouts of W, m, v, the gradient G and the average A:   dense data  Ke x ldw (one class after the other), ldw = d rounded up to 8
                                                          CSR data    ldw x Kp (one column after the other), Kp = Ke rounded up to 8 (1 if Ke = 1)
   CSR data may have a dense row `base` that is added to every row (columns whose most frequent value is not zero), and, in the metric, a multiple of u.
   Metric: Adam runs on V, W = V (I - cs u u') diag(D); the rows given are those of the variables V, `o` data are those of W, for the objective.
   Both add to the gradient a sum of at most three fixed vectors T_r times numbers gam_r (one per class), known before the update, and need the products
   del_r = W . T_r after it: both are done inside the loop of the update.
   Never write a vector in pieces and read it whole a few instructions later: the processor waits until the pieces are in the cache (15 cycles or more). */
#ifndef REAL
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define INL static inline __attribute__((always_inline))
#define CH 8                                                /* rows treated together; also the padding of W */
#define ROUND8(x) (((x) + 7) & ~7L)
#define GROUP 32                                            /* rows whose scores are computed before their gradient, at most */

typedef void (*gemm_t)(char *, char *, int *, int *, int *, void *, void *, int *, void *, int *, void *, void *, int *);
typedef void (*perm_t)(int32_t *);

typedef struct {
    int64_t n, d, K, b, seed;
    const void *X;                                          /* dense rows (REAL), ldx numbers apart; or NULL */
    int64_t ldx;
    const void *val;                                        /* CSR values (REAL) */
    const int32_t *ind;
    const int64_t *ptr;
    const void *base, *coef;                                /* REAL[ldw], added to every CSR row; REAL[n], multiple of u in a row (metric); or NULL */
    const void *Xo, *valo, *baseo;                          /* the same data in the variables of W (= X, val, base without a metric), for the objective */
    int64_t ldxo;
    const double *Xe, *vale, *basee;                        /* and in double */
    int64_t ldxe;
    const int32_t *y;
    const double *D, *u;                                    /* metric: ldw numbers each, or NULL */
    double cs;
    double lam, lr, b1, b2, eps, a, warm, upp;              /* upp: updates per pass seen by the schedule */
    double tau, grow, limit;                                /* time constant of the average, in passes; passes between two doublings of the batch (0: none); seconds of the run (0: no limit) */
    int64_t sched, avg, blas, wait, lazy, unit, nest, pad;  /* wait: idle columns are brought up to date when needed (sparse data); pad: 16 numbers may be read behind X */
    const double *reach;                                    /* lazy variant: probability that a column is in a batch */
    double fstop;                                           /* the run stops when F is at or below this for every iterate looked at */
    double fscreen;
    int64_t eval, maxupd, ngrid;                            /* eval: 0 none, 1 double, 2 single precision when F > fscreen */
    const double *grid;                                     /* rows read at the checkpoints, increasing */
    perm_t perm;                                            /* NULL: generator below */
    gemm_t dgemm, sgemm;
    double *Wout, *Aout;                                    /* K x d, last iterate and its average */
    double *trace;                                          /* or NULL: for each line of `out`, K x d, the iterate that is looked at (the average if there is one) */
} args_t;

static int64_t cache(int level) {                           /* bytes of the first and second cache */
    int64_t c = sysconf(level == 1 ? _SC_LEVEL1_DCACHE_SIZE : _SC_LEVEL2_CACHE_SIZE);
    return c > 0 ? c : level == 1 ? 32768 : 1 << 20;
}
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

/* Steps of the updates t0 .. t0 + cnt - 1 (t = updates already made), bias corrections and scales of the moments included; cm: weight of m in the Nesterov form (that of g
   is 1). Returns how many are before the horizon. */
enum { INV = -1, CONST, SQRT, EXP, COS, LIN };              /* from COS on: the run ends at the horizon */
static int64_t steps(const args_t *A, double upp, int64_t made, int64_t t0, int64_t cnt, double *lr, double *ep, double *cm) {   /* t0: place in the schedule, in updates of 1/upp pass; made: updates already made */
    double T = A->a * upp, x = 0, c = 0, s = 0, rc = 0, rs_ = 0, p1 = pow(A->b1, made), p2 = pow(A->b2, made);
    const double r2 = 1 / sqrt(1 - A->b2), r1 = (1 - A->b1) * r2;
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
        lr[i] = p1 ? l * q * r1 / (1 - p1) : l * q * r1;
        ep[i] = A->eps * q * r2;
        cm[i] = p1 ? A->b1 * (1 - p1) / (1 - p1 * A->b1) : A->b1;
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
/* the most frequent value of each column among m rows, if it is in more than half of them (vote of Boyer and Moore); otherwise some value */
void majority(const double *x, int64_t n, int64_t d, int64_t m, double *base) {
    int32_t *c = calloc(d, 4);
    m = m < n ? m : n;
    for (int64_t r = 0; r < m; r++) {
        const double *z = x + (r * n / m) * d;
        for (int64_t j = 0; j < d; j++) { if (!c[j]) base[j] = z[j]; c[j] += base[j] == z[j] ? 1 : -1; }
    }
    free(c);
}
/* CSR parts of x - base (base may be NULL) */
#define TO_CSR(name, R) int64_t name(const double *x, int64_t n, int64_t d, const double *base, R *val, int32_t *ind, int64_t *ptr) { \
    int64_t c = 0; ptr[0] = 0; double *z = calloc(d + 8, 8); if (base) memcpy(z, base, 8 * d); \
    for (int64_t i = 0; i < n; i++) { \
        const double *r = x + i * d; int64_t j = 0; \
        for (; j + 4 <= d; j += 4) \
            for (int m = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(r + j), _mm256_loadu_pd(z + j), _CMP_NEQ_UQ)); m; m &= m - 1) { \
                int64_t q = j + __builtin_ctz(m); val[c] = r[q] - z[q]; ind[c++] = q; } \
        for (; j < d; j++) if (r[j] != z[j]) { val[c] = r[j] - z[j]; ind[c++] = j; } \
        ptr[i + 1] = c; } \
    free(z); return c; }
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
#define FM P(fmadd)
#define FN P(fnmadd)
#define Z0 P(setzero)()

/* exp(x) for |x| <= 700 (double), 86 (float): x = k log 2 + r, minimax polynomial of exp on |r| <= log(2)/2 (own fit, Lawson's
   iteration in long double: relative error 2.1e-16 for degree 10, 1.9e-9 for degree 6, before rounding), summed by pairs (short chains). */
#ifndef SINGLE
INL V N(vexp)(V x) {
    const V big = S1(6755399441055744.0), y = FM(x, S1(1.4426950408889634), big), k = P(sub)(y, big);
    const V r = FN(k, S1(1.90821492927058770002e-10), FN(k, S1(6.93147180369123816490e-01), x)), r2 = P(mul)(r, r), r4 = P(mul)(r2, r2);
    V a = FM(S1(1.0000000000000064459e+00), r, S1(1.0)), b = FM(S1(1.6666666666557655194e-01), r, S1(4.9999999999997282323e-01)),
      c = FM(S1(8.3333333846953608875e-03), r, S1(4.1666666668428505783e-02)), e = FM(S1(1.9841171347339172349e-04), r, S1(1.3888888498665703827e-03)),
      f = FM(S1(2.7639783565121895811e-06), r, S1(2.4801918036670990732e-05));
    a = FM(b, r2, a); c = FM(e, r2, c); f = FM(S1(2.748836060143443767e-07), r2, f);
    a = FM(FM(f, r4, c), r4, a);
    return P(mul)(a, _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(y), _mm256_set1_epi64x(1023)), 52)));
}
#define EMAX 700.0
#else
INL V N(vexp)(V x) {
    const V big = S1(12582912.0f), y = FM(x, S1(1.44269504f), big), k = P(sub)(y, big);
    const V r = FN(k, S1(-2.12194440e-4f), FN(k, S1(0.693359375f), x)), r2 = P(mul)(r, r);
    V a = FM(S1(1.0000000363e+00f), r, S1(1.0f)), b = FM(S1(1.6666420072e-01f), r, S1(4.9999992075e-01f)), c = FM(S1(8.3748240340e-03f), r, S1(4.1668226264e-02f));
    a = FM(FM(FM(S1(1.3836831538e-03f), r2, c), r2, b), r2, a);
    return P(mul)(a, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_castps_si256(y), _mm256_set1_epi32(127)), 23)));
}
#undef EMAX
#define EMAX 86.0
#endif
/* two classes: residuals ib (1/(1 + exp(-2 z)) - label) */
INL V N(sig)(V z, V lab, V ib) {
    V t = P(max)(S1(-EMAX), P(min)(S1(EMAX), P(mul)(z, S1(-2))));
    return FN(ib, lab, P(div)(ib, P(add)(S1(1), N(vexp)(t))));
}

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
/* eight numbers that hsum4 has written: in single precision two halves of a vector, read as they were written */
#ifndef SINGLE
#define LDH LD
#else
#define LDH(z) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(z)), _mm_loadu_ps((z) + 4), 1)
#endif

/* Kernels of the dense products. z[c CH + r] = x_r . w_c, and G_c += sum_r R[c CH + r] x_r. All the sums stay in registers (written out by hand:
   gcc 11 keeps part of them in memory when they form an array). */
#define ROWS8 const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *x4 = x[4], *x5 = x[5], *x6 = x[6], *x7 = x[7]
#define ROWS4 const REAL *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3]
static void N(bwd81)(const REAL *const *x, const REAL *R, int64_t d, REAL *G) {
    ROWS8;
    V r0 = S1(R[0]), r1 = S1(R[1]), r2 = S1(R[2]), r3 = S1(R[3]), r4 = S1(R[4]), r5 = S1(R[5]), r6 = S1(R[6]), r7 = S1(R[7]);
    for (int64_t j = 0; j < d; j += VL) {
        V g = P(mul)(r0, LD(x0 + j)), h = P(mul)(r1, LD(x1 + j));             /* two sums: shorter chains */
        g = FM(r2, LD(x2 + j), g); h = FM(r3, LD(x3 + j), h); g = FM(r4, LD(x4 + j), g); h = FM(r5, LD(x5 + j), h);
        g = FM(r6, LD(x6 + j), g); h = FM(r7, LD(x7 + j), h);
        ST(G + j, P(add)(LD(G + j), P(add)(g, h)));
    }
}
/* two classes: eight or four rows, products and residuals r; lab: their labels. (The gradient comes after the products of a whole group of rows: the residuals take 80 cycles
   to come out, and the processor does the next products meanwhile.) */
#ifdef SINGLE
INL void N(labels)(const int32_t *p, V *l) { l[0] = _mm256_cvtepi32_ps(_mm256_srli_epi32(_mm256_loadu_si256((const __m256i *)p), 31)); }      /* the label is the top bit of an entry of the permutation */
#else
INL void N(labels)(const int32_t *p, V *l) {
    __m128i a = _mm_loadu_si128((const __m128i *)p), b = _mm_loadu_si128((const __m128i *)(p + 4));
    l[0] = _mm256_cvtepi32_pd(_mm_srli_epi32(a, 31)); l[1] = _mm256_cvtepi32_pd(_mm_srli_epi32(b, 31));
}
#endif
INL void N(two8)(const REAL *const *x, const int32_t *p, const REAL *w, int64_t d, REAL *r, V ib) {
    ROWS8;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, a4 = Z0, a5 = Z0, a6 = Z0, a7 = Z0, l[2];
    for (int64_t j = 0; j < d; j += VL) {
        V u = LD(w + j);
        a0 = FM(u, LD(x0 + j), a0); a1 = FM(u, LD(x1 + j), a1); a2 = FM(u, LD(x2 + j), a2); a3 = FM(u, LD(x3 + j), a3);
        a4 = FM(u, LD(x4 + j), a4); a5 = FM(u, LD(x5 + j), a5); a6 = FM(u, LD(x6 + j), a6); a7 = FM(u, LD(x7 + j), a7);
    }
    N(labels)(p, l);
#ifdef SINGLE
    V s = P(hadd)(P(hadd)(a0, a1), P(hadd)(a2, a3)), t = P(hadd)(P(hadd)(a4, a5), P(hadd)(a6, a7));
    ST(r, N(sig)(P(add)(_mm256_permute2f128_ps(s, t, 0x20), _mm256_permute2f128_ps(s, t, 0x31)), l[0], ib));
#else
    V s = P(hadd)(a0, a1), t = P(hadd)(a2, a3), p_ = P(hadd)(a4, a5), q = P(hadd)(a6, a7);
    ST(r, N(sig)(P(add)(_mm256_permute2f128_pd(s, t, 0x20), _mm256_permute2f128_pd(s, t, 0x31)), l[0], ib));
    ST(r + 4, N(sig)(P(add)(_mm256_permute2f128_pd(p_, q, 0x20), _mm256_permute2f128_pd(p_, q, 0x31)), l[1], ib));
#endif
}
INL REAL N(sum1)(V a) { REAL t[VL]; ST(t, a); REAL s = 0; for (int i = 0; i < VL; i++) s += t[i]; return s; }
static void N(two4)(const REAL *const *x, const int32_t *p, const REAL *w, int64_t d, REAL *r, V ib) {        /* two sums per row: also for long rows, eight of which leave the first cache */
    ROWS4;
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0;
    const __m128i lab = _mm_srli_epi32(_mm_loadu_si128((const __m128i *)p), 31);
    int64_t j = 0;
    for (; j + 2 * VL <= d; j += 2 * VL) {
        V u = LD(w + j), v = LD(w + j + VL);
        a0 = FM(u, LD(x0 + j), a0); a1 = FM(u, LD(x1 + j), a1); a2 = FM(u, LD(x2 + j), a2); a3 = FM(u, LD(x3 + j), a3);
        b0 = FM(v, LD(x0 + j + VL), b0); b1 = FM(v, LD(x1 + j + VL), b1); b2 = FM(v, LD(x2 + j + VL), b2); b3 = FM(v, LD(x3 + j + VL), b3);
    }
    for (; j < d; j += VL) {
        V u = LD(w + j);
        a0 = FM(u, LD(x0 + j), a0); a1 = FM(u, LD(x1 + j), a1); a2 = FM(u, LD(x2 + j), a2); a3 = FM(u, LD(x3 + j), a3);
    }
    V s = P(hadd)(P(add)(a0, b0), P(add)(a1, b1)), t = P(hadd)(P(add)(a2, b2), P(add)(a3, b3));
#ifdef SINGLE
    s = P(hadd)(s, t);
    s = P(add)(s, _mm256_permute2f128_ps(s, s, 1));
    _mm_storeu_ps(r, _mm256_castps256_ps128(N(sig)(s, _mm256_castps128_ps256(_mm_cvtepi32_ps(lab)), ib)));
#else
    ST(r, N(sig)(P(add)(_mm256_permute2f128_pd(s, t, 0x20), _mm256_permute2f128_pd(s, t, 0x31)), _mm256_cvtepi32_pd(lab), ib));
#endif
}
static void N(two1)(const REAL *x, REAL lab, const REAL *w, int64_t d, REAL *G, V ib) {      /* one row, with its gradient */
    V a = Z0, b = Z0, c = Z0, e = Z0;
    int64_t j = 0;
    for (; j + 4 * VL <= d; j += 4 * VL) {
        a = FM(LD(w + j), LD(x + j), a); b = FM(LD(w + j + VL), LD(x + j + VL), b);
        c = FM(LD(w + j + 2 * VL), LD(x + j + 2 * VL), c); e = FM(LD(w + j + 3 * VL), LD(x + j + 3 * VL), e);
    }
    for (; j < d; j += VL) a = FM(LD(w + j), LD(x + j), a);
    V r = S1(N(sum1)(N(sig)(S1(N(sum1)(P(add)(P(add)(a, b), P(add)(c, e)))), S1(lab), ib)) / VL);
    for (j = 0; j < d; j += VL) ST(G + j, FM(r, LD(x + j), LD(G + j)));
}
static void N(fwd43)(const REAL *const *x, const REAL *w, int64_t ldw, int64_t d, REAL *z) {
    ROWS4;
    const REAL *v = w + ldw, *u = w + 2 * ldw;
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
    ROWS4;
    const REAL *v = w + ldw;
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
    ROWS4;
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
    ROWS4;
    V r0 = S1(R[0]), r1 = S1(R[1]), r2 = S1(R[2]), r3 = S1(R[3]);
    for (int64_t j = 0; j < d; j += VL)
        ST(G + j, FM(r3, LD(x3 + j), FM(r2, LD(x2 + j), FM(r1, LD(x1 + j), FM(r0, LD(x0 + j), LD(G + j))))));
}

/* Up to eight rows (mr; 4 or fewer cost half), K > 2 classes. */
static void N(fwd_all)(const REAL *const *x, int mr, const REAL *W, int64_t ldw, int64_t K, int64_t d, REAL *z) {
    for (int h = 0; h < mr; h += 4) {
        int64_t k = 0;
        for (; K - k >= 5 || K - k == 3; k += 3) N(fwd43)(x + h, W + k * ldw, ldw, d, z + k * CH + h);
        for (; k < K; k += 2) N(fwd42)(x + h, W + k * ldw, ldw, d, z + k * CH + h);
    }
}
static void N(bwd_all)(const REAL *const *x, int mr, const REAL *R, int64_t K, int64_t d, REAL *G, int64_t ldw) {
    for (int h = 0; h < mr; h += 4) {
        int64_t k = 0;
        for (; k + 1 < K; k += 2) N(bwd42)(x + h, R + k * CH + h, d, G + k * ldw, ldw);
        if (k < K) N(bwd41)(x + h, R + k * CH + h, d, G + k * ldw);
    }
}
/* A group of mr rows (pointers x, padded with rows of zeros up to a multiple of 8): scores z[8 K g + 8 k + r] (row 8 g + r). Rows longer than 1.5 db are cut in pieces of db numbers:
   the pieces of W and of eight rows stay in the first cache while the whole group goes over them. */
static int64_t N(piece)(int64_t K) {
    static int64_t l1 = 0;
    if (!l1) l1 = cache(1);
    int64_t q = l1 * 5 / 8 / (K * (int64_t)sizeof(REAL)), h = 2048 / (int64_t)sizeof(REAL);
    q = (q < h ? q : h) & ~15L;
    return q < 64 ? 64 : q;
}
static void N(scores)(const REAL *const *x, int64_t mr, const REAL *W, int64_t ldw, int64_t K, int64_t d, REAL *z) {
    const int64_t db = N(piece)(K);
    if (d <= db + db / 2) { for (int64_t g = 0; g < mr; g += CH) N(fwd_all)(x + g, mr - g < CH ? mr - g : CH, W, ldw, K, d, z + g * K); return; }
    REAL t[K * CH];
    const REAL *q[CH];
    memset(t, 0, sizeof(t));
    memset(z, 0, sizeof(REAL) * K * ROUND8(mr));
    for (int64_t j = 0; j < d; j += db) for (int64_t g = 0; g < mr; g += CH) {
        const int m = mr - g < CH ? mr - g : CH;
        for (int r = 0; r < CH; r++) q[r] = x[g + r] + j;
        N(fwd_all)(q, m, W + j, ldw, K, d - j < db ? d - j : db, t);
        for (int64_t k = 0; k < K * CH; k += VL) ST(z + g * K + k, P(add)(LD(z + g * K + k), LDH(t + k)));       /* rows that do not exist: anything, cleared later */
    }
}
static void N(gradient)(const REAL *const *x, int64_t mr, const REAL *R, int64_t K, int64_t d, REAL *G, int64_t ldw) {
    const int64_t db = N(piece)(K);
    if (d <= db + db / 2) { for (int64_t g = 0; g < mr; g += CH) N(bwd_all)(x + g, mr - g < CH ? mr - g : CH, R + g * K, K, d, G, ldw); return; }
    const REAL *q[CH];
    for (int64_t j = 0; j < d; j += db) for (int64_t g = 0; g < mr; g += CH) {
        for (int r = 0; r < CH; r++) q[r] = x[g + r] + j;
        N(bwd_all)(q, mr - g < CH ? mr - g : CH, R + g * K, K, d - j < db ? d - j : db, G + j, ldw);
    }
}

/* Short rows, several classes: VL rows are turned into d vectors, one per column, T[j VL + r] = x_r[j] ("strip"): scores and residuals come out as whole vectors and no number is
   padded; the gradient keeps VL partial sums per coefficient (GV), added up once per batch (`fold`). */
static void N(turn)(const REAL *const *x, int64_t d, REAL *T) {
#ifdef SINGLE
#define TWO(a, b) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(a)), _mm_loadu_ps(b), 1)
    for (int64_t j = 0; j < d; j += 8, T += 64) for (int h = 0; h < 8; h += 4) {
        const V a = TWO(x[0] + j + h, x[4] + j + h), b = TWO(x[1] + j + h, x[5] + j + h), c = TWO(x[2] + j + h, x[6] + j + h), e = TWO(x[3] + j + h, x[7] + j + h);
        const V p = P(unpacklo)(a, b), q = P(unpackhi)(a, b), r = P(unpacklo)(c, e), s = P(unpackhi)(c, e);
        ST(T + 8 * h, P(shuffle)(p, r, 0x44)); ST(T + 8 * h + 8, P(shuffle)(p, r, 0xee)); ST(T + 8 * h + 16, P(shuffle)(q, s, 0x44)); ST(T + 8 * h + 24, P(shuffle)(q, s, 0xee));
    }
#else
#define TWO(a, b) _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(a)), _mm_loadu_pd(b), 1)
    for (int64_t j = 0; j < d; j += 4, T += 16) {
        const V a = TWO(x[0] + j, x[2] + j), b = TWO(x[1] + j, x[3] + j), c = TWO(x[0] + j + 2, x[2] + j + 2), e = TWO(x[1] + j + 2, x[3] + j + 2);
        ST(T, P(unpacklo)(a, b)); ST(T + 4, P(unpackhi)(a, b)); ST(T + 8, P(unpacklo)(c, e)); ST(T + 12, P(unpackhi)(c, e));
    }
#endif
#undef TWO
}
/* scores of nk = 2 or 3 classes for ns = 1 or 4 strips st numbers apart */
INL void N(tfwd_)(const REAL *W, int64_t ldw, const REAL *T, int64_t st, int64_t d, REAL *z, int nk, int ns) {
    V a0 = Z0, a1 = Z0, a2 = Z0, a3 = Z0, b0 = Z0, b1 = Z0, b2 = Z0, b3 = Z0, c0 = Z0, c1 = Z0, c2 = Z0, c3 = Z0;
#pragma GCC unroll 1
    for (int64_t j = 0; j < d; j++, T += VL) {
        const V p = S1(W[j]), q = S1(W[ldw + j]), r = nk > 2 ? S1(W[2 * ldw + j]) : Z0;
        V t = LD(T);
        a0 = FM(p, t, a0); b0 = FM(q, t, b0); if (nk > 2) c0 = FM(r, t, c0);
        if (ns > 1) {
            t = LD(T + st); a1 = FM(p, t, a1); b1 = FM(q, t, b1); if (nk > 2) c1 = FM(r, t, c1);
            t = LD(T + 2 * st); a2 = FM(p, t, a2); b2 = FM(q, t, b2); if (nk > 2) c2 = FM(r, t, c2);
            t = LD(T + 3 * st); a3 = FM(p, t, a3); b3 = FM(q, t, b3); if (nk > 2) c3 = FM(r, t, c3);
        }
    }
    ST(z, a0); ST(z + GROUP, b0); if (nk > 2) ST(z + 2 * GROUP, c0);
    if (ns > 1) {
        ST(z + VL, a1); ST(z + 2 * VL, a2); ST(z + 3 * VL, a3); ST(z + GROUP + VL, b1); ST(z + GROUP + 2 * VL, b2); ST(z + GROUP + 3 * VL, b3);
        if (nk > 2) { ST(z + 2 * GROUP + VL, c1); ST(z + 2 * GROUP + 2 * VL, c2); ST(z + 2 * GROUP + 3 * VL, c3); }
    }
}
/* partial sums of the gradient of nk = 1 or 2 classes, gl numbers apart */
INL void N(tbwd_)(const REAL *R, const REAL *T, int64_t st, int64_t d, REAL *GV, int64_t gl, int nk, int ns) {
    const V r0 = LD(R), r1 = ns > 1 ? LD(R + VL) : Z0, r2 = ns > 1 ? LD(R + 2 * VL) : Z0, r3 = ns > 1 ? LD(R + 3 * VL) : Z0;
    const V q0 = nk > 1 ? LD(R + GROUP) : Z0, q1 = nk > 1 && ns > 1 ? LD(R + GROUP + VL) : Z0, q2 = nk > 1 && ns > 1 ? LD(R + GROUP + 2 * VL) : Z0, q3 = nk > 1 && ns > 1 ? LD(R + GROUP + 3 * VL) : Z0;
#pragma GCC unroll 1
    for (int64_t j = 0; j < d; j++, T += VL, GV += VL) {
        V t = LD(T), g = FM(r0, t, LD(GV)), h = nk > 1 ? FM(q0, t, LD(GV + gl)) : Z0;
        if (ns > 1) {
            t = LD(T + st); g = FM(r1, t, g); if (nk > 1) h = FM(q1, t, h);
            t = LD(T + 2 * st); g = FM(r2, t, g); if (nk > 1) h = FM(q2, t, h);
            t = LD(T + 3 * st); g = FM(r3, t, g); if (nk > 1) h = FM(q3, t, h);
        }
        ST(GV, g); if (nk > 1) ST(GV + gl, h);
    }
}
static void N(tfwd)(const REAL *W, int64_t ldw, const REAL *T, int64_t st, int64_t strips, int64_t K, int64_t d, REAL *z) {
    for (int64_t s = 0; s < strips;) {
        const int ns = strips - s >= 4 ? 4 : 1;
        const REAL *t = T + s * st;
        int64_t k = 0;
        for (; K - k >= 5 || K - k == 3; k += 3) if (ns == 4) N(tfwd_)(W + k * ldw, ldw, t, st, d, z + k * GROUP + s * VL, 3, 4); else N(tfwd_)(W + k * ldw, ldw, t, st, d, z + k * GROUP + s * VL, 3, 1);
        for (; k < K; k += 2) if (ns == 4) N(tfwd_)(W + k * ldw, ldw, t, st, d, z + k * GROUP + s * VL, 2, 4); else N(tfwd_)(W + k * ldw, ldw, t, st, d, z + k * GROUP + s * VL, 2, 1);
        s += ns;
    }
}
static void N(tbwd)(const REAL *R, const REAL *T, int64_t st, int64_t strips, int64_t K, int64_t d, REAL *GV, int64_t gl) {
    for (int64_t s = 0; s < strips;) {
        const int ns = strips - s >= 4 ? 4 : 1;
        const REAL *t = T + s * st, *r = R + s * VL;
        int64_t k = 0;
        for (; k + 1 < K; k += 2) if (ns == 4) N(tbwd_)(r + k * GROUP, t, st, d, GV + k * gl, gl, 2, 4); else N(tbwd_)(r + k * GROUP, t, st, d, GV + k * gl, gl, 2, 1);
        if (k < K) { if (ns == 4) N(tbwd_)(r + k * GROUP, t, st, d, GV + k * gl, gl, 1, 4); else N(tbwd_)(r + k * GROUP, t, st, d, GV + k * gl, gl, 1, 1); }
        s += ns;
    }
}
static void N(fold)(REAL *GV, int64_t gl, int64_t K, int64_t d, REAL *G, int64_t ldw) {        /* G = sums of the lanes; GV = 0 */
    for (int64_t k = 0; k < K; k++) for (int64_t j = 0; j < d; j += VL) {
        REAL *g = GV + k * gl + j * VL;
#ifdef SINGLE
        V s = P(hadd)(P(hadd)(LD(g), LD(g + 8)), P(hadd)(LD(g + 16), LD(g + 24))), t = P(hadd)(P(hadd)(LD(g + 32), LD(g + 40)), P(hadd)(LD(g + 48), LD(g + 56)));
        ST(G + k * ldw + j, P(add)(_mm256_permute2f128_ps(s, t, 0x20), _mm256_permute2f128_ps(s, t, 0x31)));
#else
        V s = P(hadd)(LD(g), LD(g + 4)), t = P(hadd)(LD(g + 8), LD(g + 12));
        ST(G + k * ldw + j, P(add)(_mm256_permute2f128_pd(s, t, 0x20), _mm256_permute2f128_pd(s, t, 0x31)));
#endif
        for (int q = 0; q < VL; q++) ST(g + q * VL, Z0);
    }
}

/* residuals in place of the scores z[k ld + i], i < m (a multiple of 8), times ib: softmax minus indicator. halves: the scores were written by hsum4 */
INL void N(resid)(REAL *z, int64_t K, int64_t ld, int64_t m, V ib, int halves) {
    for (int64_t i = 0; i < m; i += VL) {
        V m_ = halves ? LDH(z + i) : LD(z + i), s = Z0;
        for (int64_t k = 1; k < K; k++) m_ = P(max)(m_, halves ? LDH(z + k * ld + i) : LD(z + k * ld + i));
        for (int64_t k = 0; k < K; k++) {
            V e = N(vexp)(P(max)(S1(-EMAX), P(sub)(halves ? LDH(z + k * ld + i) : LD(z + k * ld + i), m_)));
            s = P(add)(s, e);
            ST(z + k * ld + i, e);
        }
        s = P(div)(ib, s);
        for (int64_t k = 0; k < K; k++) ST(z + k * ld + i, P(mul)(s, LD(z + k * ld + i)));
    }
}

/* One vector of an Adam update: new w, moments updated in place. g: gradient. plain: divisions and square roots of the processor; otherwise approximations refined by
   Newton steps: double: from single precision, relative error of 1 / (sqrt(v) + eps) about 1e-14, at worst 1.5e-8 where sqrt(v) is near eps (used for eps <= 1e-8
   only); float: from the 12-bit approximations, a few 1e-7. */
typedef struct { V lam, b1, b2, lr, ep, cm, wa, ib; } N(con);
INL V N(adam1)(V w, V g, REAL *m, REAL *v, const N(con) *c, int plain, int nest) {
    V mm = FM(c->b1, LD(m), g), vv = FM(g, g, P(mul)(c->b2, LD(v)));
    ST(m, mm); ST(v, vv);
    if (nest) mm = FM(c->cm, mm, g);
    if (plain) return FN(c->lr, P(div)(mm, P(add)(P(sqrt)(vv), c->ep)), w);
#ifndef SINGLE
    __m128 s0 = _mm_sqrt_ps(_mm256_cvtpd_ps(vv));
    V s = _mm256_cvtps_pd(s0), q = _mm256_cvtps_pd(_mm_div_ps(_mm_set1_ps(1), _mm_add_ps(s0, _mm256_cvtpd_ps(c->ep))));
    s = FM(FN(s, s, vv), P(mul)(S1(0.5), q), s);
    q = FM(q, FN(q, P(add)(s, c->ep), S1(1)), q);
    return FN(P(mul)(c->lr, mm), q, w);
#else
    V u = P(add)(vv, S1(1e-30f)), r = _mm256_rsqrt_ps(u), s = P(mul)(u, r), D = FM(s, FN(P(mul)(S1(0.5f), s), r, S1(1.5f)), c->ep), q = _mm256_rcp_ps(D);
    return FN(c->lr, P(mul)(P(mul)(mm, q), FN(D, q, S1(2))), w);
#endif
}
/* The update of the entries 0 .. n - 1 (multiple of VL). G: mean gradient of the rows, set back to zero; hasG = 0: no row (only the ridge). A: average */
INL void N(upd)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t n, const N(con) *C, int hasG, int hasA, int plain, int nest) {
    const N(con) c = *C;
#pragma GCC unroll 1
    for (int64_t j = 0; j < n; j += VL) {
        V w = LD(W + j), g = hasG ? FM(c.lam, w, LD(G + j)) : P(mul)(c.lam, w);
        if (hasG) ST(G + j, Z0);
        w = N(adam1)(w, g, m + j, v + j, &c, plain, nest);
        ST(W + j, w);
        if (hasA) { V a = LD(A + j); ST(A + j, FM(c.wa, P(sub)(w, a), a)); }
    }
}
#define EIGHT(f, ...) switch ((A != NULL) * 4 + plain * 2 + nest) { \
    case 0: f(__VA_ARGS__, 0, 0, 0); break; case 1: f(__VA_ARGS__, 0, 0, 1); break; case 2: f(__VA_ARGS__, 0, 1, 0); break; case 3: f(__VA_ARGS__, 0, 1, 1); break; \
    case 4: f(__VA_ARGS__, 1, 0, 0); break; case 5: f(__VA_ARGS__, 1, 0, 1); break; case 6: f(__VA_ARGS__, 1, 1, 0); break; case 7: f(__VA_ARGS__, 1, 1, 1); break; }
static void N(update)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t n, const N(con) *c, int plain, int nest) { EIGHT(N(upd), W, m, v, G, A, n, c, 1) }
static void N(alone)(REAL *W, REAL *m, REAL *v, REAL *A, int64_t n, const N(con) *c, int plain, int nest) { EIGHT(N(upd), W, m, v, NULL, A, n, c, 0) }
/* the updates i0 .. i1 - 1 of the current pass for entries that no row of these batches touches */
static void N(idle)(REAL *W, REAL *m, REAL *v, REAL *A, int64_t n, N(con) c, const double *lr, const double *ep, const double *cm, int64_t i0, int64_t i1, int plain, int nest) {
    for (int64_t i = i0; i < i1; i++) { c.lr = S1(lr[i]); c.ep = S1(ep[i]); c.cm = S1(cm[i]); N(alone)(W, m, v, A, n, &c, plain, nest); }
}

/* The update with R fixed vectors T[r] (at least one): gradient + sum_r gam[r][k] T[r], ridge lamM (one number per column) if not NULL, products del[r][k] = W_k . T[r] of the new W.
   One class after the other (rows of ldw numbers), or one column after the other (Kp numbers, at most KPMAX). */
typedef struct { int R; const REAL *lamM, *T[3]; REAL *gam[3], *del[3]; } N(low);
INL void N(updr)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t K, int64_t ldw, const N(con) *C, const N(low) *L, int R, int hasA, int plain, int nest) {
    const N(con) c = *C;
    const REAL *T0 = L->T[0], *T1 = L->T[1], *T2 = L->T[2], *lM = L->lamM;
    for (int64_t k = 0; k < K; k++, W += ldw, m += ldw, v += ldw, G += ldw, A += hasA ? ldw : 0) {
        V g0 = S1(L->gam[0][k]), g1 = R > 1 ? S1(L->gam[1][k]) : Z0, g2 = R > 2 ? S1(L->gam[2][k]) : Z0, s0 = Z0, s1 = Z0, s2 = Z0;
#pragma GCC unroll 1
        for (int64_t j = 0; j < ldw; j += VL) {
            V w = LD(W + j), g = FM(lM ? LD(lM + j) : c.lam, w, LD(G + j));
            ST(G + j, Z0);
            g = FM(g0, LD(T0 + j), g);
            if (R > 1) g = FM(g1, LD(T1 + j), g);
            if (R > 2) g = FM(g2, LD(T2 + j), g);
            w = N(adam1)(w, g, m + j, v + j, &c, plain, nest);
            ST(W + j, w);
            s0 = FM(w, LD(T0 + j), s0);
            if (R > 1) s1 = FM(w, LD(T1 + j), s1);
            if (R > 2) s2 = FM(w, LD(T2 + j), s2);
            if (hasA) { V a = LD(A + j); ST(A + j, FM(c.wa, P(sub)(w, a), a)); }
        }
        L->del[0][k] = N(sum1)(s0);
        if (R > 1) L->del[1][k] = N(sum1)(s1);
        if (R > 2) L->del[2][k] = N(sum1)(s2);
    }
}
INL void N(updc)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t d, int64_t Kp, const N(con) *C, const N(low) *L, int R, int hasA, int plain, int nest) {
    const N(con) c = *C;
    const REAL *lM = L->lamM;
#pragma GCC unroll 1
    for (int64_t q = 0; q < Kp; q += VL) {                   /* a vector of classes at a time: its sums stay in registers */
        const V g0 = LD(L->gam[0] + q), g1 = R > 1 ? LD(L->gam[1] + q) : Z0, g2 = R > 2 ? LD(L->gam[2] + q) : Z0;
        V s0 = Z0, s1 = Z0, s2 = Z0;
#pragma GCC unroll 1
        for (int64_t j = 0; j < d; j++) {
            const int64_t o = j * Kp + q;
            const V t0 = S1(L->T[0][j]), t1 = R > 1 ? S1(L->T[1][j]) : Z0, t2 = R > 2 ? S1(L->T[2][j]) : Z0;
            V w = LD(W + o), g = FM(lM ? S1(lM[j]) : c.lam, w, LD(G + o));
            ST(G + o, Z0);
            g = FM(g0, t0, g);
            if (R > 1) g = FM(g1, t1, g);
            if (R > 2) g = FM(g2, t2, g);
            w = N(adam1)(w, g, m + o, v + o, &c, plain, nest);
            ST(W + o, w);
            s0 = FM(w, t0, s0);
            if (R > 1) s1 = FM(w, t1, s1);
            if (R > 2) s2 = FM(w, t2, s2);
            if (hasA) { V a = LD(A + o); ST(A + o, FM(c.wa, P(sub)(w, a), a)); }
        }
        ST(L->del[0] + q, s0);
        if (R > 1) ST(L->del[1] + q, s1);
        if (R > 2) ST(L->del[2] + q, s2);
    }
}
static void N(updater)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t K, int64_t ldw, const N(con) *c, const N(low) *L, int plain, int nest) {
    if (L->R == 1) { EIGHT(N(updr), W, m, v, G, A, K, ldw, c, L, 1) } else if (L->R == 2) { EIGHT(N(updr), W, m, v, G, A, K, ldw, c, L, 2) } else { EIGHT(N(updr), W, m, v, G, A, K, ldw, c, L, 3) }
}
static void N(updatec)(REAL *W, REAL *m, REAL *v, REAL *G, REAL *A, int64_t d, int64_t Kp, const N(con) *c, const N(low) *L, int plain, int nest) {
    if (L->R == 1) { EIGHT(N(updc), W, m, v, G, A, d, Kp, c, L, 1) } else if (L->R == 2) { EIGHT(N(updc), W, m, v, G, A, d, Kp, c, L, 2) } else { EIGHT(N(updc), W, m, v, G, A, d, Kp, c, L, 3) }
}

/* One sparse row: z (Kp numbers) = sum val W[ind], and G[ind] += val z. nv vectors per column, ns independent sums. */
INL void N(sfwd_)(const REAL *val, const int32_t *ind, int64_t c, const REAL *W, int64_t Kp, REAL *z, int nv, int ns) {
    V a[8];
    int64_t i = 0;
    for (int q = 0; q < nv * ns; q++) a[q] = Z0;
#pragma GCC unroll 1
    for (; i + ns <= c; i += ns)
        for (int s = 0; s < ns; s++) {
            V x = S1(val[i + s]);
            const REAL *w = W + ind[i + s] * Kp;
            for (int q = 0; q < nv; q++) a[s * nv + q] = FM(x, LD(w + q * VL), a[s * nv + q]);
        }
#pragma GCC unroll 1
    for (; i < c; i++) for (int q = 0; q < nv; q++) a[q] = FM(S1(val[i]), LD(W + ind[i] * Kp + q * VL), a[q]);
    for (int s = 1; s < ns; s++) for (int q = 0; q < nv; q++) a[q] = P(add)(a[q], a[s * nv + q]);
    for (int q = 0; q < nv; q++) ST(z + q * VL, a[q]);
}
static REAL N(sfwd1)(const REAL *val, const int32_t *ind, int64_t c, const REAL *W) {
    REAL a = 0, b = 0, e = 0, f = 0;
    int64_t i = 0;
    for (; i + 4 <= c; i += 4) { a += val[i] * W[ind[i]]; b += val[i + 1] * W[ind[i + 1]]; e += val[i + 2] * W[ind[i + 2]]; f += val[i + 3] * W[ind[i + 3]]; }
    for (; i < c; i++) a += val[i] * W[ind[i]];
    return (a + b) + (e + f);
}
static void N(sfwd)(const REAL *val, const int32_t *ind, int64_t c, const REAL *W, int64_t Kp, REAL *z) {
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
        for (int q = 0; q < nv; q++) ST(g + q * VL, FM(x, LD(r + q * VL), LD(g + q * VL)));
    }
}
static void N(sbwd)(const REAL *val, const int32_t *ind, int64_t c, REAL *G, int64_t Kp, const REAL *r) {
    if (Kp == 1) { REAL x = r[0]; for (int64_t i = 0; i < c; i++) G[ind[i]] += val[i] * x; }
    else if (Kp == VL) N(sbwd_)(val, ind, c, G, Kp, r, 1);
    else if (Kp == 2 * VL) N(sbwd_)(val, ind, c, G, Kp, r, 2);
    else N(sbwd_)(val, ind, c, G, Kp, r, Kp / VL);
}
INL V N(top)(V m) {                                          /* largest lane, in every lane */
#ifdef SINGLE
    m = P(max)(m, _mm256_permute_ps(m, 0xb1)); m = P(max)(m, _mm256_permute_ps(m, 0x4e)); return P(max)(m, _mm256_permute2f128_ps(m, m, 1));
#else
    m = P(max)(m, _mm256_permute_pd(m, 5)); return P(max)(m, _mm256_permute2f128_pd(m, m, 1));
#endif
}
INL V N(sum)(V m) {                                          /* sum of the lanes, in every lane */
#ifdef SINGLE
    m = P(add)(m, _mm256_permute_ps(m, 0xb1)); m = P(add)(m, _mm256_permute_ps(m, 0x4e)); return P(add)(m, _mm256_permute2f128_ps(m, m, 1));
#else
    m = P(add)(m, _mm256_permute_pd(m, 5)); return P(add)(m, _mm256_permute2f128_pd(m, m, 1));
#endif
}
/* residual of one row, classes side by side; tab: Kp numbers 0 (class) or -infinity (padding), then the K lines ib e_y */
static void N(resid1)(REAL *z, int64_t Kp, const REAL *tab, int32_t lab, V ib) {
    V m = P(add)(LD(z), LD(tab)), s = Z0;
    const REAL *hot = tab + (lab + 1) * Kp;
    for (int64_t k = VL; k < Kp; k += VL) m = P(max)(m, P(add)(LD(z + k), LD(tab + k)));
    m = N(top)(m);
    for (int64_t k = 0; k < Kp; k += VL) {
        V o = LD(tab + k), e = P(andnot)(o, N(vexp)(P(max)(S1(-EMAX), P(sub)(P(add)(LD(z + k), o), m))));     /* -infinity clears the exponent and leaves less than 1e-38 of the padding */
        s = P(add)(s, e); ST(z + k, e);
    }
    s = P(div)(ib, N(sum)(s));
    for (int64_t k = 0; k < Kp; k += VL) ST(z + k, P(fmsub)(s, LD(z + k), LD(hot + k)));
}

/* F at M iterates (layout of the run, variables W) in one reading of the data. X or val: the data in the precision of the scores; everything after the scores is
   in double. Logarithms of products of up to 32 numbers between 1 and K. */
static void N(objective_)(const args_t *A, const REAL *X, int64_t ldx, const REAL *val, const REAL *base, REAL *const *Ws, int M, double *F) {
    const int64_t n = A->n, d = A->d, K = A->K == 2 ? 1 : A->K, ldw = ROUND8(d), Kp = K == 1 ? 1 : ROUND8(K);
    REAL *z = zeros(sizeof(REAL) * CH * (Kp + 8)), *zero = zeros(sizeof(REAL) * (ldw + 8)), *zr = zeros(sizeof(REAL) * (Kp + 8)), *last = NULL;
    double *u = zeros(8 * CH * (K + 1)), loss[2] = {0, 0}, t[4], *tb = zeros(8 * M * (Kp + 8));
    const int64_t safe = X ? n - 1 - 8 / ldx : 0;            /* from this row on, reading up to a multiple of 8 could leave the array */
    const __m256d one = _mm256_set1_pd(1), low = _mm256_set1_pd(-700), nul = _mm256_setzero_pd();
    __m256d L[2] = {nul, nul}, prod[2] = {one, one};
    if (X) { last = zeros(sizeof(REAL) * ldw * 10); for (int64_t i = safe < 0 ? 0 : safe; i < n; i++) memcpy(last + (i - safe) * ldw, X + i * ldx, sizeof(REAL) * d); }
    if (base) for (int w = 0; w < M; w++) for (int64_t j = 0; j < d; j++) for (int64_t k = 0; k < K; k++) tb[w * Kp + k] += (double)Ws[w][j * Kp + k] * base[j];
    for (int64_t i = 0; i < n; i += CH) {
        const int m = n - i < CH ? n - i : CH;
        const int32_t *lab = A->y + i;
        const REAL *x[CH];
        if (X) for (int r = 0; r < CH; r++) x[r] = r >= m ? zero : i + r >= safe ? last + (i + r - safe) * ldw : X + (i + r) * ldx;
        for (int w = 0; w < M; w++) {
            if (X && K == 1) for (int r = 0; r < CH; r += 4) {
                V a[4] = {Z0, Z0, Z0, Z0};
                for (int64_t j = 0; j < d; j += VL) { V v = LD(Ws[w] + j); for (int q = 0; q < 4; q++) a[q] = FM(v, LD(x[r + q] + j), a[q]); }
                N(hsum4)(a[0], a[1], a[2], a[3], z + r);
            } else if (X) N(scores)(x, CH, Ws[w], ldw, K, d, z);
            else for (int r = 0; r < m; r++) {
                int64_t p = A->ptr[i + r];
                if (Kp == 1) { z[r] = N(sfwd1)(val + p, A->ind + p, A->ptr[i + r + 1] - p, Ws[w]) + tb[w]; continue; }
                N(sfwd)(val + p, A->ind + p, A->ptr[i + r + 1] - p, Ws[w], Kp, zr);
                for (int64_t k = 0; k < K; k++) z[k * CH + r] = zr[k] + tb[w * Kp + k];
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
    free(z); free(zero); free(zr); free(last); free(u); free(tb);
}

/* the matrix W, in double and in the layout of the run, of an iterate times q: itself, or V (I - cs u u') diag(D) */
static void N(to_w)(const args_t *A, const REAL *f, double q, int64_t K, int64_t ldw, int64_t Kp, int dense, double *o) {
    const int64_t size = dense ? K * ldw : ldw * Kp;
    if (!A->D) { for (int64_t j = 0; j < size; j++) o[j] = q * f[j]; return; }
    for (int64_t k = 0; k < K; k++) {
        double a = 0;
        for (int64_t j = 0; j < A->d; j++) a += A->u[j] * f[dense ? k * ldw + j : j * Kp + k];
        for (int64_t j = 0; j < A->d; j++) { int64_t e = dense ? k * ldw + j : j * Kp + k; o[e] = q * (f[e] - A->cs * a * A->u[j]) * A->D[j]; }
    }
}

/* K x d matrix (every class) from the layout of the run */
static void N(whole)(const args_t *A, const double *f, int64_t K, int64_t ldw, int64_t Kp, int dense, double *o) {
    const int64_t d = A->d;
    for (int64_t e = 0; e < K; e++) for (int64_t j = 0; j < d; j++) {
        double x = f[dense ? e * ldw + j : j * Kp + e];
        if (A->K == 2) { o[d + j] = x; o[j] = -x; } else o[e * d + j] = x;
    }
}

/* The run. out: lines [rows, seconds, F of the last iterate, F of the average, updates]. Returns the number of lines; the clock stops during
   the evaluations. status: 0 budget or horizon, 1 target reached, 2 not finite, 3 seconds used up. */
int64_t N(run)(const args_t *A, double *out, int64_t *status) {
    double t0 = now(), clock = 0;
    const unsigned int csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);                                /* denormal numbers are zero: moments of unused columns shrink to them */
    const int64_t n = A->n, d = A->d, K = A->K == 2 ? 1 : A->K;
    int64_t b = A->b < n ? A->b : n, nupd = (n + b - 1) / b;   /* they change when the batch grows */
    const int dense = A->X != NULL, wait = !dense && A->wait, lazy = !dense && A->lazy, met = A->D != NULL, nest = A->nest && A->b1 > 0;
    const int64_t ldw = ROUND8(d), Kp = K == 1 ? 1 : ROUND8(K), size = dense ? K * ldw : ldw * Kp;
    int sh = 0;                                              /* wait: a unit is 2^sh columns that move together */
    if (wait) while (((int64_t)1 << sh) * Kp < A->unit && (1 << sh) < 8) sh++;
    if (wait && Kp == 1) while ((1 << sh) < A->unit || (1 << sh) < 8) sh++;
    const int64_t ue = Kp << sh, nu = (ldw + ((int64_t)1 << sh) - 1) >> sh, asize = wait ? nu * ue : size;
    const int plain = A->eps <= 0 || (sizeof(REAL) == 8 && A->eps > 1.001e-8) || size < (sizeof(REAL) == 8 ? 256 : 32);        /* short arrays: measured, no gain */
    REAL *W = zeros(sizeof(REAL) * asize), *m = zeros(sizeof(REAL) * asize), *v = zeros(sizeof(REAL) * asize), *G = zeros(sizeof(REAL) * asize);
    REAL *Av = A->avg ? zeros(sizeof(REAL) * asize) : NULL, *zero = zeros(sizeof(REAL) * (ldw + 8)), *lastrow = NULL;
    double *We = NULL, *lr = zeros(8 * nupd), *ep = zeros(8 * nupd), *cm = zeros(8 * nupd);
    int32_t *perm = zeros(4 * (n + 1)), *seen = NULL, *list = NULL, *at = NULL;
    const REAL *X = A->X, *val = A->val, *coef = A->coef;
    const int32_t *y = A->y;
    const int64_t safe = !dense ? 0 : A->pad ? n : n - 1 - 8 / A->ldx;      /* as in objective_ */
    int64_t blk = CH;                                        /* rows per call of the BLAS */
    if (A->blas) { blk = (1 << 18) / (d * sizeof(REAL)); blk = blk < 32 ? 32 : ROUND8(blk); if (blk > ROUND8(b) && !(A->grow > 0)) blk = ROUND8(b); }
    REAL *z = zeros(sizeof(REAL) * (blk + GROUP + 8) * (Kp + 8)), *buf = A->blas ? zeros(sizeof(REAL) * blk * ldw) : NULL;
    REAL *yl = zeros(sizeof(REAL) * (n + 8)), *tab = Kp > 1 ? zeros(sizeof(REAL) * Kp * (K + 1)) : NULL;
    if (K == 1) for (int64_t i = 0; i < n; i++) yl[i] = y[i];
    for (int64_t k = K; k < Kp; k++) tab[k] = -INFINITY;
    if (dense && safe < n) { lastrow = zeros(sizeof(REAL) * ldw * 10); for (int64_t i = safe < 0 ? 0 : safe; i < n; i++) memcpy(lastrow + (i - safe) * ldw, X + i * A->ldx, sizeof(REAL) * d); }
    if (wait || lazy) { seen = zeros(4 * nu); list = zeros(4 * nu); at = zeros(4 * nu); }
    REAL *sub = lazy ? zeros(sizeof(REAL) * 5 * asize) : NULL; /* lazy: the columns of the batch, side by side */
    int32_t *lastt = lazy ? zeros(4 * nu) : NULL;
    if (wait) for (int64_t u = 0; u < nu; u++) at[u] = -1;    /* -1: never touched, all its state is zero */
    for (int64_t i = 0; i < n; i++) perm[i] = i;
    rs = seed_state(A->seed);
    double beta = A->tau * nupd > 1 ? 1 - 1.0 / (A->tau * nupd) : 0, kept = 1;      /* average of the iterates over tau passes; kept: weight left to the start at the beginning of the pass */
    N(con) c = {S1(A->lam), S1(A->b1), S1(A->b2), S1(0), S1(0), S1(0), S1(1 - beta), S1(1.0 / b)};
    double ibnow = 0;
    /* the fixed vectors: base, then u and q = D^2 u of the metric; ridge of V: lam (V - cs a u') D^2 - lam cs (e - cs kap a) u', a = V u, e = V q, kap = u.q */
    N(low) L = {0};
    REAL *lowmem = zeros(sizeof(REAL) * (6 * (Kp + 8) + 3 * (ldw + 8)));
    double kap = 0;
    for (int r = 0; r < 3; r++) { L.gam[r] = lowmem + r * (Kp + 8); L.del[r] = lowmem + (r + 3) * (Kp + 8); }
    if (A->base) L.T[L.R++] = A->base;
    const int iu = L.R;
    if (met) {
        REAL *q = lowmem + 6 * (Kp + 8), *u = q + ldw + 8, *lM = u + ldw + 8;
        for (int64_t j = 0; j < d; j++) { double M = A->D[j] * A->D[j]; u[j] = A->u[j]; q[j] = M * A->u[j]; lM[j] = A->lam * M; kap += M * A->u[j] * A->u[j]; }
        L.T[L.R++] = u; L.T[L.R++] = q; L.lamM = lM;
    }
    const int lines = (d * sizeof(REAL) + 63) / 64 < 16 ? (d * sizeof(REAL) + 63) / 64 : 16;
    /* The next rows are asked for in advance, unless the data are in the second cache (measured: it would slow the loop by a quarter) or the rows are long (the processor follows them by itself) */
    const int ask = dense && n * A->ldx * (int64_t)sizeof(REAL) > cache(2) * 3 / 4 && d * sizeof(REAL) <= 1600;
    const int four = d * sizeof(REAL) * 8 > 40000;           /* two classes: eight rows would leave the first cache between the products and the gradient */
    int64_t grp = 24576 / (ldw * (int64_t)sizeof(REAL)) & ~7L;      /* rows treated together: they stay in the first cache; if W does not, more rows for each piece of W */
    if (K > 2 && K * ldw * (int64_t)sizeof(REAL) > 24576) grp = GROUP;
    grp = grp < CH ? CH : grp > GROUP ? GROUP : grp;
    if (K == 1 && four) grp = 4;
    const int turned = !dense || A->blas || K == 1 || d > 44 ? 0 : d <= 8 ? 16 : 32;      /* short rows: smallest batch for the products by columns (measured) */
    const int64_t st = ldw * VL;
    REAL *T = turned ? zeros(sizeof(REAL) * GROUP * ldw) : NULL, *GV = turned ? zeros(sizeof(REAL) * K * st) : NULL;
    const int pack = dense && !A->blas && K == 1;            /* the label goes into the top bit of the entries of the permutation */
    if (pack) for (int64_t i = 0; i < n; i++) perm[i] |= (uint32_t)y[i] << 31;
    int64_t t = 0, rows = 0, k = 0, npt = 0, stamp = 0, stop = 0;
    *status = 0;
    while (!stop) {
        if (A->perm) { A->perm(perm); if (pack) for (int64_t i = 0; i < n; i++) perm[i] |= (uint32_t)y[perm[i]] << 31; } else if (b < n) shuffle(perm, n);
        const int64_t pass = rows / n;
        double upp = A->upp;
        int64_t place = t;
        if (A->grow > 0) {
            double f = floor(pass / A->grow + 1e-9);
            b = f > 40 || (double)A->b * pow(2, f) >= n ? n : A->b * (int64_t)pow(2, f);
            nupd = (n + b - 1) / b; upp = nupd; place = pass * nupd;
            beta = A->tau * nupd > 1 ? 1 - 1.0 / (A->tau * nupd) : 0;
            c.wa = S1(1 - beta);
        }
        int64_t live = steps(A, upp, t, place, nupd, lr, ep, cm);
        for (int64_t i = 0; i < live && !stop; i++) {
            const int64_t s0 = i * b, nb = n - s0 < b ? n - s0 : b;
            const int32_t *ix = perm + s0;
            const int64_t left = n - s0;
            if (ibnow != 1.0 / nb) {                          /* the residuals are divided by the size of the batch */
                ibnow = 1.0 / nb; c.ib = S1(ibnow);
                if (tab) for (int64_t e = 0; e < K; e++) tab[(e + 1) * Kp + e] = ibnow;
            }
            c.lr = S1(lr[i]); c.ep = S1(ep[i]); c.cm = S1(cm[i]);
            if (dense && !A->blas) {
                for (int64_t r0 = 0; r0 < nb; r0 += grp) {
                    const REAL *x[GROUP + CH];
                    const int32_t *e = ix + r0;
                    const int64_t mr = nb - r0 < grp ? nb - r0 : grp, far = left - r0;
                    int64_t r = 0;
                    for (; r < mr; r++) { int64_t q = e[r] & 0x7fffffff; x[r] = q >= safe ? lastrow + (q - safe) * ldw : X + q * A->ldx; }
                    if (ask) for (int64_t q = grp > 2 * CH ? grp : 2 * CH, h = q + mr < far ? q + mr : far; q < h; q++) {
                        const char *f = (const char *)(X + (e[q] & 0x7fffffff) * A->ldx);
                        for (int l = 0; l < lines; l++) _mm_prefetch(f + 64 * l, _MM_HINT_T0);
                    }
                    if (turned && nb >= turned) {
                        for (; r & (CH - 1); r++) x[r] = zero;
                        const int64_t ns = r / VL;
                        for (int64_t q = 0; q < ns; q++) N(turn)(x + q * VL, d, T + q * st);
                        N(tfwd)(W, ldw, T, st, ns, K, d, z);
                        N(resid)(z, K, GROUP, r, c.ib, 0);
                        for (int64_t q = 0; q < mr; q++) z[y[e[q]] * GROUP + q] -= (REAL)ibnow;
                        N(tbwd)(z, T, st, ns, K, d, GV, st);
                        if (r0 + grp >= nb) N(fold)(GV, st, K, d, G, ldw);
                    } else if (K == 1) {
                        for (r = 0; r + CH <= mr; r += CH) N(two8)(x + r, e + r, W, d, z + r, c.ib);
                        const int64_t m8 = r;
                        if (r + 4 <= mr) { N(two4)(x + r, e + r, W, d, z + r, c.ib); r += 4; }
                        const int64_t m4 = r;
                        for (r = 0; r < m8; r += CH) N(bwd81)(x + r, z + r, d, G);
                        if (m4 > m8) N(bwd41)(x + m8, z + m8, d, G);
                        for (r = m4; r < mr; r++) N(two1)(x[r], (uint32_t)e[r] >> 31, W, d, G, c.ib);
                    } else {
                        for (; r & (CH - 1); r++) x[r] = zero;
                        N(scores)(x, mr, W, ldw, K, d, z);
                        for (int64_t g = 0; g < mr; g += CH) {
                            REAL *f = z + g * K;
                            N(resid)(f, K, CH, CH, c.ib, 1);
                            for (r = 0; r < CH && g + r < mr; r++) f[y[e[g + r]] * CH + r] -= (REAL)ibnow;
                            if (r < CH) for (int64_t q = 0; q < K; q++) for (int64_t h = r; h < CH; h++) f[q * CH + h] = 0;
                        }
                        N(gradient)(x, mr, z, K, d, G, ldw);
                    }
                }
                if (ldw > d) for (int64_t q = 0; q < K; q++) for (int64_t j = d; j < ldw; j++) G[q * ldw + j] = 0;   /* end of the next row */
            } else if (dense) {
                for (int64_t r0 = 0; r0 < nb; r0 += blk) {
                    int64_t mr = nb - r0 < blk ? nb - r0 : blk;
                    for (int64_t r = 0; r < mr; r++) {
                        memcpy(buf + r * ldw, X + ix[r0 + r] * A->ldx, sizeof(REAL) * d);
                        if (r0 + r + 4 < left) {
                            const char *q = (const char *)(X + ix[r0 + r + 4] * A->ldx);
                            for (int l = 0; l < lines; l++) _mm_prefetch(q + 64 * l, _MM_HINT_T0);
                        }
                    }
                    int bb = mr, kk = K, dd = d, lb = blk, lw = ldw;
                    REAL one = 1, zer = 0;
                    gemm_t gemm = sizeof(REAL) == 8 ? A->dgemm : A->sgemm;
                    gemm("T", "N", &bb, &kk, &dd, &one, buf, &lw, W, &lw, &zer, z, &lb);
                    if (K > 1) { N(resid)(z, K, blk, ROUND8(mr), c.ib, 0); for (int64_t r = 0; r < mr; r++) z[y[ix[r0 + r]] * blk + r] -= (REAL)ibnow; }
                    else for (int64_t r = 0; r < mr; r += VL) { REAL l[VL] = {0}; for (int q = 0; q < VL && r + q < mr; q++) l[q] = yl[ix[r0 + r + q]]; ST(z + r, N(sig)(LD(z + r), LD(l), c.ib)); }
                    gemm("N", "N", &dd, &kk, &bb, &one, buf, &lw, z, &lb, &one, G, &lw);
                }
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
                    if (at[u] >= 0) N(idle)(W + o, m + o, v + o, Av ? Av + o : NULL, ue, c, lr, ep, cm, at[u], i, plain, nest);
                }
                REAL *rho = L.gam[0], *rhu = L.gam[iu];      /* sums of the residuals: base, multiple of u */
                if (L.R) { memset(rho, 0, sizeof(REAL) * Kp); memset(rhu, 0, sizeof(REAL) * Kp); }
                for (int64_t r0 = 0; r0 < nb; r0 += CH) {     /* eight rows: scores, residuals, gradient */
                    const int mr = nb - r0 < CH ? nb - r0 : CH;
                    REAL s[CH] = {0}, l[CH] = {0};
                    for (int r = 0; r < mr; r++) {
                        int32_t e = ix[r0 + r];
                        int64_t p = A->ptr[e], cnt = A->ptr[e + 1] - p;
                        if (r0 + r + CH < left) {
                            int64_t f = A->ptr[ix[r0 + r + CH]], g = A->ptr[ix[r0 + r + CH] + 1];
                            g = g - f > 128 ? f + 128 : g;
                            for (; f < g; f += 8) { _mm_prefetch((char *)(val + f), _MM_HINT_T0); if (!(f & 8)) _mm_prefetch((char *)(A->ind + f), _MM_HINT_T0); }
                        }
                        if (K == 1) {
                            s[r] = N(sfwd1)(val + p, A->ind + p, cnt, Wb); l[r] = yl[e];
                            if (A->base) s[r] += L.del[0][0];
                            if (coef) s[r] += coef[e] * L.del[iu][0];
                            continue;
                        }
                        REAL *f = z + r * Kp;
                        N(sfwd)(val + p, A->ind + p, cnt, Wb, Kp, f);
                        if (A->base) for (int64_t q = 0; q < Kp; q += VL) ST(f + q, P(add)(LD(f + q), LD(L.del[0] + q)));
                        if (coef) for (int64_t q = 0; q < Kp; q += VL) ST(f + q, FM(S1(coef[e]), LD(L.del[iu] + q), LD(f + q)));
                        N(resid1)(f, Kp, tab, y[e], c.ib);
                        if (A->base) for (int64_t q = 0; q < Kp; q += VL) ST(rho + q, P(add)(LD(rho + q), LD(f + q)));
                        if (coef) for (int64_t q = 0; q < Kp; q += VL) ST(rhu + q, FM(S1(coef[e]), LD(f + q), LD(rhu + q)));
                        N(sbwd)(val + p, A->ind + p, cnt, Gb, Kp, f);
                    }
                    if (K == 1) {
#ifdef SINGLE
                        ST(z, N(sig)(_mm256_set_ps(s[7], s[6], s[5], s[4], s[3], s[2], s[1], s[0]), _mm256_set_ps(l[7], l[6], l[5], l[4], l[3], l[2], l[1], l[0]), c.ib));
#else
                        for (int q = 0; q < CH; q += 4) ST(z + q, N(sig)(_mm256_set_pd(s[q + 3], s[q + 2], s[q + 1], s[q]), _mm256_set_pd(l[q + 3], l[q + 2], l[q + 1], l[q]), c.ib));
#endif
                        for (int r = 0; r < mr; r++) {
                            int32_t e = ix[r0 + r];
                            int64_t p = A->ptr[e];
                            N(sbwd)(val + p, A->ind + p, A->ptr[e + 1] - p, Gb, 1, z + r);
                            if (A->base) rho[0] += z[r];
                            if (coef) rhu[0] += coef[e] * z[r];
                        }
                    }
                }
                if (wait) for (int64_t l = 0; l < nl; l++) {
                    int64_t u = list[l], o = u * ue;
                    N(update)(W + o, m + o, v + o, G + o, Av ? Av + o : NULL, ue, &c, plain, nest);
                    at[u] = i + 1;
                } else if (lazy) {
                    int64_t w = ROUND8(nl * Kp);
                    REAL *s[4] = {sub, sub + w, sub + 2 * w, sub + 3 * w}, *f[4] = {W, m, v, G};
                    for (int q = 0; q < 4; q++) memset(s[q] + nl * Kp, 0, sizeof(REAL) * (w - nl * Kp));
                    for (int64_t l = 0; l < nl; l++) {       /* the ridge is divided by the probability of the column: put in G */
                        int64_t o = list[l] * Kp;
                        REAL q = A->lam / A->reach[list[l]];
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
                    N(update)(s[0], s[1], s[2], s[3], NULL, w, &c, plain, nest);
                    for (int q = 0; q < 3; q++) for (int64_t l = 0; l < nl; l++) for (int64_t h = 0; h < Kp; h++) f[q][list[l] * Kp + h] = s[q][l * Kp + h];
                }
            }
            if (!wait && !lazy) {
                if (met) for (int64_t q = 0; q < (dense ? K : Kp); q++) {      /* the part of the ridge that is not diagonal */
                    REAL a = L.del[iu][q], e = L.del[iu + 1][q], w = A->lam * A->cs;
                    L.gam[iu][q] = (coef ? L.gam[iu][q] : 0) - w * (e - (REAL)(A->cs * kap) * a);
                    L.gam[iu + 1][q] = -w * a;
                }
                if (!L.R) N(update)(W, m, v, G, Av, size, &c, plain, nest);
                else if (dense || Kp == 1) N(updater)(W, m, v, G, Av, K, ldw, &c, &L, plain, nest);
                else N(updatec)(W, m, v, G, Av, d, Kp, &c, &L, plain, nest);
            }
            t++; rows += nb;
            const int due = k < A->ngrid && rows >= A->grid[k], end = t >= A->maxupd || (A->ngrid && rows >= A->grid[A->ngrid - 1]) || (i + 1 == live && live < nupd);
            /* the horizon may fall exactly at the end of a pass */
            int over = end || (i + 1 == nupd && A->sched >= COS && place + i + 1 >= A->a * upp * (1 - 1e-14));
            if (wait && (due || over || i + 1 == nupd)) {     /* bring every unit up to date */
                for (int64_t u = 0; u < nu; u++) if (at[u] >= 0) {
                    int64_t o = u * ue;
                    if (at[u] < i + 1) N(idle)(W + o, m + o, v + o, Av ? Av + o : NULL, ue, c, lr, ep, cm, at[u], i + 1, plain, nest);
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
                if (!over && A->limit > 0 && clock >= A->limit) { over = 1; *status = 3; }
                double F = NAN, Fa = NAN;
                if (A->eval) {
                    if (!We) We = zeros(16 * asize);
                    double Fs[2] = {NAN, NAN}, *Ws[2] = {We, We + asize};
                    int need = 1, M = Av ? 2 : 1;
                    N(to_w)(A, W, 1, K, ldw, Kp, dense, Ws[0]);
                    if (Av) N(to_w)(A, Av, 1 / (1 - kept * pow(beta, i + 1)), K, ldw, Kp, dense, Ws[1]);
                    if (sizeof(REAL) == 4 && A->eval == 2) { /* tuning: scores in single precision while F is far above the reference */
                        REAL *Wr = zeros(sizeof(REAL) * 2 * asize), *two[2] = {Wr, Wr + asize};
                        for (int64_t j = 0; j < M * asize; j++) Wr[j] = We[j];
                        N(objective_)(A, A->Xo, A->ldxo, A->valo, A->baseo, two, M, Fs);
                        free(Wr);
                        need = !(Fs[0] > A->fscreen && (!Av || Fs[1] > A->fscreen));
                    }
                    if (need) objective__d(A, A->Xe, A->ldxe, A->vale, A->basee, Ws, M, Fs);
                    F = Fs[0]; Fa = Fs[1];
                    if (A->trace) N(whole)(A, Ws[M - 1], K, ldw, Kp, dense, A->trace + npt * A->K * d);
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
    double *full = zeros(8 * asize);
    for (int w = 0; w < 2; w++) {
        double *o = w ? A->Aout : A->Wout;
        const REAL *f = w ? Av : W;
        if (!o || !f) continue;
        N(to_w)(A, f, w ? 1 / (1 - kept) : 1, K, ldw, Kp, dense, full);
        N(whole)(A, full, K, ldw, Kp, dense, o);
    }
    void *all[] = {W, m, v, G, Av, zero, lastrow, We, lr, ep, cm, perm, seen, list, at, z, buf, yl, tab, sub, lastt, lowmem, full, T, GV};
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
    objective__d(A, A->Xe, A->ldxe, A->vale, A->basee, &W, 1, &F);
    free(W);
    return F;
}
#endif
#undef ROWS8
#undef ROWS4
#undef S1
#undef LD
#undef ST
#undef FM
#undef FN
#undef Z0
#undef LDH
#undef EIGHT
#endif
