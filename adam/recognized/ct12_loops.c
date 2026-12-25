/* Dense products, exponential, permutations, clock and objective of the compiled ct_adam12 (included by ct12.c): the loops of the first compiled Adam of the study (cadam.c), copied so that
   the program of the matrix method does not change with that file. Same kernels, same arithmetic. The file includes itself twice, with REAL = double and REAL = float. Needs AVX2 and FMA. */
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

typedef struct { int64_t n, d, K; const int32_t *y; double lam; } args_t;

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

#define CAT_(a, b) a##_##b
#define CAT(a, b) CAT_(a, b)
#define REAL double
#define N(f) CAT(f, d)
#define V __m256d
#define VL 4
#define P(op) _mm256_##op##_pd
#include "ct12_loops.c"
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
#include "ct12_loops.c"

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

#ifndef SINGLE
/* F at one iterate W (Ke rows, ldw apart) in one reading of the data. Logarithms of products of up to 32 numbers between 1 and K. */
static double objective(const args_t *A, const double *X, int64_t ldx, const double *W) {
    const int64_t n = A->n, d = A->d, K = A->K == 2 ? 1 : A->K, ldw = ROUND8(d);
    double *z = zeros(8 * CH * (K + 8)), *zero = zeros(8 * (ldw + 8)), *last = zeros(80 * ldw);
    double *u = zeros(8 * CH * (K + 1)), loss = 0, t[4];
    const int64_t safe = n - 1 - 8 / ldx;            /* from this row on, reading up to a multiple of 8 could leave the array */
    const __m256d one = _mm256_set1_pd(1), low = _mm256_set1_pd(-700), nul = _mm256_setzero_pd();
    __m256d L = nul, prod = one;
    for (int64_t i = safe < 0 ? 0 : safe; i < n; i++) memcpy(last + (i - safe) * ldw, X + i * ldx, 8 * d);
    for (int64_t i = 0; i < n; i += CH) {
        const int m = n - i < CH ? n - i : CH;
        const int32_t *lab = A->y + i;
        const double *x[CH];
        for (int r = 0; r < CH; r++) x[r] = r >= m ? zero : i + r >= safe ? last + (i + r - safe) * ldw : X + (i + r) * ldx;
        fwd_all_d(x, W, ldw, K, d, z);
        if (K == 1) {                                    /* log(1 + exp(u)), u = -2 z if y = 1, 2 z if y = 0 */
            for (int r = 0; r < CH; r++) u[r] = r >= m ? -700 : lab[r] ? -2.0 * z[r] : 2.0 * z[r];
            for (int q = 0; q < CH; q += 4) {
                __m256d v = _mm256_loadu_pd(u + q);
                L = _mm256_add_pd(L, _mm256_max_pd(v, nul));
                prod = _mm256_mul_pd(prod, _mm256_add_pd(one, vexp_d(_mm256_max_pd(low, _mm256_min_pd(v, _mm256_sub_pd(nul, v))))));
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
            for (int r = 0; r < m; r++) loss += mx[r] - u[lab[r] * CH + r];
            for (int r = m; r < CH; r++) e[r] = 1;
            for (int q = 0; q < CH; q += 4) prod = _mm256_mul_pd(prod, _mm256_loadu_pd(e + q));
        }
        if ((i / CH) % 16 == 15 || i + CH >= n) {
            _mm256_storeu_pd(t, prod);
            for (int q = 0; q < 4; q++) loss += log(t[q]);
            prod = one;
        }
    }
    double w2 = 0;
    _mm256_storeu_pd(t, L);
    for (int q = 0; q < 4; q++) loss += t[q];
    for (int64_t j = 0; j < K * ldw; j++) w2 += W[j] * W[j];
    free(z); free(zero); free(last); free(u);
    return loss / n + 0.5 * A->lam * (K == 1 ? 2 : 1) * w2;
}
#endif
#endif
