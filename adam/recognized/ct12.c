/* Compiled version of ct_adam12 for dense data (adam/bench/methods/_ct_adam12.py: its docstring is the definition; same names here), one core, AVX2 and FMA.
   The products with the rows, the exponential, the objective, the permutations and the clock are those of the compiled Adam (cadam.c, included below).

   LAYOUTS. Ke rows of W are kept: 1 for two classes (row of class 1, the other is its opposite), K otherwise; Ke x ldw numbers, ldw = d rounded up to 8.
   Symmetric matrices: rows, lower triangle by blocks of 8 (the diagonal blocks are full); the padding is zero.
   THE TABLE keeps, for a row i, what gives J_i: the probabilities P_i and log-probabilities L_i at its last visit and the weights U_i. Then
       J_i = P_i - onehot - U_i[L_i],     and what the table did not predict is      e_i = P_new - P_i - U_i[L_new - L_i]      (row never read: P_new - onehot).
   So a payment (U_i changes, the prediction at the last visit does not) writes U_i only. Two classes: one probability residual R, one margin M = l_1 - l_0, one weight.
   THE MATRICES. Shape "Dense", K > 2: only sum_q e_q e_q^T (x) H_q is kept, in the variables N_a - N_K, a < K ("gauge": the function H[.] sees only
   differences of classes): `big`, D x D. The columns of the unknown have sum zero, so the matrix of the step is there scale big + (I - 11^T/K) (x) (prior S + ridge).
   Two classes: 2 scale H + prior S + ridge. Shape "Wide": one matrix H_q per pair and conjugate gradients.
   THE PREDICTED GRADIENT G is computed again after each payment. Between two payments a step -eta N changes it by -eta (H[N] + lam N); H[N] comes from the equation
   of the step, scale H[N] + prior N S + ridge N = m, in the first pass too: no product is needed.
   -DEXACT: the search of the rows out of date in double precision (comparison with numpy); otherwise in single precision. -DPROFILE: seconds by section. */
#include "cadam.c"
#undef REAL
#undef N
#undef V
#undef VL
#undef P
#undef LD
#undef ST
#undef S1
#undef FM
#undef Z0
#undef EMAX
#include <stdio.h>
typedef int64_t i64;
typedef int32_t i32;
typedef uint64_t u64;
typedef __m256d v4;
#define LD _mm256_loadu_pd
#define ST _mm256_storeu_pd
#define S1 _mm256_set1_pd
#define Z0 _mm256_setzero_pd()
#define ADD _mm256_add_pd
#define SUB _mm256_sub_pd
#define MUL _mm256_mul_pd
#define DIV _mm256_div_pd
#define FM _mm256_fmadd_pd
#define MAX_ _mm256_max_pd
#define MIN_ _mm256_min_pd
#define LMIN 690.77552789821368                              /* -log(1e-300) */
#define TINY 1e-12
#define PF(p) _mm_prefetch((const char *)(p), _MM_HINT_T0)
#ifdef EXACT
typedef double real;
#define RV __m256d
#define RL 4
#define R(op) _mm256_##op##_pd
#else
typedef float real;
#define RV __m256
#define RL 8
#define R(op) _mm256_##op##_ps
#endif

enum { S_SETUP, S_ROWS, S_CHECK, S_READ, S_MODEL, S_PAY, S_GRAM, S_FACTOR, S_SOLVE, S_STEP, S_N };
#ifdef PROFILE
#define TIC double tic_ = now();
#define TOC(k) { double n_ = now(); t->prof[k] += n_ - tic_; tic_ = n_; }
#else
#define TIC
#define TOC(k)
#endif

typedef struct { void *state; u64 (*next_uint64)(void *); uint32_t (*next_uint32)(void *); double (*next_double)(void *); u64 (*next_raw)(void *); } npgen;
typedef void (*potrf_t)(char *, int *, double *, int *, int *);
/* the options, in the order of ct12.py (OPTIONS) */
typedef struct { double beta1, prior_rows, guard, first, start, again, radius, quantile, check, lng, apart, refresh, tol, share, pay, mass, cg_tol, cg_loose, cg_most, d_cholesky, grow, own_chol; } opt_t;
typedef struct {
    i64 n, d, K, b, seed;
    const double *X;
    const i32 *y;
    double lam, lr;
    opt_t o;
    npgen *g;                                                /* NULL: the generator of cadam.c */
    i64 eval, maxupd, ngrid;
    const double *grid;                                      /* rows read for a gradient at the checkpoints */
    double fstop, limit;                                     /* limit: the budget, in rows */
    void *dpotrf;
    double *Wout, *cnt, *prof;
} ct_args;

typedef struct {
    i64 mapped, n, d, K, Ke, ldw, b, Pq, Pp, Kp, mw, D, nb, size, safe; int wide;
    const double *X; const i32 *y; double lam, lr; opt_t o; npgen *g; potrf_t potrf;
    double *last, *zero;
    /* the table */
    double *tab, *TU; u64 *mask; double *n2, *kn2; double *at;  /* tab: K = 2: 8 numbers a row (base R M U c at n2 -), else P and L (Kp each); TU: weights; kn2 = k |x|^2 */
    real *sa, *so, *st; unsigned char *seen, *todo, *flag;       /* scan: base / radius, own / radius, path at the last visit */
    i32 *wait; i64 nwait;
    /* means */
    double *Jbar, *G, *W, *m, *Nx, *NS, *g_, *A, *B; int haveG;
    double *H, *big, *mat, *dinv, *Sig, *add, *addf, *dS, *rhs, *tmpH, *sq, *count; char *used; double trH, sq_rows, mean2, n2sum, *psum;
    double scale, prior, ridge, first_extra; int exactG;
    /* order */
    i32 *order, *queue, *idx, *oth; i64 pos, left, nq, qpos, n_again, n_long; int first; double *law, *cum; int havelaw; real *sc;
    i64 t, nseen, refresh, check, next_refresh, next_check;
    double travel, speed, limit, ratio, pb1, share;
    real ring[1032]; i64 nring, pring; double qlo, qhi; int fresh_ratio;
    /* work */
    double *z, *e, *packB, *packW, *chg, *siz, *ch; i32 *pr, *pq; i64 cap; double *u4;
    /* conjugate gradients */
    double *x, *Mx, *Hx, *q, *u, *Mu, *Hu, *yy, *inv, *idi; int haveM, haveinv; double age, renew_at; i64 fresh_steps;
    i64 grads, paid, other, short_, reread, apart, balanced, npay, nfac, ncheck, cg_steps, cg_solves, cg_worst, renewals; double mul;
    double *prof; u64 rng[16];
} T;

INL double hsum(v4 a) { __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1)); return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s))); }
INL v4 vabs(v4 a) { return _mm256_andnot_pd(S1(-0.0), a); }
/* log(x), x > 0 normal: x = 2^e m, m in [sqrt(1/2), sqrt 2); log m = 2 artanh s, s = (m - 1)/(m + 1), series in s^2 <= 0.0295 */
INL v4 vlog(v4 x) {
    const __m256i i = _mm256_castpd_si256(x), t = _mm256_add_epi64(i, _mm256_set1_epi64x(0x4000000000000000ll - 0x3fe6a09e667f3bcdll)), k = _mm256_srli_epi64(t, 52);
    const v4 e = SUB(_mm256_castsi256_pd(_mm256_or_si256(k, _mm256_set1_epi64x(0x4330000000000000ll))), S1(4503599627370496.0 + 1024.0));
    const v4 m = _mm256_castsi256_pd(_mm256_sub_epi64(i, _mm256_sub_epi64(_mm256_slli_epi64(k, 52), _mm256_set1_epi64x(0x4000000000000000ll))));
    const v4 s = DIV(SUB(m, S1(1)), ADD(m, S1(1))), w = MUL(s, s);
    v4 p = S1(1.0 / 23);
    for (int j = 21; j >= 3; j -= 2) p = FM(p, w, S1(1.0 / j));
    const v4 s2 = ADD(s, s);
    return FM(e, S1(6.93147180369123816490e-01), FM(e, S1(1.90821492927058770002e-10), FM(MUL(s2, w), p, s2)));
}

/* ---------------------------------------------------------------- random numbers: numpy's stream (as numpy.random.Generator consumes it), or a fast one */
static double unif(T *t) { return t->g ? t->g->next_double(t->g->state) : (wy() >> 11) * 0x1p-53; }
static void permute(T *t, i32 *a, i64 n) {
    if (!t->g) { shuffle(a, n); return; }
    for (i64 i = n - 1; i > 0; i--) {                        /* masked rejection (random_interval) */
        u64 mask = i, v;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16;
        while ((v = (t->g->next_uint32(t->g->state) & mask)) > (u64)i) ;
        i32 s = a[i]; a[i] = a[v]; a[v] = s;
    }
}
static u64 lemire(npgen *g, uint32_t r) {
    if (!r) return 0;
    uint32_t e = r + 1; u64 m = (u64)g->next_uint32(g->state) * e;
    if ((uint32_t)m < e) { uint32_t th = (UINT32_MAX - r) % e; while ((uint32_t)m < th) m = (u64)g->next_uint32(g->state) * e; }
    return m >> 32;
}
static int cmp32(const void *a, const void *b) { return *(const i32 *)a - *(const i32 *)b; }
/* s distinct rows, at a[0..s) (a: work space of n entries, a permutation of the rows on return when the fast generator is used) */
static void sample(T *t, i32 *a, i64 n, i64 s) {
    if (!t->g) {
        for (i64 i = 0; i < n; i++) a[i] = i;
        for (i64 i = 0; i < s; i++) { i64 j = i + below((uint32_t)wy(), n - i); i32 v = a[i]; a[i] = a[j]; a[j] = v; }
        return;
    }
    npgen *g = t->g;                                         /* Generator.choice(n, s, replace=False), then sorted */
    if (n > 10000 && s > n / 50) {
        for (i64 i = 0; i < n; i++) a[i] = i;
        i64 stop = n - s > 1 ? n - s : 1;
        for (i64 i = n - 1; i >= stop; i--) { i64 j = lemire(g, i); i32 v = a[j]; a[j] = a[i]; a[i] = v; }
        memmove(a, a + n - s, 4 * s);
    } else {
        memset(t->flag, 0, n);
        for (i64 j = n - s, k = 0; j < n; j++, k++) { i64 v = lemire(g, j); if (t->flag[v]) v = j; t->flag[v] = 1; a[k] = v; }
        for (i64 i = s - 1; i >= 1; i--) lemire(g, i);       /* the shuffle, without effect on the set */
        memset(t->flag, 0, n);
    }
    qsort(a, s, 4, cmp32);
}
/* four generators side by side (xoshiro256+, Blackman and Vigna, public domain) for the draws of a payment */
INL __m256i rot(__m256i x, int k) { return _mm256_or_si256(_mm256_slli_epi64(x, k), _mm256_srli_epi64(x, 64 - k)); }
INL v4 unif4(__m256i *s) {
    __m256i r = _mm256_add_epi64(s[0], s[3]), q = _mm256_slli_epi64(s[1], 17);
    s[2] = _mm256_xor_si256(s[2], s[0]); s[3] = _mm256_xor_si256(s[3], s[1]); s[1] = _mm256_xor_si256(s[1], s[2]); s[0] = _mm256_xor_si256(s[0], s[3]);
    s[2] = _mm256_xor_si256(s[2], q); s[3] = rot(s[3], 45);
    return SUB(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(r, 12), _mm256_set1_epi64x(0x3ff0000000000000ll))), S1(1));
}

/* ---------------------------------------------------------------- symmetric matrices, by blocks of 8 */
INL const double *row(const T *t, i32 e) { return e >= t->safe ? t->last + (e - t->safe) * t->ldw : t->X + (i64)e * t->d; }
INL void ptr8(const double **x, const double *A, i64 ld) { for (int r = 0; r < 8; r++) x[r] = A + r * ld; }
INL __m256i tail(i64 r) { static const i64 m[8] = {-1, -1, -1, -1, 0, 0, 0, 0}; return _mm256_loadu_si256((const __m256i *)(m + 4 - r)); }

/* C (8 x 8, rows ld apart) += sum over r < k of W[8 r + .] B[8 r + .]^T */
static void kern(i64 k, const double *W, const double *B, double *C, i64 ld) {
    for (int h = 0; h < 8; h += 4) {
        v4 a0 = Z0, a1 = Z0, b0 = Z0, b1 = Z0, c0 = Z0, c1 = Z0, d0 = Z0, d1 = Z0;
        for (i64 r = 0; r < k; r++) {
            const v4 p = LD(B + 8 * r), q = LD(B + 8 * r + 4); v4 s;
            s = _mm256_broadcast_sd(W + 8 * r + h); a0 = FM(s, p, a0); a1 = FM(s, q, a1);
            s = _mm256_broadcast_sd(W + 8 * r + h + 1); b0 = FM(s, p, b0); b1 = FM(s, q, b1);
            s = _mm256_broadcast_sd(W + 8 * r + h + 2); c0 = FM(s, p, c0); c1 = FM(s, q, c1);
            s = _mm256_broadcast_sd(W + 8 * r + h + 3); d0 = FM(s, p, d0); d1 = FM(s, q, d1);
        }
        double *c = C + h * ld;
        ST(c, ADD(LD(c), a0)); ST(c + 4, ADD(LD(c + 4), a1)); c += ld; ST(c, ADD(LD(c), b0)); ST(c + 4, ADD(LD(c + 4), b1)); c += ld;
        ST(c, ADD(LD(c), c0)); ST(c + 4, ADD(LD(c + 4), c1)); c += ld; ST(c, ADD(LD(c), d0)); ST(c + 4, ADD(LD(c + 4), d1));
    }
}
#define GR 128
/* H += sum over j < k of w_j x_j x_j^T, x_j the row idx[j] of the data */
static void gram(T *t, double *H, i64 ld, i64 k, const i32 *idx, const double *w) {
    const i64 d = t->d, np = t->ldw / 8, full = d / 8; const int r = d % 8;
    const __m256i m0 = tail(r > 4 ? 4 : r), m1 = tail(r > 4 ? r - 4 : 0);
    double *B = t->packB, *Y = t->packW;
    for (i64 j0 = 0; j0 < k; j0 += GR) {
        const i64 c = k - j0 < GR ? k - j0 : GR;
        for (i64 j = 0; j < c; j++) {
            const double *x = row(t, idx[j0 + j]); const v4 s = S1(w[j0 + j]);
            if (j0 + j + 8 < k) { const double *f = row(t, idx[j0 + j + 8]); for (i64 l = 0; l < d && l < 128; l += 8) PF(f + l); }
            double *p = B + 8 * j, *q = Y + 8 * j;
            for (i64 b = 0; b < full; b++, p += 8 * GR, q += 8 * GR) { v4 u = LD(x + 8 * b), v = LD(x + 8 * b + 4); ST(p, u); ST(p + 4, v); ST(q, MUL(s, u)); ST(q + 4, MUL(s, v)); }
            if (r) { v4 u = _mm256_maskload_pd(x + 8 * full, m0), v = r > 4 ? _mm256_maskload_pd(x + 8 * full + 4, m1) : Z0; ST(p, u); ST(p + 4, v); ST(q, MUL(s, u)); ST(q + 4, MUL(s, v)); }
        }
        for (i64 I = 0; I < np; I++) for (i64 J = 0; J <= I; J++) kern(c, Y + I * 8 * GR, B + J * 8 * GR, H + 8 * I * ld + 8 * J, ld);
    }
    t->mul += (double)k * (0.5 * d * (d + 1) + d);
}
/* y = A x, order n (a multiple of 8) */
static void symv(const double *A, i64 n, i64 ld, const double *x, double *y) {
    memset(y, 0, 8 * n);
    for (i64 I = 0; I < n; I += 8) {
        const double *r[8]; double z[8];
        ptr8(r, A + I * ld, ld);
        fwd81_d(r, x, I + 8, z);
        if (I) bwd81_d(r, x + I, I, y);
        ST(y + I, ADD(LD(y + I), LD(z))); ST(y + I + 4, ADD(LD(y + I + 4), LD(z + 4)));
    }
}
/* A = L L^T in place (lower triangle by blocks), order n, a multiple of 8; di: inverses of the diagonal of L. Returns 1 if A is not positive definite. */
static int chol(double *A, i64 n, i64 ld, double *di, potrf_t potrf, i64 own) {
    if (n > own) {
        int N = n, L = ld, info; potrf("U", &N, A, &L, &info);   /* rows here = columns there */
        if (info) return 1;
        for (i64 i = 0; i < n; i++) di[i] = 1 / A[i * ld + i];
        return 0;
    }
    for (i64 J = 0; J < n; J += 8) {
        double *LJ = A + J * ld, F[64];
        for (i64 I = J; I < n; I += 8) {
            const double *x[8]; double z[64], Q[64];
            ptr8(x, A + I * ld, ld);
            if (J) fwd_all_d(x, LJ, ld, 8, J, z); else memset(z, 0, sizeof z);
            for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) Q[c * 8 + r] = x[r][J + c] - z[c * 8 + r];
            if (I == J) {
                for (int c = 0; c < 8; c++) {
                    double p = Q[c * 9];
                    for (int e = 0; e < c; e++) p -= F[e * 8 + c] * F[e * 8 + c];
                    if (!(p > 0)) return 1;
                    p = sqrt(p); const double ip = di[J + c] = 1 / p; F[c * 9] = p;
                    for (int r = c + 1; r < 8; r++) { double v = Q[c * 8 + r]; for (int e = 0; e < c; e++) v -= F[e * 8 + c] * F[e * 8 + r]; F[c * 8 + r] = v * ip; }
                }
                for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) LJ[r * ld + J + c] = c <= r ? F[c * 8 + r] : 0;
            } else {
                for (int c = 0; c < 8; c++) {
                    v4 a = LD(Q + 8 * c), b = LD(Q + 8 * c + 4);
                    for (int e = 0; e < c; e++) { v4 f = S1(F[e * 8 + c]); a = _mm256_fnmadd_pd(f, LD(Q + 8 * e), a); b = _mm256_fnmadd_pd(f, LD(Q + 8 * e + 4), b); }
                    v4 f = S1(di[J + c]); ST(Q + 8 * c, MUL(f, a)); ST(Q + 8 * c + 4, MUL(f, b));
                }
                for (int r = 0; r < 8; r++) { double *w = A + (I + r) * ld + J; for (int c = 0; c < 8; c++) w[c] = Q[c * 8 + r]; }
            }
        }
    }
    return 0;
}
/* x = (L L^T)^(-1) x */
static void solve(const double *L, i64 n, i64 ld, const double *di, double *x) {
    const double *r[8]; double z[8];
    for (i64 J = 0; J < n; J += 8) {
        ptr8(r, L + J * ld, ld);
        if (J) { fwd81_d(r, x, J, z); for (int i = 0; i < 8; i++) x[J + i] -= z[i]; }
        for (int i = 0; i < 8; i++) { double v = x[J + i]; for (int j = 0; j < i; j++) v -= r[i][J + j] * x[J + j]; x[J + i] = v * di[J + i]; }
    }
    for (i64 J = n - 8; J >= 0; J -= 8) {
        ptr8(r, L + J * ld, ld);
        for (int i = 7; i >= 0; i--) { double v = x[J + i] * di[J + i]; x[J + i] = v; for (int j = 0; j < i; j++) x[J + j] -= r[i][J + j] * v; }
        if (J) { for (int i = 0; i < 8; i++) z[i] = -x[J + i]; bwd81_d(r, z, J, x); }
    }
}
static double nth(double *a, i64 n, i64 k) {                 /* the k-th smallest, k >= 0; reorders a: a[j >= k] >= it */
    i64 lo = 0, hi = n - 1;
    while (lo < hi) {
        double p = a[(lo + hi) / 2]; i64 i = lo, j = hi;
        while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { double s = a[i]; a[i] = a[j]; a[j] = s; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return a[k];
}

/* ---------------------------------------------------------------- which rows are read */
static void data_moment(T *t) {
    const double c = 1 / t->sq_rows, m = t->first ? t->mean2 / t->d : 0;
    for (i64 j = 0; j < t->ldw; j += 4) {
        v4 r = FM(LD(t->sq + j), S1(c), DIV(S1(m), ADD(S1(1), LD(t->count + j))));
        ST(t->add + j, MAX_(Z0, SUB(r, LD(t->dS + j))));
    }
    if (t->ldw > t->d) for (i64 j = t->d; j < t->ldw; j++) t->add[j] = 0;
}
/* quantile of the last 1,024 ratios (linear interpolation, as numpy) */
static double quantile(T *t) {
    const i64 N = t->nring < 1024 ? t->nring : 1024; const double h = t->o.quantile * (N - 1); const i64 k = (i64)h; const double f = h - k;
    double a[1032], x, y; i64 c = 0, under = 0;
    if (N >= 256 && t->qhi > t->qlo) {
        const RV lo = R(set1)(t->qlo), hi = R(set1)(t->qhi);
        for (i64 i = 0; i < N; i += RL) {
            RV v = R(loadu)(t->ring + i); int l = R(movemask)(R(cmp)(v, lo, _CMP_LT_OQ)), g = R(movemask)(R(cmp)(v, hi, _CMP_GT_OQ));
            under += __builtin_popcount(l);
            for (int m = ~(l | g) & ((1 << RL) - 1); m; m &= m - 1) a[c++] = t->ring[i + __builtin_ctz(m)];   /* entries beyond N: 1e30 */
        }
    }
    if (!(k >= under && k + 1 < under + c)) { for (c = 0; c < N; c++) a[c] = t->ring[c]; under = 0; t->qhi = t->qlo = 0; }
    x = nth(a, c, k - under); y = x;
    if (f > 0) { y = 1e300; for (i64 i = k - under + 1; i < c; i++) if (a[i] < y) y = a[i]; }
    double w = t->qhi > t->qlo ? 0.5 * (t->qhi - t->qlo) * (c > 90 ? 0.7 : c < 40 ? 1.4 : 1) : 0.08 * x;
    t->qlo = x - w; t->qhi = x + w;
    return f >= 0.5 ? y - (y - x) * (1 - f) : x + (y - x) * f;
}
/* the rows whose logits will have moved by more than their radius before the next check, in increasing order, the worst `most` if there are more; sets the longest step */
static i64 out_of_date(T *t, i64 most) {
    const i64 n = t->n; i64 k = 0; double sum = 0;
    const RV rat = R(set1)(t->ratio), Tv = R(set1)(t->travel + t->check * t->speed), one = R(set1)(1);
    for (i64 i0 = 0; i0 < n; i0 += 1024) {
        const i64 i1 = i0 + 1024 < n ? i0 + 1024 : n; RV p0 = R(setzero)(), p1 = R(setzero)();
        for (i64 i = i0; i < i1; i += 2 * RL) {
            RV q0 = R(max)(R(mul)(rat, R(loadu)(t->sa + i)), R(loadu)(t->so + i)), q1 = R(max)(R(mul)(rat, R(loadu)(t->sa + i + RL)), R(loadu)(t->so + i + RL));
            p0 = R(add)(p0, q0); p1 = R(add)(p1, q1);
            q0 = R(mul)(q0, R(sub)(Tv, R(loadu)(t->st + i))); q1 = R(mul)(q1, R(sub)(Tv, R(loadu)(t->st + i + RL)));
            int m = R(movemask)(R(cmp)(q0, one, _CMP_GT_OQ)) | R(movemask)(R(cmp)(q1, one, _CMP_GT_OQ)) << RL;
            if (m) { real s[2 * RL]; R(storeu)(s, q0); R(storeu)(s + RL, q1); for (; m; m &= m - 1) { int b = __builtin_ctz(m); t->queue[k] = i + b; t->sc[k++] = s[b]; } }
        }
        real s[RL]; R(storeu)(s, R(add)(p0, p1)); for (int b = 0; b < RL; b++) sum += s[b];
    }
    t->limit = t->b / fmax(sum, 1e-300);
    if (k > most) {
        double *a = malloc(8 * k + 8); i64 q = 0;
        for (i64 j = 0; j < k; j++) a[j] = t->sc[j];
        const double cut = nth(a, k, k - most); free(a);
        for (i64 j = 0; j < k && q < most; j++) if (t->sc[j] >= cut) t->queue[q++] = t->queue[j];
        k = q;
    }
    t->ncheck++; t->mul += 3.0 * n;
    return k;
}
/* t->idx: *n1 new rows of the pass, then *n2 other rows (entries out of date, long rows) */
static void rows(T *t, i64 *n1, i64 *n2) {
    const i64 n = t->n, b = t->b;
    for (;;) {
        if (t->pos >= n) {
            if (t->first) {
                double m2 = 0, m4 = 0;
                t->first = 0; data_moment(t);
                for (i64 i = 0; i < n; i++) { m2 += t->n2[i]; m4 += t->n2[i] * t->n2[i]; }
                m2 /= n; m4 /= n; t->n_long = (i64)rint(b * t->o.lng * (1 - m2 * m2 / m4));
            }
            t->pos = 0; t->left = n;
            if (t->g) for (i64 i = 0; i < n; i++) t->order[i] = i;
            permute(t, t->order, n); memset(t->todo, 1, n);
        }
        if (t->t >= t->next_check && t->nseen) {
#ifdef PROFILE
            const double c0 = now();
#endif
            if (t->fresh_ratio) { t->ratio = quantile(t); t->fresh_ratio = 0; }
            t->nq = out_of_date(t, (i64)(t->o.again * b * t->check)); t->qpos = 0;
            permute(t, t->queue, t->nq);
            const i64 a = (i64)(t->o.again * b), c = (t->nq + t->check - 1) / t->check;
            t->n_again = a < c ? a : c; t->next_check = t->t + t->check; t->reread += t->nq;
#ifdef PROFILE
            const double c1 = now() - c0; t->prof[S_CHECK] += c1; t->prof[S_ROWS] -= c1;
#endif
        }
        i64 k = t->nq - t->qpos < t->n_again ? t->nq - t->qpos : t->n_again; i32 *ex = t->oth;
        memcpy(ex, t->queue + t->qpos, 4 * k); t->qpos += k;
        if (t->n_long) {
            const i64 nb = (n + 15) / 16;
            if (!t->havelaw || t->t % t->refresh == 0) {
                v4 s0 = Z0; for (i64 i = 0; i < n; i += 4) s0 = ADD(s0, LD(t->kn2 + i));
                const double sk = hsum(s0); double c = 0;
                const v4 base = S1(0.1 / n), f = S1(0.45 / sk), e = S1(0.45 / t->n2sum);
                for (i64 q = 0; q < nb; q++) {
                    v4 p = Z0;
                    for (i64 i = 16 * q; i < 16 * q + 16; i += 4) { v4 w = FM(f, LD(t->kn2 + i), FM(e, LD(t->n2 + i), base)); ST(t->law + i, w); p = ADD(p, w); }
                    if (q == nb - 1) { double w = 0; for (i64 i = 16 * q; i < n; i++) w += t->law[i]; c += w; } else c += hsum(p);
                    t->cum[q] = c;
                }
                t->havelaw = 1; t->mul += 2.0 * n;
            }
            i32 dr[t->n_long];
            const double top = t->cum[nb - 1];
            for (i64 j = 0; j < t->n_long; j++) {
                double v = unif(t) * top; const double *c = t->cum; i64 len = nb;
                while (len > 1) { i64 h = len / 2; c = c[h - 1] <= v ? c + h : c; len -= h; }
                i64 q = c - t->cum; if (q >= nb) q = nb - 1;
                if (q) v -= t->cum[q - 1];
                i64 i = 16 * q; while (i < 16 * q + 15 && i < n - 1 && (v -= t->law[i]) >= 0) i++;
                dr[j] = i;
            }
            if (t->g) {
                memcpy(ex + k, dr, 4 * t->n_long); k += t->n_long; qsort(ex, k, 4, cmp32);
                i64 q = 0; for (i64 j = 0; j < k; j++) if (!q || ex[j] != ex[q - 1]) ex[q++] = ex[j];
                k = q;
            } else {
                for (i64 j = 0; j < k; j++) t->flag[ex[j]] |= 2;
                for (i64 j = 0; j < t->n_long; j++) if (!(t->flag[dr[j]] & 2)) { t->flag[dr[j]] |= 2; ex[k++] = dr[j]; }
                for (i64 j = 0; j < k; j++) t->flag[ex[j]] &= 1;
            }
        }
        for (i64 j = 0; j < k; j++) { t->left -= t->todo[ex[j]]; t->todo[ex[j]] = 0; }
        i64 take = b - k > 1 ? b - k : 1, m = 0; if (take > n - t->pos) take = n - t->pos;
        for (i64 j = t->pos; j < t->pos + take; j++) { const i32 i = t->order[j]; t->idx[m] = i; m += t->todo[i]; t->todo[i] = 0; }
        t->pos += take;
        memcpy(t->idx + m, ex, 4 * k);
        if (m + k) { *n1 = m; *n2 = k; return; }
    }
}

/* ---------------------------------------------------------------- first moment */
/* eight rows read in the first pass: their lengths, the squares of the columns, how often a column is not zero */
static void meet8(const double *const *x, i64 d, double *n2, double *sq, double *ct) {
    v4 a[8]; for (int r = 0; r < 8; r++) a[r] = Z0;
    for (i64 j = 0; j < d; j += 4) {
        const __m256i m = tail(d - j < 4 ? d - j : 4); v4 s = Z0, c = LD(ct + j);
#pragma GCC unroll 8
        for (int r = 0; r < 8; r++) { v4 v = _mm256_maskload_pd(x[r] + j, m), w = MUL(v, v); a[r] = ADD(a[r], w); s = ADD(s, w); c = ADD(c, _mm256_and_pd(_mm256_cmp_pd(v, Z0, _CMP_NEQ_OQ), S1(1))); }
        ST(sq + j, ADD(LD(sq + j), s)); ST(ct + j, c);
    }
    hsum4_d(a[0], a[1], a[2], a[3], n2); hsum4_d(a[4], a[5], a[6], a[7], n2 + 4);
}
INL void tr4(v4 *a) {
    v4 p = _mm256_unpacklo_pd(a[0], a[1]), q = _mm256_unpackhi_pd(a[0], a[1]), r = _mm256_unpacklo_pd(a[2], a[3]), s = _mm256_unpackhi_pd(a[2], a[3]);
    a[0] = _mm256_permute2f128_pd(p, r, 0x20); a[1] = _mm256_permute2f128_pd(q, s, 0x20); a[2] = _mm256_permute2f128_pd(p, r, 0x31); a[3] = _mm256_permute2f128_pd(q, s, 0x31);
}
static void ring_push(T *t, double v) { t->ring[t->pring] = v; t->pring = (t->pring + 1) & 1023; t->nring++; t->fresh_ratio = 1; }
/* 1 / log(1 + 2 radius / sqrt(2 k)): inverse of the distance that the logits of a row may travel, up to its speed */
INL v4 inv_radius(const T *t, v4 k) {
    v4 c = MIN_(S1(1), MAX_(S1(2e-12), ADD(k, k)));
    return DIV(S1(1), vlog(ADD(S1(1), DIV(S1(2 * t->o.radius), _mm256_sqrt_pd(c)))));
}
/* scores in z -> what the table did not predict, in e (class a, row r at 8 a + r); the table is brought up to date. Two classes. */
static void table2(T *t, const i32 *ix, int m, const double *z, const double *nn, double *e) {
    for (int h = 0; h < 8; h += 4) {
        if (h >= m) { ST(e + h, Z0); continue; }
        double *r[4], pad[4][8] __attribute__((aligned(32))); v4 a[4], b[4];
        for (int i = 0; i < 4; i++) {
            if (h + i < m) { r[i] = t->tab + 8 * (i64)ix[h + i]; if (nn) { r[i][6] = nn[h + i]; r[i][0] = sqrt(nn[h + i] / t->mean2); } } else { r[i] = pad[i]; memset(pad[i], 0, 64); }
            a[i] = _mm256_load_pd(r[i]); b[i] = _mm256_load_pd(r[i] + 4);
        }
        tr4(a); tr4(b);                                      /* a: base R M U    b: c at n2 - */
        double yy[4]; for (int i = 0; i < 4; i++) yy[i] = h + i < m ? t->y[ix[h + i]] : 0;
        const v4 one = S1(1), y1 = _mm256_cmp_pd(LD(yy), Z0, _CMP_NEQ_OQ);
        v4 M = LD(z + h); M = MAX_(S1(-LMIN), MIN_(S1(LMIN), ADD(M, M)));
        const v4 up = _mm256_cmp_pd(M, Z0, _CMP_GE_OQ), E = vexp_d(SUB(Z0, vabs(M))), big = DIV(one, ADD(one, E)), sml = MUL(E, big);
        const v4 p1 = _mm256_blendv_pd(sml, big, up), p0 = _mm256_blendv_pd(big, sml, up), Rn = _mm256_blendv_pd(p1, SUB(Z0, p0), y1), c = MUL(big, sml);
        const v4 dM = SUB(M, a[2]), tr = S1(t->travel);
        ST(e + h, _mm256_fnmadd_pd(a[3], dM, SUB(Rn, a[1])));
        const v4 k = MAX_(Z0, SUB(one, FM(big, big, MUL(sml, sml)))), ir = inv_radius(t, k);
        const v4 own = DIV(vabs(dM), MAX_(S1(1e-12), SUB(tr, b[1]))), rel = DIV(own, MAX_(S1(1e-12), a[0]));
        double kn[4], sa[4], so[4], rl[4];
        ST(kn, MUL(k, b[2])); ST(sa, MUL(a[0], ir)); ST(so, MUL(own, ir)); ST(rl, rel);
        a[1] = Rn; a[2] = M; b[0] = c; b[1] = tr; tr4(a); tr4(b);
        for (int i = 0; i < 4 && h + i < m; i++) {
            const i32 j = ix[h + i];
            _mm256_store_pd(r[i], a[i]); _mm256_store_pd(r[i] + 4, b[i]);
            t->kn2[j] = kn[i]; t->sa[j] = sa[i]; t->st[j] = t->travel;
            if (t->seen[j]) { t->so[j] = so[i]; ring_push(t, rl[i]); } else { t->seen[j] = 1; t->nseen++; t->n2[j] = r[i][6]; }
            if (!(t->flag[j] & 1)) { t->flag[j] |= 1; t->wait[t->nwait++] = j; }
        }
    }
}
/* the same, K > 2 */
static void tableK(T *t, const i32 *ix, int m, double *z, const double *nn, double *e) {
    const i64 K = t->K, Kp = t->Kp; double p[8 * K], ks[8], ir[8], *l = z;
    for (int h = 0; h < 8; h += 4) {
        v4 mx = LD(z + h), s = Z0, s2 = Z0;
        for (i64 a = 1; a < K; a++) mx = MAX_(mx, LD(z + 8 * a + h));
        for (i64 a = 0; a < K; a++) { v4 v = SUB(LD(z + 8 * a + h), mx), x = vexp_d(MAX_(S1(-700), v)); s = ADD(s, x); ST(l + 8 * a + h, v); ST(p + 8 * a + h, x); }
        const v4 ls = vlog(s), is = DIV(S1(1), s);
        for (i64 a = 0; a < K; a++) { v4 x = MUL(LD(p + 8 * a + h), is); ST(p + 8 * a + h, x); s2 = FM(x, x, s2); ST(l + 8 * a + h, MAX_(S1(-LMIN), SUB(LD(l + 8 * a + h), ls))); }
        const v4 k = MAX_(Z0, SUB(S1(1), s2)); ST(ks + h, k); ST(ir + h, inv_radius(t, k));
    }
    for (int r = 0; r < 8; r++) {
        if (r >= m) { for (i64 a = 0; a < K; a++) e[8 * a + r] = 0; continue; }
        const i32 i = ix[r]; double *P = t->tab + 2 * Kp * (i64)i, *L = P + Kp;
        if (r + 1 < m) for (i64 a = 0; a < 2 * Kp; a += 8) PF(t->tab + 2 * Kp * (i64)ix[r + 1] + a);
        if (nn) t->n2[i] = nn[r];
        const double base = sqrt(t->n2[i] / t->mean2);
        if (!t->seen[i]) {
            for (i64 a = 0; a < K; a++) { e[8 * a + r] = P[a] = p[8 * a + r]; L[a] = l[8 * a + r]; t->psum[a] += P[a]; }
            e[8 * t->y[i] + r] -= 1; t->seen[i] = 1; t->nseen++; t->so[i] = 0;
        } else {
            double dl[K], av[K]; i64 top = 0;
            for (i64 a = 0; a < K; a++) { const double q = p[8 * a + r], f = q - P[a]; dl[a] = l[8 * a + r] - L[a]; av[a] = 0.5 * (q + P[a]); if (av[a] > av[top]) top = a; e[8 * a + r] = f; t->psum[a] += f; P[a] = q; L[a] = l[8 * a + r]; }
            const double *U = t->TU + t->Pp * i; const u64 *mk = t->mask + t->mw * i;
            for (i64 w = 0; w < t->mw; w++) for (u64 v = mk[w]; v; v &= v - 1) {
                const i64 q = 64 * w + __builtin_ctzll(v); const i32 a = t->pq[2 * q], c = t->pq[2 * q + 1]; const double x = U[q] * (dl[a] - dl[c]);
                e[8 * a + r] -= x; e[8 * c + r] += x;
            }
            double s1 = 0, s2 = 0, q1 = 0, q2 = 0;           /* mean square move over the pairs of classes, weights p_a p_c, from the largest class */
            for (i64 a = 0; a < K; a++) { const double q = av[a], x = dl[a] - dl[top], y = a == top ? 0 : q; s1 += q * x; s2 += q * x * x; q1 += y; q2 += y * y; }
            const double w = av[top] * q1 + 0.5 * (q1 * q1 - q2), mv = w > 1e-290 ? sqrt(fmax((av[top] + q1) * s2 - s1 * s1, 0) / w) : 0, own = mv / fmax(t->travel - t->at[i], 1e-12);
            t->so[i] = own * ir[r]; ring_push(t, own / fmax(base, 1e-12));
        }
        t->kn2[i] = ks[r] * t->n2[i]; t->sa[i] = base * ir[r]; t->st[i] = t->travel; t->at[i] = t->travel;
        if (!(t->flag[i] & 1)) { t->flag[i] |= 1; t->wait[t->nwait++] = i; }
    }
}
/* rows ix[0..m) are read at W: Acc = sum of e_i x_i^T */
static void read_rows(T *t, const i32 *ix, i64 m, i64 ahead, double *Acc, int meet, double *keep, double *len) {
    const i64 Ke = t->Ke, ldw = t->ldw, lines = t->d / 8 + 1 < 16 ? t->d / 8 + 1 : 16;
    memset(Acc, 0, 8 * t->size);
    for (i64 r0 = 0; r0 < m; r0 += 8) {
        const int mr = m - r0 < 8 ? m - r0 : 8; const double *x[8]; double nn[8], *e = keep ? keep + r0 * Ke : t->e;
        for (int r = 0; r < mr; r++) {
            x[r] = row(t, ix[r0 + r]);
            if (r0 + r + 16 < ahead) {
                const i32 f = ix[r0 + r + 16]; const double *q = t->X + (i64)f * t->d;
                for (i64 l = 0; l < lines; l++) PF(q + 8 * l);
                PF(t->tab + (Ke == 1 ? 8 : 2 * t->Kp) * (i64)f);
            }
        }
        for (int r = mr; r < 8; r++) x[r] = t->zero;
        fwd_all_d(x, t->W, ldw, Ke, t->d, t->z);
        if (meet) { meet8(x, t->d, nn, t->sq, t->count); for (int r = 0; r < mr; r++) { len[r0 + r] = nn[r]; if (!t->seen[ix[r0 + r]]) t->n2sum += nn[r]; } }
        if (Ke == 1) table2(t, ix + r0, mr, t->z, meet ? nn : NULL, e); else tableK(t, ix + r0, mr, t->z, meet ? nn : NULL, e);
        bwd_all_d(x, e, Ke, t->d, Acc, ldw);
    }
    if (ldw > t->d) for (i64 a = 0; a < Ke; a++) for (i64 j = t->d; j < ldw; j++) Acc[a * ldw + j] = 0;
    t->mul += (double)m * (Ke * (2.0 * t->d + 2) + (Ke == 1 ? 12 : 8 * Ke + 8) + (meet ? t->d : 0));
}
/* y = H[x] */
static void product(T *t, const double *x, double *y) {
    const i64 d = t->d, K = t->K, ldw = t->ldw, K1 = K - 1;
    if (K == 2) { symv(t->H, ldw, ldw, x, y); for (i64 j = 0; j < ldw; j++) y[j] *= 2; t->mul += (double)d * d; return; }
    if (t->wide) {
        memset(y, 0, 8 * t->size);
        for (i64 q = 0; q < t->Pq; q++) if (t->used[q]) {
            double *u = t->rhs, *v = u + ldw, *ya = y + t->pq[2 * q] * ldw, *yc = y + t->pq[2 * q + 1] * ldw; const double *a = x + t->pq[2 * q] * ldw, *c = x + t->pq[2 * q + 1] * ldw;
            for (i64 j = 0; j < ldw; j++) u[j] = a[j] - c[j];
            symv(t->H + q * ldw * ldw, ldw, ldw, u, v);
            for (i64 j = 0; j < ldw; j++) { ya[j] += v[j]; yc[j] -= v[j]; }
            t->mul += (double)d * d;
        }
        return;
    }
    double *u = t->rhs, *v = u + t->nb; const double *last = x + K1 * ldw; double *yl = y + K1 * ldw;
    for (i64 a = 0; a < K1; a++) for (i64 j = 0; j < d; j++) u[a * d + j] = x[a * ldw + j] - last[j];
    symv(t->big, t->nb, t->nb, u, v); t->mul += (double)t->D * t->D;
    memset(yl, 0, 8 * ldw);
    for (i64 a = 0; a < K1; a++) for (i64 j = 0; j < d; j++) { const double w = v[a * d + j]; y[a * ldw + j] = w; yl[j] -= w; }
}
static void gradient(T *t) {
    const i64 n = t->n, N = t->size, Ke = t->Ke, ldw = t->ldw; i64 b1, b2; double *A = t->A, *B = t->B, *g = t->g_, *G = t->G;
    TIC
    rows(t, &b1, &b2);
    TOC(S_ROWS)
    const int meet = t->first && b1; const i64 m = b1 + b2; double len[meet ? m : 1];
    const i64 before = t->nseen;
    read_rows(t, t->idx, b1, m, A, meet, meet ? t->e + 8 * Ke : NULL, len);
    if (b2) read_rows(t, t->idx + b1, b2, b2, B, meet, NULL, len + (meet ? b1 : 0));
    t->grads += m; const i64 nn = b1;
    if (meet) {
        t->sq_rows += m; data_moment(t);
        const double lim = t->o.apart * t->n2sum / (before + b1); i64 far = 0;
        for (i64 j = 0; j < b1; j++) far += len[j] > lim;
        if (far && far < b1) {                               /* a row much longer than the mean speaks for itself only: its term goes from A to B */
            if (!b2) memset(B, 0, 8 * N);
            for (i64 j = 0; j < nn; j++) if (len[j] > lim) {
                const double *x = row(t, t->idx[j]), *e = t->e + 8 * Ke + (j / 8) * 8 * Ke + j % 8;
                for (i64 a = 0; a < Ke; a++) { const double c = e[8 * a]; double *p = A + a * ldw, *q = B + a * ldw; for (i64 k = 0; k < t->d; k++) { p[k] -= c * x[k]; q[k] += c * x[k]; } }
            }
            b1 -= far; b2 += far; t->left -= far; t->apart += far;
        }
    }
    TOC(S_READ)
    if (!t->haveG) {
        product(t, t->W, G);
        for (i64 j = 0; j < N; j += 4) ST(G + j, ADD(ADD(LD(t->Jbar + j), LD(G + j)), MUL(S1(t->lam), LD(t->W + j))));
        t->haveG = 1;
    }
    const v4 wa = S1((double)t->left / n / (b1 > 1 ? b1 : 1)), wn = S1(1.0 / n), c1 = S1(t->o.beta1), c2 = S1(1 - t->o.beta1);
    double *J = t->Jbar, *mm = t->m;
    for (i64 j = 0; j < N; j += 4) {
        const v4 a = LD(A + j), b = b2 ? LD(B + j) : Z0, G0 = LD(G + j), s = MUL(wn, ADD(a, b)), v = FM(wn, b, FM(wa, a, G0));
        ST(J + j, ADD(LD(J + j), s)); ST(G + j, ADD(G0, s));
        ST(mm + j, FM(c1, LD(mm + j), MUL(c2, v)));
    }
    (void)g; t->mul += 7.0 * Ke * t->d;
    t->left -= b1; t->t++;
    TOC(S_MODEL)
}

/* ---------------------------------------------------------------- second moment */
typedef struct { double v; i64 j; } pair_t;
static int cmpdown(const void *a, const void *b) { double x = ((const pair_t *)a)->v, y = ((const pair_t *)b)->v; return x < y ? 1 : x > y ? -1 : 0; }

static void reserve(T *t, i64 m) {
    if (m <= t->cap) return;
    free(t->chg); free(t->siz); free(t->ch); free(t->pr);
    t->cap = m + m / 2 + 16; const i64 e = 8 * (t->cap * t->Pp + 8);
    t->chg = aligned_alloc(64, (e + 63) / 64 * 64); t->siz = aligned_alloc(64, (e + 63) / 64 * 64); t->ch = aligned_alloc(64, (e + 63) / 64 * 64);
    t->pr = aligned_alloc(64, (e + 63) / 64 * 64);
}
/* H follows the last visits of the rows read since the last call */
static void pay(T *t) {
    const i64 m = t->nwait, K = t->K, Pp = t->Pp, Pq = t->Pq, n = t->n; i32 *id = t->wait; i64 cnt = 0;
    TIC
    if (t->g) qsort(id, m, 4, cmp32);
    reserve(t, m);
    double *chg = t->chg, *siz = t->siz; const v4 tol = S1(t->o.tol), tiny = S1(TINY);
    for (i64 j = 0; j < m; j++) t->flag[id[j]] &= 2;
    if (K == 2) {
        for (i64 j = 0; j < m; j++) {
            const double *r = t->tab + 8 * (i64)id[j], n2 = r[6], w = r[4] < TINY ? 0 : r[4], c = w - r[3], s = fabs(c) * n2;
            const int off = !(s > t->o.tol * w * n2) && w > 0;
            chg[j] = off ? 0 : c; siz[j] = off ? 0 : s; cnt += siz[j] != 0; if (siz[j] == 0) chg[j] = 0;
        }
        for (i64 j = m; j & 3; j++) chg[j] = siz[j] = 0;
    } else for (i64 j = 0; j < m; j++) {
        const double *p = t->tab + 2 * t->Kp * (i64)id[j], *U = t->TU + Pp * (i64)id[j]; const v4 n2 = S1(t->n2[id[j]]); double *w = chg + j * Pp, *s = siz + j * Pp;
        for (i64 a = 0, u = 0; a < K - 1; a++) { const v4 pa = S1(p[a]); for (i64 c = 0; c < K - 1 - a; c += 4) ST(w + u + c, MUL(pa, LD(p + a + 1 + c))); u += K - 1 - a; }   /* writes beyond the end of a are corrected by a + 1 */
        for (i64 u = Pq; u < Pp; u++) w[u] = 0;
        for (i64 u = 0; u < Pp; u += 4) {
            v4 x = LD(w + u); x = _mm256_andnot_pd(_mm256_cmp_pd(x, tiny, _CMP_LT_OQ), x);
            v4 c = SUB(x, LD(U + u)), z = MUL(vabs(c), n2);
            const v4 off = _mm256_and_pd(_mm256_cmp_pd(z, MUL(MUL(tol, x), n2), _CMP_LE_OQ), _mm256_cmp_pd(x, Z0, _CMP_GT_OQ));
            z = _mm256_andnot_pd(off, z); const v4 on = _mm256_cmp_pd(z, Z0, _CMP_GT_OQ);
            ST(w + u, _mm256_and_pd(on, c)); ST(s + u, z); cnt += __builtin_popcount(_mm256_movemask_pd(on));
        }
    }
    t->nwait = 0; t->npay++; t->mul += 3.0 * m * Pq;
    const double budget = t->share * m; const i64 E = m * Pp;
    if (cnt > budget) {
        if (t->first) {                                      /* a draw without bias: probability min(1, size / th), th such that the expected number is the budget */
            double th = 1e300; i64 prev = -1;
            for (;;) {
                const v4 T_ = S1(th); v4 s = Z0; i64 above = 0;
                for (i64 j = 0; j < E; j += 4) { v4 x = LD(siz + j), o = _mm256_cmp_pd(x, T_, _CMP_GT_OQ); above += __builtin_popcount(_mm256_movemask_pd(o)); s = ADD(s, _mm256_andnot_pd(o, x)); }
                if (above == prev) break;
                prev = above; th = hsum(s) / (budget - above);
            }
            if (t->g) for (i64 j = 0; j < m; j++) for (i64 u = 0; u < Pq; u++) {
                const double c = chg[j * Pp + u], U = K == 2 ? t->tab[8 * (i64)id[j] + 3] : t->TU[Pp * (i64)id[j] + u], r = unif(t); double pr = fmin(1, siz[j * Pp + u] / th);
                if (c < 0 && U > 0) pr = fmax(pr, -c / U);
                chg[j * Pp + u] = r < pr ? c / pr : 0;
            } else {
                __m256i st[4]; for (int i = 0; i < 4; i++) st[i] = _mm256_loadu_si256((__m256i *)t->rng + i);
                const v4 it = S1(1 / th);
                for (i64 j = 0; j < E; j += 4) {
                    const v4 s = LD(siz + j);
                    if (_mm256_testz_pd(_mm256_cmp_pd(s, Z0, _CMP_GT_OQ), S1(-0.0))) continue;
                    v4 c = LD(chg + j), pr = MIN_(S1(1), MUL(s, it));
                    if (_mm256_movemask_pd(c)) {             /* decreases: the weight must stay nonnegative */
                        double U[4]; for (int i = 0; i < 4; i++) U[i] = K == 2 ? (j + i < m ? t->tab[8 * (i64)id[j + i] + 3] : 0) : t->TU[Pp * (i64)id[j / Pp] + j % Pp + i];
                        const v4 u = LD(U), ne = _mm256_and_pd(_mm256_cmp_pd(c, Z0, _CMP_LT_OQ), _mm256_cmp_pd(u, Z0, _CMP_GT_OQ));
                        pr = _mm256_blendv_pd(pr, MAX_(pr, DIV(SUB(Z0, c), MAX_(u, S1(1e-300)))), ne);
                    }
                    const v4 on = _mm256_cmp_pd(unif4(st), pr, _CMP_LT_OQ);
                    ST(chg + j, _mm256_movemask_pd(on) ? _mm256_and_pd(on, DIV(c, MAX_(pr, S1(1e-300)))) : Z0);
                }
                for (int i = 0; i < 4; i++) _mm256_storeu_si256((__m256i *)t->rng + i, st[i]);
            }
        } else {                                             /* the largest changes, but H keeps `mass` x lr times the curvature of the rows; weights that vanish: always */
            const i64 most = (i64)fmax(1, rint(budget)); i64 k = 0; double *a = t->ch, cut, have = t->trH * n, sum = 0;
            for (i64 j = 0; j < E; j++) { a[k] = siz[j]; k += siz[j] > 0; }
            cut = nth(a, k, k - most);
            v4 sk = Z0; for (i64 i = 0; i < n; i += 4) sk = ADD(sk, LD(t->kn2 + i));
            const double least = fmin(1, t->o.mass * t->lr) * 0.5 * hsum(sk);
            for (i64 j = 0; j < m; j++) { const double n2 = t->n2[id[j]]; for (i64 u = 0; u < Pp; u++) if (siz[j * Pp + u] >= cut) sum += chg[j * Pp + u] * n2; }
            char *pick = calloc(E + 1, 1);
            if (have + sum >= least) for (i64 j = 0; j < E; j++) pick[j] = siz[j] >= cut;
            else {
                pair_t *up = malloc(sizeof(pair_t) * (k + 1)), *dn = malloc(sizeof(pair_t) * (k + 1)); i64 nu = 0, nd = 0;
                for (i64 j = 0; j < E; j++) if (siz[j] > 0) { if (chg[j] > 0) up[nu++] = (pair_t){siz[j], j}; else dn[nd++] = (pair_t){siz[j], j}; }
                qsort(up, nu, sizeof(pair_t), cmpdown); qsort(dn, nd, sizeof(pair_t), cmpdown);
                double *gn = malloc(8 * (nu + 1)), loss = 0; gn[0] = 0;
                for (i64 j = 0; j < nu; j++) gn[j + 1] = gn[j] + up[j].v;
                i64 best = 0;
                for (i64 j = 0; j <= nd && j <= most; j++) { if (have + gn[most - j < nu ? most - j : nu] - loss >= least) best = j; if (j < nd) loss += dn[j].v; }
                for (i64 j = 0; j < nu && j < most - best; j++) pick[up[j].j] = 1;
                for (i64 j = 0; j < best; j++) pick[dn[j].j] = 1;
                free(up); free(dn); free(gn); t->balanced++;
            }
            for (i64 j = 0; j < m; j++) for (i64 u = 0; u < Pp; u++) if (!pick[j * Pp + u] && chg[j * Pp + u] != 0) {
                const double *p = t->tab + (K == 2 ? 8 : 2 * t->Kp) * (i64)id[j], w = K == 2 ? p[4] : p[t->pq[2 * u]] * p[t->pq[2 * u + 1]];
                if (!(w < TINY)) chg[j * Pp + u] = 0;
            }
            free(pick);
        }
    }
    TOC(S_PAY)
    /* H, the table and its mean */
    const double wn = 1.0 / n; i64 k = 0; const double *x[8];
    if (K == 2) {
        i32 *who = t->pr; double *w = t->ch, *c = siz;
        for (i64 j = 0; j < m; j++) if (chg[j] != 0) { double *r = t->tab + 8 * (i64)id[j]; who[k] = id[j]; w[k] = wn * chg[j]; c[k] = -wn * chg[j] * r[2]; t->trH += wn * chg[j] * r[6]; r[3] += chg[j]; k++; }
        if (!k) return;
        for (i64 j = 0; j < k; j += 8) {
            double cc[8] = {0}; for (int r = 0; r < 8; r++) { x[r] = j + r < k ? row(t, who[j + r]) : t->zero; if (j + r < k) cc[r] = c[j + r]; }
            bwd81_d(x, cc, t->d, t->Jbar);
        }
        gram(t, t->H, t->ldw, k, who, w);
    } else {
        const i64 d = t->d, ldw = t->ldw; i64 *start = calloc(Pq + 2, 8), total = 0; i32 *who = t->pr; double *w = t->ch, cc[8 * K]; int f = 0;
        memset(cc, 0, sizeof cc);
        for (i64 j = 0; j < m; j++) {                        /* first reading: the numbers by pair, the weights, the mean of the table */
            const i32 i = id[j]; const double *c = chg + j * Pp, *L = t->tab + 2 * t->Kp * (i64)i + t->Kp; double *U = t->TU + Pp * (i64)i; u64 *mk = t->mask + t->mw * i; int any = 0;
            for (i64 u = 0; u < Pp; u += 4) for (int b = _mm256_movemask_pd(_mm256_cmp_pd(LD(c + u), Z0, _CMP_NEQ_OQ)); b; b &= b - 1) {
                const i64 q = u + __builtin_ctz(b); const i32 a = t->pq[2 * q], e = t->pq[2 * q + 1]; const double s = wn * c[q] * (L[a] - L[e]);
                start[q + 2]++; total++; any = 1; cc[8 * a + f] -= s; cc[8 * e + f] += s; t->trH += wn * c[q] * t->n2[i];
                U[q] += c[q]; if (U[q] != 0) mk[q >> 6] |= 1ull << (q & 63); else mk[q >> 6] &= ~(1ull << (q & 63));
            }
            if (any) x[f++] = row(t, i);
            if (f == 8 || (j == m - 1 && f)) { for (; f < 8; f++) x[f] = t->zero; bwd_all_d(x, cc, K, d, t->Jbar, ldw); memset(cc, 0, sizeof cc); f = 0; }
        }
        k = total;
        if (!k) { free(start); return; }
        for (i64 q = 0; q < Pq; q++) start[q + 2] += start[q + 1];
        for (i64 j = 0; j < m; j++) for (i64 u = 0; u < Pp; u += 4) for (int b = _mm256_movemask_pd(_mm256_cmp_pd(LD(chg + j * Pp + u), Z0, _CMP_NEQ_OQ)); b; b &= b - 1) {
            const i64 q = u + __builtin_ctz(b), s = start[q + 1]++; who[s] = id[j]; siz[s] = wn * chg[j * Pp + q];      /* siz is not used any more; s <= entries already read */
        }
        (void)w;
        for (i64 q = 0; q < Pq; q++) {
            const i64 s = start[q], c = start[q + 1] - s;
            if (!c) continue;
            t->used[q] = 1;
            if (t->wide) { gram(t, t->H + q * ldw * ldw, ldw, c, who + s, siz + s); continue; }
            double *M = t->tmpH; const i64 a = t->pq[2 * q], e = t->pq[2 * q + 1], nb = t->nb;
            memset(M, 0, 8 * ldw * ldw); gram(t, M, ldw, c, who + s, siz + s);
            for (i64 i = 0; i < d; i++) for (i64 j = i + 1; j < d; j++) M[i * ldw + j] = M[j * ldw + i];
#define ADDBLOCK(A_, C_, OP) for (i64 i = 0; i < d; i++) { double *v = t->big + ((A_) * d + i) * nb + (C_) * d; const double *o = M + i * ldw; for (i64 j = 0; j < d; j++) v[j] OP o[j]; }
            ADDBLOCK(a, a, +=)
            if (e < K - 1) { ADDBLOCK(e, e, +=) ADDBLOCK(e, a, -=) ADDBLOCK(a, e, -=) }
        }
        free(start);
    }
    if (t->ldw > t->d) for (i64 a = 0; a < t->Ke; a++) for (i64 j = t->d; j < t->ldw; j++) t->Jbar[a * t->ldw + j] = 0;
    t->paid += k; t->haveG = 0; t->mul += 2.0 * k * t->d;
    TOC(S_GRAM)
}
static int factorize(T *t) {
    const i64 K = t->K, d = t->d, nb = t->nb, ldw = t->ldw; double *M = t->mat;
    static const double extra[4] = {0, 1e-10, 1e-8, 1e-6}; double trS = t->mean2;
    for (i64 j = 0; j < d; j++) trS += t->add[j];
    memcpy(t->addf, t->add, 8 * ldw);
    for (int tr = 0; tr < 4; tr++) {
        const double ridge = t->ridge + extra[tr] * (2 * t->scale * t->trH + (K - 1) * t->prior * trS) / t->D;
        if (K == 2) {
            const v4 s = S1(2 * t->scale), p = S1(t->prior);
            for (i64 i = 0; i < ldw; i++) {
                const double *h = t->H + i * ldw, *S = t->Sig + i * ldw; double *o = M + i * ldw;
                if (t->prior != 0) for (i64 j = 0; j <= i; j += 4) ST(o + j, FM(s, LD(h + j), MUL(p, LD(S + j))));
                else for (i64 j = 0; j <= i; j += 4) ST(o + j, MUL(s, LD(h + j)));
                o[i] += i < d ? ridge + t->prior * t->add[i] : 1;
            }
        } else {
            const double in = 1 - 1.0 / K, out = -1.0 / K; const v4 s = S1(t->scale);
            for (i64 i = 0; i < nb; i++) { const double *h = t->big + i * nb; double *o = M + i * nb; for (i64 j = 0; j <= i; j += 4) ST(o + j, MUL(s, LD(h + j))); }
            for (i64 i = t->D; i < nb; i++) M[i * nb + i] = 1;
            for (i64 a = 0; a < K - 1; a++) for (i64 c = 0; c <= a; c++) {
                const double f = a == c ? in : out, fp = f * t->prior;
                for (i64 i = 0; i < d; i++) {
                    double *o = M + (a * d + i) * nb + c * d; const double *S = t->Sig + i * ldw;
                    if (fp != 0) { if (a == c) for (i64 j = 0; j <= i; j++) o[j] += fp * S[j]; else for (i64 j = 0; j < d; j++) o[j] += fp * S[j]; }
                    o[i] += f * (ridge + t->prior * t->add[i]);
                }
            }
        }
        t->nfac++; t->mul += (double)t->D * t->D * t->D / 6;
        if (!chol(M, nb, nb, t->dinv, t->potrf, (i64)t->o.own_chol)) { t->exactG = extra[tr] == 0; return 0; }
    }
    return 1;
}
static void second_moment(T *t) {
    const i64 u = t->t - 1; const double n = t->n, N = t->nseen;
    if (u < t->next_refresh) return;
    pay(t);
    TIC
    if (t->first) {
        double trS = t->mean2; for (i64 j = 0; j < t->d; j++) trS += t->add[j];
        const double w = t->D / (t->D + N);
        t->scale = (1 - w) * n / N; t->ridge = fmax(t->lam, t->o.guard * t->mean2 / t->d / N); t->prior = w * n / N * 2 * t->trH / ((t->K - 1) * trS);
    } else { t->scale = 1; t->ridge = t->lam; t->prior = 0; }
    if (t->wide) { t->haveM = 0; t->exactG = 1; } else factorize(t);
    i64 wait = u > 1 ? u : 1; if (wait > t->refresh) wait = t->refresh;
    if (t->first && t->o.grow > 0 && wait < (i64)(t->o.grow * u)) wait = (i64)(t->o.grow * u);
    t->next_refresh = u + wait;
    TOC(S_FACTOR)
}

/* ---------------------------------------------------------------- the solve when D is large: conjugate gradients */
static double dot(const double *a, const double *b, i64 n) { v4 s = Z0, r = Z0; for (i64 j = 0; j < n; j += 8) { s = FM(LD(a + j), LD(b + j), s); r = FM(LD(a + j + 4), LD(b + j + 4), r); } return hsum(ADD(s, r)); }
static void center(T *t, double *y) {
    if (t->K == 2) return;
    for (i64 j = 0; j < t->ldw; j += 4) { v4 s = Z0; for (i64 a = 0; a < t->K; a++) s = ADD(s, LD(y + a * t->ldw + j)); s = MUL(s, S1(1.0 / t->K)); for (i64 a = 0; a < t->K; a++) ST(y + a * t->ldw + j, SUB(LD(y + a * t->ldw + j), s)); }
}
static void timesS(T *t, const double *x, double *y, const double *add) {
    for (i64 a = 0; a < t->Ke; a++) { const double *v = x + a * t->ldw; double *w = y + a * t->ldw; symv(t->Sig, t->ldw, t->ldw, v, w); if (add) for (i64 j = 0; j < t->ldw; j++) w[j] += add[j] * v[j]; }
    t->mul += (double)t->Ke * t->d * t->d;
}
/* y = scale H[x] + prior x S;  hx = H[x] */
static void apply(T *t, const double *x, double *y, double *hx) {
    product(t, x, hx);
    if (t->prior != 0) { timesS(t, x, y, t->add); for (i64 j = 0; j < t->size; j++) y[j] = t->scale * hx[j] + t->prior * y[j]; }
    else for (i64 j = 0; j < t->size; j++) y[j] = t->scale * hx[j];
}
static void renew(T *t) {
    const i64 K = t->K, d = t->d, ldw = t->ldw, blocks = K == 2 ? 1 : K; const double f = t->prior * (K - 1.0) / K;
    if (!t->inv) { t->inv = zeros(8 * blocks * ldw * ldw); t->idi = zeros(8 * blocks * ldw); }
    for (i64 k = 0; k < blocks; k++) for (double extra = 1e-13; ; extra *= 100) {
        double *M = t->inv + k * ldw * ldw, tr = 0;
        for (i64 i = 0; i < ldw; i++) { double *o = M + i * ldw; const double *S = t->Sig + i * ldw; if (f != 0) for (i64 j = 0; j <= i; j++) o[j] = f * S[j]; else memset(o, 0, 8 * (i + 1)); if (f != 0) o[i] += f * t->add[i]; }
        for (i64 q = 0; q < t->Pq; q++) if ((K == 2 || t->used[q]) && (K == 2 || t->pq[2 * q] == k || t->pq[2 * q + 1] == k)) {
            const v4 s = S1(t->scale); const double *H = t->H + q * ldw * ldw;
            for (i64 i = 0; i < ldw; i++) { double *o = M + i * ldw; const double *h = H + i * ldw; for (i64 j = 0; j <= i; j += 4) ST(o + j, FM(s, LD(h + j), LD(o + j))); }
        }
        for (i64 i = 0; i < d; i++) tr += M[i * ldw + i];
        for (i64 i = 0; i < d; i++) M[i * ldw + i] += t->ridge + extra * tr;
        for (i64 i = d; i < ldw; i++) M[i * ldw + i] = 1;
        t->mul += (double)d * d * d / 6;
        if (!chol(M, ldw, ldw, t->idi + k * ldw, t->potrf, (i64)t->o.own_chol)) break;
    }
    t->haveinv = 1; t->age = 0; t->fresh_steps = -1; t->renewals++;
}
static void precondition(T *t, const double *q, double *y) {
    memcpy(y, q, 8 * t->size);
    for (i64 k = 0; k < t->Ke; k++) solve(t->inv + k * t->ldw * t->ldw, t->ldw, t->ldw, t->idi + k * t->ldw, y + k * t->ldw);
    center(t, y); t->mul += (double)t->Ke * t->d * t->d;
}
static void cg(T *t, double f) {                             /* x: (matrix of the step) x = f m */
    const i64 N = t->size; const double ridge = t->ridge, loose = fmin(t->o.cg_loose, t->o.cg_tol / t->lr), goal = loose * loose; double *x = t->x, *Mx = t->Mx, *Hx = t->Hx, *q = t->q, *u = t->u, *rhs = t->g_, rz = 0;
    for (i64 j = 0; j < N; j++) rhs[j] = f * t->m[j];
    center(t, rhs);
    if (!t->haveinv) renew(t);
    if (!t->haveM) { apply(t, x, Mx, Hx); t->haveM = 1; }
    for (i64 j = 0; j < N; j++) q[j] = rhs[j] - Mx[j] - ridge * x[j];
    i64 steps = 0, k = 0; int done = 0;
    while (!done) {
        double before = 0; k = 0;
        for (;;) {
            precondition(t, q, t->yy); rz = dot(q, t->yy, N);
            done = rz <= goal * dot(rhs, x, N) || steps >= t->o.cg_most;
            if (done || (t->fresh_steps >= 0 && t->age + k - t->fresh_steps > t->renew_at)) break;
            const double be = before > 0 ? rz / before : 0; for (i64 j = 0; j < N; j++) u[j] = t->yy[j] + be * u[j];
            apply(t, u, t->Mu, t->Hu);
            const double cv = dot(u, t->Mu, N) + ridge * dot(u, u, N);
            if (!(cv > 0)) { done = 1; break; }
            const double a = rz / cv;
            for (i64 j = 0; j < N; j++) { x[j] += a * u[j]; Mx[j] += a * t->Mu[j]; Hx[j] += a * t->Hu[j]; q[j] -= a * (t->Mu[j] + ridge * u[j]); }
            before = rz; steps++; k++; t->mul += 9.0 * t->Ke * t->d;
        }
        if (!done) renew(t);
    }
    if (t->fresh_steps < 0) t->fresh_steps = k > 1 ? k : 1;
    t->age += k > t->fresh_steps ? k - t->fresh_steps : 0;
    center(t, x);
    t->cg_steps += steps; t->cg_solves++; if (steps > t->cg_worst) t->cg_worst = steps;
}

/* ---------------------------------------------------------------- the step */
static void step(T *t) {
    const i64 K = t->K, Ke = t->Ke, ldw = t->ldw, d = t->d, N = t->size; double *n_ = t->Nx, *NS = t->NS, *W = t->W, *G = t->G; const double tt = t->t;
    TIC
    double eta = t->lr; if (t->first) eta = fmax(eta, fmin(1, t->o.first / (tt + 2.0 * t->D / t->b)));
    t->pb1 *= t->o.beta1; const double f = 1 / (1 - t->pb1);
    if (t->wide) { cg(t, f); n_ = t->x; }
    else if (K == 2) { for (i64 j = 0; j < ldw; j++) n_[j] = f * t->m[j]; solve(t->mat, ldw, ldw, t->dinv, n_); t->mul += (double)d * d; }
    else {
        double *r = t->rhs, *mean = r + t->nb; const double ik = 1.0 / K;
        for (i64 a = 0; a < K - 1; a++) for (i64 j = 0; j < d; j++) r[a * d + j] = f * t->m[a * ldw + j];
        for (i64 j = t->D; j < t->nb; j++) r[j] = 0;
        solve(t->mat, t->nb, t->nb, t->dinv, r); t->mul += (double)t->D * t->D;
        for (i64 j = 0; j < d; j++) mean[j] = 0;
        for (i64 a = 0; a < K - 1; a++) for (i64 j = 0; j < d; j++) mean[j] += r[a * d + j];
        for (i64 a = 0; a < K - 1; a++) for (i64 j = 0; j < d; j++) n_[a * ldw + j] = r[a * d + j] - ik * mean[j];
        for (i64 j = 0; j < d; j++) n_[(K - 1) * ldw + j] = -ik * mean[j];
    }
    TOC(S_SOLVE)
    timesS(t, n_, NS, NULL);                                 /* N Sigma; the diagonal part of S is added below */
    double len = 0;
    for (i64 a = 0; a < Ke; a++) {
        v4 s = Z0; for (i64 j = 0; j < ldw; j += 4) { v4 v = LD(n_ + a * ldw + j); s = FM(v, FM(LD(t->add + j), v, LD(NS + a * ldw + j)), s); }
        len += (Ke == 1 ? 1 : t->psum[a] / t->nseen) * hsum(s);
    }
    len = eta * sqrt(fmax(2 * len, 0));
    const double most = fmin(1, fmax(t->limit, t->first ? t->o.start / tt : 0));
    if (len > most) { eta *= most / len; len = most; t->short_++; }
    t->travel += len; t->speed = 0.7 * t->speed + 0.3 * len;
    if (t->haveG) {
        if (t->wide) for (i64 j = 0; j < N; j++) G[j] -= eta * (t->Hx[j] + t->lam * n_[j]);
        else if (!t->exactG) t->haveG = 0;
        else {                                               /* H[N] from the equation of the step */
            const v4 is = S1(1 / t->scale), ff = S1(f), pr = S1(t->prior), ri = S1(t->ridge), la = S1(t->lam), et = S1(eta);
            for (i64 a = 0; a < Ke; a++) for (i64 j = 0; j < ldw; j += 4) {
                const i64 q = a * ldw + j; const v4 v = LD(n_ + q);
                const v4 h = MUL(is, SUB(SUB(MUL(ff, LD(t->m + q)), MUL(pr, FM(LD(t->addf + j), v, LD(NS + q)))), MUL(ri, v)));
                ST(G + q, _mm256_fnmadd_pd(et, FM(la, v, h), LD(G + q)));
            }
        }
    }
    const v4 et = S1(eta);
    for (i64 j = 0; j < N; j += 4) ST(W + j, _mm256_fnmadd_pd(et, LD(n_ + j), LD(W + j)));
    t->mul += 10.0 * Ke * d;
    TOC(S_STEP)
}

/* ---------------------------------------------------------------- the run */
static void drop(T *t, char *arena) {
    void *v[] = {t->chg, t->siz, t->ch, t->pr, t->inv, t->idi};
    for (int i = 0; i < 6; i++) free(v[i]);
    if (t->mapped) munmap(arena, t->mapped); else free(arena);
    free(t);
}
static void *mem(char **p, i64 bytes) { void *q = *p; *p += (bytes + 127) / 64 * 64; return q; }
static T *make(const ct_args *A, char **arena) {
    T *t = calloc(1, sizeof(T)); const i64 n = t->n = A->n, d = t->d = A->d, K = t->K = A->K; opt_t *o = &t->o;
    t->X = A->X; t->y = A->y; t->lam = A->lam; t->lr = A->lr; *o = A->o; t->g = A->g; t->potrf = (potrf_t)A->dpotrf; t->prof = A->prof;
    const i64 Ke = t->Ke = K == 2 ? 1 : K, ldw = t->ldw = ROUND8(d), b = t->b = A->b, D = t->D = (K - 1) * d, size = t->size = Ke * ldw;
    t->Pq = K * (K - 1) / 2; t->Pp = K == 2 ? 1 : (t->Pq + 3) & ~3L; t->Kp = (K + 4) & ~3L; t->mw = (t->Pq + 63) / 64; t->wide = D > o->d_cholesky; t->nb = K == 2 ? ldw : ROUND8(D);
    const i64 nr = n + 16, two = K == 2, mm = b + (i64)(o->again * b) + (i64)(o->lng * b) + 32, hh = t->wide && !two ? t->Pq * ldw * ldw : two ? ldw * ldw : 0;
    const i64 bigs = !t->wide && !two ? t->nb * t->nb : 0, mats = t->wide ? 0 : t->nb * t->nb, rh = 2 * (t->nb > ldw ? t->nb : ldw) + 16, cgs = t->wide ? size : 0;
    /* one piece of memory, zero */
    i64 bytes = 8 * (n * (two ? 8 : 2 * t->Kp) + (two ? 0 : n * t->Pp + nr) + 4 * nr + 11 * size + hh + bigs + mats + 2 * t->nb + ldw * ldw * 2 + 5 * ldw + rh + K + ldw * 11 + (2 * GR * ldw) + (Ke + 1) * (mm + 40) + 10 * cgs)
        + 3 * sizeof(real) * nr + 3 * nr + 4 * (4 * nr + 2 * mm + 2 * t->Pq + 16) + (two ? 0 : 8 * n * t->mw) + t->Pq + sizeof(real) * nr + 128 * 80;
    char *p; t->mapped = bytes >= (1 << 20) ? (bytes + (1 << 21) - 1) >> 21 << 21 : 0;
    if (t->mapped) { p = mmap(NULL, t->mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) abort(); madvise(p, t->mapped, MADV_HUGEPAGE); }
    else { if (posix_memalign((void **)&p, 64, bytes)) abort(); memset(p, 0, bytes); }
    *arena = p;
    t->tab = mem(&p, 8 * n * (two ? 8 : 2 * t->Kp)); if (!two) { t->TU = mem(&p, 8 * n * t->Pp); t->mask = mem(&p, 8 * n * t->mw); t->at = mem(&p, 8 * nr); }
    t->n2 = mem(&p, 8 * nr); t->kn2 = mem(&p, 8 * nr); t->law = mem(&p, 8 * nr); t->cum = mem(&p, 8 * (nr / 16 + 2));
    t->sa = mem(&p, sizeof(real) * nr); t->so = mem(&p, sizeof(real) * nr); t->st = mem(&p, sizeof(real) * nr); t->sc = mem(&p, sizeof(real) * nr);
    t->seen = mem(&p, nr); t->todo = mem(&p, nr); t->flag = mem(&p, nr);
    t->order = mem(&p, 4 * nr); t->queue = mem(&p, 4 * nr); t->wait = mem(&p, 4 * nr); t->idx = mem(&p, 4 * mm); t->oth = mem(&p, 4 * mm); t->pq = mem(&p, 8 * t->Pq);
    double **v[] = {&t->Jbar, &t->G, &t->W, &t->m, &t->Nx, &t->NS, &t->g_, &t->A, &t->B}; for (int i = 0; i < 9; i++) *v[i] = mem(&p, 8 * size);
    t->H = mem(&p, 8 * hh); t->big = mem(&p, 8 * bigs); t->mat = mem(&p, 8 * mats); t->dinv = mem(&p, 8 * t->nb); t->Sig = mem(&p, 8 * ldw * ldw); t->tmpH = mem(&p, two || t->wide ? 0 : 8 * ldw * ldw);
    t->add = mem(&p, 8 * ldw); t->addf = mem(&p, 8 * ldw); t->dS = mem(&p, 8 * ldw); t->sq = mem(&p, 8 * ldw); t->count = mem(&p, 8 * ldw); t->rhs = mem(&p, 8 * rh); t->psum = mem(&p, 8 * K); t->used = mem(&p, t->Pq);
    t->last = mem(&p, 80 * ldw); t->zero = mem(&p, 8 * ldw + 64); t->packB = mem(&p, 8 * GR * ldw); t->packW = mem(&p, 8 * GR * ldw); t->z = mem(&p, 64 * (Ke + 1)); t->e = mem(&p, 8 * (Ke + 1) * (mm + 8));
    if (t->wide) { double **c[] = {&t->x, &t->Mx, &t->Hx, &t->q, &t->u, &t->Mu, &t->Hu, &t->yy}; for (int i = 0; i < 8; i++) *c[i] = mem(&p, 8 * size); }
    if (p > *arena + bytes) abort();
    t->safe = n - 1 - 8 / d; for (i64 i = t->safe < 0 ? 0 : t->safe; i < n; i++) memcpy(t->last + (i - t->safe) * ldw, t->X + i * d, 8 * d);
    for (i64 a = 0, q = 0; a < K; a++) for (i64 c = a + 1; c < K; c++, q++) { t->pq[2 * q] = a; t->pq[2 * q + 1] = c; }
    t->refresh = (i64)fmax(1, rint(n / (o->refresh * b))); t->check = (i64)fmax(1, rint(n / (o->check * b)));
    t->share = fmin(1, fmax(o->share, o->pay * D / n));
    t->limit = INFINITY; t->ratio = 1; t->pb1 = 1; t->first = 1; for (int i = 0; i < 1032; i++) t->ring[i] = 1e30;
    if (!t->g) { for (int i = 0; i < 16; i++) t->rng[i] = wy(); }
    /* second moment of the data, from a few rows (charged) */
    i64 s0 = (i64)rint(o->prior_rows * d); if (s0 < b) s0 = b; if (s0 > n) s0 = n;
    sample(t, t->order, n, s0);
    double *w = malloc(8 * s0); for (i64 i = 0; i < s0; i++) w[i] = 1.0 / s0;
    gram(t, t->Sig, ldw, s0, t->order, w); free(w);
    for (i64 i = 0; i < ldw; i++) for (i64 j = i + 1; j < ldw; j++) t->Sig[i * ldw + j] = t->Sig[j * ldw + i];
    for (i64 j = 0; j < d; j++) { t->dS[j] = t->Sig[j * (ldw + 1)]; t->sq[j] = s0 * t->dS[j]; t->mean2 += t->dS[j]; }
    t->sq_rows = s0; t->other = s0;
    if (t->g) for (i64 i = 0; i < n; i++) t->order[i] = i;
    permute(t, t->order, n); memset(t->todo, 1, n); t->left = n;
    data_moment(t);
    t->age = INFINITY; t->fresh_steps = -1; t->renew_at = d / (6.0 * (K + 1));
    return t;
}

/* out: lines [rows read for a gradient, seconds, F, weights paid + rows of the first sample, updates]. Returns their number; the clock stops during the evaluations.
   status: 0 budget, 1 target reached, 2 not finite. cnt: rows, weights paid, other rows read, multiplications, then what report() of the numpy engine gives. */
i64 ct_run(const ct_args *A, double *out, i64 *status) {
    double t0 = now(), clock = 0, *We = NULL; const unsigned int csr = _mm_getcsr(); char *arena = NULL; i64 k = 0, npt = 0; int stop = 0;
    _mm_setcsr(csr | 0x8040);
    rs = seed_state(A->seed);
    T *t = make(A, &arena); args_t E = {0};
#ifdef PROFILE
    t->prof[S_SETUP] += now() - t0;
#endif
    E.n = A->n; E.d = A->d; E.K = A->K; E.lam = A->lam; E.y = A->y; *status = 0;
    while (!stop && t->grads + t->b <= A->limit) {
        gradient(t); second_moment(t); step(t);
        const int due = k < A->ngrid && t->grads >= A->grid[k], over = t->t >= A->maxupd || t->grads + t->b > A->limit;
        if (due || over) {
            clock += now() - t0; double F = NAN, *Ws[1];
            if (A->eval) {
                if (!We) We = zeros(8 * t->size + 64);
                memcpy(We, t->W, 8 * t->size); Ws[0] = We;
                objective__d(&E, A->X, A->d, NULL, Ws, 1, &F);
                if (!isfinite(F)) { *status = 2; stop = 1; } else if (F <= A->fstop) { *status = 1; stop = 1; }
            }
            double *o = out + 5 * npt++; o[0] = t->grads; o[1] = clock; o[2] = F; o[3] = t->paid + t->other; o[4] = t->t;
            while (k < A->ngrid && t->grads >= A->grid[k]) k++;
            if (over) stop = 1;
            t0 = now();
        }
    }
    if (A->Wout) for (i64 a = 0; a < t->Ke; a++) for (i64 j = 0; j < t->d; j++) { double w = t->W[a * t->ldw + j]; if (t->K == 2) { A->Wout[t->d + j] = w; A->Wout[j] = -w; } else A->Wout[a * t->d + j] = w; }
    double *c = A->cnt; const double n = t->n;
    if (c) { double v[] = {t->grads, t->paid, t->other, t->mul, t->t, t->ratio, t->travel, t->short_, t->reread / n, t->apart / n, t->balanced, t->npay, t->nfac, t->ncheck, t->cg_steps, t->cg_solves, t->cg_worst, t->renewals}; memcpy(c, v, sizeof v); }
    drop(t, arena); free(We);
    _mm_setcsr(csr);
    return npt;
}

/* the state of a run, update after update (test): rows read, W, weights paid */
i64 ct_trace(const ct_args *A, i64 most, double *info, i32 *read, double *Ws) {
    const unsigned int csr = _mm_getcsr(); char *arena = NULL; _mm_setcsr(csr | 0x8040); rs = seed_state(A->seed);
    T *t = make(A, &arena); i64 u = 0, at = 0;
    for (; u < most && t->grads + t->b <= A->limit; u++) {
        const i64 g0 = t->grads;
        gradient(t); const i64 m = t->grads - g0; memcpy(read + at, t->idx, 4 * m); at += m;
        second_moment(t); step(t);
        double *o = info + 6 * u; o[0] = m; o[1] = t->paid; o[2] = t->travel; o[3] = t->ratio; o[4] = t->reread; o[5] = t->cg_steps;
        for (i64 a = 0; a < t->Ke; a++) for (i64 j = 0; j < t->d; j++) Ws[u * t->Ke * t->d + a * t->d + j] = t->W[a * t->ldw + j];
    }
    drop(t, arena);
    _mm_setcsr(csr);
    return u;
}
