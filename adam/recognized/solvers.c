/* Standard solvers for softmax regression with a ridge, one core, written with the same care as the compiled Adam (cadam.c): the loops behind solvers.py.

   F(W) = (1/n) sum_i loss_i(W x_i) + (lam/2)|W|^2, softmax cross-entropy, start W = 0. Rows of W kept ("Ke"): 1 for two classes (row 1; row 0 is its
   opposite: p = 1/(1 + exp(-2 w.x)), F(w) = mean loss + lam |w|^2), K otherwise. "rho" below is the factor of |W|^2/2 in these variables (2 lam or lam).

   method 0  Newton, exact Hessian, Cholesky, backtracking on F (first trial 1, halved, sufficient decrease 1e-4). For K > 2 the system is solved in
             the (K-1) d variables left when the last row is minus the sum of the others (the iterates stay there), assembled class pair by class pair:
             block (a, b) = X' diag(w_ab) X / n, w_ab = p_a [a = b] + p_K - (p_a - p_K)(p_b - p_K), plus the ridge lam ([a = b] + 1) I.
          1  the same with the Hessian on a random part of the rows: max(n/16, 10 D) rows first, doubled at every iteration, then all rows (gradient
             and F always on all rows).
          2  L-BFGS, memory `mem` (10), strong Wolfe line search (1e-4, 0.9; bracketing, then safeguarded cubic steps), first trial step 1/|g| then 1;
             scale = 1: initial matrix gamma diag(M) with M_c = 1/(c mean x_c^2 + rho), c = 1 (two classes) or 1/2, first trial step 1.
          3  TRON: trust-region Newton with conjugate gradients, as in LIBLINEAR (Lin, Weng, Keerthi 2008; constants of tron.cpp).
          4  Bohning's quadratic bound (fixed matrix B = c X'X/n + rho I, one factorization, W <- W - G B^-1, monotone) while it pays, then Newton
             (method 0): the switch is made when the decrease of F shrinks by less than exp(-ln(10) cB/cN) per step, cB and cN the arithmetic of
             a step of each kind (a step of the bound must gain a factor ten in fewer operations than a Newton step).

   ARITHMETIC. The data are converted once to single precision (counted in the clock). Products with X: own loops (eight rows at a time, by blocks of rows
   that stay in the second cache while the classes pass; above 32 classes sgemm of scipy's OpenBLAS). Exponentials and logarithms: own vector code. Hessian: own kernel (4 rows at a time, upper triangle, single
   precision inside chunks of 128 rows, double across the chunks), factorized in double by LAPACK. The state of the optimizer (W, gradient, direction)
   is in double. Three levels of precision, the next one as soon as an iteration lowers F by less than `swd` (1e-5; from the second level: 1e-8) of the
   decrease since the start, or when a line search fails:  single: scores, F, residuals and products in single;  mixed: the scores are recomputed in double
   from the raw data, kept in double (the scores of each direction, computed in single, are added), F and the residuals are computed in double, the
   products with X stay in single;  double: the products too (dgemv / dgemm on the raw data). The Hessian is always in single.

   A line search costs one product (the scores of the direction) whatever the number of trial steps: a trial is n K exponentials.
   CHECKPOINTS: after every iteration: seconds since the call (conversion and allocation included), sweeps of the rows ("reads": one per product with
   X, m/n for a Hessian on m rows), F as the solver sees it, and the iterate when snap = 1. */
#ifndef REAL
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INL static inline __attribute__((always_inline))
#define CH 128                                              /* rows of a chunk of the Hessian */
#define OWN_RULE(n, ld, Ke) ((Ke) <= 32)                    /* products in single precision by the loops of this file (measured faster than sgemv / sgemm of scipy's OpenBLAS up to K = 11, 7 % slower at K = 26) */

typedef void (*gemm_t)(char *, char *, int *, int *, int *, void *, void *, int *, void *, int *, void *, void *, int *);
typedef void (*gemv_t)(char *, int *, int *, void *, void *, int *, void *, int *, void *, void *, int *);
typedef void (*potrf_t)(char *, int *, double *, int *, int *);
typedef void (*potrs_t)(char *, int *, int *, double *, int *, double *, int *, int *);

typedef struct {
    int64_t n, d, K, seed, method, maxit, mem, scale, snap, sub0, blas;     /* blas: 0 rule of `own`, 1 always OpenBLAS, 2 always the loops of this file */
    const double *X;                                        /* n x d, rows one after the other */
    const int64_t *y;
    double lam, fstop, swd, tmax;                           /* fstop: the run stops when its own F, computed in double, is at or below this; tmax: seconds after which it stops (0: no limit) */
    gemm_t sgemm, dgemm;
    gemv_t sgemv, dgemv;
    potrf_t dpotrf;
    potrs_t dpotrs;
    double *Wout, *clock, *reads, *fval;                    /* checkpoints: iterates (maxit x K x d, snap = 1), seconds, sweeps, F */
    double info[8];                                         /* 0 iterations in single, 1 products, 2 Hessian sweeps, 3 steps of the bound, 4 trial steps, 5 CG steps, 6 status */
} args_t;

typedef struct {
    args_t *a;
    int64_t n, n8, d, ld, K, Ke, D, nck;
    int dbl, pd, own;                                       /* dbl: scores, F, residuals in double; pd: products with X in double too; own: products in single by the loops of this file */
    int64_t blk;                                            /* rows of a block of the own products (the block stays in the second cache while the classes pass) */
    float *Fs;
    const double *Xd;
    float *Xs, *yl_s, *mk_s, *Wf, *Hs, *da;
    double *yl_d, *mk_d;
    const int64_t *y;
    double lam, rho, t0, reads, prods, hess, trials;
    void *Z, *ZS, *R, *R2, *U, *T, *Pw;                     /* n8 x Ke each, class after class, in the precision of the phase */
} eng_t;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void *zeros(size_t bytes) { void *p = NULL; bytes = (bytes + 127) / 64 * 64; if (posix_memalign(&p, 64, bytes)) abort(); memset(p, 0, bytes); return p; }
static double dot(const double *a, const double *b, int64_t m) { double s = 0; for (int64_t i = 0; i < m; i++) s += a[i] * b[i]; return s; }

#define REAL float
#define SINGLE
#define N(x) x##_s
#define V __m256
#define P(x) _mm256_##x##_ps
#define VL 8
#include __FILE__
#undef REAL
#undef SINGLE
#undef N
#undef V
#undef P
#undef VL
#define REAL double
#define N(x) x##_d
#define V __m256d
#define P(x) _mm256_##x##_pd
#define VL 4
#include __FILE__

/* ------------------------------------------------------------------ products in single precision by own loops (short rows: OpenBLAS pays a toll per row) */
/* z[i] = x_i . w, i < n (ld a multiple of 8, w padded with zeros): eight rows at a time */
static void dots_s(const float *X, int64_t n, int64_t ld, const float *w, float *z) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float *x = X + i * ld;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int64_t q = 0; q < ld; q += 8) {
            const __m256 v = _mm256_loadu_ps(w + q);
            a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + q), a0); a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + ld + q), a1);
            a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 2 * ld + q), a2); a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 3 * ld + q), a3);
            a4 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 4 * ld + q), a4); a5 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 5 * ld + q), a5);
            a6 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 6 * ld + q), a6); a7 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + 7 * ld + q), a7);
        }
        const __m256 u = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3)), t = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
        _mm_storeu_ps(z + i, _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1)));
        _mm_storeu_ps(z + i + 4, _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
    }
    for (; i < n; i++) {
        const float *x = X + i * ld; __m256 a0 = _mm256_setzero_ps(); float o[8];
        for (int64_t q = 0; q < ld; q += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + q), _mm256_loadu_ps(x + q), a0);
        _mm256_storeu_ps(o, a0); z[i] = ((o[0] + o[1]) + (o[2] + o[3])) + ((o[4] + o[5]) + (o[6] + o[7]));
    }
}
/* g[0..ld) += sum_i r[i] x_i: four rows at a time, summed as a tree so that the chain through g is one addition per group */
static void back_s(const float *X, int64_t n, int64_t ld, const float *r, float *g) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *x = X + i * ld;
        const __m256 c0 = _mm256_set1_ps(r[i]), c1 = _mm256_set1_ps(r[i + 1]), c2 = _mm256_set1_ps(r[i + 2]), c3 = _mm256_set1_ps(r[i + 3]);
        for (int64_t q = 0; q < ld; q += 8) {
            const __m256 t = _mm256_fmadd_ps(c0, _mm256_loadu_ps(x + q), _mm256_mul_ps(c1, _mm256_loadu_ps(x + ld + q)));
            const __m256 u = _mm256_fmadd_ps(c2, _mm256_loadu_ps(x + 2 * ld + q), _mm256_mul_ps(c3, _mm256_loadu_ps(x + 3 * ld + q)));
            _mm256_storeu_ps(g + q, _mm256_add_ps(_mm256_loadu_ps(g + q), _mm256_add_ps(t, u)));
        }
    }
    for (; i < n; i++) {
        const float *x = X + i * ld; const __m256 c0 = _mm256_set1_ps(r[i]);
        for (int64_t q = 0; q < ld; q += 8) _mm256_storeu_ps(g + q, _mm256_fmadd_ps(c0, _mm256_loadu_ps(x + q), _mm256_loadu_ps(g + q)));
    }
}

/* ------------------------------------------------------------------ products with the data, in the precision of the phase */
static void scores(eng_t *e, const double *W, void *Z) {      /* Z = X W' (n x Ke) */
    int n = (int)e->n, K = (int)e->Ke, i1 = 1, n8 = (int)e->n8;
    if (!e->pd) {
        int ld = (int)e->ld; float one = 1, zero = 0, *Zf = e->dbl ? e->Fs : (float *)Z;
        for (int64_t k = 0; k < e->Ke; k++) for (int64_t j = 0; j < e->d; j++) e->Wf[k * e->ld + j] = (float)W[k * e->d + j];
        if (e->own) for (int64_t i = 0; i < e->n; i += e->blk) for (int64_t k = 0; k < e->Ke; k++) dots_s(e->Xs + i * e->ld, e->n - i < e->blk ? e->n - i : e->blk, e->ld, e->Wf + k * e->ld, Zf + k * e->n8 + i);
        else if (K == 1) e->a->sgemv("T", &ld, &n, &one, e->Xs, &ld, e->Wf, &i1, &zero, Zf, &i1);
        else e->a->sgemm("T", "N", &n, &K, &ld, &one, e->Xs, &ld, e->Wf, &ld, &zero, Zf, &n8);
        if (e->dbl) for (int64_t k = 0; k < e->Ke; k++) { const float *z = Zf + k * e->n8; double *o = (double *)Z + k * e->n8; for (int64_t i = 0; i < e->n; i++) o[i] = z[i]; }
    } else {
        int d = (int)e->d; double one = 1, zero = 0;
        if (K == 1) e->a->dgemv("T", &d, &n, &one, (void *)e->Xd, &d, (void *)W, &i1, &zero, Z, &i1);
        else e->a->dgemm("T", "N", &n, &K, &d, &one, (void *)e->Xd, &d, (void *)W, &d, &zero, Z, &n8);
    }
    e->reads += 1; e->prods += 1;
}
static void backward(eng_t *e, const void *R, double *G) {    /* G = X' R / n (Ke x d), without the ridge */
    int n = (int)e->n, K = (int)e->Ke, i1 = 1, n8 = (int)e->n8;
    if (!e->pd) {
        int ld = (int)e->ld; float al = (float)(1.0 / e->n), zero = 0; const float *Rf = (const float *)R;
        if (e->dbl) { for (int64_t k = 0; k < e->Ke; k++) { const double *r = (const double *)R + k * e->n8; float *o = e->Fs + k * e->n8; for (int64_t i = 0; i < e->n; i++) o[i] = (float)r[i]; } Rf = e->Fs; }
        if (e->own) {
            memset(e->Wf, 0, sizeof(float) * e->Ke * e->ld);
            for (int64_t i = 0; i < e->n; i += e->blk) for (int64_t k = 0; k < e->Ke; k++) back_s(e->Xs + i * e->ld, e->n - i < e->blk ? e->n - i : e->blk, e->ld, Rf + k * e->n8 + i, e->Wf + k * e->ld);
            for (int64_t q = 0; q < e->Ke * e->ld; q++) e->Wf[q] *= al;
        } else if (K == 1) e->a->sgemv("N", &ld, &n, &al, e->Xs, &ld, (void *)Rf, &i1, &zero, e->Wf, &i1);
        else e->a->sgemm("N", "N", &ld, &K, &n, &al, e->Xs, &ld, (void *)Rf, &n8, &zero, e->Wf, &ld);
        for (int64_t k = 0; k < e->Ke; k++) for (int64_t j = 0; j < e->d; j++) G[k * e->d + j] = e->Wf[k * e->ld + j];
    } else {
        int d = (int)e->d; double al = 1.0 / e->n, zero = 0;
        if (K == 1) e->a->dgemv("N", &d, &n, &al, (void *)e->Xd, &d, (void *)R, &i1, &zero, G, &i1);
        else e->a->dgemm("N", "N", &d, &K, &n, &al, (void *)e->Xd, &d, (void *)R, &n8, &zero, G, &d);
    }
    e->reads += 1; e->prods += 1;
}
/* mean loss at the scores Z + t ZS (ZS may be NULL); residuals in R; *dir = mean_i r_i . zs_i */
static double eloss(eng_t *e, const void *Z, const void *ZS, double t, void *R, double *dir) {
    e->trials += 1;
    return e->dbl ? loss_d(e, Z, ZS, t, R, dir) : loss_s(e, Z, ZS, t, R, dir);
}
static void zaxpy(eng_t *e, void *Z, double t, const void *ZS) { if (e->dbl) axpy_d(e->n8 * e->Ke, Z, t, ZS); else axpy_s(e->n8 * e->Ke, Z, t, ZS); }
static double rget(const eng_t *e, const void *R, int64_t k, int64_t i) { return e->dbl ? ((const double *)R)[k * e->n8 + i] : ((const float *)R)[k * e->n8 + i]; }

static void checkpoint(eng_t *e, const double *W, double F) {
    args_t *a = e->a; const int64_t c = e->nck, d = e->d;
    a->clock[c] = now() - e->t0; a->reads[c] = e->reads; a->fval[c] = F;
    if (a->snap) {
        double *o = a->Wout + c * e->K * d;
        if (e->Ke == 1) for (int64_t j = 0; j < d; j++) { o[j] = -W[j]; o[d + j] = W[j]; }
        else memcpy(o, W, sizeof(double) * e->K * d);
    }
    e->nck++;
    if (a->tmax > 0 && a->clock[c] > a->tmax) a->maxit = e->nck;      /* every loop of iterations stops at maxit */
}
/* next level of precision at the point W; returns F there and puts the gradient in G.
   single -> mixed: the scores are recomputed from the raw data in double and kept in double from then on (the scores of a direction, computed in single, are added
   to them), F and the residuals are computed in double, the products with X stay in single;   mixed -> double: the products are in double too. */
static double refine(eng_t *e, const double *W, double *G) {
    const int64_t n = e->n, m = e->Ke * e->d; double dir;
    if (!e->dbl) {
        e->yl_d = zeros(sizeof(double) * e->n8); e->mk_d = zeros(sizeof(double) * e->n8); e->Fs = zeros(sizeof(float) * e->n8 * e->Ke);
        for (int64_t i = 0; i < n; i++) { e->yl_d[i] = (double)e->y[i]; e->mk_d[i] = 1; }
        e->dbl = 1;
    } else e->pd = 1;
    const int pd = e->pd;
    e->pd = 1; scores(e, W, e->Z); e->pd = pd;
    double F = eloss(e, e->Z, NULL, 0, e->R, &dir) + 0.5 * e->rho * dot(W, W, m);
    backward(e, e->R, G);
    for (int64_t j = 0; j < m; j++) G[j] += e->rho * W[j];
    return F;
}
/* after an iteration that lowered F by dec: is the next level of precision due? (single: below swd of the decrease since the start; mixed: a thousand times less) */
static int due(const eng_t *e, double dec, double F0, double F) { return !e->pd && e->nck < e->a->maxit && dec <= (e->dbl ? 1e-3 : 1.0) * e->a->swd * (F0 - F); }

/* ------------------------------------------------------------------ Hessian */
/* H (d x ld) += sum over m rows (rows[j], or first + j) of w_j x_j x_j': entries (a, q) for q >= a rounded down to a multiple of 8.
   Eight rows at a time (two chains of four products per entry); the coefficients w_j x_ja are broadcast from the row itself. */
static void wgram(const float *X, int64_t ld, int64_t d, const int32_t *rows, int64_t first, int64_t m, const float *w, float *H) {
    int64_t j = 0;
    for (; j + 8 <= m; j += 8) {
        const float *x0 = X + ld * (rows ? rows[j] : first + j), *x1 = X + ld * (rows ? rows[j + 1] : first + j + 1);
        const float *x2 = X + ld * (rows ? rows[j + 2] : first + j + 2), *x3 = X + ld * (rows ? rows[j + 3] : first + j + 3);
        const float *x4 = X + ld * (rows ? rows[j + 4] : first + j + 4), *x5 = X + ld * (rows ? rows[j + 5] : first + j + 5);
        const float *x6 = X + ld * (rows ? rows[j + 6] : first + j + 6), *x7 = X + ld * (rows ? rows[j + 7] : first + j + 7);
        const __m256 w0 = _mm256_set1_ps(w[j]), w1 = _mm256_set1_ps(w[j + 1]), w2 = _mm256_set1_ps(w[j + 2]), w3 = _mm256_set1_ps(w[j + 3]);
        const __m256 w4 = _mm256_set1_ps(w[j + 4]), w5 = _mm256_set1_ps(w[j + 5]), w6 = _mm256_set1_ps(w[j + 6]), w7 = _mm256_set1_ps(w[j + 7]);
        for (int64_t a = 0; a < d; a++) {
            const __m256 c0 = _mm256_mul_ps(w0, _mm256_broadcast_ss(x0 + a)), c1 = _mm256_mul_ps(w1, _mm256_broadcast_ss(x1 + a));
            const __m256 c2 = _mm256_mul_ps(w2, _mm256_broadcast_ss(x2 + a)), c3 = _mm256_mul_ps(w3, _mm256_broadcast_ss(x3 + a));
            const __m256 c4 = _mm256_mul_ps(w4, _mm256_broadcast_ss(x4 + a)), c5 = _mm256_mul_ps(w5, _mm256_broadcast_ss(x5 + a));
            const __m256 c6 = _mm256_mul_ps(w6, _mm256_broadcast_ss(x6 + a)), c7 = _mm256_mul_ps(w7, _mm256_broadcast_ss(x7 + a));
            float *h = H + a * ld;
            for (int64_t q = a & ~7L; q < ld; q += 8) {
                __m256 u = _mm256_fmadd_ps(c0, _mm256_loadu_ps(x0 + q), _mm256_loadu_ps(h + q)), v = _mm256_mul_ps(c1, _mm256_loadu_ps(x1 + q));
                u = _mm256_fmadd_ps(c2, _mm256_loadu_ps(x2 + q), u); v = _mm256_fmadd_ps(c3, _mm256_loadu_ps(x3 + q), v);
                u = _mm256_fmadd_ps(c4, _mm256_loadu_ps(x4 + q), u); v = _mm256_fmadd_ps(c5, _mm256_loadu_ps(x5 + q), v);
                u = _mm256_fmadd_ps(c6, _mm256_loadu_ps(x6 + q), u); v = _mm256_fmadd_ps(c7, _mm256_loadu_ps(x7 + q), v);
                _mm256_storeu_ps(h + q, _mm256_add_ps(u, v));
            }
        }
    }
    for (; j < m; j++) {
        const float *x0 = X + ld * (rows ? rows[j] : first + j);
        const __m256 w0 = _mm256_set1_ps(w[j]);
        for (int64_t a = 0; a < d; a++) {
            const __m256 c0 = _mm256_mul_ps(w0, _mm256_broadcast_ss(x0 + a));
            float *h = H + a * ld;
            for (int64_t q = a & ~7L; q < ld; q += 8) _mm256_storeu_ps(h + q, _mm256_fmadd_ps(c0, _mm256_loadu_ps(x0 + q), _mm256_loadu_ps(h + q)));
        }
    }
}
/* A (D x D, upper triangle by rows = lower by columns) = Hessian in the reduced variables on the rows rows[0..m) (NULL: all), residuals R of the point.
   two classes: weights 4 p (1 - p), ridge 2 lam. unit = 1: weights 1 and no ridge, d x d (the matrix of Bohning's bound). */
static void hessian(eng_t *e, const void *R, const int32_t *rows, int64_t m, double *A, int unit) {
    const int64_t d = e->d, ld = e->ld, K = e->K, Kr = (unit || K == 2) ? 1 : K - 1, D = Kr * d;
    float *H = e->Hs, *da = e->da, w[CH], pk[CH];
    memset(A, 0, sizeof(double) * D * D);
    if (rows == NULL) m = e->n;
    for (int64_t c = 0; c < m; c += CH) {
        const int64_t mc = m - c < CH ? m - c : CH;
        const int32_t *rc = rows ? rows + c : NULL;
        if (Kr == 1 && (unit || K == 2)) {
            for (int64_t j = 0; j < mc; j++) {
                const int64_t i = rows ? rows[c + j] : c + j;
                if (unit) w[j] = 1; else { const double p = 0.5 * rget(e, R, 0, i) + (double)e->y[i]; w[j] = (float)(4 * p * (1 - p)); }
            }
            wgram(e->Xs, ld, d, rc, c, mc, w, H);
            for (int64_t a = 0; a < d; a++) { float *h = H + a * ld; double *o = A + a * d; for (int64_t q = a; q < d; q++) o[q] += h[q]; memset(h, 0, sizeof(float) * ld); }
        } else {
            for (int64_t j = 0; j < mc; j++) {
                const int64_t i = rows ? rows[c + j] : c + j;
                pk[j] = (float)(rget(e, R, K - 1, i) + (e->y[i] == K - 1));
                for (int64_t a = 0; a < Kr; a++) da[a * CH + j] = (float)(rget(e, R, a, i) + (e->y[i] == a)) - pk[j];
            }
            for (int64_t a = 0; a < Kr; a++) for (int64_t b = a; b < Kr; b++) {
                const float *u = da + a * CH, *v = da + b * CH;
                if (a == b) for (int64_t j = 0; j < mc; j++) w[j] = u[j] + 2 * pk[j] - u[j] * u[j];
                else for (int64_t j = 0; j < mc; j++) w[j] = pk[j] - u[j] * v[j];
                wgram(e->Xs, ld, d, rc, c, mc, w, H);
                for (int64_t i = 0; i < d; i++) {
                    float *h = H + i * ld; double *o = A + (a * d + i) * D + b * d;
                    for (int64_t q = i; q < d; q++) o[q] += h[q];
                    if (a != b) for (int64_t q = i + 1; q < d; q++) A[(a * d + q) * D + b * d + i] += h[q];
                    memset(h, 0, sizeof(float) * ld);
                }
            }
        }
    }
    const double s = 1.0 / m;
    for (int64_t i = 0; i < D * D; i++) A[i] *= s;
    if (!unit) for (int64_t a = 0; a < Kr; a++) for (int64_t b = a; b < Kr; b++) for (int64_t i = 0; i < d; i++) A[(a * d + i) * D + b * d + i] += e->lam * (K == 2 ? 2 : (a == b) + 1);
    e->reads += (double)m / e->n; e->hess += (double)m / e->n;
}
/* S = -H^-1 G in the Ke rows (H: reduced matrix A; Af: room for its factor). A multiple of the identity is added if the factorization fails. */
static void newton_dir(eng_t *e, const double *A, double *Af, const double *G, double *S, double *rhs) {
    const int64_t d = e->d, K = e->K, Kr = K == 2 ? 1 : K - 1, D = Kr * d;
    int Di = (int)D, i1 = 1, info = 1; double shift = 0, tr = 0;
    for (int64_t i = 0; i < D; i++) tr += A[i * D + i];
    for (int t = 0; t < 12 && info; t++) {
        memcpy(Af, A, sizeof(double) * D * D);
        for (int64_t i = 0; i < D; i++) Af[i * D + i] += shift;
        e->a->dpotrf("L", &Di, Af, &Di, &info);
        shift = shift > 0 ? 10 * shift : 1e-7 * tr / D;
    }
    if (K == 2) for (int64_t j = 0; j < d; j++) rhs[j] = -G[j];
    else for (int64_t a = 0; a < Kr; a++) for (int64_t j = 0; j < d; j++) rhs[a * d + j] = G[(K - 1) * d + j] - G[a * d + j];
    e->a->dpotrs("L", &Di, &i1, Af, &Di, rhs, &Di, &info);
    if (K == 2) memcpy(S, rhs, sizeof(double) * d);
    else {
        memcpy(S, rhs, sizeof(double) * D);
        for (int64_t j = 0; j < d; j++) { double s = 0; for (int64_t a = 0; a < Kr; a++) s += rhs[a * d + j]; S[(K - 1) * d + j] = -s; }
    }
}
static uint64_t rng_next(uint64_t *s) { uint64_t z = (*s += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }

/* ------------------------------------------------------------------ Newton (all rows, or a growing random part of them for the Hessian) */
/* from the point (W, F, G; scores in e->Z, residuals in e->R) until a stopping rule; returns F */
static double newton(eng_t *e, double *W, double F, double *G, double F0, int sub) {
    args_t *a = e->a; const int64_t n = e->n, m = e->Ke * e->d, D = e->D;
    double *A = zeros(sizeof(double) * D * D), *Af = zeros(sizeof(double) * D * D), *S = zeros(sizeof(double) * m), *rhs = zeros(sizeof(double) * (D + 1));
    int32_t *perm = NULL; int64_t ms = n;
    if (sub) {
        uint64_t st = 0x1234567ULL + (uint64_t)a->seed; perm = zeros(sizeof(int32_t) * n);
        for (int64_t i = 0; i < n; i++) perm[i] = (int32_t)i;
        for (int64_t i = n - 1; i > 0; i--) { const int64_t j = (int64_t)(rng_next(&st) % (uint64_t)(i + 1)); const int32_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        ms = a->sub0 > 0 ? a->sub0 : (n / 16 > 10 * D ? n / 16 : 10 * D);
    }
    while (e->nck < a->maxit) {
        if (ms > n) ms = n;
        hessian(e, e->R, ms < n ? perm : NULL, ms, A, 0); ms *= 2;
        newton_dir(e, A, Af, G, S, rhs);
        const double gs = dot(G, S, m), ww = dot(W, W, m), ws = dot(W, S, m), ss = dot(S, S, m), noise = (e->dbl ? 1e-14 : 1e-7) * fabs(F);
        if (!(gs < 0)) { a->info[6] = 2; break; }
        scores(e, S, e->ZS);
        double t = 1, Fn = 0, dir; int ok = 0;
        for (int i = 0; i < 40; i++, t *= 0.5) {
            Fn = eloss(e, e->Z, e->ZS, t, e->R2, &dir) + 0.5 * e->rho * (ww + 2 * t * ws + t * t * ss);
            if (Fn <= F + 1e-4 * t * gs + noise) { ok = 1; break; }
        }
        if (!ok) {                                           /* no step lowers F: the precision is exhausted, or the point is the solution */
            if (e->pd) { a->info[6] = 1; break; }
            F = refine(e, W, G); continue;
        }
        for (int64_t j = 0; j < m; j++) W[j] += t * S[j];
        zaxpy(e, e->Z, t, e->ZS);
        { void *x = e->R; e->R = e->R2; e->R2 = x; }
        const double dec = F - Fn; F = Fn;
        backward(e, e->R, G);
        for (int64_t j = 0; j < m; j++) G[j] += e->rho * W[j];
        if (!e->dbl) a->info[0] += 1;
        checkpoint(e, W, F);
        const int tiny = -0.5 * gs <= 1e-10 * (F0 - F);     /* Newton decrement: trusted at the last level only */
        if ((e->dbl && F <= a->fstop) || (e->pd && tiny)) break;
        if (due(e, dec, F0, F) || (tiny && !e->pd && e->nck < a->maxit)) F = refine(e, W, G);
    }
    free(A); free(Af); free(S); free(rhs); free(perm);
    return F;
}

/* ------------------------------------------------------------------ Bohning's bound, then Newton */
static void bohning(eng_t *e, double *W, double F, double *G, double F0) {
    args_t *a = e->a; const int64_t d = e->d, m = e->Ke * d, K = e->K, Kr = K == 2 ? 1 : K - 1;
    double *B = zeros(sizeof(double) * d * d), *S = zeros(sizeof(double) * m), prev = 0;
    int di = (int)d, ke = (int)e->Ke, info = 1;
    const double cB = 2.0 * d * e->Ke, cN = 0.25 * d * d * Kr * (Kr + 1) + cB, theta = exp(-log(10.0) * cB / cN), c = K == 2 ? 1.0 : 0.5;
    hessian(e, NULL, NULL, e->n, B, 1);
    double tr = 0, shift = 0;
    for (int64_t i = 0; i < d; i++) tr += B[i * d + i];
    double *Bf = zeros(sizeof(double) * d * d);
    for (int t = 0; t < 12 && info; t++) {
        for (int64_t i = 0; i < d * d; i++) Bf[i] = c * B[i];
        for (int64_t i = 0; i < d; i++) Bf[i * d + i] += e->rho + shift;
        a->dpotrf("L", &di, Bf, &di, &info);
        shift = shift > 0 ? 10 * shift : 1e-7 * tr / d;
    }
    for (int it = 0; e->nck < a->maxit && it < 200; it++) {
        for (int64_t j = 0; j < m; j++) S[j] = -G[j];
        a->dpotrs("L", &di, &ke, Bf, &di, S, &di, &info);
        const double ww = dot(W, W, m), ws = dot(W, S, m), ss = dot(S, S, m); double dir;
        scores(e, S, e->ZS);
        const double Fn = eloss(e, e->Z, e->ZS, 1, e->R, &dir) + 0.5 * e->rho * (ww + 2 * ws + ss), dec = F - Fn;
        if (!(dec > 0)) {                                    /* the bound guarantees a decrease: rounding only */
            eloss(e, e->Z, NULL, 0, e->R, &dir); e->trials -= 1;
            if (!e->pd) { F = refine(e, W, G); continue; }
            break;
        }
        for (int64_t j = 0; j < m; j++) W[j] += S[j];
        zaxpy(e, e->Z, 1, e->ZS);
        F = Fn;
        backward(e, e->R, G);
        for (int64_t j = 0; j < m; j++) G[j] += e->rho * W[j];
        if (!e->dbl) a->info[0] += 1;
        a->info[3] += 1;
        checkpoint(e, W, F);
        if (e->dbl && F <= a->fstop) { free(B); free(Bf); free(S); return; }
        const int slow = it >= 1 && dec > theta * prev;
        prev = dec;
        if (due(e, dec, F0, F)) F = refine(e, W, G);
        if (slow) break;
    }
    free(B); free(Bf); free(S);
    newton(e, W, F, G, F0, 0);
}

/* ------------------------------------------------------------------ L-BFGS */
typedef struct { eng_t *e; double ww, ws, ss; } ls_t;
static double phi(ls_t *l, double t, double *g) {
    eng_t *e = l->e; double dir;
    const double f = eloss(e, e->Z, e->ZS, t, e->R, &dir);
    *g = dir + e->rho * (l->ws + t * l->ss);
    return f + 0.5 * e->rho * (l->ww + 2 * t * l->ws + t * t * l->ss);
}
/* strong Wolfe conditions (1e-4, 0.9). Returns 1 with the step and F there (e->R: residuals there), 0 if no step was found. */
static int wolfe(ls_t *l, double f0, double g0, double t, double noise, double *tout, double *fout) {
    const double c1 = 1e-4, c2 = 0.9;
    double tp = 0, fp = f0, gp = g0, f = f0, g = g0, lo = 0, flo = f0, glo = g0, hi = 0, fhi = 0, ghi = 0; int br = 0;
    for (int i = 0; i < 40; i++) {
        f = phi(l, t, &g);
        if (!(f <= f0 + c1 * t * g0 + noise) || (i > 0 && f >= fp)) { lo = tp; flo = fp; glo = gp; hi = t; fhi = f; ghi = g; br = 1; break; }
        if (fabs(g) <= -c2 * g0) { *tout = t; *fout = f; return 1; }
        if (g >= 0) { lo = t; flo = f; glo = g; hi = tp; fhi = fp; ghi = gp; br = 1; break; }
        tp = t; fp = f; gp = g; t *= 2;
    }
    if (!br) { *tout = t; *fout = f; return 1; }             /* forty doublings without a bracket: the last point satisfies the decrease */
    for (int i = 0; i < 40; i++) {
        const double d1 = glo + ghi - 3 * (flo - fhi) / (lo - hi), d2s = d1 * d1 - glo * ghi, a = lo < hi ? lo : hi, b = lo < hi ? hi : lo;
        t = 0.5 * (lo + hi);
        if (d2s >= 0 && isfinite(fhi)) {
            const double d2 = (hi > lo ? 1 : -1) * sqrt(d2s), c = hi - (hi - lo) * (ghi + d2 - d1) / (ghi - glo + 2 * d2);
            if (c > a + 0.1 * (b - a) && c < b - 0.1 * (b - a)) t = c;
        }
        f = phi(l, t, &g);
        if (!(f <= f0 + c1 * t * g0 + noise) || f >= flo) { hi = t; fhi = f; ghi = g; }
        else {
            if (fabs(g) <= -c2 * g0) { *tout = t; *fout = f; return 1; }
            if (g * (hi - lo) >= 0) { hi = lo; fhi = flo; ghi = glo; }
            lo = t; flo = f; glo = g;
        }
        if (fabs(hi - lo) <= 1e-13 * (fabs(lo) + fabs(hi))) break;
    }
    if (lo > 0 && flo < f0) { *fout = phi(l, lo, &g); *tout = lo; return 1; }   /* a point with a sufficient decrease, without the curvature condition */
    return 0;
}
static void lbfgs(eng_t *e, double *W, double F, double *G, double F0) {
    args_t *a = e->a; const int64_t n = e->n, d = e->d, ld = e->ld, m = e->Ke * d, mem = a->mem > 0 ? a->mem : 10;
    double *Sm = zeros(sizeof(double) * mem * m), *Ym = zeros(sizeof(double) * mem * m), *rh = zeros(sizeof(double) * mem), *al = zeros(sizeof(double) * mem);
    double *S = zeros(sizeof(double) * m), *Gn = zeros(sizeof(double) * m), *M = zeros(sizeof(double) * m), gamma = 1;
    int64_t cnt = 0, head = 0, it = 0;
    for (int64_t j = 0; j < m; j++) M[j] = 1;
    if (a->scale) {                                          /* second moments of the columns: one sweep */
        double *s = zeros(sizeof(double) * ld);
        for (int64_t i = 0; i < n; i++) { const float *x = e->Xs + i * ld; for (int64_t j = 0; j < d; j++) s[j] += (double)x[j] * x[j]; }
        for (int64_t k = 0; k < e->Ke; k++) for (int64_t j = 0; j < d; j++) M[k * d + j] = 1 / ((e->K == 2 ? 1.0 : 0.5) * s[j] / n + e->rho);
        free(s); e->reads += 1;
    }
    while (e->nck < a->maxit) {
        for (int64_t j = 0; j < m; j++) S[j] = G[j];
        for (int64_t q = 0; q < cnt; q++) { const int64_t i = (head - 1 - q + 2 * mem) % mem; al[i] = rh[i] * dot(Sm + i * m, S, m); for (int64_t j = 0; j < m; j++) S[j] -= al[i] * Ym[i * m + j]; }
        for (int64_t j = 0; j < m; j++) S[j] *= gamma * M[j];
        for (int64_t q = cnt - 1; q >= 0; q--) { const int64_t i = (head - 1 - q + 2 * mem) % mem; const double b = rh[i] * dot(Ym + i * m, S, m); for (int64_t j = 0; j < m; j++) S[j] += (al[i] - b) * Sm[i * m + j]; }
        for (int64_t j = 0; j < m; j++) S[j] = -S[j];
        double gs = dot(G, S, m);
        if (!(gs < 0)) { cnt = 0; gamma = 1; for (int64_t j = 0; j < m; j++) S[j] = -M[j] * G[j]; gs = dot(G, S, m); if (!(gs < 0)) { a->info[6] = 2; break; } }
        ls_t l = {e, dot(W, W, m), dot(W, S, m), dot(S, S, m)};
        scores(e, S, e->ZS);
        double t = 1, Fn = F;
        if (it == 0 && !a->scale) t = 1 / sqrt(dot(G, G, m));
        if (!wolfe(&l, F, gs, t, (e->dbl ? 1e-14 : 1e-7) * fabs(F), &t, &Fn)) {
            if (e->pd) { a->info[6] = 1; break; }
            F = refine(e, W, G); cnt = 0; gamma = 1; continue;
        }
        for (int64_t j = 0; j < m; j++) W[j] += t * S[j];
        zaxpy(e, e->Z, t, e->ZS);
        const double dec = F - Fn; F = Fn;
        backward(e, e->R, Gn);
        for (int64_t j = 0; j < m; j++) Gn[j] += e->rho * W[j];
        double sy = 0, yy = 0, yMy = 0;
        for (int64_t j = 0; j < m; j++) { const double s = t * S[j], y = Gn[j] - G[j]; Sm[head * m + j] = s; Ym[head * m + j] = y; sy += s * y; yy += y * y; yMy += M[j] * y * y; G[j] = Gn[j]; }
        if (sy > 1e-12 * sqrt(yy) * t * sqrt(l.ss)) { rh[head] = 1 / sy; gamma = sy / yMy; head = (head + 1) % mem; if (cnt < mem) cnt++; }
        if (!e->dbl) a->info[0] += 1;
        it++;
        checkpoint(e, W, F);
        if (e->dbl && (F <= a->fstop || dot(G, G, m) <= 2 * e->rho * 1e-8 * (F0 - F))) break;
        if (due(e, dec, F0, F)) F = refine(e, W, G);        /* the pairs are kept: their rounding is far below the curvature they carry */
    }
    free(Sm); free(Ym); free(rh); free(al); free(S); free(Gn); free(M);
}

/* ------------------------------------------------------------------ TRON (LIBLINEAR, tron.cpp) */
static void hv(eng_t *e, const double *v, double *Hv) {      /* Hessian times v at the point whose weights are in e->Pw: two products */
    scores(e, v, e->U);
    if (e->dbl) hvw_d(e, e->Pw, e->U, e->T); else hvw_s(e, e->Pw, e->U, e->T);
    backward(e, e->T, Hv);
    for (int64_t j = 0; j < e->Ke * e->d; j++) Hv[j] += e->rho * v[j];
}
static void tron(eng_t *e, double *W, double F, double *G, double F0) {
    args_t *a = e->a; const int64_t m = e->Ke * e->d;
    const double eta0 = 1e-4, eta1 = 0.25, eta2 = 0.75, sigma1 = 0.25, sigma2 = 0.5, sigma3 = 4;
    double *s = zeros(sizeof(double) * m), *r = zeros(sizeof(double) * m), *dv = zeros(sizeof(double) * m), *Hd = zeros(sizeof(double) * m);
    double delta = sqrt(dot(G, G, m)), last = INFINITY; int64_t iter = 1; int rej = 0;
    while (e->nck < a->maxit) {
        if (due(e, last, F0, F)) F = refine(e, W, G);
        if (e->dbl) pw_d(e, e->R, e->Pw); else pw_s(e, e->R, e->Pw);
        /* conjugate gradients in the trust region */
        const double gn = sqrt(dot(G, G, m)), cgtol = 0.1 * gn; double rTr; int reach = 0;
        for (int64_t j = 0; j < m; j++) { s[j] = 0; r[j] = -G[j]; dv[j] = r[j]; }
        rTr = dot(r, r, m);
        for (int64_t cg = 0; cg < (m > 5 ? m : 5); cg++) {
            if (sqrt(rTr) <= cgtol) break;
            hv(e, dv, Hd); a->info[5] += 1;
            double alpha = rTr / dot(dv, Hd, m);
            for (int64_t j = 0; j < m; j++) s[j] += alpha * dv[j];
            if (sqrt(dot(s, s, m)) > delta) {
                reach = 1;
                for (int64_t j = 0; j < m; j++) s[j] -= alpha * dv[j];
                const double std = dot(s, dv, m), sts = dot(s, s, m), dtd = dot(dv, dv, m), dsq = delta * delta, rad = sqrt(std * std + dtd * (dsq - sts));
                alpha = std >= 0 ? (dsq - sts) / (std + rad) : (rad - std) / dtd;
                for (int64_t j = 0; j < m; j++) { s[j] += alpha * dv[j]; r[j] -= alpha * Hd[j]; }
                break;
            }
            for (int64_t j = 0; j < m; j++) r[j] -= alpha * Hd[j];
            const double rn = dot(r, r, m), beta = rn / rTr;
            for (int64_t j = 0; j < m; j++) dv[j] = beta * dv[j] + r[j];
            rTr = rn;
        }
        const double gs = dot(G, s, m), prered = -0.5 * (gs - dot(s, r, m)), ww = dot(W, W, m), ws = dot(W, s, m), ss = dot(s, s, m), snorm = sqrt(ss); double dir;
        scores(e, s, e->ZS);
        const double Fn = eloss(e, e->Z, e->ZS, 1, e->R2, &dir) + 0.5 * e->rho * (ww + 2 * ws + ss), actred = F - Fn;
        if (iter == 1 && snorm < delta) delta = snorm;
        const double alpha = Fn - F - gs <= 0 ? sigma3 : fmax(sigma1, -0.5 * (gs / (Fn - F - gs)));
        if (actred < eta0 * prered) delta = fmin(fmax(alpha, sigma1) * snorm, sigma2 * delta);
        else if (actred < eta1 * prered) delta = fmax(sigma1 * delta, fmin(alpha * snorm, sigma2 * delta));
        else if (actred < eta2 * prered) delta = fmax(sigma1 * delta, fmin(alpha * snorm, sigma3 * delta));
        else delta = reach ? sigma3 * delta : fmax(delta, fmin(alpha * snorm, sigma3 * delta));
        last = prered;
        if (actred > eta0 * prered) {
            iter++;
            for (int64_t j = 0; j < m; j++) W[j] += s[j];
            zaxpy(e, e->Z, 1, e->ZS);
            { void *x = e->R; e->R = e->R2; e->R2 = x; }
            F = Fn;
            backward(e, e->R, G);
            for (int64_t j = 0; j < m; j++) G[j] += e->rho * W[j];
            if (!e->dbl) a->info[0] += 1;
            checkpoint(e, W, F);
            if (e->dbl && (F <= a->fstop || dot(G, G, m) <= 2 * e->rho * 1e-8 * (F0 - F))) break;
            rej = 0;
        } else if (!e->pd && ++rej >= 3) last = 0;           /* three refused steps in a row: next level of precision */
        if (!(prered > 0)) { a->info[6] = 2; if (e->pd) break; last = 0; }
        if (e->pd && fabs(actred) <= 1e-13 * fabs(F) && fabs(prered) <= 1e-13 * fabs(F)) { a->info[6] = 1; break; }
        if (iter > 100000) break;
    }
    free(s); free(r); free(dv); free(Hd);
}

/* ------------------------------------------------------------------ entry */
int64_t solve(args_t *a) {
    eng_t E, *e = &E; memset(e, 0, sizeof(E));
    e->t0 = now(); e->a = a;
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040);                                /* tiny numbers are zero (weights of rows classified with certainty) */
    const int64_t n = a->n, d = a->d, K = a->K, Ke = K == 2 ? 1 : K, ld = (d + 7) & ~7L, n8 = (n + 7) & ~7L, m = Ke * d;
    e->n = n; e->n8 = n8; e->d = d; e->ld = ld; e->K = K; e->Ke = Ke; e->D = (K == 2 ? 1 : K - 1) * d; e->Xd = a->X; e->y = a->y; e->lam = a->lam; e->rho = K == 2 ? 2 * a->lam : a->lam;
    memset(a->info, 0, sizeof(a->info));
    e->own = a->blas == 2 || (a->blas == 0 && OWN_RULE(n, ld, Ke));
    if (posix_memalign((void **)&e->Xs, 64, sizeof(float) * (n * ld + 16))) abort();
    for (int64_t i = 0; i < n; i++) { const double *x = a->X + i * d; float *o = e->Xs + i * ld; for (int64_t j = 0; j < d; j++) o[j] = (float)x[j]; for (int64_t j = d; j < ld; j++) o[j] = 0; }
    e->blk = Ke == 1 ? n : ((1 << 16) / ld > 64 ? ((1 << 16) / ld) & ~7L : 64);
    e->yl_s = zeros(sizeof(float) * n8); e->mk_s = zeros(sizeof(float) * n8);
    for (int64_t i = 0; i < n; i++) { e->yl_s[i] = (float)a->y[i]; e->mk_s[i] = 1; }
    e->Wf = zeros(sizeof(float) * (Ke * ld + 8)); e->Hs = zeros(sizeof(float) * d * ld); e->da = zeros(sizeof(float) * (K + 1) * CH);
    const size_t zb = sizeof(double) * n8 * Ke;
    e->Z = zeros(zb); e->ZS = zeros(zb); e->R = zeros(zb); e->R2 = zeros(zb);
    if (a->method == 3) { e->U = zeros(zb); e->T = zeros(zb); e->Pw = zeros(zb); }
    double *W = zeros(sizeof(double) * m), *G = zeros(sizeof(double) * m), dir;
    const double F0 = eloss(e, e->Z, NULL, 0, e->R, &dir);   /* W = 0: the scores are zero, no product */
    backward(e, e->R, G);
    if (a->method == 0) newton(e, W, F0, G, F0, 0);
    else if (a->method == 1) newton(e, W, F0, G, F0, 1);
    else if (a->method == 2) lbfgs(e, W, F0, G, F0);
    else if (a->method == 3) tron(e, W, F0, G, F0);
    else bohning(e, W, F0, G, F0);
    a->info[1] = e->prods; a->info[2] = e->hess; a->info[4] = e->trials; a->info[7] = e->dbl + e->pd;
    free(e->Xs); free(e->yl_s); free(e->mk_s); free(e->Wf); free(e->Hs); free(e->da); free(e->Z); free(e->ZS); free(e->R); free(e->R2); free(e->U); free(e->T); free(e->Pw);
    free(e->yl_d); free(e->mk_d); free(e->Fs); free(W); free(G);
    _mm_setcsr(csr);
    return e->nck;
}

#else  /* ------------------------------------------------------------------ the part compiled for each precision */

#define S1 P(set1)
#define LD P(loadu)
#define ST P(storeu)

/* exp(x), |x| <= 700 (double), 86 (float): x = k log 2 + r, polynomial on |r| <= log(2)/2 (coefficients of cadam.c: relative error 2e-16, 2e-9) */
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
#define NT 12
#define ACC(s, v) s = _mm256_add_pd(s, v)
#else
INL V N(vexp)(V x) {
    V k = P(round)(P(mul)(x, S1(1.44269504f)), 8);
    V r = P(fnmadd)(k, S1(-2.12194440e-4f), P(fnmadd)(k, S1(0.693359375f), x)), p = S1(1.3836831538e-03f);
    static const float c[6] = {1.0f, 1.0000000363e+00f, 4.9999992075e-01f, 1.6666420072e-01f, 4.1668226264e-02f, 8.3748240340e-03f};
    for (int i = 5; i >= 0; i--) p = P(fmadd)(p, r, S1(c[i]));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return P(mul)(p, _mm256_castsi256_ps(e));
}
#define EMAX 86.0
#define NT 5
#define ACC(s, v) s = _mm256_add_pd(s, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(v)), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1))))
#endif

/* 2 atanh(w) = log((1 + w)/(1 - w)) for |w| <= 0.172: 2 w (1 + w^2/3 + w^4/5 + ...), NT terms */
INL V N(atanh2)(V w) {
    const V w2 = P(mul)(w, w);
    V p = S1((REAL)(1.0 / (2 * NT - 1)));
    for (int i = NT - 2; i >= 0; i--) p = P(fmadd)(p, w2, S1((REAL)(1.0 / (2 * i + 1))));
    return P(mul)(P(add)(w, w), p);
}
/* log(x), x >= 1: x = 2^k m, m in (0.707, 1.414], log m = 2 atanh((m - 1)/(m + 1)) */
INL V N(vlog)(V x) {
#ifdef SINGLE
    const __m256i b = _mm256_castps_si256(x);
    V kf = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b, 23), _mm256_set1_epi32(127)));
    V m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(b, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f800000)));
#else
    const __m256i b = _mm256_castpd_si256(x);
    V kf = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(_mm256_srli_epi64(b, 52), _mm256_set1_epi64x(0x4330000000000000LL))), S1(4503599627370496.0 + 1023.0));
    V m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(b, _mm256_set1_epi64x(0x000fffffffffffffLL)), _mm256_set1_epi64x(0x3ff0000000000000LL)));
#endif
    const V big = P(cmp)(m, S1((REAL)1.4142135623730951), _CMP_GT_OQ);
    m = P(blendv)(m, P(mul)(m, S1(0.5)), big);
    kf = P(add)(kf, P(and)(big, S1(1)));
    return P(fmadd)(kf, S1((REAL)0.6931471805599453), N(atanh2)(P(div)(P(sub)(m, S1(1)), P(add)(m, S1(1)))));
}

static double N(loss)(const eng_t *e, const REAL *Z, const REAL *ZS, double t_, REAL *R, double *dir) {
    const int64_t n8 = e->n8, K = e->Ke;
    const REAL *yl = e->N(yl), *mk = e->N(mk);
    const V t = S1((REAL)t_), one = S1(1), zero = P(setzero)();
    __m256d sl = _mm256_setzero_pd(), sd = _mm256_setzero_pd();
    if (K == 1) {
        for (int64_t i = 0; i < n8; i += VL) {
            const V zs = ZS ? LD(ZS + i) : zero, z = P(fmadd)(t, zs, LD(Z + i)), u = P(add)(z, z), y = LD(yl + i), m = LD(mk + i);
            const V au = P(andnot)(S1((REAL)-0.0), u), ex = N(vexp)(P(max)(S1((REAL)-EMAX), P(sub)(zero, au)));      /* exp(-|u|) */
            const V inv = P(div)(one, P(add)(one, ex)), p = P(blendv)(P(mul)(ex, inv), inv, P(cmp)(u, zero, _CMP_GE_OQ));
            const V q = P(mul)(m, P(mul)(S1(2), P(sub)(p, y)));
            const V big = P(cmp)(ex, S1((REAL)0.41421356237309515), _CMP_GT_OQ);                                       /* log(1 + ex) */
            const V w = P(div)(P(blendv)(ex, P(sub)(ex, one), big), P(add)(ex, P(blendv)(S1(2), S1(3), big)));
            V l = P(add)(N(atanh2)(w), P(and)(big, S1((REAL)0.6931471805599453)));
            l = P(mul)(m, P(add)(l, P(max)(zero, P(mul)(P(fnmadd)(S1(2), y, one), u))));
            ACC(sl, l); ACC(sd, P(mul)(q, zs));
            ST(R + i, q);
        }
    } else {
        for (int64_t i = 0; i < n8; i += VL) {
            const V y = LD(yl + i), m = LD(mk + i);
            V mx = S1((REAL)-1e30), s = zero, zy = zero, ds = zero;
            for (int64_t k = 0; k < K; k++) {
                const V z = ZS ? P(fmadd)(t, LD(ZS + k * n8 + i), LD(Z + k * n8 + i)) : LD(Z + k * n8 + i);
                ST(R + k * n8 + i, z); mx = P(max)(mx, z);
            }
            for (int64_t k = 0; k < K; k++) {
                const V z = LD(R + k * n8 + i), ex = N(vexp)(P(max)(S1((REAL)-EMAX), P(sub)(z, mx)));
                zy = P(add)(zy, P(and)(P(cmp)(y, S1((REAL)k), _CMP_EQ_OQ), z)); s = P(add)(s, ex);
                ST(R + k * n8 + i, ex);
            }
            const V inv = P(div)(one, s);
            for (int64_t k = 0; k < K; k++) {
                const V r = P(mul)(m, P(fmsub)(LD(R + k * n8 + i), inv, P(and)(P(cmp)(y, S1((REAL)k), _CMP_EQ_OQ), one)));
                ST(R + k * n8 + i, r);
                if (ZS) ds = P(fmadd)(r, LD(ZS + k * n8 + i), ds);
            }
            const V l = P(mul)(m, P(sub)(P(add)(mx, N(vlog)(s)), zy));
            ACC(sl, l); ACC(sd, ds);
        }
    }
    double o[4], q[4];
    _mm256_storeu_pd(o, sl); _mm256_storeu_pd(q, sd);
    *dir = (q[0] + q[1] + q[2] + q[3]) / e->n;
    return (o[0] + o[1] + o[2] + o[3]) / e->n;
}
static void N(axpy)(int64_t m, REAL *Z, double t, const REAL *ZS) { const REAL s = (REAL)t; for (int64_t i = 0; i < m; i++) Z[i] += s * ZS[i]; }
/* weights of the Hessian-vector products from the residuals: two classes: 4 p (1 - p); otherwise the probabilities */
static void N(pw)(const eng_t *e, const REAL *R, REAL *Pw) {
    const int64_t n = e->n, n8 = e->n8, K = e->Ke;
    if (K == 1) for (int64_t i = 0; i < n; i++) { const REAL p = (REAL)0.5 * R[i] + (REAL)e->y[i]; Pw[i] = 4 * p * (1 - p); }
    else for (int64_t k = 0; k < K; k++) for (int64_t i = 0; i < n; i++) Pw[k * n8 + i] = R[k * n8 + i] + (REAL)(e->y[i] == k);
}
/* T = C U row by row: two classes: h u; otherwise p (u - p.u) */
static void N(hvw)(const eng_t *e, const REAL *Pw, const REAL *U, REAL *T) {
    const int64_t n = e->n, n8 = e->n8, K = e->Ke;
    if (K == 1) { for (int64_t i = 0; i < n; i++) T[i] = Pw[i] * U[i]; return; }
    REAL *pu = T + (K - 1) * n8;                              /* the last class is written last */
    for (int64_t i = 0; i < n; i++) pu[i] = Pw[i] * U[i];
    for (int64_t k = 1; k < K; k++) for (int64_t i = 0; i < n; i++) pu[i] += Pw[k * n8 + i] * U[k * n8 + i];
    for (int64_t k = 0; k < K; k++) for (int64_t i = 0; i < n; i++) T[k * n8 + i] = Pw[k * n8 + i] * (U[k * n8 + i] - pu[i]);
}
#undef S1
#undef LD
#undef ST
#undef EMAX
#undef NT
#undef ACC
#endif
