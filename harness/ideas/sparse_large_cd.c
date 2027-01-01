/* LIBLINEAR's dual coordinate descent for L2-regularized logistic regression (Yu, Huang and Lin, Machine Learning 2011; liblinear linear.cpp,
   solve_l2r_lr_dual), written again in C with the rows in single precision (as grit) and w in double, for the seconds of sparse_large_lib.py.
   Primal: min_w 0.5 |w|^2 + C sum_i log(1 + exp(-y_i w.x_i)). Dual variables alpha[2i], alpha[2i+1] = C - alpha[2i]; one Newton sub-problem per row
   (innereps 1e-2 shrinking to 1e-8, at most 100 inner steps), a random permutation per outer iteration, as liblinear; no stopping test (the caller
   gives the number of outer iterations). The clock starts when the raw double arrays are handed over: the copy to single precision and x_i.x_i inside.
   dense: indptr == NULL, X is n x d row-major doubles. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rs;
static inline uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

int cd_dual(int64_t n, int64_t d, const int64_t *indptr, const int32_t *indices, const double *X, const int64_t *y01, double C, int64_t seed,
            int64_t maxit, double tmax, double *Wsnap, double *clock)
{
    double t0 = now();
    int64_t nnz = indptr ? indptr[n] : n * d;
    float *v = malloc(sizeof(float) * (size_t)nnz);
    int32_t *ix = indptr ? malloc(sizeof(int32_t) * (size_t)nnz) : NULL;
    int64_t *ip = malloc(sizeof(int64_t) * (size_t)(n + 1));
    double *xx = malloc(sizeof(double) * (size_t)n), *alpha = malloc(sizeof(double) * (size_t)(2 * n)), *w = calloc((size_t)d, sizeof(double));
    signed char *y = malloc((size_t)n);
    int64_t *perm = malloc(sizeof(int64_t) * (size_t)n);
    for (int64_t k = 0; k < nnz; k++) v[k] = (float)X[k];
    if (indptr) { memcpy(ix, indices, sizeof(int32_t) * (size_t)nnz); memcpy(ip, indptr, sizeof(int64_t) * (size_t)(n + 1)); }
    else for (int64_t i = 0; i <= n; i++) ip[i] = i * d;
    double a0 = fmin(0.001 * C, 1e-8);
    for (int64_t i = 0; i < n; i++) {
        y[i] = y01[i] ? 1 : -1; perm[i] = i;
        double s = 0.0;
        for (int64_t k = ip[i]; k < ip[i + 1]; k++) s += (double)v[k] * v[k];
        xx[i] = s; alpha[2 * i] = a0; alpha[2 * i + 1] = C - a0;
        double c = y[i] * a0;
        if (ix) for (int64_t k = ip[i]; k < ip[i + 1]; k++) w[ix[k]] += c * v[k];
        else { const float *r = v + ip[i]; for (int64_t j = 0; j < d; j++) w[j] += c * r[j]; }
    }
    rs = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(seed + 1) * 0xBF58476D1CE4E5B9ULL;
    double innereps = 1e-2, innereps_min = 1e-8, eta = 0.1;
    int64_t it;
    for (it = 0; it < maxit; it++) {
        for (int64_t i = n - 1; i > 0; i--) { int64_t j = (int64_t)(rnd() % (uint64_t)(i + 1)); int64_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        int64_t newton_iter = 0;
        for (int64_t s = 0; s < n; s++) {
            int64_t i = perm[s];
            double dot = 0.0;
            if (ix) for (int64_t k = ip[i]; k < ip[i + 1]; k++) dot += w[ix[k]] * v[k];
            else { const float *r = v + ip[i]; for (int64_t j = 0; j < d; j++) dot += w[j] * r[j]; }
            double a = xx[i], b = y[i] * dot;
            int64_t i1 = 2 * i, i2 = 2 * i + 1; int sign = 1;
            if (0.5 * a * (alpha[i2] - alpha[i1]) + b < 0) { i1 = 2 * i + 1; i2 = 2 * i; sign = -1; }
            double aold = alpha[i1], z = aold;
            if (C - z < 0.5 * C) z = 0.1 * z;
            double gp = a * (z - aold) + sign * b + log(z / (C - z));
            int inner = 0;
            while (inner <= 100) {
                if (fabs(gp) < innereps) break;
                double gpp = a + C / (C - z) / z, tz = z - gp / gpp;
                z = tz <= 0 ? z * eta : tz;
                gp = a * (z - aold) + sign * b + log(z / (C - z));
                newton_iter++; inner++;
            }
            if (inner > 0) {
                alpha[i1] = z; alpha[i2] = C - z;
                double c = sign * (z - aold) * y[i];
                if (ix) for (int64_t k = ip[i]; k < ip[i + 1]; k++) w[ix[k]] += c * v[k];
                else { float *r = v + ip[i]; for (int64_t j = 0; j < d; j++) w[j] += c * r[j]; }
            }
        }
        if (newton_iter <= n / 10) innereps = fmax(innereps_min, 0.1 * innereps);
        clock[it] = now() - t0;
        if (Wsnap) memcpy(Wsnap + it * d, w, sizeof(double) * (size_t)d);
        if (tmax > 0 && clock[it] > tmax) { it++; break; }
    }
    free(v); free(ix); free(ip); free(xx); free(alpha); free(w); free(y); free(perm);
    return (int)it;
}

/* Truncated Newton for the same primal (the algorithm of LIBLINEAR's primal solver for L2-regularized logistic regression: Lin, Weng and Keerthi 2008,
   with the preconditioned conjugate gradient of Hsia, Chiang and Lin 2018 and a line search instead of the trust region, as liblinear >= 2.40; written
   again here, rows in single precision, vectors in double). Per Newton step: CG on H s = -g with the diagonal preconditioner
   M = (1 - 0.01) I + 0.01 diag(H) (liblinear's), stopped when |r| <= 0.1 |g| (or 250 steps); then Armijo backtracking (0.01, halving) on F(w + t s),
   computed from z + t X s at O(n) per trial. H v = v + C X' (D (X v)), D = sigma(yz)(1 - sigma(yz)). */
static inline double rowdot(const float *v, const int32_t *ix, int64_t a, int64_t b, const double *w, int64_t d, int64_t i)
{
    double s = 0.0;
    if (ix) for (int64_t k = a; k < b; k++) s += w[ix[k]] * v[k];
    else { const float *r = v + i * d; for (int64_t j = 0; j < d; j++) s += w[j] * r[j]; }
    return s;
}
static inline void rowaxpy(const float *v, const int32_t *ix, int64_t a, int64_t b, double c, double *w, int64_t d, int64_t i)
{
    if (ix) for (int64_t k = a; k < b; k++) w[ix[k]] += c * v[k];
    else { const float *r = v + i * d; for (int64_t j = 0; j < d; j++) w[j] += c * r[j]; }
}

int newton_lr(int64_t n, int64_t d, const int64_t *indptr, const int32_t *indices, const double *X, const int64_t *y01, double C,
              int64_t maxit, double tmax, double *Wsnap, double *clock, double *cgsteps)
{
    double t0 = now();
    int64_t nnz = indptr ? indptr[n] : n * d;
    float *v = malloc(sizeof(float) * (size_t)nnz);
    int32_t *ix = indptr ? malloc(sizeof(int32_t) * (size_t)nnz) : NULL;
    int64_t *ip = malloc(sizeof(int64_t) * (size_t)(n + 1));
    double *y = malloc(sizeof(double) * (size_t)n), *z = calloc((size_t)n, sizeof(double)), *Dg = malloc(sizeof(double) * (size_t)n);
    double *xs = malloc(sizeof(double) * (size_t)n), *tmp = malloc(sizeof(double) * (size_t)n);
    double *w = calloc((size_t)d, sizeof(double)), *g = malloc(sizeof(double) * (size_t)d), *s = malloc(sizeof(double) * (size_t)d);
    double *r = malloc(sizeof(double) * (size_t)d), *p = malloc(sizeof(double) * (size_t)d), *q = malloc(sizeof(double) * (size_t)d);
    double *M = malloc(sizeof(double) * (size_t)d), *zz = malloc(sizeof(double) * (size_t)d);
    for (int64_t k = 0; k < nnz; k++) v[k] = (float)X[k];
    if (indptr) { memcpy(ix, indices, sizeof(int32_t) * (size_t)nnz); memcpy(ip, indptr, sizeof(int64_t) * (size_t)(n + 1)); }
    else for (int64_t i = 0; i <= n; i++) ip[i] = i * d;
    for (int64_t i = 0; i < n; i++) y[i] = y01[i] ? 1.0 : -1.0;
    int64_t it;
    double total_cg = 0;
    for (it = 0; it < maxit; it++) {
        /* gradient and D at w (z = X w is kept) */
        for (int64_t j = 0; j < d; j++) { g[j] = w[j]; M[j] = 0.0; }
        for (int64_t i = 0; i < n; i++) {
            double m = y[i] * z[i], sg = 1.0 / (1.0 + exp(-m));
            Dg[i] = C * sg * (1.0 - sg);
            rowaxpy(v, ix, ip[i], ip[i + 1], C * (sg - 1.0) * y[i], g, d, i);
            if (ix) for (int64_t k = ip[i]; k < ip[i + 1]; k++) M[ix[k]] += Dg[i] * (double)v[k] * v[k];
            else { const float *rr = v + i * d; for (int64_t j = 0; j < d; j++) M[j] += Dg[i] * (double)rr[j] * rr[j]; }
        }
        double gn = 0.0;
        for (int64_t j = 0; j < d; j++) { gn += g[j] * g[j]; M[j] = 0.99 + 0.01 * (1.0 + M[j]); }
        gn = sqrt(gn);
        /* preconditioned CG on H s = -g */
        double rz = 0.0;
        for (int64_t j = 0; j < d; j++) { s[j] = 0.0; r[j] = -g[j]; zz[j] = r[j] / M[j]; p[j] = zz[j]; rz += r[j] * zz[j]; }
        int cg = 0;
        while (cg < 250) {
            double rn = 0.0;
            for (int64_t j = 0; j < d; j++) rn += r[j] * r[j];
            if (sqrt(rn) <= 0.1 * gn) break;
            for (int64_t i = 0; i < n; i++) tmp[i] = Dg[i] * rowdot(v, ix, ip[i], ip[i + 1], p, d, i);
            for (int64_t j = 0; j < d; j++) q[j] = p[j];
            for (int64_t i = 0; i < n; i++) rowaxpy(v, ix, ip[i], ip[i + 1], tmp[i], q, d, i);
            double pq = 0.0;
            for (int64_t j = 0; j < d; j++) pq += p[j] * q[j];
            double al = rz / pq, rz2 = 0.0;
            for (int64_t j = 0; j < d; j++) { s[j] += al * p[j]; r[j] -= al * q[j]; zz[j] = r[j] / M[j]; rz2 += r[j] * zz[j]; }
            double be = rz2 / rz; rz = rz2;
            for (int64_t j = 0; j < d; j++) p[j] = zz[j] + be * p[j];
            cg++;
        }
        total_cg += cg;
        /* line search on F(w + t s): z + t X s */
        double f0 = 0.0, ws = 0.0, ss = 0.0, gs = 0.0, ww = 0.0;
        for (int64_t j = 0; j < d; j++) { ww += w[j] * w[j]; ws += w[j] * s[j]; ss += s[j] * s[j]; gs += g[j] * s[j]; }
        for (int64_t i = 0; i < n; i++) {
            xs[i] = rowdot(v, ix, ip[i], ip[i + 1], s, d, i);
            double m = y[i] * z[i];
            f0 += m > 0 ? log1p(exp(-m)) : -m + log1p(exp(m));
        }
        f0 = 0.5 * ww + C * f0;
        double t = 1.0;
        for (int ls = 0; ls < 30; ls++, t *= 0.5) {
            double f = 0.0;
            for (int64_t i = 0; i < n; i++) { double m = y[i] * (z[i] + t * xs[i]); f += m > 0 ? log1p(exp(-m)) : -m + log1p(exp(m)); }
            f = 0.5 * (ww + 2 * t * ws + t * t * ss) + C * f;
            if (f <= f0 + 0.01 * t * gs) break;
        }
        for (int64_t j = 0; j < d; j++) w[j] += t * s[j];
        for (int64_t i = 0; i < n; i++) z[i] += t * xs[i];
        clock[it] = now() - t0;
        if (cgsteps) cgsteps[it] = total_cg;
        if (Wsnap) memcpy(Wsnap + it * d, w, sizeof(double) * (size_t)d);
        if (tmax > 0 && clock[it] > tmax) { it++; break; }
    }
    free(v); free(ix); free(ip); free(y); free(z); free(Dg); free(xs); free(tmp); free(w); free(g); free(s); free(r); free(p); free(q); free(M); free(zz);
    return (int)it;
}
