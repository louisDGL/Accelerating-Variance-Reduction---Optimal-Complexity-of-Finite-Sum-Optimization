/* Laplace propagation (Smola, Vishwanathan, Eskin, NIPS 2003, Algorithm 2), the same method, arguments, random numbers, checkpoints and count of multiplications as gritl.c (a PUBLISHED RIVAL, not
   a form of our method), for MANY unknowns (D = (K - 1) d of some thousands). Written on 1 January 2027 (agent lpstore) so that this rival can be stored on the tasks where the study did not run it
   (sizes.LAPLACE = 300 unknowns); gritl.c, grit.py and sizes.py are untouched. ONE change of program, none of method: the K - 1 rank-one corrections of the covariance P at the end of a visit are
   made in one sweep over P (rows four at a time, columns in pieces that stay in the first cache) instead of K - 1 sweeps; every element of P receives the same operations in the same order as in
   gritl.c, so the iterates are meant to be equal to gritl.c's bit for bit (checked by `harness/ideas/lpstore_run.py check`). Entry: gritl (the name grit.py calls), so that
   grit.py runs this file when grit.FILES["laplace"] is set to ("gritl_big.c",) in the calling process (harness/ideas/lpstore_run.py). Description of the method: gritl.c. */
#define _GNU_SOURCE
#include <math.h>
#include <string.h>
#define SECOND_FORM
#include "grit.h"
typedef int64_t i64;
/* A X = B, k x k and k x m, partial pivoting, in place; not 0: singular */
static int lu(const i64 k, double *A, double *B, const i64 m) {
    for (i64 c = 0; c < k; c++) {
        i64 q = c; for (i64 r = c + 1; r < k; r++) if (fabs(A[r * k + c]) > fabs(A[q * k + c])) q = r;
        if (!(fabs(A[q * k + c]) > 1e-300)) return 1;
        if (q != c) { for (i64 j = 0; j < k; j++) { const double t = A[c * k + j]; A[c * k + j] = A[q * k + j]; A[q * k + j] = t; } for (i64 j = 0; j < m; j++) { const double t = B[c * m + j]; B[c * m + j] = B[q * m + j]; B[q * m + j] = t; } }
        for (i64 r = c + 1; r < k; r++) { const double f = A[r * k + c] / A[c * k + c]; for (i64 j = c; j < k; j++) A[r * k + j] -= f * A[c * k + j]; for (i64 j = 0; j < m; j++) B[r * m + j] -= f * B[c * m + j]; }
    }
    for (i64 c = k - 1; c >= 0; c--) for (i64 j = 0; j < m; j++) { double t = B[c * m + j]; for (i64 l = c + 1; l < k; l++) t -= A[c * k + l] * B[l * m + j]; B[c * m + j] = t / A[c * k + c]; }
    return 0;
}
/* p = softmax(u, 0), its first k numbers; gives the loss of class y */
static double soft(const i64 k, const double *u, const i64 y, double *p) {
    double m = 0, s; for (i64 a = 0; a < k; a++) m = fmax(m, u[a]);
    s = exp(-m); for (i64 a = 0; a < k; a++) { p[a] = exp(u[a] - m); s += p[a]; }
    for (i64 a = 0; a < k; a++) p[a] /= s;
    return m + log(s) - (y < k ? u[y] : 0);
}
/* R_j -= sum over a < k (in this order) of W[a D + j] V_a, for every row j of P: rows four at a time, columns in pieces of CH numbers */
#define CH 256
static void fused(double *restrict P, const double *restrict W, const double *restrict V, const i64 D, const i64 k) {
    i64 j = 0;
    for (; j + 4 <= D; j += 4) {
        double *restrict R0 = P + j * D, *restrict R1 = R0 + D, *restrict R2 = R1 + D, *restrict R3 = R2 + D;
        for (i64 c0 = 0; c0 < D; c0 += CH) {
            const i64 c1 = c0 + CH < D ? c0 + CH : D;
            for (i64 a = 0; a < k; a++) {
                const double *restrict v = V + a * D; const double t0 = W[a * D + j], t1 = W[a * D + j + 1], t2 = W[a * D + j + 2], t3 = W[a * D + j + 3];
#pragma omp simd
                for (i64 c = c0; c < c1; c++) { const double e = v[c]; R0[c] -= t0 * e; R1[c] -= t1 * e; R2[c] -= t2 * e; R3[c] -= t3 * e; }
            }
        }
    }
    for (; j < D; j++) { double *restrict R = P + j * D; for (i64 a = 0; a < k; a++) { const double t = W[a * D + j], *restrict v = V + a * D; for (i64 c = 0; c < D; c++) R[c] -= t * v[c]; } }
}
typedef struct { i64 d, k, D; double *P, *U, *V, *W, *M; double steps, bad; } lap_t;
/* one visit of the row x with label y; zi, qi: its scores and probabilities at the visit before (old) and, afterwards, at this one */
static void visit(lap_t *s, const double *x, const i64 y, const int old, double *zi, double *qi) {
    const i64 d = s->d, k = s->k, D = s->D; double *restrict P = s->P, *restrict U = s->U, *restrict V = s->V, *restrict W = s->W;
    double *G = s->M, *C = G + k * k, *T = C + k * k, *H = T + k * k, *A = H + k * k, *B = A + k * k, *z = B + k * k, *u = z + k, *p = u + k, *g = p + k, *r = g + k, *zo = r + k, *st = zo + k, *rr = st + k, *b = rr + k;
    for (i64 a = 0; a < k; a++) {                                                           /* V_a = P (e_a (x) x), z = U x, G_ac = (e_a (x) x)'P (e_c (x) x) */
        double *restrict v = V + a * D; memset(v, 0, 8 * (size_t)D); double t = 0;
        for (i64 j = 0; j < d; j++) { const double f = x[j], *restrict R = P + (a * d + j) * D; if (f != 0) for (i64 c = 0; c < D; c++) v[c] += f * R[c]; t += U[a * d + j] * f; }
        z[a] = t; for (i64 c = 0; c <= a; c++) { double e = 0; for (i64 j = 0; j < d; j++) e += v[c * d + j] * x[j]; G[a * k + c] = G[c * k + a] = e; }
    }
    for (i64 a = 0; a < k; a++) { g[a] = 0; for (i64 c = 0; c < k; c++) { C[a * k + c] = old ? (a == c) * qi[a] - qi[a] * qi[c] : 0; T[a * k + c] = a == c; } }
    if (old) {                                                                             /* the factor of the row taken out: T = (I - C G)^-1, g = its slope at z */
        for (i64 a = 0; a < k; a++) { double t = qi[a] - (a == y); for (i64 c = 0; c < k; c++) t += C[a * k + c] * (z[c] - zi[c]); g[a] = t; for (i64 c = 0; c < k; c++) { double f = 0; for (i64 e = 0; e < k; e++) f += C[a * k + e] * G[e * k + c]; A[a * k + c] = (a == c) - f; } }
        if (lu(k, A, T, k)) { s->bad++; return; }
    }
    for (i64 a = 0; a < k; a++) { double t = z[a]; for (i64 c = 0; c < k; c++) { double f = 0; for (i64 e = 0; e < k; e++) f += G[a * k + e] * T[e * k + c]; H[a * k + c] = f; t += f * g[c]; } zo[a] = t; }
    double was = 1e300, f = 1; for (i64 a = 0; a < k; a++) { r[a] = 1.0 / (k + 1) - (a == y); st[a] = 0; }      /* r = softmax(zo - H r) - e_y: Newton's method with halved steps on r'H r / 2 + loss(zo - H r) */
    for (int it = 0; it < 80; it++) {
        double e = 0; for (i64 a = 0; a < k; a++) rr[a] = r[a] + f * st[a];
        for (i64 a = 0; a < k; a++) { double t = 0; for (i64 c = 0; c < k; c++) t += H[a * k + c] * rr[c]; u[a] = zo[a] - t; e += rr[a] * t; }
        const double v = soft(k, u, y, p) + 0.5 * e; s->steps++; if (v > was + 1e-12 * (1 + fabs(was)) && f > 1e-7) { f *= 0.5; continue; }
        was = v; f = 1; e = 0; for (i64 a = 0; a < k; a++) { r[a] = rr[a]; b[a] = p[a] - (a == y) - r[a]; e += b[a] * b[a]; }
        if (e < 1e-28) break;
        for (i64 c = 0; c < k; c++) { double m = 0; for (i64 a = 0; a < k; a++) m += p[a] * H[a * k + c]; for (i64 a = 0; a < k; a++) A[a * k + c] = p[a] * (H[a * k + c] - m) + (a == c); }
        if (lu(k, A, b, 1)) break;
        memcpy(st, b, 8 * (size_t)k);
    }
    for (i64 a = 0; a < k; a++) g[a] -= p[a] - (a == y);                                    /* the corrections of U and P */
    for (i64 a = 0; a < k; a++) { double t = 0; for (i64 c = 0; c < k; c++) t += T[a * k + c] * g[c]; const double *restrict v = V + a * D; for (i64 c = 0; c < D; c++) U[c] += t * v[c]; }
    for (i64 a = 0; a < k; a++) for (i64 c = 0; c < k; c++) B[a * k + c] = (a == c) * p[a] - p[a] * p[c] - C[a * k + c];
    for (i64 a = 0; a < k; a++) for (i64 c = 0; c < k; c++) { double t = a == c; for (i64 e = 0; e < k; e++) t += B[a * k + e] * G[e * k + c]; A[a * k + c] = t; }
    if (lu(k, A, B, k)) { s->bad++; return; }
    memset(W, 0, 8 * (size_t)(D * k));
    for (i64 a = 0; a < k; a++) for (i64 c = 0; c < k; c++) { const double t = 0.5 * (B[a * k + c] + B[c * k + a]), *restrict v = V + c * D; double *restrict w = W + a * D; for (i64 j = 0; j < D; j++) w[j] += t * v[j]; }
    fused(P, W, V, D, k);                                                                  /* P -= sum_a W_a V_a', in one sweep: the same order of operations on each element as gritl.c */
    memcpy(zi, u, 8 * (size_t)k); memcpy(qi, p, 8 * (size_t)k);
}
i64 gritl(args_t *o) {
    rec_t rec = {.t0 = now(), .csr = _mm_getcsr()}; const i64 n = o->n, d = o->d, K = o->K, k = K - 1, D = k * d; lap_t s = {.d = d, .k = k, .D = D};
    const size_t doubles = D * D + D + 2 * D * k + 6 * k * k + 9 * k + 2 * n * k, bytes = 8 * doubles + 5 * (size_t)n; double *pool = memory(bytes + 64), *Z, *Q; if (o->n < 1 || k < 1) { free(pool); return -1; }
    s.P = pool; s.U = s.P + D * D; s.V = s.U + D; s.W = s.V + D * k; s.M = s.W + D * k; Z = s.M + 6 * k * k + 9 * k; Q = Z + n * k; int32_t *idx = (int32_t *)(Q + n * k); char *seen = (char *)(idx + n);
    memset(s.P, 0, 8 * (size_t)(D * D + D)); memset(seen, 0, n); for (i64 i = 0; i < n; i++) idx[i] = (int32_t)i;
    for (i64 a = 0; a < k; a++) for (i64 b = 0; b < k; b++) for (i64 j = 0; j < d; j++) s.P[(a * d + j) * D + b * d + j] = ((a == b) + 1.0) / (n * o->lam);      /* the inverse of n lam (delta - 1 / K) */
    uint64_t rs = o->seed * 0x9E3779B97F4A7C15ull + 1234567; i64 drawn = 0, i = 0;
    for (i64 t = 0; !rec.stop;) {
        if (i == drawn && drawn < n) drawn = draw(&rs, idx, drawn, drawn + 64 < n ? drawn + 64 : n, n);
        const i64 row = idx[i]; visit(&s, o->X + row * d, o->y[row], seen[i], Z + i * k, Q + i * k); seen[i] = 1; t++; if (++i == n) i = 0;
        if (due(o, &rec, t)) {
            if (o->snap) for (i64 j = 0; j < d; j++) { double m = 0; for (i64 a = 0; a < k; a++) m += s.U[a * d + j]; m /= K; for (i64 a = 0; a < k; a++) o->snap[a * d + j] = s.U[a * d + j] - m; o->snap[k * d + j] = -m; }
            told(o, &rec, t, (double)t * ((1.0 + k) * D * D + (double)(k * k + k + 2) * D + (k * k / 2.0) * d + 6.0 * k * k * k) + s.steps * (30.0 * k + k * k * (k / 3.0 + 3)));      /* multiplications: P x and the correction of P, the vectors, the small systems */
        }
    }
    { const double u[] = {s.steps, s.bad, (double)bytes}; memcpy(o->info, u, sizeof u); }
    free(pool); return o->done;
}

i64 gritl_big_args(void) { return sizeof(args_t); }      /* checked by grit.py against its own description of the arguments (its name: the file's) */
