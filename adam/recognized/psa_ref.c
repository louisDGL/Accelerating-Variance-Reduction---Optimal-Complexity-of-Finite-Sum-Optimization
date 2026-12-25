/* Loops of psa_ref.py (definition: RULES.md), written to be read, in double precision. Columns are already multiplied by D = sqrt(M). */
#include <math.h>
#include <stdint.h>
typedef double R;
/* q with q = p(v - s q) - e_lab (v: margins, s >= 0); q on input: start. Returns the curvature of the row: 2 p (1 - p) for two classes (K = 1: one row of W is kept, p = 1/(1 + exp(-2 margin))), tr(C^2)/tr(C) with C = diag(p) - p p' otherwise. */
static double solve(int64_t K, const R *v, double s, int lab, R *q) {
    if (K == 1) {
        double lo = -lab, hi = 1 - lab, x = fmin(fmax(q[0], -lab), 1 - lab), p = 0;
        for (int it = 0; it < 80; it++) {
            p = 1 / (1 + exp(-2 * (v[0] - s * x))); const double f = x - (p - lab); if (f > 0) hi = x; else lo = x;
            double y = x - f / (1 + s * 2 * p * (1 - p)); if (!(y > lo && y < hi)) y = 0.5 * (lo + hi);
            const double m = fabs(y - x); x = y; if (m < 1e-14) break;
        }
        q[0] = x; p = x + lab; return 2 * p * (1 - p);
    }
    R p[K], z[K], st[K], rr[K]; double old = 1e300, step = 1, e = 1;
    for (int64_t k = 0; k < K; k++) st[k] = 0;
    for (int it = 0; it < 100; it++) {                                  /* Newton with halved steps on log sum exp(v - s q) + s |q|^2 / 2 (+ s q_lab) */
        double mx = -1e300, sm = 0, q2 = 0;
        for (int64_t k = 0; k < K; k++) { rr[k] = q[k] - step * st[k]; z[k] = v[k] - s * rr[k]; if (z[k] > mx) mx = z[k]; q2 += rr[k] * rr[k]; }
        for (int64_t k = 0; k < K; k++) { p[k] = exp(z[k] - mx); sm += p[k]; }
        const double phi = mx + log(sm) - z[lab] + 0.5 * s * q2;
        if (e > 1e-12 && phi > old + 1e-13 * fabs(old) && step > 1e-6) { step *= 0.5; continue; }      /* no test once the step is at rounding level */
        old = phi; step = 1; double a = 0, b = 0; e = 0;
        for (int64_t k = 0; k < K; k++) { q[k] = rr[k]; p[k] /= sm; st[k] = q[k] - p[k]; }
        st[lab] += 1;
        for (int64_t k = 0; k < K; k++) { const double D = p[k] / (1 + s * p[k]); a += D * st[k]; b += D; }
        for (int64_t k = 0; k < K; k++) { st[k] = (st[k] + p[k] * s * a / b) / (1 + s * p[k]); e += st[k] * st[k]; }    /* 1 - s sum p D = sum D */
        if (e < 1e-28) break;
    }
    double q2 = 0, q3 = 0;
    for (int64_t k = 0; k < K; k++) { const double u = q[k] + (k == lab); q2 += u * u; q3 += u * u * u; }
    return fmax(q2 - 2 * q3 + q2 * q2, 0) / fmax(1 - q2, 1e-12);
}
/* cnt visits of the order from pos on, in blocks of B. P = I - a u u'; Xp: rows times P; x2: x . P x; eta: step; dens = n / N; fd: weight of J in the drift; T: visits so far; wa: smallest weight of the average.
   In and out: W, J, A (K x d), tab (n x K), L (n), sum[0]: sum over the blocks of |sum of the row steps|^2, sum[1]: of the sum of |row step|^2, sum[2]: of |r|^2 x2, sum[3]: of L */
void visits(int64_t n, int64_t d, int64_t K, const R *X, const R *Xp, const R *x2, const int32_t *y, double lam, const R *M, const R *u, double a, R *W, R *J, R *tab, R *A, R *L, const int64_t *order, const double *vis,
            double eta, double dens, double wa, double *T, int64_t pos, int64_t cnt, double fd, int64_t B, double beta, double *sum) {
    R sh[d], V[d], E[B * K], v[K], rn[K], G[K * d], H[K * d]; double Q = 0; int64_t last = -1;
    for (int64_t t = pos; t < pos + cnt; t += B) {
        const int64_t b = pos + cnt - t < B ? pos + cnt - t : B; const double g = eta * dens * b;
        /* drift and ridge: w = argmin_y lam/2 sum M_c y_c^2 + |y - (w - g P J)|^2 / (2 g) in the norm of P^-1. S = I + g lam M, V = S^-1 M u, Q = u . V */
        if (b != last) { Q = 0; last = b; for (int64_t c = 0; c < d; c++) { sh[c] = 1 / (1 + g * lam * M[c]); V[c] = u[c] * M[c] * sh[c]; Q += V[c] * u[c]; } }
        for (int64_t k = 0; k < K; k++) {
            R *w = W + k * d; const R *j = J + k * d; double uj = 0, h = 0;
            for (int64_t c = 0; c < d; c++) { uj += u[c] * j[c]; h += V[c] * (w[c] - g * fd * j[c]); }
            uj *= fd; h = (h + g * Q * a * uj) / (1 - g * lam * Q * a); const double q = g * a * (uj + lam * h);
            for (int64_t c = 0; c < d; c++) w[c] = (w[c] - g * fd * j[c] + q * u[c]) * sh[c];
        }
        /* the rows of the block, all at the same point */
        for (int64_t r = 0; r < b; r++) {
            const int64_t i = order[t + r]; const R *x = X + i * d; int again = 0; for (int64_t l = 0; l < r; l++) again |= order[t + l] == i;
            const double s = beta * eta / vis[i] * x2[i];
            for (int64_t k = 0; k < K; k++) { const R *w = W + k * d; double z = 0; for (int64_t c = 0; c < d; c++) z += w[c] * x[c]; v[k] = z + s * tab[i * K + k]; rn[k] = tab[i * K + k]; }
            if (!again) { L[i] = solve(K, v, s, y[i], rn) * x2[i]; for (int64_t k = 0; k < K; k++) sum[2] += rn[k] * rn[k] * x2[i]; sum[3] += L[i]; }
            for (int64_t k = 0; k < K; k++) E[r * K + k] = again ? 0 : rn[k] - tab[i * K + k];
        }
        for (int64_t c = 0; c < K * d; c++) G[c] = H[c] = 0;
        for (int64_t r = 0; r < b; r++) {
            const int64_t i = order[t + r]; const R *x = X + i * d, *xp = Xp + i * d; const double own = eta / vis[i];
            for (int64_t k = 0; k < K; k++) {
                const double e = E[r * K + k], f = own * e; tab[i * K + k] += e; sum[1] += f * f * x2[i];
                for (int64_t c = 0; c < d; c++) { G[k * d + c] += f * x[c]; H[k * d + c] += f * xp[c]; J[k * d + c] += e / n * x[c]; }
            }
        }
        double q = 0; for (int64_t r = 0; r < b; r++) { T[0] += 1; q = 1 - (1 - q) * (1 - fmax(3.0 / (T[0] + 3.0), wa)); }
        for (int64_t c = 0; c < K * d; c++) { sum[0] += G[c] * H[c]; W[c] -= H[c]; A[c] += q * (W[c] - A[c]); }
    }
}
