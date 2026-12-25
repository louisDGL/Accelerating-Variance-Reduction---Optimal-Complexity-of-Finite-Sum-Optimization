/* Loops of psa_clean.py: psa_ref.c with solvers that do not fail (K = 2: bisection when Newton does not halve the error; K > 2: `level` after 12 rounds), a curvature without cancellation, a weight of the average <= 1.
   Loops of psa_ref.py (definition: RULES.md), written to be read, in double precision. Columns are already multiplied by D = sqrt(M). */
#include <math.h>
#include <stdint.h>
typedef double R;
/* q with q = p(v - s q) - e_lab (v: margins, s >= 0); q on input: start. Returns the curvature of the row: 2 p (1 - p) for two classes (K = 1: one row of W is kept, p = 1/(1 + exp(-2 margin))), tr(C^2)/tr(C) with C = diag(p) - p p' otherwise. */
int64_t FIT = 0, SEQ = 0, EVERY = 1, GRP = 0; double TILT = 0, MEM = 0, CUT = 1;   /* MEM: the curvature kept for a row is at least MEM times the one of its visit before */
   /* own step fitted to the curvature (1: exponential, 2: rational) and decreasing inside a pass; rows of a block one after the other */
static double theta(double y) { return FIT == 0 ? 1 : FIT == 4 ? fmax(0.5, 1 - CUT / fmax(y, 1e-300)) : FIT == 2 ? (3 + y) / (6 + y) : y < 1e-4 ? 0.5 + y / 12 : 1 / (1 - exp(-y)) - 1 / y; }
int64_t NROW = 0, NHARD = 0, NLOST = 0, ROBUST = 1; double SMAX = 0;      /* rows solved; more than 12 rounds; not solved after 100; 1: use `level` for these */
/* w with w + log w = y */
static double omega(double y) {
    if (y < -40) return exp(y);
    double w = y > 1.5 ? y - log(y) : y > -2 ? log1p(exp(y)) * (y > 0 ? 0.75 : 0.85) + 1e-3 : exp(y) * (1 - exp(y) * 0.8);
    for (int it = 0; it < 8; it++) { const double r = y - w - log(w), a = 1 + w, s = r / a; w *= 1 + s * (1 + s * 0.5 / a); if (fabs(s) < 1e-9) break; if (!(w > 0)) w = 1e-3; }
    return w;
}
/* The same equation by its one unknown l = log sum exp of the new margins: p_k = omega(c_k - l + log s) / s with c = v + s e_lab, and sum p = 1. The sum is convex and decreasing in l, so Newton
   from l = max c - s (sum >= 1) goes up to the solution without any test. */
static void level(int64_t K, const R *v, double s, int lab, R *q) {
    double top = -1e300, ls = log(s); for (int64_t k = 0; k < K; k++) { const double c = v[k] + (k == lab ? s : 0); if (c > top) top = c; }
    double l = -s, S = 0;                                           /* l - max c */
    for (int it = 0; it < 200; it++) {
        double g = 0; S = 0;
        for (int64_t k = 0; k < K; k++) { const double w = omega((v[k] - top) + (k == lab ? s : 0) - l + ls); q[k] = w / s; S += q[k]; g += w / (1 + w) / s; }
        const double e = (S - 1) / g; l += e; if (fabs(e) <= 4e-16 * (fabs(l) + 1) || S - 1 <= 1e-15) break;
    }
    for (int64_t k = 0; k < K; k++) q[k] = q[k] / S - (k == lab);
}
static double solve(int64_t K, const R *v, double s, int lab, R *q) {
    if (K == 1) {
        double lo = -lab, hi = 1 - lab, x = fmin(fmax(q[0], -lab), 1 - lab), p = 0, was = 1e300, last = 1;
        for (int it = 0; it < 80; it++) {
            p = 1 / (1 + exp(-2 * (v[0] - s * x))); const double f = x - (p - lab); if (f > 0) hi = x; else lo = x;
            double y = x - f / (1 + s * 2 * p * (1 - p)); if (!(y > lo && y < hi) || (ROBUST && fabs(f) > 0.5 * was)) y = 0.5 * (lo + hi);      /* bisection when Newton leaves the bracket or does not halve the error */
            was = fabs(f);
            last = fabs(y - x); x = y; if (last < 1e-14) break;
        }
        NROW++; if (last > 1e-8) NLOST++; if (s > SMAX) SMAX = s;
        q[0] = x; p = x + lab; return 2 * p * (1 - p);
    }
    R p[K], z[K], st[K], rr[K]; double old = 1e300, step = 1, e = 1; int rounds = 0; NROW++; if (s > SMAX) SMAX = s;
    for (int64_t k = 0; k < K; k++) st[k] = 0;
    for (int it = 0; it < (ROBUST ? 12 : 100); it++) { rounds = it;                                  /* Newton with halved steps on log sum exp(v - s q) + s |q|^2 / 2 (+ s q_lab) */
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
    if (rounds >= 12 || !(e < 1e-28)) NHARD++; if (!(e < 1e-28)) { NLOST++; if (ROBUST) level(K, v, s, lab, q); }
    int64_t m = 0; double rest = 0, o2 = 0, t1 = 0, t2 = 0;             /* m: likeliest class; 1 - p_m as the sum of the others: no cancellation when p_m is near 1 */
    for (int64_t k = 0; k < K; k++) { p[k] = fmax(q[k] + (k == lab), 0); if (p[k] > p[m]) m = k; }
    for (int64_t k = 0; k < K; k++) if (k != m) { rest += p[k]; o2 += p[k] * p[k]; }
    for (int64_t k = 0; k < K; k++) { const double u = k == m ? rest : 1 - p[k], w = k == m ? o2 : p[m] * p[m] + o2 - p[k] * p[k]; t1 += p[k] * u; t2 += p[k] * p[k] * (u * u + w); }
    return t1 > 0 ? t2 / t1 : 0;
}
/* cnt visits of the order from pos on, in blocks of B. P = I - a u u'; Xp: rows times P; x2: x . P x; eta: step; dens = n / N; fd: weight of J in the drift; T: visits so far; wa: smallest weight of the average.
   In and out: W, J, A (K x d), tab (n x K), L (n), sum[0]: sum over the blocks of |sum of the row steps|^2, sum[1]: of the sum of |row step|^2, sum[2]: of |r|^2 x2, sum[3]: of L */
void visits(int64_t n, int64_t d, int64_t K, const R *X, const R *Xp, const R *x2, const int32_t *y, double lam, const R *M, const R *u, double a, R *W, R *J, R *tab, R *A, R *L, const int64_t *order, const double *vis,
            double eta, double dens, double wa, double *T, int64_t pos, int64_t cnt, double fd, int64_t B, double beta, double *sum) {
    R sh[d], V[d], E[B * K], v[K], rn[K], G[K * d], H[K * d]; double Q = 0, th[B], q = 0; int64_t last = -1, blk = 0;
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
        /* the rows of the block, by groups of GRP at the same point (GRP = 0: the whole block) */
        const int64_t gs = GRP > 0 ? GRP : B;
        for (int64_t g0 = 0; g0 < b; g0 += gs) {
            const int64_t g1 = g0 + gs < b ? g0 + gs : b;
            for (int64_t r = g0; r < g1; r++) {
                const int64_t i = order[t + r]; const R *x = X + i * d; int again = 0; for (int64_t l = g0; l < r; l++) again |= order[t + l] == i;
                th[r] = fd == 1.0 ? theta(eta * L[i] / vis[i]) : 1; const double s = beta * th[r] * eta / vis[i] * x2[i];
                for (int64_t k = 0; k < K; k++) { const R *w = W + k * d; double z = 0; for (int64_t c = 0; c < d; c++) z += w[c] * x[c]; v[k] = z + s * tab[i * K + k]; rn[k] = tab[i * K + k]; }
                if (!again) { L[i] = fmax(solve(K, v, s, y[i], rn) * x2[i], MEM * L[i]); for (int64_t k = 0; k < K; k++) sum[2] += rn[k] * rn[k] * x2[i]; sum[3] += L[i]; }
                for (int64_t k = 0; k < K; k++) E[r * K + k] = again ? 0 : rn[k] - tab[i * K + k];
            }
            for (int64_t c = 0; c < K * d; c++) G[c] = H[c] = 0;
            for (int64_t r = g0; r < g1; r++) {
                const int64_t i = order[t + r]; const R *x = X + i * d, *xp = Xp + i * d; const double own = th[r] * eta / vis[i];
                for (int64_t k = 0; k < K; k++) {
                    const double e = E[r * K + k], f = own * e; tab[i * K + k] += e; sum[1] += f * f * x2[i];
                    for (int64_t c = 0; c < d; c++) { G[k * d + c] += f * x[c]; H[k * d + c] += f * xp[c]; J[k * d + c] += e / n * x[c]; }
                }
            }
            for (int64_t c = 0; c < K * d; c++) { sum[0] += G[c] * H[c]; W[c] -= H[c]; }
        }
        for (int64_t r = 0; r < b; r++) { T[0] += 1; q = 1 - (1 - q) * (1 - fmin(1, fmax(3.0 / (T[0] + 3.0), wa))); }
        if (++blk % EVERY == 0 || t + B >= pos + cnt) { for (int64_t c = 0; c < K * d; c++) A[c] += q * (W[c] - A[c]); q = 0; }        /* the average, once every EVERY blocks and at the end of a chunk */
    }
}

/* FIRST PASS (option first = 1). A visit of row x with the scores v = W x of the iterate and a = A x of the running average, s = beta eta |x|^2:
     R  = p(a - s R) - e            implicit residual at the average (the same solver)
     r  = R + (I + s C)^-1 C (v - a)   its first-order prolongation to the iterate, C = diag(p) - p p' at the point reached, p = R + e; kept in the range of the residuals (r + e a probability vector)
     f  = p(a) - e - R              what the damping took, at most TH |R|
   W <- W - eta r x' P; table entry r; the drift gives back the running mean G of f x' (weights of the average). One average A, weights s^2, updated after every group. */
double TH = 0.25; int64_t GIVEB = 1;
static double prolong(int64_t K, const R *v, const R *a, double s, int lab, R *r, R *f) {
    for (int64_t k = 0; k < K; k++) r[k] = 0;
    const double h = solve(K, a, s, lab, r);
    if (K == 1) {
        const double R0 = r[0]; f[0] = 1 / (1 + exp(-2 * a[0])) - lab - R0; if (fabs(f[0]) > TH * fabs(R0)) f[0] = copysign(TH * R0, f[0]);
        r[0] = fmin(fmax(R0 + h * (v[0] - a[0]) / (1 + s * h), -lab), 1 - lab); return h;
    }
    double mx = -1e300, sm = 0, m = 0, A = 0, B = 0, own = 0, g2 = 0, t = 1; R p[K], q[K], pa[K], dl[K];
    for (int64_t k = 0; k < K; k++) if (a[k] > mx) mx = a[k];
    for (int64_t k = 0; k < K; k++) { pa[k] = exp(a[k] - mx); sm += pa[k]; p[k] = fmax(r[k] + (k == lab), 0); m += p[k] * (v[k] - a[k]); }
    for (int64_t k = 0; k < K; k++) { q[k] = p[k] * (v[k] - a[k] - m); const double D = p[k] / (1 + s * p[k]); A += D * q[k]; B += D; }
    for (int64_t k = 0; k < K; k++) { dl[k] = (q[k] + s * p[k] * A / B) / (1 + s * p[k]); if (dl[k] < 0 && p[k] + t * dl[k] < 0) t = p[k] / -dl[k]; }
    for (int64_t k = 0; k < K; k++) { f[k] = pa[k] / sm - (k == lab) - r[k]; own += r[k] * r[k]; g2 += f[k] * f[k]; r[k] += t * dl[k]; }
    if (g2 > TH * TH * own) { const double c = TH * sqrt(own / g2); for (int64_t k = 0; k < K; k++) f[k] *= c; }
    return h;
}
void first(int64_t n, int64_t d, int64_t K, const R *X, const R *Xp, const R *x2, const int32_t *y, double lam, const R *M, const R *u, double a, R *W, R *J, R *tab, R *A, R *Gm, R *L,
           const int64_t *order, double eta, double *T, int64_t pos, int64_t cnt, int64_t B, double beta, double *sum) {
    R sh[d], V[d], E[B * K], F[B * K], v[K], c[K], G[K * d], H[K * d]; const int64_t Kd = K * d;
    for (int64_t t = pos; t < pos + cnt; t += B) {
        const int64_t b = pos + cnt - t < B ? pos + cnt - t : B; const double g = eta * b; double Q = 0, w = 0;
        for (int64_t j = 0; j < d; j++) { sh[j] = 1 / (1 + g * lam * M[j]); V[j] = u[j] * M[j] * sh[j]; Q += V[j] * u[j]; }
        for (int64_t k = 0; k < K; k++) {                    /* drift along G + ridge, as in the later passes along J + ridge */
            R *W_ = W + k * d; const R *j = Gm + k * d; double uj = 0, h = 0; for (int64_t l = 0; l < d; l++) { uj += u[l] * j[l]; h += V[l] * (W_[l] - g * j[l]); }
            h = (h + g * Q * a * uj) / (1 - g * lam * Q * a); const double q = g * a * (uj + lam * h); for (int64_t l = 0; l < d; l++) W_[l] = (W_[l] - g * j[l] + q * u[l]) * sh[l];
        }
        for (int64_t r = 0; r < b; r++) {
            const int64_t i = order[t + r]; const R *x = X + i * d; const double s = beta * eta * x2[i];
            for (int64_t k = 0; k < K; k++) { double z = 0, q = 0; const R *w_ = W + k * d, *a_ = A + k * d; for (int64_t j = 0; j < d; j++) { z += w_[j] * x[j]; q += a_[j] * x[j]; } v[k] = z; c[k] = q; }
            L[i] = prolong(K, v, c, s, y[i], E + r * K, F + r * K) * x2[i]; sum[3] += L[i]; for (int64_t k = 0; k < K; k++) { sum[2] += E[r * K + k] * E[r * K + k] * x2[i]; tab[i * K + k] = E[r * K + k]; }
        }
        for (int64_t r = 0; r < b; r++) w = 1 - (1 - w) * (1 - 3 / (T[0] + r + 4));      /* weight of the group in the averages: 3 / (t + 3) for visit t */
        for (int64_t j = 0; j < Kd; j++) { G[j] = H[j] = 0; Gm[j] *= 1 - w; }
        for (int64_t r = 0; r < b; r++) { const int64_t i = order[t + r]; const R *x = X + i * d, *xp = Xp + i * d;
            for (int64_t k = 0; k < K; k++) { const double f = eta * E[r * K + k], e = E[r * K + k] / n, z = GIVEB ? w * F[r * K + k] / b : 0; sum[1] += f * f * x2[i];
                for (int64_t j = 0; j < d; j++) { G[k * d + j] += f * x[j]; H[k * d + j] += f * xp[j]; J[k * d + j] += e * x[j]; Gm[k * d + j] += z * x[j]; } } }
        for (int64_t j = 0; j < Kd; j++) { sum[0] += G[j] * H[j]; W[j] -= H[j]; A[j] += w * (W[j] - A[j]); }
        T[0] += b;
    }
}
