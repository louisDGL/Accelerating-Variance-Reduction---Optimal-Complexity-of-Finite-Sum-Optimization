"""openramp_rv: where the problem is small ((K - 1) d <= `unknowns`, full rows), Laplace propagation row by row with Ramp's growing ridge in the first pass; elsewhere ramp_v2.

The small form (a copy of the row form of the study's round 17, r17_rivals rvr.c, mode 1, e1 = e2 = 0, "nwt"): one quadratic model per row (slope and curvature of the row's loss at
the score of its last visit); P = (ridge + sum_i C_i (x) x_i x_i')^-1, kept exactly by rank-K updates; W = minimizer of all the models + ridge. A visit of row i takes its model out, moves
W to the minimizer of (the other models) + (the row's own loss, exactly: one implicit equation in its K scores), and stores a new model there: one product of the row with the weights, then
one product P x (no weights) and scalar (K x K) arithmetic. During the first pass the ridge is m lam after m rows (renewed each time m has grown by 25 %; with the sum of the row losses,
the weights are then the minimizer for the rows read so far), n lam afterwards. Later passes: the same order of rows.
Laplace propagation (Smola, Vishwanathan and Eskin 2003, one row per factor, prior = the ridge of the problem) is the same visit with the ridge n lam from the start (knob `mode` = 0 here).
The only difference with it is the ridge of the first pass (the study's report, appendix of the published methods: "What was not found").
Cost: (K d)^2 numbers changed per visit, as Laplace propagation; the large form costs what ramp_v2 costs.
Reads: prob.rows charges one read per row, which pays for the one product z = W x of the visit (the C code then uses the plain copy; it forms no other product of a row with weights,
only P x, where P is no weight vector). Memory: P ((K d)^2 numbers, K = 1 for two classes), and per row its last score, error and curvature; no row is kept."""
import ctypes as C
import importlib.util
import os
import pathlib
import shutil
import subprocess
import tempfile
import numpy as np
import scipy.linalg as sl


def _load(name):
    p = pathlib.Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_openramp_{name}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V2 = _load("ramp_v2")

KNOBS = dict(V2.KNOBS, unknowns=300,   # the small form up to (K - 1) d unknowns (full rows); 0: never (ramp_v2)
             mode=1,                   # ridge of the first pass: 1 = m lam after m rows; 0 = n lam from the start (Laplace propagation itself)
             q=1.25, m0=16,            # the first-pass ridge is renewed when m has grown by this factor, the first time after m0 rows
             floor=0)                  # > 0: the first-pass ridge is never below floor * D * lam (D unknowns): a prior worth at least floor * D rows; 0: off

SRC = r"""
#include <math.h>
#include <stdint.h>
typedef double R;
static double root(double z, double s, int lab, double r) {
    double lo = -lab, hi = 1 - lab, x = fmin(fmax(r, lo), hi), was = 1e300;
    for (int it = 0; it < 80; it++) { const double p = 1 / (1 + exp(-2 * (z - s * x))), f = x - (p - lab); if (f > 0) hi = x; else lo = x;
        double y = x - f / (1 + s * 2 * p * (1 - p)); if (!(y > lo && y < hi) || fabs(f) > 0.5 * was) y = 0.5 * (lo + hi); was = fabs(f); const double l = fabs(y - x); x = y; if (l < 1e-14) break; }
    return x;
}
/* K = 2. X: the cnt rows of this chunk, in order; ids: their numbers (for the tables and labels) */
void rows2(int64_t d, const R *X, const int32_t *y, const int64_t *ids, int64_t cnt, R *w, R *P, R *Z, R *Rs, R *H) {
    R v[d];
    for (int64_t t = 0; t < cnt; t++) {
        const int64_t i = ids[t]; const R *x = X + t * d; double s = 0, z = 0;
        for (int64_t a = 0; a < d; a++) v[a] = 0;
        for (int64_t b = 0; b < d; b++) { const double f = x[b]; if (f == 0) continue; const R *p = P + b * d; for (int64_t a = 0; a < d; a++) v[a] += f * p[a]; }
        for (int64_t a = 0; a < d; a++) { s += v[a] * x[a]; z += w[a] * x[a]; }
        const double h = H[i], rho = Rs[i] + h * (z - Z[i]), q = fmax(1 - h * s, 1e-9), so = s / q, zo = z + so * rho, r = root(zo, so, y[i], h > 0 ? Rs[i] : 0.5 - y[i]), zn = zo - so * r, p = r + y[i], hn = 2 * p * (1 - p);
        const double c = (hn - h) / (1 + (hn - h) * s), g = (rho - r) / q;
        for (int64_t a = 0; a < d; a++) w[a] += g * v[a];
        for (int64_t b = 0; b < d; b++) { const double f = c * v[b]; R *p_ = P + b * d; for (int64_t a = 0; a < d; a++) p_[a] -= f * v[a]; }
        Z[i] = zn; Rs[i] = r; H[i] = hn;
    }
}
static int lu(int64_t K, R *A, R *B, int64_t m) {
    for (int64_t c = 0; c < K; c++) { int64_t q = c; for (int64_t r = c + 1; r < K; r++) if (fabs(A[r * K + c]) > fabs(A[q * K + c])) q = r; if (fabs(A[q * K + c]) < 1e-300) return 1;
        if (q != c) { for (int64_t j = 0; j < K; j++) { const R t = A[c * K + j]; A[c * K + j] = A[q * K + j]; A[q * K + j] = t; } for (int64_t j = 0; j < m; j++) { const R t = B[c * m + j]; B[c * m + j] = B[q * m + j]; B[q * m + j] = t; } }
        for (int64_t r = c + 1; r < K; r++) { const double f = A[r * K + c] / A[c * K + c]; if (f != 0) { for (int64_t j = c; j < K; j++) A[r * K + j] -= f * A[c * K + j]; for (int64_t j = 0; j < m; j++) B[r * m + j] -= f * B[c * m + j]; } } }
    for (int64_t c = K - 1; c >= 0; c--) for (int64_t j = 0; j < m; j++) { double t = B[c * m + j]; for (int64_t l = c + 1; l < K; l++) t -= A[c * K + l] * B[l * m + j]; B[c * m + j] = t / A[c * K + c]; }
    return 0;
}
static double soft(int64_t K, const R *z, int lab, R *p) { double m = -1e300, s = 0; for (int64_t k = 0; k < K; k++) if (z[k] > m) m = z[k]; for (int64_t k = 0; k < K; k++) { p[k] = exp(z[k] - m); s += p[k]; } for (int64_t k = 0; k < K; k++) p[k] /= s; return m + log(s) - z[lab]; }
static void rootK(int64_t K, const R *z, const R *G, int lab, R *r, R *p) {
    R u[K], M[K * K], b[K], st[K], Gr[K], rr[K]; for (int64_t k = 0; k < K; k++) r[k] = 1.0 / K - (k == lab); double old = 1e300, a = 1; for (int64_t k = 0; k < K; k++) st[k] = 0;
    for (int it = 0; it < 60; it++) {
        double q = 0; for (int64_t k = 0; k < K; k++) rr[k] = r[k] + a * st[k]; for (int64_t k = 0; k < K; k++) { double t = 0; for (int64_t l = 0; l < K; l++) t += G[k * K + l] * rr[l]; Gr[k] = t; u[k] = z[k] - t; q += rr[k] * t; }
        const double f = soft(K, u, lab, p) + 0.5 * q; if (f > old + 1e-12 * (1 + fabs(old)) && a > 1e-7) { a *= 0.5; continue; }
        old = f; a = 1; double e = 0, m = 0; for (int64_t k = 0; k < K; k++) { r[k] = rr[k]; b[k] = p[k] - (k == lab) - r[k]; e += b[k] * b[k]; } if (e < 1e-26) break;
        for (int64_t l = 0; l < K; l++) { m = 0; for (int64_t k = 0; k < K; k++) m += p[k] * G[k * K + l]; for (int64_t k = 0; k < K; k++) M[k * K + l] = p[k] * (G[k * K + l] - m) + (k == l); }
        if (lu(K, M, b, 1)) break; for (int64_t k = 0; k < K; k++) st[k] = b[k];
    }
    for (int64_t k = 0; k < K; k++) r[k] = p[k] - (k == lab);
}
void rowsK(int64_t d, int64_t K, const R *X, const int32_t *y, const int64_t *ids, int64_t cnt, R *W, R *P, R *Z, R *Q) {
    const int64_t D = K * d; R V[D * K], U[D * K], G[K * K], M[K * K], T[K * K], Go[K * K], z[K], zo[K], rho[K], r[K], p[K], g[K], C0[K * K], dC[K * K];
    for (int64_t t = 0; t < cnt; t++) {
        const int64_t i = ids[t]; const R *x = X + t * d; const R *q = Q + i * K; int seen = 0; for (int64_t k = 0; k < K; k++) if (q[k] > 0) seen = 1;
        for (int64_t a = 0; a < D; a++) for (int64_t l = 0; l < K; l++) { double s = 0; const R *p_ = P + a * D + l * d; for (int64_t c = 0; c < d; c++) s += p_[c] * x[c]; V[a * K + l] = s; }
        for (int64_t k = 0; k < K; k++) { double s = 0; for (int64_t c = 0; c < d; c++) s += W[k * d + c] * x[c]; z[k] = s; for (int64_t l = 0; l < K; l++) { double u = 0; for (int64_t c = 0; c < d; c++) u += x[c] * V[(k * d + c) * K + l]; G[k * K + l] = u; } }
        for (int64_t k = 0; k < K; k++) for (int64_t l = 0; l < K; l++) C0[k * K + l] = seen ? (k == l) * q[k] - q[k] * q[l] : 0;
        for (int64_t k = 0; k < K; k++) { rho[k] = 0; if (seen) { rho[k] = q[k] - (k == y[i]); for (int64_t l = 0; l < K; l++) rho[k] += C0[k * K + l] * (z[l] - Z[i * K + l]); } }
        for (int64_t k = 0; k < K; k++) for (int64_t l = 0; l < K; l++) { double s = 0; for (int64_t c = 0; c < K; c++) s += C0[k * K + c] * G[c * K + l]; M[k * K + l] = (k == l) - s; T[k * K + l] = k == l; }
        if (seen) lu(K, M, T, K);
        for (int64_t k = 0; k < K; k++) { double s2 = z[k]; for (int64_t l = 0; l < K; l++) { double s = 0; for (int64_t c = 0; c < K; c++) s += G[k * K + c] * T[c * K + l]; Go[k * K + l] = s; s2 += s * rho[l]; } zo[k] = s2; }
        rootK(K, zo, Go, y[i], r, p);
        for (int64_t k = 0; k < K; k++) { double s = 0; for (int64_t l = 0; l < K; l++) s += T[k * K + l] * (rho[l] - r[l]); g[k] = s; }
        for (int64_t a = 0; a < D; a++) { double s = 0; for (int64_t l = 0; l < K; l++) s += V[a * K + l] * g[l]; W[a] += s; }
        for (int64_t k = 0; k < K; k++) for (int64_t l = 0; l < K; l++) dC[k * K + l] = (k == l) * p[k] - p[k] * p[l] - C0[k * K + l];
        for (int64_t k = 0; k < K; k++) for (int64_t l = 0; l < K; l++) { double s = 0; for (int64_t c = 0; c < K; c++) s += dC[k * K + c] * G[c * K + l]; M[k * K + l] = (k == l) + s; T[k * K + l] = dC[k * K + l]; }
        lu(K, M, T, K);
        for (int64_t a = 0; a < D; a++) for (int64_t l = 0; l < K; l++) { double s = 0; for (int64_t c = 0; c < K; c++) s += V[a * K + c] * 0.5 * (T[c * K + l] + T[l * K + c]); U[a * K + l] = s; }
        for (int64_t a = 0; a < D; a++) { R *p_ = P + a * D; for (int64_t l = 0; l < K; l++) { const double f = U[a * K + l]; for (int64_t b = 0; b < D; b++) p_[b] -= f * V[b * K + l]; } }
        for (int64_t k = 0; k < K; k++) { double s = zo[k]; for (int64_t l = 0; l < K; l++) s -= Go[k * K + l] * r[l]; Z[i * K + k] = s; Q[i * K + k] = p[k]; }
    }
}
"""

_LIB = []


def lib():
    if not _LIB:
        t = tempfile.mkdtemp(prefix="openramp_")
        try:
            r = subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", t + "/a.so", "-x", "c", "-", "-lm"], input=SRC, stderr=subprocess.PIPE, text=True)    # the source through stdin
            if r.returncode:
                raise RuntimeError(r.stderr)
            L = C.CDLL(t + "/a.so")
        finally:
            shutil.rmtree(t, ignore_errors=True)
        P_, I = C.c_void_p, C.c_int64
        L.rows2.restype = L.rowsK.restype = None
        L.rows2.argtypes = [I, P_, P_, P_, I] + [P_] * 5
        L.rowsK.argtypes = [I, I, P_, P_, P_, I] + [P_] * 4
        _LIB.append(L)
    return _LIB[0]


def small(prob, o):
    return not prob.sparse and o["unknowns"] and (prob.K - 1) * prob.d <= o["unknowns"]


def run_rows(prob, o, seed, rec):
    L = lib()
    n, d, K, lam = prob.n, prob.d, prob.K, prob.lam
    Ke = 1 if K == 2 else K
    D = Ke * d
    ptr = lambda a: a.ctypes.data
    y = np.ascontiguousarray(np.asarray(prob.labels()), dtype=np.int32)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    order = rng.permutation(n).astype(np.int64)
    W = np.zeros((Ke, d))
    Z, T1, T2 = np.zeros((n, Ke)), np.zeros((n, Ke)), np.zeros(n)
    rec.note_memory(n * (2 * Ke + 1) + D * D + D)
    full = (lambda w: np.concatenate([-w, w])) if K == 2 else (lambda w: w.copy())
    ridge = lambda m: n * lam if o["mode"] == 0 or m >= n else min(n, max(m, 1, o["floor"] * D)) * lam
    mu = ridge(0)
    P = np.diag(np.full(D, 1 / mu))
    due, pos, T = int(o["m0"]), 0, 1
    while True:
        part = max(1, n // 20)
        if T == 1:
            part = min(part, max(16, pos // 8))
        cnt = min(part, n - pos)
        if T == 1 and due > pos:
            cnt = min(cnt, due - pos)
        cnt = min(cnt, -(-((pos * 20) // n + 1) * n // 20) - pos)          # stop at each twentieth of a pass, where the harness measures (no effect on the iterates)
        ids = np.ascontiguousarray(order[pos:pos + cnt])
        x = prob.rows(ids)                                                  # one read per row: pays for the product W x of the visit
        x = np.ascontiguousarray(np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float64))
        if K == 2:
            L.rows2(d, ptr(x), ptr(y), ptr(ids), cnt, ptr(W), ptr(P), ptr(Z), ptr(T1), ptr(T2))
        else:
            L.rowsK(d, K, ptr(x), ptr(y), ptr(ids), cnt, ptr(W), ptr(P), ptr(Z), ptr(T1))
        pos += cnt
        if not np.isfinite(W).all():
            rec(full(np.zeros_like(W)))
            return
        if T == 1 and (pos >= due or pos == n):
            new = ridge(pos)
            if abs(new / mu - 1) > 1e-9:                                    # S = P^-1 - mu; W <- (S + new)^-1 (S + mu) W; no read
                A = sl.inv(P)
                A = (A + A.T) / 2
                b = A @ W.ravel()
                A[np.diag_indices(D)] += new - mu
                P = sl.inv(A)
                P = np.ascontiguousarray((P + P.T) / 2)
                W = np.ascontiguousarray((P @ b).reshape(Ke, d))
                mu = new
            due = max(int(np.ceil(o["q"] * pos)), pos + 1)
        if pos == n:
            T += 1
            pos = 0
        if rec(full(W)):
            return


def run(prob, knobs, seed, rec):
    if small(prob, knobs):
        return run_rows(prob, knobs, seed, rec)
    return V2.run_saga(prob, knobs, seed, rec)
