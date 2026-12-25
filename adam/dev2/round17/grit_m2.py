"""grit_matrix: the final rules of 25 December (loops of psa_r5.c, UNCHANGED: groups of eight rows at the same point, own step max(1/2, 1 - 1/y), visits evenly spaced, average every 32 visits) on ROTATED ROWS.
The metric is one matrix for all the classes, P0 = E diag(M) E', chosen from the curvature seen so far; in the axes E it is a column scale, so nothing changes in the loops. mat = 0: psa_r5 itself (work/same.py).
Statistic: S = (1/m) sum h_i x_i x_i', h_i = 1 - |p_i|^2 (p_i after the visit): the partial trace of the Hessian over the classes, a running sum at the visits (first visit: + h x x'; later visits: + (h_new - h_old) x x'). No other look at a row.
Renewal, at the doublings of the first pass and after the passes 1 .. mat:
  Dg^2 = 1 / (s_c + 4 lam) (rule of R2);  Q = Dg S Dg (first pass: with 200 virtual rows of the mean) = V diag(l) V';  l <- l + 1e-3 mean l;  P0 = Dg V diag(l^-1/2) V' Dg = E diag(mu) E';
  a_j = |A e_j| (norm over the classes / sqrt(number of rows of W), A the average);  D_j = sum_c E_cj^2 Dg_c^2;  H_j = e_j' S e_j;  m = sum a_j^2 H_j / sum D_j H_j;   M_j = mu_j sqrt(a_j^2 / D_j + 4 m);
  mean direction brought down to 1/8 of the trace (rule of R2, 1/8 for 1/16);  sum |r|^2|x|_P^2 and the L_i times rho = tr(P_new S) / tr(P_old S);  W, J, A the same matrices in the new axes."""
import ctypes as C, os
import numpy as np
import psa_r6 as psa_r5
from psa_r6 import LIB
DEF = {"mat": 4, "dbl": 1, "pw": 0.5, "fl": 4.0, "eps": 1e-3, "lev": 1 / 8, "prior": 200.0, "ridge": 4.0, "slope": 1 / 3, "avg": 0.3, "floor": 0.25, "most": 50.0, "ms": 64, "init": 0.5, "wt": 1, "B": 0, "lc": 0.0, "cut": 0.6, "cap": 0.0, "dmax": 0.0, "end": 1}
SPEC = {"name": "grit_m2", "hypers": {}, "fixed": {}, "default": lambda prob: dict(DEF), "source": "final rules of 25 December + metric of the present curvature", "needs_dense": True, "role": "candidate"}
def run(prob, cfg, seed, rec):
    o = {**DEF, **cfg}; n, d, K, lam = prob.n, prob.d, prob.K, prob.lam; Ke = 1 if K == 2 else K; B = int(o["B"]) or (8 if K == 2 else 16); mat = int(o["mat"]); ptr = lambda a: a.ctypes.data
    for k, v in dict(ROBUST=1, FIT=4, SEQ=0, EVERY=32 // B, GRP=0 if B == 8 else 8).items(): C.c_int64.in_dll(LIB, k).value = v
    C.c_double.in_dll(LIB, "TILT").value = 0.0; C.c_double.in_dll(LIB, "CUT").value = float(o["cut"]); mat = 0 if o["dmax"] and d > o["dmax"] else mat; capm = int(max(o["cap"] * d, 64)) if o["cap"] else n; C.c_double.in_dll(LIB, "MEM").value = 0.1
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]); X0 = np.ascontiguousarray(prob._X, dtype=np.float64); y = prob._y.astype(np.int32); first = order = rng.permutation(n); ms = int(min(o["ms"], n)); prob.matrix += ms / n; q = {}
    def curvature(m):
        """S over the first m rows of the first pass, from the table (a running sum in a compiled code)"""
        m = min(m, capm); r = first[:m]
        if K == 2: p = np.clip(tab[r, 0] + y[r], 0, 1); h = 2 * p * (1 - p)
        else: p = tab[r].copy(); p[np.arange(m), y[r]] += 1; h = 1 - (np.clip(p, 0, 1) ** 2).sum(1)
        if o["wt"] == 2: h = (tab[r] ** 2).sum(1) * (2 if K == 2 else 1)                  # test: squared residuals = full-matrix AdaGrad
        return (X0[r] * (h if o["wt"] else np.ones(m))[:, None]).T @ X0[r] / m
    def metric(m, S=None):
        Z = X0[first[:m]]; s2 = (Z ** 2).mean(0); s = (m * s2 + o["prior"] * s2.mean()) / (m + o["prior"]) if m < n else s2; M, E, zm = 1 / (s + o["ridge"] * lam), None, Z.mean(0)
        if S is not None:
            Dg = np.sqrt(M); Q = Dg[:, None] * S * Dg; Q = (m * Q + o["prior"] * np.trace(Q) / d * np.eye(d)) / (m + o["prior"]) if m < n else Q; l, V = np.linalg.eigh(Q); l = np.maximum(l, 0) + o["eps"] * l.mean()
            E, mu, _ = np.linalg.svd(Dg[:, None] * V * l ** (-o["pw"] / 2)); M = np.maximum(mu ** 2, 1e-300); a2 = ((raw(A) @ E) ** 2).mean(0); D2 = ((E * Dg[:, None]) ** 2).sum(0); H = np.maximum(((E.T @ S) * E.T).sum(1), 0)
            f = a2 / D2 + o["fl"] * (a2 * H).sum() / max((D2 * H).sum(), 1e-300); M = M * np.sqrt(f / f.mean()) if o["fl"] >= 0 and f.mean() > 0 else M; zm = zm @ E; s2 = ((Z @ E) ** 2).mean(0)
        D = np.sqrt(M); X = np.ascontiguousarray((X0 if E is None else X0 @ E) * D); u = zm * D; nu = np.linalg.norm(u); u = u / nu if nu > 0 else u; e = nu ** 2; rest = (M * s2).sum() - e + n * lam / np.mean(1 / M); lev = o["lev"] if mat else 1 / 16
        a = 1 - min(1.0, lev / (1 - lev) * rest / e) if e > 0 else 0.0; Xp = np.ascontiguousarray(X - a * (X @ u)[:, None] * u); return dict(M=M, E=E, D=D, X=X, u=u, a=a, Xp=Xp, x2=(X * Xp).sum(1), H=np.zeros(d) if S is None else np.maximum(((E.T @ S) * E.T).sum(1), 0))
    raw = lambda Z: Z * q["D"] if q["E"] is None else (Z * q["D"]) @ q["E"].T                        # W, A in the raw columns
    full = lambda Z: np.concatenate([-raw(Z), raw(Z)]) if K == 2 else raw(Z)
    def trace(S): T = S if q["E"] is None else q["E"].T @ S @ q["E"]; u = q["u"] * q["D"]; return float((q["M"] * np.diag(T)).sum() - q["a"] * (u @ T @ u))
    def mean2(m): r = first[:ms]; f = (q["X"][r] ** 2).sum(); return float((q["M"] * (X0[first[:max(m, ms)]] ** 2).mean(0)).sum() * (q["x2"][r].sum() / f if f > 0 else 1.0))
    def renew(m, adapt):
        """new metric after m rows read; returns the factor of the L_i and of S2"""
        nonlocal q, W, J, A
        S = curvature(m) if adapt else None; old = trace(S) if adapt else mean2(m); Wr, Ar, Jr = raw(W), raw(A), J / q["D"] if q["E"] is None else (J / q["D"]) @ q["E"].T; q = metric(m, S); to = lambda Z: Z if q["E"] is None else Z @ q["E"]
        W, A, J = np.ascontiguousarray(to(Wr) / q["D"]), np.ascontiguousarray(to(Ar) / q["D"]), np.ascontiguousarray(to(Jr) * q["D"]); return (trace(S) if adapt else mean2(m)) / max(old, 1e-300)
    q = metric(ms); W, J, A = (np.zeros((Ke, d)) for _ in range(3)); tab = np.zeros((n, Ke)); L = np.zeros(n); vis = np.ones(n); t = np.zeros(1); sm = np.zeros(4); sx = 0.0
    dist = lambda: np.sqrt((W ** 2).sum() + q["a"] / (1 - q["a"]) * ((W @ q["u"]) ** 2).sum()); limit = lambda Lb: 1 / np.sqrt(n * Lb * (q["M"] * (lam + o["lc"] / max(1, K - 1) * q["H"])).min()); h0 = 0.5 if K == 2 else 1 / K
    start = lambda x0: min(o["init"] / (x0 * h0), limit(x0 * h0)) if x0 > 0 else 0.0; eta = start(q["x2"][first[:ms]].mean()); far = S2 = curv = 0.0; T, pos, N, beta, due, acc = 1, 0, n, 1.0, 2 * ms, rng.random(n)
    while not rec.stop:
        part = max(1, n // 20); part = min(part, max(24, pos // 8)) if T == 1 else part; cnt = int(min(np.ceil(part / B) * B, N - pos)); sm[:] = 0
        LIB.visits(n, d, Ke, ptr(q["X"]), ptr(q["Xp"]), ptr(q["x2"]), ptr(y), lam, ptr(q["M"]), ptr(q["u"]), q["a"], ptr(W), ptr(J), ptr(tab), ptr(A), ptr(L), ptr(order), ptr(vis), eta, n / N, 1 / (o["avg"] * n), ptr(t), pos, cnt, 0.0 if T == 1 else 1.0, B, max(1.0, beta), ptr(sm))
        if T == 1: sx += q["x2"][order[pos:pos + cnt]].sum()
        pos += cnt; prob.grads += cnt; rec.updates += max(1, cnt // B) - 1; beta = 0.5 * beta + 0.5 * sm[0] / sm[1] if sm[1] > 0 else beta
        if T == 1:
            S2 += sm[2]; curv += sm[3]
            if pos >= due and pos < n: due = 2 * pos; rho = renew(pos, mat and o["dbl"]); L *= rho; S2 *= rho; curv = float(L[order[:pos]].sum()); far = 0.0
            far = max(far, dist()); eta = min(far / np.sqrt(max(S2, 1e-300)), limit(max(curv / pos, 1e-300))) if far > 0 else start(sx / pos)
        if pos == N:
            if T == 1: c1 = min(eta * L.mean() / o["slope"], 1.0)
            if T <= max(1, mat) and (T > 1 or o["end"] or not mat): L *= renew(n, mat > 0)
            T += 1; pos = 0; Lb = max(L.mean(), 1e-300); eta = min(o["slope"] * (c1 + T - 1) / Lb, limit(Lb)); vis[:] = np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / Lb), o["floor"], o["most"]); new = acc + vis; times = (np.floor(new) - np.floor(acc)).astype(int)
            idx = np.repeat(np.arange(n), times); N = len(idx); a0 = new - vis; j = np.arange(N) - np.repeat(np.concatenate([[0], np.cumsum(times)[:-1]]), times); w = (np.floor(a0[idx]) + 1 + j - a0[idx] + 0.5 * (rng.random(N) - 0.5)) / vis[idx]; acc = new
            order = np.ascontiguousarray(idx[np.argsort(np.abs(1 - np.abs(1 - np.abs(w))), kind="stable")])
        rec.after_update(full(A))
    return full(A)
counters = psa_r5.counters
