"""Reference version of the row method (rules: RULES.md). Double precision, dense data, written to be read; the loops are in psa_ref.c.
Method file of the harness: SPEC, run(prob, cfg, seed, rec)."""
import ctypes as C, os, shutil, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); P, I, D = C.c_void_p, C.c_int64, C.c_double
def build(src):
    t = tempfile.mkdtemp(prefix="psa_")
    try:
        r = subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-shared", "-fPIC", "-o", t + "/a.so", src, "-lm"], stderr=subprocess.PIPE, text=True)
        if r.returncode: raise RuntimeError(r.stderr)
        return C.CDLL(t + "/a.so")
    finally: shutil.rmtree(t, ignore_errors=True)
LIB = build(os.path.join(HERE, "psa_ref.c")); LIB.visits.restype = None
LIB.visits.argtypes = [I, I, I, P, P, P, P, D, P, P, D] + [P] * 7 + [D, D, D, P, I, I, D, I, D, P]
DEF = {"slope": 0.25,     # growth of the step per pass, in units of 1 / (mean curvature of the rows)
       "kappa": 1.0,      # first pass: step = kappa x distance / sqrt(sum of the squared row gradients)
       "avg": 0.3,        # the returned point averages the last 0.3 pass
       "floor": 0.5,      # least number of visits per pass (0.5: every second pass)
       "most": 50.0,      # largest
       "ridge": 4.0,      # column scale 1 / (second moment + 4 lam)
       "prior": 200.0,    # weight, in rows, of the mean second moment in the column scales of the first pass
       "lev": 1 / 16,     # the mean direction of the rows is brought down to 1/16 of the trace
       "ms": 64,          # rows read in advance for the first scales (charged)
       "B": 8, "metric": 1, "beta": 1.0, "acc": 1.0}
SPEC = {"name": "psa_ref", "hypers": {}, "fixed": {}, "default": lambda prob: dict(DEF), "source": "rules R1 of 25 December", "needs_dense": True, "role": "candidate"}
def run(prob, cfg, seed, rec):
    o = {**DEF, **cfg}; n, d, K, lam = prob.n, prob.d, prob.K, prob.lam; Ke = 1 if K == 2 else K; B = int(o["B"]); ptr = lambda a: a.ctypes.data
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]); X0 = np.ascontiguousarray(prob._X); y = prob._y.astype(np.int32); first = order = rng.permutation(n)
    ms = int(min(o["ms"], n)); prob.matrix += ms / n
    def metric(m):
        """scales of the columns and mean direction from the first m rows read (all of them: exact)"""
        Z = X0[first[:m]]; s = (Z ** 2).mean(0); s = (m * s + o["prior"] * s.mean()) / (m + o["prior"]) if m < n else s
        M = 1 / (s + o["ridge"] * lam) if o["metric"] else np.ones(d); D = np.sqrt(M); X = np.ascontiguousarray(X0 * D); u = Z.mean(0) * D; nu = np.linalg.norm(u); a = 0.0
        u = u / nu if nu > 0 else u; S = X[first[:ms]]; c = S @ u; e = (c ** 2).mean(); rest = ((S - c[:, None] * u) ** 2).sum() / ms + n * lam / np.mean(1 / M)
        if e > 0 and o["lev"] < 1: a = 1 - min(1.0, o["lev"] / (1 - o["lev"]) * rest / e)          # keep = lev (rest + keep)
        Xp = np.ascontiguousarray(X - a * (X @ u)[:, None] * u); return M, D, X, u, a, Xp, (X * Xp).sum(1)
    M, Dg, X, u, a, Xp, x2 = metric(ms); W, J, A = (np.zeros((Ke, d)) for _ in range(3)); tab = np.zeros((n, Ke)); L = np.zeros(n); vis = np.ones(n); t = np.zeros(1); sm = np.zeros(4)
    dist = lambda: np.sqrt((W ** 2).sum() + a / (1 - a) * ((W @ u) ** 2).sum()); full = lambda w: np.concatenate([-w * Dg, w * Dg]) if K == 2 else w * Dg
    limit = lambda Lb: o["acc"] / np.sqrt(n * lam * Lb / np.mean(1 / M))      # the accelerated step 1 / sqrt(n mu Lb), mu: harmonic mean of the ridge over the scaled columns
    eta = min(0.25 / ((0.5 if K == 2 else 1 / K) * x2.mean()), limit((0.5 if K == 2 else 1 / K) * x2.mean())); far = S2 = curv = 0.0; T, pos, N, beta, due, acc = 1, 0, n, o["beta"], 2 * ms, rng.random(n); grid = list(rec._grid)
    while not rec.stop:
        while rec._k < len(grid) and grid[rec._k] <= prob.grads: rec._k += 1
        nxt = grid[rec._k] - prob.grads if rec._k < len(grid) else N; part = max(1, n // 20); part = min(part, max(24, pos // 8)) if T == 1 else part
        cnt = int(min(np.ceil(min(part, nxt) / B) * B, N - pos)); sm[:] = 0
        LIB.visits(n, d, Ke, ptr(X), ptr(Xp), ptr(x2), ptr(y), lam, ptr(M), ptr(u), a, ptr(W), ptr(J), ptr(tab), ptr(A), ptr(L), ptr(order), ptr(vis), eta, n / N, 1 / (o["avg"] * n), ptr(t), pos, cnt, 0.0 if T == 1 else 1.0, B, max(1.0, beta), ptr(sm))
        pos += cnt; prob.grads += cnt; rec.updates += max(1, cnt // B) - 1
        if sm[1] > 0 and B > 1: beta = 0.5 * beta + 0.5 * sm[0] / sm[1]        # overlap of the rows of a block, measured
        if T == 1:
            if pos >= due and pos < n:                                  # scales of all the rows read so far, each time their number has doubled
                due = 2 * pos; h, q = L / np.maximum(x2, 1e-300), Dg; M, Dg, X, u, a, Xp, x2 = metric(pos); W *= q / Dg; A *= q / Dg; J *= Dg / q; L = np.ascontiguousarray(h * x2); far = 0.0
            S2 += sm[2]; curv += sm[3]; far = max(far, dist()); eta = min(o["kappa"] * far / np.sqrt(max(S2, 1e-300)), limit(max(curv / pos, 1e-300)))
        if pos == N:
            if T == 1:
                c1 = min(eta * L.mean() / o["slope"], 1.0)
                h, q = L / np.maximum(x2, 1e-300), Dg; M, Dg, X, u, a, Xp, x2 = metric(n); W *= q / Dg; A *= q / Dg; J *= Dg / q; L = np.ascontiguousarray(h * x2)
            T += 1; pos = 0; Lb = max(L.mean(), 1e-300); eta = min(o["slope"] * (c1 + T - 1) / Lb, limit(Lb))
            vis[:] = np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / Lb), o["floor"], o["most"]); new = acc + vis; times = (np.floor(new) - np.floor(acc)).astype(int); acc = new
            order = rng.permutation(np.repeat(np.arange(n), times)); N = len(order)
        rec.after_update(full(A))
    return full(A)
