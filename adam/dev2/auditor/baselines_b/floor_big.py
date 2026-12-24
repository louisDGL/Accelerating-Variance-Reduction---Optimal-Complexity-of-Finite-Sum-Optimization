"""tr(H^-1 S) for the datasets whose Hessian is too large to form: mean over sampled rows of g_i^T H^-1 g_i (CG)."""
import sys, numpy as np
sys.path.insert(0, 'adam/bench')
import core
for ds, m in [('rcv1', 150), ('realsim', 80), ('mnist', 24)]:
    p = core.load_problem(ds, 'main', 'scaled')
    W = np.load(core.ref_path(ds, 'main', 'scaled').with_suffix('.npz')); W = W[W.files[0]] if 'W' not in W.files else W['W']
    X, n = p._X, p.n; P = core.softmax_rows(X @ W.T); Xt = X.T.tocsr() if p.sparse else X.T
    def hv(V):
        A = X @ V.T; B = P * A; B -= P * B.sum(1, keepdims=True); return np.asarray(Xt @ B).T / n + p.lam * V
    rng = np.random.default_rng(0); q = []
    for i in rng.choice(n, m, replace=False):
        g = np.asarray(p.backproject(p.residuals(W, np.array([i])), np.array([i])) + p.lam * W)
        x = np.zeros_like(g); r = g.copy(); s = r.copy(); rr = np.vdot(r, r); r0 = rr
        for _ in range(300):
            if rr <= 1e-4 * r0: break
            h = hv(s); a = rr / np.vdot(s, h); x += a * s; r -= a * h; rn = np.vdot(r, r); s = r + rn / rr * s; rr = rn
        q.append(float(np.vdot(g, x)))
    tr, sc = np.mean(q), p.f0 - p.fref
    print(f"{ds:8s} tr(H^-1 S) {tr:9.3g} +- {np.std(q)/m**.5:.2g}  passes to 1e-6 {tr/(2*n*1e-6*sc):9.1f}  to 1e-3 {tr/(2*n*1e-3*sc):.3f}", flush=True)
