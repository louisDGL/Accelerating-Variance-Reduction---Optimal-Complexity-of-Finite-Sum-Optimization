"""Sampling floor of methods that use fresh minibatch gradients only and keep no memory of the rows:
E gap >= about tr(H^-1 S)/(2 N) after N sampled rows (H Hessian, S covariance of the row gradients, both at the
minimizer; asymptotic optimality of averaged SGD, i.i.d. sampling). Prints the passes N/n at which it equals 1e-6."""
import os, sys, numpy as np
sys.path.insert(0, 'adam/bench')
import core
for ds in sys.argv[1:]:
    p = core.load_problem(ds, 'main', 'scaled')
    f = core.ref_path(ds, 'main', 'scaled').with_suffix('.npz')
    z = np.load(f); W = z[z.files[0]] if 'W' not in z.files else z['W']
    K, d, n = p.K, p.d, p.n
    idx = np.arange(n)
    R = p.full_residuals(W); P = p.probabilities(R)
    X = p._X
    H = np.zeros((K*d, K*d)); S = np.zeros((K*d, K*d))
    G = p.full_backproject(R)/n
    for a in range(K):
        for b in range(a, K):
            wh = P[:, a]*((a == b) - P[:, b]); ws = R[:, a]*R[:, b]
            h = (X*wh[:, None]).T @ X/n; s = (X*ws[:, None]).T @ X/n - np.outer(G[a], G[b])
            H[a*d:(a+1)*d, b*d:(b+1)*d] = h; H[b*d:(b+1)*d, a*d:(a+1)*d] = h.T
            S[a*d:(a+1)*d, b*d:(b+1)*d] = s; S[b*d:(b+1)*d, a*d:(a+1)*d] = s.T
    H[np.diag_indices(K*d)] += p.lam
    tr = float(np.trace(np.linalg.solve(H, S)))
    scale = p.f0 - p.fref
    print(f"{ds:11s} n {n:6d} Kd {K*d:5d} tr(H^-1 S) {tr:9.3g}  floor at 100 passes {tr/(2*100*n)/scale:.2e}  passes to 1e-6 {tr/(2*n*1e-6*scale):8.1f}  to 1e-3 {tr/(2*n*1e-3*scale):6.3f}", flush=True)
