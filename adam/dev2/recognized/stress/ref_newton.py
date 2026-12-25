#!/usr/bin/env python3
"""Reference value by Newton's method with the full (K-1)d Hessian in equilibrated variables, for a cell on which the harness's reference
(L-BFGS, then Newton with conjugate gradients) has no valid certificate: raw feature scales over six orders of magnitude.
python3 work/ref_newton.py PROBLEM LAM"""
import json, sys, time
import numpy as np, scipy.linalg as sl
import stress_sets2 as S, stress_run as R
R.core._get_data = lambda: S
name, lam = sys.argv[1:]; track = S.SETS[name][1]; t0 = time.time()
p = R.core.load_problem(name, lam, track, need_ref=False); X, n, d, K = p._X, p.n, p.d, p.K; Q = R.core.gauge_basis(K)
s = np.sqrt((X ** 2).mean(0) + 4 * p.lam); W = np.zeros((K, d)); F, g = p.value_and_grad(W); best = (np.inf,)
for it in range(200):
    gn = float(np.linalg.norm(g)); cert = gn ** 2 / (2 * p.lam)
    if cert < best[0]: best = (cert, F, W.copy(), gn)
    if cert < 1e-13 * (p.f0 - F) or (it > 5 and cert > best[0] * 100): break
    P = R.core.softmax_rows(X @ W.T); H = np.zeros((K - 1, d, K - 1, d)); Y = X / s
    for a in range(K):
        for c in range(a, K):
            w = (P[:, a] * (a == c) - P[:, a] * P[:, c]) / n; G = (Y * w[:, None]).T @ Y
            C = np.outer(Q[a], Q[c]); C = C if a == c else C + C.T
            H += C[:, None, :, None] * G[None, :, None, :]
    H = H.reshape((K - 1) * d, -1); H[np.diag_indices(len(H))] += np.tile(p.lam / s ** 2, K - 1)
    step = -(Q @ sl.solve(H, ((Q.T @ g) / s).ravel(), assume_a="pos").reshape(K - 1, d)) / s
    slope, t = float((g * step).sum()), 1.0
    while True:
        Fn, gnew = p.value_and_grad(W + t * step)
        if Fn <= F + 1e-4 * t * slope or t < 1e-8 or (abs(slope) < 1e-9 and np.linalg.norm(gnew) < gn): break
        t /= 2
    W, F, g = W + t * step, Fn, gnew
cert, F, W, gn = best; p.set_reference(F, cert); f = R.core.ref_path(name, lam, track); f.parent.mkdir(parents=True, exist_ok=True)
out = {"dataset": name, "track": track, "lam_name": lam, "lam": p.lam, "n": n, "d": d, "K": K, "f0": p.f0, "fref": F, "cert": cert, "cert_relative": cert / (p.f0 - F), "grad_norm": gn,
       "reportable_targets": list(p.targets), "seconds": round(time.time() - t0, 1), "newton_steps": it, "command": f"python3 work/ref_newton.py {name} {lam}"}
f.write_text(json.dumps(out, indent=1) + "\n"); print(out)
