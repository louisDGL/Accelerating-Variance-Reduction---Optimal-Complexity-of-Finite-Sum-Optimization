"""Two checks of the engine _cc_curv.py (lineage cheapcurv).
(1) Rule 1a: with the switches _cc_curv.ADAM it is adam/bench/methods/adam.py (same iterates).
(2) With the new switches at their default values it is the engine _curv.py of design_adam_curv (work/_curv_orig.py,
    the submitted file): same iterates under the configuration of adam_curv_psi.
(3) The edge form with every pair kept (pairs >= K (K-1)/2) gives the same sampled term as the K (K-1)/2 Gram
    matrices of _curv.py, and the thresholded sampling is unbiased (mean over 400 draws).
Usage (root of the private copy, cluster): python3 work/check.py [_cc_curv | _cc_curv_v2 | _cc_curv_v3]"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods")); sys.path.insert(0, here)
import core, run as R
import importlib
import _curv_orig, cc_curv_dev
_cc_curv = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "_cc_curv")   # engine version to check
print("engine checked:", _cc_curv.__name__)

adam = R.load_method("adam")
for ds, lr, budget in (("phishing", 0.02, 4),):
    prob = core.load_problem(ds)
    for seed in (0, 10):
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W1 = adam.run(prob, {"lr": lr}, seed, rec).copy(); rec.finish(); u1, g1 = rec.updates, [p[2] for p in rec.points]
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W2 = _cc_curv.run_curv(prob, {"lr": lr}, seed, rec, _cc_curv.ADAM).copy(); rec.finish(); u2, g2 = rec.updates, [p[2] for p in rec.points]
        print(f"(1) {ds}, lr_0 = {lr}, seed {seed}: {u1} and {u2} updates, {len(g1)} checkpoints; largest entrywise difference "
              f"of the final iterates {np.abs(W1 - W2).max():.3e} (largest entry {np.abs(W1).max():.3g}); largest difference of "
              f"the recorded gaps {max(abs(a - b) for a, b in zip(g1, g2)):.3e}")
        assert u1 == u2
F0 = {k: v for k, v in cc_curv_dev.FIXED.items() if k in _curv_orig.DEFAULTS}
for ds, lr, budget in (("shuttle", 1.2, 3), ("phishing", 0.09, 3), ("connect4", 0.023, 2)):
    prob = core.load_problem(ds)
    for seed in (0,):
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W1 = _curv_orig.run_curv(prob, {"lr": lr}, seed, rec, F0).copy(); rec.finish(); u1, g1, m1 = rec.updates, [p[2] for p in rec.points], prob.matrix
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W2 = _cc_curv.run_curv(prob, {"lr": lr}, seed, rec, cc_curv_dev.FIXED).copy(); rec.finish(); u2, g2, m2 = rec.updates, [p[2] for p in rec.points], prob.matrix
        print(f"(2) {ds}, lr = {lr}, seed {seed}: {u1} and {u2} updates; largest entrywise difference of the final iterates "
              f"{np.abs(W1 - W2).max():.3e} (largest entry {np.abs(W1).max():.3g}); gaps differ by at most "
              f"{max(abs(a - b) for a, b in zip(g1, g2)):.3e}; matrix passes {m1:.4f} and {m2:.4f}; final gap {g1[-1]:.3e}")
        assert u1 == u2
prob = core.load_problem("shuttle")
rng = np.random.default_rng(5)
idx = np.sort(rng.choice(prob.n, 300, replace=False))
W = 0.3 * rng.standard_normal((prob.K, prob.d))
P = prob.probabilities(prob.residuals(W, idx), idx)
w = rng.random(300); w /= w.sum()
m0 = prob.matrix
S0, it0 = _cc_curv.curvature_term(prob, idx, P, w, "full", 0)
c0 = prob.matrix - m0; m0 = prob.matrix
S1, it1 = _cc_curv.curvature_term(prob, idx, P, w, "full", 10 ** 6)
c1 = prob.matrix - m0
print(f"(3) shuttle, 300 rows, random W: full term by K(K-1)/2 Gram matrices against the edge form with every pair: "
      f"largest difference {np.abs(S0 - S1).max():.3e} (largest entry {np.abs(S0).max():.3g}); items {it0} and {it1}, "
      f"matrix passes charged {c0:.5f} and {c1:.5f}")
acc = np.zeros_like(S0); its = []
for r in range(400):
    S2, it2 = _cc_curv.curvature_term(prob, idx, P, w, "full", 2, np.random.default_rng(100 + r))
    acc += S2; its.append(it2)
    if r == 0:
        ev = np.linalg.eigvalsh(S2)
        print(f"    one draw with pairs = 2: {it2} items (bound 600); smallest eigenvalue {ev.min():.2e}, largest {ev.max():.3g}")
acc /= 400
print(f"    mean of 400 draws with pairs = 2: relative Frobenius difference to the exact term "
      f"{np.linalg.norm(acc - S0) / np.linalg.norm(S0):.3e}; one draw: {np.linalg.norm(S2 - S0) / np.linalg.norm(S0):.3e}; "
      f"mean items {np.mean(its):.1f}")
Sb0, _ = _cc_curv.curvature_term(prob, idx, P, w, "blocks", 0)
Sb1, _ = _cc_curv.curvature_term(prob, idx, P, w, "blocks", 10 ** 6)
print(f"    blocks: K Gram matrices against the edge form with every pair: largest difference {np.abs(Sb0 - Sb1).max():.3e}")
