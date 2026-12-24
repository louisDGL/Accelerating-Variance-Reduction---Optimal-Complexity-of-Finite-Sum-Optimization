"""Checks of the engine _msi_one.py (lineage merge_simple). Run from the root of the private copy, in a cluster job:
    python3 work/check.py
(1) A5.1 (a): the setting PLAIN_ADAM against adam/bench/methods/adam.py (same iterates).
(2) The full shape against the engine _cc_curv.py of the lineage cheapcurv with the matching switches (no burn-in,
    plain permutation, exponent 1/2, edge form with 2 pairs, clipping radius 1): same iterates expected.
Prints the number of updates and the largest entrywise difference of the final iterates."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402
import adam as adam_file  # noqa: E402
import _msi_one  # noqa: E402
import _cc_curv  # noqa: E402
import cc_curv_edge  # noqa: E402


def pair(prob, f1, f2, passes, name):
    out = []
    for f in (f1, f2):
        rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
        W = f(rec).copy()
        rec.finish()
        out.append((W, rec.updates, [q[2] for q in rec.points], prob.matrix))
    (W1, u1, g1, m1), (W2, u2, g2, m2) = out
    dg = max(abs(a - c) for a, c in zip(g1, g2)) if len(g1) == len(g2) else float("nan")
    print(f"{name}: {u1} and {u2} updates, {len(g1)} and {len(g2)} checkpoints, matrix passes {m1:.4f} and {m2:.4f}, "
          f"final gaps {g1[-1]:.6g} and {g2[-1]:.6g}, largest gap difference {dg:.3e}, largest |W_ref - W_msi| = "
          f"{np.abs(W1 - W2).max():.3e} (largest |W| = {np.abs(W1).max():.3e})", flush=True)


for ds in ("phishing", "mushrooms"):
    prob = core.load_problem(ds)
    for lr, seed in ((0.02, 0), (0.02, 10), (1e-3, 1)):
        pair(prob, lambda rec: adam_file.run(prob, {"lr": lr}, seed, rec),
             lambda rec: _msi_one.run_msi(prob, {"lr": lr}, seed, rec, _msi_one.PLAIN_ADAM), 4.0,
             f"(1) plain Adam, {ds}, lr {lr:g}, seed {seed}")
ov = {"_exponent": 0.5, "_burn": 0, "_order": "rr"}
for ds, lr in (("phishing", 0.3), ("connect4", 0.05), ("shuttle", 0.05)):
    prob = core.load_problem(ds)
    for seed in (0, 1):
        pair(prob, lambda rec: _cc_curv.run_curv(prob, dict(ov, lr=lr), seed, rec, cc_curv_edge.FIXED),
             lambda rec: _msi_one.run_msi(prob, {"lr": lr}, seed, rec, {"clip": 1.0}), 5.0,
             f"(2) full shape against _cc_curv, {ds}, lr {lr:g}, seed {seed}")
