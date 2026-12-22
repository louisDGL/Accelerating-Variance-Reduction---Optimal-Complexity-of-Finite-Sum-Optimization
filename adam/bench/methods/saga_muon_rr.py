"""Study baseline: the SAGA-Muon recipe of this project's paper (polar step on the table estimator, geometric cooldown)
with one fresh permutation per pass and no metric. It is adam/bench/methods/saga_muon.py with order 'rr'; the polar
factor is computed in Gram form (cfg {"_polar": "svd"} gives the arithmetic of saga_muon.py exactly).

Tuned: lr and q (cooldown lr * q^(t b / n)). Search box: the one of adam/bench/methods/saga_muon.py (lr centred on 0.04,
q on 0.85, scanned through 1 - q).

Thin file: the loop is the engine adam/bench/methods/_wcs.py (options in its docstring). A cfg key starting with an
underscore overrides a fixed option for an ablation (recorded in the result file; never used in the benchmark).
No default rule yet (SPEC["default"] is None: the development gate proposes one). Runs on sparse data as well: with
rank 0 the engine uses only the residual and back-projection primitives (checked by the independent audit of the
engine on a sparse copy of digits, relative difference of the final iterate 1.0e-14), so the flag needs_dense is False
(orchestrator, 22 Dec 2026, before the freeze: the permuted recipe must be among the methods to beat on the three
sparse datasets too)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _wcs  # noqa: E402

SPEC = {
    "name": "saga_muon_rr",
    "hypers": {"lr": {"center": 0.04, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"step": "polar", "order": "perm", "rank": 0, "polar": "gram"},
    "default": None,
    "source": (
              "SAGA-to-Muon paper of this project (paper/neurips/main.tex, Section 'SAGA-Muon') with a permutation "
              "per pass; study baseline asked by the design panel (paper/adam/notes/panel_judges.md, baselines (a))"),
    "needs_dense": False,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    return _wcs.run_wcs(prob, cfg, seed, rec, SPEC["fixed"])
