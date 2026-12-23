"""Cumulative ladder from plain Adam to table_adam_fisher through the switches of the engine _amat.py (tuning seeds
0 and 1, development runs, one process; not the registered tuning).
  bash adam/tools/calc.sh -t 5 python3 work/ladder_cum.py DATASET BUDGET [first_rung last_rung]
Rung 0 is the engine with its DEFAULTS (plain Adam, the arithmetic of adam.py); each rung adds the options written
next to it to the previous one; the last rung is the method file (checked below: its options equal FIXED, with
"max" for "blocks" when K = 2, where the two are the same code path). Grids: rungs 0 and 1 (no rho): lr in
{0.001, 0.003, 0.01, 0.03, 0.1, 0.3}; from rung 2 on: the coarse grid of the registered box of the method,
rho in {0.0155, 0.124, 0.99, 7.92} x lr in {0.35, 0.7, 1.4}. For each rung every configuration is run on seeds 0
and 1 up to BUDGET passes (stop at gap 1e-6). Printed: if some configuration reaches 1e-6 on both seeds, the one with
the smallest mean of passes + matrix passes and its two values; otherwise the configuration with the smallest value
of the larger of its two final gaps, and these gaps."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402
import _amat  # noqa: E402
import table_adam_fisher as M  # noqa: E402

STEPS = [
    ("0 plain Adam (DEFAULTS of the engine)", {}),
    ("1 + S_t: Fisher diagonal instead of g_t^2", {"stat": "fisher"}),
    ("2 + V: d x d matrix with its memory rule, V_0 on 10 d rows, damping rho; exponent 1/2",
     {"shape": "kron", "cls": "max", "init_rows": 10, "beta2": "rule", "win_rows": 10.0, "beta2_min": 0.5,
      "growth": 1.2, "cap_passes": 0.5, "lag": 1.0, "share": 0.1, "gauge": True, "fast": False}),
    ("3 + exponent 1", {"expo": 1.0, "fast": True}),
    ("4 + g_t: table estimator filled during the first pass, permutation order, two-phase step",
     {"est": "lazy", "order": "rr", "sched": "two", "lr1": 1.0, "t0_updates": 8.0, "short": True}),
    ("5 + weight 1 - pos/n on the table correction", {"permw": True}),
    ("6 + scalar second moment: trust factor and ratio", {"tau": 1.0, "beta2s": 0.9, "snr": True}),
    ("7 + rows of S_t drawn from the table", {"tabw": True}),
    ("8 + step restarted at each pass", {"restart": 0.2}),
    ("9 + one matrix per class (K > 2)", {"cls": "blocks"}),
]
LR01 = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
RHOS, LRS = [0.0155, 0.124, 0.99, 7.92], [0.35, 0.7, 1.4]

ds, budget = sys.argv[1], float(sys.argv[2])
first, last = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 9)
prob = core.load_problem(ds)
print(f"# {ds}: n={prob.n} d={prob.d} K={prob.K}; budget {budget:g} passes; seeds 0, 1", flush=True)
opts = {}
for r, (name, add) in enumerate(STEPS):
    opts = dict(opts, **add)
    if (r == 9 and prob.K > 2) or (r == 8 and prob.K == 2):          # the last rung is the method file
        full = dict(_amat.DEFAULTS, **opts)
        ref = dict(_amat.DEFAULTS, **M.FIXED)
        if prob.K == 2:
            ref["cls"] = "max"
        diff = {k: (full[k], ref[k]) for k in ref if full[k] != ref[k]}
        print(f"#   rung {r}: options that differ from the method file: {diff if diff else 'none'}", flush=True)
    if r < first or r > last or (r == 9 and prob.K == 2):
        continue
    grid = [{"lr": lr} for lr in LR01] if r < 2 else [{"rho": rho, "lr": lr} for rho in RHOS for lr in LRS]
    best, bestgap, reach = None, None, 0
    for cfg in grid:
        vals, gaps = [], []
        for seed in (0, 1):
            rec = core.Recorder(prob, budget=budget, stop_gap=1e-6)
            try:
                with np.errstate(all="ignore"):
                    _amat.run_amat(prob, dict(cfg), seed, rec, opts)
                rec.finish()
                hit = next((p for p in rec.points if p[2] <= 1e-6), None)
                g = float(rec.points[-1][2])
                gaps.append(g if np.isfinite(g) else float("inf"))
            except Exception:  # noqa
                hit = None
                gaps.append(float("inf"))
            vals.append(hit[0] + hit[3] if hit else None)
        if all(v is not None for v in vals):
            reach += 1
            if best is None or sum(vals) < sum(best[1]):
                best = (cfg, vals)
        if bestgap is None or max(gaps) < max(bestgap[1]):
            bestgap = (cfg, gaps)
    if best:
        print(f"{name}: reaches; best {best[0]}: {best[1][0]:.2f} and {best[1][1]:.2f} "
              f"({reach}/{len(grid)} configurations reach on both seeds)", flush=True)
    else:
        print(f"{name}: no configuration reaches 1e-6 on both seeds; smallest final gaps {bestgap[1][0]:.1e} and "
              f"{bestgap[1][1]:.1e} at {bestgap[0]}", flush=True)
