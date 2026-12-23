"""Leave-one-out ablations of table_adam_fisher on the tuning seeds 0 and 1 (development runs, one process).
  bash adam/tools/calc.sh -t 5 python3 work/ladder.py DATASET BUDGET RHOS LRS [rung ...]
RHOS, LRS: comma-separated values (the coarse grid of the registered box is 0.0155,0.124,0.99,7.92 and 0.35,0.7,1.4).
Each rung is the final method with ONE switch put back (to Adam's value when the switch has one). For each rung every
(rho, lr) of the grid is run on seeds 0 and 1 up to BUDGET passes (stop at gap 1e-6); printed: the configuration with
the smallest mean of passes + matrix passes among those that reach on both seeds, its two values, and how many
configurations reach on both seeds. This is not the registered tuning (no refinement, two seeds)."""
import json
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

RUNGS = {
    "final": {},
    "g: minibatch (Adam's g_t)": {"_est": "minibatch", "_tabw": False},
    "g: table filled at W_0 (one pass first)": {"_est": "saga"},
    "g: weight 1 of SAGA (no permutation weight)": {"_permw": False},
    "g: + first-order correction (variant V9)": {"_taylor": True},
    "m: beta1 = 0": {"_beta1": 0.0},
    "V: frozen at V_0 (beta2 = 1)": {"_beta2": 1.0},
    "V: one matrix, largest-eigenvalue weights (V9)": {"_cls": "max"},
    "V: rows of the batch, not of the table": {"_tabw": False},
    "V: statistic g g^T (Adam's), one matrix": {"_stat": "grad2", "_cls": "max", "_tabw": False},
    "V: diagonal (Adam's shape), Fisher, expo 1": {"_shape": "diag"},
    "step: exponent 1/2 (Adam's), one matrix": {"_expo": 0.5, "_cls": "max", "_fast": False, "_snr": False},
    "step: no ratio <m,Pm>/s": {"_snr": False},
    "step: no trust region (tau = 0)": {"_tau": 0.0, "_snr": False},
    "step: constant lr (no restart)": {"_restart": 0.0},
}

ds, budget = sys.argv[1], float(sys.argv[2])
rhos = [float(x) for x in sys.argv[3].split(",")]
lrs = [float(x) for x in sys.argv[4].split(",")]
names = sys.argv[5:] or list(RUNGS)
prob = core.load_problem(ds)
print(f"# {ds}: n={prob.n} d={prob.d} K={prob.K}; budget {budget:g} passes; seeds 0, 1; rho in {rhos}, lr in {lrs}")
for name in names:
    key = next(k for k in RUNGS if k.startswith(name))
    ov = RUNGS[key]
    best, reach, err = None, 0, 0
    for rho in rhos:
        for lr in lrs:
            vals = []
            for seed in (0, 1):
                rec = core.Recorder(prob, budget=budget, stop_gap=1e-6)
                try:
                    with np.errstate(all="ignore"):
                        _amat.run_amat(prob, dict({"rho": rho, "lr": lr}, **ov), seed, rec, M.FIXED)
                    rec.finish()
                    hit = next((p for p in rec.points if p[2] <= 1e-6), None)
                except Exception:  # noqa
                    hit, err = None, err + 1
                vals.append(hit[0] + hit[3] if hit else None)
                if hit is None:
                    break
            if all(v is not None for v in vals) and len(vals) == 2:
                reach += 1
                if best is None or sum(vals) < sum(best[1]):
                    best = ((rho, lr), vals)
    if best:
        print(f"{key:48s} best rho={best[0][0]:g} lr={best[0][1]:g}: {best[1][0]:.2f} and {best[1][1]:.2f}"
              f"  ({reach}/{len(rhos) * len(lrs)} configurations reach on both seeds)", flush=True)
    else:
        print(f"{key:48s} no configuration reaches 1e-6 on both seeds within {budget:g} passes"
              + (f" ({err} runs raised an error)" if err else ""), flush=True)
