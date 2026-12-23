"""Quick development runs of the engine _amat.py (tuning seeds 0 and 1 by default; one process).
  bash adam/tools/calc.sh -t 10 python3 work/exp.py DATASET BUDGET 'JSON cfg' ['JSON cfg' ...] [--seeds 0,1] [--engine _amat] [--curve]
A cfg holds lr, rho, q and the option overrides (_est, _shape, ...). Prints per cfg and seed: passes and matrix passes
at the first checkpoint with gap <= 1e-6 (or the final gap), loop seconds."""
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402

args = sys.argv[1:]
seeds, engine, curve, base = [0, 1], "_amat", False, {}
while args and args[-1].startswith("--") or (len(args) > 1 and args[-2].startswith("--")):
    if args[-1] == "--curve":
        curve = True; args = args[:-1]
    elif args[-2] == "--seeds":
        seeds = [int(x) for x in args[-1].split(",")]; args = args[:-2]
    elif args[-2] == "--engine":
        engine = args[-1]; args = args[:-2]
    elif args[-2] == "--base":
        base = json.loads(args[-1]); args = args[:-2]
    else:
        break
eng = importlib.import_module(engine)
ds, budget = args[0], float(args[1])
prob = core.load_problem(ds)
print(f"# {ds}: n={prob.n} d={prob.d} K={prob.K} lam={prob.lam:.3g} engine={engine} base={base}")
for js in args[2:]:
    cfg = dict(base, **json.loads(js))
    res = []
    for seed in seeds:
        rec = core.Recorder(prob, budget=budget, stop_gap=1e-6)
        try:
            eng.RUN(prob, cfg, seed, rec)
        except Exception as e:  # noqa
            print("   error", repr(e)); res.append((None, None, None, None)); continue
        rec.finish()
        hit = next((p for p in rec.points if p[2] <= 1e-6), None)
        res.append((hit[0] if hit else None, hit[3] if hit else rec.points[-1][3], rec.points[-1][2], rec.elapsed))
        if curve:
            print("   seed", seed, " ".join(f"{p[0]:.1f}:{p[2]:.1e}" for p in rec.points[1:40]))
    line = " | ".join(("%.1f+%.2f" % (r[0], r[1]) if r[0] is not None else "no(%.1e)" % r[2]) + " %.1fs" % r[3]
                      if r[2] is not None else "err" for r in res)
    print(js, "->", line, flush=True)
