"""Held-out check of the proposed method: its stored selected lr (registered tune, tuning seeds 0 and 1) run on seeds
that entered neither the tuning nor the reporting (default: 2 to 9), same count as dev_score.py (passes + matrix
passes at the first checkpoint at or below 1e-6, budget 100 passes). One process, runs in sequence.
Kind of the figures: one run per seed, not the registered procedure.
Usage (root of the private copy): bash adam/tools/calc.sh -t 8 python3 work/fresh_seeds.py method dataset [dataset ...]
(seeds from the environment variable SEEDS, e.g. SEEDS=2,3,4)"""
import json, os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
bench = os.path.abspath(os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, bench); sys.path.insert(0, os.path.join(bench, "methods"))
import importlib
import core
import _curv
meth = sys.argv[1]
mod = importlib.import_module(meth)
seeds = [int(x) for x in os.environ.get("SEEDS", "2,3,4,5,6,7,8,9").split(",")]
med = lambda v: (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) / 2 if len(v) % 2 == 0 else sorted(v)[len(v) // 2]
for ds in sys.argv[2:]:
    cell = json.load(open(os.path.join(bench, "..", "results", "bench", "scaled", "main", ds, meth + ".json")))
    cfg = cell["tuned"]["selected"]
    prob = core.load_problem(ds)
    sums, txt = [], []
    for seed in seeds:
        rec = core.Recorder(prob, budget=100.0, stop_gap=1e-6)
        _curv.run_curv(prob, dict(cfg), seed, rec, dict(mod.FIXED))
        rec.finish()
        hit = next((p for p in rec.points if p[2] <= 1e-6), None)
        sums.append(float("inf") if hit is None else hit[0] + hit[3])
        txt.append("-" if hit is None else f"{hit[0] + hit[3]:.4g}")
    k = sum(x < float("inf") for x in sums)
    print(f"{ds:<10s} lr {cfg['lr']:.4g} seeds {seeds[0]} to {seeds[-1]}: reach {k}/{len(seeds)} | median of the sum "
          f"{med(sums):.4g} | sums per seed: {' '.join(txt)}", flush=True)
