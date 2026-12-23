"""Quick development runs of the engine _acc_tas.py on seeds below 10 (design decisions only), in a worker pool.
Usage (from the root of the development copy, through the cluster helper):
  python3 work/screen.py DATASET [--lam main|ill] [--seeds 0,1] [--budget 100] [--curve] VARIANTS_FILE
Each line of the file:  label | {switch overrides, JSON} | {cfg, JSON; a list value is scanned}
Prints per variant and cfg: passes (+ matrix passes) to 1e-6 on each seed (- if not reached), final gap, loop
seconds, restarts and mean beta. One run per (cfg, seed); early stop at the target and stall rule as in tuning."""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("file")
ap.add_argument("--lam", default="main")
ap.add_argument("--seeds", default="0,1")
ap.add_argument("--budget", type=float, default=100)
ap.add_argument("--target", type=float, default=1e-6)
ap.add_argument("--curve", action="store_true")
ap.add_argument("--full", action="store_true")
ap.add_argument("--engine", default="_acc_tas")
a = ap.parse_args()
eng = __import__(a.engine)
BASE = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
        "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
        "rho_pow": 1.0}
RUN = getattr(eng, "run_tas", None) or eng.run_curv
if a.engine.endswith("curv"):
    import adam_curv_psi
    BASE = dict(adam_curv_psi.FIXED)
prob = core.load_problem(a.dataset, lam=a.lam)
prob.b = 128
seeds = [int(s) for s in a.seeds.split(",")]


def one(task):
    opts, cfg, s = task
    rec = core.Recorder(prob, budget=a.budget, stop_gap=0.0 if a.full else a.target, stall=not a.full)
    try:
        with np.errstate(all="ignore"):
            RUN(prob, cfg, s, rec, opts)
    except (FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as e:
        rec.status = "diverged"
    rec.finish()
    p = core.passes_to(rec.points, a.target, a.budget)
    hit = None
    if p is not None:
        hit = p + [q[3] for q in rec.points if q[0] == p][0]
    L = getattr(eng, "LAST", {})
    th = L.get("thetas")
    return (hit, rec.points[-1][2], min(q[2] for q in rec.points), rec.elapsed,
            L.get("restarts") if not th else "th" + ",".join("%.2f" % x for x in th[:12]), L.get("beta_mean"),
            " ".join(f"{q[0]:.0f}:{q[2]:.0e}" for q in rec.points[1:] if q[0] >= 8 and q[0] % 4 == 0 or q[0] in (2, 4, 6)))


jobs = []
for line in open(a.file):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    label, o, c = [x.strip() for x in line.split("|")]
    opts = dict(BASE, **json.loads(o))
    cfg0 = json.loads(c)
    keys = [k for k, v in cfg0.items() if isinstance(v, list)]
    for combo in itertools.product(*[cfg0[k] for k in keys]):
        cfg = dict(cfg0, **dict(zip(keys, combo)))
        jobs.append((label, opts, cfg))
print(f"# {a.dataset} lam {a.lam}: n = {prob.n}, d = {prob.d}, K = {prob.K}; seeds {seeds}, budget {a.budget:g}, "
      f"target {a.target:g}; one run per (cfg, seed); {len(jobs)} configurations", flush=True)
tasks = [(o, c, s) for (_, o, c) in jobs for s in seeds]
with mp.Pool(len(os.sched_getaffinity(0))) as pool:
    it = pool.imap(one, tasks, chunksize=1)
    for i, (label, o, c) in enumerate(jobs):
        r = [next(it) for _ in seeds]
        cs = json.dumps({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in c.items()})
        print(f"{label:<30} {cs:<36} passes {'/'.join('-' if x[0] is None else '%.1f' % x[0] for x in r):<11} "
              f"final {'/'.join('%.1e' % x[1] for x in r)} min {'/'.join('%.1e' % x[2] for x in r)} "
              f"s {'/'.join('%.0f' % x[3] for x in r)} rst {'/'.join(str(x[4]) for x in r)} "
              f"bmean {'/'.join('-' if x[5] is None else '%.3f' % x[5] for x in r)}", flush=True)
        if a.curve:
            for sd, x in zip(seeds, r):
                print(f"      seed {sd}: {x[6]}")
