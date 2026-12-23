"""Robustness on seeds 2..9 (design seeds) of the cooldown laws on one dataset: geo vs gate vs ctrl."""
import os, sys, json
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P
V = dict(algo="soap", est="visit", order="rr", gauge=True, eps=1e-8, freq=10, bias=True, rotate=True, beta1=0.9,
         full_threshold=600, beta2_frac=0.25, engine=3)
def task(a):
    nm, opts, ds, cfg, s = a
    prob = P.prob_of(ds)
    r = P.R.execute(prob, P.Mod(nm, opts), dict(cfg), s, stop_gap=1e-6, stall=False)
    pts = r["points"]
    f6 = next((p[0] for p in pts if p[2] <= 1e-6), None)
    return (nm, ds, cfg, s, f6, min(p[2] for p in pts))
ds = sys.argv[1]
cfgs = json.loads(sys.argv[2])
tasks = []
for nm, sched, th in (("geo", "geo", 0.3), ("gate30", "gate", 0.3), ("gate20", "gate", 0.2), ("ctrl30", "ctrl", 0.3)):
    for cfg in cfgs:
        for s in range(2, 10):
            tasks.append((nm, dict(V, sched=sched, theta=th), ds, cfg, s))
with Pool(len(os.sched_getaffinity(0))) as pool:
    res = pool.map(task, tasks)
from collections import defaultdict
agg = defaultdict(list)
for nm, d, cfg, s, f6, mg in res:
    agg[(nm, json.dumps(cfg))].append((s, f6, mg))
for k, v in sorted(agg.items()):
    v.sort()
    reach = [x[1] for x in v if x[1] is not None]
    print(k, "reach %d/8" % len(reach), "passes", [x[1] for x in v], "worst min gap %.1e" % max(x[2] for x in v))
