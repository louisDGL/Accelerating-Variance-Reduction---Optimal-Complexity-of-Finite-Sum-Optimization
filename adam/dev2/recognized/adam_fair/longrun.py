"""Diagnostic outside the protocol (budget 500 passes instead of 100): does Adam reach 1e-6 when it is given five times the passes? Random permutations,
step lr q^passes, lr = m x the step selected for adam_exp (m = 1/2, 1, 2), q in {0.96, 0.975, 0.985}; seeds 0 and 1; 18 runs per dataset.
python3 work/longrun.py OUT.json dataset..."""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import json, sys
from multiprocessing import Pool
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/tools")
import core, run
G = {}
def work(a):
    lr, q, s = a
    p = run.execute(G["p"], G["m"], {"lr": lr, "q": q}, s, budget=500, stop_gap=1e-6)["_rec"].points
    return {"lr": lr, "q": q, "seed": s, "best_gap": min(x[2] for x in p), "p3": core.passes_to(p, 1e-3, 500), "p6": core.passes_to(p, 1e-6, 500), "s6": core.passes_to(p, 1e-6, 500, col=1), "s": p[-1][1], "passes": p[-1][0]}
out = {}
for d in sys.argv[2:]:
    G["p"] = core.load_problem(d, "main", "scaled"); G["p"].b = 128; G["m"] = run.load_method("adam_exp_rr")
    lr = json.load(open(f"adam/results/bench/scaled/main/{d}/adam_exp.json"))["tuned"]["selected"]["lr"]
    with Pool(len(os.sched_getaffinity(0))) as pool:
        r = pool.map(work, [(lr * m, q, s) for m in (.5, 1, 2) for q in (.96, .975, .985) for s in (0, 1)], chunksize=1)
    out[d] = r; json.dump(out, open(sys.argv[1], "w"), indent=1)
    cells = {}
    for x in r: cells.setdefault((x["lr"], x["q"]), []).append(x)
    best = min(cells, key=lambda c: max(x["best_gap"] for x in cells[c]) if any(x["p6"] is None for x in cells[c]) else -1 / max(x["p6"] for x in cells[c]))
    print(d, "best (lr, q)", best, "gaps", [f"{x['best_gap']:.2e}" for x in cells[best]], "passes to 1e-6", [x["p6"] for x in cells[best]], "seconds (pool)", [x["s6"] for x in cells[best]], "s of the run", [round(x["s"], 2) for x in cells[best]], flush=True)
