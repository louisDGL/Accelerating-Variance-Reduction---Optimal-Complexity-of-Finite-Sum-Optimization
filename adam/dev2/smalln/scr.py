"""Screen on the small instances. python3 work/scr.py --methods a,b --inst x,y --seeds 0,1 [--grid 8] [--set k=v,...] [--lrs 0.1,0.2] --out FILE
Figure of a run: passes + matrix passes at the first checkpoint of the registered grid with gap <= 1e-6 (reg), and the
same on a grid of 1/8 pass (fine). Per method: the lr of smallest mean fine figure over the seeds."""
import os, sys, argparse, json, time, itertools, numpy as np
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "work"))
import core, run, inst
REG = core.checkpoint_grid(100)
FINE = [1.0 + i / 8 for i in range(57)] + [8.25 + .25 * i for i in range(48)] + list(range(20, 101))
class Rec(core.Recorder):
    def __init__(self, prob, stop, budget=60, tmax=100):
        super().__init__(prob, budget=budget, stop_gap=stop)
        self._grid = [c * prob.n for c in FINE if c <= budget]; self.tw = time.perf_counter(); self.tmax = tmax
    def after_update(self, W):
        super().after_update(W)
        if time.perf_counter() - self.tw > self.tmax: self.stop = True; self.status = "timeout"
PR = {}
def getp(k):
    if k not in PR:
        PR.clear(); PR[k] = inst.load(k) if k in inst.names() else core.load_problem(k)   # full/ datasets by name
    return PR[k]
def grid(spec, prob, ng):
    ax = []
    for i, (h, s) in enumerate(spec["hypers"].items()):
        c = s["center"](prob) if callable(s["center"]) else s["center"]
        if len(spec["hypers"]) == 1:
            r = 2.0; ks = [k - (ng - 1) / 2 for k in range(ng)]
        else:
            r = s.get("ratio", 4 if s["kind"] == "log" else 2); ks = [-1.5, -.5, .5, 1.5] if i == 0 else [-1, 0, 1]
        ax.append([(h, c * r ** k if s["kind"] == "log" else 1 - (1 - c) * r ** k) for k in ks])
    return [dict(c) for c in itertools.product(*ax)]
def fig(pts, tgt=1e-6, g=REG):
    k = 0
    for p in pts[1:]:
        due = False
        while k < len(g) and p[0] >= g[k]: k += 1; due = True
        if due and p[2] <= tgt: return p[0] + p[3]
    p = pts[-1]                                   # stopped between two checkpoints of the registered grid: the next one
    if p[2] <= tgt and k < len(g) and len(pts) > 1: return max(p[0], g[k]) + p[3]
    return np.inf
def work(t):
    k, m, cfg, seed, stop = t
    pr = getp(k); mod = run.load_method(m)
    rec = Rec(pr, stop); err = ""
    try:
        with np.errstate(all="ignore"): mod.run(pr, dict(cfg), seed, rec)
    except Exception as e: err = repr(e)[:90]
    rec.finish()
    P = rec.points
    return k, m, json.dumps(cfg), seed, fig(P), fig(P, g=FINE), [round(p[0], 3) for p in P], [float(p[2]) for p in P], [round(p[3], 3) for p in P], rec.elapsed, err or rec.status
def cost_at(r, g):
    for p, q, mm in zip(r[6], r[7], r[8]):
        if q <= g: return p + mm
    return np.inf
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--methods"); a.add_argument("--inst", default="all"); a.add_argument("--seeds", default="0,1")
    a.add_argument("--grid", type=int, default=8); a.add_argument("--lrs", default=""); a.add_argument("--set", action="append", default=[]); a.add_argument("--out", default=""); a.add_argument("--stop", type=float, default=1e-6); a.add_argument("--all", action="store_true")
    a = a.parse_args(); ins = inst.names() if a.inst == "all" else [k for k in inst.names() if k[:5] != "mnist"] if a.inst == "nomnist" else a.inst.split(","); seeds = [int(s) for s in a.seeds.split(",")]
    sets = [json.loads(s) for s in a.set] or [{}]
    tasks = []
    for k in ins:
        pr = getp(k)
        for m in a.methods.split(","):
            sp = run.load_method(m).SPEC
            if sp.get("needs_dense") and pr.sparse: continue
            if sp["fixed"].get("binary_only") and pr.K > 2: continue
            cf = grid(sp, pr, a.grid) if sp["hypers"] else [{}]
            if a.lrs and "lr" in sp["hypers"] and len(sp["hypers"]) == 1: cf = [{"lr": float(x)} for x in a.lrs.split(",")]
            tasks += [(k, m, dict(c, **s), sd, a.stop) for c in cf for s in sets for sd in seeds]
    PR.clear(); t0 = time.time(); res = []
    from collections import defaultdict
    def lab(m, c):
        c = json.loads(c); return m + "".join(f" {x[1:]}={y}" for x, y in c.items() if x[0] == "_")
    def show(k, rs):
        by = defaultdict(list)
        for r in rs: by[(r[1], r[2])].append(r)
        print(f"## {k}  [{time.time()-t0:.0f} s]", sorted({r[10] for r in rs if "rror" in r[10] or "timeout" in r[10]})[:4])
        for l in sorted({lab(*c) for c in by}):
            c = [(np.mean([r[5] for r in v]), np.mean([min(r[7]) for r in v]), kk, v) for kk, v in by.items() if lab(*kk) == l]
            c.sort(key=lambda x: (x[0], x[1])); b = c[0]; v = b[3]; cc = json.loads(b[2][1])
            nm = " ".join(f"{x}={y:.3g}" for x, y in cc.items() if x[0] != "_"); sec = np.mean([r[9] for r in v])
            fr = f"{np.mean([r[4] for r in v]):6.2f} ({b[0]:6.2f}; {np.mean([cost_at(r, 1e-3) for r in v]):5.2f}; {np.mean([cost_at(r, 1e-9) for r in v]):5.2f})" if np.isfinite(b[0]) else f"  fail (gap {b[1]:.0e})      "
            mp = np.mean([r[8][-1] / max(r[6][-1], 1e-9) for r in v])
            near = [f"{np.mean([r[5] for r in x[3]]):.1f}" for x in sorted(c, key=lambda x: json.loads(x[2][1]).get("lr", 0))] if a.all else []
            print(f"  {l:46s} {fr} {nm} {sec:.1f}s mp/p={mp:.2f} |", " ".join(near), flush=True)
    print("figure = passes + matrix passes to 1e-6 on the registered grid (fine grid; to 1e-3; to 1e-9 if run) best lr by mean fine figure | all lrs", flush=True)
    cur = []
    with Pool(len(os.sched_getaffinity(0))) as p:
        for t, r in zip(tasks, p.imap(work, tasks, chunksize=1)):
            if cur and cur[-1][0] != r[0]:
                show(cur[-1][0], cur); cur = []
            cur.append(r); res.append(r)
    show(cur[-1][0], cur)
    if a.out: json.dump(res, open(os.path.join(ROOT, "work", a.out), "w"))
