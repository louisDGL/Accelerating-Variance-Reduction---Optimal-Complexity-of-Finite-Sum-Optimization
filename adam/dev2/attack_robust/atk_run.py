#!/usr/bin/env python3
"""Robustness attack of the second round (lineage attack_robust): rerun SELECTED configurations outside the exact
setting of the scoreboard, candidates and published methods alike, one job per group of datasets.

  python3 work/atk_run.py --datasets d1,d2 [--phases fresh,time,b512,b32] [--plan work/plan.json]

For each dataset (plan written by work/atk_plan.py from the stored cells: selected configuration of every method):
  fresh : b = 128, seeds 20 to 39 (seeds 20 to 24 only for a cell that reaches 1e-6 on 0 of its reporting seeds);
  time  : seed 20, stop at 1e-6, three repetitions one after the other in ONE process (no pool): loop seconds;
  b512, b32 : the same selected configuration (tuned at b = 128) at another batch size, seeds 20 to 29.
Every run is run.execute of the harness (budget 100 passes, stop at the smallest reportable target, 1e-9).
Methods: the candidates of the plan and the published methods chosen by `chosen_published` (the three best at 1e-6
on the reporting seeds and the best at 1e-9). Output: work/res/<dataset>__<phase>.json (private copy only).
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "adam" / "bench"))
import numpy as np   # noqa: E402
import core          # noqa: E402
import run as R      # noqa: E402

G = {}
MODS = {}
TARGETS = (1e-3, 1e-6, 1e-9)


def chosen_published(P, n6=3):
    pubs = [c for c in P["pub"].values() if c["reach6"] and c["fig6"] is not None]
    pubs.sort(key=lambda c: c["fig6"])
    names = [c["method"] for c in pubs[:n6]]
    p9 = [c for c in P["pub"].values() if c["reach9"] and c["fig9"] is not None]
    if p9:
        b9 = min(p9, key=lambda c: c["fig9"])["method"]
        if b9 not in names:
            names.append(b9)
    return names


def mod_of(name):
    if name not in MODS:
        MODS[name] = R.load_method(name)
    return MODS[name]


def hit(points, target):
    for p in points:
        if p[0] > 100 + 1e-9:
            break
        g = R.num(p[2])
        if g is not None and np.isfinite(g) and g <= target:
            return [float(p[0]), float(R.num(p[3]) or 0.0), float(R.num(p[1]))]
    return None


def work(task):
    method, cfg, seed, stop = task
    prob = G["prob"]
    t0 = time.perf_counter()
    try:
        r = R.execute(prob, mod_of(method), cfg, seed, stop_gap=stop)
    except Exception as e:                      # a bug of a method at another batch size is a result, not a crash
        return {"method": method, "seed": seed, "b": prob.b, "error": f"{type(e).__name__}: {e}"[:300]}
    r.pop("_rec")
    out = {"method": method, "seed": seed, "b": prob.b, "cfg": r["cfg"], "status": r["status"],
           "passes": r["passes"], "matrix": r["matrix_passes"], "seconds": r["seconds"],
           "final_gap": r["final_gap_full"], "updates": r["updates"], "wall": round(time.perf_counter() - t0, 2),
           "left6": bool(R.left_after(r, 1e-6)), "left9": bool(R.left_after(r, 1e-9)),
           "points": r["points"]}
    for t in TARGETS:
        out[f"hit{t:g}"] = hit(r["points"], t)
    return out


def phase_tasks(P, phase):
    pubs = chosen_published(P)
    tasks = []
    if phase == "fresh":
        for m, c in list(P["cands"].items()) + [(m, P["pub"][m]) for m in pubs]:
            seeds = range(20, 40) if c["k6"] > 0 else range(20, 25)
            tasks += [(m, c["cfg"], s, None) for s in seeds]
    elif phase in ("b32", "b512"):
        for m, c in list(P["cands"].items()) + [(m, P["pub"][m]) for m in pubs[:2]]:
            if c["k6"] >= 0.6 * c["n"]:
                tasks += [(m, c["cfg"], s, None) for s in range(20, 30)]
    elif phase == "time":
        for m, c in list(P["cands"].items()) + [(m, P["pub"][m]) for m in pubs]:
            if c["k6"] >= 0.6 * c["n"]:
                tasks += [(m, c["cfg"], 20, 1e-6)] * 3
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--phases", default="fresh,time,b512,b32")
    ap.add_argument("--plan", default=str(HERE / "work" / "plan.json"))
    ap.add_argument("--lam", default="main")
    ap.add_argument("--tag", default="")
    ap.add_argument("--only-methods", default="", help="restrict the runs to these methods (supplementary jobs)")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    out_dir = HERE / "work" / "res"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = len(os.sched_getaffinity(0))
    for phase in a.phases.split(","):
        for ds in a.datasets.split(","):
            P = plan[ds]
            tasks = phase_tasks(P, phase)
            if a.only_methods:
                tasks = [t for t in tasks if t[0] in a.only_methods.split(",")]
            if not tasks:
                continue
            prob = core.load_problem(ds, a.lam, "scaled")
            prob.b = {"b32": 32, "b512": 512}.get(phase, 128)
            G["prob"] = prob
            t0 = time.time()
            if phase == "time":
                res = [work(t) for t in tasks]
            else:
                # longest first is unknown: interleave the methods so that the slow ones do not end together
                tasks.sort(key=lambda t: (t[2], t[0]))
                with mp.get_context("fork").Pool(workers) as pool:
                    res = list(pool.imap_unordered(work, tasks, chunksize=1))
            res.sort(key=lambda r: (r["method"], r["seed"]))
            f = out_dir / f"{ds}__{phase}{a.tag}.json"
            f.write_text(json.dumps({"dataset": ds, "lam": a.lam, "phase": phase, "b": prob.b, "workers": workers,
                                     "pool": phase != "time", "runs": res}))
            print(f"{ds} {phase}: {len(res)} runs in {time.time() - t0:.0f} s "
                  f"({sum('error' in r for r in res)} errors) -> work/res/{f.name}", flush=True)


if __name__ == "__main__":
    main()
