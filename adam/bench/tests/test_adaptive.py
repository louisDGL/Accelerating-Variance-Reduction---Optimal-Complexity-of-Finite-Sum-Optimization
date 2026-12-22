#!/usr/bin/env python3
"""Tests of the "adaptive" group of baselines (cov_saga, adamsaga, table_adam, scaled_lsvrg, adam, sgd).

(1) Protocol tuning without writing any result file: for each method and each dataset (phishing, pendigits; scaled
    track, main lam, b = 128) the 24-configuration search of run.py tune (coarse scan, one edge extension, refinement,
    tuning seeds 0 and 1, early-stopped) is run with run.py's own functions, then the selected configuration on the
    reporting seeds 10-14 (full budget). Passes: every selected configuration must reach 1e-6 (1e-3 for adam and sgd,
    the only target they are compared on) on at least 3 of the 5 seeds. The default track (methods with a default
    rule) is run too and printed, without a pass/fail criterion.
(2) --mnist: reproduction of the stored n3 runs (adam/results/n3_mnist.json) on MNIST: cov_saga at n3's selection
    (lr, delta) = (8.192, 1.6) and table_adam at (lr_0, q) = (0.016, 0.75), seeds 10-14, passes to the paper's absolute
    gap 1e-6 against n3's per-seed values (recorded at the same checkpoints). Passes if every seed is within one
    checkpoint (one pass) of n3.

Usage (repository root; uses a pool of len(os.sched_getaffinity(0)) workers: run it through the cluster helper):
  python3 adam/tools/cluster.py run -c 16 -t 9 -- python3 adam/bench/tests/test_adaptive.py [--mnist]
        [--methods cov_saga,adamsaga] [--datasets phishing,pendigits] [--out FILE.json]
Prints a table; --out writes the same numbers as JSON (give a temporary path: nothing is written by default)."""
import argparse
import importlib.util
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_run", BENCH / "run.py")
run = importlib.util.module_from_spec(_spec)
sys.modules["bench_run"] = run                    # so that the pool can pickle run._work by reference (fork)
_spec.loader.exec_module(run)                     # sets one BLAS thread per process, defines the tuning functions
core = run.core

METHODS = ("cov_saga", "adamsaga", "table_adam", "scaled_lsvrg", "adam", "sgd")
N3_STORED = {"cov_saga": ("cov-SAGA", {"lr": 8.192, "delta": 1.6}),
             "table_adam": ("Adam(0.7,0.7)", {"lr": 0.016, "q": 0.75})}


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def tune_cell(prob, mod, workers):
    """The search of run.py cmd_tune (same grids, seeds, early stopping and score), returning the selected
    configuration and the number of configurations run."""
    spec = mod.SPEC
    target = run.selection_target(spec)
    axes = [run.Axis(k, h, prob) for k, h in spec["hypers"].items()]
    run.G["prob"], run.G["mod"] = prob, mod
    pool = Pool(workers) if workers > 1 else None
    tried = []

    def stage(pts):
        cfgs = [{a.name: a.at(e) for a, e in zip(axes, p)} for p in pts]
        res = run.run_tasks(pool, [(c, s, "tune") for c in cfgs for s in run.TUNE_SEEDS])
        k = len(run.TUNE_SEEDS)
        out = [{"cfg": c, "point": p, "key": run.score(res[i * k:(i + 1) * k], target, core.BUDGET)}
               for i, (p, c) in enumerate(zip(pts, cfgs))]
        tried.extend(out)
        return out

    coarse = stage(run.coarse_grid(axes))
    best = min(coarse, key=lambda c: c["key"])
    ext_pts = run.extension_grid(axes, tuple(best["point"]))
    ext = stage(ext_pts) if ext_pts else []
    best = min(coarse + ext, key=lambda c: c["key"])
    stage(run.refine_grid(axes, tuple(best["point"])))
    sel = min(tried, key=lambda c: c["key"])
    edge = {a.name: bool(sel["point"][i] in (min(c["point"][i] for c in tried), max(c["point"][i] for c in tried)))
            for i, a in enumerate(axes)}
    reports = run.run_tasks(pool, [(sel["cfg"], s, "report") for s in run.SEEDS])
    default = None
    if spec.get("default") is not None:
        default = run.run_tasks(pool, [(None, s, "report") for s in run.SEEDS])
    if pool is not None:
        pool.close()
    return {"centres": {a.name: a.center for a in axes}, "configurations": len(tried), "extension": len(ext),
            "selected": sel["cfg"], "selected_key": list(sel["key"]), "at_edge": edge, "reports": reports,
            "default": default, "target": target}


def summary_line(runs, targets):
    s = run.summarize(runs, targets)
    return s, "; ".join(f"{t}: {v['passes_median']} {v['passes_range']} [{v['reached']}/{v['seeds']}]"
                        for t, v in s.items())


def part_tuning(args, out):
    ok = True
    for dataset in args.datasets.split(","):
        prob = core.load_problem(dataset, "main", "scaled")
        prob.b = 128
        for name in args.methods.split(","):
            mod = run.load_method(name)
            if mod.SPEC.get("needs_dense") and prob.sparse:
                continue
            t0 = time.time()
            r = tune_cell(prob, mod, args.workers)
            ts = run.allowed_targets(prob, mod.SPEC)
            s, line = summary_line(r["reports"], ts)
            need = run.selection_target(mod.SPEC)
            passed = s[f"{need:g}"]["reached"] >= 3
            ok &= passed
            cell = {"dataset": dataset, "method": name, "centres": r["centres"], "selected": r["selected"],
                    "configurations": r["configurations"], "extension": r["extension"], "at_edge": r["at_edge"],
                    "tuned": s, "passed": passed, "seconds": round(time.time() - t0, 1)}
            log(f"{name:13s} {dataset:9s} selected {r['selected']} ({r['configurations']} configs, ext "
                f"{r['extension']}, at edge {r['at_edge']}): {line}  -> {'PASS' if passed else 'FAIL'}")
            if r["default"] is not None:
                ds, dline = summary_line(r["default"], ts)
                cell["default"] = ds
                cell["default_cfg"] = r["default"][0]["cfg"]
                log(f"{'':13s} {dataset:9s} default {r['default'][0]['cfg']}: {dline}")
            out["tuning"].append(cell)
    return ok


def _mnist_work(task):
    name, cfg, seed, stop = task
    mod = run.load_method(name)
    r = run.execute(run.G["prob"], mod, cfg, seed, budget=65, stop_gap=stop)
    rec = r.pop("_rec")
    return {"name": name, "seed": seed, "passes_to": core.passes_to(rec.points, stop, 65), "status": r["status"]}


def part_mnist(args, out):
    prob = core.load_problem("mnist")
    prob.b = 128
    rel = 1e-6 / (prob.f0 - prob.fref)               # the paper's absolute gap 1e-6 as a relative gap
    n3 = json.loads((core.ROOT / "adam" / "results" / "n3_mnist.json").read_text())["summary"]
    run.G["prob"] = prob
    tasks = [(name, cfg, s, rel) for name, (_, cfg) in N3_STORED.items() for s in run.SEEDS]
    with Pool(min(args.workers, len(tasks))) as pool:
        res = pool.map(_mnist_work, tasks, chunksize=1)
    ok = True
    for name, (fam, cfg) in N3_STORED.items():
        mine = [r["passes_to"] for r in res if r["name"] == name]
        theirs = n3[fam]["passes_to_1e-06"]["per_seed"]
        good = all(a is not None and b is not None and abs(a - b) <= 1.01 for a, b in zip(mine, theirs))
        ok &= good
        log(f"MNIST {name} {cfg}: passes to absolute 1e-6, harness {[None if a is None else round(a, 2) for a in mine]}"
            f" vs n3 {[round(b, 2) for b in theirs]} -> {'PASS' if good else 'FAIL'}")
        out["mnist"].append({"method": name, "cfg": cfg, "harness": mine, "n3": theirs, "passed": good})
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--datasets", default="phishing,pendigits")
    ap.add_argument("--mnist", action="store_true")
    ap.add_argument("--no-tuning", action="store_true")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = {"tuning": [], "mnist": []}
    ok = True
    if not args.no_tuning:
        ok &= part_tuning(args, out)
    if args.mnist:
        ok &= part_mnist(args, out)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    log("ALL PASSED" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
