#!/usr/bin/env python3
"""Critic of design "matrix" (WP-SAGA-Muon): reproduction, a finer tuning of the strongest baseline, a heavy-ball
baseline, and scope checks (another batch size, another ridge, a longer horizon, new seeds).

Reads the designer's harness adam/experiments/proto_matrix.py (imported, read only: same problem, same loop, same
seeds, same pass counting) and its stored selections in adam/results/proto_matrix.json. Writes NO file: every job
prints its numbers and a final line "RESULT_JSON {...}" to stdout (the cluster helper's log); `report` parses those
logs (adam/results/logs/cm-*.log).

Usage (repository root; heavy parts through the cluster helper):
  python3 adam/experiments/critic_matrix.py headline --workers N  # selected configs rerun on seeds 10-14 and NEW
                                                                   # seeds 20-24, to 1e-10; finer (lr, delta) grid
                                                                   # for covariance-metric SAGA (dense, rank 32)
  python3 adam/experiments/critic_matrix.py hb --workers N        # heavy-ball rank-32 covariance-metric SAGA,
                                                                   # same protocol shape and budget as the design
  python3 adam/experiments/critic_matrix.py scope --b 64 --workers N        # the designer's protocol at b = 64
  python3 adam/experiments/critic_matrix.py scope --lam 1e-3 --workers N    # ... at lam = 1e-3 (L-BFGS reference)
  python3 adam/experiments/critic_matrix.py report
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adam" / "experiments"))
import proto_matrix as pm  # noqa: E402  (designer's harness, read only)

NEW_SEEDS = (20, 21, 22, 23, 24)
LEVELS = (1e-6, 1e-8, 1e-10)


def first_hit(pts, level):
    return next((p[0] for p in pts if p[1] <= level), None)


def summarize(runs):
    out = {}
    for lv in LEVELS:
        hits = [first_hit(r["pts"], lv) for r in runs]
        ok = [h for h in hits if h is not None]
        out[f"{lv:g}"] = {"hits": [None if h is None else round(h, 2) for h in hits],
                          "median": float(np.median(ok)) if len(ok) >= 3 else None, "reached": len(ok)}
    out["final"] = [float(f"{r['final']:.3g}") for r in runs]
    out["status"] = sorted(set(r["status"] for r in runs))
    return out


# ------------------------------------------------------------------ heavy-ball covariance-metric SAGA (own loop)
def run_hb(cfg, seed, passes, stop_level=None):
    """Same loop as proto_matrix.run for metric 'covr' (r = 32, m = 4000), linear step, fresh permutation per pass,
    plus heavy-ball momentum: V <- beta V + lr omega M;  W <- W - V.  Same seeds -> same permutations and sketch."""
    P = pm.G["P"]
    X, n, d, K, lam, b = P.X, P.n, P.d, P.K, P.lam, P.b
    ss = np.random.SeedSequence(seed).spawn(2)
    draw, rng_m = np.random.default_rng(ss[0]), np.random.default_rng(ss[1])
    W = np.zeros((K, d))
    R = P.resid(X @ W.T)
    mean = R.T @ X / n
    met = pm.Metric(P, pm.FAMILIES["cov32-SAGA/perm"], cfg, rng_m, False)
    met.setup(R)
    lr, beta = cfg["lr"], cfg["beta"]
    Vel = np.zeros_like(W)
    v0 = P.value(W)
    pts, mark, status = [[1.0, v0]], None, "complete"
    grads, ck, ptr, perm = n, 1.5 * n, n, None
    while True:
        if ptr >= n:
            perm, ptr = draw.permutation(n), 0
        idx = perm[ptr:ptr + b]
        ptr += b
        nb = len(idx)
        if grads + nb > passes * n:
            break
        Xb = X[idx]
        cur = P.resid(Xb @ W.T, idx)
        dlt = (cur - R[idx]).T @ Xb
        omega = mean + lam * W + dlt / nb
        Vel *= beta
        Vel += lr * met.apply(omega)
        W -= Vel
        mean += dlt / n
        R[idx] = cur
        grads += nb
        at_mark = grads == pm.MARK * n
        if at_mark or grads >= ck:
            v = P.value(W)
            if at_mark:
                mark = v
            if grads >= ck:
                pts.append([grads / n, v])
                while grads >= ck:
                    ck += n / 2
            if not np.isfinite(v) or v > 10 * max(v0, 1.0):
                status = "diverged"
                break
            if passes <= pm.MARK and mark is not None:
                break
            if stop_level is not None and v <= stop_level:
                break
    if status == "diverged" and mark is None:
        mark = float("inf")
    return {"pts": pts, "mark": mark, "status": status, "final": pts[-1][1]}


def task_hb(t):
    cfg, seed, passes, stop = t
    with np.errstate(all="ignore"):
        try:
            return run_hb(cfg, seed, passes, stop)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as e:
            return {"pts": [], "mark": float("inf"), "status": "error: " + type(e).__name__, "final": float("inf")}


def task_pm(t):
    """(family, cfg, seed, passes, stop_level or None) through the designer's loop."""
    fam, cfg, seed, passes, stop = t
    pm.TARGET = stop if stop is not None else pm.TARGET
    with np.errstate(all="ignore"):
        try:
            return pm.run(pm.FAMILIES[fam], cfg, seed, passes, early=True, stop=stop is not None)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as e:
            return {"pts": [], "mark": float("inf"), "status": "error: " + type(e).__name__, "final": float("inf")}


def score(runs, floor):
    vals = [r["mark"] if r["mark"] is not None and np.isfinite(r["mark"]) else float("inf") for r in runs]
    return max(float(np.median(vals)), floor)


def setup_data(name, b):
    """Another LIBSVM multiclass set already on disk (adam/data/<name>.npz, fetched by another agent; read as plain
    arrays): same model (ridge softmax, lam = 1e-4, W_0 = 0, budget 65 passes, gap 1e-6 to an L-BFGS reference).
    P.name is set to 'usps' only so that pm.second() uses the same damping grid as on MNIST, digits and USPS."""
    with np.load(ROOT / "adam" / "data" / f"{name}.npz", allow_pickle=False) as dd:
        X, y = dd["X"].astype(np.float64), dd["y"].astype(np.int64)
    if name == "pendigits":
        X = X / 100.0
    K = int(y.max()) + 1
    P = pm.Prob("usps", X, y, K, 1e-4, "softmax", b, 65)
    t0 = time.time()
    P.fref, cert, its = pm.lbfgs_ref(P, maxiter=30000)
    P.floor = 2 * cert
    P.cost["reference"] = {"data": name, "objective": P.fref, "gap_certificate": cert, "lbfgs_iterations": its,
                           "seconds": time.time() - t0}
    print(f"{name}: n={P.n} d={P.d} K={K} b={b}; L-BFGS F={P.fref:.15g}, certificate {cert:.2e}, {its} it.", flush=True)
    pm.G["P"] = P
    h, V = np.linalg.eigh(P.X.T @ P.X / P.n)
    pm.G["cov_eig"] = (np.maximum(h, 0.0), V)
    return P


def setup_mnist(b=None, lam=None):
    P = pm.load("mnist")
    if b:
        P.b = b
    if lam:
        P.lam = lam
        t0 = time.time()
        P.fref, cert, its = pm.lbfgs_ref(P, maxiter=4000)
        P.floor = 2 * cert
        P.cost["reference"] = {"objective": P.fref, "gap_certificate": cert, "lbfgs_iterations": its,
                               "seconds": time.time() - t0}
        print(f"L-BFGS reference at lam={lam:g}: F={P.fref:.15g}, certificate {cert:.2e}, {its} iterations", flush=True)
    pm.G["P"] = P
    h, V = np.linalg.eigh(P.X.T @ P.X / P.n)
    pm.G["cov_eig"] = (np.maximum(h, 0.0), V)
    return P


def designer_selected():
    data = json.load(open(pm.OUT))
    return {f: r["selected"] for f, r in data["benchmarks"]["mnist"]["families"].items()}


def headline(args):
    t00 = time.time()
    P = setup_mnist(b=args.b or None, lam=args.lam or None)
    if args.lam or args.b:      # selections of the scope job at the same (b, lam), read from its log
        log = ROOT / "adam" / "results" / "logs" / f"cm-{'lam' if args.lam else 'b' + str(args.b)}.log"
        sc = next(json.loads(l[12:]) for l in open(log) if l.startswith("RESULT_JSON "))
        sel = {f: r["selected"] for f, r in sc["families"].items()}
        fams = ["cov32-auto/perm", "cov32-Muon/perm", "cov32-SAGA/perm"]
    else:
        sel = designer_selected()
        fams = ["cov32-auto@1/perm", "cov32-Muon/perm", "cov-auto/perm", "cov-Muon/perm", "cov32-SAGA/perm",
                "cov-SAGA/perm", "SAGA-Muon/perm"]
    seeds = pm.SEEDS + NEW_SEEDS
    out = {"rerun": {}, "fine": {}}
    with Pool(args.workers or len(os.sched_getaffinity(0))) as pool:
        # (1) finer grid around the selected point of covariance-metric SAGA (dense and rank 32), 16-pass rule
        grid = {}
        for f in [g for g in ("cov32-SAGA/perm", "cov-SAGA/perm") if g in sel]:
            c0 = sel[f]
            grid[f] = [{"lr": c0["lr"] * 2 ** (k / 4), "delta": c0["delta"] * 2 ** (j / 2)}
                       for k in range(-2, 3) for j in range(-2, 3)]
        tasks = [(f, c, s, 16.0, None) for f in grid for c in grid[f] for s in pm.TUNE_SEEDS]
        res = pool.map(task_pm, tasks, chunksize=1)
        tab = {}
        for (f, c, s, _, _), r in zip(tasks, res):
            tab.setdefault((f, json.dumps(c, sort_keys=True)), []).append(r)
        best = {}
        for (f, ck), runs in tab.items():
            sc = score(runs, P.floor)
            out["fine"].setdefault(f, {"grid": []})["grid"].append([json.loads(ck), sc])
            if f not in best or sc < best[f][1]:
                best[f] = (json.loads(ck), sc)
        for f in best:
            out["fine"][f]["selected"], out["fine"][f]["score"] = best[f]
            out["fine"][f]["designer_selected"] = sel[f]
            print(f"fine grid {f}: best {best[f][0]} score {best[f][1]:.3g} (designer: {sel[f]})", flush=True)
        print(f"[{time.time() - t00:.0f}s] fine grid done", flush=True)
        # (2) reruns to 1e-10 on seeds 10-14 and 20-24: designer's selections and the finer-grid selections
        cfgs = [(f, sel[f]) for f in fams] + [(f + " [fine]", best[f][0]) for f in best]
        tasks = [(f.replace(" [fine]", ""), c, s, 65.0, 1e-10) for f, c in cfgs for s in seeds]
        res = pool.map(task_pm, tasks, chunksize=1)
        for i, (f, c) in enumerate(cfgs):
            runs = res[i * len(seeds):(i + 1) * len(seeds)]
            out["rerun"][f] = {"cfg": c, "seeds_10_14": summarize(runs[:5]), "seeds_20_24": summarize(runs[5:])}
            a, bq = out["rerun"][f]["seeds_10_14"], out["rerun"][f]["seeds_20_24"]
            print(f"{f:28s} {json.dumps({k: float(f'{v:.4g}') for k, v in c.items()})}\n"
                  f"   seeds 10-14: 1e-6 {a['1e-06']['hits']} med {a['1e-06']['median']}; 1e-8 med {a['1e-08']['median']};"
                  f" 1e-10 med {a['1e-10']['median']} ({a['1e-10']['reached']}/5)\n"
                  f"   seeds 20-24: 1e-6 {bq['1e-06']['hits']} med {bq['1e-06']['median']}; 1e-8 med {bq['1e-08']['median']};"
                  f" 1e-10 med {bq['1e-10']['median']} ({bq['1e-10']['reached']}/5)", flush=True)
    out["seconds"] = time.time() - t00
    print("RESULT_JSON " + json.dumps({"job": "headline", "b": P.b, "lam": P.lam, **out}), flush=True)


def hb(args):
    t00 = time.time()
    P = setup_mnist(b=args.b or None)
    sel = designer_selected()
    delta = sel["cov32-SAGA/perm"]["delta"] if not args.b else args.delta
    BETAS = (0.5, 0.7, 0.8, 0.9, 0.95)
    LRS = (0.5, 1.0, 2.0, 4.0, 8.0)
    rec = {}
    with Pool(args.workers or len(os.sched_getaffinity(0))) as pool:
        def evaluate(cfgs):
            tasks = [(c, s, 16.0, None) for c in cfgs for s in pm.TUNE_SEEDS]
            res = pool.map(task_hb, tasks, chunksize=1)
            for i, c in enumerate(cfgs):
                rec[json.dumps(c, sort_keys=True)] = score(res[2 * i:2 * i + 2], P.floor)
        evaluate([{"lr": lr, "beta": be, "delta": delta} for lr in LRS for be in BETAS])
        for _ in range(2):                                   # extensions at an lr edge (same rule as the design)
            bc = json.loads(min(rec, key=rec.get))
            same = sorted(json.loads(k)["lr"] for k in rec if json.loads(k)["beta"] == bc["beta"])
            new = []
            if bc["lr"] == same[0]:
                new = [dict(bc, lr=bc["lr"] / 2 ** k) for k in (1, 2)]
            elif bc["lr"] == same[-1]:
                new = [dict(bc, lr=bc["lr"] * 2 ** k) for k in (1, 2)]
            new = [c for c in new if json.dumps(c, sort_keys=True) not in rec]
            if not new:
                break
            evaluate(new)
        bc = json.loads(min(rec, key=rec.get))               # refinement: lr x 2^(+-1/2), beta half-way to neighbours
        bi = BETAS.index(bc["beta"]) if bc["beta"] in BETAS else None
        nb = [] if bi is None else [round((BETAS[bi] + BETAS[j]) / 2, 4) for j in (bi - 1, bi + 1) if 0 <= j < len(BETAS)]
        if bi == len(BETAS) - 1:
            nb.append(0.975)
        new = [dict(bc, lr=bc["lr"] * s) for s in (2 ** -0.5, 2 ** 0.5)] + [dict(bc, beta=v) for v in nb]
        evaluate([c for c in new if json.dumps(c, sort_keys=True) not in rec])
        bc = json.loads(min(rec, key=rec.get))
        print(f"heavy-ball cov32-SAGA/perm (b={P.b}): {len(rec)} configurations; selected {bc} score {rec[json.dumps(bc, sort_keys=True)]:.3g}",
              flush=True)
        seeds = pm.SEEDS + NEW_SEEDS
        res = pool.map(task_hb, [(bc, s, 65.0, 1e-10) for s in seeds], chunksize=1)
    out = {"job": "hb", "b": P.b, "n_configs": len(rec), "selected": bc, "score": rec[json.dumps(bc, sort_keys=True)],
           "grid": [[json.loads(k), v] for k, v in sorted(rec.items(), key=lambda kv: kv[1])],
           "seeds_10_14": summarize(res[:5]), "seeds_20_24": summarize(res[5:]), "seconds": time.time() - t00}
    for k in ("seeds_10_14", "seeds_20_24"):
        a = out[k]
        print(f"   {k}: 1e-6 {a['1e-06']['hits']} med {a['1e-06']['median']}; 1e-8 med {a['1e-08']['median']}; "
              f"1e-10 med {a['1e-10']['median']} ({a['1e-10']['reached']}/5); final {a['final']}", flush=True)
    print("RESULT_JSON " + json.dumps(out), flush=True)


def scope(args):
    """The designer's full protocol (pm.tune: scan, ratio-2 grid, extensions, refinement, seeds 10-14 for 65 passes)
    for rank-32 covariance-metric SAGA and the two rank-32 design variants, on MNIST at another b or lam."""
    t00 = time.time()
    P = setup_data(args.data, args.b) if args.data else setup_mnist(b=args.b or None, lam=args.lam or None)
    pm.RULE[0] = "mark"
    names = args.fams.split(",") if args.fams else ["cov32-SAGA/perm", "cov32-Muon/perm", "cov32-auto/perm"]

    def log(msg):
        print(f"[scope b={P.b} lam={P.lam:g} {time.time() - t00:6.0f}s] {msg}", flush=True)
    log(f"{names}, n={P.n} d={P.d} K={P.K}")
    with Pool(args.workers or len(os.sched_getaffinity(0))) as pool:
        rec = pm.tune(names, pool, log)
    out = {"job": "scope", "data": args.data or "mnist", "b": P.b, "lam": P.lam, "cost": P.cost, "families": {}}
    for f, r in rec.items():
        c = r["confirm"]
        out["families"][f] = {"selected": r["selected"], "n_configs": r["n_configs"], "score": r["score"],
                              "passes_to_1e-6": c["passes_to_target"], "median": c["median_passes"],
                              "final_median": c["final_median"], "status": c["status"],
                              "trace": c.get("trace", [])[::2]}
        log(f"{f}: selected {r['selected']} -> 1e-6 at {c['passes_to_target']} (median {c['median_passes']}), "
            f"final median {c['final_median']:.2e}")
    out["seconds"] = time.time() - t00
    print("RESULT_JSON " + json.dumps(out), flush=True)


def gram_polar(self, M, nuc=False):
    """Polar factor on the gauge subspace from the (K-1) x (K-1) Gram matrix (softmax only; timing check)."""
    Bm = self.Q.T @ M
    h, E = np.linalg.eigh(Bm @ Bm.T)
    keep = h > 1e-30 * h[-1]
    E, h = E[:, keep], h[keep]
    out = self.Q @ ((E / np.sqrt(h)) @ (E.T @ Bm))
    return (out, float(np.sqrt(h).sum())) if nuc else out


def timing(args):
    """One process, one BLAS thread (run it alone on a node): microseconds per update (loop only) over 4 passes,
    seed 10, for the design and the tuned baselines; then the design with the Gram-form polar factor, timed and run
    to 1e-6 on seed 10 to check that the passes do not change."""
    P = setup_mnist()
    sel = designer_selected()
    cfgs = [("cov32-auto@1/perm", sel["cov32-auto@1/perm"]), ("cov32-Muon/perm", sel["cov32-Muon/perm"]),
            ("cov32-SAGA/perm", {"lr": 9.513656920021768, "delta": 1.4142135623730951}),
            ("cov32-SAGA/perm", sel["cov32-SAGA/perm"]), ("SAGA-Muon/perm", sel["SAGA-Muon/perm"])]
    out = {"job": "timing", "svd": {}, "gram": {}}
    for rep in range(2):
        for f, c in cfgs:
            r = pm.run(pm.FAMILIES[f], c, 10, 4.0, early=False)
            out["svd"].setdefault(f + json.dumps(c, sort_keys=True), []).append(1e6 * r["sec_upd"])
    pm.Prob.polar = gram_polar
    for rep in range(2):
        for f, c in cfgs[:2] + cfgs[4:]:
            r = pm.run(pm.FAMILIES[f], c, 10, 4.0, early=False)
            out["gram"].setdefault(f + json.dumps(c, sort_keys=True), []).append(1e6 * r["sec_upd"])
    pm.TARGET = 1e-6
    for f, c in cfgs[:2]:
        r = pm.run(pm.FAMILIES[f], c, 10, 65.0, early=True, stop=True)
        out["gram"][f + " passes to 1e-6 (seed 10)"] = r["hit"]
    for k in ("svd", "gram"):
        for f, v in out[k].items():
            print(f"{k:5s} {f:70s} {v}", flush=True)
    print("RESULT_JSON " + json.dumps(out), flush=True)


def report(_):
    for path in sorted(glob.glob(str(ROOT / "adam" / "results" / "logs" / "cm-*.log"))):
        for line in open(path):
            if line.startswith("RESULT_JSON "):
                d = json.loads(line[len("RESULT_JSON "):])
                print(f"\n== {os.path.basename(path)}: job {d['job']}")
                if d["job"] == "headline":
                    for f, r in d["fine"].items():
                        print(f"  finer grid {f}: designer {r['designer_selected']} -> {r['selected']} (score {r['score']:.3g})")
                    for f, r in d["rerun"].items():
                        a, b = r["seeds_10_14"], r["seeds_20_24"]
                        print(f"  {f:28s} 1e-6: {a['1e-06']['median']} / {b['1e-06']['median']}   1e-8: {a['1e-08']['median']}"
                              f" / {b['1e-08']['median']}   1e-10: {a['1e-10']['median']} / {b['1e-10']['median']}"
                              f"   (seeds 10-14 / 20-24)")
                elif d["job"] == "hb":
                    a, b = d["seeds_10_14"], d["seeds_20_24"]
                    print(f"  heavy-ball cov32-SAGA/perm b={d['b']}: {d['n_configs']} configs, selected {d['selected']}; "
                          f"1e-6: {a['1e-06']['median']} / {b['1e-06']['median']}; 1e-8: {a['1e-08']['median']} / "
                          f"{b['1e-08']['median']}; 1e-10: {a['1e-10']['median']} / {b['1e-10']['median']}")
                else:
                    for f, r in d["families"].items():
                        print(f"  b={d['b']} lam={d['lam']:g} {f:20s} {r['n_configs']} configs, selected {r['selected']}: "
                              f"1e-6 {r['passes_to_1e-6']} median {r['median']}, final {r['final_median']:.2e}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("headline", "hb", "scope", "timing"):
        s = sub.add_parser(name)
        s.add_argument("--workers", type=int, default=0)
        s.add_argument("--b", type=int, default=0)
        s.add_argument("--lam", type=float, default=0.0)
        s.add_argument("--delta", type=float, default=1.0)
        s.add_argument("--data", default="")
        s.add_argument("--fams", default="", help="scope: comma-separated families of proto_matrix (parents included)")
    sub.add_parser("report")
    args = ap.parse_args()
    {"headline": headline, "hb": hb, "scope": scope, "timing": timing, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
