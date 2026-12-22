"""N2 screening: finite-sum (SAGA-table) estimators inside Adam-type steps (hypothesis H7 of paper/adam/process/BRIEF.md).

Benchmark of paper/paper_saga_to_muon.tex: the two non-square conditioning-limited instances soft-cond and ls-cond
(n = 200, K x d = 8 x 40, kappa = 1e4, alpha = 2, exact minimizers), W_0 = 0, costs in passes (initial table: 1 pass),
target relative squared distance 1e-6. Methods: adam/lab/vradam.py.

Protocol (as run; see paper/adam/notes/n2_screening.md):
  tune     every grid point of every family, 3 tuning seeds (0, 1, 2), 60 passes, a run stops at 1e-9 (1e-3 x target)
           or on divergence; score = geometric mean over the seeds of the passes to 1e-6, a miss counting as
           60 (1 + log10(lowest rel / 1e-6)), a divergence as infinity; the selected point minimizes the score. If it
           sits on an edge of the step axis (lr, gamma or c_metric), the axis is extended by two values of ratio 2
           beyond that edge (all values of the other parameters) and the selection is redone (at most 2 rounds).
  confirm  the selected point of every family on 5 fresh seeds (10..14), 300 passes, no stop (floors are measured).
  h7       (i) adam-vr, eps = 0, constant lr: floor (median rel over the last 100 of 300 passes from W_0 = 0, and over
           the last 50 of 100 passes from W_* + 0.1 lr G/||G||_F) at lr1, lr1/2, lr1/4 (lr1: best constant lr of the
           tuning), 3 seeds (10, 11, 12); (ii) adam-rawv at constant lr: the same three learning rates, 300 passes,
           final distance and rate.
  families every (beta1, beta2) of BETAS for adam-vr (eps 0 and 1e-8) and adam-rawv; AdamSAGA (Batardiere and Kwon,
           arXiv:2307.12615) = adam-vr (0.9, 0.999, eps 1e-8) at a constant lr, tuned as its own family; the sign
           control of the paper is adam-vr b=(0,0) eps=0 (bitwise identical, see validate), not run twice.
  validate own loop vs muon/lab (same indices): SAGA (vr_muon, and algorithms.saga at b = 1), adam-vr with
           beta1 = beta2 = 0 vs vr_muon's sign control (orth='sign', geometric cooldown).

  axis     control added on 22 Dec 2026: instances soft-axis and ls-axis (same generators, rotate=False: axis-aligned
           feature covariance), coarse protocol (--skip-redundant) then refined protocol (--fine --fine-from axis).
  fine     refined pass (run --fine): see fine_families; 5 tuning seeds (0-4), 10 confirmation seeds (20-29).
  qsweep   H7 (i), geometric cooldown (22 Dec 2026, after the refined passes): every adam-vr eps = 0 family at the lr_0
           of its refined selection, q in {0.5, ..., 0.95}, seeds 10-12, 300 passes; see qsweep and tracking_ratio.

Usage (from the repository root; heavy runs through python3 adam/tools/cluster.py submit -c 28 -t 15 -n NAME -- ...):
  python3 adam/experiments/n2_screen.py run --cells soft-cond:1 --out adam/results/n2_part_a.json [--workers N]
  python3 adam/experiments/n2_screen.py merge PART.json ...         # coarse pass -> n2_screen.json (rewrites it)
  python3 adam/experiments/n2_screen.py merge-fine PART.json ...    # refined pass -> key 'fine'
  python3 adam/experiments/n2_screen.py merge-axis PART.json ...    # axis control, coarse -> key 'axis'
  python3 adam/experiments/n2_screen.py merge-axisfine PART.json ...  # axis control, refined -> key 'axisfine'
  python3 adam/experiments/n2_screen.py add-stay SECTION PART.json ...  # last-passage metric from full-form parts
  python3 adam/experiments/n2_screen.py compact                     # rewrite n2_screen.json in the compact form
  python3 adam/experiments/n2_screen.py validate
  python3 adam/experiments/n2_screen.py table [--section fine|axis|axisfine] [--md | --h7]
  python3 adam/experiments/n2_screen.py qsweep [--sections fine,axisfine] [--cells k:b,...] --out PART.json
  python3 adam/experiments/n2_screen.py merge-qsweep PART.json ...  # -> key 'qsweep'; table --qsweep prints it
Options of run: --quick (tiny grids, 12/30 passes: smoke test), --no-confirm, --no-h7, --validate,
  --families A,B (only the families whose name contains A or B), --skip-redundant (drop the eps = 1e-8 copies of
  adam-vr and the 'inc' refreshes), --fine [--fine-from axis] (refined pass centred on the coarse selection).
The merges delete the part files and write the compact form (see compact): tuning points keep their score and the
number of tuning seeds that reached 1e-6 or diverged; confirmation runs keep their summary and log10(rel) every 10
passes.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "adam", "lab"), os.path.join(ROOT, "muon"), os.path.join(ROOT, "muon", "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vradam as V  # noqa: E402

SPECS = {
    "soft-cond": dict(loss="softmax", n=200, d=40, K=8, kappa=1e4, alpha=2.0, seed=0),
    "ls-cond": dict(loss="ls", n=200, d=40, K=8, kappa=1e4, alpha=2.0, seed=0),
    # Control added on 2026-12-22 (key 'axis' of n2_screen.json): the same generators without the Haar rotation of the
    # features (muon/lab/problems.make_features, rotate=False), so that the feature covariance diag(j^-alpha) is
    # axis-aligned and a diagonal (Adam-type) metric can match it; the paper's instances are rotated, which no
    # coordinatewise method can undo. The random draws after the features differ (no QR draw), so the planted model and
    # the labels are other draws of the same laws.
    "soft-axis": dict(loss="softmax", n=200, d=40, K=8, kappa=1e4, alpha=2.0, seed=0, rotate=False),
    "ls-axis": dict(loss="ls", n=200, d=40, K=8, kappa=1e4, alpha=2.0, seed=0, rotate=False),
}
TOL = 1e-6
TUNE_PASSES, CONFIRM_PASSES = 60.0, 300.0
TUNE_SEEDS, CONFIRM_SEEDS, H7_SEEDS = (0, 1, 2), (10, 11, 12, 13, 14), (10, 11, 12)
STOP_FACTOR = 1e-3
QS = (0.6, 0.7, 0.8, 0.9, 1.0)
BETAS = ((0.0, 0.0), (0.9, 0.99), (0.9, 0.999), (0.9, 0.9), (0.0, 0.9))
EXT_ROUNDS = 2
ONLY = []                                                     # run --families A,B: only families whose name contains A or B
SKIP = []                                                     # run --skip-redundant: exact family names left out
REDUNDANT = ([f"adam-vr b=({b1:g},{b2:g}) eps=1e-08" for b1, b2 in ((0.0, 0.0), (0.9, 0.99), (0.9, 0.999), (0.9, 0.9),
                                                                    (0.0, 0.9))]
             + ["table-metric p=0.5 inc", "table-metric p=1 inc"])
FINE = {}                                                     # run --fine: tune section of the coarse n2_screen.json
QF = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)
FINE_TUNE_SEEDS, FINE_CONFIRM_SEEDS = (0, 1, 2, 3, 4), tuple(range(20, 30))
ADAMSAGA = "AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1"
FINE_KEEP = ([f"adam-vr b=({b1:g},{b2:g}) eps=0" for b1, b2 in BETAS]
             + [f"adam-rawv b=({b1:g},{b2:g})" for b1, b2 in BETAS if (b1, b2) != (0.0, 0.0)]
             + [ADAMSAGA, "AdamSAGA as written (no bias corr., eps=0) q=1", "table-metric p=0.5 pass", "SAGA",
                "B-SAGA", "SAGA-Muon recipe (polar, vr_muon)", "cov-metric SAGA"])

_PROBS = {}


def problem(key):
    if key not in _PROBS:
        import common as C                         # muon/experiments/common.py (read-only): problem + optimum
        _PROBS[key] = C.problem(C.spec(**SPECS[key]))
    return _PROBS[key]


def geom(c, k0, k1):
    return [float(c * 2.0 ** k) for k in range(k0, k1 + 1)]


def families(b, quick=False):
    """Families of one cell: name -> dict(method, base, grid, axis, unit). Step values in `grid[axis]` are numbers
    (lr) or multiples of 1/R2 (gamma, unit 'R2'); c_metric is a plain number."""
    big = b > 1
    sgn = geom(0.4 if big else 0.1, -5, 3)                    # lr_0 of sign-type steps (Adam, sign)
    pol = geom(2.0 if big else 0.2, -5, 3)                    # lr_0 of the polar factor (operator-norm length)
    gam = geom(1.0, 1, 9) if big else geom(1.0, -2, 6)        # gamma R2 of SAGA, table-metric
    bsg = geom(1.0, 3, 11) if big else geom(1.0, 0, 8)        # gamma R2 of B-SAGA
    cmt = geom(1.0, -2, 5) if big else geom(1.0, -4, 3)       # c_metric of the covariance metric
    qs = list(QS)
    if quick:
        sgn, pol, gam, bsg, cmt, qs = sgn[3:7], pol[3:7], gam[3:6], bsg[3:5], cmt[3:5], [0.7, 1.0]
    F = {}
    for (b1, b2) in BETAS:
        for eps in (0.0, 1e-8):
            F[f"adam-vr b=({b1:g},{b2:g}) eps={eps:g}"] = dict(
                method="adam-vr", base=dict(beta1=b1, beta2=b2, eps=eps), grid=dict(q=qs, lr=sgn), axis="lr")
    # AdamSAGA (Batardiere and Kwon, arXiv:2307.12615): method (A) with the usual (0.9, 0.999, 1e-8) at a CONSTANT
    # learning rate, tuned on its own (its points are the q = 1 points of 'adam-vr b=(0.9,0.999) eps=1e-08').
    F["AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1"] = dict(
        method="adam-vr", base=dict(beta1=0.9, beta2=0.999, eps=1e-8), grid=dict(q=[1.0], lr=sgn), axis="lr")
    # The same as written in the source (its Sec. IV, eq. (2): no eps, no bias correction), second job.
    F["AdamSAGA as written (no bias corr., eps=0) q=1"] = dict(
        method="adam-vr", base=dict(beta1=0.9, beta2=0.999, eps=0.0, bc=False), grid=dict(q=[1.0], lr=sgn),
        axis="lr")
    for (b1, b2) in BETAS:
        F[f"adam-rawv b=({b1:g},{b2:g})"] = dict(
            method="adam-rawv", base=dict(beta1=b1, beta2=b2, eps=1e-8), grid=dict(q=qs, lr=sgn), axis="lr")
    for p in (0.5, 1.0):
        for refresh in ("pass", "inc"):
            F[f"table-metric p={p:g} {refresh}"] = dict(
                method="table-metric", base=dict(p=p, refresh=refresh), grid=dict(gamma=gam), axis="gamma",
                unit="R2")
    # The paper's sign control (vr_muon, orth='sign', geometric cooldown) is not run as a family: it is bitwise
    # identical to 'adam-vr b=(0,0) eps=0' on the same grid (command validate: 4 cells x q in {0.8, 1}).
    F["SAGA"] = dict(method="lab-saga", base=dict(), grid=dict(gamma=gam), axis="gamma", unit="R2")
    F["B-SAGA"] = dict(method="lab-saga", base=dict(), grid=dict(theta=[0.3, 0.2, 0.1], gamma=bsg), axis="gamma",
                       unit="R2")
    F["SAGA-Muon recipe (polar, vr_muon)"] = dict(method="lab-recipe", base=dict(orth="svd"),
                                                  grid=dict(q=qs, lr=pol), axis="lr")
    F["Adam minibatch (no table) b=(0.9,0.999)"] = dict(method="adam-sgd", base=dict(beta1=0.9, beta2=0.999, eps=1e-8),
                                                       grid=dict(q=qs, lr=sgn), axis="lr")
    F["cov-metric SAGA"] = dict(method="lab-cov", base=dict(), grid=dict(metric_floor=[0.0, 0.01], c_metric=cmt),
                                axis="c_metric")
    return F


def fine_families(key, b):
    """Second, refined pass (command run --fine): the families of FINE_KEEP, centred on the coarse selection of
    adam/results/n2_screen.json. Cooled families: q in QF (step 0.05), lr_0 of ratio 2^(1/2), 11 values around the
    best coarse point with q < 1; constant-step families: ratio 2^(1/4), 17 values around the coarse selection."""
    coarse = FINE[f"{key}|b={b}"]
    defs = families(b)
    F = {}
    for fname in FINE_KEEP:
        fam = dict(defs[fname])
        grid = dict(fam["grid"])
        src = coarse.get(fname) or coarse[ADAMSAGA]
        ax = fam["axis"]
        pts = [p for p in _points(src) if math.isfinite(_num(p["score"]))]
        if "q" in grid and len(grid["q"]) > 1:
            cool = [p for p in pts if p["point"]["q"] < 1.0] or pts
            c = float(min(cool, key=lambda p: _num(p["score"]))["point"][ax])
            grid["q"] = list(QF)
            grid[ax] = [c * 2.0 ** (k / 2.0) for k in range(-5, 6)]
        else:
            c = float(src["selection"]["best"][ax])
            grid[ax] = [c * 2.0 ** (k / 4.0) for k in range(-8, 9)]
        fam["grid"] = grid
        F[fname] = fam
    return F


def points(fam):
    keys = list(fam["grid"])
    out = [{}]
    for k in keys:
        out = [dict(p, **{k: v}) for p in out for v in fam["grid"][k]]
    return out


def resolve(prob, fam, pt, b):
    cfg = dict(fam["base"], **pt, b=b)
    if fam.get("unit") == "R2":
        cfg["gamma"] = pt["gamma"] / prob.R2
    return cfg


def task_run(task):
    """task = (kind, key, b, fname, method, cfg_point, unit, base, seed, passes, stop)."""
    kind, key, b, fname, method, pt, unit, base, seed, passes, stop = task
    prob = problem(key)
    cfg = dict(base, **pt, b=b)
    if unit == "R2":
        cfg["gamma"] = pt["gamma"] / prob.R2
    W0 = D0 = None
    if cfg.pop("start", None) == "star":                      # start near W_*: W_* + 0.1 lr G / ||G||_F
        G = np.random.default_rng(1000 + seed).standard_normal(prob.W_star.shape)
        G = G - G.mean(axis=0, keepdims=True) if prob.loss == "softmax" else G
        W0 = prob.W_star + 0.1 * cfg["lr"] * G / np.linalg.norm(G)
        D0 = float(np.vdot(prob.W_star, prob.W_star))         # same normalization as the runs from W_0 = 0
    t0 = time.time()
    res = V.run(prob, method, cfg, seed=seed, passes=passes, stop_rel=stop, W0=W0, D0=D0)
    out = V.summarize(res, TOL, passes, tail={"tune": 20.0, "h7star": 50.0}.get(kind, 100.0))
    out.update(kind=kind, key=key, b=b, family=fname, point=pt, seed=seed, secs=time.time() - t0)
    if kind != "tune":                                         # per-pass trace (record nearest to each pass)
        pas, rel = res["passes"], res["rel"]
        grid = np.arange(0, int(pas[-1]) + 1)
        idx = np.minimum(np.searchsorted(pas, grid - 1e-9), len(pas) - 1)
        out["trace"] = [float(f"{x:.4g}") for x in rel[idx]]
        out["passes_to_1e-3"] = V.passes_to(res, 1e-3)
        out["passes_to_1e-9"] = V.passes_to(res, 1e-9)
        out["passes_to_1e-12"] = V.passes_to(res, 1e-12)
        out["passes_stay_1e-6"] = stay_from_trace(out["trace"])
    return out


def score(runs, budget):
    vals = []
    for r in runs:
        if r["status"] == "diverged":
            return math.inf
        p = r["passes_to"]
        if not math.isfinite(p):
            fm = r["floor_min"]
            p = budget * (1.0 + math.log10(max(fm, TOL) / TOL)) if math.isfinite(fm) else math.inf
        vals.append(p)
    if not vals or any(not math.isfinite(v) for v in vals):
        return math.inf
    return float(math.exp(np.mean(np.log(vals))))


def pkey(pt):
    return json.dumps(pt, sort_keys=True)


def run_tasks(tasks, workers):
    if workers <= 1:
        return [task_run(t) for t in tasks]
    import multiprocessing as mp
    order = sorted(range(len(tasks)), key=lambda i: -(tasks[i][9] / tasks[i][2]) * (3 if tasks[i][1] == "soft-cond"
                                                                                     else 1))
    with mp.get_context("fork").Pool(workers) as pool:
        res = pool.map(task_run, [tasks[i] for i in order], chunksize=1)
    out = [None] * len(tasks)
    for j, i in enumerate(order):
        out[i] = res[j]
    return out


def tune(cells, workers, quick):
    budget = 12.0 if quick else TUNE_PASSES
    stop = TOL * STOP_FACTOR
    seeds = TUNE_SEEDS[:2] if quick else TUNE_SEEDS
    state = {}                                                 # (key, b, fname) -> dict(fam, runs{pkey: [runs]})
    todo = []
    if FINE:
        seeds = FINE_TUNE_SEEDS
    for key, b in cells:
        for fname, fam in (fine_families(key, b) if FINE else families(b, quick)).items():
            if ONLY and not any(s in fname for s in ONLY) or fname in SKIP:
                continue
            st = state[(key, b, fname)] = dict(fam=fam, runs={})
            for pt in points(fam):
                for s in seeds:
                    todo.append(("tune", key, b, fname, fam["method"], pt, fam.get("unit"), fam["base"], s, budget,
                                 stop))
    sel = {}
    for rnd in range(EXT_ROUNDS + 1):
        t0 = time.time()
        res = run_tasks(todo, workers)
        print(f"tune round {rnd}: {len(todo)} runs in {time.time() - t0:.0f} s", flush=True)
        for r in res:
            state[(r["key"], r["b"], r["family"])]["runs"].setdefault(pkey(r["point"]), []).append(r)
        todo = []
        for (key, b, fname), st in state.items():
            fam = st["fam"]
            scored = [(score(rs, budget), json.loads(k)) for k, rs in st["runs"].items()]
            scored.sort(key=lambda x: x[0])
            best_s, best = scored[0]
            ax = fam["axis"]
            vals = sorted(fam["grid"][ax])
            edge = []
            if math.isfinite(best_s) and best[ax] <= vals[0] * (1 + 1e-12):
                edge.append(ax + "-")
            if math.isfinite(best_s) and best[ax] >= vals[-1] * (1 - 1e-12):
                edge.append(ax + "+")
            if "q" in fam["grid"] and len(fam["grid"]["q"]) > 1 and best.get("q") == min(fam["grid"]["q"]):
                edge.append("q-")
            sel[(key, b, fname)] = dict(best=best, score=best_s, edge=edge, n_points=len(scored),
                                        top=[dict(point=p, score=s) for s, p in scored[:5]])
            if rnd < EXT_ROUNDS and not quick:
                new = []
                if ax + "-" in edge:
                    new += [vals[0] / 2.0, vals[0] / 4.0]
                if ax + "+" in edge:
                    new += [vals[-1] * 2.0, vals[-1] * 4.0]
                if new:
                    fam["grid"][ax] = sorted(vals + new)
                    other = dict(fam["grid"])
                    other[ax] = new
                    for pt in points(dict(fam, grid=other)):
                        for s in seeds:
                            todo.append(("tune", key, b, fname, fam["method"], pt, fam.get("unit"), fam["base"], s,
                                         budget, stop))
        if not todo:
            break
    tuned = {}
    for (key, b, fname), st in state.items():
        fam = st["fam"]
        allpts = []
        for k, rs in st["runs"].items():
            allpts.append(dict(point=json.loads(k), score=score(rs, budget),
                               passes=[r["passes_to"] for r in rs], floor=[r["floor_min"] for r in rs],
                               status=[r["status"] for r in rs]))
        tuned.setdefault(f"{key}|b={b}", {})[fname] = dict(
            method=fam["method"], base=fam["base"], unit=fam.get("unit"), axis=fam["axis"],
            grid={k: list(v) for k, v in fam["grid"].items()}, selection=sel[(key, b, fname)], points=allpts)
    return tuned


def confirm(tuned, workers, quick):
    passes = 30.0 if quick else CONFIRM_PASSES
    seeds = CONFIRM_SEEDS[:2] if quick else (FINE_CONFIRM_SEEDS if FINE else CONFIRM_SEEDS)
    todo = []
    for cell, fams in tuned.items():
        key, b = cell.split("|b=")
        for fname, f in fams.items():
            if not math.isfinite(f["selection"]["score"]):
                continue
            for s in seeds:
                todo.append(("confirm", key, int(b), fname, f["method"], f["selection"]["best"], f["unit"], f["base"],
                             s, passes, None))
    t0 = time.time()
    res = run_tasks(todo, workers)
    print(f"confirm: {len(todo)} runs in {time.time() - t0:.0f} s", flush=True)
    out = {}
    for r in res:
        out.setdefault(f"{r['key']}|b={r['b']}", {}).setdefault(r["family"], []).append(r)
    return out


def h7(tuned, workers, quick):
    passes = 30.0 if quick else CONFIRM_PASSES
    seeds = H7_SEEDS[:2] if quick else H7_SEEDS
    todo, meta = [], {}
    for cell, fams in tuned.items():
        key, b = cell.split("|b=")
        for fname, f in fams.items():
            if f["method"] == "adam-vr" and f["base"]["eps"] == 0.0 or f["method"] == "adam-rawv":
                const = [p for p in f["points"] if p["point"].get("q") == 1.0 and math.isfinite(p["score"])]
                if not const:
                    continue
                best = min(const, key=lambda p: p["score"])["point"]
                lrs = [best["lr"], best["lr"] / 2.0, best["lr"] / 4.0]
                meta[f"{cell}|{fname}"] = dict(lr1=best["lr"], lrs=lrs, start="W_0 = 0", passes=passes)
                for lr in lrs:
                    for s in seeds:
                        todo.append(("h7", key, int(b), fname, f["method"], dict(q=1.0, lr=lr), None, f["base"], s,
                                     passes, None))
                if f["method"] == "adam-vr":                  # stationary level: start next to W_*, 100 passes
                    meta[f"{cell}|{fname}|star"] = dict(lr1=best["lr"], lrs=lrs, start="W_* + 0.1 lr G/||G||",
                                                        passes=passes / 3.0)
                    for lr in lrs:
                        for s in seeds:
                            todo.append(("h7star", key, int(b), fname, f["method"], dict(q=1.0, lr=lr, start="star"),
                                         None, f["base"], s, passes / 3.0, None))
    t0 = time.time()
    res = run_tasks(todo, workers)
    print(f"h7: {len(todo)} runs in {time.time() - t0:.0f} s", flush=True)
    out = {}
    for r in res:
        k = f"{r['key']}|b={r['b']}|{r['family']}" + ("|star" if r["kind"] == "h7star" else "")
        e = out.setdefault(k, dict(meta[k], runs={}))
        e["runs"].setdefault(f"{r['point']['lr']:.6g}", []).append(r)
    for k, e in out.items():
        rows = []
        for lr in e["lrs"]:
            rs = e["runs"].get(f"{lr:.6g}", [])
            tails = [r["tail_median"] for r in rs]
            rates = []
            for r in rs:                                       # nats per pass of rel between 1e-2 and 1e-8 (or end)
                tr = np.array(r["trace"], dtype=float)
                i0 = np.nonzero(tr <= 1e-2)[0]
                i1 = np.nonzero(tr <= 1e-8)[0]
                if len(i0) and len(i1) and i1[0] > i0[0]:
                    rates.append(float(np.log(tr[i0[0]] / tr[i1[0]]) / (i1[0] - i0[0])))
                else:
                    rates.append(float("nan"))
            ok = [x for x in tails if math.isfinite(x)]
            med = float(np.median(ok)) if ok else float("nan")
            rows.append(dict(lr=lr, tail_median=med, ratio=med / lr ** 2 if ok else float("nan"),
                             tails=tails, finals=[r["final"] for r in rs], status=[r["status"] for r in rs],
                             passes_to=[r["passes_to"] for r in rs], floor_min=[r["floor_min"] for r in rs],
                             rate_nats_per_pass=rates))
        e["floors"] = rows
        e.pop("runs")
    return out


QSWEEP_Q = QF[:-1]                                             # 0.5, 0.55, ..., 0.95 (q = 1: the h7 runs)
QSWEEP_ROUND = 1e-25                                           # "rounding error": the runs bottom out near 1e-30
QSWEEP_TRACK = 0.8                                             # tracking ratio above which a q follows the schedule


def tracking_ratio(tr, q):
    """Late slope of ln(rel) per pass divided by 2 ln q, from a per-pass trace: 1 = the error follows the lr^2 floor
    down the geometric schedule (rel ~ q^(2t), linear convergence), 0 = frozen. Window: the last 100 passes before the
    first pass below QSWEEP_ROUND (or before the end), starting no earlier than the first pass below 1e-8; nan if the
    run diverged or the window is shorter than 10 passes."""
    x = np.array([_num(v) for v in tr], dtype=float)
    if not np.all(np.isfinite(x)) or np.any(x <= 0):
        return float("nan")
    below = np.nonzero(x <= QSWEEP_ROUND)[0]
    t1 = int(below[0]) if len(below) else len(x) - 1
    t0 = t1 - 100
    hit8 = np.nonzero(x <= 1e-8)[0]
    if len(hit8) and hit8[0] < t1:
        t0 = max(t0, int(hit8[0]))
    t0 = max(t0, 0)
    if t1 - t0 < 10:
        return float("nan")
    return float((math.log(x[t1]) - math.log(x[t0])) / (t1 - t0) / (2.0 * math.log(q)))


def qsweep(D, sections, cells, workers, quick):
    """H7 (i), geometric cooldown (rule written before the runs, 22 Dec 2026): for every adam-vr eps = 0 family of the
    refined sections (the five (beta1, beta2) pairs; (0,0) = sign control), at the lr_0 selected by its refined
    tuning, q in QSWEEP_Q, seeds H7_SEEDS, 300 passes from W_0 = 0, no stop. Per q: seeds reaching QSWEEP_ROUND,
    median lowest rel, median final rel, median tracking ratio (see tracking_ratio). Threshold read-out: the smallest q
    of the grid from which every larger q of the grid has median tracking ratio >= QSWEEP_TRACK."""
    passes = 30.0 if quick else CONFIRM_PASSES
    seeds = H7_SEEDS[:1] if quick else H7_SEEDS
    qs = (0.6, 0.9) if quick else QSWEEP_Q
    todo, meta = [], {}
    for sec in sections:
        for cell, fams in D[sec]["tune"].items():
            key, b = cell.split("|b=")
            if cells and (key, int(b)) not in cells:
                continue
            for fname, f in fams.items():
                if not (fname.startswith("adam-vr b=") and f["method"] == "adam-vr" and f["base"].get("eps") == 0.0):
                    continue
                best = f["selection"]["best"]
                meta[f"{cell}|{fname}"] = dict(section=sec, lr0=best["lr"], selected_q=best.get("q"), qs=list(qs),
                                               seeds=list(seeds), passes=passes)
                for q in qs:
                    for s in seeds:
                        todo.append(("qsweep", key, int(b), fname, f["method"], dict(lr=best["lr"], q=q), None,
                                     f["base"], s, passes, None))
    t0 = time.time()
    res = run_tasks(todo, workers)
    print(f"qsweep: {len(todo)} runs in {time.time() - t0:.0f} s", flush=True)
    byq = {}
    for r in res:
        byq.setdefault(f"{r['key']}|b={r['b']}|{r['family']}", {}).setdefault(f"{r['point']['q']:g}", []).append(r)
    out = {}
    for k, m in meta.items():
        rows = []
        for q in m["qs"]:
            rs = sorted(byq.get(k, {}).get(f"{q:g}", []), key=lambda r: r["seed"])
            low = [_num(r["floor_min"]) for r in rs]
            ratio = [tracking_ratio(r["trace"], q) for r in rs]
            med = lambda v: float(np.median(v)) if len(v) else float("nan")  # noqa: E731
            rows.append([q, sum(x <= QSWEEP_ROUND for x in low), len(rs), med(low),
                         med([_num(r["final"]) for r in rs]), med(ratio), [_sig(x, 3) for x in low],
                         [_sig(x, 3) for x in ratio], [r["status"] for r in rs]])
        track = [row[5] >= QSWEEP_TRACK for row in rows]
        q_track = None
        for i in range(len(rows)):
            if all(track[i:]):
                q_track = rows[i][0]
                break
        out[k] = dict(m, q_track=q_track, cols=["q", "seeds reaching 1e-25", "seeds", "lowest rel (median)",
                                                 "final rel (median)", "tracking ratio (median)",
                                                 "lowest rel per seed", "tracking ratio per seed", "status"],
                      rows=rows)
    return out


def print_qsweep(Q, full=False):
    """Summary per (cell, pair): q* = smallest q of the grid from which every larger q tracks (median tracking ratio
    >= QSWEEP_TRACK); with full=True also the whole grid (median tracking ratio / median lowest rel per q)."""
    def fe(x):
        x = _num(x)
        return f"{x:.1e}" if math.isfinite(x) else "—"
    print("| cell | (beta1, beta2) | lr_0 | q selected by the tuning | q* | tracking ratio for q >= q* (medians) "
          "| largest median ratio for q < q* | lowest rel at q*: median (seeds <= 1e-25) | lowest rel at q = 0.95 "
          "| lowest rel at the selected q |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, e in Q.items():
        cell, fam = k.rsplit("|", 1)
        rows = {f"{row[0]:g}": row for row in e["rows"]}
        qt = e["q_track"]
        up = [_num(r[5]) for r in e["rows"] if qt is not None and r[0] >= qt - 1e-9]
        lo = [_num(r[5]) for r in e["rows"] if qt is None or r[0] < qt - 1e-9]
        lo = [x for x in lo if math.isfinite(x)]
        rq = rows.get(f"{qt:g}") if qt is not None else None
        sq = rows.get(f"{e['selected_q']:g}") if e.get("selected_q") is not None else None
        print(f"| {cell} | {fam[8:-6]} | {e['lr0']:.4g} | {e['selected_q']:g} | "
              + (f"{qt:g}" if qt is not None else "> 0.95") + " | "
              + (f"{min(up):.2f}-{max(up):.2f}" if up else "—") + " | "
              + (f"{max(lo):.2f}" if lo else "—") + " | "
              + (f"{fe(rq[3])} ({rq[1]}/{rq[2]})" if rq else "—") + " | "
              + fe(rows["0.95"][3] if "0.95" in rows else None) + " | "
              + (fe(sq[3]) if sq else "— (q = 1)") + " |")
    if full:
        qs = Q[next(iter(Q))]["qs"]
        print("\n| cell | (beta1, beta2) | " + " | ".join(f"q={q:g}" for q in qs) + " |")
        print("|---|---|" + "---|" * len(qs))
        for k, e in Q.items():
            cell, fam = k.rsplit("|", 1)
            print(f"| {cell} | {fam[8:-6]} | " + " | ".join(
                (f"{_num(r[5]):.2f}" if math.isfinite(_num(r[5])) else "—") + f" / {fe(r[3])} ({r[1]}/{r[2]})"
                for r in e["rows"]) + " |")
        print("\nentries: median tracking ratio / median lowest rel (seeds reaching 1e-25 of seeds)")


def validate():
    import common as C  # noqa: F401
    from lab import algorithms
    out = []
    for key in SPECS:
        prob = problem(key)
        D0 = float(np.vdot(prob.W_star, prob.W_star))
        for b in (1, 16):
            g = (2.0 if b == 1 else 8.0) / prob.R2
            a = V.run(prob, "saga", dict(b=b, gamma=g), seed=3, passes=20)
            l = V.run(prob, "lab-saga", dict(b=b, gamma=g), seed=3, passes=20)
            m = min(len(a["rel"]), len(l["rel"]))
            row = dict(test="SAGA own loop vs vr_muon(placement='euclid')", key=key, b=b, gamma_R2=g * prob.R2,
                       seed=3, passes=20, records=m, bitwise=bool(np.array_equal(a["rel"][:m], l["rel"][:m])
                                                                    and np.array_equal(a["W"], l["W"])),
                       max_rel_diff=float(np.max(np.abs(a["rel"][:m] - l["rel"][:m]) / l["rel"][:m])),
                       final=float(a["rel"][-1]))
            out.append(row)
            if b == 1:
                al = algorithms.saga(prob, np.zeros((prob.K, prob.d)), int(19 * prob.n), gamma=g, seed=3,
                                     record_every=20)
                ra = np.asarray(al["dist2_F"]) / D0
                m2 = min(len(ra), len(a["rel"]))
                out.append(dict(test="SAGA own loop vs algorithms.saga", key=key, b=b, gamma_R2=g * prob.R2, seed=3,
                                passes=20, records=m2, bitwise=bool(np.array_equal(ra[:m2], a["rel"][:m2])),
                                max_rel_diff=float(np.max(np.abs(ra[:m2] - a["rel"][:m2]) / ra[:m2]))))
            lr = 0.1 if b == 1 else 0.3
            for q in (0.8, 1.0):
                x = V.run(prob, "adam-vr", dict(b=b, beta1=0.0, beta2=0.0, eps=0.0, lr=lr, q=q), seed=3, passes=20)
                y = V.run(prob, "lab-recipe", dict(b=b, orth="sign", lr=lr, q=q), seed=3, passes=20)
                m = min(len(x["rel"]), len(y["rel"]))
                out.append(dict(test="adam-vr beta1=beta2=0 (eps=0) vs vr_muon sign control", key=key, b=b, lr=lr,
                                q=q, seed=3, passes=20, records=m,
                                bitwise=bool(np.array_equal(x["rel"][:m], y["rel"][:m]) and np.array_equal(x["W"], y["W"])),
                                max_rel_diff=float(np.max(np.abs(x["rel"][:m] - y["rel"][:m]) / y["rel"][:m])),
                                final=float(x["rel"][-1])))
    for r in out:
        print(r, flush=True)
    return out


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return "inf" if o > 0 else ("-inf" if o < 0 else "nan")
    if isinstance(o, float):
        return float(f"{o:.6g}")
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_clean(obj), f, separators=(",", ":"))
    os.replace(tmp, path)


def _num(v):
    if v is None:
        return float("nan")
    if isinstance(v, str):
        return float(v) if v not in ("div",) else float("inf")
    return float(v)


def _sig(x, k):
    x = _num(x)
    if not math.isfinite(x):
        return "inf" if x > 0 else ("-inf" if x < 0 else "nan")
    return float(f"{x:.{k}g}")


def _points(entry):
    """Tuning points of one family as [dict(point, score)], from the full or the compact form."""
    P = entry["points"]
    if isinstance(P, list):
        return [dict(point=p["point"], score=_num(p["score"])) for p in P]
    nk = len(P["keys"])
    return [dict(point=dict(zip(P["keys"], r[:nk])), score=_num(r[nk])) for r in P["rows"]]


RUN_KEYS = ("seed", "status", "passes_to", "passes_stay_1e-6", "passes_to_1e-3", "passes_to_1e-9", "passes_to_1e-12",
            "floor_min", "final", "tail_median", "end_passes")


def stay_from_trace(tr):
    """First whole pass k such that the per-pass trace stays <= TOL from k to the end of the run (inf if it ends above):
    the 'last passage' companion of the first-passage metric passes_to (a run with a floor can dip below TOL and come
    back)."""
    x = np.array([_num(v) for v in tr], dtype=float)
    above = np.nonzero(~(x <= TOL))[0]
    if len(above) == 0:
        return 0.0
    k = int(above[-1]) + 1
    return float(k) if k < len(x) else float("inf")


LEAN_COLS = ["score", "tuning seeds reaching 1e-6 within the tuning budget", "tuning seeds diverged"]


def _lean(P):
    """Tuning rows reduced to (point, score, seeds reaching 1e-6, seeds diverged): the score is what the selection used;
    the per-seed details of all ~1400 points per cell do not fit in the 2 MB of the versioned file."""
    if P.get("cols", [None])[len(P["keys"]):] == LEAN_COLS:
        return P
    nk = len(P["keys"])
    rows = []
    for r in P["rows"]:
        pas = r[nk + 1]
        rows.append(r[:nk + 1] + [sum(not isinstance(x, str) for x in pas), sum(x == "div" for x in pas)])
    return dict(keys=P["keys"], cols=P["keys"] + LEAN_COLS, rows=rows)


def compact(data):
    """Compact form of a result tree for the versioned file (< 2 MB): tuning points as rows (point, score, number of
    tuning seeds that reached 1e-6, number that diverged), confirmation runs without their per-run copies of the
    configuration and with the per-pass trace replaced by log10(rel) every 10 passes (2 decimals); machine names
    dropped from 'meta'."""
    if isinstance(data, dict):
        out = {}
        for k, v in data.items():
            if k == "host":
                continue
            if k == "points" and isinstance(v, dict) and "rows" in v:
                out[k] = _lean(v)
            elif k == "points" and isinstance(v, list) and v and isinstance(v[0], dict) and "point" in v[0]:
                keys = sorted(v[0]["point"])
                rows = []
                for p in v:
                    st = p.get("status") or []
                    pas, flo, miss = [], [], False
                    for i, x in enumerate(p["passes"]):
                        s = st[i] if i < len(st) else "ok"
                        x = _num(x)
                        if s == "diverged":
                            pas.append("div"); flo.append(None); miss = True
                        elif math.isfinite(x):
                            pas.append(_sig(x, 4)); flo.append(None)
                        else:
                            pas.append("inf"); flo.append(_sig(p["floor"][i], 2)); miss = True
                    row = [p["point"][kk] for kk in keys] + [_sig(p["score"], 4), pas]
                    rows.append(row + [flo] if miss else row)
                out[k] = _lean(dict(keys=keys, cols=keys + ["score", "passes to 1e-6 per tuning seed",
                                                            "lowest rel per seed (only if a seed missed)"], rows=rows))
            elif k == "confirm" and isinstance(v, dict):
                out[k] = {cell: {fn: [_compact_run(r) for r in runs] for fn, runs in fams.items()}
                          for cell, fams in v.items()}
            else:
                out[k] = compact(v)
        return out
    if isinstance(data, list):
        return [compact(x) for x in data]
    return data


def _compact_run(r):
    if "trace_log10_every10" in r:
        return r
    out = {k: r[k] for k in RUN_KEYS if k in r}
    tr = r.get("trace")
    if tr is not None:
        out["trace_log10_every10"] = [round(math.log10(_num(x)), 2) if math.isfinite(_num(x)) and _num(x) > 0 else None
                                     for x in tr[::10]]
    return out


def summary_rows(data):
    rows = []
    for cell, fams in data.get("confirm", {}).items():
        for fname, runs in fams.items():
            p = [_num(r["passes_to"]) for r in runs]
            reached = sum(math.isfinite(x) for x in p)
            fm = [_num(r["floor_min"]) for r in runs]
            fin = [_num(r["final"]) for r in runs]
            sel = data["tune"][cell][fname]["selection"]
            rows.append(dict(cell=cell, family=fname, median=float(np.median(p)), min=float(np.min(p)),
                             max=float(np.max(p)), reached=reached, runs=len(runs),
                             floor_median=float(np.median(fm)), floor_max=float(np.max(fm)),
                             final_median=float(np.median(fin)), best=sel["best"], edge=sel["edge"],
                             tune_score=_num(sel["score"])))
    return rows


def print_table(data):
    rows = summary_rows(data)
    for cell in sorted({r["cell"] for r in rows}):
        print(f"\n== {cell}: passes to {TOL:g} (median [min, max] over confirmation seeds), seeds reaching it, lowest "
              f"rel (median, max over seeds) in {CONFIRM_PASSES:g} passes, selected point, edges")
        for r in sorted([r for r in rows if r["cell"] == cell], key=lambda r: r["median"]):
            print(f"  {r['family']:42s} {r['median']:7.1f} [{r['min']:.1f}, {r['max']:.1f}] {r['reached']}/{r['runs']}"
                  f"  floor {r['floor_median']:.1e} (max {r['floor_max']:.1e})  {r['best']} {r['edge']}")
    for k, e in data.get("h7", {}).items():
        print(f"  H7 {k}: " + "; ".join(f"lr={x['lr']:.4g}: tail {_num(x['tail_median']):.2e}, /lr^2 = "
                                        f"{_num(x['ratio']):.3g}" for x in e["floors"]))


CELLS = ("soft-cond|b=1", "ls-cond|b=1", "soft-cond|b=16", "ls-cond|b=16")


def print_md(D):
    """Markdown tables of one pass (the coarse pass = top level of n2_screen.json, the refined pass = its key 'fine')."""
    def fp(x):
        return "—" if not math.isfinite(x) else f"{x:.1f}"
    conf = D.get("confirm", {})
    order = [c.replace("cond", k) for k in ("cond", "axis") for c in CELLS]
    for cell in [c for c in order if c in conf] + sorted(c for c in conf if c not in order):
        print(f"\n#### {cell}\n")
        stay = all("passes_stay_1e-6" in r for runs in conf[cell].values() for r in runs)
        print("| method | passes to 1e-6: median [min, max] | seeds | " + ("stays below 1e-6 from pass: median "
              "[min, max] (seeds) | " if stay else "") + "passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median "
              "(max) | final rel: median | selected point | edge |")
        print("|---|---|---|" + ("---|" if stay else "") + "---|---|---|---|---|")
        rows = []
        for fname, runs in D["confirm"][cell].items():
            p = [_num(r["passes_to"]) for r in runs]
            med = float(np.median(p))
            p3, p9, p12 = (float(np.median([_num(r[f"passes_to_{t}"]) for r in runs])) for t in ("1e-3", "1e-9", "1e-12"))
            fm = [_num(r["floor_min"]) for r in runs]
            sel = D["tune"][cell][fname]["selection"]
            bs = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in sel["best"].items())
            key = med if math.isfinite(med) else 1e9 + float(np.median(fm))
            st = ""
            if stay:
                s = [_num(r["passes_stay_1e-6"]) for r in runs]
                st = (f"{fp(float(np.median(s)))} [{fp(min(s))}, {fp(max(s))}] ({sum(math.isfinite(x) for x in s)}/"
                      f"{len(runs)}) | ")
            rows.append((key, f"| {fname} | {fp(med)} [{fp(min(p))}, {fp(max(p))}] | "
                              f"{sum(math.isfinite(x) for x in p)}/{len(runs)} | {st}{fp(p3)} / {fp(p9)} / {fp(p12)} | "
                              f"{np.median(fm):.1e} ({max(fm):.1e}) | "
                              f"{float(np.median([_num(r['final']) for r in runs])):.1e} | {bs} | "
                              f"{' '.join(sel['edge']) or '-'} |"))
        for _, r in sorted(rows):
            print(r)
    if D.get("h7"):
        print("\n#### H7: tail level (median over 3 seeds of the median rel over the tail) / lr^2 at lr1, lr1/2, lr1/4\n")
        print("| cell, family, start | lr1 | tail/lr^2 at lr1, lr1/2, lr1/4 (tail levels) | max/min |")
        print("|---|---|---|---|")
        for k, e in D["h7"].items():
            r = [_num(x["ratio"]) for x in e["floors"]]
            tl = [_num(x["tail_median"]) for x in e["floors"]]
            ok = all(math.isfinite(x) for x in r) and min(r) > 0
            print(f"| {k} | {e['lr1']:.4g} | " + ", ".join(f"{x:.3g}" for x in r) + " (" +
                  ", ".join(f"{t:.1e}" for t in tl) + f") | {max(r) / min(r):.2f} |" if ok else
                  f"| {k} | {e['lr1']:.4g} | " + ", ".join(f"{x:.3g}" for x in r) + " (" +
                  ", ".join(f"{t:.1e}" for t in tl) + ") | - |")


def print_h7(D):
    """H7 tables of one pass, arranged by cell: (i) C = level / lr^2 of adam-vr (eps = 0) from both starts; (ii) linear
    rate of adam-rawv at a constant lr (nats of rel per pass between its first passages below 1e-2 and 1e-8)."""
    H = D["h7"]
    order = [c.replace("cond", k) for k in ("cond", "axis") for c in CELLS]
    vr = [f"adam-vr b=({b1:g},{b2:g}) eps=0" for b1, b2 in ((0.0, 0.0), (0.0, 0.9), (0.9, 0.9), (0.9, 0.99), (0.9, 0.999))]
    vr.append("AdamSAGA as written (no bias corr., eps=0) q=1")
    print("| cell | (beta1, beta2) | lr1 | C = level/lr^2 from W_0 = 0 at lr1, lr1/2, lr1/4 | max/min | "
          "C from W_* + 0.1 lr G | max/min |\n|---|---|---|---|---|---|---|")
    for cell in order:
        for fam in vr:
            k = f"{cell}|{fam}"
            if k not in H or k + "|star" not in H:
                continue
            r0 = [_num(x["ratio"]) for x in H[k]["floors"]]
            rs = [_num(x["ratio"]) for x in H[k + "|star"]["floors"]]
            lab = "AdamSAGA as written (0.9,0.999)" if fam.startswith("AdamSAGA") else fam[10:-6]
            mm = [f"{max(r) / min(r):.2f}" if all(math.isfinite(x) and x > 0 for x in r) else "-" for r in (r0, rs)]
            print(f"| {cell} | {lab} | {H[k]['lr1']:.3g} | " + ", ".join(f"{x:.3g}" for x in r0) + f" | {mm[0]} | "
                  + ", ".join(f"{x:.3g}" for x in rs) + f" | {mm[1]} |")
    print("\n| cell | (beta1, beta2) | lr1 | rate (nats/pass, median of 3 seeds) at lr1, lr1/2, lr1/4 | rate/lr | "
          "level at lr1, lr1/2, lr1/4 |\n|---|---|---|---|---|---|")
    for cell in order:
        for fam in [f"adam-rawv b=({b1:g},{b2:g})" for b1, b2 in ((0.0, 0.9), (0.9, 0.9), (0.9, 0.99), (0.9, 0.999),
                                                                     (0.0, 0.0))]:
            k = f"{cell}|{fam}"
            if k not in H:
                continue
            rates, lrs = [], []
            for x in H[k]["floors"]:
                v = [_num(t) for t in x["rate_nats_per_pass"] if math.isfinite(_num(t))]
                rates.append(float(np.median(v)) if v else float("nan"))
                lrs.append(_num(x["lr"]))
            rl = [r / l for r, l in zip(rates, lrs) if math.isfinite(r)]
            print(f"| {cell} | {fam[12:]} | {H[k]['lr1']:.3g} | "
                  + ", ".join("—" if not math.isfinite(r) else f"{r:.3f}" for r in rates) + " | "
                  + (", ".join(f"{x:.2f}" for x in rl) or "—") + " | "
                  + ", ".join(f"{_num(x['tail_median']):.1e}" for x in H[k]["floors"]) + " |")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    cmd = args[0]

    def opt(name, default=None):
        return args[args.index(name) + 1] if name in args else default
    if cmd == "validate":
        validate()
        return
    if cmd == "table":                                        # table [--in FILE] [--section fine] [--md]
        with open(opt("--in", os.path.join(ROOT, "adam", "results", "n2_screen.json"))) as f:
            data = json.load(f)
        if "--qsweep" in args:                                # table --qsweep [--full]
            print_qsweep(data["qsweep"], "--full" in args)
            return
        if opt("--section"):
            data = data[opt("--section")]
        (print_h7 if "--h7" in args else print_md if "--md" in args else print_table)(data)
        return
    if cmd == "qsweep":                                       # qsweep [--sections fine,axisfine] [--cells k:b,...]
        with open(os.path.join(ROOT, "adam", "results", "n2_screen.json")) as f:
            src = json.load(f)
        cells = [(c.split(":")[0], int(c.split(":")[1])) for c in opt("--cells", "").split(",") if c]
        workers = int(opt("--workers", len(os.sched_getaffinity(0))))
        t0, started = time.time(), time.strftime("%Y-%m-%d %H:%M:%S")
        q = qsweep(src, opt("--sections", "fine,axisfine").split(","), cells, workers, "--quick" in args)
        out = opt("--out", os.path.join(ROOT, "adam", "results", "n2_part_qs.json"))
        save(out, dict(qsweep=q, meta=dict(workers=workers, quick="--quick" in args, secs=time.time() - t0,
                                           started=started)))
        print_qsweep(q)
        print(f"total {time.time() - t0:.0f} s", flush=True)
        return
    if cmd == "merge-qsweep":                                 # merge-qsweep PART.json ...: key 'qsweep' of n2_screen.json
        out = os.path.join(ROOT, "adam", "results", "n2_screen.json")
        with open(out) as f:
            data = json.load(f)
        parts = [a for a in args[1:] if a.endswith(".json")]
        for p in parts:
            with open(p) as f:
                d = json.load(f)
            data.setdefault("qsweep", {}).update(d["qsweep"])
            data.setdefault("meta", {})[os.path.basename(p)] = d.get("meta", {})
        save(out, compact(data))
        print_qsweep(data["qsweep"])
        print(f"{out}: {os.path.getsize(out) / 1e6:.2f} MB")
        for p in parts:
            os.remove(p)
        return
    if cmd == "add-stay":                                     # add-stay SECTION PART.json ...: passes_stay_1e-6 of the
        out = os.path.join(ROOT, "adam", "results", "n2_screen.json")   # confirmation runs, from the per-pass traces
        with open(out) as f:                                  # of full-form part files (SECTION 'top' = coarse pass)
            data = json.load(f)
        D = data if args[1] == "top" else data[args[1]]
        n = 0
        for p in args[2:]:
            with open(p) as f:
                d = json.load(f)
            for cell, fams in d.get("confirm", {}).items():
                for fname, runs in fams.items():
                    tgt = {r["seed"]: r for r in D["confirm"][cell][fname]}
                    for r in runs:
                        tgt[r["seed"]]["passes_stay_1e-6"] = stay_from_trace(r["trace"])
                        n += 1
        save(out, compact(data))
        print(f"{n} runs updated; {out}: {os.path.getsize(out) / 1e6:.2f} MB")
        return
    if cmd == "compact":                                      # rewrite n2_screen.json in the compact form
        out = os.path.join(ROOT, "adam", "results", "n2_screen.json")
        with open(out) as f:
            data = json.load(f)
        for sec in [data] + [v for v in data.values() if isinstance(v, dict) and "confirm" in v]:
            sec.pop("table", None)                            # summary rows: recomputed by the command table
        save(out, compact(data))
        print(f"{out}: {os.path.getsize(out) / 1e6:.2f} MB")
        return
    if cmd in ("merge-fine", "merge-axis", "merge-axisfine"):  # add a pass to n2_screen.json as data["fine"] etc.
        out = os.path.join(ROOT, "adam", "results", "n2_screen.json")
        with open(out) as f:
            data = json.load(f)
        parts = [a for a in args[1:] if a.endswith(".json")]
        sec = cmd.split("-")[1]
        fine = data.get(sec) or dict(tune={}, confirm={}, h7={}, meta={})     # parts may be merged in several calls
        for p in parts:
            with open(p) as f:
                d = json.load(f)
            for k in ("tune", "confirm"):
                for cell, fams in d.get(k, {}).items():
                    fine[k].setdefault(cell, {}).update(fams)
            fine["h7"].update(d.get("h7", {}))
            fine["meta"][os.path.basename(p)] = d.get("meta", {})
        fine.pop("table", None)                                # summary rows: recomputed by the command table
        data.pop("table", None)
        data[sec] = fine
        save(out, compact(data))
        print_table(fine)
        print(f"{out}: {os.path.getsize(out) / 1e6:.2f} MB")
        for p in parts:
            os.remove(p)
        return
    if cmd == "merge":
        parts = [a for a in args[1:] if a.endswith(".json")]
        data = dict(tune={}, confirm={}, h7={}, validate=[], meta={})
        for p in parts:
            with open(p) as f:
                d = json.load(f)
            for k in ("tune", "confirm"):                      # cell -> family -> ...: merge per family
                for cell, fams in d.get(k, {}).items():
                    data[k].setdefault(cell, {}).update(fams)
            data["h7"].update(d.get("h7", {}))
            data["validate"] += d.get("validate", [])
            data["meta"][os.path.basename(p)] = d.get("meta", {})
        data["table"] = summary_rows(data)
        out = os.path.join(ROOT, "adam", "results", "n2_screen.json")
        save(out, compact(data))
        print_table(data)
        for p in parts:
            if os.path.abspath(p) != os.path.abspath(out):
                os.remove(p)
        return
    if cmd == "run":
        quick = "--quick" in args
        workers = int(opt("--workers", len(os.sched_getaffinity(0))))
        cells = []
        for c in opt("--cells", "soft-cond:1,soft-cond:16,ls-cond:1,ls-cond:16").split(","):
            k, b = c.split(":")
            cells.append((k, int(b)))
        out = opt("--out", os.path.join(ROOT, "adam", "results", "n2_part.json"))
        if opt("--families"):
            ONLY.extend(opt("--families").split(","))
        if "--skip-redundant" in args:                         # axis control: drop the near-duplicates of the coarse
            SKIP.extend(REDUNDANT)                             # pass (eps = 1e-8 copies of adam-vr, 'inc' refreshes)
        if "--fine" in args:                                   # --fine-from axis: centre on the axis-control pass
            with open(os.path.join(ROOT, "adam", "results", "n2_screen.json")) as f:
                src = json.load(f)
            FINE.update((src[opt("--fine-from")] if opt("--fine-from") else src)["tune"])
        t0 = time.time()
        data = dict(meta=dict(cells=cells, workers=workers, quick=quick, fine="--fine" in args,
                              started=time.strftime("%Y-%m-%d %H:%M:%S")))
        if "--validate" in args:
            data["validate"] = validate()
        for k in cells:
            problem(k[0])
        data["tune"] = tune(cells, workers, quick)
        data["meta"]["tune_secs"] = time.time() - t0
        save(out, data)
        if "--no-confirm" not in args:
            data["confirm"] = confirm(data["tune"], workers, quick)
            data["meta"]["confirm_secs"] = time.time() - t0
            save(out, data)
        if "--no-h7" not in args:
            data["h7"] = h7(data["tune"], workers, quick)
            data["meta"]["h7_secs"] = time.time() - t0
            save(out, data)
        print_table(data)
        print(f"total {time.time() - t0:.0f} s", flush=True)
        return
    print(__doc__)


if __name__ == "__main__":
    main()
