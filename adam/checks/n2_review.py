"""Review checks of note N2 (paper/adam/notes/n2_screening.md), by the reviewer of numerical work, 22 Dec 2026.

Rerunnable from the repository root; prints everything it measures and writes no file.
  python3 adam/checks/n2_review.py headline              # headline numbers, tuning reach and budgets from the JSON
  python3 adam/checks/n2_review.py exponent              # least-squares exponent of level ~ lr^k from the h7 data
  python3 adam/checks/n2_review.py rerun   [--workers N] [--which b1|b16|all]   # stored configurations, same seeds
  python3 adam/checks/n2_review.py horizon [--workers N] [--cell ls-cond:16] [--families "A;B"]
        retune the refined-pass families of one cell on THEIR OWN refined grids and tuning seeds (0-4) with the
        same score rule but a 300-pass tuning horizon (instead of 60), then confirm the selection on seeds 20-29
  python3 adam/checks/n2_review.py qstar   [--workers N] [--which b16|b1]
        finer q grid around the reported threshold q*, three lr_0 (lr0/2, lr0, 2 lr0), 8 seeds (10-17), 300 passes
  python3 adam/checks/n2_review.py stall   [--workers N]
        raw-v (0, 0.9) on ls-cond b = 16: 1000 passes, and a variant whose v is lagged by one step
Heavy subcommands go through python3 adam/tools/cluster.py run -c 28 -t 9 -- python3 adam/checks/n2_review.py ...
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
sys.path.insert(0, os.path.join(ROOT, "adam", "experiments"))
import n2_screen as S  # noqa: E402  (inserts adam/lab, muon, muon/experiments in sys.path)
import vradam as V  # noqa: E402
from lab import vrmuon  # noqa: E402

JSON = os.path.join(ROOT, "adam", "results", "n2_screen.json")


def load():
    with open(JSON) as f:
        return json.load(f)


def num(v):
    return S._num(v)


def workers():
    a = sys.argv
    if "--workers" in a:
        return int(a[a.index("--workers") + 1])
    return max(1, len(os.sched_getaffinity(0)))


def opt(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


def pool_map(fn, tasks, nw):
    if nw <= 1:
        return [fn(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(nw) as p:
        return p.map(fn, tasks, chunksize=1)


# ------------------------------------------------------------------------------------------------------------ headline
def headline():
    D = load()
    F = D["fine"]
    rows = {}
    for cell in S.CELLS:
        conf = F["confirm"][cell]
        med = {fn: float(np.median([num(r["passes_to"]) for r in runs])) for fn, runs in conf.items()}
        rows[cell] = med
    rec = "SAGA-Muon recipe (polar, vr_muon)"
    print("cell | cov | recipe | B-SAGA | best table-fed Adam-type (no sign control, no AdamSAGA) | ratio to recipe | "
          "sign | SAGA")
    for cell, med in rows.items():
        adam = {fn: v for fn, v in med.items() if (fn.startswith("adam-vr") or fn.startswith("adam-rawv"))
                and fn != "adam-vr b=(0,0) eps=0"}
        best = min(adam, key=adam.get)
        print(f"{cell} | {med['cov-metric SAGA']:.1f} | {med[rec]:.1f} | {med['B-SAGA']:.1f} | {best} {adam[best]:.1f} | "
              f"{adam[best] / med[rec]:.3f} (vs cov {adam[best] / med['cov-metric SAGA']:.2f}) | "
              f"{med['adam-vr b=(0,0) eps=0']:.1f} | {med['SAGA']:.1f}")
    # tuning reach of the selected point (number of the 5 tuning seeds that reached 1e-6 within 60 passes)
    print("\nselected points whose 60-pass tuning had 0 of 5 seeds reaching 1e-6 (selection by the miss penalty):")
    for sec in ("fine", "axisfine"):
        for cell, fams in D[sec]["tune"].items():
            for fn, f in fams.items():
                best = f["selection"]["best"]
                P = f["points"]
                nk = len(P["keys"])
                br = [r for r in P["rows"] if all(abs(num(r[i]) - num(best[k])) <= 1e-4 * abs(num(best[k]))
                                                  for i, k in enumerate(P["keys"]))]
                reach = br[0][nk + 1] if br else None
                conf = D[sec]["confirm"][cell].get(fn, [])
                p = [num(r["passes_to"]) for r in conf]
                if reach == 0:
                    print(f"  {sec:8s} {cell:15s} {fn:55s} confirmed median {np.median(p):7.1f} "
                          f"({sum(map(math.isfinite, p))}/{len(p)}), score {num(f['selection']['score']):.1f}")


# ------------------------------------------------------------------------------------------------------------ exponent
def exponent():
    D = load()
    print("least-squares slope of log(level) against log(lr) over lr1, lr1/2, lr1/4 (2 = the lr^2 law)")
    for sec in ("fine", "axisfine"):
        for k, e in D[sec]["h7"].items():
            if "adam-vr" not in k and "AdamSAGA" not in k:
                continue
            lr = np.array([num(x["lr"]) for x in e["floors"]])
            lv = np.array([num(x["tail_median"]) for x in e["floors"]])
            if not np.all(np.isfinite(lv)) or np.any(lv <= 0):
                continue
            s = np.polyfit(np.log(lr), np.log(lv), 1)[0]
            print(f"  {sec:8s} {k:60s} slope {s:6.3f}  levels {', '.join(f'{x:.2e}' for x in lv)}")


# ------------------------------------------------------------------------------------------------------------ rerun
RERUN = [  # (section, cell, family, kind, seeds, passes)
    ("fine", "soft-cond|b=1", "SAGA-Muon recipe (polar, vr_muon)", "confirm", range(20, 30), 60.0),
    ("fine", "soft-cond|b=1", "adam-vr b=(0,0.9) eps=0", "confirm", range(20, 30), 60.0),
    ("fine", "ls-cond|b=16", "adam-vr b=(0.9,0.9) eps=0", "confirm", range(20, 30), 300.0),
    ("fine", "ls-cond|b=16", "cov-metric SAGA", "confirm", range(20, 30), 60.0),
    ("fine", "soft-cond|b=16", "AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1", "confirm", range(20, 30),
     300.0),
    ("fine", "ls-cond|b=16", "SAGA", "confirm", range(20, 30), 300.0),
]


def _task(cell, f, pt, seed, passes, kind="confirm"):
    key, b = cell.split("|b=")
    return (kind, key, int(b), "x", f["method"], pt, f.get("unit"), f["base"], seed, passes, None)


def _run_task(t):
    out = S.task_run(t)
    return out


def rerun():
    D = load()
    which = opt("--which", "all")
    tasks, meta = [], []
    for sec, cell, fn, kind, seeds, passes in RERUN:
        b = int(cell.split("|b=")[1])
        if which == "b1" and b != 1 or which == "b16" and b == 1:
            continue
        f = D[sec]["tune"][cell][fn]
        for s in seeds:
            tasks.append(_task(cell, f, f["selection"]["best"], s, passes))
            meta.append((sec, cell, fn, s, passes))
    t0 = time.time()
    res = pool_map(_run_task, tasks, workers())
    print(f"rerun: {len(tasks)} runs in {time.time() - t0:.0f} s")
    by = {}
    for (sec, cell, fn, s, passes), r in zip(meta, res):
        by.setdefault((sec, cell, fn, passes), []).append((s, r))
    for (sec, cell, fn, passes), lst in by.items():
        stored = {r["seed"]: r for r in D[sec]["confirm"][cell][fn]}
        dmax, rows = 0.0, []
        for s, r in lst:
            st = stored[s]
            a, b_ = num(r["passes_to"]), num(st["passes_to"])
            same = (a == b_) or (not math.isfinite(a) and not math.isfinite(b_))
            if math.isfinite(a) and math.isfinite(b_):
                dmax = max(dmax, abs(a - b_))
            extra = ""
            if passes >= 300:
                extra = f" lowest {r['floor_min']:.3g} vs {num(st['floor_min']):.3g}; final {r['final']:.3g} vs " \
                        f"{num(st['final']):.3g}"
            rows.append(f"    seed {s}: passes_to {a} vs stored {b_} {'=' if same else 'DIFF'}{extra}")
        mine = [num(r['passes_to']) for _, r in lst]
        print(f"{sec} {cell} {fn} ({passes:g} passes): median {np.median(mine):.2f} vs stored "
              f"{np.median([num(stored[s]['passes_to']) for s, _ in lst]):.2f}; max |diff| {dmax:.3g}")
        for x in rows:
            print(x)


# ------------------------------------------------------------------------------------------------------------ horizon
def horizon():
    D = load()
    key, b = opt("--cell", "ls-cond:16").split(":")
    b = int(b)
    cell = f"{key}|b={b}"
    only = opt("--families")                           # substrings separated by ';' (family names contain commas)
    only = only.split(";") if only else None
    budget = 300.0
    sec = "axisfine" if "axis" in key else "fine"
    fams = {fn: f for fn, f in D[sec]["tune"][cell].items()             # '=NAME': exact family name
            if not only or any((fn == s[1:]) if s.startswith("=") else (s in fn) for s in only)}
    tasks = []
    for fn, f in fams.items():
        for pt in S.points(dict(grid=f["grid"])):
            for s in S.FINE_TUNE_SEEDS:
                tasks.append(("tune", key, b, fn, f["method"], pt, f.get("unit"), f["base"], s, budget, S.TOL * 1e-3))
    t0 = time.time()
    res = pool_map(_run_task, tasks, workers())
    print(f"horizon {cell}: {len(tasks)} tuning runs (300-pass horizon) in {time.time() - t0:.0f} s", flush=True)
    runs = {}
    for r in res:
        runs.setdefault(r["family"], {}).setdefault(S.pkey(r["point"]), []).append(r)
    sel = {}
    for fn, f in fams.items():
        sc = sorted(((S.score(rs, budget), json.loads(k), sum(math.isfinite(x["passes_to"]) for x in rs))
                     for k, rs in runs[fn].items()), key=lambda x: x[0])
        sel[fn] = sc[0]
        g = f["grid"][f["axis"]]
        edge = sc[0][1][f["axis"]] in (min(g), max(g))
        print(f"  {fn:55s} 300-pass selection {sc[0][1]} score {sc[0][0]:.1f} reach {sc[0][2]}/5"
              f"{' EDGE' if edge else ''}; 60-pass selection {f['selection']['best']}", flush=True)
    ctasks, cmeta = [], []
    for fn, f in fams.items():
        if not math.isfinite(sel[fn][0]):
            continue
        for s in S.FINE_CONFIRM_SEEDS:
            ctasks.append(("confirm", key, b, fn, f["method"], sel[fn][1], f.get("unit"), f["base"], s, 300.0, None))
            cmeta.append(fn)
    res = pool_map(_run_task, ctasks, workers())
    by = {}
    for fn, r in zip(cmeta, res):
        by.setdefault(fn, []).append(r)
    print(f"confirmation on seeds 20-29, 300 passes (passes to 1e-6: median [min, max] (reached); stays below from;"
          f" stored 60-pass-tuned median):")
    out = []
    for fn, rs in by.items():
        p = [r["passes_to"] for r in rs]
        st = [r["passes_stay_1e-6"] for r in rs]
        old = [num(r["passes_to"]) for r in D[sec]["confirm"][cell][fn]]
        out.append((np.median(p), f"  {fn:55s} {np.median(p):7.1f} [{min(p):.1f}, {max(p):.1f}] "
                                  f"({sum(map(math.isfinite, p))}/10); stay {np.median(st):.1f}; "
                                  f"stored {np.median(old):.1f} ({sum(map(math.isfinite, old))}/10); "
                                  f"lowest rel median {np.median([r['floor_min'] for r in rs]):.2e}"))
    for _, line in sorted(out, key=lambda x: (x[0] if math.isfinite(x[0]) else 1e9)):
        print(line)


# ------------------------------------------------------------------------------------------------------------ qstar
QCASES = {
    "b16": [("soft-cond|b=16", "adam-vr b=(0.9,0.9) eps=0", 0.2, (0.8, 0.84, 0.86, 0.88, 0.9, 0.92)),
            ("ls-cond|b=16", "adam-vr b=(0.9,0.99) eps=0", 0.8, (0.9, 0.92, 0.93, 0.94, 0.95, 0.96)),
            ("ls-cond|b=16", "adam-vr b=(0.9,0.9) eps=0", 0.8, (0.9, 0.92, 0.93, 0.94, 0.95, 0.96))],
    "b1": [("ls-cond|b=1", "adam-vr b=(0,0.9) eps=0", 0.0707107, (0.85, 0.875, 0.9, 0.925)),
           ("soft-cond|b=1", "adam-vr b=(0,0) eps=0", 0.0707107, (0.75, 0.775, 0.8, 0.825))],
}


def qstar():
    D = load()
    which = opt("--which", "b16")
    nseeds = 8 if which == "b16" else 6
    tasks, meta = [], []
    for cell, fn, lr0, qs in QCASES[which]:
        f = D["fine"]["tune"][cell][fn]
        key, b = cell.split("|b=")
        for lr in (lr0 / 2, lr0, 2 * lr0):
            for q in qs:
                for s in range(10, 10 + nseeds):
                    tasks.append(("qsweep", key, int(b), fn, f["method"], dict(lr=lr, q=q), None, f["base"], s, 300.0,
                                  None))
                    meta.append((cell, fn, lr, q, s))
    t0 = time.time()
    res = pool_map(_run_task, tasks, workers())
    print(f"qstar {which}: {len(tasks)} runs in {time.time() - t0:.0f} s")
    by = {}
    for (cell, fn, lr, q, s), r in zip(meta, res):
        by.setdefault((cell, fn, lr), {}).setdefault(q, []).append(r)
    for (cell, fn, lr), d in by.items():
        print(f"{cell} {fn} lr0 = {lr:.4g}: q: tracking ratio per seed | lowest rel median | passes to 1e-6 median"
              f" (reached)")
        for q, rs in sorted(d.items()):
            rat = [S.tracking_ratio(r["trace"], q) for r in rs]
            p = [r["passes_to"] for r in rs]
            print(f"   q={q:<6g} ratio " + " ".join(f"{x:5.2f}" for x in rat) +
                  f" | median {np.nanmedian(rat):5.2f} | lowest {np.median([r['floor_min'] for r in rs]):.1e} | "
                  f"p1e-6 {np.median(p):.1f} ({sum(map(math.isfinite, p))}/{len(p)})", flush=True)


# ------------------------------------------------------------------------------------------------------------ stall
def run_rawv_lag(prob, cfg, seed, passes):
    """adam-rawv with v lagged by one step (the step uses v_{t-1}, so the preconditioner is independent of the
    current batch); otherwise identical to vradam.run(method='adam-rawv') (no softmax centring needed: least
    squares only)."""
    assert prob.loss == "ls"
    n, K, d, lam, X = prob.n, prob.K, prob.d, prob.lam, prob.X
    b = int(cfg["b"])
    W = np.zeros((K, d))
    Ws = prob.W_star
    D0 = float(np.vdot(W - Ws, W - Ws))
    algo = vrmuon.VRMuon(prob, estimator="saga", batch=b, placement="euclid", gamma=1.0)
    st = algo.init_state(W)
    ge = algo.init_cost
    n_iters = int(np.ceil(passes * n / b - ge / b))
    rng = np.random.default_rng(seed)
    beta1, beta2, eps, lr = cfg["beta1"], cfg["beta2"], cfg["eps"], cfg["lr"]
    m = np.zeros((K, d))
    v = None
    b1t = b2t = 1.0
    rel = []
    info = {"buf": None, "Sbar": None}
    t = 0
    for B, coin in vrmuon._draws(rng, n, b, n_iters, False, None, "iid"):
        m0, c, aux = algo.pieces(W, st, B, coin)
        g = m0 + c
        graw = np.outer(aux[0], X[B]) + lam * W if b == 1 else aux.T @ X[B] / b + lam * W
        m = beta1 * m + (1 - beta1) * g
        b1t *= beta1
        if v is None:                                   # first step: no lag available, use the current square
            v = (1 - beta2) * graw * graw
            b2t *= beta2
        vh = v / (1 - b2t)
        S_ = lr * (m / (1 - b1t)) / (np.sqrt(vh) + eps)
        v = beta2 * v + (1 - beta2) * graw * graw        # update AFTER the step: used from the next step on
        b2t *= beta2
        ge += algo.commit(W, st, B, coin, aux, info)
        W = W - S_
        t += 1
        if t % max(1, n // b) == 0:
            E = W - Ws
            rel.append(float(np.vdot(E, E)) / D0)
            if not np.isfinite(rel[-1]) or rel[-1] > 1e8:
                break
    return np.array(rel)


def _stall_task(t):
    kind, lr, seed, passes = t
    prob = S.problem("ls-cond")
    cfg = dict(b=16, beta1=0.0, beta2=0.9, eps=1e-8, lr=lr, q=1.0)
    if kind == "lag":
        rel = run_rawv_lag(prob, cfg, seed, passes)
    else:
        if kind == "b1=0.5":
            cfg["beta1"] = 0.5
        if kind == "b2=0.99":
            cfg["beta2"] = 0.99
        r = V.run(prob, "adam-rawv", cfg, seed=seed, passes=passes)
        pas, rr = r["passes"], r["rel"]
        idx = np.minimum(np.searchsorted(pas, np.arange(1, int(pas[-1]) + 1) - 1e-9), len(pas) - 1)
        rel = rr[idx]
    return (kind, lr, seed, rel)


def stall():
    tasks = []
    for kind, passes in (("plain", 1000.0), ("lag", 300.0), ("b1=0.5", 300.0), ("b2=0.99", 300.0)):
        for lr in (0.141421, 0.0707107, 0.0353553):
            for s in (10, 11, 12):
                tasks.append((kind, lr, s, passes))
    t0 = time.time()
    res = pool_map(_stall_task, tasks, workers())
    print(f"stall: {len(tasks)} runs in {time.time() - t0:.0f} s; raw-v on ls-cond b=16, eps=1e-8, constant lr;"
          f" rel at passes 50/100/200/300/600/1000 and min")
    for kind, lr, s, rel in res:
        pick = [rel[k - 1] if len(rel) >= k else float("nan") for k in (50, 100, 200, 300, 600, 1000)]
        print(f"  {kind:8s} lr={lr:.4g} seed {s}: " + " ".join(f"{x:.1e}" for x in pick) + f" | min {np.min(rel):.1e}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    dict(headline=headline, exponent=exponent, rerun=rerun, horizon=horizon, qstar=qstar, stall=stall).get(
        cmd, lambda: print(__doc__))()
