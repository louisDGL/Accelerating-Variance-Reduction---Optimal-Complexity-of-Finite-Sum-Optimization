#!/usr/bin/env python3
"""critic_free (Adam study): attack of the design 'free' (CS-SAGA, CS-SAGA-Muon; paper/adam/notes/design_free.md).

Reuses the designer's harness adam/experiments/proto_free.py (imported, never modified): same problems, same
estimators, same counting of passes, same selection rule (MNIST: median gap after 16 passes over tuning seeds 0, 1,
floored at 1e-11; digits / covtype: median passes to the target, misses penalized). Adds a copy of the designer's
importance-sampled loop with a choice of sampling law (ablation).

Subcommands (repository root). Heavy ones through the cluster helper, e.g.
  python3 adam/tools/cluster.py run -c 24 -t 9 -- python3 adam/experiments/critic_free.py headline
  headline : designer's selected MNIST configurations on the confirmation seeds 10-14 and fresh seeds 20-29,
             budget 65 passes, stop at a gap of 1e-10; passes to 1e-3 ... 1e-10. Then the law ablation (`ablate`).
  ablate   : sampling-law ablation at the designer's MNIST configurations (seeds 10-14): curvature x norm (the
             design), norm only (Lipschitz-type), curvature only, stored gradient norm ||r_i|| ||x_i|| (SRG-type),
             uniform with replacement.
  retune   : MNIST baselines tuned one step further (finer or extended grids around the designer's selections), the
             designer's selection rule, the selected configuration confirmed on seeds 10-14 and 20-29.
  batch    : MNIST with b = 32 and b = 512 (same grid protocol for 5 methods, tuning seeds 0, 1, confirmation 20-24).
  digits   : digits with lam in {1e-3, 1e-4, 1e-5}; the same q grid for SAGA-Muon and CS-SAGA-Muon; extended
             damping grids for the metric baselines.
  covtype  : local only (data outside the repository, PROTO_FREE_COVTYPE): damping grid of cov-SAGA / CS-SAGA
             extended below the designer's lower edge, and CS-SAGA with the norm-only law (ablation).
  extra    : digits lam 1e-4, designer's selected configurations on seeds 10-14 and 20 fresh seeds 20-39; digits
             lam 1e-5 with a q grid extended to slow cooldowns for SAGA-Muon and CS-SAGA-Muon.
  one      : one method at given configurations, batch size and seeds, e.g. cov-Adam at b = 32, or the covtype
             law ablation: one --problem covtype --method iscov --cfgs '[{"lr": 0.031254, "delta": 4.8833e-05,
             "alpha": 0.5, "law": "static"}]' --seeds 10,11,12,13,14 --passes 40 --workers 2
Results of the run of 22 Dec 2026 (21:00-21:25 CET) are quoted in the critic's return to the orchestrator.
Every subcommand prints its numbers; --out FILE writes them as JSON (keep FILE outside the repository).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proto_free as pf  # noqa: E402

P = pf.P
TARGETS = (1e-3, 1e-4, 1e-6, 1e-8, 1e-9, 1e-10)


# ------------------------------------------------------------------ importance-sampled loop with a choice of law
def run_law(kind, cfg, seed, passes, mark=None, stop_below=None):
    """Copy of the IS branch of proto_free.run (kinds 'ispolar', 'iscov'), with cfg['law'] in
    curv (s_i c_i, the design) | static (s_i) | curvonly (c_i) | gnorm (||r_i|| ||x_i||_M, stored gradient norm)."""
    X = P["Xt"]
    y, Y, K, lam, b, n, d = P["y"], P["Y"], P["K"], P["lam"], P["b"], P["n"], P["d"]
    h = P["h"]
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    W = np.zeros((K, d))
    Pt = np.full((n, K), 1.0 / K)
    R = Pt - Y
    mean_g = R.T @ X / n
    lr0, q = cfg["lr"], cfg.get("q", 1.0)
    alpha, law = cfg["alpha"], cfg["law"]
    mnorm = np.ones(d)
    if kind == "iscov":
        inv = 1.0 / (h + cfg["delta"])
        mnorm = inv
    xsq = np.einsum("ij,ij->i", X, X)
    xm = np.einsum("ij,ij,j->i", X, X, mnorm)
    sfac = np.sqrt(xsq * xm)

    def weight(rows, Pr, Rr):
        if law == "curv":
            return sfac[rows] * (1.0 - (Pr * Pr).sum(1))
        if law == "static":
            return sfac[rows].copy()
        if law == "curvonly":
            return 1.0 - (Pr * Pr).sum(1)
        if law == "gnorm":
            return np.sqrt(xm[rows]) * np.sqrt((Rr * Rr).sum(1))
        raise ValueError(law)
    acur = weight(np.arange(n), Pt, R)
    refresh_q = max(1, round(n / (20 * b)))
    e0 = pf.error_of(W, "eig")
    pts = [[1.0, e0]]
    cps = pf.checkpoints_upto(passes)
    ci, grads, steps, status, at_mark = 0, n, 0, "complete", None
    while grads + b <= passes * n:
        if steps % refresh_q == 0:
            wq = (1 - alpha) * acur / acur.sum() + alpha / n
            cum = np.cumsum(wq)
        idx = np.minimum(np.searchsorted(cum, draw.random(b) * cum[-1]), n - 1)
        wimp = 1.0 / (n * wq[idx])
        Xb = X[idx]
        Pb = pf.softmax_rows(Xb @ W.T)
        Rb = Pb - Y[idx]
        dR = Rb - R[idx]
        lr = lr0 * q ** (steps * b / n) if q != 1.0 else lr0
        omega = mean_g + lam * W + ((dR * wimp[:, None]).T @ Xb) / b
        u, first = np.unique(idx, return_index=True)
        mean_g += (dR[first].T @ Xb[first]) / n
        R[u] = Rb[first]
        acur[u] = weight(u, Pb[first], Rb[first])
        W -= lr * (omega * inv if kind == "iscov" else pf.polar_gauge(omega))
        steps += 1
        grads += b
        if ci < len(cps) and grads >= cps[ci] * n:
            err = pf.error_of(W, "eig")
            pts.append([round(grads / n, 4), err])
            while ci < len(cps) and grads >= cps[ci] * n:
                ci += 1
            if mark is not None and at_mark is None and grads / n >= mark - 1e-9:
                at_mark = err
            if not np.isfinite(err) or err > 10 * e0:
                status = "diverged"
                break
            if stop_below is not None and err <= stop_below:
                status = "stopped below %g" % stop_below
                break
    if status == "complete" and mark is not None and at_mark is None:
        at_mark = pts[-1][1]
    if status == "diverged":
        at_mark = float("inf")
    return {"method": kind, "cfg": cfg, "seed": seed, "points": pts, "at_mark": at_mark, "status": status}


def _task(t):
    who, cfg, seed, passes, mark, stop = t
    if who in ("ispolar", "iscov"):
        return run_law(who, cfg, seed, passes, mark=mark, stop_below=stop)
    return pf.run(who, cfg, seed, passes, mark=mark, stop_below=stop)


def pmap(tasks, workers):
    if workers <= 1:
        return [_task(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_task, tasks, chunksize=1)


def summary(runs, targets=TARGETS):
    """Per target: median passes (None if a seed misses), per-seed list."""
    out = {}
    for t in targets:
        per = [pf.passes_to(r["points"], t) for r in runs]
        ok = all(x is not None for x in per)
        out[str(t)] = dict(median=float(np.median(per)) if ok else None,
                           hits=f"{sum(x is not None for x in per)}/{len(per)}",
                           per_seed=[None if x is None else round(x, 2) for x in per])
    out["final"] = [float("%.3g" % r["points"][-1][1]) for r in runs]
    out["final_pass"] = [r["points"][-1][0] for r in runs]
    return out


def show(label, s, targets=TARGETS):
    cells = []
    for t in targets:
        e = s[str(t)]
        cells.append(f"{t:g}: {e['median'] if e['median'] is not None else 'miss ' + e['hits']}")
    print(f"  {label:44s} " + " | ".join(cells), flush=True)
    print(f"  {'':44s} per seed at 1e-6 {s['1e-06']['per_seed']}; final {s['final']}", flush=True)


def tune(who, cfgs, pr, workers, label):
    """Same selection rule as proto_free (median score over the tuning seeds)."""
    tasks = [(who, c, s, pr["tune_passes"], pr["mark"], None) for c in cfgs for s in pr["tune"]]
    res = pmap(tasks, workers)
    scored = []
    for c in cfgs:
        rs = [r for r in res if r["cfg"] == c]
        scored.append((pf.median_score(rs, pr), c))
    scored.sort(key=lambda e: e[0])
    print(f"  tuned {label}: {len(cfgs)} configs; best {scored[0][1]} score {scored[0][0]}; "
          f"next {[(e[1], e[0]) for e in scored[1:4]]}", flush=True)
    edge = {}
    for k in scored[0][1]:
        vals = sorted({c[k] for c in cfgs if k in c and isinstance(c[k], float)})
        if len(vals) > 1:
            edge[k] = "low edge" if scored[0][1][k] == vals[0] else ("high edge" if scored[0][1][k] == vals[-1] else "inside")
    print(f"    selected position in the grid: {edge}", flush=True)
    return scored[0][1], [[e[1], list(e[0])] for e in scored], edge


def confirm(who, cfg, seeds, budget, stop, workers):
    return pmap([(who, cfg, s, budget, None, stop) for s in seeds], workers)


def designer_selected(problem):
    D = json.loads(pf.OUT.read_text())[problem]["methods"]
    return {m: D[m]["selected"] for m in D}


# ------------------------------------------------------------------ subcommands
SEEDS_A = (10, 11, 12, 13, 14)
SEEDS_B = tuple(range(20, 30))


def cmd_headline(a, out):
    pf.setup("mnist")
    sel = designer_selected("mnist")
    out["headline"] = {}
    print("== MNIST headline, designer's selected configurations, budget 65, stop 1e-10", flush=True)
    for m in ("IS-SAGA-Muon", "IS-cov-SAGA", "cov-Adam", "cov-SAGA", "SAGA-Muon"):
        for tag, seeds in (("seeds 10-14", SEEDS_A), ("seeds 20-29", SEEDS_B)):
            rs = confirm(m, sel[m], seeds, 65, 1e-10, a.workers)
            s = summary(rs)
            out["headline"][f"{m} {tag}"] = dict(cfg=sel[m], summary=s)
            show(f"{m} {json.dumps(sel[m])} {tag}", s)
    cmd_ablate(a, out, setup=False)


def cmd_ablate(a, out, setup=True):
    if setup:
        pf.setup("mnist")
    sel = designer_selected("mnist")
    out["ablate"] = {}
    print("== MNIST sampling-law ablation at the designer's configurations (alpha 0.5; seeds 10-14; budget 65; stop 1e-10)",
          flush=True)
    for kind, base in (("ispolar", sel["IS-SAGA-Muon"]), ("iscov", sel["IS-cov-SAGA"])):
        for law, alpha in (("curv", 0.5), ("static", 0.5), ("curvonly", 0.5), ("gnorm", 0.5), ("curv", 1.0)):
            cfg = dict(base, alpha=alpha, law=law)
            rs = confirm(kind, cfg, SEEDS_A, 65, 1e-10, a.workers)
            s = summary(rs)
            out["ablate"][f"{kind} {law} alpha {alpha}"] = dict(cfg=cfg, summary=s)
            show(f"{kind} law={law} alpha={alpha}", s)


def grid(**axes):
    keys = list(axes)
    cfgs = [{}]
    for k in keys:
        cfgs = [dict(c, **{k: float(v)}) for c in cfgs for v in axes[k]]
    return cfgs


def cmd_retune(a, out):
    pf.setup("mnist")
    pr = pf.PROTO["mnist"]
    r2 = lambda c, ks: [c * 2.0 ** (k / 4.0) for k in ks]  # noqa: E731
    plan = {
        "cov-SAGA": grid(lr=r2(8.0, range(-2, 5)), delta=[0.8, 1.131, 1.6, 2.263, 3.2]),
        "cov-SAGA (cooldown)": grid(lr=[11.31, 16.0, 22.63], delta=[1.6], q=[0.75, 0.85, 0.92]),
        "cov-Adam": grid(lr=r2(0.011314, (-2, 0, 2, 4)), q=[0.7, 0.75, 0.8, 0.85], delta=[1.6]),
        "SAGA-Muon": grid(lr=r2(0.28284, (-4, -2, 0, 2, 4)), q=[0.7, 0.75, 0.8]),
    }
    out["retune"] = {}
    print("== MNIST baselines tuned one step further (designer's rule: median gap after 16 passes, seeds 0, 1)", flush=True)
    for label, cfgs in plan.items():
        who = label.split(" ")[0]
        best, table, edge = tune(who, cfgs, pr, a.workers, label)
        rec = dict(selected=best, n_configs=len(cfgs), table=table[:12], edge=edge)
        for tag, seeds in (("seeds 10-14", SEEDS_A), ("seeds 20-29", SEEDS_B)):
            s = summary(confirm(who, best, seeds, 65, 1e-10, a.workers))
            rec[tag] = s
            show(f"{label} {json.dumps(best)} {tag}", s)
        out["retune"][label] = rec


def method_grids(b):
    r = b / 128.0
    s2 = lambda c, ks: [c * 2.0 ** (k / 2.0) for k in ks]  # noqa: E731
    return {
        "IS-SAGA-Muon": ("ispolar", grid(lr=s2(0.2 * r, range(-2, 3)), q=[0.6, 0.65, 0.75], alpha=[0.5]), "curv"),
        "SAGA-Muon": ("SAGA-Muon", grid(lr=s2(0.2 * r, range(-2, 3)), q=[0.6, 0.65, 0.75, 0.85]), None),
        "cov-SAGA": ("cov-SAGA", grid(lr=s2(8.0, range(-3, 4)), delta=[0.8, 1.6, 3.2]), None),
        "IS-cov-SAGA": ("iscov", grid(lr=s2(8.0, range(-3, 4)), delta=[0.8, 1.6, 3.2], alpha=[0.5]), "curv"),
        "cov-Adam": ("cov-Adam", grid(lr=s2(0.011314 * r, range(-2, 3)), q=[0.65, 0.75, 0.85], delta=[1.6]), None),
    }


def cmd_batch(a, out):
    pf.setup("mnist")
    pr = dict(pf.PROTO["mnist"])
    out["batch"] = {}
    for b in [int(x) for x in a.bs.split(",")]:
        P["b"] = b
        print(f"== MNIST b = {b} (same grid protocol for every method; tuning seeds 0, 1; confirmation 20-24)", flush=True)
        for label, (who, cfgs, law) in method_grids(b).items():
            if law:
                cfgs = [dict(c, law=law) for c in cfgs]
            best, table, edge = tune(who, cfgs, pr, a.workers, f"{label} b={b}")
            s = summary(confirm(who, best, SEEDS_B[:5], 65, 1e-10, a.workers))
            out["batch"][f"{label} b={b}"] = dict(selected=best, n_configs=len(cfgs), edge=edge, table=table[:6],
                                                 summary=s)
            show(f"{label} b={b} {json.dumps(best)}", s)


def set_lam_digits(lam):
    pf.setup("digits")
    P["lam"] = lam
    W, f, g = pf.solve_ref(P["X"], P["y"], P["K"], lam)
    P["fref"], P["Wstar"], P["ref_gradnorm"] = f, W, g
    P["Wstar_t"] = W @ P["V"]
    P["Wstar_sq"] = float(np.vdot(W, W))
    print(f"  digits lam {lam:g}: F* {f!r}, ||grad|| {g:.1e}", flush=True)


def cmd_digits(a, out):
    pr = pf.PROTO["digits"]
    out["digits"] = {}
    for lam in [float(x) for x in a.lams.split(",")]:
        set_lam_digits(lam)
        u = float(P["h"].sum()) / P["d"]
        s2 = lambda c, ks: [c * 2.0 ** (k / 2.0) for k in ks]  # noqa: E731
        qs = [0.65, 0.75, 0.85, 0.95]
        plan = {
            "IS-SAGA-Muon": ("ispolar", grid(lr=s2(0.1, range(-2, 5)), q=qs, alpha=[0.5]), "curv"),
            "SAGA-Muon": ("SAGA-Muon", grid(lr=s2(0.1, range(-2, 5)), q=qs), None),
            "cov-SAGA": ("cov-SAGA", grid(lr=s2(11.3, range(-2, 5)), delta=[x * u for x in (1, 10, 30, 100, 300)]),
                         None),
            "IS-cov-SAGA": ("iscov", grid(lr=s2(22.6, range(-2, 5)), delta=[x * u for x in (1, 10, 30, 100, 300)],
                                          alpha=[0.5]), "curv"),
            "cov-Adam": ("cov-Adam", grid(lr=s2(0.045, range(-2, 3)), q=[0.75, 0.85, 0.95],
                                          delta=[x * u for x in (1, 10, 100)]), None),
        }
        print(f"== digits lam {lam:g} (b 16; same q grid for both polar methods; tuning seeds 0, 1; "
              f"confirmation 20-24)", flush=True)
        for label, (who, cfgs, law) in plan.items():
            if law:
                cfgs = [dict(c, law=law) for c in cfgs]
            best, table, edge = tune(who, cfgs, pr, a.workers, f"{label} lam={lam:g}")
            s = summary(confirm(who, best, SEEDS_B[:5], pr["budget"], 1e-10, a.workers))
            out["digits"][f"{label} lam={lam:g}"] = dict(selected=best, n_configs=len(cfgs), edge=edge,
                                                        table=table[:6], summary=s)
            show(f"{label} lam={lam:g} {json.dumps(best)}", s)


def cmd_extra(a, out):
    """digits: robustness of the designer's selected CS-SAGA-Muon over 25 seeds (lam 1e-4), and lam 1e-5 with a grid
    extended to slower cooldowns for both polar methods (SAGA-Muon sat at a corner of the first grid)."""
    pr = pf.PROTO["digits"]
    out["extra"] = {}
    set_lam_digits(1e-4)
    sel = designer_selected("digits")
    for m in ("IS-SAGA-Muon", "SAGA-Muon", "IS-cov-SAGA"):
        for tag, seeds in (("seeds 10-14", SEEDS_A), ("seeds 20-39", tuple(range(20, 40)))):
            s = summary(confirm(m, sel[m], seeds, pr["budget"], 1e-10, a.workers))
            out["extra"][f"digits lam=1e-4 {m} designer cfg {tag}"] = dict(cfg=sel[m], summary=s)
            show(f"digits lam=1e-4 {m} {json.dumps(sel[m])} {tag}", s)
    set_lam_digits(1e-5)
    s2 = lambda c, ks: [c * 2.0 ** (k / 2.0) for k in ks]  # noqa: E731
    for label, who, law in (("SAGA-Muon", "SAGA-Muon", None), ("IS-SAGA-Muon", "ispolar", "curv")):
        cfgs = grid(lr=s2(0.05, range(-4, 4)), q=[0.85, 0.9, 0.95, 0.97, 0.98])
        if law:
            cfgs = [dict(c, alpha=0.5, law=law) for c in cfgs]
        best, table, edge = tune(who, cfgs, pr, a.workers, f"{label} lam=1e-5 extended")
        s = summary(confirm(who, best, SEEDS_B[:5], pr["budget"], 1e-10, a.workers))
        out["extra"][f"digits lam=1e-5 {label} extended grid"] = dict(selected=best, edge=edge, table=table[:6],
                                                                       summary=s)
        show(f"{label} lam=1e-5 extended {json.dumps(best)}", s)


def cmd_one(a, out):
    """One method at given configurations (JSON list), batch size and seeds (MNIST by default)."""
    pf.setup(a.problem)
    if a.b:
        P["b"] = a.b
    out["one"] = []
    for cfg in json.loads(a.cfgs):
        s = summary(confirm(a.method, cfg, [int(x) for x in a.seeds.split(",")], a.passes, 1e-10, a.workers))
        out["one"].append(dict(method=a.method, cfg=cfg, b=P["b"], summary=s))
        show(f"{a.method} b={P['b']} {json.dumps(cfg)}", s)


def cmd_covtype(a, out):
    pf.setup("covtype")
    pr = pf.PROTO["covtype"]
    out["covtype"] = {}
    md = float(np.median(P["h"]))
    s2 = lambda c, ks: [c * 2.0 ** (k / 2.0) for k in ks]  # noqa: E731
    plan = {
        "cov-SAGA": ("cov-SAGA", grid(lr=s2(0.0625, range(-4, 3)), delta=[x * md for x in (0.003, 0.01, 0.03, 0.1)]),
                     None),
        "IS-cov-SAGA": ("iscov", grid(lr=s2(0.0442, range(-4, 3)), delta=[x * md for x in (0.003, 0.01, 0.03, 0.1)],
                                      alpha=[0.5]), "curv"),
        "IS-cov-SAGA static law": ("iscov", grid(lr=s2(0.0442, range(-4, 3)),
                                                 delta=[x * md for x in (0.003, 0.01, 0.03, 0.1)], alpha=[0.5]),
                                   "static"),
    }
    print(f"== covtype (subsample 50,000; b 128; damping grid extended below the designer's lower edge 0.1 x median "
          f"eigenvalue = {0.1 * md:.4g})", flush=True)
    for label, (who, cfgs, law) in plan.items():
        if law:
            cfgs = [dict(c, law=law) for c in cfgs]
        best, table, edge = tune(who, cfgs, pr, a.workers, label)
        s = summary(confirm(who, best, SEEDS_A, pr["budget"], 1e-10, a.workers))
        out["covtype"][label] = dict(selected=best, n_configs=len(cfgs), edge=edge, table=table[:6], summary=s)
        show(f"{label} {json.dumps(best)}", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["headline", "ablate", "retune", "batch", "digits", "covtype", "extra", "one"])
    ap.add_argument("--problem", default="mnist")
    ap.add_argument("--method", default="cov-Adam")
    ap.add_argument("--cfgs", default="[]")
    ap.add_argument("--b", type=int, default=0)
    ap.add_argument("--seeds", default="20,21,22,23,24")
    ap.add_argument("--passes", type=float, default=45)
    ap.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0))))
    ap.add_argument("--bs", default="32,512")
    ap.add_argument("--lams", default="1e-3,1e-4,1e-5")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = {"cmd": a.cmd}
    t0 = time.time()
    {"headline": cmd_headline, "ablate": cmd_ablate, "retune": cmd_retune, "batch": cmd_batch,
     "digits": cmd_digits, "covtype": cmd_covtype, "extra": cmd_extra, "one": cmd_one}[a.cmd](a, out)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out))
    print("JSON " + json.dumps(out, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
