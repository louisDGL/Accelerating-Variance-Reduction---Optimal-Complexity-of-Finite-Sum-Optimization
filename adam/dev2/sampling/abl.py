"""Ablation "batch law x dataset" at equal metric and step (lineage "sampling"). Run from the root of the private
copy, inside a cluster job:

    python3 work/abl.py --engine curv|tas --dataset D [--seeds 0,1,2] [--mults 0.5,1,2] [--laws a,b,...]

Engine "curv": the method adam_curv_psi of design_adam_curv (every option of its file, engine copy _smp_curv.py),
engine "tas": adam_visit of design_adam_sparse (engine copy _smp_tas.py). Only the batch law changes between the
lines. The step is the value selected by the evaluator's registered tuning of the base method on the dataset
(table LR below, copied from the stored cells of the evaluator and, for mnist, of the designers), times each
multiplier of --mults: a law is not charged for a step tuned for another law. Seeds below 10 only. Every run stops
at a relative gap of 1e-6 or at 100 passes. Figure: passes + matrix passes at the first checkpoint at or below
1e-6; per law and multiplier the median over the seeds (a failure counts as infinite) and the number reaching.
"""
import argparse
import math
import os
import sys
import types
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import run as harness  # noqa: E402

LR = {
    "curv": {"codrna": 0.04585020216023356, "connect4": 0.02292510108011678, "ijcnn1": 0.05452538663326289,
             "mnist": 0.005731275270029195, "mushrooms": 0.6168843301631763, "phishing": 0.09170040432046712,
             "protein": 0.016210494433137622, "seismic": 0.10905077326652578, "sensorless": 0.25936791093020195,
             "shuttle": 1.2337686603263527, "w8a": 0.04585020216023356},
    "tas": {"codrna": (5.3817370576237735, 1.5874010519681994), "connect4": (0.04204482076268573, 1.0),
            "ijcnn1": (0.6727171322029717, 1.5874010519681994), "mnist": (0.6727171322029717, 2.5198420997897464),
            "mushrooms": (0.2, 1.0), "phishing": (3.8054627680087076, 16.0),
            "protein": (0.6727171322029717, 0.6299605249474366), "rcv1": (0.47568284600108846, 2.5198420997897464),
            "realsim": (0.2, 0.0625), "seismic": (0.6727171322029717, 0.25),
            "sensorless": (0.08408964152537146, 0.39685026299204984), "shuttle": (0.23784142300054423, 1.0),
            "w8a": (0.014865088937534014, 0.15749013123685915)},
}


def L(**kw):
    return {"_order": "law", "_law": kw}


def T(**kw):
    return {"_est": "law", "_law": kw}


# name -> overrides of the base method (cfg keys starting with "_")
LAWS = {
    "curv": {
        "base(strat)": {},                                                    # adam_curv_psi as submitted
        "rr": {"_order": "rr", "_rrw": False},                                # permutation, plain SAGA weight
        "rrw": L(law="rrw"),                                                  # permutation, visit weight
        "srw-norm": L(law="srw", score="norm"),
        "srw-curv": L(law="srw", score="curv"),
        "mix-curv-psi": L(law="mix", score="curv", share=0.5, share_rule="psi"),   # = base, through the module
        "mix-curv-.25": L(law="mix", score="curv", share=0.25, share_rule="fixed"),
        "mix-curv-.5": L(law="mix", score="curv", share=0.5, share_rule="fixed"),
        "mix-norm-psi": L(law="mix", score="norm", share=0.5, share_rule="psi"),
        "mix-resid-psi": L(law="mix", score="resid", share=0.5, share_rule="psi"),
        "mix-resid-.25": L(law="mix", score="resid", share=0.25, share_rule="fixed"),
        "mix-root-psi": L(law="mix", score="curv", power=0.5, share=0.5, share_rule="psi"),
        "mix-root-.25": L(law="mix", score="curv", power=0.5, share=0.25, share_rule="fixed"),
        "mix-curv-psi-visit": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"),
        "mix-curv-psi-refresh": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="refresh"),
        "imp-curv": L(law="imp", score="curv"),
        "lev8(strat,sigma)": {"_law_metric": "sigma", "_law_rank": 8},        # leverage-type sizes, 8 directions
    },
    "tas": {
        "base(visit)": {},                                                    # adam_visit as submitted
        "rr": {"_est": "saga"},                                               # permutation, plain SAGA weight
        "rrw": T(law="rrw"),                                                  # = base, through the module
        "srw-curv": T(law="srw", score="curv"),
        "srw-resid": T(law="srw", score="resid"),
        "mix-curv-psi": T(law="mix", score="curv", share=0.5, share_rule="psi"),
        "mix-curv-.25": T(law="mix", score="curv", share=0.25, share_rule="fixed"),
        "mix-curv-.5": T(law="mix", score="curv", share=0.5, share_rule="fixed"),
        "mix-resid-.25": T(law="mix", score="resid", share=0.25, share_rule="fixed"),
        "mix-resid-.5": T(law="mix", score="resid", share=0.5, share_rule="fixed"),
        "mix-root-.25": T(law="mix", score="curv", power=0.5, share=0.25, share_rule="fixed"),
        "mix-curv-.25-visit": T(law="mix", score="curv", share=0.25, share_rule="fixed", weights="visit"),
        "mix-resid-.5-visit": T(law="mix", score="resid", share=0.5, share_rule="fixed", weights="visit"),
        "mix-curv-.25-refresh": T(law="mix", score="curv", share=0.25, share_rule="fixed", weights="refresh"),
        "imp-curv": T(law="imp", score="curv"),
        "imp-resid": T(law="imp", score="resid"),
    },
}

LEV = {"_law_metric": "sigma"}
LAWS2 = {
    "curv": {
        "base(strat)": {},
        "mix-curv-pmax": L(law="mix", score="curv", share=0.5, share_rule="psimax", share_min=0.25),
        "mix-curv-.375": L(law="mix", score="curv", share=0.375, share_rule="fixed"),
        "mix-curv-psi-fl.03": L(law="mix", score="curv", share=0.5, share_rule="psi", floor=0.03),
        "mix-curv-psi-fl.3": L(law="mix", score="curv", share=0.5, share_rule="psi", floor=0.3),
        "mix-curv-psi-lip.25": L(law="mix", score="curv", share=0.5, share_rule="psi", lip=0.25),
        "mix-curv-psi-lip4": L(law="mix", score="curv", share=0.5, share_rule="psi", lip=4.0),
        "mix-curv-psi-visit": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"),
        "mix-curv-.25-visit": L(law="mix", score="curv", share=0.25, share_rule="fixed", weights="visit"),
        "mix-kappa-.25": L(law="mix", score="kappa", share=0.25, share_rule="fixed"),
        "lev8": dict(L(law="mix", score="curv", share=0.5, share_rule="psi"), _law_rank=8, **LEV),
        "levK": dict(L(law="mix", score="curv", share=0.5, share_rule="psi"), _law_rank="K", **LEV),
        "lev8rule": dict(L(law="mix", score="curv", share=0.5, share_rule="psi"), _law_rank=8, _law_rank_rule=True,
                         **LEV),
        "levK-visit": dict(L(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"), _law_rank="K",
                           **LEV),
    },
    "tas": {
        "base(visit)": {},
        "mix-curv-.25-visit": T(law="mix", score="curv", share=0.25, share_rule="fixed", weights="visit"),
        "mix-curv-.125-visit": T(law="mix", score="curv", share=0.125, share_rule="fixed", weights="visit"),
        "mix-curv-.5-visit": T(law="mix", score="curv", share=0.5, share_rule="fixed", weights="visit"),
        "mix-curv-psi-visit": T(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"),
        "mix-curv-pmax-visit": T(law="mix", score="curv", share=0.5, share_rule="psimax", share_min=0.25,
                                 weights="visit"),
        "mix-kappa-.25-visit": T(law="mix", score="kappa", share=0.25, share_rule="fixed", weights="visit"),
        "mix-resid-.25-visit": T(law="mix", score="resid", share=0.25, share_rule="fixed", weights="visit"),
        "mix-curv-.25": T(law="mix", score="curv", share=0.25, share_rule="fixed"),
    },
}

# round 3: the heavy-tailed datasets (w8a, sensorless, shuttle), finer multipliers, seeds 0 to 7
LAWS3 = {
    "curv": {
        "base(strat)": {},
        "mix-curv-psi-visit": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"),
        "mix-curv-psi-fl.03": L(law="mix", score="curv", share=0.5, share_rule="psi", floor=0.03),
        "mix-curv-psi-fl.03-visit": L(law="mix", score="curv", share=0.5, share_rule="psi", floor=0.03,
                                      weights="visit"),
        "mix-curv-.625": L(law="mix", score="curv", share=0.625, share_rule="fixed"),
        "mix-curv-.75": L(law="mix", score="curv", share=0.75, share_rule="fixed"),
        "mix-curv-.75-visit": L(law="mix", score="curv", share=0.75, share_rule="fixed", weights="visit"),
        "lev8": dict(L(law="mix", score="curv", share=0.5, share_rule="psi"), _law_rank=8, **LEV),
        "levK": dict(L(law="mix", score="curv", share=0.5, share_rule="psi"), _law_rank="K", **LEV),
        "lev20": dict(L(law="mix", score="curv", share=0.5, share_rule="psi"), _law_rank=20, **LEV),
        "levK-visit": dict(L(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"), _law_rank="K",
                           **LEV),
    },
    "tas": {},
}
# round 4: the diagonal design at the configuration that the registered tuning selects for smp_visit_mix (--base)
V = dict(share=0.5, share_rule="psi", weights="visit")
LAWS4 = {
    "curv": {
        "base(strat)": {},
        "mix-curv-psi-visit": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="visit"),
        "cap1": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=1.0),
        "cap2": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=2.0),
        "cap4": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=4.0),
        "cap8": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=8.0),
        "cap2-fl.03": L(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=2.0, floor=0.03),
        "cap2-pmax": L(law="mix", score="curv", share=0.5, share_rule="psimax", share_min=0.25, weights="cap",
                       wmax=2.0),
    },
    "tas": {
        "mix-curv-psi-visit": T(law="mix", score="curv", **V),                       # smp_visit_mix
        "cap1": T(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=1.0),
        "cap2": T(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=2.0),
        "cap4": T(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=4.0),
        "cap8": T(law="mix", score="curv", share=0.5, share_rule="psi", weights="cap", wmax=8.0),
        "rrw": T(law="rrw"),                                                         # adam_visit
        "mix-curv-psi": T(law="mix", score="curv", share=0.5, share_rule="psi"),     # exactly unbiased weights
        "mix-curv-psi-refresh": T(law="mix", score="curv", share=0.5, share_rule="psi", weights="refresh"),
        "mix-resid-psi-visit": T(law="mix", score="resid", **V),
        "mix-norm-psi-visit": T(law="mix", score="norm", **V),
        "mix-curv-psi-visit-fl.03": T(law="mix", score="curv", floor=0.03, **V),
        "mix-curv-psi-visit-fl.3": T(law="mix", score="curv", floor=0.3, **V),
        "mix-curv-1psi-visit": T(law="mix", score="curv", share=1.0, share_rule="psi", weights="visit"),
        "mix-curv-.25psi-visit": T(law="mix", score="curv", share=0.25, share_rule="psi", weights="visit"),
    },
}

G = {}


def make_mod(engine):
    if engine == "curv":
        import adam_curv_psi
        import _smp_curv_v2 as _smp_curv
        fixed = dict(adam_curv_psi.FIXED)

        def runm(prob, cfg, seed, rec):
            return _smp_curv.run_curv(prob, cfg, seed, rec, fixed)
    else:
        import adam_visit
        import _smp_tas_v2 as _smp_tas
        fixed = dict(adam_visit.FIXED, law=None)

        def runm(prob, cfg, seed, rec):
            return _smp_tas.run_tas(prob, cfg, seed, rec, fixed)
    G["last"] = _smp_curv.LAST if engine == "curv" else {}
    return types.SimpleNamespace(SPEC={"name": "abl_" + engine, "hypers": {}, "fixed": fixed}, run=runm)


def work(task):
    name, mult, seed, cfg = task
    r = harness.execute(G["prob"], G["mod"], cfg, seed, stop_gap=1e-6)
    fig = fin = None
    for p in r["points"]:
        if p[0] > core.BUDGET + 1e-9:
            break
        if isinstance(p[2], float) and p[2] <= 1e-6:      # a diverged run stores its gap as a string
            fig = p[0] + p[3]
            ip = harness.interpolated_passes(r["points"], 1e-6)       # log-linear crossing, finer than a checkpoint
            fin = (ip if ip is not None else p[0]) + p[3]
            break
    last = G["last"]
    info = {k: last.get(k) for k in ("b_imp", "law_b_imp", "psi_metric", "exponent") if last.get(k) is not None}
    print(f"raw {name} x{mult:g} seed {seed}: fig {fig} interp {fin} gap {r['points'][-1][2]} info {info} "
          f"passes {r['passes']} matrix {r['matrix_passes']} s {r['seconds']} {r['status']}", flush=True)
    return name, mult, seed, fig, r["points"][-1][2], r["seconds"], r["status"], fin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--mults", default="0.5,1,2")
    ap.add_argument("--laws", default="")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--base", default="")        # "lr" or "lr,eps_rel": replaces the entry of the table LR
    ap.add_argument("--lam", default="main")
    ap.add_argument("--extra", default="")       # python dict literal of further overrides applied to every line
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    mults = [float(s) for s in a.mults.split(",")]
    laws = {1: LAWS, 2: LAWS2, 3: LAWS3, 4: LAWS4}[a.round][a.engine]
    if a.laws:
        laws = {k: laws[k] for k in a.laws.split(",")}
    extra = eval(a.extra) if a.extra else {}
    prob = core.load_problem(a.dataset, a.lam, "scaled")
    prob.b = 128
    G["prob"], G["mod"] = prob, make_mod(a.engine)
    base = LR[a.engine][a.dataset]
    if a.base:
        bv = [float(x) for x in a.base.split(",")]
        base = bv[0] if a.engine == "curv" else tuple(bv)
    tasks = []
    for name, ov in laws.items():
        for mu in mults:
            for s in seeds:
                cfg = {"lr": base * mu} if a.engine == "curv" else {"lr": base[0] * mu, "eps_rel": base[1]}
                cfg.update(ov)
                cfg.update(extra)
                tasks.append((name, mu, s, cfg))
    tasks.sort(key=lambda t: (t[1] != 1.0, t[2]))
    nw = len(os.sched_getaffinity(0))
    with Pool(nw) as pool:
        res = pool.map(work, tasks, chunksize=1)
    by = {}
    for name, mu, s, fig, gap, sec, status, fin in res:
        by.setdefault((name, mu), []).append((fig, gap, sec, status, fin))
    print(f"# engine {a.engine} dataset {a.dataset} lam {a.lam} n={prob.n} d={prob.d} K={prob.K} seeds {seeds} "
          f"base {base} extra {extra}")
    print("# law | per multiplier of the base lr: median(passes + matrix passes) to 1e-6 over the seeds, k/seeds "
          "reaching [median loop seconds]; ~ = the same with the log-linearly interpolated crossing; a line of '-' = fewer than all seeds reach, then the median final gap")
    for name in laws:
        cells = []
        for mu in mults:
            rs = by[(name, mu)]
            figs = [r[0] if r[0] is not None else math.inf for r in rs]
            k = sum(math.isfinite(f) for f in figs)
            med = float(np.median(figs))
            sec = float(np.median([r[2] for r in rs]))
            if math.isfinite(med):
                fi = float(np.median([r[4] if r[4] is not None else math.inf for r in rs]))
                cells.append(f"x{mu:g}: {med:.2f} ~{fi:.2f} ({k}/{len(rs)}) [{sec:.1f}s]")
            else:
                gp = float(np.median([r[1] if isinstance(r[1], float) and math.isfinite(r[1]) else math.inf
                                      for r in rs]))
                cells.append(f"x{mu:g}: - ({k}/{len(rs)}) gap {gp:.1e}")
        print(f"{name:24s} | " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
