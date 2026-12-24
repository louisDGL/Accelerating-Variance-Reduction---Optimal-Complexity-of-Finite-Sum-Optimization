"""Lineage zoo_momentum, round 2: paired runs of moment-law variants of the leading method (ms_adam_one_v2, lineage
merge_strict) through the development file zm_one_dev (engine _zm_one.py; ZM switches set by the cfg keys "_x").
Every run stops at a gap of 1e-9 or 100 passes. Per (dataset, configuration): per seed passes + matrix passes at
1e-6 / 1e-9, and the medians over the seeds at 1e-3, 1e-6, 1e-9 (inf = not reached).
Usage (cluster, root of the private copy): python3 work/zm_sweep.py <set> <datasets comma-separated> <seeds>
<lr multipliers, default 1>. Seeds below 10 are design seeds; seeds 10 to 19 are used ONLY to analyse the selected
configuration of a measured method against the same configuration of the base (no selection on them)."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402
from diag_tail import SEL  # noqa: E402  (selected lr of ms_adam_one_v2, evaluator's cells, lam main)

SETS = {
    "diag": [("base", {}), ("xg_d 0.9", {"_xg_diag": 0.9}), ("fisher_c", {"_second_diag": "fisher_c"}),
             ("xg_d+fc", {"_xg_diag": 0.9, "_second_diag": "fisher_c"}), ("xg_d 0.5", {"_xg_diag": 0.5})],
    "mat": [("base", {}), ("xg 0.9", {"_xg": 0.9})],
    "law": [("base", {}), ("kalman", {"_v_law": "kalman"}), ("uniform", {"_v_law": "uniform"}),
            ("beta2 0.95", {"_beta2": 0.95})],
    "kal": [("base", {}), ("kalman", {"_v_law": "kalman"})],
    "xgd": [("base", {}), ("xg_d 0.9", {"_xg_diag": 0.9})],
    "xgd2": [("xg_d 0.9", {"_xg_diag": 0.9}), ("xg_d b2d .999", {"_xg_diag": 0.9, "_beta2_diag": 0.999}),
             ("xg_d b2d .95", {"_xg_diag": 0.9, "_beta2_diag": 0.95}), ("xg_d 0.95", {"_xg_diag": 0.95}),
             ("xg_d b1 .95", {"_xg_diag": 0.95, "_beta1": 0.95})],
    "short": [("base", {}), ("beta2 0.25", {"_beta2": 0.25}), ("beta2 0", {"_beta2": 0.0})],
}
LAM = os.environ.get("ZM_LAM", "main")
if os.environ.get("ZM_LRS"):                      # e.g. "rcv1:0.1834,realsim:0.1834" (stage B selections)
    SEL = dict(SEL)
    SEL.update({k: float(v) for k, v in (x.split(":") for x in os.environ["ZM_LRS"].split(","))})


def one(job):
    ds, label, over, mult, seed = job
    prob = c.core.load_problem(ds, lam=LAM)
    prob.b = int(os.environ.get("ZM_B", "128"))     # batch size (128: the protocol's main cell)
    m = c.load(os.environ.get("ZM_METHOD", "zm_one_dev"))
    rec = c.core.Recorder(prob, budget=100, stop_gap=1e-9)
    cfg = {"lr": SEL[ds] * mult}
    cfg.update(dict(over))
    with np.errstate(all="ignore"):
        m.run(prob, cfg, seed, rec)
    rec.finish()
    import _zm_one  # noqa
    law = _zm_one.LAST.get("law")
    lawtxt = ""
    if law and seed == int(os.environ.get("ZM_PRINT_SEED", "0")):
        lawtxt = " ".join(f"{x[0]:.1f}:{x[1]:.2f}/{x[2]:.2g}" for x in law[:: max(1, len(law) // 12)])
    out = []
    for tol in (1e-3, 1e-6, 1e-9):
        hit = [p for p in rec.points if p[2] <= tol]
        out.append(hit[0][0] + hit[0][3] if hit else np.inf)
    return job, out, rec.points[-1][2], lawtxt


if __name__ == "__main__":
    cfgs = SETS[sys.argv[1]]
    dss = sys.argv[2].split(",")
    seeds = [int(s) for s in sys.argv[3].split(",")]
    mults = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1.0]
    jobs = [(ds, label, tuple(sorted(over.items())), mult, s) for ds in dss for mult in mults
            for label, over in cfgs for s in seeds]
    res = {}
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, out, last, lawtxt in ex.map(one, jobs):
            res.setdefault((job[0], job[3], job[1]), []).append((job[4], out, last))
            if lawtxt:
                print(f"LAW {job[0]} {job[1]} lr x{job[3]:.3g} seed {job[4]} (passes:k/delta): {lawtxt}", flush=True)
    for (ds, mult, label), rows in res.items():
        A = np.array([r[1] for r in rows])
        med = np.median(A, axis=0)
        per = " ".join(f"s{r[0]}:{r[1][1]:.2f}/{r[1][2]:.2f}" for r in rows)
        print(f"ZM {LAM} b{os.environ.get('ZM_B', '128')} {ds:<10} lr x{mult:<5.3g} {label:<10} med 1e-3 {med[0]:.3g} 1e-6 {med[1]:.4g} 1e-9 "
              f"{med[2]:.4g} reach6 {int(np.isfinite(A[:, 1]).sum())}/{len(rows)} | {per}", flush=True)
