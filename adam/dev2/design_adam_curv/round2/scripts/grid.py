"""Quick loop of the lineage design_adam_curv, round 2 (engine _ac_curv2): for every variant (a set of switches
over the base method) and every lr of a ratio-2 grid, passes + matrix passes to 1e-6 on the given seeds (below 10:
tuning seeds). Printed per variant: the best lr by the mean over the seeds among the values at which every seed
reaches, and the figures; otherwise the smallest gaps. Kind of the figures: tuning seeds, best of a grid.
Usage (root of the private copy), inside a cluster job:
  python3 work/grid.py <dataset> <budget passes> <set> [seeds, default 0,1] [engine, default _ac_curv2]"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "adam", "bench")))
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import importlib
import core

ds, budget, vset = sys.argv[1], float(sys.argv[2]), sys.argv[3]
seeds = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, 1)
eng = importlib.import_module(sys.argv[5] if len(sys.argv) > 5 else "_ac_curv2")

BASE = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
        "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
        "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
        "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
        "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
        "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
        "imp_share": 0.5,
        "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
        "auto_diag": True}
SETS = {
    # the diagonal shape (sparse data, mnist): exponent, clock, momentum, importance part
    "diag": ([
        ("d1 p=1/2, clock of the matrix shapes, beta2 0.5", dict(exponent=0.5)),
        ("d2 p=3/4", dict(exponent=0.75)),
        ("d3 p=1", dict(exponent=1.0)),
        ("d4 p=1/2, fed at every update, beta2 0.99", dict(exponent=0.5, diag_clock="update", diag_beta2=0.99)),
        ("d5 p=1/2, beta1 = 0", dict(exponent=0.5, beta1=0.0)),
        ("d6 p=1/2, no importance part", dict(exponent=0.5, diag_imp=False)),
        ("d7 p=1/2, fed at every update, beta2 0 (V = table diagonal)", dict(exponent=0.5, diag_clock="update", diag_beta2=0.0)),
        ("d8 p=3/4, no importance part", dict(exponent=0.75, diag_imp=False)),
    ], [0.005 * 2.0 ** k for k in range(13)]),
    # the matrix shapes with the edge form: a fixed exponent and the momentum
    "expo": ([
        ("e1 psi rule (cc_curv_edge)", dict()),
        ("e2 p=1/2", dict(exponent=0.5)),
        ("e3 p=3/4", dict(exponent=0.75)),
        ("e4 p=1/2, beta1 = 0", dict(exponent=0.5, beta1=0.0)),
        ("e5 p=1/2, beta1 = 0.97", dict(exponent=0.5, beta1=0.97)),
        ("e6 p=3/4, beta1 = 0", dict(exponent=0.75, beta1=0.0)),
        ("e7 p=3/4, beta1 = 0.97", dict(exponent=0.75, beta1=0.97)),
        ("e8 p=1", dict(exponent=1.0)),
    ], [0.03 * 2.0 ** (k - 7.5) for k in range(16)]),
}
if vset.startswith("@"):                                # a file with VARIANTS = [...], GRID = [...]
    ns = {}
    exec(open(vset[1:]).read(), ns)
    VARS, GRID = ns["VARIANTS"], ns["GRID"]
else:
    VARS, GRID = SETS[vset]
prob = core.load_problem(ds)


def one(task):
    r, lr, seed = task
    rec = core.Recorder(prob, budget=budget, stop_gap=1e-6)
    try:
        eng.run_curv(prob, {"lr": lr}, seed, rec, dict(BASE, **VARS[r][1]))
        rec.finish()
    except Exception as e:
        return task, None, float("nan"), repr(e)[:80]
    hit = next((p for p in rec.points if p[2] <= 1e-6), None)
    return task, (None if hit is None else (hit[0], hit[3], hit[1])), min(p[2] for p in rec.points), dict(eng.LAST).get("shape")


if __name__ == "__main__":
    import multiprocessing as mp
    tasks = [(r, lr, seed) for r in range(len(VARS)) for lr in GRID for seed in seeds]
    print(f"grid on {ds}: n {prob.n}, d {prob.d}, K {prob.K}, b {prob.b}, sparse {prob.sparse}, budget {budget:g} "
          f"passes, target 1e-6, seeds {seeds}, lr grid {', '.join(f'{x:.3g}' for x in GRID)}", flush=True)
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = dict((t, (v, g, e)) for t, v, g, e in pool.imap_unordered(one, tasks))
    for r, (name, _) in enumerate(VARS):
        best, shape = None, None
        for lr in GRID:
            vals = [res[(r, lr, s)][0] for s in seeds]
            gaps = [res[(r, lr, s)][1] for s in seeds]
            shape = res[(r, lr, seeds[0])][2]
            if all(v is not None for v in vals):
                key = (0, sum(v[0] + v[1] for v in vals) / len(vals))
            else:
                key = (1, max(g if g == g else 9.9 for g in gaps))
            if best is None or key < best[0]:
                best = (key, lr, vals, gaps)
        key, lr, vals, gaps = best
        reach = [lr2 for lr2 in GRID if all(res[(r, lr2, s)][0] is not None for s in seeds)]
        rng_txt = f"lr reaching on all seeds: {min(reach):.3g} to {max(reach):.3g} ({len(reach)})" if reach else ""
        if key[0] == 0:
            txt = "; ".join(f"seed {s}: {v[0]:.2f} + {v[1]:.2f} = {v[0] + v[1]:.2f} ({v[2]:.1f} s)" for s, v in zip(seeds, vals))
            print(f"  {name:<58s} [{shape}] best lr {lr:.3g}: {txt} | {rng_txt}", flush=True)
        else:
            print(f"  {name:<58s} [{shape}] no lr reaches on all seeds; best lr {lr:.3g}: smallest gaps "
                  + ", ".join(f"{g:.2e}" for g in gaps), flush=True)
