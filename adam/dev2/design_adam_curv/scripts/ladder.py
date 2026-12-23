"""Ablation ladder from plain Adam to adam_curv (rule 1a), on the tuning seeds 0 and 1 only.
For every rung (a set of switches of the engine) and every lr of a ratio-2 grid of 16 values: passes + matrix passes to 1e-6 on
seeds 0 and 1 (budget `passes`); printed: the best lr by the mean over the two seeds (a rung "reaches" at an lr only
if both seeds reach) and the two figures. Kind of the figures: tuning seeds only, best of the grid.
The runs are spread over the cores of the job (one process per core; one process with --workers 1 semantics when a
single core is given).
Usage (root of the private copy), inside a cluster job:
  python3 adam/tools/cluster.py submit -c 16 -t 40 -n NAME -- python3 work/ladder.py dataset [passes] [engine] [rungs]"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(here, "..", "adam", "bench"), os.path.join(here, "..", "..", "bench")):
    if os.path.exists(os.path.join(cand, "core.py")):
        sys.path.insert(0, os.path.abspath(cand)); break
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import importlib
import core
ds = sys.argv[1]
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
eng = importlib.import_module(sys.argv[3] if len(sys.argv) > 3 else "_curv")
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
A = dict(eng.ADAM)
M = {"estimator": "saga", "order": "iid", "second": "curv", "shape": "auto", "exponent": 0.5, "beta1": 0.9,
     "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0,
     "refresh_first": 8, "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const",
     "clip": None, "curv_rows": "fresh", "rrw": True, "gauge": True, "diag_floor": 0.5, "burn": 32, "burn_div": 4,
     "burn_lr": 1.0, "burn_mult": 3.0, "law_floor": 0.1, "law_lip": 1.0, "imp_share": 0.5, "clip_norm": "sigma"}
RUNGS = [
    ("0 plain Adam (switches ADAM)", A),
    ("1 + table estimator (table filled at W_0, iid batches)", dict(A, estimator="saga")),
    ("1c same, constant step", dict(A, estimator="saga", schedule="const")),
    ("2 + S = curvature diagonal, exponent 1/2", dict(A, estimator="saga", schedule="const", second="curv", gauge=True)),
    ("2b same, exponent 1", dict(A, estimator="saga", schedule="const", second="curv", gauge=True, exponent=1.0, eps=0.0)),
    ("3 + S = curvature matrix on a schedule, exponent 1/2", M),
    ("4 exponent 1", dict(M, exponent=1.0)),
    ("5 + step shortened to a logit change of 1", dict(M, exponent=1.0, clip=1.0)),
    ("6 + one permutation per pass, unvisited-fraction weight", dict(M, exponent=1.0, clip=1.0, order="rr")),
    ("7 + empty table and burn-in (no initial pass)", dict(M, exponent=1.0, clip=1.0, order="rr", estimator="lazy")),
    ("8 + importance part of the batch (exponent 1: adam_curv of sweep 2)", dict(M, exponent=1.0, clip=1.0, order="strat", estimator="lazy")),
    ("9 same with exponent 1/2 (adam_curv_h)", dict(M, exponent=0.5, clip=1.0, order="strat", estimator="lazy")),
    ("10 exponent 1 - psi/2: adam_curv_psi, the proposed method", dict(M, exponent="psi", clip=1.0, order="strat", estimator="lazy")),
    ("11 proposed method with beta1 = 0", dict(M, exponent="psi", clip=1.0, order="strat", estimator="lazy", beta1=0.0)),
    ("12 proposed method with beta2 = 0 (last curvature only)", dict(M, exponent="psi", clip=1.0, order="strat", estimator="lazy", beta2=0.0)),
    ("13 proposed method with V frozen after update 0", dict(M, exponent="psi", clip=1.0, order="strat", estimator="lazy", refresh_first=10 ** 9)),
    ("14 proposed method without the importance part", dict(M, exponent="psi", clip=1.0, order="rr", estimator="lazy")),
    ("15 proposed method without the clipping", dict(M, exponent="psi", clip=None, order="strat", estimator="lazy")),
]
GRID = [0.03 * 2.0 ** (k - 7.5) for k in range(16)]       # ratio 2 around the centre of the method's box
prob = core.load_problem(ds)


def one(task):
    r, lr, seed = task
    rec = core.Recorder(prob, budget=budget, stop_gap=1e-6)
    try:
        eng.run_curv(prob, {"lr": lr}, seed, rec, RUNGS[r][1])
        rec.finish()
    except Exception:
        return task, None, float("nan")
    hit = next((p for p in rec.points if p[2] <= 1e-6), None)
    return task, (None if hit is None else (hit[0], hit[3])), min(p[2] for p in rec.points)


if __name__ == "__main__":
    import multiprocessing as mp
    sel = [r for r, (name, _) in enumerate(RUNGS) if not only or name.split()[0] in only]
    tasks = [(r, lr, seed) for r in sel for lr in GRID for seed in (0, 1)]
    print(f"ladder on {ds}: n {prob.n}, d {prob.d}, K {prob.K}, b {prob.b}, budget {budget:g} passes, target 1e-6, "
          f"seeds 0 and 1, lr grid {', '.join(f'{x:.3g}' for x in GRID)}", flush=True)
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = dict((t, (v, g)) for t, v, g in pool.imap_unordered(one, tasks))
    for r in sel:
        name, best = RUNGS[r][0], None
        for lr in GRID:
            vals = [res[(r, lr, s)][0] for s in (0, 1)]
            gaps = [res[(r, lr, s)][1] for s in (0, 1)]
            if all(v is not None for v in vals):
                key = (0, sum(v[0] + v[1] for v in vals) / 2)
            else:
                key = (1, max(g if g == g else 9.9 for g in gaps))
            if best is None or key < best[0]:
                best = (key, lr, vals, gaps)
        key, lr, vals, gaps = best
        if key[0] == 0:
            txt = "; ".join(f"seed {s}: {v[0]:.2f} + {v[1]:.2f} = {v[0] + v[1]:.2f}" for s, v in zip((0, 1), vals))
            print(f"  {name:<64s} best lr {lr:.3g}: {txt}", flush=True)
        else:
            print(f"  {name:<64s} no lr of the grid reaches on both seeds; best lr {lr:.3g}: smallest gaps "
                  f"{gaps[0]:.2e}, {gaps[1]:.2e}", flush=True)
