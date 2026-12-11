"""Complementary run "coolr" of the two-batch study (10 December 2026, late evening): does the resolution of the
(q, lr0) grid decide the comparison of the two-batch step with Muon at batch 2b under Muon's geometric cooldown?

Why. The note compares the methods at the cell (q, lr0) that each one selects on a 9 x 7 grid whose neighbouring
values differ by a factor 2 to 2.5 in 1 - q and by a factor 3 to 3.3 in lr0 (tb_slurm.C_QS, C_LR0S). The final review
of the fifth revision observed on one instance (11, b = 8) that the error of R2 varies steeply around its selected
cell while that of Muon(2b) is flat: a cell between two grid values lowered the error of R2 by a fifth and that of
Muon(2b) by nothing. A ratio between two methods read on a coarse grid then measures the grid as much as the methods.

Design, fixed before any result.
  Instances. The 16 instances of the run "coolx" (extra/x_coolx.py): k = 0 is the talk's 8 x 40 ridge least-squares
  benchmark, k = 1..15 the same specification with data seed k.
  Methods and batch sizes. muon_2b, R1, R2 (the comparison of the note); b in (8, 16, 32); 300 passes.
  Window. For each (instance, method, b), COARSE gives the cell (q*, lr0*) that the method selects on the coarse grid
  (copied from results/bias_law/two_batch/extra/coolx.json, per_instance.*.*.methods.*.{q, lr0}; checked against the
  file by --validate and at each --finalize). The window is the product of two lists: in q, from the coarse
  neighbour below q* to the coarse neighbour above it, each coarse interval cut in SUB = 4 steps of equal ratio in
  1 - q; in lr0, likewise with steps of equal ratio in lr0. No selected coarse cell is on an edge of the coarse grid
  (asserted), so every window has 9 x 9 = 81 cells, 9 of them coarse cells (q* and lr0* and their neighbours).
  The interpolated values are rounded to ten significant digits; the coarse values are the floats of the main phase.
  Protocol. That of the note (tb_merge.merge_cool): in each window the cell with the smallest median over the
  selection seeds 10..19 (first cell in increasing (q, lr0) on a tie), reported by its median over the evaluation
  seeds 20..29. The window contains the coarse selected cell, whose selection median is the smallest of the coarse
  grid: the cell selected in the window is the cell that the union of the coarse grid and of the window selects.
  Streams. Those of the coarse grid: phaseC_cooldown.run seeds with SeedSequence([1000 k + seed, method id, b])
  (x_coolx.algo_seed), one stream for all the cells of a task. For k >= 1 they are the streams of the run coolx, for
  k = 0 those of the main phase "Ccool2": a coarse cell computed here must reproduce the stored value (replay below).
  Arithmetic. Every task goes through x_coolx.run_one: phaseC_cooldown.run unchanged, under the OpenBLAS "Prescott"
  kernels on one thread whatever the machine (the docstring of x_coolx.py, paragraph "Arithmetic").
  A task is ("fine", instance, method, b, seed, passes, cells): one stream, the 81 cells of its window.

Statistics (finalize). Quantity of phase C: ||W - W_*||_F^2 / ||W_0 - W_*||_F^2 at the last iterate; medians over
seeds. Per instance and b:
  replay    the coarse cells of the window against the stored medians of the coarse grid (coolx_grids.json, six
            significant digits; for k = 0 it holds the grid of phaseC_cooldown.json), and the evaluation runs of the
            coarse selected cell against the stored runs (coolx.json: exact for k >= 1; six digits for k = 0);
  coarse    ratio R2 / Muon(2b) and R1 / Muon(2b) of the evaluation medians at the coarse selected cells, from the
            runs of THIS run (it must be the ratio of coolx.json);
  fine      the same at the cells selected in the windows, with the bootstrap standard error and interval of
            x_coolx.boot_ratio (evaluation seeds resampled, the two methods independently, cells held fixed);
            for each method the factor (fine evaluation median) / (coarse evaluation median); whether the selected
            cell is on an edge of its window (the optimum may then lie outside it).
Across the 16 instances, for the coarse and for the fine ratios: x_coolx.across (median, extremes, instances better
and worse than Muon(2b), also by more than two bootstrap standard errors, exact sign test) and the decision rule of
the run coolx ("consistent gain at b" = better on more instances than not and sign test below 0.05 / 3).
What this run can and cannot say: a window covers one coarse step on each side of the coarse optimum, so "finer grid"
means four times finer around that optimum, not a global optimum; the selection has 81 cells for ten seeds, so the
selection median of the selected cell is optimistic, which is why only evaluation seeds are reported, and the
bootstrap standard errors hold the selected cell fixed among near-tied cells, so they understate the uncertainty.

Rules fixed after an independent review of this script and before any result of the run was read (11 December 2026).
  Sub-lattices. The same selection and ratios on the nested sub-lattices of each window that keep every 4th, 2nd and
  1st value of q and of lr0 (SUB = 1, 2, 4: 9, 25 and 81 cells), from the same runs. SUB = 1 is the coarse grid.
  Stability. At (b, ratio) the grid "no longer decides" when SUB = 2 and SUB = 4 give the same verdict (consistent
  gain, consistent loss or neither) and medians over the instances within 5 % of each other. If not, the ratios are
  quoted as still moving with the grid and no verdict is drawn from them.
  Edge. A cell selected on the edge of its window is quoted as such; no extension of the window is run; the file
  records by how much the selected cell beats the best cell off the edge.
  Outside the windows. The file lists the coarse cells outside each window whose selection median is within a factor
  1.15 of that of the coarse selected cell: refinement was not looked for around them.
  Change. Per instance the ratio at SUB = 4 over the coarse ratio, the instances whose ratio changes side of 1, and the
  verdict without instance 11 (the instance whose observation raised the question).

Validation (--validate, one to two minutes; written to coolr_validation.json and copied into coolr.json).
  (a) COARSE equals the cells of coolx.json for the 144 (instance, method, b); none is on an edge of the coarse grid.
  (b) windows: 81 cells, the coarse cell and its eight coarse neighbours are in it with the floats of the coarse
      grid, both lists increase, consecutive ratios of 1 - q and of lr0 are equal inside a coarse interval.
  (c) replay of runs: three tasks (instance 0 and two others, the three methods and batch sizes between them),
      restricted to the coarse cells of their window: the evaluation run of the coarse selected cell equals the value
      stored in coolx.json (k >= 1: to the last bit; k = 0: to the six digits that phaseC_cooldown.json keeps).
  (d) determinism: one task computed twice gives identical arrays.

Usage (from experiments/bias_law/two_batch):
    python3 extra/x_coolr.py --plan [--smoke]        shards, tasks, estimated cost
    python3 extra/x_coolr.py --validate              the checks above
    python3 extra/x_pool.py pool --names coolr --workers N      one node of the pool (what the Slurm job runs)
    python3 extra/x_coolr.py --finalize [--smoke]    statistics, result file and macros
Results: results/bias_law/two_batch/extra/coolr.json, coolr_macros.json, coolr_grids.json, coolr_validation.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402
import x_pool as XP  # noqa: E402
import x_coolx as CX  # noqa: E402   (instances, streams, arithmetic, statistics of the coarse-grid run)
import tb_slurm as T  # noqa: E402   (coarse grid, seeds and batch sizes of the main phase "Ccool2")

NAME = "coolr"
PREFIX = "Xcoolr"
INSTANCES = tuple(range(16))                      # 0: the talk's instance; 1..15: those of the run coolx
METHODS = CX.COMPARE                              # ("muon_2b", "R1", "R2")
BATCHES = T.C_BATCHES                             # (8, 16, 32)
SELECT, EVAL = T.C_SELECT, T.C_EVAL               # seeds 10..19 and 20..29
PASSES = T.C_PASSES                               # 300
QS, LRS = tuple(T.C_QS), tuple(T.C_LR0S)          # the coarse grid
SUB = 4                                           # steps per coarse interval, in each direction
KIND = 5                                          # bootstrap streams of this run: x_coolx._rng(KIND, instance, b, pair)
SHARD_SECONDS = 100.0                             # target of one shard at the speed of x_coolx.SEC_PER_RUN
WORD = {8: "Eight", 16: "Sixteen", 32: "Thirtytwo"}
SUBS = (1, 2, 4)                                  # sub-lattices of a window (steps per coarse interval)
STABLE = 0.05                                     # largest relative change of the median from SUB = 2 to SUB = 4
NEAR = 1.15                                       # coarse cells outside a window this close to the selected one
LEFT_OUT = 11                                     # the instance whose observation raised the question
MM = {"muon_2b": "Mtwob", "R1": "Rone", "R2": "Rtwo"}

# Cell (q, lr0) selected on the coarse grid by muon_2b, R1, R2 at b = 8, then at b = 16, then at b = 32, for each
# instance (coolx.json: per_instance.<k>.<b>.methods.<method>.q and .lr0; k = 0: the cells of phaseC_cooldown.json).
_C = {
    0: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.99, 1), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    1: ((0.98, 1), (0.995, 0.1), (0.98, 0.3), (0.98, 3), (0.995, 0.3), (0.995, 0.3), (0.98, 3), (0.99, 1), (0.99, 1)),
    2: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.99, 1), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    3: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.99, 1), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    4: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.99, 1), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    5: ((0.98, 1), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.995, 0.3), (0.98, 3), (0.99, 1), (0.99, 1)),
    6: ((0.98, 3), (0.995, 0.1), (0.995, 0.1), (0.98, 3), (0.99, 1), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    7: ((0.98, 1), (0.995, 0.1), (0.995, 0.1), (0.98, 3), (0.99, 1), (0.995, 0.3), (0.99, 1), (0.99, 1), (0.99, 1)),
    8: ((0.98, 1), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.995, 0.3), (0.98, 3), (0.99, 1), (0.99, 1)),
    9: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.995, 0.3), (0.98, 3), (0.99, 1), (0.99, 1)),
    10: ((0.98, 1), (0.995, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    11: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    12: ((0.98, 1), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    13: ((0.98, 3), (0.995, 0.1), (0.98, 0.3), (0.98, 3), (0.99, 1), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
    14: ((0.98, 1), (0.995, 0.1), (0.99, 0.1), (0.98, 3), (0.99, 1), (0.99, 1), (0.99, 1), (0.99, 1), (0.99, 1)),
    15: ((0.98, 3), (0.99, 0.1), (0.99, 0.1), (0.98, 3), (0.995, 0.3), (0.99, 1), (0.98, 3), (0.99, 1), (0.99, 1)),
}
COARSE = {(k, m, b): (float(_C[k][3 * ib + im][0]), float(_C[k][3 * ib + im][1]))
          for k in _C for ib, b in enumerate(BATCHES) for im, m in enumerate(METHODS)}


# ----------------------------------------------------------------------------------------------------------------------
# windows and plan
# ----------------------------------------------------------------------------------------------------------------------
def _cut(a, b, one_minus):
    """The SUB - 1 values strictly between two neighbouring coarse values a < b, with a constant ratio (of 1 - q when
    `one_minus`, of the value otherwise), rounded to ten significant digits."""
    fa, fb = (1.0 - a, 1.0 - b) if one_minus else (a, b)
    assert fa > 0 and fb > 0 and a < b, (a, b)
    vals = [fa * (fb / fa) ** (j / SUB) for j in range(1, SUB)]
    return [float(f"{(1.0 - v) if one_minus else v:.10g}") for v in vals]


def _axis(grid, x0, one_minus):
    """Refined values from the coarse neighbour below x0 to the coarse neighbour above it (x0 is not on an edge)."""
    i = grid.index(x0)
    assert 0 < i < len(grid) - 1, (x0, "on an edge of the coarse grid")
    lo, hi = grid[i - 1], grid[i + 1]
    out = [lo] + _cut(lo, x0, one_minus) + [x0] + _cut(x0, hi, one_minus) + [hi]
    assert all(u < v for u, v in zip(out, out[1:])), out
    return out


def window(inst, method, b):
    """The cells of the refined window of (instance, method, b), in increasing (q, lr0)."""
    q0, l0 = COARSE[(inst, method, b)]
    return tuple((q, lr) for q in _axis(QS, q0, True) for lr in _axis(LRS, l0, False))


def sub_cells(cells, sub):
    """The cells of a window on the sub-lattice with `sub` steps per coarse interval."""
    assert sub in SUBS and SUB % sub == 0, sub
    qa, la = sorted({c[0] for c in cells}), sorted({c[1] for c in cells})
    stride = SUB // sub
    keep_q, keep_l = set(qa[::stride]), set(la[::stride])
    return tuple(c for c in cells if c[0] in keep_q and c[1] in keep_l)


def coarse_cells(cells):
    """The cells of a window that belong to the coarse grid."""
    return tuple(c for c in cells if c[0] in QS and c[1] in LRS)


def design(smoke=False):
    if smoke:
        return {"instances": (0, 1), "batches": (8, 32), "select": SELECT[:2], "eval": EVAL[:3], "passes": 3,
                "shard_seconds": 1.0}
    return {"instances": INSTANCES, "batches": BATCHES, "select": SELECT, "eval": EVAL, "passes": PASSES,
            "shard_seconds": SHARD_SECONDS}


def tasks(smoke=False):
    """The shards, instance by instance (a lost shard touches one instance)."""
    D = design(smoke)
    shards = []
    for inst in D["instances"]:
        ts = [("fine", inst, m, b, s, D["passes"], window(inst, m, b))
              for b in D["batches"] for m in METHODS for s in D["select"] + D["eval"]]
        shards += CX._pack(ts, D["shard_seconds"])
    return shards


def run_one(task):
    """One stream, the cells of one window: x_coolx.run_one (phaseC_cooldown.run under the reference kernels)."""
    return CX.run_one(task)


def plan_report(smoke=False):
    sh = tasks(smoke)
    ts = [t for s in sh for t in s]
    ref = sum(CX.est_seconds(t) for t in ts)
    runs = sum(len(t[6]) for t in ts)
    longest = max(sum(CX.est_seconds(t) for t in s) for s in sh)
    print(f"{NAME}{'_smoke' if smoke else ''}: {len(sh)} shards, {len(ts)} tasks, {runs} runs of {ts[0][5]} passes")
    print(f"  cost at the speed of the node of the main phase: {ref:.0f} s = {ref / 3600:.1f} core-hours; "
          f"bound on a machine {CX.SLOW} times slower: {ref * CX.SLOW / 3600:.0f} core-hours")
    print(f"  longest shard: {longest:.0f} s at that speed, {longest * CX.SLOW / 60:.1f} min at the bound")
    return {"shards": len(sh), "tasks": len(ts), "runs": runs, "reference_seconds": ref, "longest_shard_seconds": longest}


# ----------------------------------------------------------------------------------------------------------------------
# the coarse grid as stored by the earlier runs
# ----------------------------------------------------------------------------------------------------------------------
def coarse_reference():
    """What the coarse-grid runs stored: per (instance, method, b) the selected cell, its evaluation runs and
    evaluation median (coolx.json), and per cell the medians over the selection and the evaluation seeds with six
    significant digits (coolx_grids.json for k >= 1; the summary of phaseC_cooldown.json for k = 0)."""
    with open(os.path.join(XC.OUT, "coolx.json")) as fh:
        cx = json.load(fh)
    with open(os.path.join(XC.OUT, "coolx_grids.json")) as fh:
        gr = json.load(fh)["grids"]
    assert not cx["missing_shards"] and not any(cx["incomplete_instances"].values()), "coolx.json is incomplete"
    sel, grid = {}, {}
    for k in INSTANCES:
        for b in BATCHES:
            for m in METHODS:
                e = cx["per_instance"][str(k)][str(b)]["methods"][m]
                sel[(k, m, b)] = {"q": e["q"], "lr0": e["lr0"], "median": e["median"], "eval": list(e["eval"]),
                                  "select_median": e["select_median"], "on_edge": bool(e["on_edge_q"] or e["on_edge_lr0"])}
                g = gr[str(k)][f"{m}__b{b}"]
                grid[(k, m, b)] = {(float(c[0]), float(c[1])): (sm, md)
                                   for c, sm, md in zip(g["cells"], g["select_median"], g["median"])}
            for key in ("R2", "R1"):
                sel[(k, key, b)]["ratio"] = cx["per_instance"][str(k)][str(b)][f"ratio_{key}"]["ratio"]
    return sel, grid


def check_coarse(sel):
    """COARSE against the result file of the run coolx: the same 144 cells, none on an edge of the coarse grid."""
    diff = [k for k in COARSE if COARSE[k] != (sel[k]["q"], sel[k]["lr0"])]
    edge = [k for k in COARSE if sel[k]["on_edge"]]
    return {"cells": len(COARSE), "different": [list(k) for k in diff], "on_an_edge": [list(k) for k in edge],
            "ok": bool(len(COARSE) == len(sel) == len(INSTANCES) * len(METHODS) * len(BATCHES) and not diff and not edge)}


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def _rel(u, v):
    if v is None or u is None:
        return 0.0 if (v is None) == (u is None or not np.isfinite(u)) else np.inf
    return abs(u - v) / abs(v) if v != 0 else abs(u)


def _verdict(a):
    return "gain" if a.get("consistent_gain") else "loss" if a.get("consistent_loss") else "neither"


def stability(a2, a4):
    """The rule of the docstring from the statistics across instances at SUB = 2 and SUB = 4."""
    if not (a2.get("n") and a4.get("n")):
        return {"stable": None}
    change = a4["median"] / a2["median"] - 1.0
    return {"median_sub2": a2["median"], "median_sub4": a4["median"], "relative_change": change,
            "verdict_sub2": _verdict(a2), "verdict_sub4": _verdict(a4),
            "stable": bool(_verdict(a2) == _verdict(a4) and abs(change) <= STABLE)}


def changes(reports_fine, reports_coarse, b, key):
    """Per instance the fine ratio over the coarse one; instances changing side of 1; statistics without LEFT_OUT."""
    inst = [i for i in sorted(reports_fine) if reports_fine[i][str(b)]["complete"]]
    pairs = [(i, reports_fine[i][str(b)][f"ratio_{key}"]["ratio"], reports_coarse[i][str(b)][f"ratio_{key}"]["ratio"])
             for i in inst]
    pairs = [(i, f, c) for i, f, c in pairs if f is not None and c is not None]
    if not pairs:
        return {"n": 0}
    q = np.array([f / c for _, f, c in pairs])
    rest = {name: {i: r for i, r in rp.items() if i != LEFT_OUT}
            for name, rp in (("fine", reports_fine), ("coarse", reports_coarse))}
    return {"n": len(pairs), "fine_over_coarse_median": float(np.median(q)), "fine_over_coarse_min": float(q.min()),
            "fine_over_coarse_max": float(q.max()),
            "to_gain": [i for i, f, c in pairs if f < 1 <= c], "to_loss": [i for i, f, c in pairs if c < 1 <= f],
            "without_left_out": {"left_out": LEFT_OUT, "fine": CX.across(rest["fine"], b, key),
                                 "coarse": CX.across(rest["coarse"], b, key)}}


def finalize(smoke=False):
    D = design(smoke)
    tag = NAME + ("_smoke" if smoke else "")
    src = f"results/bias_law/two_batch/extra/{tag}.json"
    tks, results, missing, nsh = XP.load(NAME, smoke)
    plan = tasks(smoke)
    print(f"{tag}: {nsh - len(missing)}/{nsh} shards read, {len(results)} tasks"
          + (f"; MISSING shards {missing}: the statistics below use what exists" if missing else "; no shard missing"))
    sel, cgrid = coarse_reference()
    chk = check_coarse(sel)
    assert chk["ok"], chk
    errors = int(sum(r["errors"] for r in results))
    kern = {}
    for r in results:
        kk = f"{r['blas_core']}, {r.get('blas_threads')} thread(s)"
        kern[kk] = kern.get(kk, 0) + 1
    ref = f"{CX.REF_CORE}, 1 thread(s)"
    blas = {"reference": ref, "tasks_per_kernel": kern, "all_under_reference": set(kern) <= {ref},
            "through_helper": int(sum(bool(r["delegated"]) for r in results)),
            "helper_failures": int(sum("delegation_error" in r for r in results))}
    print(f"  kernels: {kern}, {blas['through_helper']} task(s) through the helper, {blas['helper_failures']} helper failure(s)"
          + ("" if blas["all_under_reference"] else f"  WARNING: tasks not computed under {ref}"))

    # runs[(inst, method, b)][(q, lr0)][seed] = final
    runs = {}
    for r in results:
        d = runs.setdefault((r["inst"], r["method"], r["b"]), {})
        for (q, lr0), f in zip(r["cells"], r["final"]):
            d.setdefault((float(q), float(lr0)), {})[r["seed"]] = float(f)
    want = set(D["select"]) | set(D["eval"])
    reports_fine, reports_coarse, per, grids = {}, {}, {}, {}
    reports_two = {}                                                     # the sub-lattice with 2 steps per interval
    replay = {"cells": 0, "worst_median": 0.0, "runs_exact": 0, "runs_compared": 0, "worst_run": 0.0, "bad": [],
              "sub_one_is_not_coarse": []}
    for inst in D["instances"]:
        rf, rc, r2, pi = {}, {}, {}, {}
        for b in D["batches"]:
            rec_f, rec_c, rec_2, info = {"complete": True}, {"complete": True}, {"complete": True}, {}
            ev_f, ev_c, ev_2 = {}, {}, {}
            for m in METHODS:
                cells = window(inst, m, b)
                d = runs.get((inst, m, b), {})
                full = all(set(d.get(c, {})) >= want for c in cells)
                if not full:
                    rec_f["complete"] = rec_c["complete"] = rec_2["complete"] = False
                    info[m] = None
                    continue
                med = lambda c, seeds: float(np.median(CX._fin([d[c][s] for s in seeds])))   # noqa: E731
                smed = {c: med(c, D["select"]) for c in cells}
                emed = {c: med(c, D["eval"]) for c in cells}
                best = min(cells, key=lambda c: (smed[c], c))          # first cell in increasing (q, lr0) on a tie
                c0 = COARSE[(inst, m, b)]
                qa, la = sorted({c[0] for c in cells}), sorted({c[1] for c in cells})
                order = sorted(smed.values())
                ev_f[m] = CX._fin([d[best][s] for s in D["eval"]]); ev_c[m] = CX._fin([d[c0][s] for s in D["eval"]])
                subs = {n: min(sub_cells(cells, n), key=lambda c: (smed[c], c)) for n in SUBS}
                assert subs[SUB] == best, (inst, m, b)
                if not smoke and subs[1] != c0:
                    replay["sub_one_is_not_coarse"].append([inst, m, b, list(subs[1]), list(c0)])
                ev_2[m] = CX._fin([d[subs[2]][s] for s in D["eval"]])
                edge_q, edge_l = best[0] in (qa[0], qa[-1]), best[1] in (la[0], la[-1])
                inner = [c for c in cells if c[0] not in (qa[0], qa[-1]) and c[1] not in (la[0], la[-1])]
                info[m] = {"coarse": {"q": c0[0], "lr0": c0[1], "median": emed[c0], "select_median": smed[c0]},
                           "fine": {"q": best[0], "lr0": best[1], "median": emed[best], "select_median": smed[best],
                                    "eval": ev_f[m].tolist(), "on_edge_q": bool(edge_q), "on_edge_lr0": bool(edge_l),
                                    "interior_over_selected": (min(smed[c] for c in inner) / smed[best]
                                                               if (edge_q or edge_l) and smed[best] > 0 else None),
                                    "is_coarse_cell": bool(best == c0),
                                    "runner_up_over_best": (order[1] / order[0] if order[0] > 0 else None)},
                           "fine_over_coarse": emed[best] / emed[c0] if emed[c0] > 0 else None,
                           "cells": len(cells),
                           "sub_lattices": {str(n): {"q": c[0], "lr0": c[1], "median": emed[c], "select_median": smed[c]}
                                            for n, c in subs.items()}}
                if not smoke:
                    top = cgrid[(inst, m, b)][c0][0]
                    info[m]["near_cells_outside_window"] = [
                        {"q": c[0], "lr0": c[1], "select_median_over_selected": sm / top}
                        for c, (sm, _) in sorted(cgrid[(inst, m, b)].items())
                        if c not in cells and sm is not None and top and sm <= NEAR * top]
                grids[f"{inst}__{m}__b{b}"] = {"cells": [list(c) for c in cells],
                                               "select_median": [float(f"{smed[c]:.6g}") for c in cells],
                                               "median": [float(f"{emed[c]:.6g}") for c in cells]}
                if not smoke:                                          # replay of the coarse cells of the window
                    for c in coarse_cells(cells):
                        sm, md = cgrid[(inst, m, b)][c]
                        w = max(_rel(smed[c], sm), _rel(emed[c], md))
                        replay["cells"] += 1; replay["worst_median"] = max(replay["worst_median"], w)
                        if not w < 1e-5:
                            replay["bad"].append([inst, m, b, list(c), smed[c], sm, emed[c], md])
                    stored = sel[(inst, m, b)]["eval"]
                    mine = [d[c0][s] for s in D["eval"]]
                    replay["runs_compared"] += len(mine)
                    replay["runs_exact"] += int(sum(u == v for u, v in zip(mine, stored)))
                    replay["worst_run"] = max(replay["worst_run"], max(_rel(u, v) for u, v in zip(mine, stored)))
            if rec_f["complete"]:
                for key in ("R2", "R1"):
                    rec_f[f"ratio_{key}"] = CX.boot_ratio(ev_f[key], ev_f["muon_2b"], (KIND, inst, b, CX.PAIR[key]))
                    rec_c[f"ratio_{key}"] = CX.boot_ratio(ev_c[key], ev_c["muon_2b"], (KIND, inst, b, 10 + CX.PAIR[key]))
                    rec_2[f"ratio_{key}"] = CX.boot_ratio(ev_2[key], ev_2["muon_2b"], (KIND, inst, b, 20 + CX.PAIR[key]))
                    if not smoke:
                        info[f"coarse_ratio_{key}_stored"] = sel[(inst, key, b)]["ratio"]
            rf[str(b)], rc[str(b)], r2[str(b)], pi[str(b)] = rec_f, rec_c, rec_2, info
        reports_fine[inst], reports_coarse[inst], reports_two[inst], per[str(inst)] = rf, rc, r2, pi
    for key in ("R2", "R1"):
        for inst in D["instances"]:
            for b in D["batches"]:
                per[str(inst)][str(b)][f"ratio_{key}"] = {"fine": reports_fine[inst][str(b)].get(f"ratio_{key}"),
                                                          "coarse": reports_coarse[inst][str(b)].get(f"ratio_{key}"),
                                                          "sub2": reports_two[inst][str(b)].get(f"ratio_{key}")}
    acr = {str(b): {key: {"fine": CX.across(reports_fine, b, key), "coarse": CX.across(reports_coarse, b, key),
                          "sub2": CX.across(reports_two, b, key)}
                    for key in ("R2", "R1")} for b in D["batches"]}
    stab = {str(b): {key: stability(acr[str(b)][key]["sub2"], acr[str(b)][key]["fine"]) for key in ("R2", "R1")}
            for b in D["batches"]}
    chg = {str(b): {key: changes(reports_fine, reports_coarse, b, key) for key in ("R2", "R1")} for b in D["batches"]}
    near = {f"{m}__b{b}": int(sum(bool((per[str(i)][str(b)].get(m) or {}).get("near_cells_outside_window"))
                                  for i in D["instances"])) for b in D["batches"] for m in METHODS}
    incomplete = {str(b): [i for i in D["instances"] if not reports_fine[i][str(b)]["complete"]] for b in D["batches"]}
    # the coarse ratios of this run against those stored by the run coolx, and the factors fine / coarse per method
    coarse_match = {"compared": 0, "worst": 0.0}
    gain, edge, moved = {}, {}, {}
    for b in D["batches"]:
        for m in METHODS:
            v = [per[str(i)][str(b)][m] for i in D["instances"] if per[str(i)][str(b)].get(m)]
            f = np.array([x["fine_over_coarse"] for x in v if x["fine_over_coarse"] is not None])
            if len(f):
                gain[f"{m}__b{b}"] = {"n": int(len(f)), "median": float(np.median(f)), "min": float(f.min()),
                                      "max": float(f.max())}
            edge[f"{m}__b{b}"] = int(sum(x["fine"]["on_edge_q"] or x["fine"]["on_edge_lr0"] for x in v))
            moved[f"{m}__b{b}"] = int(sum(not x["fine"]["is_coarse_cell"] for x in v))
        if not smoke:
            for key in ("R2", "R1"):
                for i in D["instances"]:
                    x = reports_coarse[i][str(b)].get(f"ratio_{key}")
                    if x and x["ratio"] is not None:
                        coarse_match["compared"] += 1
                        coarse_match["worst"] = max(coarse_match["worst"], _rel(x["ratio"], sel[(i, key, b)]["ratio"]))
    replay["ok"] = bool(smoke or (not replay["bad"] and replay["worst_median"] < 1e-5 and replay["worst_run"] < 1e-5
                                  and coarse_match["worst"] < 1e-5 and not replay["sub_one_is_not_coarse"]))
    replay["coarse_ratios"] = coarse_match
    verdict = {key: {res: {f"consistent_{w}_at": [b for b in D["batches"] if acr[str(b)][key][res].get(f"consistent_{w}")]
                           for w in ("gain", "loss")} for res in ("fine", "coarse", "sub2")} for key in ("R2", "R1")}
    for b in D["batches"]:
        for key in ("R2", "R1"):
            a, c = acr[str(b)][key]["fine"], acr[str(b)][key]["coarse"]
            if a.get("n"):
                print(f"  b = {b:2d} {key}: fine median {a['median']:.3f} (better on {a['better']} of {a['n']}, "
                      f"{a.get('better_2se')} / {a.get('worse_2se')} better / worse by two s.e.); coarse median "
                      f"{c['median']:.3f} (better on {c['better']})")
    print(f"  replay of the coarse cells: {replay['cells']} medians, worst relative difference {replay['worst_median']:.1e}; "
          f"{replay['runs_exact']} of {replay['runs_compared']} evaluation runs equal to the stored ones to the last bit, "
          f"worst {replay['worst_run']:.1e}; coarse ratios against coolx.json: worst {coarse_match['worst']:.1e}; ok {replay['ok']}")
    val = None
    vp = os.path.join(XC.OUT, f"{NAME}_validation.json")
    if os.path.exists(vp):
        with open(vp) as fh:
            val = json.load(fh)
    secs = float(sum(r["seconds"] for r in results))
    out = {"meta": XC.meta(name=NAME, smoke=smoke, instances=list(D["instances"]), methods=list(METHODS),
                           batches=list(D["batches"]), select_seeds=list(D["select"]), eval_seeds=list(D["eval"]),
                           passes=D["passes"], sub=SUB, coarse_q=list(QS), coarse_lr0=list(LRS),
                           window="coarse neighbour below to coarse neighbour above the coarse selected cell, each "
                                  "coarse interval in SUB steps of equal ratio (of 1 - q; of lr0)",
                           quantity="||W - W_*||_F^2 / ||W_0 - W_*||_F^2 at the last iterate; medians over seeds"),
           "shards": nsh, "missing_shards": missing, "tasks_done": len(results),
           "tasks_planned": sum(len(s) for s in plan), "svd_errors": errors, "blas": blas, "core_seconds": secs,
           "coarse_cells_check": chk, "replay_of_the_coarse_grid": replay, "incomplete_instances": incomplete,
           "per_instance": per, "across_instances": acr, "verdict": verdict, "fine_over_coarse": gain,
           "stability": stab, "change_from_the_coarse_ratio": chg, "instances_with_near_cells_outside_the_window": near,
           "selected_on_an_edge_of_the_window": edge, "selected_cell_is_not_the_coarse_one": moved, "validation": val}
    XC.dump(f"{tag}.json", CX._clean(out))
    XC.dump(f"{tag}_grids.json", CX._clean({"meta": {"what": "median over the selection seeds and over the evaluation "
                                                             "seeds of every cell of every window, six significant "
                                                             "digits; key: instance__method__b", "source": src},
                                            "grids": grids}))
    complete = not missing and not any(incomplete.values()) and blas["all_under_reference"] and replay["ok"] \
        and errors == 0
    if not smoke:
        for b in D["batches"]:
            for key in ("R2", "R1"):
                x, y = stab[str(b)][key], chg[str(b)][key]
                if x.get("stable") is not None:
                    print(f"  b = {b:2d} {key}: SUB 2 -> 4 median {x['median_sub2']:.3f} -> {x['median_sub4']:.3f} "
                          f"({x['verdict_sub2']} -> {x['verdict_sub4']}), stable {x['stable']}; to gain "
                          f"{len(y['to_gain'])}, to loss {len(y['to_loss'])} instance(s) against the coarse grid")
    if not smoke and not complete:                       # no macro of an earlier run may survive an incomplete one
        stale = os.path.join(XC.OUT, f"{NAME}_macros.json")
        if os.path.exists(stale):
            os.remove(stale)
    if smoke or not complete:
        print(f"  {tag}: no macro written (smoke test, or an incomplete or unverified run: {incomplete}, replay {replay['ok']})")
        return out
    n = len(D["instances"])
    mac = {f"{PREFIX}Instances": (f"{n}", f"{src}: instances of the run (the talk's and those of the run coolx)"),
           f"{PREFIX}Sub": (f"{SUB}", f"{src}: meta.design.sub, steps per interval of the coarse grid in each direction"),
           f"{PREFIX}Cells": (f"{(2 * SUB + 1) ** 2}", f"{src}: cells of a window ((2 sub + 1)^2), of which 9 are cells of the coarse grid"),
           f"{PREFIX}CoreHours": (f"{secs / 3600:.0f}", f"{src}: core_seconds / 3600")}
    for b in D["batches"]:
        w = WORD[b]
        for key, kk in (("R2", "Rtwo"), ("R1", "Rone")):
            a, c = acr[str(b)][key]["fine"], acr[str(b)][key]["coarse"]
            assert a["n"] == n == c["n"], (b, key, a["n"], c["n"])
            base = f"{src}: across_instances.{b}.{key}.fine"
            what = (f"squared error of {key} / that of Muon(2b), each at the cell it selects in its window (grid {SUB} "
                    f"times finer around the cell selected on the coarse grid), evaluation seeds, b = {b}, {n} instances")
            mac[f"{PREFIX}{kk}Med{w}"] = (f"{a['median']:.2f}", f"{base}.median: median over the instances of the {what}")
            mac[f"{PREFIX}{kk}Min{w}"] = (f"{a['min']:.2f}", f"{base}.min (instance {a['argmin']})")
            mac[f"{PREFIX}{kk}Max{w}"] = (f"{a['max']:.2f}", f"{base}.max (instance {a['argmax']})")
            mac[f"{PREFIX}{kk}Better{w}"] = (f"{a['better']}", f"{base}.better: instances (of {n}) with a ratio below 1")
            mac[f"{PREFIX}{kk}BetterSure{w}"] = (f"{a['better_2se']}", f"{base}.better_2se: instances (of {n}) below 1 by more than two bootstrap s.e. of the log ratio")
            mac[f"{PREFIX}{kk}WorseSure{w}"] = (f"{a['worse_2se']}", f"{base}.worse_2se: instances (of {n}) above 1 by more than two bootstrap s.e. of the log ratio")
            mac[f"{PREFIX}{kk}SignP{w}"] = (XC.sci(a["sign_p"]) if a["sign_p"] < 0.01 else f"{a['sign_p']:.2f}", f"{base}.sign_p: exact two-sided sign test over the instances")
            mac[f"{PREFIX}{kk}CoarseMed{w}"] = (f"{c['median']:.2f}", f"{src}: across_instances.{b}.{key}.coarse.median: the same at the cells selected on the coarse grid, from the runs of this run (the value of coolx.json)")
            mac[f"{PREFIX}{kk}CoarseBetter{w}"] = (f"{c['better']}", f"{src}: across_instances.{b}.{key}.coarse.better")
            t, x, y = acr[str(b)][key]["sub2"], stab[str(b)][key], chg[str(b)][key]
            mac[f"{PREFIX}{kk}HalfMed{w}"] = (f"{t['median']:.2f}", f"{src}: across_instances.{b}.{key}.sub2.median: the same on the sub-lattice with 2 steps per coarse interval")
            mac[f"{PREFIX}{kk}HalfBetter{w}"] = (f"{t['better']}", f"{src}: across_instances.{b}.{key}.sub2.better")
            mac[f"{PREFIX}{kk}Change{w}"] = (f"{abs(100 * x['relative_change']):.0f}" if abs(x['relative_change']) >= 0.0095 else f"{abs(100 * x['relative_change']):.1f}", f"{src}: stability.{b}.{key}.relative_change, absolute value in percent: median at SUB = 4 over median at SUB = 2, minus one")
            mac[f"{PREFIX}{kk}Stable{w}"] = ("stable" if x["stable"] else "not stable", f"{src}: stability.{b}.{key}.stable (same verdict at SUB = 2 and 4 and medians within {100 * STABLE:g} percent)")
            mac[f"{PREFIX}{kk}ToGain{w}"] = (f"{len(y['to_gain'])}", f"{src}: change_from_the_coarse_ratio.{b}.{key}.to_gain: instances {y['to_gain']} whose ratio passes below 1 against the coarse grid")
            mac[f"{PREFIX}{kk}ToLoss{w}"] = (f"{len(y['to_loss'])}", f"{src}: change_from_the_coarse_ratio.{b}.{key}.to_loss: instances {y['to_loss']} whose ratio passes to 1 or above against the coarse grid")
        for m in METHODS:
            g = gain[f"{m}__b{b}"]
            mac[f"{PREFIX}Gain{MM[m]}{w}"] = (f"{g['median']:.2f}", f"{src}: fine_over_coarse.{m}__b{b}.median: median over the {g['n']} instances of (evaluation median at the cell selected in the window) / (evaluation median at the cell selected on the coarse grid), {m}, b = {b} (smallest {g['min']:.2f}, largest {g['max']:.2f})")
            mac[f"{PREFIX}Edge{MM[m]}{w}"] = (f"{edge[f'{m}__b{b}']}", f"{src}: selected_on_an_edge_of_the_window.{m}__b{b}: instances (of {n}) whose selected cell is on an edge of its window")
            mac[f"{PREFIX}Moved{MM[m]}{w}"] = (f"{moved[f'{m}__b{b}']}", f"{src}: selected_cell_is_not_the_coarse_one.{m}__b{b}: instances (of {n}) whose window selects another cell than the coarse grid")
    XC.write_macros(NAME, mac)
    print(f"  {len(mac)} macros written to {NAME}_macros.json")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
def validate():
    t0 = time.time()
    out = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "blas_core": CX.blas_core()}
    sel, cgrid = coarse_reference()
    out["a_coarse_cells"] = check_coarse(sel)
    # (b) windows
    bad = []
    for k in COARSE:
        cells = window(*k)
        qa, la = sorted({c[0] for c in cells}), sorted({c[1] for c in cells})
        q0, l0 = COARSE[k]
        iq, il = QS.index(q0), LRS.index(l0)
        ok = (len(cells) == (2 * SUB + 1) ** 2 == len(set(cells)) and list(cells) == sorted(cells)
              and len(qa) == len(la) == 2 * SUB + 1 and qa[0] == QS[iq - 1] and qa[SUB] == q0 and qa[-1] == QS[iq + 1]
              and la[0] == LRS[il - 1] and la[SUB] == l0 and la[-1] == LRS[il + 1]
              and len(coarse_cells(cells)) == 9)
        for seg in (qa[:SUB + 1], qa[SUB:]):
            r = [(1 - seg[j + 1]) / (1 - seg[j]) for j in range(SUB)]
            ok = ok and max(r) / min(r) < 1 + 1e-6
        for seg in (la[:SUB + 1], la[SUB:]):
            r = [seg[j + 1] / seg[j] for j in range(SUB)]
            ok = ok and max(r) / min(r) < 1 + 1e-6
        if not ok:
            bad.append(list(k))
    out["b_windows"] = {"windows": len(COARSE), "bad": bad, "ok": not bad,
                        "example": {"key": [1, "R2", 8], "q": sorted({c[0] for c in window(1, "R2", 8)}),
                                    "lr0": sorted({c[1] for c in window(1, "R2", 8)})}}
    # (c) replay of runs on the coarse cells of three windows, (d) determinism
    rep, okc = [], True
    for (inst, m, b, seed) in ((0, "R2", 8, 21), (3, "muon_2b", 16, 24), (7, "R1", 32, 28)):
        cells = coarse_cells(window(inst, m, b))
        r = run_one(("fine", inst, m, b, seed, PASSES, cells))
        c0 = COARSE[(inst, m, b)]
        mine = float(r["final"][cells.index(c0)])
        stored = sel[(inst, m, b)]["eval"][EVAL.index(seed)]
        exact = bool(mine == stored)
        good = exact if inst >= 1 else bool(_rel(mine, stored) < 1e-5)
        okc &= good and r["blas_core"] == CX.REF_CORE and r["blas_threads"] == 1
        rep.append({"task": [inst, m, b, seed], "cell": list(c0), "mine": mine, "stored": stored, "exact": exact,
                    "ok": bool(good), "kernels": r["blas_core"], "threads": r["blas_threads"],
                    "through_helper": bool(r["delegated"]), "seconds": r["seconds"]})
    out["c_replay"] = {"tasks": rep, "ok": bool(okc)}
    t = ("fine", 5, "R2", 32, 13, PASSES, window(5, "R2", 32)[:6])
    a, c = run_one(t), run_one(t)
    out["d_determinism"] = {"task": [5, "R2", 32, 13], "cells": 6,
                            "ok": bool(np.array_equal(a["final"], c["final"]) and np.array_equal(a["min"], c["min"]))}
    CX.close_helper()
    out["seconds"] = time.time() - t0
    out["ok"] = bool(out["a_coarse_cells"]["ok"] and out["b_windows"]["ok"] and out["c_replay"]["ok"]
                     and out["d_determinism"]["ok"])
    XC.dump(f"{NAME}_validation.json", CX._clean(out))
    for k in ("a_coarse_cells", "b_windows", "c_replay", "d_determinism"):
        print(f"  {k}: {'ok' if out[k]['ok'] else 'FAILED'}")
    print(f"validation {'PASSED' if out['ok'] else 'FAILED'} in {out['seconds']:.0f} s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true", help="shards, tasks and estimated cost")
    ap.add_argument("--finalize", action="store_true", help="statistics from the finished shards")
    ap.add_argument("--validate", action="store_true", help="checks of the plan and replay of stored runs")
    ap.add_argument("--smoke", action="store_true", help="with --plan or --finalize: the tiny version")
    a = ap.parse_args()
    if a.plan:
        plan_report(a.smoke)
    if a.validate:
        validate()
    if a.finalize:
        finalize(a.smoke)
