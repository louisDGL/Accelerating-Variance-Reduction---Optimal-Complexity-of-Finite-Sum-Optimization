"""Post-hoc extension "coolrx" of the refined-grid run "coolr" (extra/x_coolr.py), 11 December 2026: is the optimum of
the two-batch step outside the refined window?

Why. In coolr every one of the 16 instances selects, for R1 and R2 at b = 8, a cell on the upper edge in q of its
window (q = 0.995), and at b = 16 five (R2) and seven (R1) instances a cell on the lower edge (q = 0.98). A window
ends one coarse step from the coarse selection, so the optimum may lie outside it. coolr fixed in advance that no
window would be extended; this run is that extension, decided AFTER its results were seen. The primary numbers stay
those of coolr; this run only says whether wider windows would change them.

Design, fixed before any result of this run.
  Instances, methods, seeds, streams, passes, arithmetic: those of coolr (all three methods, so that the same
  refinement and the same extension apply to Muon(2b) and to the two-batch steps).
  Batch sizes. b = 8 and 16: those where R1 or R2 selected a cell on an edge of its window. (b = 32: none.)
  Extended window. In q, from the coarse value two steps below the coarse selection (or the bottom of the grid) up to
  the top of the grid (q = 1), with SUB = 4 steps between neighbouring coarse values, of equal ratio in 1 - q (the
  last interval, which ends at q = 1, in equal steps of q); in lr0 the nine values of the coolr window. The edge cells
  in lr0 selected by Muon(2b) in coolr (2 instances at b = 8 and at b = 16, which beat the best interior cell by less
  than 0.5 %) are not extended.
  Cells computed here: the extended window without the cells already computed by coolr, whose runs are reused.
  Protocol. That of coolr on the union: smallest median over the selection seeds 10..19 (first cell in increasing
  (q, lr0) on a tie), reported by the median over the evaluation seeds 20..29.
  Reading rules. (a) The primary result remains that of coolr. (b) For each b and ratio R2 and R1 to Muon(2b): median
  and counts over the instances, sign test, verdict (consistent gain, loss or neither), on the extended windows; the
  number of selections on the new edges. (c) If a verdict changes, or a median over the instances moves by more than
  5 %, at some b and ratio, the note must give both and say that the comparison depends on the extent of the grid;
  otherwise it keeps the numbers of coolr and says that the wider windows change no verdict.
  Checks. The new cells that are coarse cells (coarse q and lr0) must reproduce the stored medians of coolx_grids.json
  (six digits); no cell is computed twice.
  Erratum (11 December 2026, after the run; the design text above is left as written): the upper edge in q at b = 8 is
  q = 0.99 to 0.998 according to the instance, not 0.995; the lower edge at b = 16 is q = 0.99, not 0.98; the lr0-edge
  cells of Muon(2b) beat the best interior cell by at most 0.55 %.

Usage (from experiments/bias_law/two_batch):
    python3 extra/x_coolrx.py --plan [--smoke]
    python3 extra/x_pool.py pool --names coolrx --workers N
    python3 extra/x_coolrx.py --finalize [--smoke]
Results: results/bias_law/two_batch/extra/coolrx.json and coolrx_macros.json.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402
import x_pool as XP  # noqa: E402
import x_coolx as CX  # noqa: E402
import x_coolr as CR  # noqa: E402

NAME = "coolrx"
PREFIX = "Xcoolrx"
INSTANCES, METHODS = CR.INSTANCES, CR.METHODS
BATCHES = (8, 16)
SELECT, EVAL, PASSES = CR.SELECT, CR.EVAL, CR.PASSES
QS, LRS, SUB = CR.QS, CR.LRS, CR.SUB
BELOW = 2                                          # coarse steps kept below the coarse selection
KIND = 6                                           # bootstrap streams of this run
SHARD_SECONDS = 100.0
MOVE = 0.05                                        # a median that moves by more than this is reported (rule (c))
WORD = CR.WORD
MM = CR.MM


# ----------------------------------------------------------------------------------------------------------------------
# windows and plan
# ----------------------------------------------------------------------------------------------------------------------
def q_axis(inst, method, b):
    """The values of q of the extended window of (instance, method, b)."""
    q0 = CR.COARSE[(inst, method, b)][0]
    i = max(QS.index(q0) - BELOW, 0)
    coarse = QS[i:]
    out = [coarse[0]]
    for lo, hi in zip(coarse, coarse[1:]):
        if hi < 1.0:
            out += CR._cut(lo, hi, True)
        else:                                                    # 1 - q reaches 0: equal steps of q
            out += [float(f"{lo + (hi - lo) * j / SUB:.10g}") for j in range(1, SUB)]
        out.append(hi)
    assert all(u < v for u, v in zip(out, out[1:])), out
    return out


def lr_axis(inst, method, b):
    return sorted({c[1] for c in CR.window(inst, method, b)})


def extended(inst, method, b):
    """All the cells of the extended window, in increasing (q, lr0)."""
    return tuple((q, lr) for q in q_axis(inst, method, b) for lr in lr_axis(inst, method, b))


def new_cells(inst, method, b):
    """The cells of the extended window that coolr did not compute."""
    old = set(CR.window(inst, method, b))
    return tuple(c for c in extended(inst, method, b) if c not in old)


def design(smoke=False):
    if smoke:
        return {"instances": (0, 1), "batches": (8, 16), "select": SELECT[:2], "eval": EVAL[:3], "passes": 3,
                "shard_seconds": 1.0}
    return {"instances": INSTANCES, "batches": BATCHES, "select": SELECT, "eval": EVAL, "passes": PASSES,
            "shard_seconds": SHARD_SECONDS}


def tasks(smoke=False):
    D = design(smoke)
    shards = []
    for inst in D["instances"]:
        ts = [("fine", inst, m, b, s, D["passes"], new_cells(inst, m, b))
              for b in D["batches"] for m in METHODS for s in D["select"] + D["eval"]]
        shards += CX._pack(ts, D["shard_seconds"])
    return shards


def run_one(task):
    return CX.run_one(task)


def plan_report(smoke=False):
    sh = tasks(smoke)
    ts = [t for s in sh for t in s]
    ref = sum(CX.est_seconds(t) for t in ts)
    runs = sum(len(t[6]) for t in ts)
    longest = max(sum(CX.est_seconds(t) for t in s) for s in sh)
    print(f"{NAME}{'_smoke' if smoke else ''}: {len(sh)} shards, {len(ts)} tasks, {runs} runs of {ts[0][5]} passes")
    print(f"  cost at the speed of the node of the main phase: {ref:.0f} s = {ref / 3600:.1f} core-hours; "
          f"longest shard {longest:.0f} s at that speed, {longest * CX.SLOW / 60:.1f} min on a machine {CX.SLOW} times slower")


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def _runs(results):
    d = {}
    for r in results:
        e = d.setdefault((r["inst"], r["method"], r["b"]), {})
        for (q, lr0), f in zip(r["cells"], r["final"]):
            e.setdefault((float(q), float(lr0)), {})[r["seed"]] = float(f)
    return d


def _verdict(a):
    return "gain" if a.get("consistent_gain") else "loss" if a.get("consistent_loss") else "neither"


def finalize(smoke=False):
    D = design(smoke)
    tag = NAME + ("_smoke" if smoke else "")
    src = f"results/bias_law/two_batch/extra/{tag}.json"
    _, res_new, missing, nsh = XP.load(NAME, smoke)
    _, res_old, missing_old, _ = XP.load(CR.NAME, smoke)
    print(f"{tag}: {nsh - len(missing)}/{nsh} shards read, {len(res_new)} tasks; coolr: {len(res_old)} tasks"
          + (f"; MISSING shards {missing}" if missing else "") + (f"; coolr MISSING {missing_old}" if missing_old else ""))
    new, old = _runs(res_new), _runs(res_old)
    sel, cgrid = CR.coarse_reference()
    errors = int(sum(r["errors"] for r in res_new))
    kern = {}
    for r in res_new:
        kk = f"{r['blas_core']}, {r.get('blas_threads')} thread(s)"
        kern[kk] = kern.get(kk, 0) + 1
    under_ref = set(kern) <= {f"{CX.REF_CORE}, 1 thread(s)"}
    want = set(D["select"]) | set(D["eval"])
    replay = {"cells": 0, "worst": 0.0, "bad": []}
    reports, per, overlap = {}, {}, 0
    for inst in D["instances"]:
        rp, pi = {}, {}
        for b in D["batches"]:
            rec, info, ev = {"complete": True}, {}, {}
            for m in METHODS:
                cells = extended(inst, m, b)
                a, c = old.get((inst, m, b), {}), new.get((inst, m, b), {})
                overlap += len(set(a) & set(c))
                d = {**a, **c}
                if not all(set(d.get(x, {})) >= want for x in cells):
                    rec["complete"] = False
                    info[m] = None
                    continue
                med = lambda x, seeds: float(np.median(CX._fin([d[x][s] for s in seeds])))   # noqa: E731
                smed = {x: med(x, D["select"]) for x in cells}
                best = min(cells, key=lambda x: (smed[x], x))
                qa, la = sorted({x[0] for x in cells}), sorted({x[1] for x in cells})
                ev[m] = CX._fin([d[best][s] for s in D["eval"]])
                inside = CR.window(inst, m, b)
                info[m] = {"q": best[0], "lr0": best[1], "median": med(best, D["eval"]), "select_median": smed[best],
                           "edge_q_low": bool(best[0] == qa[0]), "edge_q_top": bool(best[0] == qa[-1]),
                           "edge_lr0": bool(best[1] in (la[0], la[-1])), "outside_the_coolr_window": bool(best not in inside),
                           "select_median_of_coolr_choice_over_best": (min(smed[x] for x in inside) / smed[best]
                                                                       if smed[best] > 0 else None)}
                if not smoke:                                    # replay of the new coarse cells
                    for x in cells:
                        if x in c and x[0] in QS and x[1] in LRS:
                            sm, md = cgrid[(inst, m, b)][x]
                            w = max(CR._rel(smed[x], sm), CR._rel(med(x, D["eval"]), md))
                            replay["cells"] += 1
                            replay["worst"] = max(replay["worst"], w)
                            if not w < 1e-5:
                                replay["bad"].append([inst, m, b, list(x), smed[x], sm, med(x, D["eval"]), md])
            if rec["complete"]:
                for key in ("R2", "R1"):
                    rec[f"ratio_{key}"] = CX.boot_ratio(ev[key], ev["muon_2b"], (KIND, inst, b, CX.PAIR[key]))
            rp[str(b)], pi[str(b)] = rec, info
        reports[inst], per[str(inst)] = rp, pi
    assert overlap == 0, f"{overlap} cells computed by both runs"
    replay["ok"] = bool(smoke or (replay["cells"] > 0 and not replay["bad"]))
    for key in ("R2", "R1"):
        for inst in D["instances"]:
            for b in D["batches"]:
                per[str(inst)][str(b)][f"ratio_{key}"] = reports[inst][str(b)].get(f"ratio_{key}")
    acr = {str(b): {key: CX.across(reports, b, key) for key in ("R2", "R1")} for b in D["batches"]}
    incomplete = {str(b): [i for i in D["instances"] if not reports[i][str(b)]["complete"]] for b in D["batches"]}
    edges = {f"{m}__b{b}": {k: int(sum(bool(per[str(i)][str(b)].get(m) and per[str(i)][str(b)][m][k])
                                       for i in D["instances"]))
                            for k in ("edge_q_low", "edge_q_top", "edge_lr0", "outside_the_coolr_window")}
             for b in D["batches"] for m in METHODS}
    compare = None
    primary = os.path.join(XC.OUT, f"{CR.NAME}.json")
    if not smoke and os.path.exists(primary):
        with open(primary) as fh:
            cr = json.load(fh)
        compare = {}
        for b in D["batches"]:
            compare[str(b)] = {}
            for key in ("R2", "R1"):
                a, f = acr[str(b)][key], cr["across_instances"][str(b)][key]["fine"]
                change = a["median"] / f["median"] - 1.0
                compare[str(b)][key] = {"median_coolr": f["median"], "median_extended": a["median"],
                                        "relative_change": change, "verdict_coolr": _verdict(f),
                                        "verdict_extended": _verdict(a),
                                        "report_both": bool(_verdict(a) != _verdict(f) or abs(change) > MOVE)}
    verdict = {key: {f"consistent_{w}_at": [b for b in D["batches"] if acr[str(b)][key].get(f"consistent_{w}")]
                     for w in ("gain", "loss")} for key in ("R2", "R1")}
    for b in D["batches"]:
        for key in ("R2", "R1"):
            a = acr[str(b)][key]
            if a.get("n"):
                extra = ""
                if compare:
                    x = compare[str(b)][key]
                    extra = (f"; coolr {x['median_coolr']:.3f} ({x['verdict_coolr']}) -> {x['verdict_extended']}, "
                             f"change {100 * x['relative_change']:+.1f} %")
                print(f"  b = {b:2d} {key}: median {a['median']:.3f} (better on {a['better']} of {a['n']}){extra}")
    print(f"  selections: {edges}")
    print(f"  replay of the new coarse cells: {replay['cells']} cells, worst {replay['worst']:.1e}, ok {replay['ok']}")
    secs = float(sum(r["seconds"] for r in res_new))
    out = {"meta": XC.meta(name=NAME, smoke=smoke, instances=list(D["instances"]), methods=list(METHODS),
                           batches=list(D["batches"]), select_seeds=list(D["select"]), eval_seeds=list(D["eval"]),
                           passes=D["passes"], sub=SUB, steps_below=BELOW, post_hoc=True,
                           window="q from two coarse steps below the coarse selection to the top of the grid, 4 steps per "
                                  "coarse interval; lr0 as in coolr; the cells of coolr are reused"),
           "shards": nsh, "missing_shards": missing, "coolr_missing_shards": missing_old, "tasks_done": len(res_new),
           "svd_errors": errors, "tasks_per_kernel": kern, "all_under_reference": under_ref, "core_seconds": secs,
           "replay_of_the_new_coarse_cells": replay, "incomplete_instances": incomplete, "per_instance": per,
           "across_instances": acr, "verdict": verdict, "selections": edges, "comparison_with_coolr": compare}
    XC.dump(f"{tag}.json", CX._clean(out))
    complete = (not missing and not missing_old and not any(incomplete.values()) and under_ref and replay["ok"]
                and errors == 0 and compare is not None)
    if not smoke and not complete:
        stale = os.path.join(XC.OUT, f"{NAME}_macros.json")
        if os.path.exists(stale):
            os.remove(stale)
    if smoke or not complete:
        print(f"  {tag}: no macro written (smoke test, or an incomplete or unverified run: {incomplete}, replay {replay['ok']})")
        return out
    n = len(D["instances"])
    mac = {f"{PREFIX}CoreHours": (f"{secs / 3600:.0f}", f"{src}: core_seconds / 3600")}
    for b in D["batches"]:
        w = WORD[b]
        for key, kk in (("R2", "Rtwo"), ("R1", "Rone")):
            a, x = acr[str(b)][key], compare[str(b)][key]
            mac[f"{PREFIX}{kk}Med{w}"] = (f"{a['median']:.2f}", f"{src}: across_instances.{b}.{key}.median: median over the {n} instances of the squared error of {key} / that of Muon(2b), extended windows (post hoc), b = {b}")
            mac[f"{PREFIX}{kk}Better{w}"] = (f"{a['better']}", f"{src}: across_instances.{b}.{key}.better: instances (of {n}) with a ratio below 1")
            mac[f"{PREFIX}{kk}Change{w}"] = (f"{abs(100 * x['relative_change']):.0f}" if abs(x['relative_change']) >= 0.0095 else f"{abs(100 * x['relative_change']):.1f}", f"{src}: comparison_with_coolr.{b}.{key}.relative_change, absolute value in percent: median over the instances with the extended windows against coolr")
        for m in METHODS:
            e = edges[f"{m}__b{b}"]
            mac[f"{PREFIX}Outside{MM[m]}{w}"] = (f"{e['outside_the_coolr_window']}", f"{src}: selections.{m}__b{b}.outside_the_coolr_window: instances (of {n}) that select a cell outside the window of coolr")
            mac[f"{PREFIX}Top{MM[m]}{w}"] = (f"{e['edge_q_top']}", f"{src}: selections.{m}__b{b}.edge_q_top: instances (of {n}) that select q = 1")
    XC.write_macros(NAME, mac)
    print(f"  {len(mac)} macros written to {NAME}_macros.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.plan:
        plan_report(a.smoke)
    if a.finalize:
        finalize(a.smoke)
