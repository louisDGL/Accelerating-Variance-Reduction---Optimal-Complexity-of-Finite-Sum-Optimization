#!/usr/bin/env python3
"""Reviewer's checks of note N3 (paper/adam/notes/n3_mnist.md): harness adam/experiments/n3_mnist.py (imported, not
modified) and results adam/results/n3_mnist.json (read only).

  python3 adam/checks/n3_review.py json           # recompute the note's numbers from the result file (no compute)
  python3 adam/checks/n3_review.py smoke          # validation 1 again: SAGA / SAGA-Muon, seed 10, 4 passes, vs the
                                                  # paper's stored runs (muon/results/SVRG_mnist.json); ~1 min, local
  python3 adam/checks/n3_review.py spectra        # spectra of the pixel metrics (diagonal vs covariance); local
  python3 adam/checks/n3_review.py grid --part 1  # cluster: equal-budget grids (15 configurations per method, the
  python3 adam/checks/n3_review.py grid --part 2  # same structure), every configuration on the 7 seeds 0,1,10..14;
                                                  # part 2 also reruns stored confirmation runs and tests the stall
Each `grid` part prints one JSON line per run (prefix RUN) and a summary; run it through adam/tools/cluster.py.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("n3", ROOT / "adam" / "experiments" / "n3_mnist.py")
n3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(n3)
RESULT = ROOT / "adam" / "results" / "n3_mnist.json"
CERT = 1.34e-11


def load_result():
    return json.loads(RESULT.read_text())


def pass_to(points, t):
    return next((p[1] for p in points if p[3] <= t), None)


def gap_at(points, passes):
    """Gap at the first checkpoint with at least `passes` passes."""
    return next((p[3] for p in points if p[1] >= passes - 1e-9), None)


# ------------------------------------------------------------------ 1. numbers of the note from the JSON
def check_json(args):
    d = load_result()
    S, F = d["summary"], d["families"]
    shiftg = {g: v["gap_shift_applied_to_confirmation"] for g, v in d["groups"].items()}
    print("reference:", {k: d["reference"][k] for k in ("objective", "iterations", "gap_upper_bound",
                                                       "difference_to_paper")})
    lb = d["reference"]["lbfgs"]["best_so_far"]
    print(f"L-BFGS best gap after 20 / 40 / 65 evaluations: {lb[19]:.3g} / {lb[39]:.3g} / {lb[64]:.3g}")
    print("setup_cost:", {k: v for k, v in d["setup_cost"].items() if k != "note"})
    print("\nrow: per-seed passes to 1e-6 | to certified level 1.34e-11 | final gaps")
    for lab, s in S.items():
        if "cfg" not in s:
            continue
        runs = d["confirm"].get(lab) or d["confirm"].get(s.get("alias_of", ""), {})
        sh = shiftg.get(s.get("group"), 0.0)
        pc = [pass_to([[p[0], p[1], p[2], p[3] + sh] for p in r["points"]], CERT) for r in
              sorted(runs.get("runs", []), key=lambda r: r["seed"])]
        print(f"  {lab:32s} {s['passes_to_1e-06']['per_seed']} | {pc} | {s['final_gap_range']}")
    # median gaps of Adam(0.7,0.7) and SAGA-Muon at 8, 12, 16 passes (note, N3-2)
    for lab in ("Adam(0.7,0.7)", "SAGA-Muon", "cov-Adam(0.9,0.99)", "cov-SAGA"):
        runs = d["confirm"][lab]["runs"]
        print(f"  median gap of {lab} at 8/12/16/40/65 passes:",
              [f"{np.median([gap_at(r['points'], p) for r in runs]):.2g}" for p in (8, 12, 16, 40, 65)])
    # paired per-seed differences in passes to 1e-6
    def per_seed(lab):
        runs = sorted(d["confirm"][lab]["runs"], key=lambda r: r["seed"])
        return np.array([pass_to(r["points"], 1e-6) for r in runs])
    for a, b in (("cov-Adam(0.9,0.99)", "cov-SAGA"), ("cov-Adam(0.9,0.99)", "SAGA-Muon"), ("cov-SAGA", "SAGA-Muon"),
                 ("cov-sign", "cov-SAGA"), ("Adam(0.7,0.7)", "SAGA-Muon")):
        print(f"  paired passes to 1e-6, {a} - {b} (seeds 10..14):", np.round(per_seed(a) - per_seed(b)).tolist())
    # tuning budgets: distinct configurations in the final record + replaced records
    print("\ntuning budget (distinct configurations: final record + replaced records, coarse scans excluded)")
    for nm, fr in F.items():
        cf = {json.dumps(r["cfg"], sort_keys=True) for r in fr["tuning_runs"]}
        allc = set(cf)
        for e in fr.get("earlier_records", []):
            allc |= {json.dumps(r["cfg"], sort_keys=True) for r in e.get("tuning_runs", [])}
        print(f"  {nm:28s} final {len(cf):3d}  all {len(allc):3d}  from {fr.get('from_group')}")
    # per-q rows: best median passes to 1e-6 on the tuning seeds and whether it sits at the lr edge of its row
    print("\nper-q rows of the cooled families (median passes to 1e-6 on tuning seeds 0, 1)")
    for nm, fr in F.items():
        rows = {}
        for r in fr["tuning_runs"]:
            if "q" not in r["cfg"]:
                break
            c = r["cfg"]
            rows.setdefault((c.get("delta"), c["q"]), {}).setdefault(c["lr"], []).append(
                np.inf if r["passes_to"]["1e-06"] is None else r["passes_to"]["1e-06"])
        for (dl, q), byl in sorted(rows.items(), key=lambda t: (str(t[0][0]), t[0][1])):
            lrs = sorted(byl)
            med = [float(np.median(byl[x])) for x in lrs]
            i = int(np.argmin(med))
            if np.isfinite(med[i]) and i in (0, len(lrs) - 1):
                print(f"  {nm} delta={dl} q={q}: best {med[i]:.0f} passes at lr {lrs[i]:.3g}, EDGE of "
                      f"[{lrs[0]:.3g}, {lrs[-1]:.3g}]; neighbours {[round(m, 1) for m in med[max(0, i - 2):i + 3]]}")
    # 16-pass gaps of cov-SAGA at delta 1.6 and the small deltas (note, N3-5 and Section 6)
    def g16(fr):
        out = {}
        for r in fr["tuning_runs"]:
            out.setdefault(json.dumps(r["cfg"], sort_keys=True), []).append(r["gap_at_16"] if r["gap_at_16"] is not None
                                                                           and np.isfinite(r["gap_at_16"]) else np.inf)
        return {k: float(np.median(v)) for k, v in out.items()}
    best_by_delta = {}
    for rec in [F["cov-SAGA"]] + F["cov-SAGA"].get("earlier_records", []):
        for k, v in g16(rec).items():
            c = json.loads(k)
            if c["delta"] not in best_by_delta or v < best_by_delta[c["delta"]][0]:
                best_by_delta[c["delta"]] = (v, c["lr"])
    print("\ncov-SAGA best 16-pass gap per delta over all records:",
          {k: (f"{v[0]:.3g}", v[1]) for k, v in sorted(best_by_delta.items())})
    fin = g16(F["cov-SAGA"])
    print("cov-SAGA final record, delta 1.6:", sorted((json.loads(k)["lr"], f"{v:.3g}") for k, v in fin.items()
                                                  if json.loads(k)["delta"] == 1.6))
    for nm in ("diagG-SAGA-p0.5", "diagH-SAGA-p0.5", "diagG-SAGA-p1", "diagH-SAGA-p1"):
        sc = g16(F[nm])
        bd = {}
        for k, v in sc.items():
            c = json.loads(k)
            if c["delta"] not in bd or v < bd[c["delta"]][0]:
                bd[c["delta"]] = (v, c["lr"])
        print(f"{nm}: best 16-pass gap per delta", {k: (f"{v[0]:.3g}", v[1]) for k, v in sorted(bd.items())})


# ------------------------------------------------------------------ 2. validation 1 again
def check_smoke(args):
    n3.setup()
    paper = json.loads(n3.PAPER_JSON.read_text())
    for name, pname, cfg in (("SAGA", "SAGA", {"lr": 1.25}), ("SAGA-Muon", "SAGA\u2013Muon", {"lr": 0.04, "q": 0.85})):
        r = n3.run(name, cfg, 10, args.passes)
        pr = next(x for x in paper["confirmed"][pname] if x["seed"] == 10)
        worst = 0.0
        for a, b in zip(r["points"], pr["points"]):
            fa, fb = a[3] + n3.G["fref"], b[3] + n3.PAPER_FREF        # objective values, no reference involved
            rel = abs((fa - n3.G["fref"]) / (fb - n3.G["fref"]) - 1)
            worst = max(worst, rel) if a[0] > 0 else worst
            print(f"  {name:10s} step {a[0]:5d} vs {b[0]:5d}  F {fa:.15f} paper {fb:.15f}  relative gap diff {rel:.1e}")
        print(f"{name}: worst relative difference of the gaps after the start {worst:.1e}")


# ------------------------------------------------------------------ 3. spectra of the metrics
def check_spectra(args):
    X, y = n3.load()
    S = X.T @ X / X.shape[0]
    h = np.linalg.eigvalsh(S)
    act = np.diag(S) > 0
    print(f"pixels with a nonzero value somewhere: {int(act.sum())} of 784")
    Sa = S[np.ix_(act, act)]
    for delta in (1e-4, 1e-2, 0.4, 1.6):
        e_id = np.linalg.eigvalsh(Sa + delta * np.eye(len(Sa)))
        D = np.diag(Sa) + delta
        e_dg = np.linalg.eigvalsh((Sa + delta * np.eye(len(Sa))) / np.sqrt(np.outer(D, D)))
        print(f"delta {delta:g}: Sigma+delta: top {e_id[-1]:.3g}, 2nd {e_id[-2]:.3g}, min {e_id[0]:.3g}, "
              f"cond {e_id[-1] / e_id[0]:.3g} | diag-scaled: top {e_dg[-1]:.3g}, 2nd {e_dg[-2]:.3g}, "
              f"min {e_dg[0]:.3g}, cond {e_dg[-1] / e_dg[0]:.3g}")
    v = np.linalg.eigh(S)[1][:, -1]
    m = X.mean(axis=0)
    print(f"top eigenvalue {h[-1]:.4g}; cosine(top eigenvector, mean image) = {abs(v @ m) / np.linalg.norm(m):.4f}")


# ------------------------------------------------------------------ 4. equal-budget grids (cluster)
def grids(part):
    lr5 = (2 ** -1, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0)
    qs = (0.7, 0.75, 0.8)
    cooled = lambda c, delta=None: [dict({"lr": c * f, "q": q}, **({} if delta is None else {"delta": delta}))
                                    for q in qs for f in lr5]
    const = lambda c, delta=None: [dict({"lr": c * 2 ** (k / 4)}, **({} if delta is None else {"delta": delta}))
                                   for k in range(-7, 8)]
    if part == 1:
        return {"SAGA-Muon": cooled(0.226), "cov-Adam(0.9,0.99)": cooled(0.0128, 1.6),
                "cov-SAGA": const(8.192, 1.6), "SAGA": const(1.25)}
    return {"cov-Muon": cooled(0.16, 1.6), "Adam(0.7,0.7)": cooled(0.016), "cov-sign": cooled(0.00905, 1.6)}


RERUNS = [("SAGA-Muon", "SAGA-Muon"), ("cov-Adam(0.9,0.99)", "cov-Adam(0.9,0.99)"), ("cov-SAGA", "cov-SAGA"),
          ("Adam(0.7,0.7)", "Adam(0.7,0.7)"), ("diagG-SAGA-p0.5", "diagG-SAGA-p0.5"),
          ("Adam-rawv-const", "Adam-rawv-const")]
STALL = [("Adam(0.7,0.7)", {"lr": 0.016, "q": 0.75}), ("Adam(0.7,0.7)", {"lr": 0.016, "q": 0.85}),
         ("Adam(0.7,0.7)", {"lr": 0.004, "q": 0.85}), ("Adam(0.7,0.7)", {"lr": 0.004, "q": 0.95})]


def _task(t):
    kind, name, cfg, seed, early = t
    np.seterr(all="ignore")
    r = n3.run(name, cfg, seed, n3.PASSES, early=early)
    pts = r["points"]
    return {"kind": kind, "name": name, "cfg": cfg, "seed": seed, "status": r["status"], "gap16": r["gap_at_16"],
            "p6": pass_to(pts, 1e-6), "pcert": pass_to(pts, CERT), "last": pts[-1][3], "last_pass": pts[-1][1],
            "points": [[int(p[0]), round(p[1], 5), float(f"{p[3]:.6g}")] for p in pts] if kind != "grid" else None,
            "us": 1e6 * r["seconds_per_update"]}


def run_grid(args):
    from multiprocessing import Pool
    n3.setup()
    print("F_ref used:", n3.G["fref"], flush=True)
    seeds = (0, 1) + n3.SEEDS
    tasks = [("grid", nm, c, s, True) for nm, g in grids(args.part).items() for c in g for s in seeds]
    if args.part == 2:
        d = load_result()
        for lab, nm in RERUNS:
            tasks.append(("rerun", nm, d["summary"][lab]["cfg"], 10, False))
        for nm, c in STALL:
            tasks.append(("stall", nm, c, 10, False))
    tasks.sort(key=lambda t: (t[0] == "grid", t[1] != "SAGA"))
    t0 = time.time()
    out = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_task, tasks, chunksize=1):
            out.append(r)
            print("RUN " + json.dumps(r, separators=(",", ":")), flush=True)
    print(f"{len(tasks)} runs in {time.time() - t0:.0f} s on {args.workers} workers", flush=True)
    summarize_runs(out)


def summarize_runs(out):
    by = {}
    for r in out:
        if r["kind"] == "grid":
            by.setdefault(r["name"], {}).setdefault(json.dumps(r["cfg"], sort_keys=True), {})[r["seed"]] = r
    for nm, cfgs in by.items():
        rows = []
        for k, v in cfgs.items():
            tune = [v[s]["p6"] or np.inf for s in (0, 1) if s in v]
            conf = [v[s]["p6"] or np.inf for s in n3.SEEDS if s in v]
            g16 = [v[s]["gap16"] if v[s]["gap16"] is not None else np.inf for s in (0, 1) if s in v]
            rows.append((k, float(np.median(tune)), float(np.median(g16)), float(np.median(conf)),
                         [round(x) if np.isfinite(x) else None for x in conf]))
        o = min(rows, key=lambda r: (r[1], r[2]))
        s16 = min(rows, key=lambda r: r[2])
        bc = min(rows, key=lambda r: r[3])
        print(f"{nm}: {len(rows)} configurations x 7 seeds")
        print(f"   oracle rule on tuning seeds -> {o[0]}: confirmation median {o[3]} per seed {o[4]}")
        print(f"   16-pass rule on tuning seeds -> {s16[0]}: confirmation median {s16[3]} per seed {s16[4]}")
        print(f"   best on the confirmation seeds -> {bc[0]}: median {bc[3]} per seed {bc[4]}")
        for r in sorted(rows):
            print(f"      {r[0]}: tune {r[1]} g16 {r[2]:.3g} conf {r[3]} {r[4]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("json")
    s = sub.add_parser("smoke")
    s.add_argument("--passes", type=int, default=4)
    sub.add_parser("spectra")
    g = sub.add_parser("grid")
    g.add_argument("--part", type=int, choices=(1, 2), required=True)
    g.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    np.seterr(all="ignore")
    {"json": check_json, "smoke": check_smoke, "spectra": check_spectra, "grid": run_grid}[a.what](a)


if __name__ == "__main__":
    main()
