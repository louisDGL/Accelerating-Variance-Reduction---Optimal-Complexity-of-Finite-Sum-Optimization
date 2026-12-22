#!/usr/bin/env python3
"""Command line of the benchmark harness of the Adam study (protocol: paper/adam/process/BENCH_PROTOCOL.md;
interface and worked example: adam/bench/README.md). Run from the repository root, one BLAS thread:

  python3 adam/bench/run.py ref    --dataset phishing [--lam main|ill] [--track scaled|raw] [--max-seconds 1500]
        reference value F_ref with its certificate -> adam/results/bench/ref/
  python3 adam/bench/run.py one    --dataset mnist --method saga --cfg '{"lr": 1.25}' --seed 10 [--passes 100]
        a single run, prints its checkpoints (--cfg default: the default rule of the method)
  python3 adam/bench/run.py tune   --dataset phishing --method saga [--lam ..] [--track ..] [--b 128] [--workers N]
        Section 5 of the protocol: tuned track (24 configurations on seeds 0 and 1, selection, seeds 10 to 14) and
        default track -> adam/results/bench/<track>/<lam>/<dataset>/<method>.json
  python3 adam/bench/run.py time   --dataset phishing [--lam ..] [--track ..] [--b 128]
        three timed repetitions (seed 10, one process) of the selected and default configurations of every method
        stored for this dataset -> .../<dataset>/_timing.json
  python3 adam/bench/run.py report [--lam main] [--track scaled] [--b 128]
        the tables of the protocol from the stored files
  python3 adam/bench/run.py check  [--what n3|fd|all]
        validation: reproduction of the stored runs of adam/experiments/n3_mnist.py, finite differences

Heavy commands (ref on large datasets, tune, time) go through adam/tools/cluster.py, one node per job; `tune` uses
a pool of len(os.sched_getaffinity(0)) workers.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per process, set before numpy is imported

import argparse      # noqa: E402
import importlib.util  # noqa: E402
import json          # noqa: E402
import platform      # noqa: E402
import sys           # noqa: E402
import time          # noqa: E402

import numpy as np   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core          # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import hostlabel     # noqa: E402  (pseudonym of the machine: real machine names are never written)

TUNE_SEEDS, SEEDS = (0, 1), tuple(range(10, 20))    # ten reporting seeds: Amendment 1 (A1.5) of the protocol
G = {}                                       # problem and method shared with the workers (fork)


# ------------------------------------------------------------------ small helpers
def sig(x, digits=4):
    """Round to `digits` significant digits (None for None, non-finite values as strings: JSON has no inf)."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return str(x)
    return float(f"{x:.{digits}g}")


def num(x):
    """Inverse of sig for the non-finite strings."""
    return float(x) if isinstance(x, str) else x


def load_method(name):
    path = core.BENCH / "methods" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"bench_method_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod.SPEC.get("hypers", {})) <= 2, "at most two tuned hyperparameters (protocol, Section 5)"
    return mod


def out_dir(prob):
    return core.RES / prob.track / prob.lam_name / prob.name


def out_name(method, b):
    return f"{method}.json" if b == 128 else f"{method}__b{b}.json"


def allowed_targets(prob, spec):
    """Reportable targets of the problem, restricted by the optional SPEC["targets"]."""
    return [t for t in prob.targets if t in spec.get("targets", core.TARGETS)]


def selection_target(spec):
    """The 1e-6 target (protocol, Section 5), or the smallest target a restricted method is compared on."""
    ts = spec.get("targets", core.TARGETS)
    return core.HEADLINE if core.HEADLINE in ts else min(ts)


def execute(prob, mod, cfg, seed, budget=core.BUDGET, stop_gap=None, stall=False):
    """One run. cfg None: the default rule SPEC["default"](prob), whose time and gradients are charged to the run.
    Returns a JSON-ready record; the recorder (full precision) is under the key "_rec"."""
    setup_s, setup_g = 0.0, 0.0
    if cfg is None:
        prob.grads = 0
        t0 = time.perf_counter()
        cfg = mod.SPEC["default"](prob)
        setup_s, setup_g = time.perf_counter() - t0, prob.grads
    if stop_gap is None:
        ts = allowed_targets(prob, mod.SPEC)
        stop_gap = min(ts) if ts else 0.0
    rec = core.Recorder(prob, budget=budget, stop_gap=stop_gap, stall=stall, setup_seconds=setup_s,
                        setup_grads=setup_g)
    error = None
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mod.run(prob, cfg, seed, rec)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError, OverflowError) as e:
        # an SVD or a factorization fed with non-finite numbers is a divergence; any other error is a bug: raised
        msg = str(e).lower()
        if isinstance(e, ValueError) and not any(w in msg for w in ("nan", "inf", "finite")):
            raise
        error = f"{type(e).__name__}: {e}"
    rec.finish()
    status = rec.status if error is None else "diverged (" + error[:120] + ")"
    pts = [[round(p[0], 5), sig(p[1]), sig(p[2]), sig(p[3]), int(p[4])] for p in rec.points]
    return {"cfg": cfg, "seed": seed, "status": status, "points": pts, "memory_floats": rec.memory,
            "updates": rec.updates, "passes": round(rec.passes(), 5), "seconds": sig(rec.elapsed),
            "matrix_passes": sig(prob.matrix), "setup_seconds": sig(setup_s), "_rec": rec}


def final_gap(run):
    if run["status"].startswith("diverged"):
        return float("inf")
    g = num(run["points"][-1][2])
    return g if np.isfinite(g) else float("inf")


def interpolated_passes(points, target):
    """Passes at which the gap crosses the target, by log-linear interpolation between the two checkpoints around
    the crossing (used only to break ties between configurations with the same checkpoint)."""
    for a, p in zip(points, points[1:]):
        ga, gp = num(a[2]), num(p[2])
        if gp <= target:
            if ga <= target or gp <= 0 or not np.isfinite(ga):
                return p[0]
            w = (np.log(ga) - np.log(target)) / (np.log(ga) - np.log(gp))
            return a[0] + w * (p[0] - a[0])
    return None


def summarize(runs, targets, budget=core.BUDGET):
    """Per target: median [min, max] over the seeds of the passes and of the loop seconds, and the seeds reaching
    it. The median counts a failed seed as infinite (None when fewer than half of the seeds reach the target)."""
    out = {}
    for t in targets:
        ps = [core.passes_to([[q[0], q[1], num(q[2])] for q in r["points"]], t, budget) for r in runs]
        ss = [core.passes_to([[q[0], q[1], num(q[2])] for q in r["points"]], t, budget, col=1) for r in runs]
        hit = sorted(p for p in ps if p is not None)
        hs = sorted(s for s in ss if s is not None)

        def med(v):
            full = sorted(v + [float("inf")] * (len(runs) - len(v)))
            m = float(np.median(full)) if full else float("inf")
            return sig(m, 6) if np.isfinite(m) else None
        out[f"{t:g}"] = {"reached": len(hit), "seeds": len(runs), "passes_median": med(hit),
                         "passes_range": [hit[0], hit[-1]] if hit else None, "seconds_median": med(hs),
                         "seconds_range": [hs[0], hs[-1]] if hs else None, "passes_per_seed": ps}
    return out


# ------------------------------------------------------------------ tuning grids (Section 5)
class Axis:
    """One tuned hyperparameter on its search scale u: kind "log": u = log(value), coarse ratio 4; kind "log1m"
    (values in (0, 1) such as a cooldown factor): u = log(1 - value), coarse ratio 2. An optional "ratio" in the
    SPEC overrides the coarse ratio. `at(e)` is the value e coarse steps away from the declared centre."""

    def __init__(self, name, h, prob):
        self.name, self.kind = name, h.get("kind", "log")
        c = h["center"](prob) if callable(h["center"]) else h["center"]
        self.center = float(c)
        self.ratio = float(h.get("ratio", 4.0 if self.kind == "log" else 2.0))
        if self.kind not in ("log", "log1m"):
            raise ValueError(f"unknown kind {self.kind}")

    def at(self, e, around=None):
        c = self.center if around is None else around
        if self.kind == "log":
            return float(c * self.ratio ** e)
        return float(1.0 - min(0.99, (1.0 - c) * self.ratio ** e))


def coarse_grid(axes):
    """One hyperparameter: ratio-4 scan of 8 values centred on the declared centre (centre * 4^(k - 3.5)).
    Two: 4 x 3 scan (first: centre * ratio^(-1.5, -0.5, 0.5, 1.5); second: centre * ratio^(-1, 0, 1))."""
    if len(axes) == 1:
        return [(e,) for e in np.arange(8) - 3.5]
    return [(e1, e2) for e1 in (-1.5, -0.5, 0.5, 1.5) for e2 in (-1.0, 0.0, 1.0)]


def extension_grid(axes, best):
    """Extension of the box, once, on the side(s) where the best coarse point sits at an edge. One hyperparameter:
    4 more ratio-4 values beyond the edge. Two: 2 more values of the first (x 3) and/or 1 more of the second (x 4)."""
    if len(axes) == 1:
        if abs(best[0]) < 3.5:
            return []
        s = np.sign(best[0])
        return [(s * (4.5 + k),) for k in range(4)]
    out = []
    if abs(best[0]) == 1.5:
        s = np.sign(best[0])
        out += [(s * (2.5 + k), e2) for k in range(2) for e2 in (-1.0, 0.0, 1.0)]
    if abs(best[1]) == 1.0:
        s = np.sign(best[1])
        out += [(e1, s * 2.0) for e1 in (-1.5, -0.5, 0.5, 1.5)]
    return out


def refine_grid(axes, best):
    """Around the best coarse point. One hyperparameter: 16 values on a grid of ratio (coarse ratio)^(1/8)
    (2^(1/4) for ratio 4), offsets (j + 0.5)/8, j = -8..7: no value is run twice and the grid ends just short of the
    neighbours of the best. Two: 4 x 3, offsets (-3/8, -1/8, 1/8, 3/8) and (-1/3, 0, 1/3) coarse steps."""
    if len(axes) == 1:
        return [(best[0] + (j + 0.5) / 8.0,) for j in range(-8, 8)]
    return [(best[0] + o1, best[1] + o2) for o1 in (-0.375, -0.125, 0.125, 0.375) for o2 in (-1 / 3, 0.0, 1 / 3)]


def score(runs, target, budget):
    """Selection key (smaller is better): configurations whose tuning seeds all reach the target, by the median
    passes to it (ties: interpolated crossing); then the others by the median gap at the end."""
    ps = [core.passes_to([[q[0], q[1], num(q[2])] for q in r["points"]], target, budget) for r in runs]
    if all(p is not None for p in ps):
        ip = [interpolated_passes(r["points"], target) for r in runs]
        return (0, float(np.median(ps)), float(np.median(ip)))
    return (1, float(np.median([final_gap(r) for r in runs])), 0.0)


# ------------------------------------------------------------------ workers
def _work(task):
    cfg, seed, kind = task
    prob, mod = G["prob"], G["mod"]
    if kind == "tune":
        r = execute(prob, mod, cfg, seed, stop_gap=selection_target(mod.SPEC), stall=True)
    else:                                         # "report": full budget, stops at the smallest reportable target
        r = execute(prob, mod, cfg, seed)
    r.pop("_rec")
    return r


def run_tasks(pool, tasks):
    if pool is None:
        return [_work(t) for t in tasks]
    return pool.map(_work, tasks, chunksize=1)


def setup_problem(args, need_ref=True):
    prob = core.load_problem(args.dataset, args.lam, args.track, need_ref=need_ref)
    prob.b = getattr(args, "b", 128)
    return prob


# ------------------------------------------------------------------ commands
def cmd_ref(args):
    prob = setup_problem(args, need_ref=False)
    print(f"reference of {prob.name} (track {prob.track}, lam {prob.lam_name} = {prob.lam:.6g}): n = {prob.n}, "
          f"d = {prob.d}, K = {prob.K}, F(0) = {prob.f0:.16g}", flush=True)
    r = core.reference(prob, max_seconds=args.max_seconds, log=lambda s: print(s, flush=True))
    W = r.pop("W")
    f = core.ref_path(prob.name, prob.lam_name, prob.track)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f.with_suffix(".npz"), W=W)
    prob.set_reference(r["fref"], r["cert"])
    out = {"dataset": prob.name, "track": prob.track, "lam_name": prob.lam_name, "lam": prob.lam, "n": prob.n,
           "d": prob.d, "K": prob.K, "f0": prob.f0, "fref": r["fref"], "cert": r["cert"],
           "cert_relative": r["cert"] / (prob.f0 - r["fref"]), "grad_norm": r["grad_norm"],
           "reportable_targets": list(prob.targets), "seconds": round(r["seconds"], 2),
           "lbfgs_iterations": r["lbfgs_iterations"], "lbfgs_seconds": round(r["lbfgs_seconds"], 2),
           "newton_steps": r["newton_steps"], "cg_products": r["cg_products"],
           "iterate": f.with_suffix(".npz").name + " (not versioned)", "node": hostlabel.label(),
           "command": f"python3 adam/bench/run.py ref --dataset {prob.name} --lam {prob.lam_name} "
                      f"--track {prob.track}"}
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(f"F_ref = {r['fref']:.16g}  certificate {r['cert']:.3e} (relative {out['cert_relative']:.3e})  "
          f"|grad| = {r['grad_norm']:.3e}  {r['seconds']:.1f} s  reportable targets {list(prob.targets)}")


def print_points(r):
    print("    passes   seconds        gap  matrix  updates")
    for p in r["points"]:
        print(f"  {p[0]:8.3f} {num(p[1]):9.3f} {num(p[2]):10.4g} {num(p[3]):7.3g} {p[4]:8d}")


def cmd_one(args):
    prob = setup_problem(args)
    mod = load_method(args.method)
    cfg = None if args.cfg == "default" else json.loads(args.cfg)
    stop = args.stop_gap if args.stop_gap is not None else None
    r = execute(prob, mod, cfg, args.seed, budget=args.passes, stop_gap=stop)
    print(f"{args.method} on {prob.name} (track {prob.track}, lam {prob.lam_name} = {prob.lam:.4g}, b = {prob.b}), "
          f"cfg {r['cfg']}, seed {args.seed}: {r['status']}, {r['updates']} updates, {r['passes']} passes, "
          f"{r['seconds']} s, memory {r['memory_floats']} floats")
    print_points(r)
    ts = allowed_targets(prob, mod.SPEC)
    hits = [(t, core.passes_to(r["_rec"].points, t, args.passes)) for t in ts]
    print("  passes to " + ", ".join(f"{t:g}: {'not reached' if p is None else round(p, 3)}" for t, p in hits))


def cmd_tune(args):
    from multiprocessing import Pool
    t_start = time.time()
    prob = setup_problem(args)
    mod = load_method(args.method)
    spec = mod.SPEC
    if spec.get("needs_dense") and prob.sparse:
        sys.exit(f"{args.method} needs a dense dataset; {prob.name} is sparse")
    target = selection_target(spec)
    if target not in prob.targets:
        sys.exit(f"the selection target {target:g} is not reportable on {prob.name}: improve the reference first")
    axes = [Axis(k, h, prob) for k, h in spec.get("hypers", {}).items()]
    G["prob"], G["mod"] = prob, mod
    workers = args.workers or len(os.sched_getaffinity(0))
    pool = Pool(workers) if workers > 1 else None
    budget = core.BUDGET

    def log(s):
        print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

    def to_cfg(pt, around=None):
        return {a.name: a.at(e, None if around is None else around[i]) for i, (a, e) in enumerate(zip(axes, pt))}

    configs = []                                   # every tuning configuration, in the order run

    def run_stage(stage, pts):
        cfgs = [to_cfg(p) for p in pts]
        res = run_tasks(pool, [(c, s, "tune") for c in cfgs for s in TUNE_SEEDS])
        new = []
        for i, (p, c) in enumerate(zip(pts, cfgs)):
            runs = res[i * len(TUNE_SEEDS):(i + 1) * len(TUNE_SEEDS)]
            sc = score(runs, target, budget)
            new.append({"cfg": c, "stage": stage, "point": [float(x) for x in p], "score": [sc[0], sig(sc[1], 6),
                        sig(sc[2], 6)], "_key": sc,
                        "runs": [{"seed": r["seed"], "status": r["status"], "passes": r["passes"],
                                  "final_gap": sig(final_gap(r)),
                                  "passes_to_target": core.passes_to(
                                      [[q[0], q[1], num(q[2])] for q in r["points"]], target, budget)}
                                 for r in runs]})
        configs.extend(new)
        log(f"{stage}: " + "; ".join(
            ",".join(f"{v:.4g}" for v in c["cfg"].values()) + ("->%.4g p" % c["_key"][1] if c["_key"][0] == 0
                                                             else "->gap %.2g" % c["_key"][1]) for c in new))
        return new

    tuned = None
    if axes:
        log(f"tuning {args.method} on {prob.name} ({prob.track}, lam {prob.lam_name}, b = {prob.b}), {workers} "
            f"workers; centres " + ", ".join(f"{a.name} = {a.center:.4g} ({a.kind}, ratio {a.ratio:g})" for a in axes))
        coarse = run_stage("coarse", coarse_grid(axes))
        best = min(coarse, key=lambda c: c["_key"])
        ext_pts = extension_grid(axes, tuple(best["point"]))
        ext = run_stage("extension", ext_pts) if ext_pts else []
        best = min(coarse + ext, key=lambda c: c["_key"])
        run_stage("refine", refine_grid(axes, tuple(best["point"])))
        sel = min(configs, key=lambda c: c["_key"])
        # is the selected value still at the end of everything that was tried on one axis?
        at_edge = {}
        for i, a in enumerate(axes):
            us = [c["point"][i] for c in configs]
            at_edge[a.name] = bool(sel["point"][i] in (min(us), max(us)))
        for c in configs:
            c.pop("_key")
        tuned = {"selection_target": target, "tuning_seeds": list(TUNE_SEEDS), "configurations": len(configs),
                 "extension_configurations": len(ext), "selected": sel["cfg"], "selected_score": sel["score"],
                 "selected_reaches_target": sel["score"][0] == 0, "selected_at_edge_of_tried_values": at_edge,
                 "tuning": configs}
        log(f"selected {sel['cfg']} (score {sel['score']}), {len(configs)} configurations, extension {len(ext)}, "
            f"at edge {at_edge}")
        sel_cfg = sel["cfg"]
    else:
        tuned = {"selection_target": target, "configurations": 0, "extension_configurations": 0, "selected": {},
                 "note": "no tuned hyperparameter: the tuned track is the method as it is"}
        sel_cfg = {}
    ts = allowed_targets(prob, spec)
    runs = run_tasks(pool, [(sel_cfg, s, "report") for s in SEEDS])
    tuned["runs"], tuned["summary"] = runs, summarize(runs, ts)
    log("tuned track: " + "; ".join(f"{t}: {v['passes_median']} passes [{v['reached']}/{v['seeds']}]"
                                    for t, v in tuned["summary"].items()))
    default = None
    if spec.get("default") is not None and spec["default"](prob) is not None:
        runs = run_tasks(pool, [(None, s, "report") for s in SEEDS])
        default = {"cfg": runs[0]["cfg"], "runs": runs, "summary": summarize(runs, ts)}
        log(f"default track {default['cfg']}: " + "; ".join(
            f"{t}: {v['passes_median']} passes [{v['reached']}/{v['seeds']}]" for t, v in default["summary"].items()))
    if pool is not None:
        pool.close()
    out = {"dataset": prob.name, "track": prob.track, "lam_name": prob.lam_name, "lam": prob.lam, "n": prob.n,
           "d": prob.d, "K": prob.K, "b": prob.b, "budget_passes": budget, "f0": prob.f0, "fref": prob.fref,
           "cert": prob.cert, "reportable_targets": list(prob.targets), "targets_of_method": ts,
           "method": args.method, "role": spec.get("role", "published"), "source": spec.get("source"),
           "needs_dense": bool(spec.get("needs_dense")),
           "hypers": {a.name: {"center": a.center, "kind": a.kind, "coarse_ratio": a.ratio} for a in axes},
           "fixed": spec.get("fixed", {}), "reporting_seeds": list(SEEDS),
           "point_columns": ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates"],
           "tuned": tuned, "default": default,
           "note": "loop seconds measured inside a pool of %d workers (indicative; see _timing.json)" % workers,
           "node": hostlabel.label(), "numpy": np.__version__, "wall_seconds": round(time.time() - t_start, 1),
           "command": f"python3 adam/bench/run.py tune --dataset {prob.name} --method {args.method} --lam "
                      f"{prob.lam_name} --track {prob.track} --b {prob.b}"}
    f = out_dir(prob) / out_name(args.method, prob.b)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    log(f"wrote {f.relative_to(core.ROOT)} ({f.stat().st_size // 1000} kB) in {out['wall_seconds']} s")


def stored(prob_dir, b):
    """{method: record} of the result files of one dataset folder for the batch size b."""
    out = {}
    for f in sorted(prob_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        d = json.loads(f.read_text())
        if d.get("b", 128) == b:
            out[d["method"]] = d
    return out


def cmd_time(args):
    prob = setup_problem(args)
    files = stored(out_dir(prob), prob.b)
    if args.method:
        files = {k: v for k, v in files.items() if k in args.method.split(",")}
    out = {"dataset": prob.name, "track": prob.track, "lam_name": prob.lam_name, "b": prob.b, "seed": SEEDS[0],
           "repetitions": 3, "node": hostlabel.label(), "processor": hostlabel.cpu(),
           "note": "one process, one BLAS thread; loop seconds (setup included, objective evaluations excluded)",
           "methods": {}}
    for name, d in files.items():
        mod = load_method(name)
        ts = allowed_targets(prob, mod.SPEC)
        entry = {}
        for trk, cfg in (("tuned", d["tuned"]["selected"]), ("default", None)):
            if trk == "default" and d.get("default") is None:
                continue
            reps = [execute(prob, mod, cfg, SEEDS[0]) for _ in range(3)]
            e = {"cfg": reps[0]["cfg"], "seconds_total": [r["seconds"] for r in reps],
                 "passes_total": reps[0]["passes"],
                 "seconds_per_pass_median": sig(float(np.median([num(r["seconds"]) / r["passes"] for r in reps])))}
            for t in ts:
                s = [core.passes_to(r["_rec"].points, t, core.BUDGET, col=1) for r in reps]
                e[f"seconds_to_{t:g}"] = [sig(x) for x in s]
                e[f"seconds_to_{t:g}_median"] = sig(float(np.median(s))) if all(x is not None for x in s) else None
            entry[trk] = e
            print(f"{name:16s} {trk:7s} " + "  ".join(f"{t:g}: {e[f'seconds_to_{t:g}_median']} s" for t in ts)
                  + f"   ({e['seconds_per_pass_median']} s/pass)", flush=True)
        out["methods"][name] = entry
    f = out_dir(prob) / ("_timing.json" if prob.b == 128 else f"_timing__b{prob.b}.json")
    if f.exists() and args.method:                 # partial rerun: keep the other methods
        old = json.loads(f.read_text())
        old["methods"].update(out["methods"])
        out["methods"] = old["methods"]
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {f.relative_to(core.ROOT)}")


def _cell(s):
    if s is None:
        return "-"
    if s["passes_median"] is None:
        return f"fail ({s['reached']}/{s['seeds']})"
    lo, hi = s["passes_range"]
    return f"{s['passes_median']:.4g} [{lo:.4g}, {hi:.4g}] {s['reached']}/{s['seeds']}"


def cmd_report(args):
    base = core.RES / args.track / args.lam
    dirs = sorted(p for p in base.glob("*") if p.is_dir()) if base.exists() else []
    print(f"Benchmark tables: track {args.track}, lam {args.lam}, b = {args.b}, budget {core.BUDGET} passes. "
          f"Passes to a relative gap: median [min, max] over seeds 10-14, seeds reaching it.")
    print(f"Printed by: python3 adam/bench/run.py report --track {args.track} --lam {args.lam} --b {args.b}\n")
    head = {}                                      # dataset -> {method: (role, median passes, median seconds)}
    for dd in dirs:
        recs = stored(dd, args.b)
        if not recs:
            continue
        tf = dd / ("_timing.json" if args.b == 128 else f"_timing__b{args.b}.json")
        timing = json.loads(tf.read_text())["methods"] if tf.exists() else {}
        any_rec = next(iter(recs.values()))
        targets = [f"{t:g}" for t in any_rec["reportable_targets"]]
        extra = ""
        if dd.name == "mnist":                    # the paper's absolute gap 1e-6, as a relative gap
            extra = f"; absolute gap 1e-6 = relative {1e-6 / (any_rec['f0'] - any_rec['fref']):.3g}"
        print(f"== {dd.name}: n = {any_rec['n']}, d = {any_rec['d']}, K = {any_rec['K']}, lam = {any_rec['lam']:.3g}, "
              f"certificate of F_ref {any_rec['cert']:.2e}{extra}")
        print(f"  {'method':18s} {'track':8s} " + " ".join(f"{'passes to ' + t:>30s}" for t in targets)
              + f" {'s to 1e-06 (pool | timed)':>26s} {'matrix':>7s} {'memory':>9s}  configuration")
        head[dd.name] = {}
        for name, d in recs.items():
            for trk in ("tuned", "default"):
                blk = d.get(trk)
                if not blk:
                    continue
                s = blk["summary"]
                h = s.get("1e-06")
                tm = timing.get(name, {}).get(trk, {}).get("seconds_to_1e-06_median")
                secs = f"{h['seconds_median'] if h and h['seconds_median'] is not None else '-'} | {tm if tm is not None else '-'}"
                mat = max(num(r["matrix_passes"]) for r in blk["runs"])
                mem = max(r["memory_floats"] for r in blk["runs"])
                cfg = blk["selected"] if trk == "tuned" else blk["cfg"]
                note = ""
                if trk == "tuned" and d["tuned"].get("configurations"):
                    note = f"  [{d['tuned']['configurations']} cfgs, ext {d['tuned']['extension_configurations']}" \
                           + (", AT EDGE" if any(d["tuned"]["selected_at_edge_of_tried_values"].values()) else "") + "]"
                print(f"  {name:18s} {trk:8s} " + " ".join(f"{_cell(s.get(t)):>30s}" for t in targets)
                      + f" {secs:>26s} {mat:7.3g} {mem:9d}  "
                      + ", ".join(f"{k}={v:.4g}" for k, v in cfg.items() if isinstance(v, float)) + note)
                if dd.name == "mnist":            # the paper's absolute gap 1e-6
                    rel = 1e-6 / (d["f0"] - d["fref"])
                    print(f"  {'':18s} {'':8s} passes to the absolute gap 1e-6: "
                          f"{_cell(summarize(blk['runs'], [rel])[f'{rel:g}'])}")
                if h is not None:
                    head[dd.name][(name, trk)] = (d.get("role", "published"), h["passes_median"],
                                                  tm if tm is not None else h["seconds_median"])
        print()
    # headline numbers of Section 7: candidates against the best published method (tuned track) of each dataset
    cands = sorted({k for v in head.values() for k, x in v.items() if x[0] == "candidate"})
    if not cands:
        print("No method with SPEC['role'] = 'candidate' is stored: no headline ratio.")
        return
    print("Headline (Section 7): ratio to the best published method, tuned track, target 1e-6; geometric mean over the "
          "datasets where both reach the target.")
    for cand in cands:
        rp, rs, wins, fails, worst = [], [], 0, 0, (0.0, None)
        for ds, v in head.items():
            pub = [x for k, x in v.items() if x[0] == "published" and k[1] == "tuned" and x[1] is not None]
            c = v.get(cand)
            if c is None or not pub:
                continue
            if c[1] is None:
                fails += 1
                continue
            bp = min(x[1] for x in pub)
            rp.append(c[1] / bp)
            wins += c[1] <= bp
            if rp[-1] > worst[0]:
                worst = (rp[-1], ds)
            bs = [x[2] for x in pub if x[2] is not None]
            if bs and c[2] is not None:
                rs.append(num(c[2]) / min(num(x) for x in bs))
        gm = lambda v: float(np.exp(np.mean(np.log(v)))) if v else float("nan")   # noqa: E731
        print(f"  {cand[0]} ({cand[1]}): passes ratio {gm(rp):.3f}, seconds ratio {gm(rs):.3f} over {len(rp)} "
              f"datasets; best on {wins}; worst passes ratio {worst[0]:.3f} ({worst[1]}); fails on {fails}")


# ------------------------------------------------------------------ validation
def check_n3(args):
    """Reproduction of the stored runs of adam/experiments/n3_mnist.py (MNIST, seed 10, 65 passes): SAGA lr = 1.25
    and SAGA-Muon (0.04, 0.85). n3 stores F - F_ref(n3) rounded to 6 significant digits; the harness values are
    converted to the same quantity from the full-precision F at each checkpoint."""
    n3 = json.loads((core.ROOT / "adam" / "results" / "n3_mnist.json").read_text())
    fref_n3 = n3["reference"]["objective"]
    prob = core.load_problem("mnist")
    print(f"MNIST: F_ref of the harness {prob.fref:.17g} (certificate {prob.cert:.2e}); F_ref of n3 {fref_n3:.17g}; "
          f"difference {prob.fref - fref_n3:.3e}")
    for fam, key, meth, cfg in (("SAGA", "SAGA", "saga", {"lr": 1.25}),
                                ("SAGA-Muon", "SAGA-Muon [paper rule]", "saga_muon", {"lr": 0.04, "q": 0.85})):
        blk = n3["confirm"][key]
        assert blk["cfg"] == cfg, (blk["cfg"], cfg)
        ref_pts = next(r for r in blk["runs"] if r["seed"] == 10)["points"]
        mod = load_method(meth)
        for remean in (False, True):
            r = execute(prob, mod, dict(cfg, remean=remean), 10, budget=65, stop_gap=0.0)
            rec = r["_rec"]
            assert len(rec.points) == len(ref_pts), (len(rec.points), len(ref_pts))
            worst, worst_big, same6, floor = 0.0, 0.0, 0, 0.0
            for p, v, q in zip(rec.points, rec.values, ref_pts):
                # same update count, same passes (n3 puts its starting point at "pass 1", the harness at 0)
                assert p[4] == q[0] and (p[4] == 0 or abs(p[0] - q[1]) < 1e-5), (p, q)
                mine = v - fref_n3
                rel = abs(mine - q[3]) / abs(q[3])
                worst = max(worst, rel)
                if q[3] > 1e-9:
                    worst_big = max(worst_big, rel)
                else:
                    floor = max(floor, abs(mine - q[3]))
                same6 += float(f"{mine:.6g}") == q[3]
            print(f"  {fam} {cfg}, seed 10, 65 passes, table mean {'recomputed every pass' if remean else 'incremental (n3 arithmetic)'}: "
                  f"{len(ref_pts)} checkpoints; identical to the 6 stored digits at {same6}; largest relative "
                  f"difference {worst:.2e} (over the checkpoints with gap > 1e-9: {worst_big:.2e}; largest absolute "
                  f"difference below 1e-9: {floor:.2e}); final gap {rec.values[-1] - fref_n3:.6g} vs stored "
                  f"{ref_pts[-1][3]:.6g}; {rec.elapsed:.1f} s", flush=True)


def check_fd(args):
    """Finite differences of the counted primitives on a dense and on a sparse dataset: the gradient assembled from
    residuals/backproject against central differences of the objective, and hess_vec_residuals against central
    differences of that gradient."""
    for name in args.datasets.split(","):
        prob = core.load_problem(name, need_ref=False)
        rng = np.random.default_rng(0)
        W = 0.3 * rng.standard_normal((prob.K, prob.d)) / np.sqrt(prob.d)
        V = rng.standard_normal((prob.K, prob.d)) / np.sqrt(prob.K * prob.d)
        idx_all = np.arange(prob.n)

        def grad(Wx, idx=None):
            if idx is None:
                return prob.full_backproject(prob.full_residuals(Wx)) / prob.n + prob.lam * Wx
            return prob.backproject(prob.residuals(Wx, idx), idx) / len(idx) + prob.lam * Wx
        g = grad(W)
        g2 = grad(W, idx_all)
        _, g3 = prob.value_and_grad(W)
        h = 1e-5
        fd = (prob.objective(W + h * V) - prob.objective(W - h * V)) / (2 * h)
        e_grad = abs(fd - np.vdot(g, V)) / abs(fd)
        idx = rng.choice(prob.n, 257, replace=False)
        before = prob.grads
        Hv = prob.backproject(prob.hess_vec_residuals(W, V, idx), idx) / len(idx) + prob.lam * V
        charged = prob.grads - before
        Hv_R = prob.backproject(prob.hess_vec_residuals(W, V, idx, R=prob.residuals(W, idx)), idx) / len(idx) \
            + prob.lam * V
        fdH = (grad(W + h * V, idx) - grad(W - h * V, idx)) / (2 * h)
        e_hv = np.linalg.norm(Hv - fdH) / np.linalg.norm(fdH)
        HvF = prob.full_backproject(prob.hess_vec_residuals(W, V)) / prob.n + prob.lam * V
        fdF = (grad(W + h * V) - grad(W - h * V)) / (2 * h)
        e_hvf = np.linalg.norm(HvF - fdF) / np.linalg.norm(fdF)
        line = (f"  {name} ({'sparse' if prob.sparse else 'dense'}, n = {prob.n}, d = {prob.d}, K = {prob.K}): "
                f"directional derivative of F vs <grad, V>: relative error {e_grad:.2e}; full vs indexed gradient "
                f"{np.linalg.norm(g - g2) / np.linalg.norm(g):.1e}, vs value_and_grad "
                f"{np.linalg.norm(g - g3) / np.linalg.norm(g):.1e}; Hessian-vector product vs central differences of "
                f"the gradient: {e_hv:.2e} (257 rows, charged {charged}), {e_hvf:.2e} (all rows); with R given: "
                f"{np.linalg.norm(Hv - Hv_R) / np.linalg.norm(Hv):.1e}")
        if not prob.sparse:
            w = rng.random(len(idx))
            Gm = prob.weighted_gram(idx, w)
            Xb = prob._X[idx]
            line += f"; weighted_gram error {np.abs(Gm - np.einsum('i,ij,ik->jk', w, Xb, Xb)).max():.1e}"
            sq = prob.backproject(np.ones((len(idx), prob.K)), idx, squared=True)
            line += f"; squared backproject error {np.abs(sq[0] - (Xb ** 2).sum(axis=0)).max():.1e}"
        v = rng.standard_normal(prob.d)
        gm = prob.gram_matvec(v, idx)
        Xb = prob._X[idx]
        line += f"; gram_matvec error {np.abs(gm - np.asarray(Xb.T @ (Xb @ v)).ravel()).max():.1e}"
        print(line, flush=True)


def cmd_check(args):
    if args.what in ("fd", "all"):
        check_fd(args)
    if args.what in ("n3", "all"):
        check_n3(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, dataset=True):
        if dataset:
            p.add_argument("--dataset", required=True)
        p.add_argument("--lam", default="main", choices=core.LAMS)
        p.add_argument("--track", default="scaled", choices=core.TRACKS)
        p.add_argument("--b", type=int, default=128)

    p = sub.add_parser("ref"); common(p); p.add_argument("--max-seconds", type=float, default=1500.0)
    p = sub.add_parser("one"); common(p)
    p.add_argument("--method", required=True); p.add_argument("--cfg", default="default")
    p.add_argument("--seed", type=int, default=10); p.add_argument("--passes", type=float, default=core.BUDGET)
    p.add_argument("--stop-gap", type=float, default=None)
    p = sub.add_parser("tune"); common(p)
    p.add_argument("--method", required=True); p.add_argument("--workers", type=int, default=0)
    p = sub.add_parser("time"); common(p); p.add_argument("--method", default=None, help="comma-separated subset")
    p = sub.add_parser("report"); common(p, dataset=False)
    p = sub.add_parser("check"); p.add_argument("--what", default="all", choices=("n3", "fd", "all"))
    p.add_argument("--datasets", default="pendigits,rcv1")
    a = ap.parse_args()
    {"ref": cmd_ref, "one": cmd_one, "tune": cmd_tune, "time": cmd_time, "report": cmd_report,
     "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
