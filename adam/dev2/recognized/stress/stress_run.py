#!/usr/bin/env python3
"""Runs of the stress test of ct_adam10 (problems: adam/tools/stress_sets.py). One job = one part k/m of the list of cells
(problem, lam, batch size); every finished task is one line of work/out/PART.jsonl.
  python3 work/stress_run.py K/M PHASE [CAP]        PHASE: 1 = references, ct_adam10 (kappa 1), cooled Adam, SAGA, L-BFGS at b = 128;
                                                    2 = kappa 1/2 and 2 at b = 128; 3 = everything at b = 32, n < 2,000
Tuning on seeds 0 and 1, reported runs on seeds 10 to 15, budget 60 passes, stop at a relative gap of 1e-6, CAP seconds per run.
Adam: 7 values of lr0 x 5 of q, two selections (fewest passes to 1e-3; to 1e-6, else smallest last gap). SAGA: default step 1/(3 L_b)
times 1, 3, 10, 30, same rule. L-BFGS: memories 10 and 30, one run each (no randomness)."""
import argparse, contextlib, io, json, os, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "adam", "bench")); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "adam", "tools"))
import core, run as bench, stress_sets as S

BUDGET, STOP, TUNE, SEEDS = 60, 1e-6, (0, 1), tuple(range(10, 16))
CAP = 150.0
MODS, LASTP = {}, [None, None]


class Rec(core.Recorder):
    """The harness's recorder with a limit on the seconds of one run."""
    def after_update(self, W):
        super().after_update(W)
        if not self.stop and self.elapsed + time.perf_counter() - self._t0 > CAP:
            self.status, self.stop = "time cap", True


def problem(name, lam, b):
    if LASTP[0] != (name, lam):
        LASTP[1] = None
        LASTP[1] = core.load_problem(name, lam, S.SETS[name][1]); LASTP[0] = (name, lam)
    LASTP[1].b = b
    return LASTP[1]


def one(prob, method, cfg, seed):
    mod = MODS.setdefault(method, bench.load_method(method))
    rec, err = Rec(prob, budget=BUDGET, stop_gap=STOP), None
    try:
        with np.errstate(all="ignore"):
            mod.run(prob, cfg, seed, rec)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:200]
    rec.finish()
    p = rec.points
    return {"cfg": cfg, "seed": seed, "status": rec.status if err is None else err, "last": float(p[-1][2]), "best": float(min(q[2] for q in p)), "passes": rec.passes(),
            "seconds": rec.elapsed, "matrix": prob.matrix, "updates": rec.updates,
            "to": {t: next(([q[0], q[1], q[3]] for q in p if q[2] <= float(t)), None) for t in ("1e-2", "1e-3", "1e-4", "1e-6")},
            "points": [[round(q[0], 3), float("%.3g" % q[2])] for q in p]}


def pick(runs, t):
    """configuration with the fewest passes (median of the tuning seeds) to the target t, else the smallest last gap"""
    by = {}
    for r in runs:
        by.setdefault(json.dumps(r["cfg"], sort_keys=True), []).append(r)
    def key(rs):
        q = [r["to"][t][0] if r["to"][t] else np.inf for r in rs]
        g = [r["last"] if np.isfinite(r["last"]) else np.inf for r in rs]
        return (float(np.max(q)), float(np.exp(np.mean(np.log(np.maximum(g, 1e-300))))))
    return json.loads(min(by, key=lambda c: key(by[c])))


def small(r):
    return {k: v for k, v in r.items() if k != "points"}


def task(a):
    name, lam, b, what, arg = a
    t0 = time.time()
    out = {"problem": name, "lam": lam, "b": b, "what": what, "arg": arg}
    try:
        if what == "ref":
            f = core.ref_path(name, lam, S.SETS[name][1])
            if not f.exists():
                with contextlib.redirect_stdout(io.StringIO()):
                    bench.cmd_ref(argparse.Namespace(dataset=name, lam=lam, track=S.SETS[name][1], b=128, max_seconds=240.0))
            r = json.loads(f.read_text()); out.update({k: r[k] for k in ("n", "d", "K", "f0", "fref", "cert_relative", "reportable_targets", "seconds")})
        else:
            prob = problem(name, lam, b)
            if what == "ct":
                out["run"] = one(prob, "ct_adam10", {"kappa": arg[0]}, arg[1])
            elif what == "lbfgs":
                out["runs"] = [one(prob, "lbfgs", {"m": m}, 0) for m in (10, 30)]
            else:
                if what == "adam":
                    m, grid = "adam_cool", [{"lr": l, "q": q} for l in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0) for q in (0.6, 0.75, 0.85, 0.93, 0.97)]
                else:
                    m, base = "saga", bench.load_method("saga").default(prob)["lr"]
                    grid = [{"lr": base * f} for f in (1.0, 3.0, 10.0, 30.0)]; out["base"] = base
                tr = [one(prob, m, c, s) for c in grid for s in TUNE]
                out["tuning"] = [small(r) for r in tr]
                for t in ("1e-3", "1e-6"):
                    c = pick(tr, t); out["cfg" + t] = c; out["runs" + t] = [one(prob, m, c, s) for s in SEEDS]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    out["wall"] = round(time.time() - t0, 1)
    return out


def main():
    global CAP
    k, m = map(int, sys.argv[1].split("/")); phase = int(sys.argv[2]); CAP = float(sys.argv[3]) if len(sys.argv) > 3 else CAP

    heavy = ("st_mc_k26", "st_mc_k46", "st_mc_k20", "st_mc_wide", "st_mnist3k", "st_counts", "st_mc2000x500", "st_digits", "st_mc_rep", "st_sens1k", "st_seisbin", "st_oh_5k")
    small_n = ("st_mc500x20", "st_mc500x100", "st_mc1000k5", "st_mc_wide", "st_oh_1k", "st_logn1k", "st_sep5", "st_tiny", "st_digits", "st_codrna1k", "st_sens1k", "st_w8a1k")
    names = [s for s in S.SETS if s not in heavy] + list(heavy)
    if len(sys.argv) > 4:
        names = sys.argv[4].split(",")
    if phase == 3:
        names = [s for s in names if s in small_n]
    cells = [(s, l) for s in names for l in core.LAMS][k::m]
    b = 32 if phase == 3 else 128
    pool = mp.get_context("fork").Pool(len(os.sched_getaffinity(0)), maxtasksperchild=40)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    f = open(os.path.join(HERE, "out", f"p{phase}_{k}of{m}.jsonl"), "a")
    def go(tasks):
        for r in pool.imap_unordered(task, tasks):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["problem"], r["lam"], r["b"], r["what"], r["arg"], r["wall"], r.get("error", ""), flush=True)
    go([(s, l, b, "ref", None) for s, l in cells])
    kap = {1: (1.0,), 2: (0.5, 2.0), 3: (1.0, 0.5, 2.0)}[phase]
    T = []
    for s, l in cells:
        T += [(s, l, b, "ct", (q, sd)) for q in kap for sd in SEEDS]
        if phase != 2:
            T += [(s, l, b, w, None) for w in ("adam", "saga") + (("lbfgs",) if phase == 1 else ())]
    go(T)


if __name__ == "__main__":
    main()
