"""Pilot of the zoo_precond lineage (tuning seed 0 only; design runs, never reporting seeds).
(1) check: the PLAIN switch setting of _zp_pub against adam.py (iterates identical?).
(2) scan of lr for the published variants and for their table-fed versions on a few datasets.
Writes work/pilot_<tag>.jsonl (one line per run) and prints a summary."""
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import numpy as np  # noqa: E402
import core  # noqa: E402
import run as R  # noqa: E402
import _zp_pub  # noqa: E402
import _zp_pub2  # noqa: E402
import _zp_pub3  # noqa: E402
import _zp_pub4  # noqa: E402

PROBS = {}


def prob_of(ds):
    if ds not in PROBS:
        p = core.load_problem(ds, "main", "scaled")
        p.b = 128
        PROBS[ds] = p
    return PROBS[ds]


class Mod:
    def __init__(self, name, opts):
        self.SPEC = {"name": name, "hypers": {}, "fixed": opts}
        self.opts = opts

    def run(self, prob, cfg, seed, rec):
        eng = {2: _zp_pub2, 3: _zp_pub3, 4: _zp_pub4}.get(self.opts.get("engine"), _zp_pub)
        return eng.run_zp(prob, cfg, seed, rec, self.opts)


def task(a):
    name, opts, ds, cfg, seed = a
    prob = prob_of(ds)
    t0 = time.time()
    r = R.execute(prob, Mod(name, opts), dict(cfg), seed, stop_gap=1e-6, stall=True)
    pts = r["points"]

    def first(tg):
        for p in pts:
            if p[2] <= tg:
                return p[0] + p[3]
        return None
    return {"name": name, "ds": ds, "cfg": cfg, "seed": seed, "status": r["status"][:40], "final_gap": r["final_gap_full"],
            "p3": first(1e-3), "p6": first(1e-6), "passes": r["passes"], "matrix": r["matrix_passes"],
            "sec": round(time.time() - t0, 1), "clip": _zp_pub.LAST.get("clipped_fraction_mean")}


def check_plain():
    import importlib.util
    spec = importlib.util.spec_from_file_location("adam_m", os.path.join(ROOT, "adam/bench/methods/adam.py"))
    am = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(am)
    out = []
    for ds in ("mushrooms", "rcv1"):
        prob = prob_of(ds)
        Ws = []
        for f in (lambda pr, rec: am.run(pr, {"lr": 1e-3}, 10, rec),
                  lambda pr, rec: _zp_pub.run_zp(pr, {"lr": 1e-3}, 10, rec, _zp_pub.PLAIN),
                  lambda pr, rec: _zp_pub.run_zp(pr, {"lr": 1e-3}, 10, rec,
                                                 dict(_zp_pub.PLAIN, algo="adam"))):
            rec = core.Recorder(prob, budget=3, stop_gap=0.0)
            W = f(prob, rec)
            rec.finish()
            Ws.append((W.copy(), prob.grads, rec.updates))
        out.append((ds, float(np.max(np.abs(Ws[0][0] - Ws[1][0]))), float(np.max(np.abs(Ws[0][0] - Ws[2][0]))),
                    Ws[0][1], Ws[1][1], Ws[0][2], Ws[1][2]))
    return out


def main():
    tag = sys.argv[1]
    dsets = sys.argv[2].split(",")
    seeds = [0]
    variants = []
    pub = {
        "adahessian_k1": ({"algo": "adahessian", "beta1": 0.9, "beta2": 0.999, "sched": "inv"}, {"k": 1.0}, 0.15),
        "adahessian_k05": ({"algo": "adahessian", "beta1": 0.9, "beta2": 0.999, "sched": "inv"}, {"k": 0.5}, 0.15),
        "sophia": ({"algo": "sophia", "beta1": 0.96, "beta2": 0.99, "eps": 1e-12, "sched": "inv"}, {"gamma": 0.05}, 1e-3),
        "shampoo": ({"algo": "shampoo", "sched": "const", "root_every": 50}, {"eps": 1e-4}, 1.0),
        "soap": ({"algo": "soap", "beta1": 0.95, "eps": 1e-8, "sched": "inv"}, {"beta2": 0.98}, 1e-3),
    }
    tab = {
        "adahessian_v": ({"algo": "adahessian", "beta1": 0.9, "beta2": 0.999, "est": "visit", "order": "rr",
                          "gauge": True, "sched": "geo"}, {"k": 1.0}, 0.15),
        "sophia_v": ({"algo": "sophia", "beta1": 0.96, "beta2": 0.99, "eps": 1e-12, "est": "visit", "order": "rr",
                      "gauge": True, "sched": "geo"}, {"gamma": 0.05}, 1e-3),
        "shampoo_v": ({"algo": "shampoo", "est": "visit", "order": "rr", "gauge": True, "sched": "geo",
                       "root_every": 50}, {"eps": 1e-4}, 1.0),
        "soap_v": ({"algo": "soap", "beta1": 0.95, "eps": 1e-8, "est": "visit", "order": "rr", "gauge": True,
                    "sched": "geo"}, {"beta2": 0.98}, 1e-3),
    }
    mode = sys.argv[3] if len(sys.argv) > 3 else "both"
    if mode in ("both", "pub"):
        for nm, (opts, extra, c) in pub.items():
            for k in range(-3, 4):
                lr = c * 4.0 ** k
                for ds in dsets:
                    for s in seeds:
                        variants.append((nm, opts, ds, dict(extra, lr=lr), s))
    if mode in ("both", "tab"):
        for nm, (opts, extra, c) in tab.items():
            for qv in (1.0, 0.85):
                for k in range(-3, 4):
                    lr = c * 4.0 ** k
                    for ds in dsets:
                        for s in seeds:
                            variants.append((nm + ("_q85" if qv < 1 else "_c"), opts, ds, dict(extra, lr=lr, q=qv), s))
    ncpu = len(os.sched_getaffinity(0))
    print("check PLAIN vs adam.py (dataset, max|dW| soap-unrotated, max|dW| algo adam, grads, grads, upd, upd):",
          check_plain(), flush=True)
    outp = os.path.join(ROOT, "work", f"pilot_{tag}.jsonl")
    with Pool(ncpu) as pool, open(outp, "w") as f:
        for r in pool.imap_unordered(task, variants):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", len(variants), "runs ->", outp)


if __name__ == "__main__":
    main()
