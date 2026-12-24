"""Does the documented switch setting of each second-round engine give plain minibatch Adam? (protocol A5.1 (a))

Auditor of the second round, 23 Dec 2026. Run from the root of a private copy of the harness that holds the
engines, through the cluster helper:
  python3 adam/tools/cluster.py run -c 4 -t 9 -n auditor-q -- python3 <this file> [--dataset mushrooms]
          [--passes 3] [--seed 10] [--lr 0.001] [--engines _curv,_tad,_amat,_tas,_mf_engine.run_curv,_mf_engine.run_tas]

For each engine the run of adam/bench/methods/adam.py and the run of the engine with its plain-Adam setting are
made with the same seed and the same lr for `passes` passes (no early stop), and compared: the final iterates
(largest absolute difference, and whether they are equal to the last bit), the number of updates, the charged
gradients and the gaps recorded at the checkpoints.
"""
import argparse
import importlib
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench", "methods"))

import numpy as np  # noqa: E402

import core  # noqa: E402

# label -> (module, function name, name of the constant that holds the plain-Adam setting; None: the DEFAULTS)
ENGINES = {
    "_curv": ("_curv", "run_curv", "ADAM"),
    "_tad": ("_tad", "run_tad", "ADAM"),
    "_amat": ("_amat", "run_amat", None),
    "_tas": ("_tas", "run_tas", "PLAIN"),
    "_mf_engine.run_curv": ("_mf_engine", "run_curv", "ADAM"),
    "_mf_engine.run_tas": ("_mf_engine", "run_tas", "PLAIN"),
    "_cc_curv": ("_cc_curv", "run_curv", "ADAM"),
    "_mf_engine2.run_curv": ("_mf_engine2", "run_curv", "ADAM"),
    "_mf_engine2.run_tas": ("_mf_engine2", "run_tas", "PLAIN"),
    "_mf_engine3.run_curv": ("_mf_engine3", "run_curv", "ADAM"),
    "_mf_engine3.run_tas": ("_mf_engine3", "run_tas", "PLAIN"),
    "_zm_mf.run_curv": ("_zm_mf", "run_curv", "ADAM"),
    "_zm_mf.run_tas": ("_zm_mf", "run_tas", "PLAIN"),
    "_ms_one": ("_ms_one", "run_one", "ADAM"),
    "_ms_one_v2": ("_ms_one_v2", "run_one", "ADAM"),
    "_smp_tas": ("_smp_tas", "run_tas", "PLAIN"),
    "_cc_curv_v3": ("_cc_curv_v3", "run_curv", "ADAM"),
    "_acc_curv": ("_acc_curv", "run_curv", "ADAM"),
    "_pol_curv": ("_pol_curv", "run_curv", "ADAM"),
    "_mf_engine4.run_curv": ("_mf_engine4", "run_curv", "ADAM"),
    "_mf_engine4.run_tas": ("_mf_engine4", "run_tas", "PLAIN"),
    "_pol_mf3.run_curv": ("_pol_mf3", "run_curv", "ADAM"),
    "_pol_mf3.run_tas": ("_pol_mf3", "run_tas", "PLAIN"),
    "_acc_ms_gate": ("_acc_ms_gate", "run_one", "ADAM"),
    "_zm_mf3.run_curv": ("_zm_mf3", "run_curv", "ADAM"),
    "_zm_mf3.run_tas": ("_zm_mf3", "run_tas", "PLAIN"),
    "_zm_m3x.run_curv": ("_zm_m3x", "run_curv", "ADAM"),
    "_zm_m3x.run_tas": ("_zm_m3x", "run_tas", "PLAIN"),
    "_mf_engine6.run_curv": ("_mf_engine6", "run_curv", "ADAM"),
    "_mf_engine6.run_tas": ("_mf_engine6", "run_tas", "PLAIN"),
    "_ac_curv2": ("_ac_curv2", "run_curv", "ADAM"),
    "_am_fis4": ("_am_fis4", "run_amat", None),
    "_sd_gate3": ("_sd_gate3", "run_one", "ADAM"),
    "_sd_gate3.diag": ("_sd_gate3", "run_diag", "DIAG_PLAIN_ADAM"),
    "_sn_gate": ("_sn_gate", "run_one", "ADAM"),
    "_msi_two": ("_msi_two", "run_msi", "PLAIN_ADAM"),
}


def go(fn, prob, cfg, seed, passes):
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        W = fn(prob, cfg, seed, rec)
    rec.finish()
    return np.array(W, copy=True), rec, float(prob.grads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mushrooms")
    ap.add_argument("--passes", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--engines", default="_curv,_tad,_amat,_tas")
    args = ap.parse_args()
    prob = core.load_problem(args.dataset, "main", "scaled")
    prob.b = 128
    adam = importlib.import_module("adam")
    cfg = {"lr": args.lr}
    W0, rec0, g0 = go(adam.run, prob, cfg, args.seed, args.passes)
    print(f"adam.py on {args.dataset}, lr {args.lr}, seed {args.seed}, {args.passes} passes: {rec0.updates} updates, "
          f"{g0 / prob.n:.5f} passes, last gap {rec0.points[-1][2]!r}, |W| max {np.abs(W0).max():.6g}")
    for name in args.engines.split(","):
        module, fname, const = ENGINES[name]
        try:
            eng = importlib.import_module(module)
        except Exception as e:                                   # an engine that is not in this copy
            print(f"{name}: not importable here ({type(e).__name__}: {e})")
            continue
        opts = {} if const is None else dict(getattr(eng, const))
        fn = getattr(eng, fname)
        W1, rec1, g1 = go(lambda p, c, s, r: fn(p, c, s, r, opts), prob, dict(cfg), args.seed, args.passes)
        diff = float(np.abs(W1 - W0).max())
        gaps0 = [p[2] for p in rec0.points]
        gaps1 = [p[2] for p in rec1.points]
        same_gaps = len(gaps0) == len(gaps1) and all(a == b for a, b in zip(gaps0, gaps1))
        print(f"{name}.{fname} with {'DEFAULTS' if const is None else const}: {rec1.updates} updates, "
              f"{g1 / prob.n:.5f} passes; max |W - W_adam| = {diff:.3e} "
              f"({'equal to the last bit' if np.array_equal(W0, W1) else 'not bit-equal'}); "
              f"recorded gaps {'identical' if same_gaps else 'differ'}; matrix passes {prob.matrix}")


if __name__ == "__main__":
    main()
