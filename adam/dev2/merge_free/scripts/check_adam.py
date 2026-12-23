"""Rule A5.1 (a): the engine _mf_engine.py with the documented switches of plain minibatch Adam against
adam/bench/methods/adam.py. Usage: python3 work/check_adam.py <dataset> <lr0> <passes> [engine module name].
Compares, for seeds 0 and 10: the number of updates, the final iterates (largest entrywise difference) and the
recorded gaps, for (1) run_tas with the options PLAIN and (2) run_curv with the options ADAM."""
import importlib
import sys

import numpy as np

sys.path.insert(0, "adam/bench")
sys.path.insert(0, "adam/bench/methods")
import core  # noqa: E402
import run as R  # noqa: E402

ds, lr0, passes = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
eng = importlib.import_module(sys.argv[4] if len(sys.argv) > 4 else "_mf_engine")
prob = core.load_problem(ds, "main", "scaled")
prob.b = 128
adam = R.load_method("adam")
KEEP = {}


def go(fn, seed):
    prob.grads, prob.matrix = 0, 0.0
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    orig = rec.after_update

    def spy(W):
        KEEP["W"] = W
        return orig(W)
    rec.after_update = spy
    fn(prob, {"lr": lr0}, seed, rec)
    rec.finish()
    return KEEP["W"].copy(), rec.updates, np.array([p[2] for p in rec.points])


for seed in (0, 10):
    Wa, ua, ga = go(adam.run, seed)
    for name, fn in (("run_tas(PLAIN)", lambda p, c, s, r: eng.run_tas(p, c, s, r, dict(eng.PLAIN))),
                     ("run_curv(ADAM)", lambda p, c, s, r: eng.run_curv(p, c, s, r, dict(eng.ADAM)))):
        Wb, ub, gb = go(fn, seed)
        k = min(len(ga), len(gb))
        print(f"{ds} seed {seed} {name}: updates {ua} / {ub}, checkpoints {len(ga)} / {len(gb)}, "
              f"max |W - W_adam| = {np.abs(Wa - Wb).max():.3g} (max |W_adam| = {np.abs(Wa).max():.3g}), "
              f"max gap difference = {np.abs(ga[:k] - gb[:k]).max():.3g}")
