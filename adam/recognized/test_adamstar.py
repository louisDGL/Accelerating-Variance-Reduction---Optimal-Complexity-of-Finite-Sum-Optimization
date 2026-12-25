"""Tests of adam_star.py on opened problems.   bash adam/tools/calc.sh -t 2 python3 adam/recognized/test_adamstar.py [NAME ...]"""
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adam_star as S  # noqa: E402  (sets the number of threads before numpy)
import numpy as np  # noqa: E402
import core  # noqa: E402


def old(path):
    spec = importlib.util.spec_from_file_location("old_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record(prob, f, budget=3):
    rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
    f(rec)
    return rec.finish()


def test_equal_to_harness(name):
    """exact=True, independent batches, lr_0/(1 + p): the iterates of adam/bench/methods/adam.py, bit for bit."""
    prob = core.load_problem(name)
    mod = old(S.ROOT / "adam/bench/methods/adam.py")
    out = {}
    for lr in (1e-3, 0.1):
        a = record(prob, lambda r: out.update(a=mod.run(prob, {"lr": lr}, 10, r)))
        b = record(prob, lambda r: out.update(b=S.run(prob, S.config(lr, "inv", 1.0), 10, r, exact=True, order="iid")))
        same = np.array_equal(out["a"], out["b"]) and a.values == b.values and [p[0] for p in a.points] == [p[0] for p in b.points]
        c = record(prob, lambda r: out.update(c=S.run(prob, S.config(lr, "inv", 1.0), 10, r, order="iid")))
        rel = np.abs(out["c"] - out["a"]).max() / np.abs(out["a"]).max()
        print(f"{name:10s} lr {lr:g}: bit for bit {same}; fast arithmetic, largest relative difference {rel:.1e}; "
              f"loop seconds {a.elapsed:.3f} (harness) {b.elapsed:.3f} (exact) {c.elapsed:.3f} (fast)", flush=True)
        assert same and rel < 1e-8


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["mushrooms", "shuttle", "codrna"]:
        test_equal_to_harness(nm)
