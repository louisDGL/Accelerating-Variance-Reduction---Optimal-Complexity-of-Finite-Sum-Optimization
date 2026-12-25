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


def test_group(name, lazy=0):
    """A group of configurations run together gives the iterates of the single runs, and `gaps` the gap of core.Problem. Not bit for bit: other BLAS
    calls, one row for two classes. On columns that are zero in all the batches seen so far only the ridge acts, and Adam's normalized steps blow
    rounding errors up to the size of the step (mushrooms, column 0: the two opposite rows of the harness's own Adam differ by 3e-4)."""
    worst, off = 0.0, 0.0
    prob = core.load_problem(name)
    cfgs = [S.config(0.01, "cos", 2), S.config(0.1, "exp", 0.5), S.config(0.003, "sqrt", beta1=0.8, eps=1e-4), S.config(1.0, "lin", 3), S.config(0.03, "const")]
    cfgs = [dict(c, lazy=lazy) for c in cfgs]
    grid, half = [prob.n * g for g in (0.5, 1, 2, 3)], prob.K == 2
    gen, keep, live = S.adam(prob, cfgs, 0, 128, grid, S.AVGS, half), None, np.arange(5)
    single = [list(copy(S.adam(prob, [c], 0, 128, grid, S.AVGS))) for c in cfgs]
    for k in range(4):
        rows, t, W, A = gen.send(keep)
        keep = None
        for o, a in enumerate(A):
            g = S.gaps(prob, a, half)
            for x, i in enumerate(live):
                w, one = a[x::len(live)], single[i][k][o]
                w = np.vstack([-w, w]) if half else w
                f = (prob.objective(one) - prob.fref) / (prob.f0 - prob.fref)
                fw = (prob.objective(w) - prob.fref) / (prob.f0 - prob.fref)
                assert abs(g[x] - fw) <= 1e-11 * max(1.0, abs(f)), (name, i, k, g[x], fw)
                worst, off = max(worst, np.abs(w - one).max() / np.abs(one).max()), max(off, abs(fw / f - 1))
        if k == 1:
            keep = np.array([0, 1, 3])
            live = live[keep]
    print(f"{name:10s} group against single runs: iterates {worst:.1e}, gaps {off:.1e} (largest relative differences)", flush=True)
    assert off < 0.02


def copy(gen):
    for rows, t, W, A in gen:
        yield [a.copy() for a in A]


def test_bound(name):
    """The proof used to stop a run: the lower bound of the later gaps holds along real runs."""
    prob = core.load_problem(name)
    cfgs = [S.config(lr, "exp", 0.3) for lr in (0.003, 0.03, 0.3)]
    half, tight = prob.K == 2, []
    grid = [prob.n * g for g in range(1, 16)]
    for rows, t, W, A in S.adam(prob, cfgs, 0, 128, grid, S.AVGS, half):
        p = int(rows // prob.n)
        G = [S.gaps(prob, a, half, True) for a in A]
        for low, o in tight:
            assert (G[o][0] >= low - 1e-12).all()
        if p >= 5:
            far = S.reach_ahead(cfgs, t, p, float(-(-prob.n // 128)))
            tight += [(g - s * (far + np.abs(a - W).max(axis=1).reshape(-1, 3).max(axis=0)), o) for o, ((g, s), a) in enumerate(zip(G, A))]
    print(f"{name:10s} bound respected; final gaps {G[0][0]}, last bounds {tight[-3][0]}", flush=True)


def test_stops(name, best=10, steps=(0.0173, 0.0409, 0.0965, 0.228, 0.538)):
    """The runs stopped early in stage 1 change nothing: same `best` first candidates for every target that is reached, and both units, as without any stop."""
    import multiprocessing as mp
    prob = core.load_problem(name)
    cfgs = [S.config(lr, k, a, b) for b in (512, prob.n) for k, a in S.SCHEDULES[::3] for lr in steps]
    targets, tops, share = [1e-2, 1e-3, 1e-4], [], []
    spp = {f"{b}:0": s for b, s in ((512, 1.0), (prob.n, 0.5))}
    for size in (best, None):
        S.GG.update(prob=prob, targets=targets, spp=spp, best=mp.Array("d", [S.INF] * (2 * len(targets) * S.BEST)))
        done = []

        class W:
            done = {}

            def add(self, r):
                done.append(r)
        T = S.Tuner(prob, cfgs, targets, spp, lambda jobs: map(S.sweep, jobs), W(), "test")
        old = S.insert
        if size is None:
            S.insert = lambda B, x: None                                         # the list of the best scores stays empty: nobody is out
        t0 = time.time()
        T.run(range(len(cfgs)), S.TUNE, None, size or 1)
        S.insert = old
        share.append(time.time() - t0)
        tops.append({(t, u): [x[:3] + x[4:] for x in T.rank(t, u, 2)[:best] if x[0] < S.INF] for t in range(3) for u in S.UNITS})
    print(f"{name:10s} stops: same first {best} {tops[0] == tops[1]}, numbers that arrive {[len(v) for v in tops[1].values()]}, "
          f"seconds {share[0]:.1f} against {share[1]:.1f} without", flush=True)
    assert tops[0] == tops[1]


def test_lock():
    for bad in ("lib_dna", "dna"):
        try:
            S.get_problem(bad, "main")
        except (RuntimeError, KeyError) as e:
            print(f"{bad}: refused ({str(e)[:80]})")
        else:
            raise AssertionError(bad)


if __name__ == "__main__":
    test_lock()
    for nm in sys.argv[1:] or ["mushrooms", "shuttle", "codrna"]:
        test_equal_to_harness(nm)
        test_group(nm)
        if core.load_problem(nm).sparse:
            test_group(nm, 1)
        test_bound(nm)
        if core.load_problem(nm).n < 20000:
            test_stops(nm)
