"""Tests of adam_star.py on opened problems (8 cores, about four minutes).   python3 adam/recognized/test_adamstar.py [NAME ...]"""
import importlib.util
import json
import sys
import tempfile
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


def tuner(prob, cfgs, targets, engine, spp):
    """A Tuner without work file, and its pool."""
    import multiprocessing as mp
    import os
    S.ENGINE = engine
    S.GG.update(prob=prob, targets=targets, spp=spp, best=mp.Array("d", [S.INF] * (2 * len(targets) * S.BEST)))
    pool = mp.get_context("fork").Pool(min(8, len(os.sched_getaffinity(0))))

    class W:
        done = {}

        def add(self, r):
            pass
    return S.Tuner(prob, cfgs, targets, spp, lambda jobs: pool.imap_unordered(S.sweep_compiled if engine == "compiled" else S.sweep, jobs), W(), "test"), pool


def test_loops(name):
    """The numpy loop and the compiled one: same iterates for averages of every length and growing batches (permutations of numpy; 5 passes).
    eps = 1e-4 with the step 0.1: on w8a, coordinates whose gradient is pure rounding error move by a full step when eps = 1e-8, and two codes that add in another order
    then differ by about 1e-3 in the gap, whatever the schedule; with eps = 1e-4 they agree to 1e-13."""
    prob, worst = S.get_problem(name, "main"), 0.0
    for c in (S.config(0.02, "exp", 0.8, b=16), S.config(0.05, "cos", 5, b=64, warm=1.0, grow=1.0), S.config(0.05, "lin", 4, b=128, tau=0.5, grow=2.0), S.config(0.02, "sqrt", b=64, grow=1.5), S.config(0.1, "inv", 0.7, b=32, eps=1e-4),
              S.config(0.05, "const", b=prob.n, tau=4.0, beta1=0.0, beta2=0.0, eps=0.01), S.config(0.01, "exp", 0.9, b=32, beta1=0.5, beta2=0.7, eps=1e-4, grow=1.0)):
        grid = [0.5, 1, 2, 3.5, 5]
        r = S.cadam.run_full(prob, dict(c, avg="ema1"), 3, None, (), grid=grid, perm="numpy")["points"]
        for (rows, t, W, A), p in zip(S.adam(prob, [c], 3, c["b"], [prob.n * g for g in grid], S.AVGS), r):
            if c["sched"] in ("cos", "lin") and rows > c["a"] * prob.n:           # the compiled run ends at its horizon
                break
            g = [S.gaps(prob, a, False)[0] for a in A]
            assert abs(rows / prob.n - p[0]) < 1e-12 and t == p[4], (name, c, rows / prob.n, p)
            worst = max(worst, abs(g[0] / p[2] - 1), abs(g[1] / p[3] - 1) if prob.n / c["b"] < 1.5 * S.SAMPLES and not c["grow"] else 0.0)
            assert worst < 1e-5, (name, c, p, g)
        if prob.sparse:                                                          # columns brought up to date when needed: same iterates
            for avg in S.AVGS[1:]:
                u, v = (S.cadam.run_full(prob, dict(c, avg=avg), 3, None, (), grid=grid, wait=w)["points"] for w in (0, 1))
                assert max(abs(x[j] / y[j] - 1) for x, y in zip(u, v) for j in (2, 3)) < 1e-5, (name, c)
    print(f"{name:14s} numpy and compiled loops: largest relative difference of a gap {worst:.1e}", flush=True)


def test_engines(name, best=20):
    """Stage 1 of the published design (grid, 75 draws, seeds 0 and 1) with both engines on the same permutations, no run shortened: scores of the first `best`."""
    prob = S.get_problem(name, "main")
    cfgs, targets, out, spent = S.grid_configs(prob) + S.random_configs(prob), [1e-2, 1e-3], [], []
    spp = S.seconds_per_pass(prob, cfgs)
    spp = {k: {"float64": v["float64"]} for k, v in spp.items()}
    S.PERM = "numpy"
    for engine in ("numpy", "compiled"):
        insert = S.insert
        if engine == "numpy":
            S.insert = lambda B, x: None                                         # the list of the best scores stays empty: nobody is out
        T, pool = tuner(prob, cfgs, targets, engine, spp)
        t0 = time.time()
        T.run(range(len(cfgs)), S.TUNE, None, 0 if engine == "compiled" else S.BEST, dtype="float64")
        S.insert = insert
        spent.append(time.time() - t0)
        pool.terminate()
        out.append({(t, a): {x[4]: x[0] for x in T.rank(t, "passes", 2) if x[5] == a} for t in range(2) for a in range(2)})
    S.PERM, S.ENGINE = "c", "compiled"
    for t in range(2):
        for a in range(2):
            u, v = out[0][(t, a)], out[1][(t, a)]
            first = sorted(u, key=lambda i: (u[i], i))[:best]
            first = [i for i in first if u[i] < S.INF]
            same, all_same = sum(u[i] == v[i] for i in first), sum(u[i] == v[i] for i in u)
            print(f"{name:14s} gap {targets[t]:g} {('last iterate', 'average')[a]:12s}: {same} of the first {len(first)} scores are equal; best {min(u.values())} (numpy) {min(v.values())} (compiled); "
                  f"largest ratio {max([max(u[i] / v[i], v[i] / u[i]) for i in first] or [1]):.3f}; equal scores (or both missing) on all: {all_same} of {len(u)}", flush=True)
            assert not first or a or same >= 0.95 * len(first)
    print(f"{name:14s} seconds on the pool: numpy {spent[0]:.1f}, compiled {spent[1]:.1f}", flush=True)


def test_stops(name, best=20):
    """Runs shortened in stage 1 change nothing: same `best` first scores for every gap and both units as without any stop."""
    prob = S.get_problem(name, "main")
    cfgs, targets, tops, spent = S.grid_configs(prob) + S.random_configs(prob), [1e-2, 1e-3, 1e-4], [], []
    spp = S.seconds_per_pass(prob, cfgs)
    for size in (best, 0):
        T, pool = tuner(prob, cfgs, targets, "compiled", spp)
        t0 = time.time()
        T.run(range(len(cfgs)), S.TUNE, None, size, dtype="float32")
        spent.append(time.time() - t0)
        pool.terminate()
        tops.append({(t, u): [x[0] for x in T.rank(t, u, 2)[:best] if x[0] < S.INF] for t in range(3) for u in S.UNITS})
    print(f"{name:14s} stops: same first {best} scores {tops[0] == tops[1]}, numbers that arrive {[len(v) for v in tops[1].values()]}, seconds {spent[0]:.1f} against {spent[1]:.1f} without", flush=True)
    assert tops[0] == tops[1]


def test_sources(name):
    """The gaps relative to the optimal value (suite F) get their own choices, and the one configuration for all the tasks runs (needs adam_one.json)."""
    prob = S.get_problem(name, "main")
    prob.suite = "bopt"
    want = {x * prob.fref / (prob.f0 - prob.fref) for x in S.OF_OPTIMUM["bopt"]}
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.jsonl"
        for method in ("adam_star", "adam_one"):
            S.cell(prob, "main", method, out, 8, None)
        got = [json.loads(x) for x in out.read_text().splitlines()]
    for method in ("adam_star", "adam_one"):
        have = {r["choice"]["target"] for r in got if r["method"] == method}
        assert all(any(abs(x / t - 1) < 1e-9 for x in have) or core.CERT_FACTOR * prob.cert > t * (prob.f0 - prob.fref) for t in want), (method, want, have)
        print(f"{name:14s} {method}: choices for the gaps {sorted(have, reverse=True)}", flush=True)


def test_budget(name):
    """The passes allowed by the suite: 200 for PROMISE, 100 again for the next problem."""
    prob = S.get_problem(name, "main")
    ends = {}
    for suite in ("promise", "sub"):
        prob.suite = suite
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.jsonl"
            for method in ("adam_star", "adam_default"):
                S.cell(prob, "main", method, out, 8, None)
            got = [json.loads(x) for x in out.read_text().splitlines()]
        assert all(r["budget_passes"] == S.BUDGETS.get(suite, 100) for r in got), suite
        ends[suite] = {r["method"]: max(p[-1][0] for p in (x["points"] for x in r["runs"])) for r in got if r["choice"] is None or r["choice"]["target"] == 1e-9}
    print(f"{name:14s} largest numbers of passes: {ends}", flush=True)
    assert 199 < ends["promise"]["adam_default"] < 202 and 99 < ends["sub"]["adam_default"] < 102 and ends["sub"]["adam_star"] < 102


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
    for nm in sys.argv[1:] or ["mushrooms", "shuttle", "codrna"]:                # `engines` alone: only the last test
        if nm == "engines":
            break
        test_equal_to_harness(nm)
        test_group(nm)
        if core.load_problem(nm).sparse:
            test_group(nm, 1)
        test_bound(nm)
    for nm in ("cc18_32@1000", "cc18_7592@2000", "digits@500", "w8a@2000") if sys.argv[1:] != ["engines"] else ():
        test_loops(nm)
        test_stops(nm)
    if sys.argv[1:] != ["engines"]:
        test_sources("cc18_32@1000")
        test_budget("cc18_14952@500")
    for nm in ("cc18_32@1000", "cc18_7592@2000", "digits@500"):
        test_engines(nm)
    print("all tests passed")
