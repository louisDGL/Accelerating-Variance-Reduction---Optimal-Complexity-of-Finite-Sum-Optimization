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
    cfgs = [S.config(0.01, "cos", 2, nest=1), S.config(0.1, "exp", 0.5), S.config(0.003, "sqrt", beta1=0.8, eps=1e-4, nest=1), S.config(1.0, "lin", 3), S.config(0.03, "const")]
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

        def flush(self):
            pass
    return S.Tuner(prob, cfgs, targets, spp, lambda jobs: pool.imap_unordered(S.sweep_compiled if engine == "compiled" else S.sweep, jobs), W(), "test"), pool


def test_loops(name):
    """The numpy loop and the compiled one: same iterates for averages of every length and growing batches (permutations of numpy; 5 passes).
    eps = 1e-4 with the step 0.1: on w8a, coordinates whose gradient is pure rounding error move by a full step when eps = 1e-8, and two codes that add in another order
    then differ by about 1e-3 in the gap, whatever the schedule; with eps = 1e-4 they agree to 1e-13."""
    prob, worst = S.get_problem(name, "main"), 0.0
    for c in (S.config(0.02, "exp", 0.8, b=16), S.config(0.05, "cos", 5, b=64, warm=1.0, grow=1.0), S.config(0.05, "lin", 4, b=128, tau=0.5, grow=2.0), S.config(0.02, "sqrt", b=64, grow=1.5), S.config(0.1, "inv", 0.7, b=32, eps=1e-4),
              S.config(0.05, "const", b=prob.n, tau=4.0, beta1=0.0, beta2=0.0, eps=0.01), S.config(0.01, "exp", 0.9, b=32, beta1=0.5, beta2=0.7, eps=1e-4, grow=1.0),
              S.config(0.02, "exp", 0.8, b=16, nest=1), S.config(0.05, "cos", 5, b=64, warm=1.0, grow=1.0, nest=1, beta1=0.98), S.config(0.05, "inv", 2.0, b=8, nest=1, beta1=0.5, beta2=0.7, eps=1e-4)):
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


def test_longer(name):
    """Longer runs for the seconds, with invented seconds per pass: no configuration gets more than LONG_TIMES times the seconds of our method, or 100 passes when these take longer; some
    get more than 100 passes; the reads keep 100."""
    prob = S.get_problem(name, "main")
    spp = {f"{b}:0": {"float64": [2e-5 * (1 + 16 / b), 0.0], "float32": [1e-5 * (1 + 16 / b), 1e-5]} for b in (1, 4, 16, 64, 256, prob.n)}
    ours, most = 60 * spp[f"{prob.n}:0"]["float32"][0], []
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "sub" / "x.jsonl"
        out.parent.mkdir()
        S.spp_file(d, "sub").write_text(json.dumps({"problem": prob.name, "lam_name": "main", "spp": spp, "alone": True}) + "\n")
        S.cell(prob, "main", "adam_star", out, 8, ours)
        for r in map(json.loads, out.read_text().splitlines()):
            limit = max(100.0, np.ceil(S.to_passes(S.pace(spp, r["cfg"], prob.n), S.LONG_TIMES * ours)))
            most.append((max(x["points"][-1][0] for x in r["runs"]), limit, r["budget_passes"], r["choice"]["unit"], r["summary"]["passes"]))
    print(f"{name:14s} longer runs: passes made, allowed, budget of the cell, unit, median {most}", flush=True)
    assert all(a <= b * (1 + 1e-9) and (u != "passes" or m is None or m <= 100) for a, b, _, u, m in most) and max(c for _, _, c, _, _ in most) > 200


def test_menu(name):
    """The 75 published draws, the same since version 2 (hash of their list), and the wide draws of version 4, with warm-ups and growing batches; every neighbour round tries the other form and
    other warm-ups, inside the menu; the numbers of the multiplications of a pass."""
    import zlib
    prob = S.get_problem(name, "main")
    old_keys = [k for k in S.config(1, "const") if k not in ("nest", "metric")]
    crc = lambda L: zlib.crc32(json.dumps([{k: c[k] for k in old_keys} for c in L]).encode())  # noqa: E731
    draws, wide, grid = S.random_configs(prob), S.wide_configs(prob, 3000), S.grid_configs(prob)
    for c in S.full_configs(prob, 20):                                            # all the rows in a batch: every seed gives the same run
        a, b = ([p[2:4] for p in S.cadam.run_full(prob, dict(c, avg="ema1"), s, None, [], grid=[1, 5, 20], dtype="float32")["points"]] for s in (0, 25))
        assert np.array_equal(a, b, equal_nan=True) and c["b"] == prob.n
    print(f"{name:14s} {len(grid)} configurations of the grid, {sum(c['nest'] for c in grid)} in the Nesterov form; wide draws: {np.mean([c['nest'] for c in wide]):.3f}; "
          f"lists: {crc(draws):08x} {crc(wide):08x}", flush=True)
    assert name not in LISTS or (crc(draws), crc(wide)) == LISTS[name], "the lists of random draws have changed"
    assert not any(c["nest"] or c["metric"] for c in draws) and abs(np.mean([c["nest"] for c in wide if c["beta1"]]) - 0.5) < 0.05
    assert {c["b"] for c in grid if c["nest"]} == {8, 32, 128} & set(S.batches_of(prob)) and not any(c["nest"] for c in wide if not c["beta1"])
    for c in draws[:20] + wide[:200]:
        v = S.neighbours(c, prob.n)
        assert sum(dict(x, nest=0) == dict(c, nest=0) and x["nest"] != c["nest"] for x in v) == int(c["beta1"] > 0) and not any(x["nest"] and not x["beta1"] for x in v)
        assert len({x["warm"] for x in v}) >= 3 and all(0 <= x["beta1"] < 1 and 0 <= x["beta2"] < 1 and x["b"] >= 1 for x in v + S.shaken(c, prob.n, np.random.default_rng(1), 5))


LISTS = {"cc18_32@1000": (0xb6c5c1f1, 0x48d55976), "cc18_7592@2000": (0xf09fb9da, 0x5016a7f8), "digits@500": (0xc34f03ad, 0x2f392723), "w8a@2000": (0x9aa11d47, 0x1604dd82)}      # published draws (since version 2), wide draws (version 4)


def test_metric(name):
    """The arm adam_metric: the whole of a cell; every configuration in the metric, the seconds of the change of variables said; same tuning as adam_star (same number of first configurations)."""
    prob, got = S.get_problem(name, "main"), {}
    with tempfile.TemporaryDirectory() as d:
        for method in S.TUNED:
            out = Path(d) / f"{method}.jsonl"
            S.cell(prob, "main", method, out, 8, None)
            got[method] = [json.loads(x) for x in out.read_text().splitlines()]
        files = sorted(p.name for p in Path(d).iterdir())
    a, b = got["adam_star"], got["adam_metric"]
    assert [x["choice"] for x in a] == [x["choice"] for x in b] and all(x["cfg"]["metric"] == 1 and x["metric_seconds"] > 0 and x["method"] == "adam_metric" for x in b)
    assert not any(x["cfg"]["metric"] or "metric_seconds" in x for x in a) and "adam_metric_random.tuning.gz" not in files
    print(f"{name:14s} median passes, adam_star / adam_metric:", "; ".join(f"{x['choice']['target']:g} {x['choice']['unit']} {x['summary']['passes']} / {y['summary']['passes']}" for x, y in zip(a, b)), flush=True)


def test_held(name):
    """The figures on the held-out rows, with the training rows in their place: loss = F without its ridge; one triple per checkpoint of the seeds 10 to 12, cut with the run."""
    prob = S.get_problem(name, "main")
    prob.X_test, prob.y_test = prob._X, prob._y
    for c in (S.config(0.02, "exp", 0.9, b=32), S.config(0.02, "cos", 10, b=64, avg="ema1", nest=1)):
        S.GG.update(prob=prob)
        a = S.single((c, 10, 1e-4, 20, True))
        r = S.cadam.run_full(prob, c, 10, None, [1e-4], grid=S.fine_grid(20), trace=True)
        for p, h, W in zip(a["points"], a["held"], r["trace"]):
            assert p[0] == h[0] and abs(prob.objective(W) - 0.5 * prob.lam * (W * W).sum() - h[1]) < 1e-4 * h[1] and abs(((prob._X @ W.T).argmax(axis=1) != prob._y).mean() - h[2]) < 1e-5
        short = S.cut(a, 0.1)
        assert len(a["held"]) == len(a["points"]) and len(short["held"]) == len(short["points"]) < len(a["points"]) and "held" not in S.single((c, 13, 1e-4, 20, False))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "x.jsonl"
        S.cell(prob, "main", "adam_default", out, 8, None)
        r = json.loads(out.read_text())["runs"]
    assert [x["seed"] for x in r if "held" in x] == [10, 11, 12]
    print(f"{name:14s} held-out figures: right on {len(a['held'])} checkpoints", flush=True)


def test_confirm():
    """`Tuner.confirm` on invented scores: it goes down the ranking by fives as long as the next candidate looks better on seven seeds than the best confirmed one, at most four times,
    sixteen times while none is confirmed; the winner is the best confirmed one, whatever the unit it was run for; a gap that nobody reaches is left alone."""
    rng = np.random.default_rng(0)

    class T:
        effort = {"confirm": 4}

        def again(self, aims, limits, seeds, rec):
            assert seeds == S.CHECK and not set(aims) & set(rec) and all(0 in a for a in aims.values()) and not any(2 in a for a in aims.values())
            rec.update(aims)
            self.rounds += 1

        def rank(self, t, u, seeds, rec, most):
            assert most == (S.BUDGET if u == "passes" else S.INF)
            return sorted((truth[t, u][i] if truth[t, u][i] <= most else S.INF, -1, 0.0, 0.0, i, 0) for i in rec)
    few = 0
    for trial in range(300):
        look, truth, me = {}, {}, T()
        for k, w, miss in (((0, "passes"), 0.02, 0), ((0, "seconds"), 0.5, 0.5 if trial % 3 else 0.93), ((1, "passes"), 0.1, 0.3), ((2, "seconds"), 0, 0)):
            look[k] = rng.uniform(10, 12, 90)
            truth[k] = np.where(rng.random(90) < miss, S.INF, look[k] * rng.uniform(1.0, 1.0 + w, 90))
        look[2, "seconds"][:] = S.INF
        look[1, "passes"][40:] = S.INF
        final = {k: sorted((v[i], -7, 0.0, 0.0, i, 0) for i in range(90)) for k, v in look.items()}
        before, me.rounds = {k: list(v) for k, v in final.items()}, 0
        rec = {}
        me.again = lambda aims, limits, seeds, r, f=me.again: (f(aims, limits, seeds, r), rec.update(aims))
        moved = S.Tuner.confirm(me, final, {})
        assert final[2, "seconds"] == before[2, "seconds"] and moved == sum(final[k][0][4] != before[k][0][4] for k in final) and me.rounds <= 16
        for k in ((0, "passes"), (0, "seconds"), (1, "passes")):
            seen, best = [i for i in rec if k[0] in rec[i]], final[k][0]
            assert best[0] == min(truth[k][i] for i in seen) and sorted(x[4] for x in final[k]) == list(range(90))
            unseen = [x[0] for x in before[k] if x[4] not in rec and x[0] < S.INF]
            assert not unseen or best[0] <= unseen[0] or me.rounds >= 4 and best[0] < S.INF or me.rounds == 16, (k, me.rounds)
            few += best[0] == S.INF
    print(f"confirmation: 300 invented rankings, the winner is the best confirmed one; none confirmed for {few} of 900 gaps", flush=True)


def test_kinds():
    """`Tuner.kinds` and `Tuner.rounds`: neither kind of candidates (all the rows in one batch, or less) can hide the other one, and a kind that is out gets no more rounds."""
    me = S.Tuner.__new__(S.Tuner)
    me.prob, me.targets, me.effort, me.best = type("P", (), {"n": 100})(), [1e-2, 1e-6], S.EFFORT[0][1], {}
    me.cfgs = [{"b": 100}] * 30 + [{"b": b} for b in (2, 4, 8, 99)]
    miss = lambda g, i: (S.INF, -2, S.INF, g, i, 0)  # noqa: E731
    L = sorted([miss(1e-5 + 1e-7 * i, i) for i in range(30)] + [miss(2e-5, 30), miss(9e-4, 31), miss(3e-5, 32), miss(1e-4, 33)])
    a, b = me.kinds(L, 3)
    assert [x[4] for x in a] == [30, 32, 33] and [x[4] for x in b] == [0, 1, 2] and me.kinds(L[:5], 3) == [L[:3]] and me.kinds([], 3) == []
    e = me.effort
    assert (me.rounds(1, a, S.INF), me.rounds(1, b, S.INF), me.rounds(1, [miss(1e-4, 33)], S.INF)) == (e["hard"], e["hard"], S.FAR_ROUNDS)
    ok = lambda c, i: (c, -7, c, 1e-6, i, 0)  # noqa: E731
    assert [me.rounds(1, [x], 50.0) for x in (ok(50.0, 0), ok(100.0, 30), ok(101.0, 30), miss(2e-5, 30), miss(1e-4, 30))] == [e["rounds"], e["rounds"], 0, e["rounds"], 0]
    falls = [me.falling("k", [ok(c, i)]) for c, i in ((90.0, 0), (80.0, 30), (89.9, 0), (89.0, 0), (88.9, 0), (S.INF, 0), (88.8, 0))]
    assert falls == [True, False, True, True, True, False, False], falls
    print("the two kinds of candidates are searched apart: fine", flush=True)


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
    test_confirm()
    test_kinds()
    for nm in sys.argv[1:] or ["mushrooms", "shuttle", "codrna"]:                # `engines` alone: only the last test
        if nm == "engines":
            break
        test_equal_to_harness(nm)
        test_group(nm)
        if core.load_problem(nm).sparse:
            test_group(nm, 1)
        test_bound(nm)
    for nm in ("cc18_32@1000", "cc18_7592@2000", "digits@500", "w8a@2000") if sys.argv[1:] != ["engines"] else ():
        test_menu(nm)
        test_loops(nm)
        test_stops(nm)
    if sys.argv[1:] != ["engines"]:
        test_sources("cc18_32@1000")
        test_budget("cc18_14952@500")
        test_longer("cc18_14952@500")
        test_metric("cc18_32@500")
        test_held("digits@500")
    for nm in ("cc18_32@1000", "cc18_7592@2000", "digits@500"):
        test_engines(nm)
    print("all tests passed")
