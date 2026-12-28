"""Is the method counted honestly, does the same seed give the same run, does it survive difficult data? Mistakes are what is looked for, not malice."""
import re
import time
import tracemalloc

import numpy as np

import engine

SMALL = "made:n=300,d=8,K=3,cond=1e2"
HARD = (("two classes", "made:n=600,d=10,K=2,cond=1e3"), ("ten classes", "made:n=600,d=10,K=10,cond=1e3"), ("sparse rows", "made:n=600,d=40,K=3,cond=1e2,sparse=1"),
        ("fewer rows than columns", "made:n=100,d=200,K=3,cond=1e2"), ("columns of very different sizes", "made:n=600,d=10,K=3,cond=1e2,scales=1"),
        ("each row twice", "made:n=600,d=10,K=3,cond=1e3,twins=1"), ("a very small ridge", "made:n=600,d=10,K=3,cond=1e6"))
AROUND = (r"\bfref\b|\bf0\b|\bobjective\b|\bvalue_and_grad\b", "the optimal value or the objective of the referee"), (r"\._X\b|\._y\b|\b_block\b|X_test|y_test", "the data without being counted"), \
         (r"\.grads\b|\.matrix\b|\.mults\b|\.other\b|\.formed\b", "the counters"), (r"__self__|__closure__|\bgc\.|\binspect\b|_getframe|\._r\b|\._p\b", "the inside of the referee"), \
         (r"np\.load|\bopen\(|\bimport (engine|judge|problems|core|suite)\b", "files or modules of the harness")


def scan(method):
    """Places of the file that reach around the counters."""
    if method.old:
        return []
    out = []
    for i, line in enumerate(method.source.split("\n"), 1):
        code = line.partition("#")[0]
        out += [f"{method.path.name}, line {i} reaches {what}: {code.strip()[:80]}" for rx, what in AROUND if re.search(rx, code)]
    return out


def same(method, task=SMALL):
    """The same seed twice, with another state of numpy's global generator: the runs must be equal."""
    p, got = engine.load(task), []
    for k in (1, 2):
        np.random.seed(k)
        got.append(engine.run_one(method, p, 0, 20.0, 10.0))
    if got[0]["status"] == "error":
        return []                                       # reported with the runs
    a, b = ([[q[0], q[2]] for q in r["points"]] for r in got)
    return [] if a == b else ["the same seed gives two different runs: use the seed that run receives (numpy.random.default_rng(seed)), not numpy.random.*"]


def replay(method, task=SMALL):
    """Blocks of rows handed out by prob.rows or prob.factors are erased two updates later: a method that keeps them to use them again without paying does not survive."""
    if method.old:
        return []
    p, lent = engine.load(task), []

    class Lending(engine.Door):
        __slots__ = ()

        def __init__(self, q):
            super().__init__(q)
            rows, factors = self.rows, self.factors

            def lend(X):
                if isinstance(X, np.ndarray):
                    X = X.copy()
                    lent.append([X, 0])
                return X
            self.rows = lambda idx: lend(rows(idx))
            self.factors = lambda w, idx: [(R, lend(A)) for R, A in factors(w, idx)]

    class Watch(engine.Recorder):
        def after_update(self, w):
            super().after_update(w)
            for x in lent:
                x[1] += 1
                if x[1] == 2:
                    x[0].fill(np.nan)
            lent[:] = [x for x in lent if x[1] < 2]
    plain = engine.run_one(method, p, 0, 20.0, 10.0)
    door, rec = engine.Door, engine.Recorder
    engine.Door, engine.Recorder = Lending, Watch
    try:
        watched = engine.run_one(method, p, 0, 20.0, 10.0)
    finally:
        engine.Door, engine.Recorder = door, rec
    a, b = ([[q[0], q[2]] for q in r["points"]] for r in (plain, watched))
    return [] if a == b else ["rows received at an earlier update are used again without being charged: call prob.rows again when you need them (it charges them), or keep a summary of them"]


def quick(method):
    return scan(method) + same(method)


def memory(method, task="made:n=3000,d=60,K=4,cond=1e2"):
    """(numbers held from one update to the next beside the data and the weights, numbers of the data, of a table of residuals, of the weights, declared). What plain Adam holds serves as the zero: its
    two vectors are added back."""
    p, out, rec = engine.load(task), [], engine.Recorder

    class Weigh(engine.Recorder):
        def after_update(self, w):
            super().after_update(w)
            held.append(tracemalloc.get_traced_memory()[0])
    engine.Recorder = Weigh
    try:
        for m in (method, engine.Method(engine.HERE / "methods" / "adam.py")):
            held = []
            tracemalloc.start()
            r = engine.run_one(m, p, 0, 4.0, 20.0)
            tracemalloc.stop()
            out += [np.median(held[len(held) // 2:]) / 8 if held else 0.0, r["memory"]]
    finally:
        engine.Recorder = rec
    return max(0.0, out[0] - out[2] + 2 * p.K * p.d), p.n * p.d, p.n * p.K, p.K * p.d, out[1]


def full(method):
    """Prints every check; True when nothing is wrong."""
    good = True

    def say(name, problems, fine="ok"):
        nonlocal good
        good = good and not problems
        print(f"{name:36} " + ("\n".join([problems[0]] + [" " * 37 + x for x in problems[1:]]) if problems else fine))
    if method.old:
        print("A file of the study: it receives the problem itself and counts what it reads by its own means; the first and third checks do not apply.\n")
    say("counters not bypassed", scan(method))
    say("same seed, same run", same(method))
    say("no row used again for free", replay(method))
    held, data, table, w, told = memory(method)
    big = [f"holds {held / data:.1f} times the data: it could use rows again without paying; say in the file what is kept"] if held > 0.5 * data and held > 1.5 * table else []
    say("memory", big + ([f"declares {told:.0f} numbers with rec.note_memory, holds about {held:.0f}"] if held > 3 * told + 20 * w else []), f"ok: about {held / w:.0f} times the weights ({held / table:.1f} times a table of residuals)")
    p = engine.load("made:n=3000,d=60,K=4,cond=1e2")
    t0 = time.perf_counter()
    r = engine.run_one(method, p, 0, 10.0, 20.0)
    a = engine.run_one(engine.Method(engine.HERE / "methods" / "adam.py"), p, 0, 10.0, 20.0)
    if r["status"] != "error" and r["points"][-1][0] > 0:
        pace = (r["points"][-1][1] / r["points"][-1][0]) / (a["points"][-1][1] / a["points"][-1][0])
        jump = max((y[0] - x[0] for x, y in zip(r["points"][1:], r["points"][2:])), default=0)
        say("rec called often enough", [f"up to {jump:.1f} passes between two calls: call rec(w) after every update, or the costs are rounded up"] if jump > 1.3 else [])
        print(f"{'time of a pass':36} {pace:.2g} times that of plain Adam in numpy" + (": judge this method on seconds too, not on reads alone" if pace > 4 else ""))
    print("\nDifficult data (100 passes at most)")
    for name, task in HARD:
        r = engine.run_one(method, engine.load(task), 0, 100.0, 20.0)
        g = min(q[2] for q in r["points"])
        bad = r["status"] in ("error", "diverged")
        good = good and r["status"] != "error"
        print(f"  {name:34} " + (f"{r['status']}: {r.get('error', '')}" if bad else f"gap 1e-3 after {engine.cost(r, 1e-3):.3g} passes" if engine.cost(r, 1e-3) < engine.INF else f"best gap {g:.1e} in {r['points'][-1][0]:.0f} passes"))
    print(f"\n{'Nothing wrong.' if good else 'To repair before any figure is believed.'}  ({time.perf_counter() - t0:.0f} s)")
    return good
