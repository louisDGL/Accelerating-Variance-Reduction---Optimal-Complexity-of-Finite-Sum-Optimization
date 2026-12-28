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


def equal(a, b):
    """Two runs with the same checkpoints; a gap that is not a number equals another one."""
    return np.array_equal(*(np.array([[q[0], q[2]] for q in r["points"]]) for r in (a, b)), equal_nan=True)


def same(method, task=SMALL):
    """The same seed twice, with another state of numpy's global generator: the runs must be equal."""
    p, got = engine.load(task), []
    for k in (1, 2):
        np.random.seed(k)
        got.append(engine.run_one(method, p, 0, 20.0, 10.0))
        if got[-1].get("hopeless"):
            raise ValueError(got[-1]["error"])          # the other runs would last as long and say no more
    if got[0]["status"] == "error":
        return []                                       # reported with the runs
    return [] if equal(*got) else ["the same seed gives two different runs: use the seed that run receives (numpy.random.default_rng(seed)), not numpy.random.*"]


def unseen(method, task=SMALL):
    """The numbers of the lent rows are hidden from everything but the meter: a method that takes them around it (np.asarray, np.array, a compiled program) then ends somewhere else."""
    if method.old:
        return []
    p, got = engine.load(task), []
    for hide in (False, True):
        engine.HIDE = hide
        try:
            got.append(engine.run_one(method, p, 0, 20.0, 10.0))
        finally:
            engine.HIDE = False
    a, b = (np.array([q[2] for q in r["points"]]) for r in got)
    if len(a) == len(b) and np.allclose(a, b, rtol=1e-3, atol=1e-12, equal_nan=True) or got[0]["status"] == "error" or "prob.charge(" in method.source:
        return []
    where = got[1].get("error", "")
    return ["the rows of prob.rows are used where the meter does not see it (np.asarray, np.array, a compiled program). Each further evaluation of them must be declared: prob.charge(number of rows)"
            + (f"\n{'':37}{where}" if where else "")]


def quick(method):
    return scan(method) + same(method)


def memory(method, task="made:n=3000,d=60,K=4,cond=1e2"):
    """(numbers held from one update to the next beside the data and the weights, numbers of the data, of a table of residuals, of the weights, declared). What plain Adam holds serves as the zero: its
    two vectors are added back."""
    p, out, rec = engine.load(task), [], engine.Recorder

    class Weigh(engine.Recorder):
        def after_update(self, w):
            super().after_update(w)
            held.append(tracemalloc.get_traced_memory()[0] - (p._cache_X.nbytes if isinstance(p._cache_X, np.ndarray) else 0))          # the last block of rows belongs to the harness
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
    say("rows used under the meter", unseen(method))
    words = [f"line {i}: {line.strip()[:110]}" for i, line in enumerate(method.source.split("\n"), 1) if re.search(r"\.(along|charge)\b", line.partition("#")[0])]
    if words and not method.old:
        print(f"{'taken on trust, read these lines':36} " + f"\n{'':37}".join(words))
    held, data, table, w, told = memory(method)
    big = [f"holds {held / data:.1f} times the data: it could use rows again without paying; say in the file what is kept"] if held > 0.5 * data and held > 1.5 * table else []
    say("memory", big + ([f"declares {told:.0f} numbers with rec.note_memory, holds about {held:.0f}"] if held > 3 * told + 20 * w else []), f"ok: about {held / w:.0f} times the weights ({held / table:.1f} times a table of residuals)")
    p = engine.load("made:n=3000,d=60,K=4,cond=1e2")
    t0 = time.perf_counter()
    r = engine.run_one(method, p, 0, 10.0, 20.0)
    a = engine.run_one(engine.Method(engine.HERE / "methods" / "adam.py"), p, 0, 10.0, 20.0)
    if r["status"] != "error" and r["points"][-1][0] > 0:
        pace = (r["points"][-1][1] / r["points"][-1][0]) / (a["points"][-1][1] / a["points"][-1][0])
        steps = [y[0] - x[0] for x, y in zip(r["points"], r["points"][1:])]
        jump = max([*steps[1:], steps[0] if steps and steps[0] > 3 else 0.0], default=0.0)          # before the first update a method may fill a table and measure the columns
        say("rec called often enough", [f"up to {jump:.1f} passes without a call: call rec(w) after every update, or the costs are rounded up"] if jump > 1.3 else [])
        print(f"{'time of a pass':36} {pace:.2g} times that of plain Adam in numpy" + (": judge this method on seconds too, not on reads alone" if pace > 4 else ""))
    print("\nDifficult data (100 passes at most)")
    late = 0
    for name, task in HARD:
        r = engine.run_one(method, engine.load(task), 0, 100.0, 20.0)
        g = min(q[2] for q in r["points"])
        bad = r["status"] in ("error", "diverged")
        good, late = good and r["status"] != "error", late + (engine.cost(r, 1e-3) == engine.INF)
        print(f"  {name:34} " + (f"{r['status']}: {r.get('error', '')}" if bad else f"gap 1e-3 after {engine.cost(r, 1e-3):.3g} passes" if engine.cost(r, 1e-3) < engine.INF else f"best gap {g:.1e} in {r['points'][-1][0]:.0f} passes"))
    print(f"\n{'The counts are honest and the runs repeat themselves' if good else 'To repair before any figure is believed'}; " +
          (f"{late} of the {len(HARD)} difficult problems are not solved to 1e-3" if late else "the difficult problems are all solved to 1e-3") + f".  ({time.perf_counter() - t0:.0f} s)")
    return good
