#!/usr/bin/env python3
"""Checks of the matrix method: its compiled code (ct12.c, ct12.py), its method file (ct_adam12c.py), against the numpy engine with the same rule (adam/bench/methods/_ct_adam12r.py).
    python3 adam/recognized/test_ct12.py [cells | opened | laws | pieces | sizes | all]        (about two minutes in all, one core; `opened` needs the opened datasets)
cells:  with numpy's random stream, 24 generated problems (K = 2, 3, 7, 26; d = 1 to 1,100; d > n; n = 100 to 60,000; rows of equal and of very unequal lengths; both ridges): at every
        update the same rows are read, the same number of weights is paid, and the iterates agree up to rounding.
opened: the same on ten opened datasets (subsamples of 900 to 6,000 rows), with both ridges.
laws:   with the generator in C, medians over ten seeds of the counted passes to 1e-3 and 1e-6 against numpy's.
pieces: the method file: the recorder of the harness gets the same run as the timings, and the same as from the numpy engine; sparse data; limits; interruption; counts.
sizes:  the formulas of ct_adam12c.py (work, memory) against the counts of the compiled code."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), str(HERE.parent / "bench" / "methods")]
import ct12                   # noqa: E402  (first: BLAS settings)
import numpy as np            # noqa: E402
import cadam                  # noqa: E402
import core                   # noqa: E402
import ct_adam12c as method   # noqa: E402
import ct_adam12r as numpy_method  # noqa: E402
import _ct_adam12r as engine  # noqa: E402


class Rec:
    """What the engine needs of a recorder; keeps the iterates."""
    stop = False

    def __init__(self, prob, budget):
        self.prob, self.limit, self.W, self.paid = prob, budget * prob.n, [], []
        prob.grads, prob.matrix = 0, 0.0

    def room(self, c):
        return self.prob.grads + c <= self.limit

    def note_memory(self, x):
        pass

    def after_update(self, W):
        self.W.append(W)
        self.paid.append(self.prob.matrix)


def numpy_trace(prob, seed, budget, config=None):
    """Every update of a run of the numpy engine, as ct12.trace."""
    class Logged(engine.shape(prob)):
        log = []

        def rows(self):
            new, other = super().rows()
            self.log.append(np.concatenate([new, other]))
            return new, other
    rec = Rec(prob, budget)
    table = Logged(prob, seed, rec, config)
    first = prob.matrix
    engine.adam(prob, rec, table)
    return {"rows": Logged.log, "W": np.array(rec.W), "paid": np.round((np.array(rec.paid) - first) * prob.n), "travel": table.travel, "stats": table.report()}


def make(n, d, K, seed=0, lam=1.0, heavy=0.0, sep=1.0, sparse=0.0):
    """Gaussian features (mixed with a common factor), labels of a softmax model; heavy: exponent of random lengths of the rows; sparse: share of zeros."""
    rng = np.random.default_rng(1000 + seed)
    X = rng.standard_normal((n, d)) + 0.5 * rng.standard_normal((n, 1))
    if sparse:
        X[rng.random((n, d)) < sparse] = 0.0
    if heavy:
        X *= np.exp(heavy * rng.standard_normal((n, 1)))
    X = np.ascontiguousarray(X / np.sqrt((X * X).mean(0) + 1e-300))
    Z = X @ (sep * rng.standard_normal((d, K)) / np.sqrt(d)) + rng.gumbel(size=(n, K))
    y = Z.argmax(1)
    y[:K] = np.arange(K)
    return core.Problem(f"n{n} d{d} K{K}" + (f" heavy {heavy}" if heavy else "") + (f" zeros {sparse}" if sparse else "") + (f" ridge {lam:g}/n" if lam != 1 else ""), X, y, lam / n)


def referenced(p):
    import problems
    if p.fref is None:
        r = problems.full_newton(p, np.zeros((p.K, p.d)), log=lambda *a: None)
        p.set_reference(r["fref"], r["cert"])
    return p


CELLS = [dict(n=100, d=1, K=2), dict(n=100, d=8, K=2), dict(n=100, d=300, K=2), dict(n=600, d=8, K=2, lam=0.01), dict(n=1000, d=50, K=2, heavy=1.0), dict(n=2500, d=300, K=2),
         dict(n=5000, d=8, K=2, sep=8.0), dict(n=20000, d=50, K=2, heavy=0.7, lam=0.01), dict(n=60000, d=8, K=2, sep=3.0), dict(n=60000, d=1, K=2), dict(n=100, d=8, K=3), dict(n=500, d=50, K=3, lam=0.01),
         dict(n=3000, d=8, K=3, heavy=1.0), dict(n=20000, d=8, K=3, sep=5.0), dict(n=400, d=8, K=7), dict(n=2000, d=50, K=7, sparse=0.7), dict(n=10000, d=8, K=7, lam=0.01), dict(n=1500, d=1, K=7),
         dict(n=800, d=8, K=26), dict(n=6000, d=8, K=26, heavy=0.7), dict(n=1200, d=50, K=26), dict(n=300, d=300, K=7), dict(n=1000, d=300, K=7, lam=0.01), dict(n=1500, d=1100, K=2)]
OPENED = [("phishing", 6000), ("codrna", 2500), ("shuttle", 3000), ("w8a", 1500), ("mushrooms", 4000), ("cc18_28", 900), ("cc18_6", 2500), ("cc18_146195", 2000), ("cc18_7592", 3000), ("sensorless", 3000)]


def compare(p, seed, budget):
    """True if the numpy engine and the compiled code (table in double precision) read the same rows, pay the same weights and give the same iterates; prints a line. Rounding grows
    from update to update along the directions that only the ridge holds (small ridge, redundant columns) and with conjugate gradients (D > 1,024): once the iterates differ by more than
    1e-7, a choice between two rows may go the other way. Such a run is accepted, and said to be apart by rounding, if this happens after 20 updates at least."""
    t0 = time.perf_counter()
    A = numpy_trace(p, seed, budget)
    t1 = time.perf_counter()
    B = ct12.trace(p, None, seed, budget)
    t2 = time.perf_counter()
    m, first = min(len(A["rows"]), len(B["rows"])), None
    for u in range(m):
        if not np.array_equal(np.sort(A["rows"][u]), np.sort(B["rows"][u])) or A["paid"][u] != B["paid"][u]:
            first = u
            break
    q = m if first is None else first
    err = max((np.abs(A["W"][u] - B["W"][u]).max() / max(np.abs(A["W"][u]).max(), 1e-300) for u in range(q)), default=np.nan)
    same = first is None and len(A["rows"]) == len(B["rows"])
    apart = not same and err > 1e-7 and first >= 20
    print(f"{p.name:34s} updates {len(A['rows']):5d} {len(B['rows']):5d}  " + ("same rows, same payments" if same else f"apart by rounding from update {first} on" if apart else f"DIFFERS at update {first}") +
          f"  largest relative difference of W {err:.1e}  seconds {t1 - t0:.2f} {t2 - t1:.3f}", flush=True)
    return same or apart


def cells(which=None, passes=6):
    bad = 0
    for i, c in enumerate(CELLS):
        if which is None or i in which:
            p = make(**c)
            bad += not compare(p, 5, passes if p.n * p.d * p.K < 2e7 and p.n < 50000 else 3)
    return bad


def subsample(name, m, ridge):
    """m rows of an opened dataset; columns divided by their root mean square, empty ones dropped; ridge/m."""
    import problems
    q = problems.load(name, "main", False) if name.startswith("cc18") else core.load_problem(name, "main")
    keep = np.sort(np.random.default_rng(m).choice(q.n, min(m, q.n), replace=False))
    X = q._X[keep] if isinstance(q._X, np.ndarray) else q._X[keep].toarray()
    rms = np.sqrt((X * X).mean(0))
    return core.Problem(f"{name}@{m} {ridge:g}/n", np.ascontiguousarray(X[:, rms > 0] / rms[rms > 0]), np.unique(q._y[keep], return_inverse=True)[1].ravel(), ridge / len(keep))


def opened(passes=8, seeds=(1, 2)):
    return sum(not compare(subsample(name, m, ridge), s, passes) for name, m in OPENED for ridge in (1.0, 0.01) for s in seeds)


LAWS = [dict(n=600, d=8, K=2), dict(n=1000, d=50, K=2, heavy=1.0), dict(n=5000, d=8, K=2, sep=8.0), dict(n=2500, d=100, K=2), dict(n=1500, d=8, K=3, heavy=0.7), dict(n=1000, d=8, K=7), dict(n=2000, d=20, K=5, sparse=0.7)]


def recorded(mod, prob, seed, budget=40, stop=1e-6, cfg=None):
    """A run of a method file through the recorder of the harness, at the checkpoints of the timings: [reads, relative gap, updates]."""
    rec = core.Recorder(prob, budget=budget, stop_gap=stop)
    rec._grid = [x * prob.n for x in cadam.fine_grid(budget)]
    mod.run(prob, dict(cfg or {}), seed, rec)
    rec.finish()
    return np.array([[p[0] + p[3], p[2], p[4]] for p in rec.points[1:]]), rec


def reads_to(points, targets=(1e-3, 1e-6)):
    return [next((p[0] for p in points if p[1] <= g), np.inf) for g in targets]


def laws(problems_=None, seeds=range(10), show=True):
    """Medians over the seeds of the reads to 1e-3 and 1e-6: numpy engine, C with its own generator (single-precision table), and their ratio."""
    R = []
    for p in problems_ if problems_ is not None else [make(**c) for c in LAWS]:
        referenced(p)
        A, B = (np.median([reads_to(recorded(m, p, s)[0]) for s in seeds], axis=0) for m in (numpy_method, method))
        R.append(B / A)
        if show:
            print(f"{p.name:32s} 1e-3: numpy {A[0]:6.2f} C {B[0]:6.2f} ratio {B[0] / A[0]:.3f}   1e-6: numpy {A[1]:6.2f} C {B[1]:6.2f} ratio {B[1] / A[1]:.3f}", flush=True)
    G = np.exp(np.mean(np.log(R), axis=0))
    print(f"geometric means of the ratios: {G[0]:.3f} {G[1]:.3f}; medians further than 10 % from numpy's: {int((np.abs(np.array(R) - 1) > 0.1).sum())} of {2 * len(R)}")
    return R


def pieces():
    import scipy.sparse as sp

    def check(ok, what):
        print("ok   " if ok else "FAILS", what, flush=True)
        return not ok
    bad = 0
    for c in (dict(n=900, d=9, K=2), dict(n=1500, d=20, K=4), dict(n=300, d=60, K=3), dict(n=400, d=600, K=3)):
        p = referenced(make(**c))
        A, rec = recorded(method, p, 3)
        T = ct12.run_full(p, None, 3, 40, (1e-6,))
        P = np.array(T["points"])
        same = len(A) == len(P) and np.abs(A[:, 0] - P[:, 0]).max() < 1e-9 and np.abs(A[:, 1] - P[:, 2]).max() < 1e-9 and np.array_equal(A[:, 2], P[:, 4])
        bad += check(same, f"{p.name}: the recorder gets the run that is timed ({len(A)} checkpoints, {rec.status})")
        X = np.array([[x[0] + x[3], x[2]] for x in rec.points[1:]])
        E = np.array(method.timing_entry(p, {}, 3, (1e-6,), 40))
        bad += check(np.allclose(E[:, [0, 2]], X, rtol=0, atol=1e-9) and (np.diff(E[:, 1]) >= 0).all(), "  timing_entry gives the same reads and gaps, increasing seconds")
        few = 8 if (p.K - 1) * p.d <= 1024 else 1.5                     # conjugate gradients: rounding grows (see compare)
        a = core.Recorder(p, budget=few, stop_gap=1e-6)                # a recorder sets the counters of the problem to zero: one after the other
        W1 = ct12.drive(p, {}, 3, a, perm="numpy", exact=True)[0]
        a.finish()
        b = core.Recorder(p, budget=few, stop_gap=1e-6)
        W2 = numpy_method.run(p, {}, 3, b)
        b.finish()
        bad += check(np.allclose(W1, W2, rtol=0, atol=1e-8) and np.allclose(np.delete(np.array(a.points), 1, 1), np.delete(np.array(b.points), 1, 1), rtol=1e-7, atol=1e-9),
                     f"  same stream: numpy method and compiled code give the recorder the same lines (W: {np.abs(W1 - W2).max():.1e})")
        q = core.Problem(p.name, sp.csr_matrix(p._X), p._y, p.lam)
        q.set_reference(p.fref, p.cert)
        S = recorded(method, q, 3, budget=5)[0]
        if (p.K - 1) * p.d <= 1024:
            n = min(len(S), len(A))
            bad += check(np.allclose(S[:n - 1], A[:n - 1], rtol=1e-9, atol=1e-12) and q.sparse and sp.issparse(q._X), "  sparse storage: same run, and the problem is given back as it was")
        else:
            N = recorded(numpy_method, q, 3, budget=5)[0]
            bad += check(np.array_equal(S, N) and "survey" in method.LAST, "  sparse storage above 1,024 unknowns: the numpy shape for sparse data, same as in the reference")
            E = np.array(method.timing_entry(q, {}, 3, (1e-9,), 5))
            bad += check(np.allclose(E[:3, 0], N[:3, 0]) and (np.diff(E[:, 1]) > 0).all(), "  and its timing entry")
    p = referenced(make(n=3000, d=30, K=3))
    full = ct12.run_full(p, None, 1, 30, (1e-30,))["points"]
    cut = ct12.run_full(p, None, 1, 30, (1e-30,), seconds=full[len(full) // 4][1])["points"]
    bad += check(len(cut) < len(full) and cut[-1][0] == full[len(cut) - 1][0], f"limit on the clock: {len(cut)} checkpoints of {len(full)}")

    class Interrupt(BaseException):
        pass

    class Breaks(core.Recorder):
        def after_update(self, W):
            if self.updates > 40:
                raise Interrupt
            super().after_update(W)
    try:
        method.run(p, {}, 1, Breaks(p, budget=30, stop_gap=0.0))
        bad += check(False, "an interruption inside the recorder comes back")
    except Interrupt:
        bad += check(True, "an interruption inside the recorder comes back")
    b = {ct12.batch(n, d, K) for n, d, K in ((3000, 30, 3),)}
    p.b = 7
    bad += check(ct12.run_full(p, None, 1, 1, ())["b"] in b, "the batch depends on the sizes only, not on the batch of the source")
    try:
        ct12.run(p, {"rate": 1}, 1, 1)
        bad += check(False, "an unknown option is refused")
    except ValueError:
        bad += check(True, "an unknown option is refused")
    return bad


def sizes(names=None):
    """Formulas over counts. Work: exact count of a run to 1e-6; memory: bytes allocated."""
    bad = 0
    for c in names or (dict(n=600, d=8, K=2), dict(n=5000, d=60, K=2), dict(n=20000, d=20, K=2), dict(n=1000, d=200, K=2), dict(n=800, d=8, K=5), dict(n=3000, d=40, K=7), dict(n=1500, d=16, K=26), dict(n=2000, d=1500, K=2),
                       dict(n=1500, d=200, K=10)):
        p = referenced(make(**c))
        r = ct12.run_full(p, None, 3, 60, (1e-6,))
        w, m = r["counters"]["multiplications"] / method.work(p.n, p.d, p.K, r["points"][-1][0]), r["counters"]["bytes"] / method.memory(p.n, p.d, p.K)
        ok = 0.5 < w < 2 and 0.7 < m < 1.4
        bad += not ok
        print(f"{'ok   ' if ok else 'FAILS'} {p.name:24s} reads {r['points'][-1][0]:6.2f}  count / formula: work {w:.2f}, memory {m:.2f}   seconds {r['points'][-1][1]:.4f}, formula {method.pass_seconds(p.n, p.d, p.K) * r['points'][-1][0]:.4f}"
              f"   products per solve {r['counters']['cg_steps'] / max(1, r['counters']['cg_solves']):.1f}", flush=True)
    return bad


if __name__ == "__main__":
    what, wrong = sys.argv[1] if len(sys.argv) > 1 else "all", 0
    for name, f in (("pieces", pieces), ("cells", cells), ("opened", opened), ("sizes", sizes)):
        if what in (name, "all"):
            ids = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
            k = f(ids) if name == "cells" else f()
            print(f"{name}: {k} wrong", flush=True)
            wrong += k
    if what in ("laws", "all"):
        laws()
    sys.exit(wrong > 0)
