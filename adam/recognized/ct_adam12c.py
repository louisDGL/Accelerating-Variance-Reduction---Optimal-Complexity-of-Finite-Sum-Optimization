"""ct_adam12, the registered MATRIX METHOD of the final test (label other: an incremental Newton method written in the loop of Adam), from its compiled code: reads and seconds. Method file of the harness; no setting per problem.

WHERE THE RUN TAKES PLACE
  dense data                                         ct12.c (ct12.py: DEFAULT is the registered rule)
  sparse data, D = (K - 1) d at most 1,024           the rows are stored dense, then the same (the copy is part of the seconds)
  sparse data, D above 1,024 (suites B, C, F)        another shape of the curvature, in numpy: adam/bench/methods/_ct_adam12_sparse.py. A sentence on its seconds must say "in numpy"
The rule in words and the numpy program that checks the compiled one: adam/bench/methods/_ct_adam12r.py (method ct_adam12r).

COUNTS given to the recorder at every checkpoint: prob.grads, rows read for a gradient; prob.matrix, weights paid and rows of the first sample, divided by n; prob.mults (if the problem
has it), all the multiplications of the run (counted by the compiled code; for the sparse shape the harness counts those of its primitives only); the memory allocated beyond the data.
Every look at a row is in the first two: a row read for its gradient gives its length, its largest coordinate and the squares of its columns at the same time, and a row whose
curvature is paid counts once per weight paid.

FORMULAS of the sizes, for plans and never for a result: work, memory, pass_seconds (tests: test_ct12.py, command "sizes")."""
import contextlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = HERE.parent / "bench" / "methods"
sys.path[:0] = [str(HERE), str(METHODS)]
import ct12                                  # noqa: E402  (first: BLAS settings)
import _ct_adam12_sparse as sparse           # noqa: E402
import _ct_adam12r as engine                 # noqa: E402

SPEC = {"name": "ct_adam12", "hypers": {}, "fixed": {}, "default": lambda prob: {}, "source": "this study", "needs_dense": False, "role": "candidate"}
SOURCES = ("ct12.c", "ct12_loops.c", "ct12.py", "cadam.py", "../bench/methods/_ct_adam12r.py", "../bench/methods/_ct_adam12_sparse.py")
LAST = {}                                    # counters of the last run
ct12.lib()                                   # compiled when the file is loaded: not in the first run of each process


def in_numpy(prob):
    return prob.sparse and (prob.K - 1) * prob.d > ct12.DEFAULT["d_cholesky"]


@contextlib.contextmanager
def stored_dense(prob):
    """The problem with its rows stored dense, during a run; gives the seconds of the copy."""
    if not prob.sparse:
        yield 0.0
        return
    t, X = time.perf_counter(), prob._X
    prob._X, prob.sparse, prob._cache_idx, prob._Xsq = X.toarray(), False, None, None
    try:
        yield time.perf_counter() - t
    finally:
        prob._X, prob.sparse, prob._cache_idx, prob._Xsq = X, True, None, None


def run(prob, cfg, seed, rec):
    LAST.clear()
    if in_numpy(prob):
        table = sparse.Sparse(prob, seed, rec, cfg)
        W = engine.adam(prob, rec, table)
        LAST.update(table.report())
        return W
    with stored_dense(prob):
        W, counters = ct12.drive(prob, cfg, seed, rec)
    LAST.update(counters)
    return W


def timing_entry(problem, cfg, seed, targets, budget=100, seconds=None):
    """[[reads, seconds, relative gap], ...] at the checkpoints, down to the smallest target, the clock stopped during the evaluations of the objective (as cadam.timing_entry)."""
    if in_numpy(problem):
        return numpy_entry(problem, cfg, seed, targets, budget, seconds)
    with stored_dense(problem) as copy:
        return [[p, s + copy, g] for p, s, g in ct12.timing_entry(problem, cfg, seed, targets, budget, seconds)]


def numpy_entry(problem, cfg, seed, targets, budget, seconds):
    import cadam
    import core

    class Clock(core.Recorder):
        def after_update(self, W):
            super().after_update(W)
            self.stop = self.stop or seconds is not None and self.elapsed + time.perf_counter() - self._t0 > seconds
    rec = Clock(problem, budget=budget, stop_gap=min((t for t in targets if t > 0), default=0.0))
    rec._grid = [x * problem.n for x in cadam.fine_grid(budget)]
    run(problem, cfg, seed, rec)
    rec.finish()
    return [[p[0] + p[3], p[1], p[2]] for p in rec.points[1:]]


# ------------------------------------------------------------------ formulas of the sizes
CG_STEPS = 6.0                               # products per solve above 1,024 unknowns, in the mean (measured: 4 to 9)


def _sizes(n, d, K):
    o = ct12.DEFAULT
    D, P, b = (K - 1) * d, K * (K - 1) // 2, ct12.batch(n, d, K)
    pay = max(1, round(n / (ct12.refresh(n, d, K) * b)))                                       # updates between two payments
    return D, P, b, pay, min(1.0, max(o["share"], o["pay"] * D / n)), D > o["d_cholesky"], 1 if K == 2 else K


def _parts(n, d, K, reads):
    """Multiplications of a run that has read `reads` n rows in all: (rows, products of matrices and factorizations, products of a matrix and a vector)."""
    D, P, b, pay, share, wide, k = _sizes(n, d, K)
    grads = max(0.0, reads - min(n, max(b, 2 * d)) / n) / (1 + 0.6 * share)            # not every weight allowed is paid
    updates = grads * n / b
    payments = updates / pay + math.log2(1 + min(pay, updates))
    rows = grads * n * (k * (2.0 * d + 16) + 20 + 3 * P) + updates * 24.0 * k * d + 3.0 * n * min(updates, 50 * grads)      # the last term: which rows are out of date
    gram = (min(n, max(b, 2 * d)) + 0.6 * share * grads * n) * (0.5 * d * (d + 1) + 3 * d)
    if not wide:
        return rows, gram + payments * D * D * (D / 6.0 + 0.5), updates * (D * D + k * d * d) + payments * D * D
    return rows, gram + payments * k * d ** 3 / 6.0, updates * (CG_STEPS * (P * d * d + k * d * d) + k * d * d) + payments * P * d * d


def work(n, d, K, reads, nnz=None):
    """All the multiplications (a formula; the runs give the exact count). nnz: nonzero numbers of sparse data."""
    if nnz is not None and (K - 1) * d > 1024:                                         # the sparse shape: residuals, back-projections, dense updates, small matrices
        return reads * (4.0 * nnz * K + n / min(n, 128) * 12.0 * K * d + 10 * 4.0 * K * d * 4)
    return sum(_parts(n, d, K, reads))


def memory(n, d, K, nnz=None):
    """Bytes beyond the data (as allocated by ct12.c; stored dense when the data are sparse)."""
    D, P, b, pay, share, wide, k = _sizes(n, d, K)
    if nnz is not None and D > 1024:
        return 8.0 * (2 * n * K + 13 * K * d + 4 * n)
    r = 8 * ((d + 7) // 8)
    p, q = (1, 8) if K == 2 else (8 * ((P + 7) // 8), 24 * ((K + 8) // 8))              # single-precision numbers per row: weights, and the rest of the table
    waiting = 1.5 * min(n, pay * b) * p
    table = n * (4.0 * (q + (p if K > 2 else 0)) + 90) + waiting * 56
    square = 8.0 * r * r
    matrices = square * ((1 if K == 2 else P) * 1.5 + k * (0.5 if r <= 1024 else 1.0) + 2) if wide else square * (2 if K == 2 else 3) + (8.0 * D * D * (1 if K == 2 else 2))
    return table + matrices + 8.0 * r * (300 + 21 * k) + (8.0 * n * d if nnz is not None else 0.0)


def pass_seconds(n, d, K, nnz=None):
    """Rough seconds of one read of the data, compiled code, one core of a free machine (numpy for the sparse shape); two to three times more when all the cores of the machine work."""
    if nnz is not None and (K - 1) * d > 1024:
        return 2e-8 * nnz * K + n / 128 * (2e-3 + 1.2e-8 * K * d)
    rows, matrix, vector = _parts(n, d, K, 11.0)
    return (rows / 4e9 + matrix / 2e10 + vector / 4e9) / 11.0 + n * (4e-8 + 1.4e-9 * K * K)
