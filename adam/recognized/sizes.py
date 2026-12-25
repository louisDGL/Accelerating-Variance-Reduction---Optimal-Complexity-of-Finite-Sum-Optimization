"""Rules that depend on the sizes (n, d, K, b) only, fixed with the freeze and the same for every method: one place for suite.py, timing.py, blocks.py and stats.py.

FOR THE RESULTS
rows_per_unknown(n, d, K)  the first declared grouping of the design (Section 7): (n / D, class), D = (K - 1) d, limits 10 and 100
run_limit(n, d, K, b)      seconds after which a run is stopped, of EVERY method: 300, and 3,600 where one read of ct_adam12, the matrix method (printed CT-Adam), the slower of the two registered
                           ones, costs more than 2 s: the largest tasks of suite A (listed by test_driver.py, test `sizes`). The limit follows a method of ours; on these tasks it gives the hour to
                           all the others too, Adam included
alone(d, K)                one process per machine: the matrices of ct_adam12 exceed 2 GB (K(K-1)/2 d^2 numbers of 8 bytes): two tasks. grit, the row method (printed RampSAGA), forms no matrix and is never concerned
ops_adam(n, d, K, b)       multiplications of one pass of Adam (cadam.ops)

FOR THE PLAN ONLY (estimates of time and memory; no figure of the report comes from them)
grit_engine                which loops of grit run on these sizes, as its own function `engine` says: "ramp" (RampSAGA) or, if it is adopted before the freeze, "quad" (one quadratic model per row,
                           for few unknowns). "ramp" everywhere as long as grit.py has no such function. Nothing is to be changed here when the switch is decided
grit_work, grit_memory     multiplications and bytes of grit. "ramp": from the text of its rules (R2), without its code; another engine: its own functions `work` and `memory`. THE FIGURES OF THE
                           REPORT are the multiplications that the code of grit counts and its own function `memory`; test_driver.py checks that these estimates agree with it within a factor of two
matrix_work, matrix_memory the same for ct_adam12 (formulas of ct_adam12c.py, copied: that file compiles its code when it is loaded). The report uses the counts of the runs
pass_seconds(..., method)  rough seconds of one read of the data, one core. "grit", "ct_adam12": compiled; "grit_ref", "ct_adam12r": their reference programs in numpy; "grit_ramp": grit
                           with its first loops, whatever the sizes
memory_bytes(method, ...)  bytes of one process beyond the data"""
import functools, importlib.util, math
from pathlib import Path

RUN_SECONDS, SLOW_RUN_SECONDS, SLOW_PASS = 300.0, 3600.0, 2.0
MATRIX_LIMIT = 2e9                                        # bytes
ROWS_LIMITS, ROWS_CLASSES = (10.0, 100.0), ("below 10", "10 to 100", "above 100")      # rows per unknown
GRIT_BLOCK, GRIT_SOLVE = (8, 16), 40.0                    # rows per block (two classes, more); multiplications of the equation of a row, per class kept (softmax, two to three rounds of Newton)
GRIT_VISIT = (50.0, 6.0, 0.2, 1.5)                        # nanoseconds of a visit in the compiled code, set-up included, mean of the first four reads: constant, per class kept, per class and
GRIT_CACHE = 2.5e6                                        # column, and per column when the copy of the rows exceeds so many bytes. Measured on ten opened sets (d 17 to 716, K 2 to 10; one sparse) on
                                                          # a machine shared with other jobs, within a factor 1.7; two or three times less on a machine alone
GRIT_REF = 6e-5                                           # seconds of a visit in the reference program (one Python loop over the visits)
LEAST, SMALL, REFRESH, SHARE, PAY, D_CHOLESKY = 40, 64, (3, 10), 0.25, 3.0, 1024      # constants of the rule of ct_adam12 (ct12.DEFAULT) that its cost depends on; REFRESH:
                                                          # payments of the curvature per pass, ten when there are more unknowns than rows (D > n)
CG_STEPS = 6.0                                            # its products per solve above D_CHOLESKY unknowns, in the mean (measured: 4 to 9)
NUMPY, NUMPY_UPDATE = 3.0, 8e-4                           # numpy program of ct_adam12: times the compiled one, plus so many seconds per update


# ------------------------------------------------------------------ the first declared grouping
def rows_per_unknown(n, d, K):
    """(n / D, class) with D = (K - 1) d: 24, 29 and 11 of the 64 tasks that decide."""
    r = n / ((K - 1) * d)
    return r, ROWS_CLASSES[(r >= ROWS_LIMITS[0]) + (r > ROWS_LIMITS[1])]


# ------------------------------------------------------------------ grit, the row method (printed RampSAGA)
@functools.lru_cache(None)
def _grit():
    """The program grit.py that stands beside this file. Loading it compiles nothing."""
    spec = importlib.util.spec_from_file_location("grit_for_sizes", Path(__file__).resolve().with_name("grit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grit_engine(n, d, K, nnz=None):
    return _grit().engine(n, d, K, nnz is not None) if hasattr(_grit(), "engine") else "ramp"


def grit_work(n, d, K, reads, nnz=None):
    """A visit: the scores of the row, its equation, its effect on the iterate and on the mean of the table (one number per class kept and column each; k = 1 class kept for two
    classes, else K). Once per block of visits: old gradients, ridge and average of the iterates, 5 k d. First pass: squares of the columns, scales and lengths of the rows, 3 d per row.
    Rows in sparse form: the old gradients and the ridge are applied to a column when a row uses it again, so that all the columns are touched a few times per read only."""
    k, cells = (1 if K == 2 else K), (n * d if nnz is None else nnz)
    if grit_engine(n, d, K, nnz) != "ramp":
        return float(_grit().work(n, d, K, reads, nnz))
    if nnz is not None:
        return reads * k * (5.0 * nnz + GRIT_SOLVE * n) + d * (k * (50.0 + 2.5 * reads) + 160.0)
    return reads * (3.0 * k * cells + n * k * (GRIT_SOLVE + 5.0 * d / GRIT_BLOCK[K > 2])) + min(1.0, reads) * 3.0 * cells


def grit_memory(n, d, K, nnz=None):
    """All in single precision: the table, 65 bytes per row (length, curvature, visits, order of the visits), five arrays of the size of the iterate, the scales, the copy of the data
    (rows filled up to a multiple of eight; sparse: the values only), and 30,000 bytes for the rest."""
    if grit_engine(n, d, K, nnz) != "ramp":
        return float(_grit().memory(n, d, K, nnz))
    k = 1 if K == 2 else K
    return 4.0 * n * k + 65.0 * n + 4.0 * (5 * k * d + 4 * d) + 4.0 * (n * ((d + 7) // 8 * 8) if nnz is None else nnz) + 3e4


# ------------------------------------------------------------------ ct_adam12, the matrix method (printed CT-Adam)
def ours_batch(n, d, K):
    """Rows per update: n / 40, at least 64, at most the larger of 128 and D / 4."""
    return min(n, max(SMALL, min(n // LEAST, max(128, (K - 1) * d // 4))))


def matrix_work(n, d, K, reads, nnz=None):
    """Multiplications of a run that has read `reads` n rows: (rows, products of matrices and factorizations, products of a matrix and a vector). nnz: wide sparse data only."""
    D, P, b, k = (K - 1) * d, K * (K - 1) // 2, ours_batch(n, d, K), 1 if K == 2 else K
    if nnz is not None and D > D_CHOLESKY:                 # another shape of the curvature: residuals, back-projections, dense updates, small matrices
        return reads * 4.0 * nnz * K, 0.0, reads * K * d * (n / min(n, 128) * 12.0 + 160.0)
    pay, share, first = max(1, round(n / (REFRESH[D > n] * b))), min(1.0, max(SHARE, PAY * D / n)), min(n, max(b, 2 * d))
    grads = max(0.0, reads - first / n) / (1 + 0.6 * share)      # not every weight allowed is paid
    updates = grads * n / b
    payments = updates / pay + math.log2(1 + min(pay, updates))
    rows, gram = grads * n * (k * (2.0 * d + 16) + 20 + 3 * P) + updates * 24.0 * k * d + 3.0 * n * min(updates, 50 * grads), (first + 0.6 * share * grads * n) * (0.5 * d * (d + 1) + 3 * d)
    if D <= D_CHOLESKY:
        return rows, gram + payments * D * D * (D / 6.0 + 0.5), updates * (D * D + k * d * d) + payments * D * D
    return rows, gram + payments * k * d ** 3 / 6.0, updates * (CG_STEPS * (P + k) * d * d + k * d * d) + payments * P * d * d


def matrix_memory(n, d, K, nnz=None):
    """Bytes beyond the data: table of the rows, rows that wait for their payment, matrices (the data are stored dense when they are sparse and D is at most 1,024)."""
    D, P, b, k = (K - 1) * d, K * (K - 1) // 2, ours_batch(n, d, K), 1 if K == 2 else K
    if nnz is not None and D > D_CHOLESKY:
        return 8.0 * (2 * n * K + 13 * K * d + 4 * n)
    r, pay, (p, q) = 8 * ((d + 7) // 8), max(1, round(n / (REFRESH[D > n] * b))), (1, 8) if K == 2 else (8 * ((P + 7) // 8), 24 * ((K + 8) // 8))
    square = 8.0 * r * r
    matrices = square * ((1 if K == 2 else P) * 1.5 + k * (0.5 if r <= 1024 else 1.0) + 2) if D > D_CHOLESKY else square * (2 if K == 2 else 3) + 8.0 * D * D * (1 if K == 2 else 2)
    return n * (4.0 * (q + (p if K > 2 else 0)) + 90) + 84.0 * min(n, pay * b) * p + matrices + 8.0 * r * (300 + 21 * k) + (8.0 * n * d if nnz is not None else 0.0)


def matrix_bytes(d, K, sparse=False):
    return 0.0 if sparse else 8.0 * (K * (K - 1) // 2) * d * d


def alone(d, K, sparse=False):
    return matrix_bytes(d, K, sparse) > MATRIX_LIMIT


# ------------------------------------------------------------------ Adam
def ops_adam(n, d, K, b=128, nnz=None):
    k, cells = (1 if K == 2 else K), (n * d if nnz is None else nnz)
    return 2.0 * k * cells + 2.0 * n * k + -(-n // min(b, n)) * k * d * 10.0


# ------------------------------------------------------------------ seconds and memory, rough
def pass_seconds(n, d, K, b=128, nnz=None, method="ct_adam12"):
    """b: the batch of the problem, without effect on our methods (the signature is common to the callers)."""
    k = 1 if K == 2 else K
    if method in ("grit", "grit_ramp", "grit_ref"):
        if method != "grit_ramp" and grit_engine(n, d, K, nnz) != "ramp":
            s = grit_work(n, d, K, 1.0, nnz) / 5e9 + 5e-8 * n    # rough: products of matrices and factorizations
            return s if method == "grit" else 3.0 * s + GRIT_REF * n
        row = d if nnz is None else 5.0 * nnz / n           # a sparse entry counts for five dense ones (address, no vector instructions)
        a, c, e, m = GRIT_VISIT
        s = 1e-9 * (n * (a + c * k + e * k * row + (m * row if 4 * n * row > GRIT_CACHE else 0.0)) + (0.0 if nnz is None else 8.0 * e * k * d))
        return 3.0 * s + GRIT_REF * n if method == "grit_ref" else s
    if nnz is not None and (K - 1) * d > D_CHOLESKY:       # numpy in both programs
        return 2e-8 * nnz * K + n / 128 * (2e-3 + 1.2e-8 * K * d)
    rows, matrix, vector = matrix_work(n, d, K, 11.0)
    s = (rows / 4e9 + matrix / 2e10 + vector / 4e9) / 11.0 + n * (4e-8 + 1.4e-9 * K * K)
    return s if method == "ct_adam12" else NUMPY * s + NUMPY_UPDATE * n / ours_batch(n, d, K)


def compiled_seconds(n, d, K, b=128, nnz=None, method="grit"):
    return pass_seconds(n, d, K, b, nnz, method)


def run_limit(n, d, K, b=128, nnz=None):
    return SLOW_RUN_SECONDS if pass_seconds(n, d, K, b, nnz) > SLOW_PASS else RUN_SECONDS


def memory_bytes(method, n, d, K, nnz=None):
    """What python and its libraries keep is counted for ct_adam12, whose processes are the largest."""
    return grit_memory(n, d, K, nnz) if method.startswith("grit") else 3e8 + matrix_memory(n, d, K, nnz)
