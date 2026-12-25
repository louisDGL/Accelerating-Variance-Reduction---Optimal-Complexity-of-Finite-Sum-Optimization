"""Rules that depend on the sizes (n, d, K, b) only, fixed with the freeze and the same for every method: one place for suite.py, timing.py, blocks.py and stats.py.

ops_ours(n, d, K, b)      multiplications of one ordinary pass (the second one, say) of our method, ct_adam12: gradients, payment of the curvature, matrices of the step,
                          solves, updates. A count from the text of the method, not a measure; the first pass and the reads repeated differ. TO REVISE AT THE FREEZE if
                          the first pass or the batch rule change: `ours_batch` and `SHARE` are the only places
ops_adam(n, d, K, b)      the same for Adam (cadam.ops)
pass_seconds              rough seconds of one pass of our method in numpy on one core (fit on opened problems, `RATE`): used by the limits and by the plan, never by a result
run_limit                 seconds after which a run is stopped, of every method: 300, and 3,600 where one pass of our method costs more than 5 s
alone                     one process per machine: the matrices of our method exceed 2 GB (K(K-1)/2 d^2 numbers of 8 bytes)
cost_ratio                the first declared grouping of the design, Section 7: ops_ours / ops_adam at the batch of the source, three classes, LIMITS"""

RUN_SECONDS, SLOW_RUN_SECONDS, SLOW_PASS = 300.0, 3600.0, 5.0
MATRIX_LIMIT = 2e9                                        # bytes
D_CHOLESKY = 1024                                         # as in the method: above, conjugate gradients
LEAST_UPDATES, REFRESH, SHARE, PAY = 40, 10, 0.25, 10.0   # constants of the method: updates per pass, payments per pass, weights paid per row read
CG_STEPS = 4                                              # typical number of products per solve (opened problems with D > 1024)
RATE = {"rows": 1.0e9, "matrix": 1.4e10, "memory": 1.2e9, "update": 8e-4}      # multiplications per second of the three kinds of work, seconds per update
COST_RATIO_LIMITS = (10.0, 100.0)                         # classes "low", "middle", "high" of the cost ratio


def ours_batch(n, d, K, b=128):
    return min(n, max(min(b, n), min(n // LEAST_UPDATES, (K - 1) * d // 4)))


def payments(updates, n, b):
    """How many times the curvature is paid in `updates` updates: at updates 0, 1, 2, 4, ... then every `every` updates (second_moment of the method)."""
    every = max(1, round(n / (REFRESH * b)))
    k = at = 0
    while at < updates and at < every:
        k, at = k + 1, at + min(every, max(1, at))
    return k + max(0, -(-(updates - at) // every))


def own_work(n, d, K, b, updates, rows, cg=None, renewals=None):
    """Multiplications of our method outside the products with the data, after `updates` updates and `rows` rows read, dense shape, as the engine does them:
    {"matrix": products of matrices and factorizations, "memory": products of a matrix in memory and a vector}. b: its own batch; cg: products per solve, renewals: how
    often the K blocks are factorized (D > D_CHOLESKY). Per row: 6 numbers per pair of classes. An update: 8 K d for the moments, K d^2 for its length."""
    D, P, m = (K - 1) * d, K * (K - 1) // 2, payments(updates, n, b)
    out = {"matrix": 0.0, "memory": 6.0 * P * rows + updates * (8.0 * K * d + K * d * d) + m * P * d * d}
    if D <= D_CHOLESKY:
        out["matrix"] += m * ((K - 1) ** 2 * P * d * d + D ** 3 / 6.0)
        out["memory"] += updates * (D * D + 2.0 * K * (K - 1) * d)
    else:
        cg, renewals = CG_STEPS if cg is None else cg, m if renewals is None else renewals
        out["matrix"] += renewals * K * (d ** 3 / 6.0 + (d ** 3 / 3.0 if d < 200 else 0.0))
        out["memory"] += m * P * d * d + updates * cg * (P + K) * d * d
    return out


def parts_ours(n, d, K, b=128, nnz=None):
    """{kind of work: multiplications of one ordinary pass}. nnz: nonzero numbers of the data (sparse shape: the matrices are not formed; rough)."""
    D, B = (K - 1) * d, ours_batch(n, d, K, b)
    u, cells = n / B, n * d if nnz is None else nnz
    if nnz is not None:
        return {"rows": 3.0 * K * cells, "matrix": 0.0, "memory": 8.0 * u * K * d + u * CG_STEPS * 2.0 * nnz * K / REFRESH, "updates": u}
    many = 50                                              # a mean over 50 passes: without the more frequent payments of the start
    own = {k: v / many for k, v in own_work(n, d, K, B, int(many * u), many * n).items()}
    paid = min(1.0, max(SHARE, PAY * D / n))               # weights paid per row: at most this
    return {"rows": 3.0 * K * cells, "matrix": own["matrix"] + paid * n * d * d, "memory": own["memory"], "updates": u}


def ops_ours(n, d, K, b=128, nnz=None):
    p = parts_ours(n, d, K, b, nnz)
    return p["rows"] + p["matrix"] + p["memory"]


def ops_adam(n, d, K, b=128, nnz=None):
    k, cells = (1 if K == 2 else K), (n * d if nnz is None else nnz)
    return 2.0 * k * cells + 2.0 * n * k + -(-n // min(b, n)) * k * d * 10.0


def pass_seconds(n, d, K, b=128, nnz=None):
    p = parts_ours(n, d, K, b, nnz)
    return sum(p[k] / RATE[k] for k in ("rows", "matrix", "memory")) + p["updates"] * RATE["update"]


def run_limit(n, d, K, b=128, nnz=None):
    return SLOW_RUN_SECONDS if pass_seconds(n, d, K, b, nnz) > SLOW_PASS else RUN_SECONDS


def matrix_bytes(d, K, sparse=False):
    return 0.0 if sparse else 8.0 * (K * (K - 1) // 2) * d * d


def alone(d, K, sparse=False):
    return matrix_bytes(d, K, sparse) > MATRIX_LIMIT


def cost_ratio(n, d, K, b=128, nnz=None):
    """(ratio, class)"""
    r = ops_ours(n, d, K, b, nnz) / ops_adam(n, d, K, b, nnz)
    return r, ("low", "middle", "high")[(r > COST_RATIO_LIMITS[0]) + (r > COST_RATIO_LIMITS[1])]
