"""Engine of the second-round design "adam_matrix", second version (_amat.py plus three switches; not a method file):
Adam with switches on its three recurrences. New in this file (everything else is _amat.py, unchanged):

  imp_share  (a table, order "rr") c > 0: once the table is complete, every batch is b_perm rows of the permutation
           plus b_imp independent draws from p_i = (1 - law_floor) a_i/sum(a) + law_floor/n,
           a_i = (kappa_i + law_lip mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point of row i;
           b_imp = round(b c psi), psi = 1 - (mean |x|^2)^2 / mean |x|^4 (0 for rows of equal norm), b_perm = b - b_imp.
           Every draw j carries the weight 1/(n Q_j), Q_j = (b_perm/b) 1[j not visited in this pass]/u + (b_imp/b) p_j
           (u = rows not yet visited): the density of the mixture actually sampled, so that the correction is
           unbiased for (1/n) sum_i (new_i - old_i) x_i^T over ALL rows; with b_imp = 0 it is the weight (n - pos)/n
           of `permw`. The law, its constants (0.5, 0.1, 1) and psi are those of the engine _curv.py of the lineage
           design_adam_curv (its order "strat"), taken as they are. During the first pass the batches are the
           b_perm rows of the permutation alone. |x_i|^2: prob.feature_stats (no charge, its time is counted).
  full_max   cls "blocks", K > 2 and K d <= full_max: V is ONE K d x K d matrix, the exponential average of the full
           Fisher matrix (the Hessian of the data term), instead of its K class blocks. It is fed in the edge form:
           diag(p) - p p^T = sum_{a != c} (1/2) p_a p_c (e_a - e_c)(e_a - e_c)^T (identity of the lineage cheapcurv,
           proved in its note), sampled with ONE ordered pair (a, c) per row, drawn with probability p_a p_c / kappa_i
           (a row of the current batch is first kept with probability kappa_i): the term of a row is
           (1/2) (e_a - e_c)(e_a - e_c)^T (x) x_i x_i^T, unbiased for its Fisher matrix and positive semi-definite.
           One call of prob.weighted_gram per pair of classes present, on the rows that drew it: at most b/n matrix
           passes per feed in all (K b/n for the class blocks). Rows: the current batch in the first pass, then b
           draws from the table in proportion to kappa_i (`tabw`). Step: vec(m) (V + delta I)^-1,
           delta = lam + rho trace(V)/((K - 1) d); memory rule with (K - 1) d in the place of d.

New in this file with respect to _am_fis4.py (fifth version):

  dexact     True (same conditions as dfloor, which it replaces): when the metric is formed, the sampled matrix V is
           rescaled on both sides by a diagonal matrix so that its diagonal is the EXACT diagonal of the Fisher
           matrix at the table points (Dg of `dfloor`, kept for free): V <- S V S, S_jj = sqrt(Dg_j / V_jj) (a
           coordinate that the sampled rows never saw gets the diagonal entry Dg_j). A congruence: V stays positive
           semi-definite; the correlations come from the sampled rows, the variances are exact.

New in _am_fis4.py with respect to _am_fis3.py (fourth version):

  imp_unvis  True (with imp_share): the b_imp importance draws are taken among the rows NOT YET VISITED by the
           permutation in the current pass (the law p_i restricted to them), and the weight of a row j of the batch
           is 1/(n Q_j) with Q_j = (b_perm/b)/u + (b_imp/b) p_j / (sum of p over the unvisited rows). The correction
           is then an estimate of (1/n) sum over the unvisited rows of (new_i - old_i) x_i^T, the target of `permw`
           (the rows already visited in this pass enter through the table mean only), with weights that stay of
           order one. With the draws among all rows (imp_unvis False, the law of _curv.py) a visited row has
           Q_j = (b_imp/b) p_j only, i.e. a weight b/b_imp times that of a permutation row: 18 for b_imp = 7.
  imp_min    c: the importance part is used only when it is at least the share c of the batch (b_imp >= c b); below,
           b_imp = 0 and the batch is the plain permutation with the weight of `permw`. Reason: a row already
           visited in the pass is reached by the importance draws only, with a weight b/b_imp times that of a
           permutation row; for a small b_imp this is noise (mnist, b_imp = 7: 11.5 against 9.3 passes without).
  vlaw "norm" (table complete; any batch law): the b rows of S_t are drawn from the table with probability
           proportional to w_i (|x_i|^2 + mean |x|^2), w_i the curvature weight of the row in the matrix fed (kappa_i,
           or 2 p_ik (1 - p_ik) for block k), each with the weight (sum_j w_j (|x_j|^2 + mean)/n) / (|x_i|^2 + mean) / b:
           unbiased for (1/n) sum_i w_i x_i x_i^T, weights bounded, and for rows of equal norm exactly the draws in
           proportion to w_i of `tabw`. (vlaw True: the draws from the law of the batches, of _am_fis3.py.)

New in _am_fis3.py with respect to _am_fis2.py (third version):

  dfloor     c > 0 (a table, matrix shapes of the fast path): the exact diagonal of the Fisher matrix at the table
           points, Dg[k, j] = (1/n) sum_i p_ik (1 - p_ik) x_ij^2, is kept up to date with every row written
           (prob.backproject(squared=True) on rows already loaded: no charge), starting from its value at W_0
           (p = 1/K; column mean squares from prob.feature_stats). When the metric is formed, the diagonal of V is
           not allowed below c times that exact diagonal: it covers the coordinates that the sampled rows of V do not
           see (rare features). Device and value 0.5 of the engine _curv.py (lineage design_adam_curv, `diag_floor`).
  vlaw       True (with imp_share, once the table is complete): the b rows of each S_t are drawn from the law p_i of
           the batches (above) instead of the law proportional to the curvature weight alone, and each draw carries
           the weight (curvature weight of the row)/(n p_i): still unbiased for the Fisher matrix at the table
           points, and the rows of large norm (the directions that few rows carry) are seen more often. The engine
           _curv.py draws its curvature rows from a law of the same family.
  stat "tfisher" (shape "diag"): S_t = Dg above plus lam: the exact diagonal of the Hessian at the table points
           (no sampling, no charge). With eps_rel True the eps of the diagonal step is rho times the mean of the
           denominator (rho = cfg["rho"]): the same tuned damping as for the matrix shapes.
  est "zero"  the table starts at zero (R = 0, table mean 0) and the table estimator is used from the first update
           (with permw: table mean of the visited rows + the share of unvisited rows times the minibatch gradient);
           no minibatch phase, no pass before the first update. The estimator of adam_visit (lineage
           design_adam_sparse) and, without its burn-in, of adam_curv_psi.

Docstring of _amat.py:
Adam with switches on its three recurrences.

    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    V_t = beta2 V_{t-1} + (1 - beta2) S_t          (on the updates where S_t is computed; V_t = V_{t-1} otherwise)
    W_{t+1} = W_t - lr_t P(V_t) m_t

With the DEFAULTS below the function `run_amat` is plain minibatch Adam, the arithmetic of adam/bench/methods/adam.py
(checked numerically: adam/dev2/design_adam_matrix/check_adam.py). Each switch changes one thing:

  est      what g_t is. "minibatch": the gradient of F on the batch (Adam). "saga": the table estimator of
           core.saga_run, table filled at W_0 (one pass before the first update). "lazy": the table is filled
           during the first pass (order "rr" required: every row is visited once), g_t is the minibatch gradient
           while the table is incomplete and the SAGA estimator afterwards; no pass is spent before the first update.
  order    "iid" (the common stream of the harness) or "rr" (a fresh permutation per pass).
  permw    order "rr" with a table: True weights the correction of the table estimator by the fraction of the pass
           that is left, g_t = Gbar + lam W + ((n - pos)/n) (cur - old)^T X_B / |B|, pos = rows already visited in
           this pass. Given the past, the batch of a permutation pass is uniform over the n - pos rows not yet
           visited, so this is (1/n) [sum over the visited rows of their table gradients + sum over the others of
           their current gradients] in conditional expectation; with the weight 1 of SAGA the correction of the
           rows not yet visited is counted n/(n - pos) times.
  shape    shape of V. "diag": one number per entry of W (Adam). "kron": a pair of accumulators (A, C), A of size
           d x d (feature side) and C of size K x K (class side); the step is taken in the eigenbasis of the pair,
           W <- W - lr_t U [ (U^T m Q) / (c_k a_j + delta)^expo ] Q^T, A = Q diag(a) Q^T, C = U diag(c) U^T.
  stat     what S_t is. "grad2": squares of the estimator g_t (diag: g_t o g_t, Adam; kron: A <- g_t^T g_t and
           C <- g_t g_t^T / ||g_t||^2). "fisher": the second moment of the PER-SAMPLE gradients r_i x_i^T of the
           batch, the label being averaged under the model (the Fisher matrix of the batch, which for the softmax
           loss is its Hessian):  diag: (1/b) sum_i p_ik (1 - p_ik) x_ij^2 (no charge: prob.backproject, squared);
           kron: A <- (1/b) sum_i kappa_i x_i x_i^T, kappa_i = 1 - ||p_i||^2 (prob.weighted_gram: b/n matrix passes),
           C <- sum_i (diag(p_i) - p_i p_i^T) / sum_i kappa_i (K x K, no access to the features).
           For K = 2, C (x) A is exactly the Hessian of the data term on the batch.
  expo     exponent on V in the step: 0.5 (Adam) or 1.
  beta2 = "rule": beta2 = max(beta2_min, 1 - b/(win_rows d)): with one batch of b rows per update of V, the memory
           holds about win_rows * d rows.
  beta1, beta2, bias   memories and the bias corrections 1/(1 - beta^t) (for V: t = number of updates of V).
  eps      diag shape: added to sqrt(vhat) (Adam) or to vhat (expo 1).
  damping  kron shape: delta = lam + rho * mean(a) * sum(c)/(K - 1), rho = cfg["rho"] (lam: the ridge of F).
  sched    "harmonic": lr/(1 + t/t0), t0 = t0_passes * n/b updates (adam.py: t0_passes = 1); "geom": lr q^(t b/n);
           "const". With est "lazy" the schedule "two": lr/(1 + t/t0) with t0 = `t0_updates` while the table is
           incomplete (Robbins-Monro phase; lr replaced by the constant `lr1` when it is not None), then, with
           s the updates made since the table is complete, lr / (1 + s/T0) when the option T0 > 0 (updates), else lr * q^(passes since the table is complete) (q = cfg.get("q", 1)).
  gauge    project the step on 1^T S = 0 (softmax is invariant to W + 1 v^T).
  tau      kron shape: 0: no clipping. tau > 0: with D = P(V) m and nu^2 = <m, D> (expo 1: the squared norm of the
           step direction in the metric V + delta; expo 1/2: nu^2 = ||D||^2), the direction is D / sqrt(1 + nu^2/tau^2):
           the natural-gradient step when nu << tau, a step of length lr * tau in that metric when nu >> tau.
           It is Adam's map u -> u / sqrt(1 + u^2) applied to the whitened first moment, i.e. the second moment
           tau^2 (V + delta) + m m^T (its last term with no memory) with exponent 1/2 in the basis where V = I.
  beta2s   None: the clipping above. A number: nu^2 is replaced by the bias-corrected exponential average, with this
           memory, of <g_t, P(V) g_t>: a scalar second moment of the estimator in the basis where V = I (it contains
           the noise of g_t, as Adam's v does, and vanishes with the table estimator at the minimizer).
  tabw     (kron shape, fisher statistic, a table, cls "max" or "trace") True: once the table is complete, the b rows
           of S_t are drawn from the table with replacement in proportion to their stored weight w_i (the weight of
           each row is stored when the row is visited: n floats), and S_t = (sum_i w_i / n) * (1/b) sum over the
           draws of x x^T, unbiased for (1/n) sum_i w_i x_i x_i^T at the table's points; same charge (b/n matrix
           passes). While the table is incomplete S_t is the statistic of the current batch.
  taylor   (with permw, fast path) True adds to g_t the first-order correction of the rows already visited in this
           pass, (pos/n) Ct (W_t - Wbar) Ahat: Wbar the mean of the iterates at which they were visited, Ahat the
           bias-corrected A (no damping), Ct = I - 11^T/K for K = 2 and, for K > 2, the exponential average (memory
           beta2, bias-corrected) of sum_i (diag(p_i) - p_i p_i^T) / sum_i w_i over the batches that update V.
           No access to the data: the second moment is used as the curvature of the visited rows.
  snr      (fast path, beta2s a number) True: the direction is multiplied by min(1, <mhat, P mhat> / shat), shat the
           scalar second moment above: Adam's ratio mhat^2 / vhat, taken once in the basis where V = I instead of
           entry by entry. It is 1 when the estimator is steady over the memory of m and about (1 - beta1)/(1 + beta1)
           when it is noise.
  cls      class side of the kron shape. "kron": the accumulator C above. "max" / "trace": C is the fixed projector
           I - 11^T/K and the weight of row i in A is the largest eigenvalue ("max") or the trace ("trace") of
           diag(p_i) - p_i p_i^T, so that C (x) A is an upper bound of the Fisher matrix of the batch (equal for K = 2).
           "blocks" (fast path only): V is K matrices A_1..A_K of size d x d, one per class,
           A_k <- (1/b) sum_i 2 p_ik (1 - p_ik) x_i x_i^T: twice the class-diagonal blocks of the Fisher matrix.
           diag(p) - p p^T <= 2 diag(p_k (1 - p_k)) (both sides of the difference are diagonally dominant), so the
           block-diagonal matrix is an upper bound of the Fisher matrix; on the gauge subspace it is equal for
           K = 2 (the K blocks are then the same matrix and the code is that of "max"). Row k of the step is
           m_k (A_k + delta_k I)^-1, delta_k = lam + rho trace(A_k)/d; K calls of prob.weighted_gram per computed
           S_t (K b/n matrix passes). With tabw the b rows of block k are drawn from the table in proportion to
           2 p_ik (1 - p_ik) at the table's points (recomputed from the table: no stored weights). The correction
           `taylor` is row k: (pos/n) tayc (W_t - Wbar)_k A_k, projected on the gauge subspace.
  fast     True: when expo = 1 and cls is "max" or "trace" the step is computed as m (A + delta I)^-1 with one
           Cholesky factorization per update of V and one K x d times d x d product per update (the whitened first
           moment is carried by its own recurrence between two updates of V); False: the eigenbasis form above.
           Same iterates up to rounding (checked: work/check_fast.py).
  init_rows  kron shape: 0: V_0 = 0 with the bias correction (Adam). c > 0: V_0 is the fisher statistic at W_0 = 0
           (p_i = 1/K: the feature covariance times 1 - 1/K) on min(n, c d) rows drawn without replacement
           (prob.weighted_gram: that many rows / n matrix passes), and V has no bias correction.
  short    order "rr": the last block of a pass has n mod b < b rows; True multiplies its step by (rows / b).
  restart  (sched "two", order "rr") c > 0: once the table is complete, lr_t = lr / (1 + s / (c n/b)), s = updates
           made in the current permutation pass: a harmonic decay to lr/(1 + 1/c) restarted at each pass. Within a
           pass the noise of the table estimator is set by the previous pass (the table), not by the current
           iterate: large steps first, averaging afterwards.
  share    c > 0: the memory of each d x d matrix of V holds min(win_rows d, c n / (number of matrices)) rows instead
           of win_rows d, so that V costs at most about c matrix passes per pass (beta2 "rule" and `lag` use it).
  growth, cap_passes   when S_t is computed for the kron shape: at update t if t >= due; then
           due = min(max(t + 1, ceil(growth * (t + 1))), t + cap), cap = max(1, round(cap_passes * n/b)).
           growth = 1: every update. Option lag > 0: cap is also at most lag * n / (win_rows * d) updates, so that
           the memory of V under the rule beta2 = "rule" (win_rows * d rows) spans about `lag` passes.

A cfg key starting with "_" overrides an option (ablations only), as in _wcs.py.
Charges: gradients through prob.residuals (and one pass for est "saga"); matrix passes through prob.weighted_gram
only (b/n per computed S_t of the kron-fisher statistic). The eigendecompositions cost seconds, counted in the loop.
"""
import math
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULTS = {"est": "minibatch", "order": "iid", "shape": "diag", "stat": "grad2", "expo": 0.5,
            "beta1": 0.9, "beta2": 0.999, "bias": True, "eps": 1e-8,
            "sched": "harmonic", "t0_passes": 1.0, "t0_updates": 8.0, "gauge": False,
            "growth": 1.0, "cap_passes": 1.0, "short": False, "lr1": None, "init_rows": 0, "tau": 0.0,
            "cls": "kron", "beta2s": None, "T0": 0.0, "win_rows": 20.0, "beta2_min": 0.5, "fast": True,
            "snr": False, "permw": False, "taylor": False, "lag": 0.0, "tabw": False, "tayc": 1.0, "restart": 0.0, "share": 0.0,
            "imp_share": 0.0, "law_floor": 0.1, "law_lip": 1.0, "full_max": 0, "dfloor": 0.0, "eps_rel": False, "vlaw": False, "imp_unvis": False, "imp_min": 0.0, "dexact": False}
LAST = {}


def options(fixed, cfg):
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_am_fis5: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_am_fis5: unknown override {k!r}")
            o[k[1:]] = v
    if o["est"] not in ("minibatch", "saga", "lazy", "zero") or o["order"] not in ("iid", "rr") \
            or o["shape"] not in ("diag", "kron") or o["stat"] not in ("grad2", "fisher", "tfisher") \
            or o["sched"] not in ("harmonic", "geom", "const", "two"):
        raise KeyError(f"_am_fis5: bad options {o}")
    if o["est"] in ("lazy", "zero") and o["order"] != "rr":
        raise KeyError("_am_fis5: est 'lazy' needs order 'rr' (every row visited once in the first pass)")
    return o


def row_weights(Pm, cls):
    """Weight of each row in the feature-side statistic: trace ("trace", and K = 2) or largest eigenvalue ("max")
    of diag(p_i) - p_i p_i^T."""
    K = Pm.shape[1]
    if cls == "trace" or K == 2:
        return np.maximum(1.0 - np.einsum("ij,ij->i", Pm, Pm), 0.0)
    Ci = -Pm[:, :, None] * Pm[:, None, :]
    Ci[:, np.arange(K), np.arange(K)] += Pm
    return np.maximum(np.linalg.eigvalsh(Ci)[:, -1], 0.0)


def run_amat(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr0 = float(cfg["lr"])
    q = float(cfg.get("q", 1.0))
    rho = float(cfg.get("rho", 0.0))
    full = o["cls"] == "blocks" and K > 2 and K * d <= int(o["full_max"])   # one K d x K d matrix (edge form)
    nblk = K if (o["cls"] == "blocks" and K > 2 and not full) else 1  # number of matrices in V
    rmem = float(o["win_rows"]) * ((K - 1) * d if full else d)        # rows held by the memory of each matrix
    if o["share"]:                                      # at most share * n rows per pass for the whole of V
        rmem = min(rmem, float(o["share"]) * n / nblk)
    if o["beta2"] == "rule":                            # memory long enough to hold about rmem rows
        o["beta2"] = max(float(o["beta2_min"]), 1.0 - b / rmem)
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), float(o["eps"]), float(o["expo"])
    est, shape, stat, sched = o["est"], o["shape"], o["stat"], o["sched"]
    t0 = float(o["t0_passes"]) * n / b
    t0u = float(o["t0_updates"])
    lr1 = lr0 if o["lr1"] is None else float(o["lr1"])
    tau = float(o["tau"]) if o["tau"] else 0.0
    cls = o["cls"]
    if cls == "blocks" and K == 2:                      # two equal blocks: the form "max" (trace = 2 p (1 - p))
        cls = "max"
    if full:
        cls = "full"
    blocks = cls == "blocks"
    tayc = float(o["tayc"])
    restart = float(o["restart"])
    b2s = None if o["beta2s"] is None else float(o["beta2s"])
    sg = 0.0
    T0 = float(o["T0"]) if o["T0"] else 0.0
    if "T" in cfg:                                      # tuned half-life of the harmonic cooldown, in passes
        T0 = float(cfg["T"]) * n / b
    snr = bool(o["snr"])
    permw = bool(o["permw"]) and o["order"] == "rr"
    pos = 0
    taylor = bool(o["taylor"]) and permw
    Ahat, Ct, Wsum = None, np.eye(prob.K) - 1.0 / prob.K, np.zeros((prob.K, prob.d))
    Cacc, Cn = np.zeros((prob.K, prob.K)), 0
    fast = bool(o["fast"]) and shape == "kron" and expo == 1.0 and cls != "kron"
    if (blocks or full) and not fast:
        raise KeyError("_am_fis5: cls 'blocks' needs the kron shape with expo 1 and fast True")
    if full and (o["stat"] != "fisher" or o["taylor"] or not o["init_rows"]):
        raise KeyError("_am_fis5: the full matrix needs stat 'fisher', init_rows > 0 and taylor False")
    cap = max(1, int(round(float(o["cap_passes"]) * n / b)))
    if o["lag"]:                                        # the memory of V (win_rows * d rows) spans `lag` passes
        cap = max(1, min(cap, int(round(float(o["lag"]) * n / rmem))))
    growth = float(o["growth"])

    W = np.zeros((K, d))
    table = est in ("saga", "lazy", "zero")
    R = Gbar = None
    filled, seen, t_fill = False, 0, 0
    mem = 2 * W.size
    if est == "saga":
        R = prob.full_residuals(W)
        Gbar = prob.full_backproject(R) / n
        filled = True
    elif est in ("lazy", "zero"):
        R = np.zeros((n, K))
        Gbar = np.zeros((K, d))
        filled = est == "zero"                          # "zero": the table estimator from the first update
    complete = est == "saga"                            # every row of the table has been written
    if table:
        mem += n * K + K * d
    m = np.zeros_like(W)
    if shape == "diag":
        v = np.zeros_like(W)
    else:
        A, C = np.zeros((d, d)), np.zeros((K, K))
        U = Q = den = None
        nref, due = 0, 0
        s0 = int(min(n, float(o["init_rows"]) * d)) if o["init_rows"] else 0
        if s0:                                          # V_0: the Fisher statistic at W_0 = 0 on s0 rows (p_i = 1/K)
            rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
            rows0 = None if s0 >= n else np.sort(rng.choice(n, s0, replace=False))
            A += (1.0 - 1.0 / K) * prob.weighted_gram(rows0) / s0          # s0/n matrix passes
            C += (np.eye(K) - 1.0 / K) / max(K - 1, 1)
        if blocks:                                      # K blocks; at W_0 they are equal: 2 (1/K)(1 - 1/K) covariance
            Ak = np.zeros((K, d, d))
            if s0:
                Ak += (2.0 / K) * A[None, :, :]
            mem += 2 * K * d * d                        # the blocks and their damped inverses
        if full:                                        # at W_0: (diag(1/K) - 11^T/K^2) (x) covariance
            AF = np.kron((np.eye(K) - 1.0 / K) / K, A / (1.0 - 1.0 / K)) if s0 else np.zeros((K * d, K * d))
            mem += 2 * (K * d) ** 2
        if cls != "kron":
            C = np.eye(K) - 1.0 / K                     # the projector on the gauge subspace, not accumulated
        mem += 2 * d * d + 2 * K * K + K * d - W.size
    if shape == "kron":
        mem += d * d + 2 * K * d                        # Ahat, the whitened first moment, the sum of the iterates
    wtab = None
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    if shape == "kron" and stat == "fisher" and o["tabw"] and table and cls != "kron" and not blocks:
        wtab = np.zeros(n)
        mem += n
    tabw_blocks = blocks and bool(o["tabw"]) and table and stat == "fisher"
    # ---- batch law: permutation part plus importance part (imp_share)
    strat, b_imp, b_perm = False, 0, b
    if float(o["imp_share"]) > 0.0 and table and o["order"] == "rr":
        if taylor or not permw:
            raise KeyError("_am_fis5: imp_share needs permw True and taylor False")
        rows2 = prob.feature_stats()[0]                 # |x_i|^2 (no gradient charge; its time is counted)
        m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
        psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        b_imp = int(round(b * float(o["imp_share"]) * psi))
        if b_imp < float(o["imp_min"]) * b:
            b_imp = 0
        strat = b_imp > 0
        b_perm = b - b_imp
    vnorm = o["vlaw"] == "norm" and table and shape == "kron" and stat == "fisher" and bool(o["tabw"])
    if vnorm:
        if not (float(o["imp_share"]) > 0.0 and table and o["order"] == "rr"):
            rows2 = prob.feature_stats()[0]
        rnorm = rows2 + float(rows2.mean())             # |x_i|^2 + mean |x|^2
        mem += n
    vplaw = o["vlaw"] is True
    kap = vis = plaw = Claw = None
    if strat or full:
        kap = np.full(n, 1.0 - 1.0 / K)                 # kappa_i = 1 - |p_i|^2 at the table point of row i
        mem += n
    if strat:
        vis = np.zeros(n, dtype=bool)                   # rows of the current permutation already visited
        law_every = max(1, round(n / (20 * b)))
        law_floor, law_lip = float(o["law_floor"]), float(o["law_lip"])
        rng_b = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3])
        mem += 3 * n
    t_law = 0
    dfl = float(o["dfloor"]) if (shape == "kron" and fast and table and stat == "fisher"
                                 and (K == 2 or cls in ("trace", "blocks", "full"))) else 0.0
    dex = bool(o["dexact"]) and shape == "kron" and fast and table and stat == "fisher" \
        and (K == 2 or cls in ("trace", "blocks", "full"))
    if dex:
        dfl = 1.0                                       # switches the bookkeeping of Dg on
    Dg = written = None
    w0 = (1.0 / K) * (1.0 - 1.0 / K)
    if table and (dfl or (shape == "diag" and stat == "tfisher")):
        cols = prob.feature_stats()[1]                  # column root mean squares (no gradient charge)
        Dg = np.tile(w0 * cols * cols, (K, 1))          # exact diagonal of the Fisher matrix at W_0
        written = np.zeros(n, dtype=bool)
        if est == "saga":
            written[:] = True
        mem += K * d + n
    if shape == "diag" and stat == "tfisher" and Dg is None:
        raise KeyError("_am_fis5: stat 'tfisher' needs a table")

    def floor_diag(Ah, target):
        """In place: the diagonal of Ah is raised to dfl * target where it is below."""
        ii = np.diag_indices(Ah.shape[0])
        if dex:                                         # V <- S V S with the exact diagonal
            tg, dd = np.maximum(target, 0.0), Ah[ii].copy()
            sc = np.ones_like(dd)
            ok = dd > 0.0
            sc[ok] = np.sqrt(tg[ok] / dd[ok])
            Ah *= sc[:, None]
            Ah *= sc[None, :]
            Ah[ii] = tg
            return
        Ah[ii] += np.maximum(dfl * np.maximum(target, 0.0) - Ah[ii], 0.0)

    def feed_pairs(rows, Pr, wrow, thin):
        """AF += sum over the rows of wrow_i (1/2)(e_a - e_c)(e_a - e_c)^T (x) x_i x_i^T, one ordered pair (a, c) per
        row drawn with probability p_a p_c / kappa_i; thin: the row is first kept with probability kappa_i."""
        qa = Pr * (1.0 - Pr)
        ca = np.cumsum(qa, axis=1)
        ok = ca[:, -1] > 0.0
        if thin:
            kp = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
            ok &= rng.random(len(rows)) < kp
        a = np.minimum((ca < (rng.random(len(rows)) * ca[:, -1])[:, None]).sum(axis=1), K - 1)
        P2 = np.array(Pr, copy=True)
        P2[np.arange(len(rows)), a] = 0.0
        cc = np.cumsum(P2, axis=1)
        ok &= cc[:, -1] > 0.0
        c = np.minimum((cc < (rng.random(len(rows)) * cc[:, -1])[:, None]).sum(axis=1), K - 1)
        ok &= a != c
        lo, hi = np.minimum(a, c), np.maximum(a, c)
        key = lo * K + hi
        A4 = AF.reshape(K, d, K, d)
        for kk in np.unique(key[ok]):
            sel = np.flatnonzero(ok & (key == kk))
            G = prob.weighted_gram(rows[sel], 0.5 * wrow[sel])       # len(sel)/n matrix passes
            i, j = int(kk) // K, int(kk) % K
            A4[i, :, i, :] += G
            A4[j, :, j, :] += G
            A4[i, :, j, :] -= G
            A4[j, :, i, :] -= G

    def apply(Pi, M):
        """Row-vector product with the inverse metric: one matrix, K class blocks or the full K d x K d matrix."""
        if full:
            return (M.reshape(-1) @ Pi).reshape(K, d)
        return np.matmul(M[:, None, :], Pi)[:, 0, :] if blocks else M @ Pi

    rec.note_memory(mem)
    stream = core.batches(prob, seed, b_perm, o["order"])
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    remean = cfg.get("remean", True)
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = npart = len(idx)
        pos_before = pos
        coef = None
        if strat and filled:                            # permutation part plus b_imp importance draws
            if t_law % law_every == 0:
                a_law = (kap + law_lip * float(kap.mean())) * rows2
                sa = float(a_law.sum())
                plaw = np.full(n, 1.0 / n) if not sa > 0 else law_floor / n + a_law * ((1.0 - law_floor) / sa)
                Claw = np.cumsum(plaw)
            t_law += 1
            nb = npart + b_imp
            if o["imp_unvis"]:                          # draws among the rows not yet visited in this pass
                Cu = np.cumsum(plaw * (~vis))
                draws = np.minimum(np.searchsorted(Cu, rng_b.random(b_imp) * Cu[-1], side="right"), n - 1)
                rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
                Qd = (npart / nb) / (n - pos) + (b_imp / nb) * plaw[rows_b] / Cu[-1]
            else:
                draws = np.minimum(np.searchsorted(Claw, rng_b.random(b_imp) * Claw[-1], side="right"), n - 1)
                rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
                Qd = (npart / nb) * (~vis[rows_b]) / (n - pos) + (b_imp / nb) * plaw[rows_b]
            coef = cnt / (n * Qd)                       # weight of each distinct row: draws / (n * mixture density)
            vis[idx] = True
            idx = rows_b
        cur = prob.residuals(W, idx)                    # one gradient per distinct row, charged
        if Dg is not None:                              # exact Fisher diagonal at the table points (no charge)
            Pn = prob.probabilities(cur, idx)
            Po = prob.probabilities(R[idx], idx)
            wo = np.where(written[idx][:, None], Po * (1.0 - Po), w0)
            Dg += prob.backproject(Pn * (1.0 - Pn) - wo, idx, squared=True) / n
            written[idx] = True
        if est == "minibatch":
            g = prob.backproject(cur, idx) / nb + lam * W
        elif filled and coef is not None:               # weighted estimator and unweighted table update at once
            Dl = cur - R[idx]
            both = prob.backproject(np.hstack([Dl * coef[:, None], Dl]), idx)
            g = Gbar + lam * W + both[:K] / nb
            dl = both[K:]
            pos += npart
            if pos >= n:
                pos = 0
                vis[:] = False
            Gbar += dl / n
            R[idx] = cur
            seen += 0 if complete else npart
        elif filled:
            dl = prob.backproject(cur - R[idx], idx)
            if permw:                                   # permutation order: the batch is drawn from the rows not yet
                g = Gbar + lam * W + ((n - pos) / n) * dl / nb    # visited in this pass (n - pos of them)
                if taylor and pos and blocks:
                    tc = np.matmul((W - Wsum / pos)[:, None, :], Ak)[:, 0, :]
                    g += (pos / n) * tayc * core.gauge(tc)
                elif taylor and pos and Ahat is not None:  # visited rows: first-order correction of their staleness
                    g += (pos / n) * (Ct @ (W - Wsum / pos) @ Ahat)
                if taylor:
                    Wsum += nb * W
                pos += nb
                if pos >= n:
                    pos = 0
                    if taylor:
                        Wsum[...] = 0.0
            else:
                g = Gbar + lam * W + dl / nb
                pos = (pos + nb) % n if o["order"] == "rr" else 0
            Gbar += dl / n
            R[idx] = cur
            seen += 0 if complete else nb
        else:                                           # lazy table, first pass: Adam's minibatch gradient
            dl = prob.backproject(cur, idx)
            g = dl / nb + lam * W
            Gbar += dl / n
            R[idx] = cur
            seen += nb
        if wtab is not None and table:
            wtab[idx] = row_weights(prob.probabilities(cur, idx), cls)
        if kap is not None and table:
            Pk = prob.probabilities(cur, idx)
            kap[idx] = np.maximum(1.0 - np.einsum("ij,ij->i", Pk, Pk), 0.0)
        # ---- step size (t = updates already made)
        if sched == "harmonic":
            lr = lr0 / (1.0 + t / t0)
        elif sched == "geom":
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        elif sched == "const":
            lr = lr0
        else:                                           # "two"
            if filled:
                if restart:                             # harmonic decay restarted at each permutation pass
                    lr = lr0 / (1.0 + (pos_before / b) / (restart * n / b))
                elif T0:
                    lr = lr0 / (1.0 + (t - t_fill) / T0)
                else:
                    lr = lr0 * q ** ((t - t_fill) * b / n) if q != 1.0 else lr0
            else:
                lr = lr1 / (1.0 + t / t0u)
        if npart < b_perm and o["short"]:               # last block of a permutation pass: step in proportion
            lr *= npart / b_perm
        t += 1
        # ---- first moment
        m *= b1
        m += (1 - b1) * g
        # ---- second moment and direction
        if shape == "diag":
            v *= b2
            if stat == "grad2":
                v += (1 - b2) * g * g
            elif stat == "tfisher":
                v += (1 - b2) * (np.maximum(Dg, 0.0) + lam)
            else:
                Pm = prob.probabilities(cur, idx)
                v += (1 - b2) * (prob.backproject(Pm * (1.0 - Pm), idx, squared=True) / nb)
            num = m / (1 - b1 ** t) if o["bias"] else m
            vh = v / (1 - b2 ** t) if o["bias"] else v
            den = np.sqrt(vh) if expo == 0.5 else vh ** expo
            S = lr * num / (den + (rho * float(den.mean()) if o["eps_rel"] else eps))
        else:
            if stat == "grad2":                         # accumulate at every update, factorize when due
                A *= b2
                A += (1 - b2) * (g.T @ g)
                gg = g @ g.T
                C *= b2
                C += (1 - b2) * gg / max(float(np.trace(gg)), 1e-300)
                nref += 1
            if t - 1 >= due:
                if stat == "fisher" and full:           # the full Fisher matrix in the edge form, one pair per row
                    AF *= b2
                    if o["tabw"] and complete and vnorm:                # rows in proportion to kappa_i (|x_i|^2 + mean)
                        cum = np.cumsum(kap * rnorm)
                        if cum[-1] > 0.0:
                            draws = np.minimum(np.searchsorted(cum, rng.random(b) * cum[-1], side="right"), n - 1)
                            feed_pairs(draws, prob.probabilities(R[draws], draws),
                                       (1 - b2) * (cum[-1] / n) / (rnorm[draws] * b), False)
                    elif o["tabw"] and complete and vplaw and plaw is not None:   # rows drawn from the batch law
                        draws = np.minimum(np.searchsorted(Claw, rng.random(b) * Claw[-1], side="right"), n - 1)
                        feed_pairs(draws, prob.probabilities(R[draws], draws),
                                   (1 - b2) * kap[draws] / (n * plaw[draws] * b), False)
                    elif o["tabw"] and complete:        # b rows drawn from the table in proportion to kappa_i
                        cum = np.cumsum(kap)
                        if cum[-1] > 0.0:
                            draws = np.minimum(np.searchsorted(cum, rng.random(b) * cum[-1], side="right"), n - 1)
                            feed_pairs(draws, prob.probabilities(R[draws], draws),
                                       np.full(b, (1 - b2) * (cum[-1] / n) / b), False)
                    else:                               # rows of the current batch, with their weights
                        wr = np.full(len(idx), 1.0 / nb) if coef is None else coef / nb
                        feed_pairs(np.asarray(idx), prob.probabilities(cur, idx), (1 - b2) * wr, True)
                    nref += 1
                elif stat == "fisher" and blocks:
                    Ak *= b2
                    if tabw_blocks and complete:        # rows of block k drawn from the table in proportion to
                        Pall = prob.probabilities(R)    # 2 p_ik (1 - p_ik) at the table's points (no feature access)
                        Wall = 2.0 * Pall * (1.0 - Pall)
                        for k in range(K):
                            cum = np.cumsum(Wall[:, k])
                            if vnorm:                   # rows in proportion to w_ik (|x_i|^2 + mean)
                                cum = np.cumsum(Wall[:, k] * rnorm)
                                if cum[-1] > 0.0:
                                    draws = np.minimum(np.searchsorted(cum, rng.random(b) * cum[-1], side="right"), n - 1)
                                    Ak[k] += (1 - b2) * prob.weighted_gram(draws, (cum[-1] / n) / (rnorm[draws] * b))
                            elif vplaw and plaw is not None:       # rows drawn from the batch law, weighted
                                draws = np.minimum(np.searchsorted(Claw, rng.random(b) * Claw[-1], side="right"), n - 1)
                                Ak[k] += (1 - b2) * prob.weighted_gram(draws, Wall[draws, k] / (n * plaw[draws] * b))
                            elif cum[-1] > 0.0:
                                draws = np.minimum(np.searchsorted(cum, rng.random(nb) * cum[-1], side="right"), n - 1)
                                Ak[k] += (1 - b2) * ((cum[-1] / n) * prob.weighted_gram(draws) / nb)
                    else:
                        Pm = prob.probabilities(cur, idx)
                        wk = 2.0 * Pm * (1.0 - Pm)
                        if coef is not None:            # batch with importance draws: the weights of its rows
                            wk *= coef[:, None]
                        for k in range(K):
                            Ak[k] += (1 - b2) * (prob.weighted_gram(idx, wk[:, k]) / nb)
                    nref += 1
                elif stat == "fisher":
                    Pm = prob.probabilities(cur, idx)
                    if cls == "kron":
                        wgt = np.maximum(1.0 - np.einsum("ij,ij->i", Pm, Pm), 0.0)
                        C *= b2
                        C += (1 - b2) * ((np.diag(Pm.sum(axis=0)) - Pm.T @ Pm) / max(float(wgt.sum()), 1e-300))
                    else:
                        wgt = row_weights(Pm, cls)
                    A *= b2
                    if wtab is not None and complete and est != "minibatch" and vnorm:
                        cum = np.cumsum(wtab * rnorm)
                        draws = np.minimum(np.searchsorted(cum, rng.random(b) * cum[-1], side="right"), n - 1)
                        A += (1 - b2) * prob.weighted_gram(draws, (cum[-1] / n) / (rnorm[draws] * b))
                    elif wtab is not None and complete and est != "minibatch" and vplaw and plaw is not None:
                        draws = np.minimum(np.searchsorted(Claw, rng.random(b) * Claw[-1], side="right"), n - 1)
                        A += (1 - b2) * prob.weighted_gram(draws, wtab[draws] / (n * plaw[draws] * b))
                    elif wtab is not None and complete and est != "minibatch":
                        # rows drawn from the table in proportion to their stored weight (with replacement):
                        # (sum of the weights / n) * mean of x x^T over the draws is unbiased for (1/n) sum w_i x_i x_i^T
                        cum = np.cumsum(wtab)
                        draws = np.minimum(np.searchsorted(cum, rng.random(nb) * cum[-1], side="right"), n - 1)
                        A += (1 - b2) * ((cum[-1] / n) * prob.weighted_gram(draws) / nb)
                    else:
                        if coef is not None:            # batch with importance draws: the weights of its rows
                            wgt = wgt * coef
                        A += (1 - b2) * (prob.weighted_gram(idx, wgt) / nb)
                    nref += 1
                    if taylor and K > 2:                # class factor of the correction: mean C_i / mean weight
                        Cacc *= b2
                        Cacc += (1 - b2) * ((np.diag(Pm.sum(axis=0)) - Pm.T @ Pm) / max(float(wgt.sum()), 1e-300))
                        Cn += 1
                        Ct = Cacc / (1 - b2 ** Cn)
                corr = (1 - b2 ** nref) if (o["bias"] and not s0) else 1.0
                if full:                                # expo 1, one K d x K d inverse
                    if corr != 1.0:
                        raise KeyError("_am_fis5: the full matrix needs init_rows > 0 (no bias correction of V)")
                    Ah = AF.copy()
                    if dfl:
                        floor_diag(Ah, Dg.reshape(-1))
                    Ah[np.diag_indices(K * d)] += lam + rho * float(np.trace(Ah)) / ((K - 1) * d)
                    cf, info = sla.lapack.dpotrf(Ah, lower=1, overwrite_a=1)
                    if info:
                        raise np.linalg.LinAlgError("_am_fis5: matrix not positive definite")
                    Pi = sla.lapack.dpotri(cf, lower=1, overwrite_c=1)[0]
                    Pinv = np.tril(Pi) + np.tril(Pi, -1).T
                    Dm = apply(Pinv, m)
                elif blocks:                            # expo 1, one d x d inverse per class
                    if corr != 1.0:
                        raise KeyError("_am_fis5: cls 'blocks' needs init_rows > 0 (no bias correction of V)")
                    Pinv = np.empty((K, d, d))
                    for k in range(K):
                        Ah = Ak[k].copy()
                        if dfl:
                            floor_diag(Ah, 2.0 * Dg[k])
                        Ah[np.diag_indices(d)] += lam + rho * float(np.trace(Ah)) / d
                        cf, info = sla.lapack.dpotrf(Ah, lower=1, overwrite_a=1)
                        if info:
                            raise np.linalg.LinAlgError("_am_fis5: block not positive definite")
                        Pi = sla.lapack.dpotri(cf, lower=1, overwrite_c=1)[0]
                        Pinv[k] = np.tril(Pi) + np.tril(Pi, -1).T
                    Dm = np.matmul(m[:, None, :], Pinv)[:, 0, :]
                elif fast:                              # expo 1, class side = projector: one d x d inverse
                    Ah = A / corr
                    if dfl:
                        floor_diag(Ah, Dg.sum(axis=0))
                    if taylor:
                        Ahat = Ah.copy()
                    delta = lam + rho * float(np.trace(Ah)) / d
                    Ah[np.diag_indices(d)] += delta
                    Pinv = sla.cho_solve(sla.cho_factor(Ah, lower=True, overwrite_a=True, check_finite=False),
                                         np.eye(d), check_finite=False)
                    Dm = m @ Pinv
                else:
                    a, Q = np.linalg.eigh(A / corr)
                    c, U = np.linalg.eigh(C / corr if cls == "kron" else C)
                    a, c = np.maximum(a, 0.0), np.maximum(c, 0.0)
                    delta = lam + rho * float(a.mean()) * float(c.sum()) / max(K - 1, 1)
                    den = (np.outer(c, a) + delta) ** expo
                due = min(max(t, int(math.ceil(growth * t))), t - 1 + cap)
                fresh = True
            else:
                fresh = False
            if fast:
                Gp = apply(Pinv, g)
                if not fresh:
                    Dm *= b1
                    Dm += (1 - b1) * Gp
                Dt = Dm / (1 - b1 ** t) if o["bias"] else Dm.copy()
                mm2 = float(np.vdot(m, Dt)) / ((1 - b1 ** t) if o["bias"] else 1.0)      # <mhat, P mhat>
                if b2s is None:
                    nu2 = mm2
                else:
                    sg *= b2s
                    sg += (1 - b2s) * float(np.vdot(g, Gp))
                    nu2 = sg / (1 - b2s ** t)
                    if snr and nu2 > 0.0:               # Adam's ratio mhat^2 / vhat in the basis where V = I
                        Dt *= min(1.0, max(mm2, 0.0) / nu2)
                if tau:
                    Dt /= math.sqrt(1.0 + max(nu2, 0.0) / (tau * tau))
                S = lr * Dt
            else:
                mh = m / (1 - b1 ** t) if o["bias"] else m
                Mt = (U.T @ mh) @ Q
                Dt = Mt / den
                if tau:                                 # smooth trust region of radius tau in the norm of V + delta
                    if b2s is None:                     # squared first moment, no memory
                        nu2 = float(np.vdot(Mt, Dt)) if expo == 1.0 else float(np.vdot(Dt, Dt))
                    else:                               # scalar second moment of the whitened estimator g_t
                        Gt = (U.T @ g) @ Q
                        sg *= b2s
                        sg += (1 - b2s) * (float(np.vdot(Gt, Gt / den)) if expo == 1.0
                                           else float(np.vdot(Gt / den, Gt / den)))
                        nu2 = sg / (1 - b2s ** t)
                    Dt /= math.sqrt(1.0 + nu2 / (tau * tau))
                S = lr * (U @ Dt @ Q.T)
        if o["gauge"]:
            core.gauge(S)
        W -= S
        if est == "lazy" and not filled and seen >= n:
            filled, t_fill = True, t
        if not complete and seen >= n:
            complete = True
        if table and remean and t % period == 0 and filled:
            Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"options": o, "updates": t, "t_fill": t_fill,
                 "refreshes": None if shape == "diag" else nref})
    return W


BASE = {"est": "lazy", "order": "rr", "shape": "kron", "stat": "fisher", "expo": 1.0, "beta1": 0.9, "beta2": "rule",
        "win_rows": 10.0, "beta2_min": 0.5, "bias": True, "sched": "two", "lr1": 1.0, "t0_updates": 8.0, "T0": 0.0,
        "gauge": True, "growth": 1.2, "cap_passes": 0.5, "lag": 1.0, "short": True, "init_rows": 10, "tau": 1.0,
        "cls": "blocks", "beta2s": 0.9, "snr": True, "permw": True, "taylor": False, "tabw": True, "fast": True,
        "restart": 0.2, "share": 0.1, "imp_share": 0.5, "full_max": 1024, "vlaw": "norm", "imp_unvis": False, "imp_min": 0.25}
BASE["est"] = "zero"


def RUN(prob, cfg, seed, rec):
    """Development entry point of work/exp.py: the options BASE."""
    return run_amat(prob, cfg, seed, rec, BASE)
