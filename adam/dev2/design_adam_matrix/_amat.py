"""Engine of the second-round design "adam_matrix": Adam with switches on its three recurrences (not a method file).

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
            "snr": False, "permw": False, "taylor": False, "lag": 0.0, "tabw": False, "tayc": 1.0, "restart": 0.0, "share": 0.0}
LAST = {}


def options(fixed, cfg):
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_amat: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_amat: unknown override {k!r}")
            o[k[1:]] = v
    if o["est"] not in ("minibatch", "saga", "lazy") or o["order"] not in ("iid", "rr") \
            or o["shape"] not in ("diag", "kron") or o["stat"] not in ("grad2", "fisher") \
            or o["sched"] not in ("harmonic", "geom", "const", "two"):
        raise KeyError(f"_amat: bad options {o}")
    if o["est"] == "lazy" and o["order"] != "rr":
        raise KeyError("_amat: est 'lazy' needs order 'rr' (every row visited once in the first pass)")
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
    nblk = K if (o["cls"] == "blocks" and K > 2) else 1  # number of d x d matrices in V
    rmem = float(o["win_rows"]) * d                     # rows held by the memory of each matrix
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
    if blocks and not fast:
        raise KeyError("_amat: cls 'blocks' needs the kron shape with expo 1 and fast True")
    cap = max(1, int(round(float(o["cap_passes"]) * n / b)))
    if o["lag"]:                                        # the memory of V (win_rows * d rows) spans `lag` passes
        cap = max(1, min(cap, int(round(float(o["lag"]) * n / rmem))))
    growth = float(o["growth"])

    W = np.zeros((K, d))
    table = est in ("saga", "lazy")
    R = Gbar = None
    filled, seen, t_fill = False, 0, 0
    mem = 2 * W.size
    if est == "saga":
        R = prob.full_residuals(W)
        Gbar = prob.full_backproject(R) / n
        filled = True
    elif est == "lazy":
        R = np.zeros((n, K))
        Gbar = np.zeros((K, d))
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
    rec.note_memory(mem)
    stream = core.batches(prob, seed, b, o["order"])
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    remean = cfg.get("remean", True)
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        pos_before = pos
        cur = prob.residuals(W, idx)
        if est == "minibatch":
            g = prob.backproject(cur, idx) / nb + lam * W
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
        else:                                           # lazy table, first pass: Adam's minibatch gradient
            dl = prob.backproject(cur, idx)
            g = dl / nb + lam * W
            Gbar += dl / n
            R[idx] = cur
            seen += nb
        if wtab is not None and table:
            wtab[idx] = row_weights(prob.probabilities(cur, idx), cls)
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
        if nb < b and o["short"]:                       # last block of a permutation pass: step in proportion
            lr *= nb / b
        t += 1
        # ---- first moment
        m *= b1
        m += (1 - b1) * g
        # ---- second moment and direction
        if shape == "diag":
            v *= b2
            if stat == "grad2":
                v += (1 - b2) * g * g
            else:
                Pm = prob.probabilities(cur, idx)
                v += (1 - b2) * (prob.backproject(Pm * (1.0 - Pm), idx, squared=True) / nb)
            num = m / (1 - b1 ** t) if o["bias"] else m
            vh = v / (1 - b2 ** t) if o["bias"] else v
            S = lr * num / ((np.sqrt(vh) if expo == 0.5 else vh ** expo) + eps)
        else:
            if stat == "grad2":                         # accumulate at every update, factorize when due
                A *= b2
                A += (1 - b2) * (g.T @ g)
                gg = g @ g.T
                C *= b2
                C += (1 - b2) * gg / max(float(np.trace(gg)), 1e-300)
                nref += 1
            if t - 1 >= due:
                if stat == "fisher" and blocks:
                    Ak *= b2
                    if tabw_blocks and filled:          # rows of block k drawn from the table in proportion to
                        Pall = prob.probabilities(R)    # 2 p_ik (1 - p_ik) at the table's points (no feature access)
                        Wall = 2.0 * Pall * (1.0 - Pall)
                        for k in range(K):
                            cum = np.cumsum(Wall[:, k])
                            if cum[-1] > 0.0:
                                draws = np.minimum(np.searchsorted(cum, rng.random(nb) * cum[-1], side="right"), n - 1)
                                Ak[k] += (1 - b2) * ((cum[-1] / n) * prob.weighted_gram(draws) / nb)
                    else:
                        Pm = prob.probabilities(cur, idx)
                        wk = 2.0 * Pm * (1.0 - Pm)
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
                    if wtab is not None and filled and est != "minibatch":
                        # rows drawn from the table in proportion to their stored weight (with replacement):
                        # (sum of the weights / n) * mean of x x^T over the draws is unbiased for (1/n) sum w_i x_i x_i^T
                        cum = np.cumsum(wtab)
                        draws = np.minimum(np.searchsorted(cum, rng.random(nb) * cum[-1], side="right"), n - 1)
                        A += (1 - b2) * ((cum[-1] / n) * prob.weighted_gram(draws) / nb)
                    else:
                        A += (1 - b2) * (prob.weighted_gram(idx, wgt) / nb)
                    nref += 1
                    if taylor and K > 2:                # class factor of the correction: mean C_i / mean weight
                        Cacc *= b2
                        Cacc += (1 - b2) * ((np.diag(Pm.sum(axis=0)) - Pm.T @ Pm) / max(float(wgt.sum()), 1e-300))
                        Cn += 1
                        Ct = Cacc / (1 - b2 ** Cn)
                corr = (1 - b2 ** nref) if (o["bias"] and not s0) else 1.0
                if blocks:                              # expo 1, one d x d inverse per class
                    if corr != 1.0:
                        raise KeyError("_amat: cls 'blocks' needs init_rows > 0 (no bias correction of V)")
                    Pinv = np.empty((K, d, d))
                    for k in range(K):
                        Ah = Ak[k].copy()
                        Ah[np.diag_indices(d)] += lam + rho * float(np.trace(Ak[k])) / d
                        cf, info = sla.lapack.dpotrf(Ah, lower=1, overwrite_a=1)
                        if info:
                            raise np.linalg.LinAlgError("_amat: block not positive definite")
                        Pi = sla.lapack.dpotri(cf, lower=1, overwrite_c=1)[0]
                        Pinv[k] = np.tril(Pi) + np.tril(Pi, -1).T
                    Dm = np.matmul(m[:, None, :], Pinv)[:, 0, :]
                elif fast:                              # expo 1, class side = projector: one d x d inverse
                    Ah = A / corr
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
                Gp = np.matmul(g[:, None, :], Pinv)[:, 0, :] if blocks else g @ Pinv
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
        if table and remean and t % period == 0 and filled:
            Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"options": o, "updates": t, "t_fill": t_fill,
                 "refreshes": None if shape == "diag" else nref})
    return W


BASE = {"est": "lazy", "order": "rr", "shape": "kron", "stat": "fisher", "expo": 1.0, "beta1": 0.9, "beta2": "rule",
        "sched": "two", "t0_updates": 8.0, "gauge": True, "growth": 1.2, "cap_passes": 0.5, "short": True, "lr1": 1.0, "init_rows": 10, "tau": 1.0,
        "cls": "max", "beta2s": 0.9, "T0": 0.0, "snr": True, "permw": True, "taylor": True, "lag": 1.0, "win_rows": 10.0, "tabw": True}


def RUN(prob, cfg, seed, rec):
    """Development entry point of work/exp.py: the options BASE."""
    return run_amat(prob, cfg, seed, rec, BASE)
