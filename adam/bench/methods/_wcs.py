"""Engine of the study's candidates and of their ablations: a SAGA table in a (sketched) feature-covariance metric,
with a linear or a polar step and several sampling orders ("WCS": whitened, curvature-sampled). It is not a method
file (no SPEC): the thin files wp_saga_muon.py, cs_saga.py, wcs_*.py, cov32_*.py, saga_muon_rr.py call `run_wcs`.

Specification: consolidated by the orchestrator from the pseudo-code of the two judges of the design panel
(paper/adam/notes/panel_judges.md, "Merged design"); the two finalists are described in
paper/adam/notes/design_matrix.md and paper/adam/notes/design_free.md. Nothing here is a published algorithm as a
whole; the ingredients and their sources are named in the method files.

State: the table R (n x K residuals, filled at W_0 = 0: one pass), its mean Gbar = R^T X / n (recomputed from the
table every core.REMEAN_PASSES passes, exactly as core.saga_run does). Each update, for a batch of b draws j_1..j_b
(with multiplicity) and weights w:
    omega = Gbar + lam W + (1/b) sum_k w_{j_k} (cur_{j_k} - R_{j_k}) x_{j_k}^T          (old table)
    W    <- W - step(omega)
    Gbar, R (and the sampling weights) are updated for the DISTINCT indices of the batch;  rec.after_update(W).
Residuals are requested for the distinct indices only (charge = number of distinct indices).

Options (a dict, fixed per method file; cfg keys starting with "_" override them for ablations: {"_law": "curv_x2"},
{"_delta_mult": 2.5}, {"_rank": "full"}, ...):
  step         "linear": W <- W - lr * omega M                      (cfg: lr, and delta unless the rule is used)
               "polar":  U = polar factor of half(omega) on the gauge subspace;
                         W <- W - lr * q^(t b / n) * half(U)        (cfg: lr, q; t = updates already made)
  rank         r: the metric M = (V diag(h) V^T + delta I)^-1 from the top-min(r, d) eigenpairs (V, h) of
               A_s = X_s^T X_s / m' on m' = min(n, sketch_rows) rows drawn uniformly without replacement
               (prob.weighted_gram: m'/n matrix passes); numpy eigh when d <= 1024, otherwise randomized subspace
               iteration on the explicit A_s (oversampling 8, one power step). 0: no metric (half = identity).
               "full": r = d and all the n rows (the dense covariance metric; for comparison only).
                   half(G) = G M^(1/2) = (G - ((G V) * c) V^T) / delta^(1/2),  c_j = 1 - (delta/(h_j + delta))^(1/2)
  sketch_rows  m (default 4000)
  delta        "tuned" (cfg["delta"]) or "rule": delta = delta_mult * trace(A_s) / d
  delta_mult   10 (used by the rule only)
  polar        "gram" (polar factor from the (K-1) x (K-1) Gram matrix, with core.polar_gauge as a fallback when the
               Gram matrix has a condition number above GRAM_COND) or "svd" (core.polar_gauge always)
  order        "iid"   the stream core.batches(prob, seed, b, "iid"), w = 1
               "perm"  the stream core.batches(prob, seed, b, "rr"), w = 1
               "iid_q" b independent draws from q_i = (1 - alpha) a_i / sum(a) + alpha / n (inverse CDF); q is
                       recomputed every T = max(1, round(n / (20 b))) updates; w_i = 1 / (n q_i), q in force
               "sys_q" per pass: q, its cumulative sum C, u uniform in [0, 1), J_k = C^-1((k + u) / n), k < n
                       (index i appears floor(n q_i) or ceil(n q_i) times), J shuffled and cut into batches of b;
                       w_i = 1 / (n q_i) with the q of the pass; one permutation per pass when q is uniform
               "strat" b - b//2 next indices of a running permutation (a fresh one when exhausted) followed by
                       b//2 independent draws from p = a / sum(a) (p refreshed every T updates);
                       w_i = 1 / (n Q_i), Q_i = (1 - b//2/b) / n + (b//2/b) p_i   (= the mixture 1/2, 1/2 for even b)
  alpha        1/2 (iid_q and sys_q)
  law          the weights a_i >= 0, read from the table (kappa_i = 1 - ||R_i + e_{y_i}||^2, the trace of the softmax
               curvature at the table point, refreshed with the entry):
               "curv" kappa_i | "curv_x2" ||x_i||^2 kappa_i | "curv_xm" ||x_i|| ||x_i||_M kappa_i |
               "curv_m2" ||x_i||_M^2 kappa_i | "lip_x2" ||x_i||^2 | "lip_m2" ||x_i||_M^2 | "gradnorm" ||R_i|| ||x_i||
               The laws with ||x_i||_M need Z = X V once (prob.project: n r / (2 K) gradients, charged at set-up).

Random streams: the uniform orders use core.batches (the common stream of the harness); the sketch rows, the
subspace iteration and the non-uniform orders use np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]),
in this order, so that every method of the engine has the same sketch for a seed.

Statuses. For "iid_q" and "strat" the data part of omega is unbiased given the table, the iterate and the law in
force (one line: E[w_j D_j] = sum_i q_i D_i / (n q_i)); for "sys_q" every batch is unbiased marginally over the pass
(position k of the shuffled J has law q) but not conditionally on the earlier batches of the pass, as for a
permutation. Checked numerically by adam/bench/check_wcs.py (T3). No convergence rate is proved for any combination.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULTS = {"step": "linear", "order": "iid", "rank": 32, "sketch_rows": 4000, "delta": "tuned", "delta_mult": 10.0,
            "polar": "gram", "law": "curv", "alpha": 0.5}
STEPS = ("linear", "polar")
ORDERS = ("iid", "perm", "iid_q", "sys_q", "strat")
LAWS = ("curv", "curv_x2", "curv_xm", "curv_m2", "lip_x2", "lip_m2", "gradnorm")
EIGH_MAX_D = 1024                 # exact eigendecomposition of the sketch up to this dimension
OVERSAMPLING, POWER_STEPS = 8, 1
GRAM_COND = 1e8                   # Gram-form polar factor only below this condition number of the Gram matrix
LAST = {}                         # diagnostics of the last run of this process (delta used, rank, charges)

# Centres of the search boxes declared by the method files (development data only; see the method files).
LR_LINEAR, DELTA_MULT_CENTER, LR_POLAR = 4.0, 10.0, 0.08


def mean_eigenvalue(prob):
    """trace(X^T X / n) / d, from prob.feature_stats (no gradient charge)."""
    return float(np.mean(prob.feature_stats()[1] ** 2))


def delta_center(prob):
    """Centre of the search box of delta for the linear steps: DELTA_MULT_CENTER times the mean eigenvalue of the
    feature covariance (the value of the delta rule of the polar steps, computed on all the rows)."""
    return DELTA_MULT_CENTER * mean_eigenvalue(prob)


def options(fixed, cfg):
    """DEFAULTS, overridden by the method's fixed options, overridden by the cfg keys starting with "_"."""
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_wcs: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_wcs: unknown override {k!r}")
            o[k[1:]] = v
    if o["step"] not in STEPS or o["order"] not in ORDERS or o["law"] not in LAWS:
        raise KeyError(f"_wcs: step {o['step']!r}, order {o['order']!r} or law {o['law']!r} is not known")
    if o["delta"] not in ("tuned", "rule") or o["polar"] not in ("gram", "svd"):
        raise KeyError("_wcs: option delta must be 'tuned' or 'rule', option polar 'gram' or 'svd'")
    if o["rank"] != "full":
        o["rank"] = int(o["rank"])
    return o


# ------------------------------------------------------------------ the metric
class Metric:
    """M = (V diag(h) V^T + delta I)^-1 on the feature side: half(G) = G M^(1/2), full(G) = G M.
    rank 0: the identity. When r = d the two matrices are stored densely (cheaper than the factored form)."""

    def __init__(self, prob, rank, sketch_rows, rng):
        n, d = prob.n, prob.d
        self.d, self.delta, self.trace_mean, self.rows = d, None, None, 0
        self.V = self.h = self.M = self.Mh = None
        if rank == 0:
            self.r, self.dense = 0, False
            return
        if rank == "full":
            r, idx, m = d, None, n
        else:
            r, m = min(rank, d), min(n, int(sketch_rows))
            idx = None if m >= n else np.sort(rng.choice(n, m, replace=False))
        A = prob.weighted_gram(idx)                     # m / n matrix passes, charged by the primitive
        A /= m
        self.rows, self.trace_mean = m, float(np.trace(A)) / d
        if d <= EIGH_MAX_D or r >= d:
            h, V = np.linalg.eigh(A)
            if r < d:
                h, V = h[::-1][:r], V[:, ::-1][:, :r]
        else:                                           # randomized subspace iteration on the explicit matrix
            k = min(r + OVERSAMPLING, d)
            Q = np.linalg.qr(A @ rng.standard_normal((d, k)))[0]
            for _ in range(POWER_STEPS):
                Q = np.linalg.qr(A @ Q)[0]
            hb, U = np.linalg.eigh(Q.T @ (A @ Q))
            h, V = hb[::-1][:r], Q @ U[:, ::-1][:, :r]
        self.h = np.maximum(h, 0.0)                     # rounding can make tiny eigenvalues negative
        self.V = np.ascontiguousarray(V)
        self.r, self.dense = r, r >= d

    def set_delta(self, delta, need_half):
        if self.r == 0:
            return
        delta = float(delta)
        if not delta > 0:
            raise ZeroDivisionError("_wcs: the damping delta must be positive")
        self.delta = delta
        h, V = self.h, self.V
        if self.dense:
            self.M = (V * (1.0 / (h + delta))) @ V.T
            self.Mh = (V * (h + delta) ** -0.5) @ V.T if need_half else None
        else:
            self.c1 = h / (h + delta)
            self.c2 = 1.0 - np.sqrt(delta / (h + delta))
            self.isd = 1.0 / np.sqrt(delta)

    def half(self, G):
        if self.r == 0:
            return G
        if self.dense:
            return G @ self.Mh
        return (G - ((G @ self.V) * self.c2) @ self.V.T) * self.isd

    def full(self, G):
        """G M (= half(half(G)) up to rounding, in one application)."""
        if self.r == 0:
            return G
        if self.dense:
            return G @ self.M
        return (G - ((G @ self.V) * self.c1) @ self.V.T) / self.delta

    def row_norms2(self, prob, rows2):
        """(||x_i||_M^2)_i, from the projections Z = X V (charged n r / (2 K) gradients by prob.project); rows2 are
        the squared Euclidean norms. Z is not kept."""
        if self.r == 0:
            return rows2
        Z = prob.project(self.V)
        Z *= Z
        if self.dense:
            return Z @ (1.0 / (self.h + self.delta))
        return np.maximum(rows2 - Z @ self.c1, 0.0) / self.delta

    def floats(self):
        if self.r == 0:
            return 0
        if self.dense:
            return self.d * self.d * (1 if self.Mh is None else 2)
        return self.V.size + self.h.size


def polar_gram(M):
    """Polar factor of M (K x d) on the gauge subspace from the (K-1) x (K-1) Gram matrix: with Z = Q^T M and
    Z Z^T = E diag(g) E^T, the factor is Q E diag(g^-1/2) E^T Z. Falls back on core.polar_gauge (SVD) when the Gram
    matrix is singular to rounding or has a condition number above GRAM_COND."""
    Q = core.gauge_basis(M.shape[0])
    Z = Q.T @ M
    g, E = np.linalg.eigh(Z @ Z.T)
    if not g[0] * GRAM_COND > g[-1]:
        return core.polar_gauge(M)
    return Q @ ((E / np.sqrt(g)) @ (E.T @ Z))


# ------------------------------------------------------------------ the sampling orders
class Sampler:
    """next() -> (idx, coef, nb): the distinct rows of the batch, the sum of the weights w of the draws of each row
    (None: every weight is 1 and the rows are distinct by construction), and the number of draws nb, so that the
    data part of omega is sum_i coef_i (cur_i - R_i) x_i^T / nb. `a` is the array of the law's weights, owned and
    updated in place by the caller."""

    def __init__(self, prob, seed, b, order, alpha, rng, a=None):
        self.n, self.b, self.order, self.alpha, self.rng, self.a = prob.n, int(b), order, float(alpha), rng, a
        self.weighted = order in ("iid_q", "sys_q", "strat")
        self.T = max(1, round(prob.n / (20 * self.b)))
        self.t, self.q, self.C = 0, None, None
        if not self.weighted:
            self.stream = core.batches(prob, seed, self.b, "iid" if order == "iid" else "rr")
        elif order == "sys_q":
            self.J, self.ptr = None, prob.n
        elif order == "strat":
            self.bc = self.b // 2
            self.bu = self.b - self.bc
            self.perm, self.ptr = rng.permutation(prob.n), 0

    def floats(self):
        """Floats (or integers) stored by the sampler: q and its cumulative sum, the order of the pass."""
        return 0 if not self.weighted else 2 * self.n + (self.n if self.order in ("sys_q", "strat") else 0)

    def _law(self, mix):
        """q = (1 - mix) a / sum(a) + mix / n and its cumulative sum; uniform if sum(a) = 0. Returns True when q is
        uniform by construction."""
        n = self.n
        s = float(self.a.sum()) if mix < 1.0 else 0.0
        uniform = not s > 0.0
        if uniform:
            self.q = np.full(n, 1.0 / n)
        else:
            self.q = self.a * ((1.0 - mix) / s)
            self.q += mix / n
        self.C = np.cumsum(self.q)
        return uniform

    def _inverse(self, u):
        """Inverse CDF at the points u of [0, 1) (scaled by the total mass, which is 1 up to rounding)."""
        return np.minimum(np.searchsorted(self.C, u * self.C[-1], side="right"), self.n - 1)

    def _weighted(self, draws):
        idx, count = np.unique(draws, return_counts=True)
        return idx, count / (self.n * self.q[idx]), len(draws)

    def next(self):
        order = self.order
        if not self.weighted:
            idx = next(self.stream)
            return idx, None, len(idx)
        if order == "iid_q":
            if self.t % self.T == 0:
                self._law(self.alpha)
            self.t += 1
            return self._weighted(self._inverse(self.rng.random(self.b)))
        if order == "sys_q":
            if self.ptr >= self.n:
                if self._law(self.alpha):
                    self.J = self.rng.permutation(self.n)
                else:
                    self.J = self._inverse((np.arange(self.n) + self.rng.random()) / self.n)
                    self.rng.shuffle(self.J)
                self.ptr = 0
            draws = self.J[self.ptr:self.ptr + self.b]
            self.ptr += self.b
            return self._weighted(draws)
        # "strat": q holds Q_i = (bu/b)/n + (bc/b) p_i, C the cumulative sum of p
        if self.t % self.T == 0:
            self._law(0.0)                               # q = p, C = cumsum(p)
            self.q *= self.bc / self.b
            self.q += (self.bu / self.b) / self.n
        self.t += 1
        part = self.perm[self.ptr:self.ptr + self.bu]
        self.ptr += self.bu
        if len(part) < self.bu:                          # permutation exhausted: complete with a fresh one
            self.perm = self.rng.permutation(self.n)
            self.ptr = self.bu - len(part)
            part = np.concatenate([part, self.perm[:self.ptr]])
        if self.bc:
            part = np.concatenate([part, self._inverse(self.rng.random(self.bc))])
        return self._weighted(part)


class Law:
    """The weights a_i of a sampling law and their refresh from the new residuals of a batch."""

    def __init__(self, prob, law, metric, R):
        self.law, self.prob = law, prob
        rows2 = prob.feature_stats()[0] if law != "curv" else None
        self.fac = None                                  # the fixed factor s_i of a_i (None: 1)
        if law in ("curv_x2", "lip_x2"):
            self.fac = rows2
        elif law == "gradnorm":
            self.fac = np.sqrt(rows2)
        elif law in ("curv_m2", "lip_m2"):
            self.fac = metric.row_norms2(prob, rows2)
        elif law == "curv_xm":
            self.fac = np.sqrt(rows2 * metric.row_norms2(prob, rows2))
        self.a = np.empty(prob.n)
        self.refresh(None, R)

    def refresh(self, idx, Rb):
        """a[idx] from the residuals Rb of the rows idx (idx None: all rows)."""
        law = self.law
        sl = slice(None) if idx is None else idx
        if law.startswith("lip"):
            if idx is None:
                self.a[:] = self.fac
            return
        if law == "gradnorm":
            self.a[sl] = np.sqrt(np.einsum("ij,ij->i", Rb, Rb)) * self.fac[sl]
            return
        P = self.prob.probabilities(Rb, idx)             # softmax outputs behind the residuals (no charge)
        kap = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
        self.a[sl] = kap if self.fac is None else kap * self.fac[sl]

    def floats(self):
        return self.a.size + (0 if self.fac is None else self.fac.size)


# ------------------------------------------------------------------ the loop
def run_wcs(prob, cfg, seed, rec, opts):
    """One run of the engine with the fixed options `opts` (see the module docstring) and the tuned values of `cfg`
    ("lr", and "q" for the polar step, "delta" when it is tuned; "remean" as in the table methods of the harness).
    Returns the final iterate."""
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    polar = o["step"] == "polar"
    lr = float(cfg["lr"])
    cool = float(cfg.get("q", 1.0)) if polar else 1.0
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])

    W = np.zeros((K, d))
    R = prob.full_residuals(W)                           # the table: one pass
    Gbar = prob.full_backproject(R) / n
    met = Metric(prob, o["rank"], o["sketch_rows"], rng)
    delta = None
    if met.r:
        delta = float(o["delta_mult"]) * met.trace_mean if o["delta"] == "rule" else float(cfg["delta"])
        met.set_delta(delta, need_half=polar)
    g0 = prob.grads
    sampler = Sampler(prob, seed, b, o["order"], o["alpha"], rng)
    law = None
    if sampler.weighted:
        law = Law(prob, o["law"], met, R)                # may charge the projections X V
        sampler.a = law.a
    polar_factor = polar_gram if o["polar"] == "gram" else core.polar_gauge
    rec.note_memory(n * K + K * d + met.floats() + sampler.floats() + (law.floats() if law else 0))
    LAST.clear()
    LAST.update({"options": o, "delta": delta, "rank": met.r, "sketch_rows": met.rows,
                 "trace_mean": met.trace_mean, "projection_gradients": prob.grads - g0})

    period = max(1, round(n / b)) * core.REMEAN_PASSES
    remean = cfg.get("remean", True)
    t = 0
    while not rec.stop and rec.room(b):
        idx, coef, nb = sampler.next()
        cur = prob.residuals(W, idx)
        D = cur - R[idx]
        if coef is None:
            dlt = prob.backproject(D, idx)
            omega = Gbar + lam * W + dlt / nb
        else:                                            # weighted estimator and unweighted table update at once
            both = prob.backproject(np.hstack([D * coef[:, None], D]), idx)
            omega = Gbar + lam * W + both[:K] / nb
            dlt = both[K:]
        if polar:
            lr_t = lr * cool ** (t * b / n) if cool != 1.0 else lr
            S = lr_t * met.half(polar_factor(met.half(omega)))
        else:
            S = lr * met.full(omega)
        Gbar += dlt / n
        R[idx] = cur
        if law is not None:
            law.refresh(idx, cur)
        W -= S
        t += 1
        if remean and t % period == 0:
            Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST["updates"] = t
    return W
