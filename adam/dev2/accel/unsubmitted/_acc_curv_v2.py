"""VERSION 2 of _acc_curv.py (one more switch, "rscale", see DEFAULTS; None: _acc_curv.py unchanged).
COPY, by the lineage accel, of the engine _curv.py of the agent design_adam_curv (23 Dec 2026), with three added
switches that are all off by default (then the arithmetic is that of _curv.py): "nag" (the estimator is evaluated at
Y = W - beta1 * last step: Nesterov's look-ahead), "anchor" theta (Y is pulled towards the mean of the gradient
points of the last pass, the estimate of the mean table point: Katyusha's negative momentum with the table as the
snapshot), "couple" (eta is multiplied by (1 - beta_ref)/(1 - beta_t), so that a larger beta1 keeps the step per
unit of fresh gradient), and "blaw"/"beta_max"/"restart": the law of beta_t of the class AccelLaw (same text as in
_acc_tas.py: "nesterov" = beta_t rises from beta1 along Nesterov's schedule up to beta_max and returns to beta1,
with m = 0, when <g_t, last step> < 0). Everything else below is the text of _curv.py.

Engine of the second-round candidate `adam_curv` and of its ablation ladder: Adam whose second moment is fed by
curvature. It is not a method file (no SPEC). Development code (protocol, Amendments 4 and 5): nothing here is a
published algorithm as a whole.

The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) are kept, each with switches:

    m_t = beta1 m_{t-1} + (1 - beta1) g_t                 first moment (bias correction 1/(1 - beta1^t) if "bias")
    V_k = beta2 V_{k-1} + (1 - beta2) S_k                 second moment (bias correction 1/(1 - beta2^k))
    W_{t+1} = W_t - eta_t c_t (V_hat + delta I)^(-p) m_hat_t                    the step

Switches (a dict `opts`, fixed per method file; cfg keys starting with "_" override them for ablations):

  estimator  what g_t is.
             "minibatch": the minibatch gradient of F (plain Adam).
             "saga":      the SAGA table estimator of core.saga_run (table filled at W_0: one pass charged).
             "lazy":      the table of residuals starts empty (R = 0, table mean 0): no initial pass. First a
                          burn-in of min(burn, n/(burn_div b)) plain minibatch steps on independent batches, with the
                          step min(burn_lr, burn_mult lr), not written in the table (rows written far from the
                          solution bias the table mean until they are visited again); then the table estimator.
                          Needs a permutation (order "rr" or "strat"), which completes the table in one pass.
  order      "iid" or "rr": the streams core.batches(prob, seed, b, .) of the harness. "strat": b_perm rows of the
             permutation stream plus b_imp independent draws from p_i = (1 - law_floor) a_i/sum(a) + law_floor/n,
             a_i = (kappa_i + law_lip mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point of row i (a row
             not yet written counts at W_0); every draw j is weighted by 1/(n Q_j), Q_j = (b_perm/b) 1[j unvisited
             in this pass]/u + (b_imp/b) p_j, the density of the mixture actually sampled (u = number of unvisited
             rows). b_imp = round(b imp_share psi), psi = 1 - (mean |x|^2)^2 / mean |x|^4 (0 for rows of equal
             norm: then the order is the plain permutation). law_metric "sigma" replaces |x_i|^2 by an estimate of
             x_i^T (Sigma + K lam)^-1 x_i from law_rank Gaussian directions (prob.project, charged); tried, not kept.
  rrw        under a permutation without importance draws the batch is a uniform sample of the rows NOT YET visited
             in the pass, so the unbiased weight of its table correction is the unvisited fraction u/n:
             g_t = table mean + lam W + (u/n) (1/|B|) sum_B (new - old).
  second     what S is.
             "grad2": the entrywise square of g_t, fed at every update (Adam).
             "curv":  the second moment of the per-sample gradient with the label drawn from the model's own
                      probabilities, E_{c ~ p_i}[(p_i - e_c)(p_i - e_c)^T] (x) x_i x_i^T = (diag(p_i) - p_i p_i^T)
                      (x) x_i x_i^T: the Fisher matrix of the sample, which for softmax regression is the Hessian
                      of its loss.
  shape      the shape of V.
             "diag":  K x d array. With "grad2": Adam. With "curv": the diagonal of the model-label second moment
                      of the current batch, sum_i p_ik (1 - p_ik) x_ij^2 / |B| + lam, read from the residuals of
                      the batch with prob.backproject(squared=True): no extra charge, fed at every update.
             "full":  the (K-1) d x (K-1) d matrix in an orthonormal basis Q of the gauge subspace (softmax is
                      invariant to W + 1 v^T), blocks sum_i w_i [Q^T (diag(p_i) - p_i p_i^T) Q]_{ac} x_i x_i^T:
                      K (K-1)/2 calls of prob.weighted_gram on the curvature rows (each charged rows/n matrix
                      passes, the charge of sketchysaga_ssn).
             "kron":  V = A (x) B, A = sum_i w_i Q^T (diag(p_i) - p_i p_i^T) Q (free: from the residuals),
                      B = sum_i w_i kappa_i x_i x_i^T / sum_i w_i kappa_i (ONE weighted Gram matrix per refresh);
                      the two factors are averaged separately. Exact for K = 2.
             "auto":  "full" if (K-1) d <= full_max, else "kron".
  exponent   p of the step (V_hat + lam I)^(-p) m_hat: 1/2 (Adam), 1 (curvature: a Newton-type step), any number, or
             "psi": p = 1 - psi/2 with psi = 1 - (mean |x|^2)^2 / mean |x|^4 of the row norms (the statistic of
             order "strat"): 1 for rows of equal norm, Adam's 1/2 when the squared norms are fully dispersed. Reason:
             a row that carries a direction almost alone has, in the metric V^(-2p), a per-sample curvature of
             order n for p = 1 and of order sqrt(n) for p = 1/2, and the step that a table estimator with uniform
             batches tolerates shrinks by that factor, while the conditioning left in the metric is 1 for p = 1
             and the square root of the condition number for p = 1/2.
  beta1, beta2, bias, eps   Adam's constants (eps is added to the root, shape "diag" only). For the matrix shapes
             beta2 is per refresh of V, not per update.
  damp       matrix shapes: the step uses V_hat + damp * V_0 + lam I, V_0 the curvature at W_0 (damp_kind "sigma";
             times mean(kappa)/(1 - 1/K) if damp_rel), or V_hat + damp Diag(V_hat) + lam I (damp_kind "diag"). lam I
             is the exact curvature of the ridge term, which the data blocks do not contain. cfg["damp"], when
             present, is the tuned value. damp = 0: no damping.
  rows, rows_mult, rows0_mult, refresh_first, refresh_growth, refresh_cap    matrix shapes: V is fed at update 0
             and then at updates refresh_first, 2 refresh_first, the distance to the next refresh being multiplied
             by refresh_growth each time (8, 16, 32, 64, ...: the curvature moves fast at the start and settles)
             and capped at refresh_cap passes; each refresh uses s = min(n, max(rows, rows_mult * D)) draws, D = (K-1) d ("full") or d
             ("kron"), and rows0_mult * s draws at update 0.
  curv_rows  where the curvature rows and their probabilities come from. At update 0 (W_0 = 0): p_i = 1/K exactly,
             no residual is needed, one Gram matrix (charged). Afterwards "fresh": draws from q_i = 1/(2n) +
             a_i/(2 sum a) (a_i as above), weights 1/(s n q_i), residuals computed at the CURRENT iterate
             (prob.residuals: one gradient per distinct row, charged) and written in the table as well; "table":
             the same draws with the probabilities read from the table (stale, free); "recent": the last rows
             visited by the batches.
  diag_floor matrix shapes with a table: the diagonal of V_hat is not allowed below diag_floor times the exact
             diagonal of the curvature at the table points, which is kept up to date with every row written
             (prob.backproject(squared=True) of rows already loaded: no charge). It covers the coordinates that
             the sampled rows do not see.
  schedule   eta_t: "const" lr | "geom" lr q^(t b/n) | "inv" lr/(1 + t b/n) (the schedule of adam.py).
  clip       None, or the radius rho_0: the step eta_t N, N = (V_hat + damping + lam I)^-p m_hat, is shortened to
             the length rho_t = rho_0 clip_q^(passes) when longer. clip_norm "sigma": length = sqrt(trace(N Sigma
             N^T)), Sigma = X_s^T X_s/s of update 0, the root mean square over the rows of the change of the logits;
             otherwise the length in the metric of V. Matrix shapes only.
  gauge      project the step on the gauge subspace (shape "diag"; the matrix shapes live in it).

Plain minibatch Adam is: estimator "minibatch", order "iid", second "grad2", shape "diag", exponent 0.5,
beta1 0.9, beta2 0.999, bias True, eps 1e-8, schedule "inv", clip None, gauge False (constant ADAM below).

Random streams: batches from core.batches (the common stream of the harness); curvature rows from
np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULTS = {
    "estimator": "lazy", "order": "rr", "second": "curv", "shape": "auto", "exponent": 1.0,
    "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0,
    "rows": 1024, "rows_mult": 8.0, "refresh_first": 8, "refresh_growth": 2.0, "refresh_cap": 4.0,
    "full_max": 1024,
    "schedule": "const",
    "clip": None, "clip_q": 1.0, "gauge": True,
    "rrw": True, "clip_norm": "sigma", "curv_rows": "fresh", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
    "law_floor": 0.1, "diag_floor": 0.5, "damp_kind": "sigma", "rows0_mult": 4.0, "law_lip": 1.0,
    "imp_share": 0.5, "burn_mult": 3.0, "damp_rel": False,
    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
    # --- added by the lineage accel (all off: the engine _curv.py unchanged)
    "nag": False, "anchor": 0.0, "couple": False, "beta_ref": 0.9,
    "blaw": "const", "beta_max": 0.99, "restart": "none",
    # v2: the length of the step right after a restart, as a fraction of a full Adam step (0.1 = 1 - beta1: the
    # behaviour of _acc_curv.py, no bias correction after a restart; 1.0: the bias correction is restarted, the
    # step after a restart is lr P g_t)
    "rscale": None,
}
ADAM = {"estimator": "minibatch", "order": "iid", "second": "grad2", "shape": "diag", "exponent": 0.5,
        "beta1": 0.9, "beta2": 0.999, "bias": True, "eps": 1e-8, "schedule": "inv", "clip": None, "gauge": False}
LAST = {}                         # diagnostics of the last run of this process
DEBUG = int(os.environ.get("CURV_DEBUG", "0"))   # print a line every DEBUG updates (diagnosis only)


class AccelLaw:
    """The momentum law as a module (no data access, no charge). An engine whose step is
    W <- W - eta P(V) m^ adopts it with four calls per update:

        law = AccelLaw(shape, n_updates_per_pass, accel=..., blaw=..., beta1=..., beta_max=..., restart=..., ...)
        Y = law.point(W, eta_prev_or_None)     # where to evaluate the estimator (W itself when no look-ahead)
        ...  g = estimator at Y  ...
        beta = law.beta()                      # beta_t of this update
        if law.wants_restart(g, g_sag): m[...] = 0     # the engine zeroes its first moment
        ...  m = beta m + (1 - beta) g;  dir = P(V) m^ (bias correction: divide by 1 - law.bprod if law.bias) ...
        eta = lr * law.eta_scale()             # (1 - beta_ref)/(1 - beta_t) when coupled
        W -= eta * dir;  law.stepped(dir, eta) # remembers the direction for the next look-ahead and counts

    State: k (updates since the last restart), dirp (the last direction, gauge-projected by the engine), etap,
    bprod (product of the betas since the start: Adam's bias correction with a varying beta), restarts."""

    def __init__(self, shape, per_pass, accel="nag", blaw="nesterov", beta1=0.9, beta_max=0.99, beta_ref=0.9,
                 couple=True, restart="est", bias=True):
        self.accel, self.blaw, self.b1, self.bref = accel, blaw, float(beta1), float(beta_ref)
        self.bmax = (1.0 - 1.0 / max(2.0, per_pass)) if beta_max == "pass" else float(beta_max)
        self.bmax = max(self.bmax, self.b1) if blaw == "nesterov" else self.bmax
        self.couple, self.restart, self.bias = bool(couple), restart, bool(bias)
        self.k0 = 3.0 * self.b1 / (1.0 - self.b1)          # (k0)/(k0 + 3) = beta1
        self.k, self.bprod, self.restarts = 0, 1.0, 0
        self.dirp = np.zeros(shape)
        self.etap = 0.0
        self.bsum, self.t, self.bt = 0.0, 0, self.b1

    def beta(self):
        if self.blaw == "nesterov":
            kk = self.k + self.k0
            self.bt = min(self.bmax, kk / (kk + 3.0))
        else:
            self.bt = self.b1
        return self.bt

    def eta_scale(self):
        return (1.0 - self.bref) / (1.0 - self.bt) if self.couple else 1.0

    def point(self, W, lr):
        """Look-ahead point: W moved by the momentum part of the coming step, -eta_t beta_t dir_{t-1}."""
        if self.accel != "nag" or self.etap == 0.0:
            return W
        beta = self.beta()
        return W - (lr * self.eta_scale() * beta) * self.dirp

    def wants_restart(self, g, g_sag):
        """True when the last displacement (-dirp) has a positive slope along the gradient estimate."""
        if self.restart == "none" or self.etap == 0.0:
            return False
        ref = g if self.restart == "est" else g_sag
        if float(np.vdot(ref, self.dirp)) < 0.0:
            self.k, self.restarts = 0, self.restarts + 1
            self.bias = False                              # after a restart: plain steps of size lr (1 - beta_ref)
            self.bprod = 0.0
            self.dirp[...] = 0.0
            self.etap = 0.0
            return True
        return False

    def fed(self):
        """Call after m was updated with beta(): keeps the product of the betas (bias correction)."""
        self.bprod *= self.bt
        self.bsum += self.bt
        self.t += 1

    def stepped(self, direction, eta):
        self.dirp[...] = direction
        self.etap = eta
        self.k += 1


def options(fixed, cfg):
    """DEFAULTS, overridden by the method's fixed options, overridden by the cfg keys starting with "_"."""
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_acc_curv: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_curv: unknown override {k!r}")
            o[k[1:]] = v
    if o["estimator"] not in ("minibatch", "saga", "lazy") or o["order"] not in ("iid", "rr", "strat"):
        raise KeyError("_curv: estimator or order not known")
    if o["second"] not in ("grad2", "curv") or o["shape"] not in ("diag", "full", "kron", "auto"):
        raise KeyError("_curv: second or shape not known")
    if o["second"] == "grad2" and o["shape"] != "diag":
        raise KeyError("_curv: second 'grad2' is the diagonal second moment of Adam (shape 'diag')")
    if o["estimator"] == "lazy" and o["order"] == "iid":
        raise KeyError("_curv: estimator 'lazy' needs a permutation ('rr' or 'strat'): it completes the table")
    if o["order"] == "strat" and o["estimator"] == "minibatch":
        raise KeyError("_curv: order 'strat' reads its law from the table")
    if o["schedule"] not in ("const", "geom", "inv"):
        raise KeyError("_curv: schedule not known")
    return o


class MatrixMoment:
    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B)."""

    def __init__(self, prob, shape, beta2, bias, exponent, damp, damp_kind="sigma"):
        self.prob, self.shape, self.beta2, self.bias = prob, shape, float(beta2), bool(bias)
        self.p, self.damp, self.damp_kind = float(exponent), float(damp), damp_kind
        self.V0 = None                                 # the term of update 0 (curvature at W_0)
        self.K1, self.d = prob.K - 1, prob.d
        self.Q = core.gauge_basis(prob.K)
        self.k = 0
        if shape == "full":
            D = self.K1 * self.d
            self.V = np.zeros((D, D))
            self.op = None
        else:
            self.A, self.B = np.zeros((self.K1, self.K1)), np.zeros((self.d, self.d))
        self.delta = None
        self.Sigma = None                              # X_s^T X_s / s of the curvature rows of update 0
        self.floor = None                              # lower bound of the diagonal of V_hat (set by the caller)
        self.scale = 1.0                               # factor of the damping (set by the caller)

    def sigma_norm(self, N):
        """sqrt(trace(N Sigma N^T)): root mean square over the rows of the change of the logits |N x_i|."""
        return math.sqrt(max(float(np.vdot(N @ self.Sigma, N)), 0.0))

    def floats(self):
        if self.shape == "full":
            return 2 * self.V.size + self.d * self.d
        return 2 * (self.A.size + self.B.size) + self.d * self.d

    def _average(self, S, Ar=None, Bm=None):
        b2 = self.beta2
        if self.shape == "full":
            self.V *= b2
            self.V += (1.0 - b2) * S
        else:
            self.A *= b2
            self.A += (1.0 - b2) * Ar
            self.B *= b2
            self.B += (1.0 - b2) * Bm
        self.k += 1
        self._factor()

    def feed_start(self, idx, w):
        """The term of update 0: at W_0 = 0 every p_i is 1/K, so Q^T (diag(p) - p p^T) Q = I/K and the term is
        (I/K) (x) Sigma_s, Sigma_s = sum_i w_i x_i x_i^T (an estimate of X^T X / n): one Gram matrix (len(idx)/n
        matrix passes, charged)."""
        K1, d, K = self.K1, self.d, self.prob.K
        self.Sigma = self.prob.weighted_gram(idx, w)
        if self.shape == "full":
            S = np.zeros((K1, d, K1, d))
            for a in range(K1):
                S[a, :, a, :] = self.Sigma / K
            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        else:
            self._average(None, np.eye(K1) / K, self.Sigma.copy())

    def feed(self, idx, P, w):
        """One term S of the recurrence from the rows idx with probabilities P (rows of the simplex) and weights w
        (they sum to one, exactly or in expectation), then the factorization used by the step."""
        prob, Q, K1, d = self.prob, self.Q, self.K1, self.d
        PQ = P @ Q
        if self.shape == "full":
            S = np.empty((K1, d, K1, d))
            for a in range(K1):
                for c in range(a, K1):
                    wa = w * ((P * (Q[:, a] * Q[:, c])).sum(axis=1) - PQ[:, a] * PQ[:, c])
                    Bm = prob.weighted_gram(idx, wa)                   # len(idx)/n matrix passes, charged
                    S[a, :, c, :] = Bm
                    if c != a:
                        S[c, :, a, :] = Bm
            self._average(S.reshape(K1 * d, K1 * d))
        else:
            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
            kap = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
            wk = w * kap
            kbar = float(wk.sum())
            Bm = prob.weighted_gram(idx, wk)                           # one Gram matrix, charged
            if kbar > 0:
                Bm /= kbar
            self._average(None, Ar, Bm)

    def _factor(self):
        """Factorization of V_hat + damp * Diag(V_hat) + lam I (Marquardt's damping: relative to the diagonal, so
        that it is invariant to the scale of each coordinate; lam is the exact curvature of the ridge term)."""
        corr = 1.0 / (1.0 - self.beta2 ** self.k) if (self.bias and self.beta2 > 0) else 1.0
        self.delta = self.prob.lam
        if self.shape == "full":
            Vd = self.V * corr
            di = np.diag_indices_from(Vd)
            if self.floor is not None:                 # blind coordinates of the sample: the table's diagonal
                Vd[di] = np.maximum(Vd[di], self.floor.ravel())
            if self.damp > 0:
                if self.damp_kind == "sigma":          # damp * (curvature at W_0) = (damp/K) mean_i |S x_i|^2
                    Vd += (self.damp * self.scale) * self.V0
                else:
                    Vd[di] *= 1.0 + self.damp
            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        else:
            Bd = self.B * corr
            di = np.diag_indices_from(Bd)
            if self.floor is not None:
                Bd[di] = np.maximum(Bd[di], self.floor.ravel())
            a, Ea = np.linalg.eigh(self.A * corr)
            a = np.maximum(a, 0.0)
            if self.damp > 0:
                if self.damp_kind == "sigma":
                    Bd += (self.damp * self.scale / (self.prob.K * max(float(a.mean()), 1e-300))) * self.Sigma
                else:
                    Bd[di] *= 1.0 + self.damp
            h, Eb = np.linalg.eigh(Bd)
            h = np.maximum(h, 0.0)
            self.Ea, self.Eb = Ea, Eb
            self.den = (np.outer(a, h) + self.delta) ** -self.p

    def apply(self, M):
        """(N, nu): N = (V_hat + delta I)^(-p) M on the gauge subspace (K x d), nu^2 = <M, (V_hat + delta I)^-1 M>."""
        Mr = self.Q.T @ M
        if self.shape == "full":
            Nr = (self.op @ Mr.ravel()).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den) @ self.Eb.T
        nu2 = float(np.vdot(Mr, Nr)) if self.p == 1.0 else float(np.vdot(Nr, Nr))
        return self.Q @ Nr, math.sqrt(max(nu2, 0.0))


def run_curv(prob, cfg, seed, rec, opts):
    """One run with the fixed options `opts` and the tuned values of `cfg` ("lr"; "q" for the schedule "geom" or,
    otherwise, for the cooling of the clipping radius). Returns the final iterate."""
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    b1, b2, eps, bias = float(o["beta1"]), float(o["beta2"]), float(o["eps"]), bool(o["bias"])
    p = None if o["exponent"] == "psi" else float(o["exponent"])
    est, shape = o["estimator"], o["shape"]
    if shape == "auto":
        shape = "full" if (K - 1) * d <= int(o["full_max"]) else "kron"
    matrix = shape in ("full", "kron")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    strat = o["order"] == "strat"
    rows2 = kap = None
    b_imp = 0
    if strat:
        # share of the batch drawn by importance: imp_share * psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (the
        # part of the second moment of the squared row norms that is due to their dispersion; 0 for rows of
        # equal norm, where importance sampling by the norms has nothing to gain)
        rows2 = prob.feature_stats()[0]                # |x_i|^2 (no gradient charge; its time is counted)
        m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
        psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        b_imp = int(round(b * float(o["imp_share"]) * psi))
        if b_imp == 0:
            strat = False                              # a plain permutation with the unvisited-fraction weight
    b_perm = b - b_imp
    stream = core.batches(prob, seed, b_perm, "rr" if o["order"] == "strat" else o["order"])
    if p is None:
        # exponent "psi": p = 1 - psi/2, from 1 (rows of equal norm: the Newton-type step) down to Adam's 1/2 (row
        # norms fully dispersed), psi = 1 - (mean |x|^2)^2 / mean |x|^4 as above
        if rows2 is None:
            rows2 = prob.feature_stats()[0]
            m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
            psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        p = 1.0 - 0.5 * psi
    lev_rank = 0
    if o["order"] == "strat" and o["law_metric"] == "sigma":
        lev_rank = int(o["law_rank"])
        if o["law_rank_rule"]:                         # fewer directions where the row norms are less dispersed
            lev_rank = int(round(lev_rank * psi))
    period = max(1, round(n / b))

    W = np.zeros((K, d))
    m = np.zeros((K, d))
    table = est in ("saga", "lazy")
    R = Gbar = None
    burn = 0
    if est == "saga":
        R = prob.full_residuals(W)                     # one pass, charged
        Gbar = prob.full_backproject(R) / n
    elif est == "lazy":
        R, Gbar = np.zeros((n, K)), np.zeros((K, d))   # the empty table: no pass
        burn = int(min(int(o["burn"]), n // (int(o["burn_div"]) * b)))
        burn_stream = core.batches(prob, seed, b, "iid") if burn else None
    mem = 2 * K * d + (n * K if table else 0)
    v = mom = None
    recent, s_rows = [], 0
    if matrix:
        mom = MatrixMoment(prob, shape, b2, bias, p, cfg.get("damp", o["damp"]), o["damp_kind"])
        # rows_mult rows per dimension of the matrix that the rows estimate ((K-1) d square, or the d x d factor B)
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * ((K - 1) * d if shape == "full" else d)))))
        if rows2 is None:
            rows2 = prob.feature_stats()[0]            # |x_i|^2 (no gradient charge; its time is counted)
        kap = np.full(n, 1.0 - 1.0 / K)                # kappa_i at the table point (W_0: p = 1/K)
        mem += 2 * n + mom.floats() + s_rows * (K + 1)
    else:
        v = np.zeros((K, d))
        mem += K * d
    # exact diagonal of the curvature at the table points, kept up to date with every row written (squared
    # back-projection of the rows already loaded: no charge), used as a floor of the diagonal of V_hat
    dfl = float(o["diag_floor"]) if (matrix and table) else 0.0
    Dg = Cd = None
    if dfl > 0:
        colms = prob.feature_stats()[1] ** 2
        Qb = core.gauge_basis(K)
        if shape == "full":                            # c_ia = [Q^T (diag(p_i) - p_i p_i^T) Q]_aa; 1/K at W_0
            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        else:                                          # the diagonal of sum_i kappa_i x_i x_i^T / n
            Dg = colms * (1.0 - 1.0 / K)
            mem += d

    def table_diag(rows, Pr, kap_new):
        """Update of the exact diagonal for the rows being written (called before kap[rows] is overwritten)."""
        if shape == "full":
            PQ = Pr @ Qb
            cn = Pr @ (Qb * Qb) - PQ * PQ
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:
            Dg[...] += prob.backproject((kap_new - kap[rows])[:, None], rows, squared=True)[0] / n

    def set_floor():
        if o["damp_rel"]:                              # damping relative to the curvature mass left in the table
            mom.scale = float(kap.mean()) / (1.0 - 1.0 / K)
        if dfl > 0:
            if shape == "full":
                mom.floor = dfl * Dg
            else:
                mom.floor = dfl * Dg / max(float(kap.mean()), 1e-300)

    vis = plaw = Claw = None
    if o["order"] == "strat":
        if kap is None:
            kap = np.full(n, 1.0 - 1.0 / K)
            mem += 2 * n
        vis = np.zeros(n, dtype=bool)                  # rows of the current permutation already visited
        law_every = max(1, round(n / (20 * b)))
        floor = float(o["law_floor"])
        mem += 3 * n
    rec.note_memory(mem)

    first, growth = max(1, int(o["refresh_first"])), float(o["refresh_growth"])
    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
    next_refresh, gap_refresh = 0, first
    clip0, clip_q = o["clip"], float(o["clip_q"])
    if "q" in cfg and o["schedule"] != "geom":
        clip_q = q                                     # the tuned q cools the clipping radius
    lr1 = min(float(o["burn_lr"]), float(o["burn_mult"]) * lr)      # step of the burn-in
    diag = {"refreshes": 0, "clipped": 0, "updates": 0, "nu_first": None, "nu_last": None, "shape": shape,
            "rows": s_rows, "burn": burn, "curv_grads": 0, "b_imp": b_imp, "exponent": p}
    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
    theta = float(o["anchor"])
    law = None
    if o["nag"] or o["couple"] or o["blaw"] != "const" or o["restart"] != "none":
        law = AccelLaw((K, d), n / b, "nag" if o["nag"] else "hb", o["blaw"], b1, o["beta_max"], o["beta_ref"],
                       o["couple"], o["restart"], bias)
    S_prev = Yc = Yp = None
    pos_a = 0
    while not rec.stop and rec.room(b):
        in_burn = t < burn
        # ---- second moment, matrix shapes: fed on a geometric schedule (before the batch of this update)
        if matrix and t >= next_refresh:
            fresh = o["curv_rows"] == "fresh" or (o["curv_rows"] == "table" and not table)
            if t == 0 or o["curv_rows"] in ("table", "fresh"):
                # s draws from q_i = 1/(2n) + a_i/(2 sum a), a_i = kappa_i |x_i|^2 with kappa_i read from the table
                # (a row not yet written counts at W_0, kappa = 1 - 1/K), weights 1/(s n q_i)
                a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
                sa = float(a.sum())
                qlaw = np.full(n, 1.0 / n) if not sa > 0 else 0.5 / n + a * (0.5 / sa)
                C = np.cumsum(qlaw)
                s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
                draws = np.minimum(np.searchsorted(C, rng.random(s_now) * C[-1], side="right"), n - 1)
                rows, cnt = np.unique(draws, return_counts=True)
                wts = cnt / (s_now * n * qlaw[rows])
                if t == 0:                             # W_0 = 0: p_i = 1/K for every row, no residual is needed
                    mom.feed_start(rows, wts)
                    if lev_rank > 0:
                        # squared norms of the rows in the metric of the curvature at W_0, x_i^T (Sigma_s + K lam)^-1
                        # x_i, estimated with lev_rank Gaussian directions (prob.project: n r/(2K) gradients, charged)
                        hs, Es = np.linalg.eigh(mom.Sigma)
                        Gs = rng.standard_normal((d, lev_rank)) / math.sqrt(lev_rank)
                        Zs = prob.project((Es * (np.maximum(hs, 0.0) + K * lam) ** -0.5) @ (Es.T @ Gs))
                        rows2 = np.einsum("ij,ij->i", Zs, Zs)
                        del Zs
                        m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
                        psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
                        b_imp = int(round(b * float(o["imp_share"]) * psi))
                        strat = b_imp > 0
                        b_perm = b - b_imp
                        stream = core.batches(prob, seed, b_perm, "rr")
                        diag["b_imp"], diag["psi_metric"] = b_imp, psi
                elif fresh:                            # probabilities at the current iterate: len(rows) gradients
                    if rec.room(len(rows) + b):
                        curC = prob.residuals(W, rows)
                        diag["curv_grads"] += len(rows)
                        Pr = prob.probabilities(curC, rows)
                        if table and not in_burn:      # the rows computed are written in the table as well
                            Gbar += prob.backproject(curC - R[rows], rows) / n
                            R[rows] = curC
                            kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
                            if dfl > 0:
                                table_diag(rows, Pr, kn)
                            kap[rows] = kn
                        set_floor()
                        mom.feed(rows, Pr, wts)
                else:                                  # probabilities read from the table (stale, free)
                    Pr = prob.probabilities(R[rows], rows)
                    Pr[kap[rows] == 1.0 - 1.0 / K] = 1.0 / K          # rows not written yet: W_0
                    set_floor()
                    mom.feed(rows, Pr, wts)
            elif recent:                               # "recent": the last rows visited, as they were computed
                rows = np.concatenate([r[0] for r in recent])[-s_rows:]
                Pr = np.concatenate([r[1] for r in recent])[-s_rows:]
                mom.feed(rows, Pr, np.full(len(rows), 1.0 / len(rows)))
            diag["refreshes"] += 1
            next_refresh = t + gap_refresh if t else first
            if t:
                gap_refresh = min(cap, max(gap_refresh + 1, int(round(gap_refresh * growth))))
        # ---- the batch and g_t
        if in_burn:
            idx = next(burn_stream)
        else:
            idx = next(stream)
            if pos >= n:
                pos = 0
                if strat:
                    vis[:] = False
        coef = None
        if strat and not in_burn:
            # half of the batch: the next rows of a permutation (a uniform sample of the rows not yet visited in
            # this pass); the other half: independent draws from p_i = (1 - floor) a_i/sum(a) + floor/n,
            # a_i = kappa_i |x_i|^2 at the table point. Each draw j is weighted by 1/(n Q_j), Q_j the density of
            # the mixture actually sampled: Q_j = (b_perm/b) 1[j unvisited]/u + (b_imp/b) p_j (balance heuristic).
            if (t - burn) % law_every == 0:
                a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
                sa = float(a.sum())
                plaw = np.full(n, 1.0 / n) if not sa > 0 else floor / n + a * ((1.0 - floor) / sa)
                Claw = np.cumsum(plaw)
            draws = np.minimum(np.searchsorted(Claw, rng.random(b_imp) * Claw[-1], side="right"), n - 1)
            npart, ntot = len(idx), len(idx) + b_imp
            rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
            Qd = (npart / ntot) * (~vis[rows_b]) / (n - pos) + (b_imp / ntot) * plaw[rows_b]
            coef = cnt / (n * Qd)
            vis[idx] = True
            pos += npart
            idx, nb = rows_b, ntot
        else:
            nb = len(idx)
        # ---- lineage accel: the point Y where the estimator is evaluated (W itself when both switches are off)
        Y = W
        if not in_burn:
            if o["nag"] and S_prev is not None and law.etap != 0.0:   # Nesterov: W moved by the momentum part
                Y = W - law.beta() * S_prev            # of the coming step
            if theta > 0:                              # Katyusha: pulled towards the mean of the table points
                if Yc is not None or Yp is not None:
                    fr = min(1.0, pos_a / n)
                    A = Yc if Yp is None else (Yp if Yc is None else fr * Yc + (1.0 - fr) * Yp)
                    Y = Y + theta * (A - Y)
                Yc = Y.copy() if Yc is None else Yc + (nb / (pos_a + nb)) * (Y - Yc)
                pos_a += nb
                if pos_a >= n:
                    Yp, Yc, pos_a = Yc, None, 0
        cur = prob.residuals(Y, idx)                   # one gradient per distinct row, charged
        if not table or in_burn:
            g = prob.backproject(cur, idx) / nb + lam * Y
        elif coef is not None:                         # weighted estimator and unweighted table update at once
            Dm = cur - R[idx]
            both = prob.backproject(np.hstack([Dm * coef[:, None], Dm]), idx)
            g = Gbar + lam * Y + both[:K] / nb
            Gbar += both[K:] / n
            R[idx] = cur
        else:
            dl = prob.backproject(cur - R[idx], idx)
            # under a permutation the batch is a uniform sample of the rows NOT YET visited in this pass (the stale
            # ones, or the unwritten ones during the first pass): the unbiased weight of its table correction is
            # the unvisited fraction ("rrw"); the rows already visited enter through the table mean only
            wgt = (n - pos) / n if (o["rrw"] and o["order"] in ("rr", "strat")) else 1.0
            g = Gbar + lam * Y + dl * (wgt / nb)
            Gbar += dl / n
            R[idx] = cur
            pos += nb
        Pb = None
        if matrix or o["second"] == "curv":
            Pb = prob.probabilities(cur, idx)          # no charge
        if strat and Pb is None and not in_burn:
            Pb = prob.probabilities(cur, idx)
        if kap is not None and table and not in_burn:
            kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pb, Pb), 0.0)
            if dfl > 0:
                table_diag(idx, Pb, kn)
            kap[idx] = kn
        if matrix:
            if o["curv_rows"] == "recent":
                recent.append((idx, Pb))
                while sum(len(r[0]) for r in recent[1:]) >= s_rows:
                    recent.pop(0)
        # ---- first moment
        t1 = t + 1
        if law is not None and not in_burn:
            bt = law.beta()
            if law.wants_restart(g, g):                # <g_t, last step> < 0: the last displacement goes uphill
                m[...] = 0.0
                if o["rscale"] is not None:            # v2: m^ = rscale * g_t at this update, then Adam's correction
                    law.bias = True
                    law.bprod = max(0.0, (1.0 - (1.0 - bt) / float(o["rscale"])) / bt)
            m *= bt
            m += (1 - bt) * g
            law.fed()
            mh = m / (1 - law.bprod) if (law.bias and 0.0 < law.bprod < 1.0) else m
        else:
            m *= b1
            m += (1 - b1) * g
            mh = m / (1 - b1 ** t1) if (bias and b1 > 0) else m
            if law is not None:
                law.bprod *= b1
        # ---- the step size
        if in_burn:
            eta = lr1
        elif o["schedule"] == "inv":
            eta = lr / (1.0 + t / (n / b))
        elif o["schedule"] == "geom" and q != 1.0:
            eta = lr * q ** (t * b / n)
        else:
            eta = lr
        if law is not None and not in_burn:
            eta *= law.eta_scale()
        # ---- second moment (diagonal shapes) and the step
        if matrix:
            N, nu = mom.apply(mh)
            if diag["nu_first"] is None:
                diag["nu_first"] = nu
            diag["nu_last"] = nu
            if clip0 is not None:
                rho = float(clip0) * (clip_q ** (t * b / n) if clip_q != 1.0 else 1.0)
                ln = mom.sigma_norm(N) if o["clip_norm"] == "sigma" else nu
                if eta * ln > rho:                     # the length of the step actually taken
                    eta = rho / ln
                    diag["clipped"] += 1
            S = eta * N
            if DEBUG and (t % DEBUG == 0):
                j = int(np.abs(S).max(axis=0).argmax())
                gn = float(np.linalg.norm(g))
                print(f"dbg t={t} passes={prob.grads / n:.2f} nu={nu:.3g} eta={eta:.3g} |g|={gn:.3g} "
                      f"|S|_Sigma={mom.sigma_norm(S):.3g} |S|max={np.abs(S).max():.3g} at feature {j} "
                      f"|W|max={np.abs(W).max():.3g} kapmean={kap.mean():.3g} refreshes={diag['refreshes']}", flush=True)
        else:
            if o["second"] == "grad2":
                s2 = g * g
            else:
                s2 = prob.backproject(Pb * (1.0 - Pb), idx, squared=True) / nb + lam
            v *= b2
            v += (1 - b2) * s2
            vh = v / (1 - b2 ** t1) if (bias and b2 > 0) else v
            den = np.sqrt(vh) if p == 0.5 else vh ** p
            if eps > 0:
                S = eta * mh / (den + eps)
            else:
                S = np.zeros_like(mh)
                np.divide(mh, den, out=S, where=den > 0)
                S *= eta
            if o["gauge"]:
                S = core.gauge(S)
        W -= S
        S_prev = S if not in_burn else None
        if law is not None and not in_burn:
            law.stepped(S, 1.0)
        t += 1
        if table and not in_burn and (t - burn) % (period * core.REMEAN_PASSES) == 0:
            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)
        rec.after_update(W)
    diag["updates"] = t
    if law is not None:
        diag["restarts"], diag["beta_mean"] = law.restarts, law.bsum / max(1, law.t)
    if matrix:
        diag["delta"] = mom.delta
    LAST.clear()
    LAST.update(diag)
    return W
