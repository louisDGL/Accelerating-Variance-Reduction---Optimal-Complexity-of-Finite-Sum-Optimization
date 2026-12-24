"""Step laws without a tuned step for table-fed Adam (lineage stepfree, second round of the Adam study, 23 Dec 2026).
Not a method file: a module that an engine imports. Two pieces, independent of each other.

1. CurvatureLaw: eta_t = c / lam_t, where lam_t tracks the largest eigenvalue of P_t H_B(W_t), the Hessian of the
   batch objective seen through the preconditioner P_t that the step uses (for Adam: P_t = 1/(sqrt(V_t) + eps)).
   lam_t is a running power iteration: one Hessian-vector product ON THE BATCH OF THE STEP every `every` updates
   (charged len(batch) gradients by prob.hess_vec_residuals: the overhead in passes is 1/every), `warm` products at
   the first update. The step eta_t P_t m_t is then invariant to the scale of P_t (hence of V_t and of eps): the
   normalized step c is a pure number, the same on every dataset, and when V_t shrinks with the residuals the law
   lowers eta_t in proportion (the growth of the effective step that makes a constant lr leave the target is
   removed).
   Estimates kept: "rq" the Rayleigh quotient <z, H z>/<z, P^-1 z> (a lower bound of the largest eigenvalue for any
   z; unbiased over the batch for a fixed z), "nr" the norm growth |P H z|/|z| (what a power iteration reads; on a
   batch it also sees the batch's own top direction). The law uses a geometric running mean of one of them.

2. batch_variance: the variance of the table correction of one batch, read off the batch at no charge:
       sigma2 = (1/b^2) <backproject((r - T)^2, squared), P> - (1/b) |delta/b|^2_P
   (within-batch second moment of the per-sample corrections minus the square of their mean, in the metric P).
   It lets a law see the variance-reduced regime (sigma2 << |m|^2_P) without any extra gradient.
"""
import numpy as np


def _gauge(S):
    S -= S.mean(axis=0, keepdims=True)
    return S


class CurvatureLaw:
    def __init__(self, prob, seed, every=8, warm=6, smooth=0.8, kind="rq", gauge=True):
        self.prob, self.every, self.warm, self.smooth, self.kind, self.gauge = prob, int(every), int(warm), \
            float(smooth), kind, gauge
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # child 0 draws the batches
        z = rng.standard_normal((prob.K, prob.d))
        if gauge:
            _gauge(z)
        self.z = z / np.linalg.norm(z)
        self.q = None                      # z = P q for the P of the last product (so that P^-1 z = q)
        self.log_rq = self.log_nr = None
        self.rq = self.nr = None
        self.count = 0
        self.trace = []

    def due(self, t):
        """t = updates already made. True when a product is due before update t + 1."""
        return t == 0 or t % self.every == 0

    def _product(self, W, idx, cur, apply_P, apply_Pinv):
        prob, z = self.prob, self.z
        nb = len(idx)
        A = prob.hess_vec_residuals(W, z, idx, R=cur)                 # charged nb gradients
        y = np.ascontiguousarray(prob.backproject(A, idx)) / nb + prob.lam * z
        zy = float(np.vdot(z, y))
        if apply_Pinv is not None:
            zz = float(np.vdot(z, apply_Pinv(z)))
        elif self.q is not None:
            zz = float(np.vdot(z, self.q))
        else:
            zz = None
        u = apply_P(y)
        if self.gauge:
            u = _gauge(np.array(u, copy=True))
        nu = float(np.linalg.norm(u))
        nr = nu / float(np.linalg.norm(z))
        rq = zy / zz if (zz is not None and zz > 0 and zy > 0) else nr
        if nu > 0 and np.isfinite(nu):
            self.z = u / nu
            self.q = y / nu
        return rq, nr

    def update(self, t, W, idx, cur, apply_P, apply_Pinv=None):
        """Call before update t + 1 when due(t). Returns the present estimate lam_t."""
        k = self.warm if t == 0 else 1
        for _ in range(k):
            rq, nr = self._product(W, idx, cur, apply_P, apply_Pinv)
        if not (np.isfinite(rq) and rq > 0 and np.isfinite(nr) and nr > 0):
            return self.value()
        if self.log_rq is None:
            self.log_rq, self.log_nr = np.log(rq), np.log(nr)
        else:
            s = self.smooth
            self.log_rq = s * self.log_rq + (1 - s) * np.log(rq)
            self.log_nr = s * self.log_nr + (1 - s) * np.log(nr)
        self.rq, self.nr = rq, nr
        self.count += k
        return self.value()

    def value(self, kind=None):
        v = self.log_rq if (kind or self.kind) == "rq" else self.log_nr
        return float(np.exp(v)) if v is not None else None


def batch_variance(prob, dres, delta, idx, pdiag):
    """Variance of the batch mean of the per-sample corrections (r_i - T_i) x_i^T in the diagonal metric pdiag
    (K x d), estimated within the batch; no charge. dres = r - T on the batch (nb x K), delta = dres^T X[idx]."""
    nb = len(idx)
    second = float(np.vdot(np.ascontiguousarray(prob.backproject(dres * dres, idx, squared=True)), pdiag)) / nb
    mean2 = float(np.vdot(delta * pdiag, delta)) / (nb * nb)
    return max(second - mean2, 0.0) / max(nb - 1, 1)


class SnrLaw:
    """Step law driven by the free variance statistic: the step is raised while the momentum is mostly signal and
    lowered when it is mostly noise.

    With m_t = beta1 m_{t-1} + (1 - beta1) g_t and an estimator g_t of variance sigma2 (metric P), a momentum made of
    noise alone has |m|^2_P = sigma2 (1 - beta1)/(1 + beta1). The law keeps running means S of sigma2_t
    (batch_variance, no charge) and M of |mhat_t|^2_P and reads the signal-to-noise ratio of the momentum
        snr_t = ((1 + beta1)/(1 - beta1)) * M / S - 1          (0: pure noise).
    Update, once per step:  log eta += gain * (b/n) * clip(log(snr_t / target), -1, 1),
    so the step changes by at most a factor exp(gain) per pass. lo, hi: bounds of eta (used when the law is a
    multiplier of another law: eta0 = 1, lo = 1, hi = the largest boost). Optional cap eta <= cmax / lam_t (lam_t from
    CurvatureLaw) and optional guard on the paired loss difference dloss (mean over the batch of the loss now minus
    the loss of the same rows at their last visit, both read off the residuals at no charge): when its running mean
    is positive the objective went up over the last pass and the step is lowered at three times the usual rate.
    """

    def __init__(self, n, b, beta1, eta0, target=1.0, gain=2.0, mem=0.95, start=20, cmax=None, guard=True,
                 lo=None, hi=None):
        self.lo = None if lo is None else float(np.log(lo))
        self.hi = None if hi is None else float(np.log(hi))
        self.rate = float(gain) * b / n
        self.rmax = (1.0 + beta1) / (1.0 - beta1)
        self.log_eta = float(np.log(eta0))
        self.target, self.mem, self.start, self.cmax, self.guard = float(target), float(mem), int(start), cmax, guard
        self.S = self.M = 0.0
        self.D = 0.0
        self.memD = 1.0 - 4.0 * b / n if n > 8 * b else 0.5         # paired loss difference: a quarter of a pass
        self.k = 0
        self.snr = None

    def step(self, s2, mm, lam_hat=None, dloss=None, active=True):
        a = self.mem
        self.S = a * self.S + (1 - a) * s2
        self.M = a * self.M + (1 - a) * mm
        self.k += 1
        if dloss is not None:
            self.D = self.memD * self.D + (1 - self.memD) * dloss
        if active and self.k >= self.start and self.S > 0 and self.M > 0:
            self.snr = max(self.rmax * self.M / self.S - 1.0, 1e-3)
            e = float(np.clip(np.log(self.snr / self.target), -1.0, 1.0))
            if self.guard and dloss is not None and self.D > 0:
                e = -3.0
            self.log_eta += self.rate * e
            if self.lo is not None:
                self.log_eta = max(self.log_eta, self.lo)
            if self.hi is not None:
                self.log_eta = min(self.log_eta, self.hi)
        if self.cmax is not None and lam_hat:
            self.log_eta = min(self.log_eta, float(np.log(self.cmax / lam_hat)))
        return float(np.exp(self.log_eta))


class RowLaw:
    """The largest per-sample smoothness read off the table at no charge:
        L_row = q-quantile over the rows i of  h(p_i) |x_i|^2,   h(p) = min(max_k p_k, 1 - sum_k p_k^2),
    an upper bound of the largest eigenvalue of diag(p) - p p^T (which is below diag(p) and below its trace; exact
    for two classes and at the uniform p), p_i = the probabilities stored in the table (row never visited: the
    uniform p), |x_i|^2 from prob.feature_stats() (free statistic; its time counts). Recomputed every `every`
    updates (O(n K) flops). The engine multiplies it by the mean of the diagonal preconditioner: for a table
    estimator on batches of b rows the step must stay below a multiple of b / L_row (the weight of one row in its
    own batch), whatever the curvature of the mean objective.
    trace_bound=True: h(p) = 1 - sum_k p_k^2 alone (the first version; K - 1 times too large at the uniform p)."""

    def __init__(self, prob, every, q=1.0, trace_bound=False):
        self.prob, self.every, self.q, self.trace_bound = prob, int(every), float(q), trace_bound
        self.rows, cols = prob.feature_stats()
        self.colw = cols * cols / float((cols * cols).sum())   # share of each feature in the mean squared row norm
        self.L = None

    def pmean(self, pdiag, energy=True):
        """Scalar that stands for the diagonal preconditioner in x_i^T P x_i ~ |x_i|^2 pmean: the mean of P over the
        classes and the features, each feature weighted by its share of the mean squared row norm (energy=True: a
        feature that no row carries does not count; on data whose columns have the same mean square it is the plain
        mean) or the plain mean (energy=False)."""
        if energy:
            return float(pdiag.mean(axis=0) @ self.colw)
        return float(pdiag.mean())

    @staticmethod
    def pmean_weighted(pdiag, Q):
        """The mean of P weighted by a nonnegative K x d statistic Q (for instance the table second moment
        sum_i r_ik^2 x_ij^2 / n: the energy of each feature in the rows whose residuals are large). None if Q = 0."""
        sq = float(Q.sum())
        return float(np.vdot(Q, pdiag)) / sq if sq > 0 else None

    def value(self, t, R, seen=None, unseen=1.0):
        """unseen: weight of the rows not yet visited (their h is that of the uniform p times `unseen`; 0: they do
        not count, the first visit of a row has no table entry to overshoot)."""
        if self.L is None or t % self.every == 0:
            P = self.prob.probabilities(R)
            h = 1.0 - (P * P).sum(axis=1)
            if not self.trace_bound:
                np.minimum(h, P.max(axis=1), out=h)
            if seen is not None:
                h[~seen] = unseen * ((1.0 - 1.0 / self.prob.K) if self.trace_bound else 1.0 / self.prob.K)
            v = h * self.rows
            self.L = float(v.max() if self.q >= 1.0 else np.quantile(v, self.q))
        return self.L
