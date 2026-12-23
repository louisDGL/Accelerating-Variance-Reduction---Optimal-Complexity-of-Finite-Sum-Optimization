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
