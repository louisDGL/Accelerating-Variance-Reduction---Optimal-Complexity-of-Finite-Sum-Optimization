"""Acceleration wrapper at no gradient cost, VERSION 2 (lineage freecurv; no SPEC: a helper, not a method file).
Version 1 is _fc_accel.py (submitted with fc_visit_aa, immutable); version 2 adds the acceptance test `gain`
and is otherwise the same code.

GradAnderson: Anderson acceleration on WINDOW AVERAGES of the iterates and of the gradient estimates that a
stochastic method computes anyway. It touches no data and charges nothing.

Why window averages of (iterate, gradient estimate). A table-fed (SAGA-type) estimator g_t is an unbiased estimate
of grad F(W_t). Over a window of w updates, gbar = mean g_t and Wbar = mean W_t satisfy, for a quadratic F,
E[gbar] = grad F(Wbar) exactly, whatever path the iterates followed (also across a jump). The pairs (Wbar_j, gbar_j)
of the last M windows are therefore M noisy samples of the gradient field, and for a quadratic the gradient at an
affine combination sum_j c_j Wbar_j (sum c = 1) is sum_j c_j gbar_j. The wrapper picks

    c = argmin_{1^T c = 1}  | sum_j c_j gbar_j |^2  +  reg * (tr(G^T G)/M) * |c|^2        (G = [gbar_1 .. gbar_M])

(the regularised least squares of Scieur, d'Aspremont and Bach, "Regularized nonlinear acceleration",
arXiv:1606.04133, with the gradient samples in the place of the fixed-point residuals x_{i+1} - x_i: for a
gradient step x_{i+1} - x_i = -eta grad F(x_i) the two coincide), and returns the displacement

    Delta = sum_j c_j (Wbar_j - Wbar_M),

to be ADDED to the present iterate (not: the iterate replaced by the combination, which would throw away the half
window travelled since Wbar_M). With c = e_M (no acceleration found) Delta = 0. The history is kept across jumps:
the pairs stay valid samples of the gradient field.

Safeguards (no data access): the regularisation `reg`; a cap `cmax` on sum_j |c_j| (a noisy, nearly singular
system gives huge coefficients of both signs: the jump is then skipped); `start` (no jump before that many
passes: the early phase is not linear).

What is fed as "g" (the caller chooses): the gradient estimate, or the STEP the method is about to take
(eta P(V) m: the residual of the method's own fixed-point map, i.e. the gradient in the method's metric). With an
ill-conditioned problem the Euclidean norm of the raw gradient is blind to the slow directions; the step is the
quantity Anderson acceleration is defined on.
Trigger slow=theta (None: off): a jump is made only if the residual norm of the newest window is at least
theta^(passes spanned by the memory) times that of the oldest, i.e. if the method's own contraction is slower than
a factor theta per pass. A method that is converging fast is left alone (on the fast datasets a jump costs half a
pass to one pass: note, Section 6.3).
Acceptance test gain=gamma (None: off; added in version 2 of this file, _fc_accel2.py): a jump is made only if the
predicted residual |sum_j c_j r_j| is at most gamma times the norm of the newest residual. With M windows of pure
noise the least squares already predict a factor 1/sqrt(M): gamma must be well below that to mean anything.
Options: restart=True clears the history after each jump (the classical restarted form); guard=True puts each jump
on probation for one window: if the mean residual of the next window is larger in norm than the last one before
the jump, the displacement is undone (W -= Delta) and the history is cleared. No data access in either.

Use in any loop (4 lines):
    acc = GradAnderson(prob.n, prob.b, win=0.25, mem=6, reg=1e-3, cmax=30.0, start=2.0)
    ...                                   # in the loop, after the estimator g of this update is known, BEFORE the step:
    delta = acc.observe(W, g, nb)         # nb = rows of this batch; None, or the displacement at a window end
    if delta is not None: W += delta
Memory: 2 M arrays of the size of W.
"""
import numpy as np


class GradAnderson:
    def __init__(self, n, b, win=0.25, mem=6, reg=1e-3, cmax=30.0, start=2.0, restart=False, guard=False, slow=None, gain=None):
        self.n, self.win_rows = n, max(float(b), float(win) * n)
        self.restart, self.guard = bool(restart), bool(guard)
        self.slow, self.fast = (None if slow is None else float(slow)), 0
        self.gain, self.weak = (None if gain is None else float(gain)), 0
        self.pending, self.undone = None, 0      # guard: (Delta, norm of the last residual before the jump)
        self.mem, self.reg, self.cmax, self.start_rows = int(mem), float(reg), float(cmax), float(start) * n
        self.Ws, self.Gs = [], []
        self.sw = self.sg = None
        self.rows = 0.0            # rows in the running window
        self.total = 0.0           # rows since the start
        self.jumps = self.skips = 0
        self.last_c = None

    def observe(self, W, g, nb):
        """Feed the iterate W (before its step) and the gradient estimate g at W. Returns None or Delta."""
        if self.sw is None:
            self.sw, self.sg = np.zeros_like(W), np.zeros_like(W)
        self.sw += nb * W
        self.sg += nb * g
        self.rows += nb
        self.total += nb
        if self.rows < self.win_rows:
            return None
        self.Ws.append(self.sw / self.rows)
        self.Gs.append(self.sg / self.rows)
        self.sw, self.sg, self.rows = None, None, 0.0
        if len(self.Ws) > self.mem:
            self.Ws.pop(0)
            self.Gs.pop(0)
        if self.pending is not None:               # guard: the window after a jump must not have a larger residual
            d_old, r_old = self.pending
            self.pending = None
            if float(np.linalg.norm(self.Gs[-1])) > r_old:
                self.undone += 1
                self.Ws, self.Gs = [], []          # the samples around the bad jump are dropped
                return -d_old
        M = len(self.Ws)
        if M < 2 or self.total < self.start_rows:
            return None
        if self.slow is not None:                  # trigger: accelerate only a slowly contracting method
            span = (M - 1) * self.win_rows / self.n
            if float(np.linalg.norm(self.Gs[-1])) < float(np.linalg.norm(self.Gs[0])) * self.slow ** span:
                self.fast += 1
                return None
        G = np.stack([x.ravel() for x in self.Gs], axis=1)          # (size, M)
        A = G.T @ G
        A0 = A
        tr = float(np.trace(A)) / M
        if not np.isfinite(tr) or tr <= 0.0:
            return None
        A = A + self.reg * tr * np.eye(M)
        try:
            z = np.linalg.solve(A, np.ones(M))
        except np.linalg.LinAlgError:
            self.skips += 1
            return None
        sz = float(z.sum())
        if not np.isfinite(sz) or sz <= 0.0:
            self.skips += 1
            return None
        c = z / sz
        self.last_c = c
        if float(np.abs(c).sum()) > self.cmax:
            self.skips += 1
            return None
        if self.gain is not None:                  # acceptance test: the predicted residual must be much smaller
            pred = float(np.sqrt(max(0.0, float(c @ A0 @ c))))
            if pred > self.gain * float(np.sqrt(A0[-1, -1])):
                self.weak += 1
                return None
        delta = np.zeros_like(self.Ws[-1])
        for j in range(M - 1):
            delta += c[j] * (self.Ws[j] - self.Ws[-1])
        self.jumps += 1
        if self.guard:
            self.pending = (delta, float(np.linalg.norm(self.Gs[-1])))
        if self.restart:
            self.Ws, self.Gs = [], []
        return delta
