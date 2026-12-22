"""Minibatch SAG (stochastic average gradient) of Schmidt, Le Roux and Bach; default track with their Lipschitz line
search, tuned track with a constant step.

Source: M. Schmidt, N. Le Roux, F. Bach, "Minimizing finite sums with the stochastic average gradient", Mathematical
Programming 162 (2017); arXiv:1309.2388v2. Read on the rendered pages of the arXiv PDF (pdftoppm -r 110):
- Algorithm 2, page 12 (SAG for (lam/2)||x||^2 + (1/n) sum_i l_i(a_i^T x)): the memory y_i starts at 0 (no initial
  pass), d = sum of the stored loss gradients, m = number of distinct samples seen so far, and the update is
  x <- (1 - alpha lam) x - (alpha / m) d (written there with x = kappa z for sparse data: same arithmetic).
- Section 4.5, page 13: in the experiments the step is alpha = 1/L (it "always converged and often performed better
  than" the 1/(16 L) of the theory).
- Section 4.6, page 13 (line search when L is not known): start from an estimate L^0 and double it whenever
      f_ik(x^k - f'_ik(x^k) / L^k) <= f_ik(x^k) - ||f'_ik(x^k)||^2 / (2 L^k)
  fails; do the test only when ||f'_ik(x^k)||^2 > 1e-8; start each iteration from L^k = L^{k-1} 2^(-1/n), so that the
  estimate is halved after n iterations without violation; for l2-regularized objectives search the constant of the
  loss l_i and add lam.
- Section 4.7, page 14: with mini-batches the Lipschitz condition is the one of the batch average (1/|B|) sum_B f_i.

Minibatch version (the choices not fixed by the source are marked):
- the line-search test is made on the batch average of the loss, with the batch gradient g_B = R_B^T X_B / |B|;
- the decay per iteration is 2^(-b/n) (one pass of n/b iterations halves the estimate, as 2^(-1/n) does for b = 1);
- L^0 is not given by the source: we take the mean of the loss constants, 0.5 mean_i ||x_i||^2 (the softmax loss of
  one sample has a Hessian at most ||x_i||^2 / 2), a valid constant for a batch of average rows (Section 4.7);
- the loss at the current point is read from the residuals already charged for the gradient: the residual row is
  p_i - e_{y_i}, whose only negative entry is p_{y_i} - 1, so l_i = -log p_{y_i} = -log1p(min_k R_ik);
- the loss at a trial point is a forward pass only: the logits X_B W^T come from the counted primitive prob.project,
  charged |B|/2 gradients (K directions per row: |B| K/(2K), the accounting of Amendment A1.7 (a) of the protocol),
  and the labels of the batch are read from the residuals already computed (probabilities - residuals is the
  one-hot row; no access to the features). Every iteration of the default track is therefore charged at least
  1.5 |B| gradients. (Until 22 Dec 2026, 22:35 a trial was a call of prob.residuals charged |B|, written before
  prob.project existed: the default track paid 2|B| per iteration; changed by the checker "sources".)
- The non-uniform sampling of Sections 4.8 and 5.5 (pages 14-16 and 24) is not implemented: it needs per-sample
  Lipschitz estimates with their own line searches, sampling in proportion to L_i + c and an interpolated step.
The tuned track is the same iteration with a constant step alpha = lr and no line search (no trial evaluations).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

MAX_DOUBLINGS = 60          # safety cap of the line search (a non-finite loss would otherwise loop forever)
TEST_THRESHOLD = 1e-8       # Section 4.6: test only when ||f'||^2 > 1e-8


def mean_loss_constant(prob):
    """0.5 * mean_i ||x_i||^2: the mean of the Lipschitz constants of the loss gradients (no regularizer)."""
    return 0.5 * float(prob.feature_stats()[0].mean())


def default(prob):
    return {"L0": mean_loss_constant(prob)}


SPEC = {
    "name": "sag_ls",
    # tuned track: constant step; the box is centred on 1/L_mean with L_mean = 0.5 mean ||x_i||^2 + lam, the step
    # 1/L of Section 4.5 with the minibatch constant L_mean of Section 4.7
    "hypers": {"lr": {"center": lambda prob: 1.0 / (mean_loss_constant(prob) + prob.lam), "kind": "log"}},
    "fixed": {"order": "iid", "ls_decay_per_pass": 0.5, "ls_test_threshold": TEST_THRESHOLD,
              "memory_start": "zero, normalized by the number of distinct samples seen (Algorithm 2)"},
    "default": default,      # line search started at L0 (Section 4.6); L0 is our choice, see the docstring
    "source": "Schmidt, Le Roux, Bach, Math. Program. 2017, arXiv:1309.2388v2: Algorithm 2 (page 12), step 1/L "
              "(Section 4.5, page 13), line search (Section 4.6, page 13), mini-batches (Section 4.7, page 14); "
              "read on the rendered PDF pages",
    "needs_dense": False,
}


def batch_loss(Rb):
    """Mean loss of the rows of a residual block (see the docstring): -log p_y = -log1p(min_k R_ik)."""
    return float(-np.log1p(Rb.min(axis=1)).mean())


def batch_labels(prob, Rb, idx):
    """Labels of the rows idx, from residuals already computed on them (no charge, no access to the features)."""
    return np.argmax(prob.probabilities(Rb, idx) - Rb, axis=1)


def trial_loss(prob, W, idx, y):
    """Mean loss of the rows idx at W from a forward pass: charged len(idx)/2 gradients by prob.project."""
    Z = prob.project(W.T, idx)
    top = Z.max(axis=1)
    lse = np.log(np.exp(Z - top[:, None]).sum(axis=1)) + top
    return float((lse - Z[np.arange(len(y)), y]).mean())


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    line_search = "lr" not in cfg
    L = float(cfg["L0"]) if line_search else None      # estimate of the Lipschitz constant of the loss part
    decay = 2.0 ** (-b / n)
    W = np.zeros((K, d))
    R = np.zeros((n, K))                                # stored residuals (memory y_i = 0 at the start)
    seen = np.zeros(n, dtype=bool)
    m = 0                                               # distinct samples seen so far
    dsum = np.zeros((K, d))                             # sum of the stored loss gradients = R^T X
    rec.note_memory(n * K + K * d)
    period = max(1, round(n / b)) * core.REMEAN_PASSES  # recompute dsum from the table as saga_run does
    stream = core.batches(prob, seed, b, SPEC["fixed"]["order"])
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        cur = prob.residuals(W, idx)
        if line_search:
            L *= decay
            g = prob.backproject(cur, idx) / len(idx)   # gradient of the batch-average loss at W
            gg = float(np.vdot(g, g))
            if gg > TEST_THRESHOLD:
                f_now = batch_loss(cur)
                labels = batch_labels(prob, cur, idx)
                # (a non-finite f_now, a sample of probability below 1e-16, would accept any L: no test then)
                for _ in range(MAX_DOUBLINGS if np.isfinite(f_now) else 0):
                    if not rec.room(len(idx) / 2.0):
                        break
                    f_trial = trial_loss(prob, W - g / L, idx, labels)
                    if f_trial <= f_now - gg / (2.0 * L):
                        break
                    L *= 2.0
            alpha = 1.0 / (L + lam)
        else:
            alpha = cfg["lr"]
        old = R[idx]
        dsum += prob.backproject(cur - old, idx)
        R[idx] = cur
        new = ~seen[idx]
        m += int(new.sum())
        seen[idx] = True
        W *= 1.0 - alpha * lam                          # x <- (1 - alpha lam) x - (alpha / m) d
        W -= (alpha / m) * dsum
        t += 1
        if t % period == 0:
            dsum[...] = prob.full_backproject(R)        # not charged (no new gradient); its time counts
        rec.after_update(W)
    return W
