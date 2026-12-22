"""Scaled L-SVRG with the Adam-type diagonal preconditioner: Sadiev, Beznosikov, Almansoori, Kamzolov, Tappenden,
Takac, "Stochastic Gradient Methods with Preconditioned Updates", arXiv:2206.00285v2. Read on the rendered pages:
Algorithm 2 (page 9), the Adam preconditioner (Appendix C, page 29), the parameters (Section 6, pages 13-14, and
Table 4, page 18). The paper's own experiments use the Hutchinson preconditioner (4)-(7) (page 5); the protocol asks
for the Adam-type one, which the paper defines in Appendix C:
    D_t^2 = beta_t D_{t-1}^2 + (1 - beta_t) H_{J_t}^2,   beta_t = (beta - beta^(t+1)) / (1 - beta^(t+1)),
    H_{J_t}^2 = (1/|J_t|) sum_{j in J_t} grad f_j(w_t)^2 (entrywise),   D_0^2 = the same on a batch J_0 at w_0,
    Dhat_t = max(alpha, |D_t|) entrywise.
(beta_t makes D_t^2 the normalized exponential average sum_s beta^(t-s) H_s^2 / sum_s beta^(t-s), i.e. Adam's second
moment with its bias correction, of per-sample squared gradients.) Algorithm 2:
    z_0 = w_0, v_0 = grad P(w_0);  w_{t+1} = w_t - eta Dhat_t^{-1} v_t;
    z_{t+1} = w_t with probability p, z_t otherwise   (see the deviation below);
    batches i_{t+1} (for v) and J_{t+1} (for D) drawn independently;
    v_{t+1} = grad f_{i_{t+1}}(w_{t+1}) - grad f_{i_{t+1}}(z_{t+1}) + grad P(z_{t+1}).
Here f_j carries the ridge term (P = F), so grad f_j(w) = r_j(w) x_j^T + lam w.

Costs, all counted: the full gradient at w_0 (1 pass; D_0 reuses the residuals of J_0 from it, no extra charge),
per step 2|i| gradients for v (the batch at w_{t+1} and at z_{t+1}), |J| = b gradients for the preconditioner, and a
full pass at each snapshot refresh.

Fixed (published values): beta = 0.999 ("a good starting point in general", page 14); alpha = 1e-3 (middle of the
published grid {1e-1, 1e-3, 1e-7}, Table 4, page 18; the paper tunes it per dataset); |J_0| = 100 ("we initialized
D0 with a size 100 minibatch in most of our experiments", page 19, said of the Hutchinson D_0); |i| = |J| = b (the
paper fixes the batch size to 128, page 13); p = b/(n + b), the minibatch form of the p = 1/(n+1) of Corollaries 3-4
(pages 9-10): one snapshot refresh per pass on average.
Deviation: the box of Algorithm 2 (and the text, page 8) prints "z_{t+1} = z_t with probability p, w_t with
probability 1 - p"; with p = 1/(n+1) that would refresh the snapshot (a full gradient) at almost every step, so it is
read as the usual loopless SVRG (Kovalev et al.): refresh with probability p.
Tuned: eta. The theoretical steps (Theorems 3-4) involve unknown constants and are not practical; the paper scans eta
on {2^-20, ..., 2^4}, so default None. Box centred on D_typ / (3 L_b), with D_typ = sqrt((K-1)/K^2) * RMS of the
features (the size of the preconditioner at W_0 for balanced classes) and L_b the cheap minibatch smoothness constant
of saga.py (L replaced by the mean of the L_i): the preconditioned step eta / D then starts near the step of SAGA's
box centre."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA, ALPHA, J0 = 0.999, 1e-3, 100


def center(prob):
    """D_typ / (3 L_b) from free statistics (no gradient charge)."""
    n, b, K, lam = prob.n, prob.b, prob.K, prob.lam
    rows, cols = prob.feature_stats()
    Lmax, Lbar = 0.5 * float(rows.max()) + lam, 0.5 * float(rows.mean()) + lam
    Lb = n * (b - 1) / (b * (n - 1)) * Lbar + (n - b) / (b * (n - 1)) * Lmax
    Dtyp = np.sqrt((K - 1) / K ** 2) * float(np.sqrt(np.mean(cols ** 2)))
    return Dtyp / (3.0 * Lb)


SPEC = {
    "name": "scaled_lsvrg",
    "hypers": {"lr": {"center": center, "kind": "log"}},
    "fixed": {"beta": BETA, "alpha": ALPHA, "J0": J0, "precond_batch": "b, independent of the gradient batch",
              "p": "b/(n+b)", "snapshot": "w_t (Algorithm 2)", "preconditioner": "Adam (Appendix C)"},
    "default": None,
    "source": "Sadiev et al., arXiv:2206.00285v2: Algorithm 2 page 9, Adam preconditioner Appendix C page 29, "
              "beta = 0.999 page 14, grid of eta, alpha, beta Table 4 page 18, batch 128 page 13, |J_0| = 100 "
              "page 19, p = 1/(n+1) Corollaries 3-4 pages 9-10 (all read on the rendered pages)",
    "needs_dense": False,
}


def sq_grad_mean(prob, W, R, idx):
    """(1/|J|) sum_{j in J} (r_j x_j^T + lam W)^2 entrywise, from the residuals R of the rows idx (no charge: the
    residuals were charged when computed)."""
    m, lam = len(idx), prob.lam
    A = prob.backproject(R * R, idx, squared=True) / m          # mean of r_jk^2 x_jl^2
    B = prob.backproject(R, idx) / m                             # mean of r_jk x_jl
    return A + (2.0 * lam) * W * B + (lam * lam) * W * W


def run(prob, cfg, seed, rec):
    n, K, d, b, lam = prob.n, prob.K, prob.d, prob.b, prob.lam
    eta = float(cfg["lr"])
    p = b / (n + b)
    # the batches i_t are the common stream of the seed (core.batches uses SeedSequence(seed).spawn(2)[0]); the
    # coins of the snapshot and the preconditioner batches J_t use the other child of the same seed
    stream = core.batches(prob, seed, b)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    W = np.zeros((K, d))
    R0 = prob.full_residuals(W)                                  # z_0 = w_0, v_0 = grad P(w_0): one pass
    gz = prob.full_backproject(R0) / n + lam * W                 # grad P at the snapshot
    z = W.copy()
    v = gz.copy()
    j0 = np.sort(rng.choice(n, min(n, J0), replace=False))
    D2 = sq_grad_mean(prob, W, R0[j0], j0)                       # D_0^2: rows of the full pass, no extra charge
    del R0
    rec.note_memory(5 * K * d)                                   # z, grad P(z), v, D^2, previous iterate
    t = 0
    while not rec.stop:
        Dhat = np.maximum(ALPHA, np.sqrt(D2))
        W_prev = W
        W = W - eta * v / Dhat                                   # step 4
        t += 1
        rec.after_update(W)
        refresh = rng.random() < p                               # step 5 (refresh with probability p)
        if rec.stop or not rec.room(3 * b + (n if refresh else 0)):
            break
        if refresh:
            z = W_prev                                           # z_{t+1} = w_t
            gz = prob.full_backproject(prob.full_residuals(z)) / n + lam * z
        idx = next(stream)                                       # step 6: i_{t+1}, then J_{t+1} independently
        Rw = prob.residuals(W, idx)
        Rz = prob.residuals(z, idx)
        v = prob.backproject(Rw - Rz, idx) / len(idx) + lam * (W - z) + gz      # step 7
        jdx = np.sort(rng.choice(n, b, replace=False))
        Rj = prob.residuals(W, jdx)                              # grad f_j(w_{t+1}), j in J_{t+1}: b gradients
        bt = (BETA - BETA ** (t + 1)) / (1.0 - BETA ** (t + 1))  # beta_{t} of Appendix C for D_t, t >= 1
        D2 *= bt
        D2 += (1.0 - bt) * sq_grad_mean(prob, W, Rj, jdx)        # step 8
    return W
