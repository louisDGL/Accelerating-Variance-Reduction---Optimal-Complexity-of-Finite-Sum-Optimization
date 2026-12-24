"""fc_slbfgs.py with the residuals of the reference point kept (n K floats): 3 passes per epoch instead of 4, same iterates."""
"""Stochastic L-BFGS (SLBFGS) of Moritz, Nishihara and Jordan: SVRG steps in an L-BFGS metric built from
subsampled Hessian-vector products. A PUBLISHED method added under the protocol (A4.6, A6.2): a method to beat.

Source: P. Moritz, R. Nishihara, M. I. Jordan, "A Linearly-Convergent Stochastic L-BFGS Algorithm", AISTATS 2016;
arXiv:1508.02087. Read on the rendered pages of the arXiv PDF:
- Algorithm 1, page 3: r = 0, H_0 = I; epoch k: full gradient mu_k = grad f(w_k), x_0 = w_k; for t = 0..m-1:
  minibatch S, v_t = grad f_S(x_t) - grad f_S(w_k) + mu_k, x_{t+1} = x_t - eta H_r v_t; if t = 0 mod L: r <- r + 1,
  u_r = (1/L) sum_{j=t-L}^{t-1} x_j, sample T_r, s_r = u_r - u_{r-1}, y_r = Hessian of f on T_r at u_r times s_r,
  H_r defined as in Section 2.1; w_{k+1} = x_i for a randomly chosen i in {0..m-1}.
- Section 2.1, eq. (4), page 3: rho_j = 1/(s_j^T y_j), H_r^(j) = (I - rho_j s_j y_j^T)^T H_r^(j-1) (I - rho_j s_j
  y_j^T) + rho_j s_j s_j^T for r - M + 1 <= j <= r, started at H_r^(r-M) = (s_r^T y_r / |y_r|^2) I; products H_r v
  by the two-loop recursion.
- Section 6, page 6: "we set the batch size b to either 20 or 100, we set the Hessian batch size b_H to 10b or
  20b, we set the Hessian update interval L to 10, we set the memory size M to 10, and we set the number of
  stochastic updates m to N/b. We optimize the learning rate via grid search. SLBFGS and SVRG use a constant step
  size." Initial point: zeros.

As implemented here (every choice the source leaves open is said):
- b = prob.b (the batch size of the cell), b_H = 10 b (the smaller of the two published values: the cheaper one),
  L = 10, M = 10, m = round(n/b), constant eta (tuned), W_0 = 0; F includes the ridge term, so y_r includes lam s_r.
- The counter t of "t = 0 mod L" runs over the inner steps of ALL epochs (the source restarts t at each epoch; at
  t = 0 of an epoch its window x_{t-L}..x_{t-1} would lie in the previous epoch, which is what a global counter
  gives). u_0 is not defined by Algorithm 1: the first pair is formed at the second correction (s_2 = u_2 - u_1);
  until then H = I, as line 2 states.
- Line 18 (w_{k+1} = a random inner iterate) is what the proof uses. cfg["_option"] = "II" gives it; the file
  measured uses OPTION I, w_{k+1} = x_m (the last inner iterate), as svrg_bb.py of the roster does, because it is
  the stronger method to beat (one run each on seeds below 10 in the note).
- Costs, as the roster charges SVRG (svrg_bb.py, lsvrg.py): n gradients per epoch for mu_k, 2b per inner step,
  b_H per Hessian-vector product (prob.hess_vec_residuals): 1 + 2 + 1 = 4 passes per epoch of m = n/b steps.
- Batches: the common stream core.batches ("iid"); the Hessian batches T_r and the index of option II use their
  own generators derived from the seed.
Tuned: eta alone (one hyperparameter, 24 configurations). Centre and default: eta = 0.02, a constant. The source
gives no rule for eta (grid search); its figures show selected values far below 1. First centre tried:
sqrt(min(1, 1/L_mean)) (0.13 to 1 on four datasets): it diverged on all four (seed 0); the best of
{0.003, 0.01, 0.03, 0.1, 0.3, 1} was 0.01 or 0.03 on mushrooms, phishing, rcv1 and ijcnn1 (seed 0), whatever
L_mean: THE CENTRE 0.02 IS ADJUSTED ON THESE DATASETS, in favour of the published method. The box (ratio 4, 8
values, one edge extension) covers 1.6e-4 to 2.6.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

L_UPDATE, MEMORY, HESS_BATCH = 10, 10, 10        # L, M, b_H / b (Section 6, page 6)


CENTER = 0.02

SPEC = {
    "name": "slbfgs_sr",
    "hypers": {"lr": {"center": CENTER, "kind": "log"}},
    "fixed": {"order": "iid", "L": L_UPDATE, "M": MEMORY, "hess_batch": "10 b", "m": "round(n/b) inner steps",
              "option": "I (last inner iterate); cfg _option = 'II' gives line 18 of Algorithm 1"},
    "default": lambda prob: {"lr": CENTER},
    "source": "Moritz, Nishihara, Jordan, AISTATS 2016, arXiv:1508.02087: Algorithm 1 and eq. (4) (page 3), "
              "settings of Section 6 (page 6); read on the rendered PDF pages",
    "needs_dense": False,
    "role": "published",
}


def two_loop(v, S, Y, rho):
    """H v with the pairs (oldest first) of eq. (4); initial matrix (s_r^T y_r / |y_r|^2) I, r the newest pair."""
    q = v.copy()
    k = len(S)
    if k == 0:
        return q                                   # H_0 = I
    alpha = [0.0] * k
    for j in range(k - 1, -1, -1):
        alpha[j] = rho[j] * float(np.vdot(S[j], q))
        q -= alpha[j] * Y[j]
    q *= 1.0 / (rho[-1] * float(np.vdot(Y[-1], Y[-1])))
    for j in range(k):
        beta = rho[j] * float(np.vdot(Y[j], q))
        q += (alpha[j] - beta) * S[j]
    return q


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    eta = float(cfg["lr"])
    option = cfg.get("_option", "I")
    L, M = L_UPDATE, MEMORY
    bH = min(n, HESS_BATCH * b)
    m_inner = max(1, round(n / b))
    stream = core.batches(prob, seed, b, "iid")
    ss = np.random.SeedSequence(seed).spawn(4)
    draw_h, draw_i = np.random.default_rng(ss[2]), np.random.default_rng(ss[3])
    w = np.zeros((K, d))
    S, Y, rho = [], [], []
    acc, u_prev, tau = np.zeros((K, d)), None, 0
    rec.note_memory((2 * M + 6) * K * d)
    x = w
    while not rec.stop and rec.room(n + 2 * b):
        Rfull = prob.full_residuals(w); gl = np.ascontiguousarray(prob.full_backproject(Rfull)) / n      # data term of mu_k
        x = w.copy()
        pick = int(draw_i.integers(m_inner)) if option == "II" else -1
        w_next = None
        for t in range(m_inner):
            if rec.stop or not rec.room(2 * b):
                break
            if t == pick:
                w_next = x.copy()
            idx = next(stream)
            Rx = prob.residuals(x, idx)
            Rw = Rfull[idx]
            v = np.ascontiguousarray(prob.backproject(Rx - Rw, idx)) / len(idx) + gl + lam * x
            stepv = eta * two_loop(v, S, Y, rho)                 # H_r of before this step's correction (line 10)
            if tau > 0 and tau % L == 0:                         # lines 11 to 17; acc holds x_{tau-L} .. x_{tau-1}
                u = acc / L
                acc = np.zeros((K, d))
                if u_prev is not None and rec.room(bH):
                    s = u - u_prev
                    T = draw_h.choice(n, bH, replace=False)
                    y = np.ascontiguousarray(prob.backproject(prob.hess_vec_residuals(u, s, T), T)) / bH + lam * s
                    sy = float(np.vdot(s, y))
                    if sy > 0.0:
                        S.append(s)
                        Y.append(y)
                        rho.append(1.0 / sy)
                        if len(S) > M:
                            S.pop(0), Y.pop(0), rho.pop(0)
                u_prev = u
            acc += x
            tau += 1
            x -= stepv
            rec.after_update(x)
        w = x if w_next is None else w_next
    return x
