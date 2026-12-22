"""Minibatch SAGA with non-uniform sampling (NUS) of Schmidt, Babanezhad, Ahmed, Defazio, Clifton and Sarkar.

Source: M. Schmidt, R. Babanezhad, M. O. Ahmed, A. Defazio, A. Clifton, A. Sarkar, "Non-Uniform Stochastic Average
Gradient Method for Training Conditional Random Fields", AISTATS 2015; arXiv:1504.04406. Read on the rendered pages
of the arXiv PDF (pdftoppm -r 130, Proposition 1 again at -r 220). WHAT THE SOURCE PRINTS:
- Section 5, page 6 (written for SAG): "with probability 0.5 choose i uniformly and with probability 0.5 sample i
  with probability L_i / sum_j L_j (restricted to the examples we have previously seen)"; step
  alpha = (1/2) (1/L + 1/Lbar), with L = max_j L_j and Lbar = (1/n) sum_j L_j; adaptive constants: L_i is
  initialized "with 0.5 Lbar the first time an example is chosen" and decreased "to 0.9 L_i each time it is
  subsequently chosen", each L_i being estimated by Algorithm 2.
- Algorithm 2, page 5 (line search on one example, g_i the gradient of its loss without the regularizer):
  f' = f_i(w - g_i / L_g); while f' >= f_i(w) - ||g_i||^2 / (2 L_g): L_g = 2 L_g. Algorithm 1, page 4, line 12: the
  search is run only if ||g_i||^2 > 1e-8; equation (4), page 4: the regularizer enters the update exactly
  (w <- (1 - alpha lam) w - ...), only the loss gradients are stored.
- Section 5.1, Proposition 1, page 7 (SAGA with NUS, one sample j_t of probability p_j per iteration):
      w^{t+1} = w^t - alpha [ (grad f_{j_t}(w^t) - s^t_{j_t}) / (n p_{j_t}) + (1/n) sum_i s^t_i ],
  (a) the table entry j_t is replaced: linear rate with alpha = n p_min / (4 L + n mu) for any law with p_i > 0;
  (b) p_j = L_j / sum_i L_i and a second, uniform sample r_t whose entry is replaced: alpha = 1 / (4 Lbar).
  "We were not able to show a faster rate using only one sample on each iteration as used in our implementation."
- Page 8: "We also tested SAGA variants of each of the SAG algorithms, and found that they gave very similar
  performance": no step size is printed for the SAGA variant with the mixed law of Section 5.

WHAT IS IMPLEMENTED (the points not fixed by the source are marked "ours"):
- Estimator of Proposition 1 (a) with the mixed law of Section 5, p_i = 1/(2n) + L_i / (2 sum_j L_j); the sampled
  entries are replaced. As in the source's own implementation (eq. (4)) and in core.saga_run the regularizer is exact:
      omega = mean + lam W + (1/b) sum_{k=1..b} (r_{j_k}(W) - R_{j_k}) x_{j_k}^T / (n p_{j_k}),   W <- W - lr omega.
- Minibatch (ours; the source samples one example): b independent draws j_1..j_b from the law, with replacement
  (the estimator is then the mean of b unbiased single-draw estimators). The distinct indices are evaluated once and
  charged once (prob.residuals on the distinct indices); a repeated draw enters omega with its multiplicity.
- Softmax (ours): fixed constants L_i = ||x_i||^2 / 2 + lam (Hessian of logsumexp at most I/2; free, from
  prob.feature_stats). The table is filled by one pass at W_0 = 0 as in core.saga_run (charged), so every example is
  "seen" from the start and the source's restriction to seen examples is void for the fixed constants.
- Step. Tuned track: a constant lr. Default (ours, equal to the printed step for b = 1): for the mixed law
  max_i L_i / (n p_i) = 2 L Lbar / (L + Lbar) = 1 / [(1/2)(1/L + 1/Lbar)], i.e. the step of Section 5 is the inverse
  of the smoothness constant of the importance-weighted single draw; for the mean of b independent draws that
  constant becomes (1/b) max_i L_i/(n p_i) + (1 - 1/b) L_F with L_F the smoothness constant of the whole objective
  (derivation ours, unreviewed: E||mean of b iid terms||^2 = (1/b) E||one term||^2 + (1 - 1/b) ||its mean||^2), so
      lr_default = 1 / [ (1/b) / ((1/2)(1/L + 1/Lbar)) + (1 - 1/b) L_F ],
  L_F estimated by the counted power iteration of saga.smoothness. The steps of Proposition 1 are not used: (a)
  gives n p_min / (4 L + n mu), about 1e-3 on MNIST, a single-sample worst-case step; (b) needs a second sample.
- Second variant, cfg["lipschitz"] = "adaptive" (fixed option "lipschitz"; default "fixed"): the adaptive L_i of
  Section 5 with the line search of Algorithm 2 on the loss of each chosen example, done after the residuals of the
  batch are known and before the law is refreshed: first choice 0.5 Lbar (Lbar = mean of the estimates of the
  examples chosen so far; 1 before any, the L_g <- 1 of Algorithm 1: ours), then 0.9 L_i, then doubling while the
  test of Algorithm 2 fails (only if ||g_i||^2 > 1e-8). The non-uniform half of the law is restricted to the
  examples already chosen, as printed; the law is recomputed after every update (O(n)); lam is added to the loss
  constants in the law. The trial losses need no access to the data: the search direction is the example's own
  gradient r_i x_i^T, so the logits at the trial point are z_i - (||x_i||^2 / L_i) r_i and
      f_i(trial) - f_i(W) = log sum_k P_ik exp(-t r_ik) + t r_iy,   t = ||x_i||^2 / L_i,
  with P_i = r_i + e_y the softmax row (prob.probabilities) and r_iy = min_k r_ik. They are therefore NOT charged,
  whereas the source counts its line-search evaluations as full evaluations (page 8; for a CRF they are forward
  passes): this accounting favours the variant. The step stays the constant lr (the adaptive step of Section 5 and
  the line-search skipping of Section 5.2 are not implemented).
- cfg["law"] = "uniform" (test option): the batches of core.batches and p_i = 1/n; the method is then core.saga_run
  with a constant step, i.e. methods/saga.py.
Random numbers: the non-uniform draws use the second child of SeedSequence(seed) (the first one drives
core.batches): inverse CDF on a cumulative sum, b uniforms per update.

Self-test (light, synthetic data): OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/methods/nus_saga.py
"""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_nus_saga_base", os.path.join(os.path.dirname(os.path.abspath(__file__)), "saga.py"))
saga = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(saga)

UNIFORM_SHARE = 0.5            # Section 5: probability of the uniform draw
FIRST_FACTOR, DECAY = 0.5, 0.9  # Section 5: first estimate 0.5 Lbar, then 0.9 L_i at each later choice
TEST_THRESHOLD = 1e-8          # Algorithm 1, line 12
MAX_DOUBLINGS = 60             # safety cap of the line search


def lipschitz(prob):
    """Fixed constants L_i = ||x_i||^2 / 2 + lam of the components (softmax loss + regularizer); no charge."""
    return 0.5 * prob.feature_stats()[0] + prob.lam


def mixed_law(L, share=UNIFORM_SHARE):
    """p_i = share / n + (1 - share) L_i / sum_j L_j (Section 5 with share = 1/2)."""
    return share / len(L) + (1.0 - share) * L / L.sum()


def section5_step(L):
    """alpha = (1/2)(1/L + 1/Lbar), L = max_j L_j, Lbar = mean_j L_j (Section 5, page 6)."""
    return 0.5 * (1.0 / float(L.max()) + 1.0 / float(L.mean()))


def minibatch_step(L, b, L_full):
    """The step of Section 5 for b = 1; for b draws, the inverse of (1/b)/alpha + (1 - 1/b) L_full (ours)."""
    return 1.0 / ((1.0 / section5_step(L)) / b + (1.0 - 1.0 / b) * L_full)


def default(prob):
    return {"lr": minibatch_step(lipschitz(prob), prob.b, saga.smoothness(prob)[1])}


def center(prob):
    """The default with L_F replaced by the mean of the L_i (cheap: no power iteration)."""
    L = lipschitz(prob)
    return minibatch_step(L, prob.b, float(L.mean()))


SPEC = {
    "name": "nus_saga",
    "hypers": {"lr": {"center": center, "kind": "log"}},
    "fixed": {"law": "mix", "uniform_share": UNIFORM_SHARE, "lipschitz": "fixed", "draws": "b iid with replacement",
              "first_factor": FIRST_FACTOR, "decay": DECAY, "ls_test_threshold": TEST_THRESHOLD},
    "default": default,
    "source": "Schmidt, Babanezhad, Ahmed, Defazio, Clifton, Sarkar, AISTATS 2015, arXiv:1504.04406: Section 5 "
              "(mixed law, step (1/2)(1/L + 1/Lbar), adaptive L_i; page 6), Algorithm 2 (line search; page 5), "
              "Algorithm 1 and eq. (4) (page 4), Proposition 1 (SAGA estimator with the weight 1/(n p_j); page 7), "
              "page 8 (SAGA variants tested); read on the rendered PDF pages. Minibatch form, softmax constants "
              "and the minibatch default step are ours (see the docstring)",
    "needs_dense": False,
    "role": "published",
}


def line_search(Lu, cur, P, rows_u):
    """Algorithm 2 on each row (in place on Lu, the loss constants of the chosen examples): double L while
    f_i(W - g_i / L) >= f_i(W) - ||g_i||^2 / (2 L), for the rows with ||g_i||^2 > 1e-8. Closed form of the trial
    loss: see the docstring of the file. Returns the number of doublings made."""
    rr = np.einsum("ij,ij->i", cur, cur)
    todo = rr * rows_u > TEST_THRESHOLD                  # ||g_i||^2 = ||r_i||^2 ||x_i||^2
    ry = cur.min(axis=1)                                 # p_y - 1, the only negative entry of the row
    doublings = 0
    for _ in range(MAX_DOUBLINGS):
        if not todo.any():
            break
        t = rows_u[todo] / Lu[todo]
        A = -t[:, None] * cur[todo]
        amax = A.max(axis=1)
        diff = amax + np.log((P[todo] * np.exp(A - amax[:, None])).sum(axis=1)) + t * ry[todo]
        fail = ~(diff < -0.5 * t * rr[todo])             # a non-finite trial loss counts as a failure
        where = np.flatnonzero(todo)
        todo[where[~fail]] = False
        Lu[where[fail]] *= 2.0
        doublings += int(fail.sum())
    return doublings


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr = float(cfg["lr"])
    uniform = cfg.get("law", SPEC["fixed"]["law"]) == "uniform"
    adaptive = (not uniform) and cfg.get("lipschitz", SPEC["fixed"]["lipschitz"]) == "adaptive"
    remean = cfg.get("remean", True)
    W = np.zeros((K, d))
    R = prob.full_residuals(W)                           # the table, filled at W_0 (one pass, charged)
    mean = prob.full_backproject(R) / n
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    if uniform:
        stream = core.batches(prob, seed, b, "iid")
        p = np.full(n, 1.0 / n)
        rec.note_memory(n * K + K * d)
    else:
        draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        rows = prob.feature_stats()[0]
        if adaptive:
            Lg = np.zeros(n)                             # loss constants of the examples chosen so far
            Ls = np.zeros(n)                             # Lg + lam on the chosen examples, 0 elsewhere
            seen = np.zeros(n, dtype=bool)
            m_seen, sum_Lg = 0, 0.0
            p = np.full(n, 1.0 / n)                      # nothing chosen yet: the law is uniform
        else:
            p = mixed_law(0.5 * rows + lam)
        C = np.cumsum(p)
        rec.note_memory(n * K + K * d + (6 * n if adaptive else 3 * n))   # table, mean, law (p, C, norms, ...)
    t = 0
    while not rec.stop and rec.room(b):
        if uniform:
            U = next(stream)
            w = 1.0 / (n * p[U])
        else:
            J = np.minimum(np.searchsorted(C, draw.random(b) * C[-1], side="right"), n - 1)
            U, mult = np.unique(J, return_counts=True)   # distinct indices (sorted) and their multiplicities
            w = mult / (n * p[U])
        cur = prob.residuals(W, U)                       # charged len(U): one gradient per distinct example
        old = R[U]
        D = cur - old
        delta = prob.backproject(D, U)
        omega = mean + lam * W + prob.backproject(D * w[:, None], U) / b
        mean += delta / n
        R[U] = cur
        if adaptive:
            first = ~seen[U]
            Lbar = sum_Lg / m_seen if m_seen else 1.0    # mean of the estimates of the examples chosen so far
            Lold = Lg[U]
            Lu = np.where(first, FIRST_FACTOR * Lbar, DECAY * Lold)
            line_search(Lu, cur, prob.probabilities(cur, U), rows[U])
            sum_Lg += float(Lu.sum() - Lold.sum())       # Lold = 0 on the examples chosen for the first time
            m_seen += int(first.sum())
            Lg[U] = Lu
            Ls[U] = Lu + lam
            seen[U] = True
            if t % period == 0:
                sum_Lg = float(Lg.sum())                 # running sum recomputed once per recomputation period
            # non-uniform half restricted to the chosen examples (Ls = 0 elsewhere)
            p = UNIFORM_SHARE / n + ((1.0 - UNIFORM_SHARE) / (sum_Lg + m_seen * lam)) * Ls
            C = np.cumsum(p)
        W -= lr * omega
        t += 1
        if remean and t % period == 0:
            mean[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    return W


# ------------------------------------------------------------------ self-test (synthetic data, light)
def _synthetic(n=300, d=12, K=4, lam=0.02, seed=0, b=8):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) * rng.uniform(0.2, 3.0, size=(n, 1)) / np.sqrt(d)   # unequal row norms
    y = rng.integers(0, K, n)
    y[:K] = np.arange(K)
    prob = core.Problem("synthetic", X, y, lam)
    ref = core.reference(prob, log=lambda s: None)
    prob.set_reference(ref["fref"], ref["cert"])
    prob.b = b
    return prob


def _selftest():
    np.seterr(over="ignore", invalid="ignore", divide="ignore")
    prob = _synthetic()
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr = default(prob)["lr"]
    # 1. uniform law = methods/saga.py
    rec = core.Recorder(prob, budget=30, stop_gap=0.0)
    W1 = run(prob, {"lr": lr, "law": "uniform"}, 3, rec).copy()
    rec = core.Recorder(prob, budget=30, stop_gap=0.0)
    W2 = saga.run(prob, {"lr": lr}, 3, rec).copy()
    dev = float(np.abs(W1 - W2).max())
    print(f"1. uniform law against saga.py, 30 passes, lr = {lr:.4g}: largest entrywise difference of the iterates "
          f"{dev:.2e} (norm of the iterate {np.linalg.norm(W2):.3g})")
    assert dev <= 1e-12 * max(1.0, float(np.abs(W2).max()))
    # 2. the mixed law: counting and decrease of the gap (fixed and adaptive constants)
    for opt in ("fixed", "adaptive"):
        rec = core.Recorder(prob, budget=40, stop_gap=0.0)
        run(prob, {"lr": lr, "lipschitz": opt}, 3, rec)
        rec.finish()
        gaps = [q[2] for q in rec.points]
        print(f"2. mixed law, {opt} constants, 40 passes: gap {gaps[0]:.3g} -> {gaps[-1]:.3g}; {rec.updates} updates, "
              f"{prob.grads - n} gradients after the table fill ({(prob.grads - n) / rec.updates:.3f} per update "
              f"for b = {b} draws)")
        assert gaps[-1] < 1e-6 and prob.grads - n <= b * rec.updates
    # 3. unbiasedness of the estimator: Monte-Carlo mean over many batches at a fixed point and table
    rng = np.random.default_rng(1)
    X, y = prob._X, prob._y                              # harness internals: test only
    W = 0.3 * rng.standard_normal((K, d))
    R = core.residual_rows(X @ (0.5 * W).T, y)           # a table taken at another point
    cur = core.residual_rows(X @ W.T, y)
    exact = cur.T @ X / n
    p = mixed_law(lipschitz(prob))
    C = np.cumsum(p)
    acc, N = np.zeros((K, d)), 40000
    for _ in range(N):
        J = np.minimum(np.searchsorted(C, rng.random(b) * C[-1], side="right"), n - 1)
        acc += ((cur[J] - R[J]) / (n * p[J])[:, None]).T @ X[J] / b
    est = R.T @ X / n + acc / N
    err = float(np.linalg.norm(est - exact) / np.linalg.norm(exact))
    freq = np.bincount(np.minimum(np.searchsorted(C, rng.random(400000) * C[-1], side="right"), n - 1), minlength=n)
    chi = float((((freq - 400000 * p) ** 2) / (400000 * p)).sum())
    print(f"3. mean of the estimator over {N} batches against the data gradient: relative error {err:.2e}; "
          f"chi-square of 400000 draws against the law: {chi:.1f} for {n - 1} degrees of freedom")
    assert err < 0.02 and chi < n + 6 * np.sqrt(2 * n)
    # 4. closed form of the line-search test against the loss at the trial point, and the law of Section 5
    idx = rng.choice(n, 40, replace=False)
    rows = prob.feature_stats()[0]
    Lu = np.full(len(idx), 1e-3)
    line_search(Lu, cur[idx], prob.probabilities(cur[idx], idx), rows[idx])
    worst = -np.inf
    for k, i in enumerate(idx):
        def f(Wx):
            z = Wx @ X[i]
            return float(np.log(np.exp(z - z.max()).sum()) + z.max() - z[y[i]])
        g = np.outer(cur[i], X[i])
        gg = float(np.vdot(g, g))
        for Ltry, must_hold in ((Lu[k], True), (Lu[k] / 2.0, False)):
            ok = f(W - g / Ltry) < f(W) - gg / (2.0 * Ltry)
            if Ltry > 1e-3 or must_hold:                # the halved value was rejected by the search
                assert ok == must_hold, (i, Ltry, ok)
        worst = max(worst, Lu[k] / (0.5 * rows[i]))
    L = lipschitz(prob)
    hm = float((L / (n * p)).max())
    print(f"4. line search: accepted constants satisfy Algorithm 2 and their halves do not (40 examples); largest "
          f"accepted constant / (||x_i||^2 / 2) = {worst:.3f}; max_i L_i/(n p_i) = {hm:.6g} = 1/step of Section 5 "
          f"= {1.0 / section5_step(L):.6g}")
    assert worst <= 2.0 + 1e-9 and abs(hm * section5_step(L) - 1.0) < 1e-12
    print("nus_saga: self-test passed")


if __name__ == "__main__":
    _selftest()
