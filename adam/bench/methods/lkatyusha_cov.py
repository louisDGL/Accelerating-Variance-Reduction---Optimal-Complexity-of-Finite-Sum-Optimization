"""Minibatch loopless Katyusha in the feature-covariance metric of cov_saga.py: the method of lkatyusha.py (Kovalev,
Horvath, Richtarik, arXiv:1901.08689v2, Algorithm 2 and Theorem 4.6) applied to the variables preconditioned by
(Sigma + delta I)^(-1/2), Sigma = X^T X / n. Assembled by the study from published pieces (role "study-baseline"):
the source has no metric. Dense datasets only.

Source of the iteration: lkatyusha.py, whose author read Algorithm 2 (page 5) and Theorem 4.6 (page 6) of
arXiv:1901.08689v2 on the rendered pages; re-read here on the rendered pages 5 and 6 of the same PDF (pdftoppm
-r 130): Algorithm 2 and the parameters theta_1 = min(sqrt(2 sigma n / 3), 1/2), theta_2 = 1/2, p = 1/n,
eta = theta_2 / ((1 + theta_2) theta_1), sigma = mu / L are as transcribed in lkatyusha.py.

Derivation (ours). Write P = (Sigma + delta I)^(-1/2) and W = U P. The objective G(U) = F(U P) has the gradient
grad G(U) = grad F(U P) P, and L-Katyusha on G with the Euclidean geometry of U keeps four points x, y, z, w that are
all linear combinations of one another; multiplied on the right by P they become points of the original variables,
and the only line of Algorithm 2 that changes is the gradient step,
    z^{k+1} = (eta sigma x^k + z^k - (eta / L) g^k M) / (1 + eta sigma),       M = P^2 = (Sigma + delta I)^-1,
with g^k = grad f_B(x^k) - grad f_B(w^k) + grad f(w^k) the same variance-reduced estimator as in lkatyusha.py (the
regularizer lam x^k included). The other lines (x^k, y^{k+1}, the coin of probability p = b/n for w^{k+1} = y^k) are
unchanged. L and mu are now constants of G:
- mu (fixed rule, ours, chosen on development data). The regularizer (lam/2) ||U P||^2 of G has the curvature
  lam / (h_j + delta) along the eigendirection j of Sigma (eigenvalue h_j). Two rules are implemented:
      "regularizer" (the rule of the file):  mu = lam / (lambda_min(Sigma) + delta),
      "certified" (cfg["mu_rule"]):          mu = lam / (lambda_max(Sigma) + delta).
  Only the second is a valid strong-convexity constant of G (the data term is merely convex): it is the exact
  transposition of "mu = lam known" of lkatyusha.py. The first is the curvature of the regularizer in the direction
  the data see least (lam / delta when Sigma is singular); it is NOT a lower bound of the curvature of G, it assumes
  that the data term supplies at least that much curvature in the directions it sees. It is the rule of the file
  because it needed fewer passes on MNIST (development data, 22 Dec 2026, numerical: 34.4 against 54.0 median
  passes to the relative gap 1e-6, b = 128, seeds 10 to 19, each rule tuned on its own 24 configurations; see
  adam/bench/README.md, Section 11): a baseline is given its stronger form. Both eigenvalues come from the eigendecomposition already
  made. cfg["mu"], if present, overrides both rules.
- L (tuned, the one tuned hyperparameter of lkatyusha.py): the smoothness constant of the minibatch estimator in
  the metric. The box is centred on 1/2: the data term of G has curvature at most 1/2 (Hessian of logsumexp <= I/2
  and P Sigma P <= I), a number that does not depend on the scale of the data (the reasoning of cov_saga.py, whose
  step is centred on 2 = 1/(1/2)).
- delta (fixed rule, ours, calibrated on development data): delta = 14.3 * trace(Sigma)/d, the damping selected by
  note N3 for SAGA in this metric on MNIST (1.6 for trace(Sigma)/d = 0.112), the rule of table_adam_white.py;
  cfg["delta"], if present, overrides it.
No default track: the source gives no rule for L in a metric (the Euclidean default L_b of lkatyusha.py would need
the largest row norm in the metric, one more pass over the data).
Costs: Sigma through prob.weighted_gram (one matrix pass, charged), its eigendecomposition inside the run; 2b
gradients per step and n per reference update, as lkatyusha.py. The recorded iterate is y^k.
Test option cfg["metric"] = "identity": Sigma is replaced by the identity (no matrix pass); with delta = 0 the
method is lkatyusha.py with the same L (both rules give mu = lam there).

Self-test (light, synthetic data):   OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/methods/lkatyusha_cov.py
"""
import importlib.util
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DELTA_FACTOR = 14.3                    # delta in units of the mean eigenvalue of Sigma (as table_adam_white.py)


def delta_rule(prob):
    """14.3 * trace(Sigma)/d, trace(Sigma)/d = mean over the features of their mean square (no gradient charge)."""
    return DELTA_FACTOR * float(np.mean(prob.feature_stats()[1] ** 2))


SPEC = {
    "name": "lkatyusha_cov",
    "hypers": {"L": {"center": 0.5, "kind": "log"}},
    "fixed": {"order": "iid", "p": "b/n", "theta2": 0.5, "theta1": "min(sqrt(2 sigma/(3p)), 1/2)",
              "mu": "lam / (lambda_min(Sigma) + delta)", "delta": "14.3 * trace(Sigma)/d", "inverse": "eigh"},
    "default": None,
    "source": "Kovalev, Horvath, Richtarik, ALT 2020, arXiv:1901.08689v2: Algorithm 2 (page 5), Theorem 4.6 "
              "(page 6), read on the rendered PDF pages (as lkatyusha.py); run in the feature-covariance metric of "
              "cov_saga.py (variables preconditioned by (Sigma + delta I)^(-1/2)): the change of variables, the "
              "rule mu = lam/(lambda_min(Sigma) + delta) (not a certified strong-convexity constant) and the rule "
              "for delta are ours",
    "needs_dense": True,
    "role": "study-baseline",
}


def full_loss_gradient(prob, W):
    """Gradient of the data term at W, charged n."""
    return prob.full_backproject(prob.full_residuals(W)) / prob.n


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    L = float(cfg["L"])
    if cfg.get("metric", "covariance") == "identity":
        delta = float(cfg.get("delta", 0.0))
        h, V = np.ones(d), np.eye(d)                    # Sigma replaced by the identity (test option)
    else:
        delta = float(cfg["delta"]) if "delta" in cfg else delta_rule(prob)
        Sigma = prob.weighted_gram() / n                # one matrix pass (charged by the primitive)
        h, V = np.linalg.eigh(Sigma)
        h = np.maximum(h, 0.0)                          # rounding can make tiny eigenvalues negative (as cov_saga)
        del Sigma
    M = (V * (1.0 / (h + delta))) @ V.T                 # (Sigma + delta I)^-1
    if "mu" in cfg:
        mu = float(cfg["mu"])
    elif cfg.get("mu_rule", "regularizer") == "certified":
        mu = lam / (float(h.max()) + delta)             # valid strong-convexity constant in the metric
    else:
        mu = lam / (float(h.min()) + delta)             # the rule of the file (see the docstring)
    p = b / n
    sigma = mu / L                                      # sigma = mu / L, both in the metric
    theta2 = SPEC["fixed"]["theta2"]
    theta1 = min(math.sqrt(2.0 * sigma / (3.0 * p)), 0.5)
    eta = theta2 / ((1.0 + theta2) * theta1)
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches
    stream = core.batches(prob, seed, b, SPEC["fixed"]["order"])
    y = np.zeros((K, d))
    z = y.copy()
    w = y.copy()
    gw = full_loss_gradient(prob, w)
    rec.note_memory(4 * K * d + d * d)                  # z, w, the full gradient at w, x, and the metric
    while not rec.stop and rec.room(2 * b):
        idx = next(stream)
        x = theta1 * z + theta2 * w + (1.0 - theta1 - theta2) * y
        Rx = prob.residuals(x, idx)
        Rw = prob.residuals(w, idx)
        g = prob.backproject(Rx - Rw, idx) / len(idx) + gw + lam * x
        z_new = (eta * sigma * x + z - (eta / L) * (g @ M)) / (1.0 + eta * sigma)
        y_new = x + theta1 * (z_new - z)
        renew = coin.random() < p
        if renew:
            w = y                                       # w^{k+1} = y^k (y is rebound below, never modified in place)
        y, z = y_new, z_new
        rec.after_update(y)
        if renew and not rec.stop:
            if not rec.room(n):
                break
            gw = full_loss_gradient(prob, w)
    return y


# ------------------------------------------------------------------ self-test (synthetic data, light)
def _selftest():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("bench_lkatyusha_for_test", os.path.join(here, "lkatyusha.py"))
    lk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lk)
    rng = np.random.default_rng(0)
    n, d, K, lam, b = 400, 15, 4, 0.01, 8
    X = rng.standard_normal((n, d)) @ np.diag(np.logspace(0, -1.5, d))      # anisotropic features
    yl = rng.integers(0, K, n)
    yl[:K] = np.arange(K)
    prob = core.Problem("synthetic", X, yl, lam)
    ref = core.reference(prob, log=lambda s: None)
    prob.set_reference(ref["fref"], ref["cert"])
    prob.b = b
    L0 = lk.default(prob)["L"]

    def go(mod, cfg, budget=60):
        rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
        W = mod.run(prob, cfg, 4, rec).copy()
        rec.finish()
        return W, rec, prob.grads, prob.matrix

    me = sys.modules[__name__]
    Wk, rk, gk, _ = go(lk, {"L": L0})
    # 1. Sigma = I, delta = 0: the same iteration as lkatyusha.py
    W1, r1, g1, m1 = go(me, {"L": L0, "metric": "identity"})
    dev1 = float(np.abs(W1 - Wk).max())
    print(f"1. identity metric, delta = 0, against lkatyusha.py (L = {L0:.4g}, 60 passes, {rk.updates} updates): "
          f"largest entrywise difference {dev1:.2e}; gradients charged {g1} against {gk}; matrix passes {m1:g}")
    assert dev1 <= 1e-12 and g1 == gk and r1.updates == rk.updates and m1 == 0.0
    # 2. Sigma = I, delta = 3: a scalar metric; L and mu scale by 1/4, the iterates do not change
    W2, r2, _, _ = go(me, {"L": L0 / 4.0, "metric": "identity", "delta": 3.0})
    dev2 = float(np.abs(W2 - Wk).max())
    print(f"2. scalar metric (Sigma = I, delta = 3) with L/4: largest entrywise difference {dev2:.2e}")
    assert dev2 <= 1e-10
    # 3. change of variables: L-Katyusha of lkatyusha.py on G(U) = F(U P), written out on raw arrays
    delta = delta_rule(prob)
    Sg = X.T @ X / n
    h, V = np.linalg.eigh(Sg)
    P = (V * (h + delta) ** -0.5) @ V.T
    Lm = 0.8
    th2, pr = 0.5, b / n

    def gradG(U, idx=None):                             # gradient of the data term of G on the rows idx
        Xb, yb = (X, yl) if idx is None else (X[idx], yl[idx])
        return (core.residual_rows(Xb @ (U @ P).T, yb).T @ Xb / len(yb)) @ P

    for rule, mu in (("regularizer", lam / (h.min() + delta)), ("certified", lam / (h.max() + delta))):
        sig = mu / Lm
        th1 = min(math.sqrt(2.0 * sig / (3.0 * pr)), 0.5)
        eta = th2 / ((1.0 + th2) * th1)
        coin = np.random.default_rng(np.random.SeedSequence(4).spawn(2)[1])
        stream = core.batches(prob, 4, b, "iid")
        yy = np.zeros((K, d)); zz = yy.copy(); ww = yy.copy()
        gw = gradG(ww)
        W3, r3, _, m3 = go(me, {"L": Lm, "mu_rule": rule}, budget=30)
        for _ in range(r3.updates):
            idx = next(stream)
            xx = th1 * zz + th2 * ww + (1.0 - th1 - th2) * yy
            g = gradG(xx, idx) - gradG(ww, idx) + gw + lam * (xx @ P) @ P
            zn = (eta * sig * xx + zz - (eta / Lm) * g) / (1.0 + eta * sig)
            yn = xx + th1 * (zn - zz)
            if coin.random() < pr:
                ww = yy
                gw = gradG(ww)
            yy, zz = yn, zn
        dev3 = float(np.abs(W3 - yy @ P).max())
        gaps = [q[2] for q in r3.points]
        print(f"3. covariance metric (delta = {delta:.4g} by the rule, mu rule {rule}: {mu:.3g}, L = {Lm}) against "
              f"L-Katyusha on the preconditioned variables, {r3.updates} updates: largest entrywise difference "
              f"{dev3:.2e}; gap {gaps[0]:.3g} -> {gaps[-1]:.3g}; matrix passes {m3:g}")
        assert dev3 <= 1e-9 and gaps[-1] < gaps[0] and m3 == 1.0
    print("lkatyusha_cov: self-test passed")


if __name__ == "__main__":
    _selftest()
