"""Minibatch loopless SVRG (L-SVRG) of Kovalev, Horvath and Richtarik.

Source: D. Kovalev, S. Horvath, P. Richtarik, "Don't jump through hoops and remove those loops: SVRG and Katyusha are
better without the outer loop", ALT 2020; arXiv:1901.08689v2. Read on the rendered pages of the arXiv PDF
(pdftoppm -r 110):
- Algorithm 1, page 4: x^0 = w^0; g^k = grad f_i(x^k) - grad f_i(w^k) + grad f(w^k); x^{k+1} = x^k - eta g^k;
  w^{k+1} = x^k with probability p, w^k otherwise (the reference point takes the iterate BEFORE the step).
- Theorem 3.5, page 5: eta = 1/(6L), p = 1/n (f_i L-smooth); the experiments (Section 5, page 7) use these values.

Minibatch version (not in the source, which samples one index): g^k uses an independent batch of b distinct indices
(the stream core.batches shared by all methods), p = b/n (one reference update per pass of batches on average, the
analogue of p = 1/n), and the default step 1/(6 L_b) with L_b the expected-smoothness constant of b-nice sampling of
Gower et al. 2019 (the constant of the SAGA default, computed by saga.smoothness with its counted power iteration),
which equals max_i L_i for b = 1 as in the source. Costs: every step is charged 2b gradients (two residual calls),
every reference update n gradients (full gradient at the new reference point), so a pass of batches costs 3 passes
on average. The coin of the reference update uses its own generator, derived from the seed.
Tuned track: the step eta only, p = b/n fixed. p is also a free parameter of Algorithm 1 (any p between
min(c/n, c mu/L) and max(c/n, c mu/L) gives the optimal complexity, Discussion, page 5; several values are compared
in Figure 3, page 7). Tuning (eta, p) on the 4 x 3 grid of the harness was tried on phishing and pendigits
(22 Dec 2026): the coarser eta grid of the two-hyperparameter scan missed the best step on phishing (best final gap
3.8e-5 against 3.3e-6 with eta alone) and gained a factor 2.8 on pendigits (5.0e-5 against 1.4e-4); neither reaches
1e-6 within 100 passes, so the simpler one-hyperparameter form is kept. Default track: the published eta = 1/(6L)
and p = 1/n, read as 1/(6 L_b) and b/n.
"""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_classic_saga", os.path.join(os.path.dirname(os.path.abspath(__file__)), "saga.py"))
saga = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(saga)


def default(prob):
    return {"lr": 1.0 / (6.0 * saga.smoothness(prob)[0]), "p": prob.b / prob.n}


SPEC = {
    "name": "lsvrg",
    # the box is centred on 1/L_b with L replaced by the mean of the L_i (cheap, no counted work); the theoretical
    # 1/(6 L_b) lies inside it, and steps near 1/L are the usual practical choice
    "hypers": {"lr": {"center": lambda prob: 1.0 / saga.smoothness(prob, variant="mean")[0], "kind": "log"}},
    "fixed": {"order": "iid", "p": "b/n (cfg['p'] overrides it)"},
    "default": default,
    "source": "Kovalev, Horvath, Richtarik, ALT 2020, arXiv:1901.08689v2: Algorithm 1 (page 4), Theorem 3.5 "
              "(eta = 1/(6L), p = 1/n, page 5), experiments with these values (page 7); read on the rendered PDF "
              "pages. Minibatch constant L_b: Gower et al. 2019, arXiv:1901.09401, Prop. 3.8 (iv) (see saga.py)",
    "needs_dense": False,
}


def full_loss_gradient(prob, W):
    """Gradient of the data term at W, charged n."""
    return prob.full_backproject(prob.full_residuals(W)) / prob.n


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    eta = cfg["lr"]
    p = min(1.0, float(cfg.get("p", b / n)))
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches
    stream = core.batches(prob, seed, b, SPEC["fixed"]["order"])
    W = np.zeros((K, d))
    w = W.copy()                                        # reference point
    gw = full_loss_gradient(prob, w)
    rec.note_memory(2 * K * d)                          # reference point and its full gradient
    while not rec.stop and rec.room(2 * b):
        idx = next(stream)
        Rx = prob.residuals(W, idx)
        Rw = prob.residuals(w, idx)
        g = prob.backproject(Rx - Rw, idx) / len(idx) + gw + lam * W     # the lam terms of f_i(x) - f_i(w) + f(w)
        renew = coin.random() < p
        if renew:
            w = W.copy()                                # w^{k+1} = x^k
        W -= eta * g
        rec.after_update(W)
        if renew and not rec.stop:
            if not rec.room(n):
                break
            gw = full_loss_gradient(prob, w)
    return W
