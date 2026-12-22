#!/usr/bin/env python3
"""Checks of the classic baselines of the benchmark (sag_ls, lsvrg, svrg_bb, lkatyusha), light enough to run locally:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/tests/test_classic.py
1. Counting: the gradients charged per update agree with the cost model of each method.
2. Theorems of the source, single-sample setting (b = 1), on a small synthetic problem with a large lam so that the
   bounds are informative, mean over 8 seeds:
   - L-SVRG, Theorem 3.5 / Lemma 3.4 of arXiv:1901.08689 (pages 4-5): eta = 1/(6L), p = 1/n give
     E||x^k - x*||^2 <= E Phi^k <= max(1 - eta mu, 1 - p/2)^k Phi^0, Phi^0 = ||x^0 - x*||^2 + D^0, eq. (8);
   - L-Katyusha, Lemma 4.5 / Theorem 4.6 (page 6): E Psi^k <= max(1/(1 + eta sigma), 1 - theta_1 (1 - theta_2),
     1 - p theta_1/(1 + theta_1))^k Psi^0 and Psi >= (f(y) - f*)/theta_1, eq. (13).
   L = max_i L_i with L_i = ||x_i||^2/2 + lam (the Hessian of the softmax loss is at most I/2).
3. The SAG line search: every accepted constant satisfies the inequality of Section 4.6 of arXiv:1309.2388 (page 13).
The tuned cells of the task (relative gap 1e-6 on phishing and pendigits) are produced by run.py tune (see
paper/adam/notes/bench_methods_classic.md), not here.
"""
import importlib.util
import os
import sys

import numpy as np

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BENCH)
import core  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location("test_" + name, os.path.join(BENCH, "methods", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic(n=200, d=10, K=3, lam=0.05, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) / np.sqrt(d)
    y = rng.integers(0, K, n)
    y[:K] = np.arange(K)
    prob = core.Problem("synthetic", X, y, lam)
    ref = core.reference(prob, log=lambda s: None)
    prob.set_reference(ref["fref"], ref["cert"])
    return prob, ref["W"]


class Trace:
    """Minimal recorder: no stop rule but the budget; keeps a copy of the iterate after given update counts."""

    def __init__(self, prob, keep, budget):
        self.prob, self.keep, self.limit = prob, set(keep), budget * prob.n
        self.updates, self.stop, self.memory, self.iterates = 0, False, 0, {}
        prob.grads, prob.matrix = 0, 0.0

    def room(self, c):
        return self.prob.grads + c <= self.limit

    def note_memory(self, f):
        self.memory = max(self.memory, f)

    def passes(self):
        return self.prob.grads / self.prob.n

    def after_update(self, W):
        self.updates += 1
        if self.updates in self.keep:
            self.iterates[self.updates] = W.copy()
        if self.prob.grads >= self.limit or self.updates >= max(self.keep):
            self.stop = True


def component_gaps(prob, Ws):
    """sum_i ||grad f_i(0) - grad f_i(W*)||^2 for D^0 of L-SVRG (harness internals: test only)."""
    X, y, lam = prob._X, prob._y, prob.lam
    R0 = core.residual_rows(np.zeros((len(y), prob.K)), y)
    Rs = core.residual_rows(X @ Ws.T, y)
    # grad f_i(W) = r_i x_i^T + lam W, so the difference is (r_i(0) - r_i(W*)) x_i^T - lam W*
    tot = 0.0
    for i in range(len(y)):
        G = np.outer(R0[i] - Rs[i], X[i]) - lam * Ws
        tot += float(np.vdot(G, G))
    return tot


def test_counting():
    prob, _ = synthetic(n=1000)
    prob.b = 10
    for name, cfg, per_update in [("lsvrg", {"lr": 0.5, "p": prob.b / prob.n}, 3 * prob.b), ("lkatyusha", {"L": 2.0}, 3 * prob.b)]:
        mod = load(name)
        tr = Trace(prob, keep=[20000], budget=60)
        mod.run(prob, cfg, 10, tr)
        ratio = (prob.grads - prob.n) / tr.updates / per_update    # first full gradient excluded
        print(f"counting {name}: {prob.grads / prob.n:.2f} passes in {tr.updates} updates, "
              f"{ratio:.3f} x the expected 2b + p n per update")
        assert 0.9 < ratio < 1.1
    bb = load("svrg_bb")
    tr = Trace(prob, keep=[10 ** 6], budget=50)
    bb.run(prob, {"m": 2 * prob.n / prob.b, "lr0": 0.3}, 10, tr)
    epochs = -(-tr.updates // round(2 * prob.n / prob.b))
    expect = epochs * prob.n + 2 * prob.b * tr.updates
    print(f"counting svrg_bb: {prob.grads} gradients charged, {expect} expected ({epochs} epochs)")
    assert prob.grads == expect


def test_lsvrg_theorem():
    prob, Ws = synthetic()
    prob.b = 1
    n, lam = prob.n, prob.lam
    L = 0.5 * float((prob._X ** 2).sum(axis=1).max()) + lam
    eta, p = 1.0 / (6.0 * L), 1.0 / n
    phi0 = float(np.vdot(Ws, Ws)) + 4 * eta ** 2 / (p * n) * component_gaps(prob, Ws)
    ks = [500, 2000, 5000]
    mod = load("lsvrg")
    dist = np.zeros(len(ks))
    for seed in range(8):
        tr = Trace(prob, keep=ks, budget=10 ** 6)
        mod.run(prob, {"lr": eta, "p": p}, seed, tr)
        dist += [float(np.sum((tr.iterates[k] - Ws) ** 2)) / 8 for k in ks]
    rate = max(1 - eta * lam, 1 - p / 2)
    for k, dk in zip(ks, dist):
        bound = rate ** k * phi0
        print(f"L-SVRG theorem: k = {k}: mean ||x^k - x*||^2 = {dk:.3e} <= bound {bound:.3e}")
        assert dk <= bound


def test_lkatyusha_theorem():
    prob, Ws = synthetic()
    prob.b = 1
    n, lam = prob.n, prob.lam
    L = 0.5 * float((prob._X ** 2).sum(axis=1).max()) + lam
    sigma, p, th2 = lam / L, 1.0 / n, 0.5
    th1 = min(np.sqrt(2 * sigma * n / 3), 0.5)
    eta = th2 / ((1 + th2) * th1)
    fs, f0 = prob.fref, prob.f0
    psi0 = L * (1 + eta * sigma) / (2 * eta) * float(np.vdot(Ws, Ws)) + (f0 - fs) / th1 \
        + th2 * (1 + th1) / (p * th1) * (f0 - fs)
    rate = max(1 / (1 + eta * sigma), 1 - th1 * (1 - th2), 1 - p * th1 / (1 + th1))
    ks = [500, 2000, 5000]
    mod = load("lkatyusha")
    gaps = np.zeros(len(ks))
    for seed in range(8):
        tr = Trace(prob, keep=ks, budget=10 ** 6)
        mod.run(prob, {"L": L}, seed, tr)
        gaps += [(prob.objective(tr.iterates[k]) - fs) / 8 for k in ks]
    for k, gk in zip(ks, gaps):
        bound = th1 * rate ** k * psi0
        print(f"L-Katyusha theorem: k = {k}: mean f(y^k) - f* = {gk:.3e} <= theta_1 rate^k Psi^0 = {bound:.3e}")
        assert gk <= bound + 1e-14


def test_sag_line_search():
    prob, _ = synthetic(n=1000)
    prob.b = 10
    mod = load("sag_ls")
    accepted = []
    orig = prob.residuals

    def spy(W, idx):           # records (trial point, batch) pairs to recheck the accepted inequality
        R = orig(W, idx)
        accepted.append((W.copy(), np.array(idx), R))
        return R

    prob.residuals = spy
    tr = Trace(prob, keep=[300], budget=60)
    mod.run(prob, mod.default(prob), 10, tr)
    prob.residuals = orig
    # calls come in groups on one batch: the gradient call at W, then the trials at W - g/L (the last one accepted).
    # Check f_B(trial) <= f_B(W) - ||g||^2/(2L) on the accepted trial, with L recovered from the trial point.
    ok, i = 0, 0
    while i < len(accepted):
        W, idx, R = accepted[i]
        j = i                           # last call of the group of this batch
        while j + 1 < len(accepted) and np.array_equal(accepted[j + 1][1], idx):
            j += 1
        if j == i:                      # no trial (gradient below the threshold of the test)
            i += 1
            continue
        i_next = j + 1
        g = prob.backproject(R, idx) / len(idx)
        step = W - accepted[j][0]
        Lacc = float(np.vdot(g, g) / np.vdot(g, step))
        lhs = mod.batch_loss(accepted[j][2])
        rhs = mod.batch_loss(R) - float(np.vdot(g, g)) / (2 * Lacc)
        assert lhs <= rhs + 1e-12, (lhs, rhs)
        ok += 1
        i = i_next
    print(f"SAG line search: {ok} accepted constants checked against the inequality of Section 4.6")
    assert ok > 50


if __name__ == "__main__":
    test_counting()
    test_lsvrg_theorem()
    test_lkatyusha_theorem()
    test_sag_line_search()
    print("all classic checks passed")
