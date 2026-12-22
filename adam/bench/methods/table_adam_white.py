"""Table-fed Adam(0.9, 0.99) in whitened features with a geometric cooldown: the family "cov-Adam(0.9,0.99)" of
adam/experiments/n3_mnist.py, the strongest Adam-type method of the study's note N3 (paper/adam/notes/n3_mnist.md:
18 passes to the absolute gap 1e-6 on MNIST, b = 128, seeds 10 to 14). A baseline assembled by the study (not a
published method): role "study-baseline".

Step (n3_mnist.run, kind "cadam"; arithmetic copied): with Sigma = X^T X / n, Mh = (Sigma + delta I)^(-1/2) and omega
the SAGA table estimator of core.saga_run,
    S = lr_t * gauge( adam_ratio(omega Mh) ) Mh,        lr_t = lr_0 q^(t b / n)   (t = updates already made),
adam_ratio = mhat / sqrt(vhat) with m, v the exponential averages of omega Mh and of its entrywise square,
(beta1, beta2) = (0.9, 0.99), the bias corrections of Kingma and Ba and eps = 0 (0/0 counted as 0): Adam runs on the
variables W Mh^-1 (whitened features x -> Mh x), its step is projected on the gauge subspace 1^T S = 0 and mapped back.
Sigma is built once per run through prob.weighted_gram (one matrix pass, charged) and Mh by an eigendecomposition
(negative rounding eigenvalues set to 0, as n3_mnist.setup and cov_factor); their seconds are inside the run. Dense
datasets only.

Hyperparameters. N3 ran three (lr_0, q, delta), delta = 1.6 inherited from its cov-SAGA selection. Here two are
tuned, lr_0 and q, and delta follows a fixed rule (ours, calibrated on development data):
    delta = 14.3 * trace(Sigma) / d
(14.3 mean eigenvalues: N3's 1.6 on MNIST, where trace(Sigma)/d = 0.11200; the rule gives 1.6016 there; free, from
prob.feature_stats). cfg["delta"], if present, overrides the rule (used to replay N3 at delta = 1.6 exactly).
Search box: lr_0 centred on N3's MNIST selection 0.0128 (a length per whitened coordinate: dimensionless, the
whitened features having mean square at most 1); q centred on 0.85, the box common to every cooldown of the
benchmark (protocol, amendment A1.6 c; N3's selection 0.75 lies inside). Default rule: N3's selection
(lr_0, q) = (0.0128, 0.75) used as constants, with the delta rule.

Self-test (light, synthetic data):   OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/methods/table_adam_white.py
Replay of N3's stored run (MNIST, heavy: through adam/tools/cluster.py):
    python3 adam/bench/methods/table_adam_white.py --n3
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.9, 0.99, 0.0
DELTA_FACTOR = 14.3                    # delta in units of the mean eigenvalue of Sigma (N3: 1.6 on MNIST)
N3_SELECTION = {"lr": 0.0128, "q": 0.75}


def adam_ratio(st, g, t1, b1, b2, eps):
    """Bias-corrected m / (sqrt(v) + eps) after feeding g to m and v (n3_mnist.adam_ratio); eps = 0: 0/0 -> 0."""
    m, v = st["m"], st["v"]
    m *= b1
    m += (1 - b1) * g
    v *= b2
    v += (1 - b2) * g * g
    mh = m / (1 - b1 ** t1)
    vh = v / (1 - b2 ** t1)
    if eps > 0:
        return mh / (np.sqrt(vh) + eps)
    den = np.sqrt(vh)
    r = np.zeros_like(mh)
    np.divide(mh, den, out=r, where=den > 0)
    return r


def delta_rule(prob):
    """14.3 * trace(Sigma)/d, trace(Sigma)/d = mean over the features of their mean square (no gradient charge)."""
    return DELTA_FACTOR * float(np.mean(prob.feature_stats()[1] ** 2))


SPEC = {
    "name": "table_adam_white",
    "hypers": {"lr": {"center": N3_SELECTION["lr"], "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "bias_correction": True, "gauge": True, "order": "iid",
              "delta": "14.3 * trace(Sigma)/d", "inverse_root": "eigh"},
    "default": lambda prob: dict(N3_SELECTION),      # N3's MNIST selection, used as constants (delta by the rule)
    "source": "family cov-Adam(0.9,0.99) of adam/experiments/n3_mnist.py (run(), kind 'cadam': S = lr_0 q^(t b/n) "
              "gauge(adam_ratio(omega Mh, 0.9, 0.99, eps = 0)) Mh, Mh = (Sigma + delta I)^(-1/2)), note "
              "paper/adam/notes/n3_mnist.md (selected there on MNIST: (lr_0, q, delta) = (0.0128, 0.75, 1.6)); Adam "
              "with bias corrections as in Kingma and Ba, arXiv:1412.6980 (Algorithm 1; not reopened by the author "
              "of this file, see table_adam.py)",
    "needs_dense": True,
    "role": "study-baseline",
}


def run(prob, cfg, seed, rec):
    n, K, d = prob.n, prob.K, prob.d
    lr0, q = float(cfg["lr"]), float(cfg["q"])
    delta = float(cfg["delta"]) if "delta" in cfg else delta_rule(prob)
    S = prob.weighted_gram() / n                       # one matrix pass (charged by the primitive)
    h, V = np.linalg.eigh(S)
    h = np.maximum(h, 0.0)                             # as n3_mnist.setup
    Mh = (V * (h + delta) ** -0.5) @ V.T               # (Sigma + delta I)^(-1/2), as n3_mnist.cov_factor
    del S

    def step(state, W, omega, t, info):
        b = info["b"]
        if t == 0:
            state["m"], state["v"] = np.zeros((K, d)), np.zeros((K, d))
            info["rec"].note_memory(n * K + 3 * K * d + d * d)          # table, mean, m, v, metric
        lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        return lr * (core.gauge(adam_ratio(state, omega @ Mh, t + 1, BETA1, BETA2, EPS)) @ Mh)

    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=SPEC["fixed"]["order"],
                         remean=cfg.get("remean", True))


# ------------------------------------------------------------------ self-tests
def _transcription(X, y, lam, b, cfg, seed, updates):
    """Independent transcription of n3_mnist.run (kind "cadam") on raw arrays, for the test only."""
    n, d = X.shape
    K = int(y.max()) + 1
    Sg = (X.T @ X) / n
    h, V = np.linalg.eigh(Sg)
    Mh = (V * (np.maximum(h, 0.0) + cfg["delta"]) ** -0.5) @ V.T
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    W = np.zeros((K, d))
    R = core.residual_rows(X @ W.T, y)
    mean = (R.T @ X) / n
    st = {"m": np.zeros((K, d)), "v": np.zeros((K, d))}
    for steps in range(updates):
        idx = draw.choice(n, b, replace=False, shuffle=False)
        Xb = X[idx]
        cur = core.residual_rows(Xb @ W.T, y[idx])
        old = R[idx]
        dl = (cur - old).T @ Xb
        omega = mean + lam * W + dl / b
        lr = cfg["lr"] * cfg["q"] ** (steps * b / n)
        Sx = lr * (core.gauge(adam_ratio(st, omega @ Mh, steps + 1, BETA1, BETA2, EPS)) @ Mh)
        mean += dl / n
        R[idx] = cur
        W -= Sx
    return W


def _selftest():
    rng = np.random.default_rng(0)
    n, d, K, lam, b = 400, 15, 4, 0.01, 8
    X = rng.standard_normal((n, d)) @ np.diag(np.logspace(0, -1.5, d))      # anisotropic features
    y = rng.integers(0, K, n)
    y[:K] = np.arange(K)
    prob = core.Problem("synthetic", X, y, lam)
    ref = core.reference(prob, log=lambda s: None)
    prob.set_reference(ref["fref"], ref["cert"])
    prob.b = b
    cfg = {"lr": 0.02, "q": 0.8, "delta": delta_rule(prob), "remean": False}
    rec = core.Recorder(prob, budget=40, stop_gap=0.0)
    W1 = run(prob, cfg, 5, rec).copy()
    rec.finish()
    W2 = _transcription(X, y, lam, b, cfg, 5, rec.updates)
    dev = float(np.abs(W1 - W2).max())
    gaps = [p[2] for p in rec.points]
    print(f"1. harness port against a transcription of n3's loop (kind cadam), {rec.updates} updates, delta = "
          f"{cfg['delta']:.4g} (rule): largest entrywise difference {dev:.2e}; gap {gaps[0]:.3g} -> {gaps[-1]:.3g}; "
          f"matrix passes charged {prob.matrix:g}")
    assert dev <= 1e-11 and gaps[-1] < 1e-4 and prob.matrix == 1.0
    S = _transcription(X, y, lam, b, cfg, 5, 1)                           # the first step is in the gauge subspace
    cm = float(np.abs(S.mean(axis=0)).max() / np.abs(S).max())
    print(f"2. first step: largest column mean / largest entry = {cm:.2e} (the step is in the gauge subspace)")
    assert cm < 1e-12
    print("table_adam_white: self-test passed")


def _replay_n3():
    """MNIST, N3's selected configuration (0.0128, 0.75, 1.6), seed 10, 65 passes, against the stored run of
    adam/results/n3_mnist.json (F - F_ref(n3) with 6 significant digits), as run.py check does for SAGA."""
    n3 = json.loads((core.ROOT / "adam" / "results" / "n3_mnist.json").read_text())
    fref_n3 = n3["reference"]["objective"]
    blk = n3["confirm"]["cov-Adam(0.9,0.99)"]
    cfg = dict(blk["cfg"])
    assert cfg == {"lr": 0.0128, "q": 0.75, "delta": 1.6}, cfg
    prob = core.load_problem("mnist")
    assert prob.b == 128

    def first(points, col_pass, col_gap, target=1e-6):
        return next((p[col_pass] for p in points if p[col_gap] <= target), None)

    for seed in (10, 11):
        ref_pts = next(r for r in blk["runs"] if r["seed"] == seed)["points"]
        for remean in (False, True):
            rec = core.Recorder(prob, budget=65, stop_gap=float("-inf"))   # n3's final gaps are slightly negative
            run(prob, dict(cfg, remean=remean), seed, rec)
            rec.finish()
            mine = [[p[4], p[0], v - fref_n3] for p, v in zip(rec.points, rec.values)]
            assert len(mine) == len(ref_pts), (len(mine), len(ref_pts))
            same6, worst_big, upto = 0, 0.0, None
            for k, (a, q) in enumerate(zip(mine, ref_pts)):
                assert a[0] == q[0], (a, q)
                same = float(f"{a[2]:.6g}") == q[3]
                same6 += same
                if not same and upto is None:
                    upto = k
                if q[3] > 1e-9:
                    worst_big = max(worst_big, abs(a[2] - q[3]) / abs(q[3]))
            print(f"seed {seed}, table mean {'recomputed (harness default)' if remean else 'incremental (n3)'}: "
                  f"{len(ref_pts)} checkpoints, identical to the 6 stored digits at {same6}"
                  f"{'' if upto is None else ' (first difference at checkpoint %d, pass %.1f)' % (upto, ref_pts[upto][1])}"
                  f"; largest relative difference over the gaps above 1e-9: {worst_big:.2e}; passes to the absolute "
                  f"gap 1e-6: {first(mine, 1, 2)} against stored {first(ref_pts, 1, 3)}; final gap {mine[-1][2]:.4g} "
                  f"against stored {ref_pts[-1][3]:.4g}; {rec.elapsed:.1f} s, matrix passes {prob.matrix:g}",
                  flush=True)


if __name__ == "__main__":
    if "--n3" in sys.argv:
        _replay_n3()
    else:
        _selftest()
