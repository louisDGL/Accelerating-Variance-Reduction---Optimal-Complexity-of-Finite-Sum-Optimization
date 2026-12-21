"""Scout (2026-12-21, unreviewed): zero of Adam's stationary mean field in dimension one.

At a frozen gradient G the stochastic gradients are g_s = G + xi_s, with xi_s the mean of b i.i.d. Exp(1) - 1
variables (variance 1/b, third cumulant 2/b^2). Adam's filters are run without bias correction and with eps = 0:
    m <- beta1 m + (1 - beta1) g,   v <- beta2 v + (1 - beta2) g^2,   step direction m / sqrt(v).
The mean field phi(G) = E[m / sqrt(v)] is estimated by a time average over parallel chains, with common random
numbers for three values of G, and its zero is found by linear interpolation.

Candidate law, first order in 1 - beta2:  G* = c E[xi^3] / (2 E[xi^2]) = c / b here,
with c = (1 - beta1)(1 - beta2) / (1 - beta1 beta2). At beta2 = 0 the direction is the sign of m and the law of
paper I applies: kappa_3 / (6 sigma^2 b) = 1 / (3 b) when beta1 = 0.

Run from the repository root (about one minute, one core):
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 adam/checks/scout_meanfield_1d.py
"""
import numpy as np

rng = np.random.default_rng(0)


def mean_field(Gs, b1, b2, b, nchains=2000, T=6000, burn=1500):
    """Time average of m / sqrt(v) at each frozen gradient of Gs (common random numbers across Gs)."""
    m = np.zeros((len(Gs), nchains))
    v = np.ones((len(Gs), nchains)) / b
    acc = np.zeros(len(Gs))
    cnt = 0
    Gs = np.asarray(Gs)[:, None]
    for t in range(T):
        xi = rng.gamma(b, 1.0, size=nchains) / b - 1.0
        g = Gs + xi[None, :]
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        if t >= burn:
            acc += (m / np.sqrt(v)).mean(axis=1)
            cnt += 1
    return acc / cnt


if __name__ == "__main__":
    cases = [(0.0, 0.9, 1), (0.0, 0.9, 8), (0.0, 0.99, 1), (0.9, 0.99, 1), (0.9, 0.99, 8), (0.9, 0.95, 4),
             (0.0, 0.5, 8), (0.0, 0.0, 8)]
    for (b1, b2, b) in cases:
        c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
        pred = c * (2.0 / b**2) / (2 * (1.0 / b))
        sign_pred = 2.0 / (6 * b)
        Gs = [0.0, pred, 2 * pred] if b2 > 0 else [0.0, sign_pred, 2 * sign_pred]
        phi = mean_field(Gs, b1, b2, b)
        slope = (phi[2] - phi[0]) / (Gs[2] - Gs[0])
        zero = Gs[0] - phi[0] / slope
        print(f"beta1={b1} beta2={b2} b={b}: phi(0)={phi[0]:+.5f} slope={slope:.3f} zero={zero:.5f}  "
              f"first order in 1-beta2: {pred:.5f} (ratio {zero / pred:.3f})  sign-descent law: {sign_pred:.5f}",
              flush=True)
