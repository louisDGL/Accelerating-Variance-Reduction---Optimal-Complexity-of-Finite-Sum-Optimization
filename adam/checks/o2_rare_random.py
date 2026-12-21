"""Note O2 (orchestrator): rare events with random arrivals, Adam with eps = 0, frozen parameter.

Model (hypothesis H8/H11 of the brief): the gradient of the logit of a class is g = p - K/b with K the number of
occurrences in the minibatch. Rare regime: K in {0, 1}, P(K = 1) = lam. With a = b p (model probability in units of
1/b) Adam's direction is  (a - M) / sqrt(a^2 + (1 - 2a) U),  M = sum_j w_j K_j,  U = sum_j u_j K_j  (exact for
Bernoulli K). This script compares, for the zero a_eq of the mean field:
  (S)  "most recent event" sum:   sum_j lam (1-lam)^j (a - w_j)/sqrt(a^2 + (1-2a) u_j) = 0      (numerical zero)
  (G)  closed form:  a = sqrt(1-beta2) [ sqrt(pi) S' B / (Gamma(rho) Gamma(1/2 - rho)) ]^(1/(2 rho)),
       rho = ln(1/(1-lam))/ln(1/beta2),  B = ln(1/beta2),  S' = (1-beta1)/(sqrt(1-beta2) (1 - (1-lam) beta1/sqrt(beta2)))
  (MC) Monte Carlo of the full Bernoulli model (all events kept), zero by bisection with common random numbers
  (P)  the periodic-arrival formula reported in the literature note for beta1 = 0: kappa/(2(exp(kappa/2)-1)),
       kappa = (1-beta2)/lam.
Run:  python3 adam/checks/o2_rare_random.py          (about one minute, one process)
"""
import json, math, os, sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


def zero_recent(lam, b1, b2, J=400000):
    j = np.arange(J)
    w = (1 - b1) * b1 ** j
    u = (1 - b2) * b2 ** j
    pj = lam * (1 - lam) ** j

    def f(la):
        a = math.exp(la)
        return float(np.sum(pj * (a - w) / np.sqrt(a * a + u * (1 - 2 * a))))
    lo, hi = math.log(1e-300), math.log(0.45)
    if f(lo) * f(hi) > 0:
        return float("nan")
    return math.exp(brentq(f, lo, hi, xtol=1e-12))


def closed_form(lam, b1, b2):
    B = math.log(1 / b2)
    rho = math.log(1 / (1 - lam)) / B
    if rho >= 0.5:
        return float("nan")
    S = (1 - b1) / (math.sqrt(1 - b2) * (1 - (1 - lam) * b1 / math.sqrt(b2)))
    logx = 0.5 * math.log(math.pi) + math.log(S * B) - gammaln(rho) - gammaln(0.5 - rho)
    return math.sqrt(1 - b2) * math.exp(logx / (2 * rho))


def mc_field(a, lam, b1, b2, K, burn):
    """mean of (a - M)/sqrt(a^2 + (1-2a) U) over chains and times; K: (chains, T) array of 0/1."""
    n, T = K.shape
    M = np.zeros(n); U = np.zeros(n); acc = 0.0; cnt = 0
    for t in range(T):
        k = K[:, t]
        M = b1 * M + (1 - b1) * k
        U = b2 * U + (1 - b2) * k
        if t >= burn:
            acc += float(np.mean((a - M) / np.sqrt(a * a + (1 - 2 * a) * U + 1e-300)))
            cnt += 1
    return acc / cnt


def zero_mc(lam, b1, b2, seed=0, chains=4000, T=None):
    T = T or int(max(4000, 60 / lam))
    burn = int(max(1000, 20 / lam, 40 / (1 - b2)))
    rng = np.random.default_rng(seed)
    K = (rng.random((chains, T + burn)) < lam).astype(np.float64)
    f = lambda la: mc_field(math.exp(la), lam, b1, b2, K, burn)
    lo, hi = math.log(1e-30), math.log(0.45)
    if f(lo) * f(hi) > 0:
        return float("nan")
    return math.exp(brentq(f, lo, hi, xtol=1e-3))


def main():
    rows = []
    grid = [(0.0, 0.95), (0.9, 0.95), (0.0, 0.99), (0.9, 0.99), (0.9, 0.999)]
    for b1, b2 in grid:
        for kappa in [1.0, 2.5, 5.0, 7.5, 10.0, 20.0]:
            lam = (1 - b2) / kappa
            aS = zero_recent(lam, b1, b2)
            aG = closed_form(lam, b1, b2)
            do_mc = (lam >= 4e-4)
            aM = zero_mc(lam, b1, b2) if do_mc else float("nan")
            per = kappa / (2 * math.expm1(kappa / 2))
            rows.append(dict(beta1=b1, beta2=b2, kappa=kappa, lam=lam, ratio_recent=aS / lam, ratio_closed=aG / lam,
                             ratio_mc=aM / lam, ratio_periodic=per))
            print("beta=(%.2f,%.3f) kappa=%5.1f lam=%.2e  log(p_eq/pi): recent %8.2f  closed %8.2f  MC %8.2f  periodic %7.2f"
                  % (b1, b2, kappa, lam, math.log(aS / lam), math.log(aG / lam) if aG == aG else float("nan"),
                     math.log(aM / lam) if aM == aM else float("nan"), math.log(per)), flush=True)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "o2_rare_random.json")
    json.dump(dict(model="Bernoulli events, eps=0, frozen parameter", rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
