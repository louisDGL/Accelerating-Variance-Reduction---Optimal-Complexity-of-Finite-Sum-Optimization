"""T2 (Adam study, 2026-12-21): Monte Carlo check of the exact stationary mean field phi(G) = E[m/sqrt(v)] (eps = 0)
computed by adam/checks/t2_constants.py (formula H9), at points close to its zeros.

Cluster run (one node, worker pool), from the repository root:
    python3 adam/tools/cluster.py run -c 28 -t 9 -- python3 adam/checks/t2_mc.py
Writes adam/results/t2_mc.json and prints, for each case, phi_MC +- standard error (over independent seeds), the exact
phi at the same point, and the implied shift of the zero (phi difference / exact slope).
"""
import json, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t2_constants as T2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "adam", "results", "t2_mc.json")

# (label, noise, b1, b2, parameter, point): gamma -> parameter = batch size b, point = G (Exp(1)-1 batch means);
# poisson -> parameter = lambda = b pi, point = a = b p (y = a - K, K ~ Poisson(lambda))
CASES = [   # points = exact zeros printed by t2_constants.py (run of 2026-12-21)
    ("gamma b=1 (0,0.9)", "gamma", 0.0, 0.9, 1, 0.0682628),
    ("gamma b=1 (0.9,0.99)", "gamma", 0.9, 0.99, 1, 0.0086453),
    ("gamma b=8 (0.9,0.99)", "gamma", 0.9, 0.99, 8, 0.0011081),
    ("poisson lam=0.01 (0.9,0.99)", "poisson", 0.9, 0.99, 0.01, 0.00532303),
    ("poisson lam=0.003 (0.9,0.99)", "poisson", 0.9, 0.99, 0.003, 7.32931e-5),
    ("poisson lam=0.001 (0.9,0.999)", "poisson", 0.9, 0.999, 0.001, 5.07242e-4),
]
NSEED = 8
NCHAIN = 4000
TSTEPS = 150000


def mc(args):
    ci, seed = args
    label, noise, b1, b2, par, G = CASES[ci]
    rng = np.random.default_rng(1000 * ci + seed)
    if noise == "gamma":
        b = par
        draw = lambda: G + rng.gamma(b, 1.0 / b, NCHAIN) - 1.0
        m, v = np.full(NCHAIN, G), np.full(NCHAIN, G * G + 1.0 / b)
    else:
        lam = par
        draw = lambda: G - rng.poisson(lam, NCHAIN)
        m, v = np.full(NCHAIN, G - lam), np.full(NCHAIN, (G - lam) ** 2 + lam)
    burn = int(40 / (1 - b2))
    acc = 0.0
    for t in range(burn + TSTEPS):
        y = draw()
        m = b1 * m + (1 - b1) * y
        v = b2 * v + (1 - b2) * y * y
        if t >= burn:
            acc += (m / np.sqrt(v)).mean()
    return ci, acc / TSTEPS


def main():
    t0 = time.time()
    nw = len(os.sched_getaffinity(0))
    jobs = [(ci, s) for ci in range(len(CASES)) for s in range(NSEED)]
    if nw > 2:
        import multiprocessing as mpr
        with mpr.Pool(min(nw, len(jobs))) as pool:
            out = pool.map(mc, jobs, chunksize=1)
    else:
        out = [mc(j) for j in jobs]
    res = []
    for ci, (label, noise, b1, b2, par, G) in enumerate(CASES):
        vals = np.array([r for c, r in out if c == ci])
        mean, se = vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))
        if noise == "gamma":
            f = lambda g: T2.exact_phi(b1, b2, par, g)[0]
        else:
            f = lambda g: T2.exact_phi_atoms(b1, b2, *T2.poisson_atoms(par, g))[0]
        ex = f(G)
        dG = 1e-3 * G
        slope = (f(G + dG) - f(G - dG)) / (2 * dG)
        res.append({"label": label, "b1": b1, "b2": b2, "par": par, "point": G, "phi_mc": mean, "se": se,
                    "phi_exact": ex, "slope": slope, "zero_shift": (mean - ex) / slope, "zero_shift_se": se / slope,
                    "n_samples": NSEED * NCHAIN * TSTEPS})
        print(f"{label}: point {G:.6g}  phi_MC = {mean:+.3e} +- {se:.1e}  phi_exact = {ex:+.3e}  "
              f"(diff {(mean - ex) / se:+.1f} SE)  slope {slope:.4g}  zero shift {(mean - ex) / slope:+.2e} "
              f"+- {se / slope:.1e}", flush=True)
    with open(OUT, "w") as fo:
        json.dump(res, fo, indent=1)
    print(f"[{time.time() - t0:.0f} s, {nw} cores] wrote {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
