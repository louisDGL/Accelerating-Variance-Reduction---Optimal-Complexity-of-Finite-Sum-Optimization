"""N1 check 1: validation of the exact evaluator of Adam's stationary mean field (lead H9, and its eps > 0 variant).

Three tests (dimension one, notation of paper/adam/process/BRIEF.md):
  A. finite memory (2 or 3 lags): the Laplace-integral formula against brute-force enumeration of all atoms
     (lattice batch laws), eps = 0 and eps > 0;
  B. infinite memory: the aligned-grid evaluator phi_exact against the same formula with K explicit lags
     (K such that beta2^K < 1e-12), for a lattice law and a Gaussian mixture;
  C. phi_exact against long simulations (phi_sim: independent chains, standard errors from 10 groups), including
     eps > 0 and a rare-event Bernoulli law.
Run from the repository root:  python3 adam/checks/n1_validate.py   (about 2-4 minutes on one core).
Writes adam/results/n1_validate.json.
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
from adam.lab import meanfield as mf  # noqa: E402

OUT = "adam/results/n1_validate.json"


def lags(b1, b2, K):
    return [(1 - b1) * b1**k for k in range(K)], [(1 - b2) * b2**k for k in range(K)]


def main():
    t0 = time.time()
    res = {"A": [], "B": [], "C": []}
    # ---------------- A: brute force, finite memory
    laws = [mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3), mf.lattice_batch_law([-1, 0, 3], [0.5, 0.25, 0.25], 2),
            mf.bernoulli_noise_law(0.05, 4)]
    worstA = 0.0
    for law in laws:
        for (b1, b2) in [(0.0, 0.5), (0.9, 0.95), (0.5, 0.3), (0.3, 0.1)]:
            for K in (2, 3):
                w, u = lags(b1, b2, K)
                for G in (0.0, 0.05, -0.2, 0.3):
                    for eps in (0.0, 1e-3, 0.3):
                        bf = mf.phi_bruteforce(law, G, w, u, eps=eps)
                        fo = mf.phi_exact_lags(law, G, w, u, eps=eps)
                        worstA = max(worstA, abs(fo - bf))
                        res["A"].append(dict(law=law.name, b1=b1, b2=b2, K=K, G=G, eps=eps, brute=bf, formula=fo))
    print(f"A  brute force vs formula (3 laws x 4 (b1,b2) x K in {{2,3}} x 4 G x 3 eps = {len(res['A'])} cases): "
          f"max |diff| = {worstA:.2e}", flush=True)
    # ---------------- B: aligned grid (infinite memory) vs K explicit lags
    worstB = 0.0
    for law in (mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3), mf.gaussmix_batch_law(4)):
        for (b1, b2) in [(0.0, 0.9), (0.9, 0.95), (0.5, 0.6), (0.9, 0.99)]:
            K = int(math.log(1e-12) / math.log(b2)) + 1
            w, u = lags(b1, b2, K)
            for G in (0.07, -0.03):
                for eps in (0.0, 0.05):
                    a = mf.phi_exact(law, G, b1, b2, eps=eps)
                    bb = mf.phi_exact_lags(law, G, w, u, eps=eps, h=0.05)
                    fin = mf.phi_exact(law, G, b1, b2, eps=eps, h0=0.03, tlo=-75)
                    worstB = max(worstB, abs(a - bb))
                    res["B"].append(dict(law=law.name, b1=b1, b2=b2, K=K, G=G, eps=eps, grid=a, lags=bb,
                                         grid_finer=fin))
                    print(f"B  {law.name:22s} b1={b1} b2={b2} K={K:5d} G={G:+.2f} eps={eps}: grid={a:.14f} "
                          f"lags={bb:.14f} d={a - bb:+.1e} finer-grid d={fin - a:+.1e}", flush=True)
    print(f"B  max |grid - K lags| = {worstB:.2e} (truncation beta2^K < 1e-12 included)", flush=True)
    # ---------------- C: simulation
    casesC = [
        ("lattice{-1,2} b=3", mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3), 0.9, 0.95, 0.0, [0.0, 0.03]),
        ("lattice{-1,2} b=3", mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3), 0.0, 0.5, 0.0, [0.0, 0.03]),
        ("gamma b=2", mf.gamma_batch_law(2), 0.9, 0.99, 0.0, [0.0, 0.01]),
        ("gamma b=2, eps=0.1", mf.gamma_batch_law(2), 0.9, 0.99, 0.1, [0.0, 0.01]),
        ("bernoulli pi=0.01 b=8 (b pi=0.08)", mf.bernoulli_noise_law(0.01, 8), 0.9, 0.95, 0.0, [-0.009, -0.005]),
        ("bernoulli pi=0.01 b=8, eps=1e-3", mf.bernoulli_noise_law(0.01, 8), 0.9, 0.95, 1e-3, [-0.009, -0.005]),
    ]
    worstC = 0.0
    for name, law, b1, b2, eps, Gs in casesC:
        draw = law.draw_exact if hasattr(law, "draw_exact") else law.sampler()
        T = 20000 if b2 < 0.99 else 40000
        ms, se = mf.phi_sim(draw, Gs, b1, b2, eps=eps, nchains=2000, T=T, seed=1)
        for G, mm, ss in zip(Gs, ms, se):
            ex = mf.phi_exact(law, G, b1, b2, eps=eps)
            z = (mm - ex) / ss
            worstC = max(worstC, abs(z))
            res["C"].append(dict(case=name, b1=b1, b2=b2, eps=eps, G=G, exact=ex, sim=float(mm), se=float(ss),
                                 nchains=2000, T=T, z=float(z)))
            print(f"C  {name:36s} b1={b1} b2={b2} G={G:+.3f}: exact={ex:+.6f} sim={mm:+.6f} +- {ss:.6f} "
                  f"(z={z:+.2f})", flush=True)
    print(f"C  max |z| = {worstC:.2f} over {len(res['C'])} comparisons", flush=True)
    res["summary"] = dict(max_abs_A=worstA, max_abs_B=worstB, max_abs_z_C=worstC, seconds=time.time() - t0)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
