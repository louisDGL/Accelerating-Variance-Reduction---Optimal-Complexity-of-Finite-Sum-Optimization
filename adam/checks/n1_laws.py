"""N1 check 3: the laws H2 (G* in 1/b), H3 (G* as beta2 -> 1 at batch size 1) and a dynamic check of H1.

Exact evaluator adam/lab/meanfield.py (eps = 0 unless stated).  Laws:
  gaussmix  per-sample xi ~ 0.8 N(-0.4, 0.36) + 0.2 N(1.6, 0.36): mean 0, sigma^2 = 1, kappa_3 = 0.768 (a skewed law
            with a density; batch means are exact Gaussian mixtures);
  twopoint  per-sample xi in {-1, 2} w.p. (2/3, 1/3) (paper II): sigma^2 = 2, kappa_3 = 2 (a lattice law; batch means
            exact by binomial weights).
Parts (--part):
  h2  b G* sigma^2/kappa_3 against b for both laws and (beta1, beta2) in {(0,0.5),(0,0.9),(0.9,0.95),(0.9,0.99),
      (0.9,0.999),(0.95,0.95)}, compared with the Gaussian constant C(beta1,beta2) of meanfield.C_gauss
      (twopoint: b in three residue classes mod 3);
  h3  batch size 1, 1-beta2 in {0.1, 0.03, 0.01, 0.003, 0.001}, beta1 in {0, 0.9}: G* / (c E[xi^3]/(2 E[xi^2]));
  h1  Adam with decreasing steps lr_t = lr0 / t^0.6 on f(x) = x^2/2 with additive noise (gradient x + xi), 1000
      chains: final gradient against the predicted zero G*; phi scanned for several zeros;
  h1long  (added 2026-12-22) the twopoint (0, 0.5) setting of h1 again (new seeds; 2e5 and 8e5 steps).
Run from the repository root, e.g.  python3 adam/checks/n1_laws.py --part all --workers 2
Writes adam/results/n1_laws.json (parts merged into the existing file).
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.getcwd())
from adam.lab import meanfield as mf  # noqa: E402

OUT = "adam/results/n1_laws.json"
BETAS = [(0.0, 0.5), (0.0, 0.9), (0.9, 0.95), (0.9, 0.99), (0.9, 0.999), (0.95, 0.95)]
B_GM = [1, 4, 16, 64, 256, 1024, 4096]
B_TP = [16, 17, 18, 64, 65, 66, 256, 257, 258, 1024, 1025, 1026]
KAPPA = {"gaussmix": (1.0, mf.GAUSSMIX_KAPPA3), "twopoint": (2.0, 2.0)}


def twopoint_batch(b):
    K = np.arange(b + 1)
    w = binom.pmf(K, b, 1 / 3)
    keep = w > 1e-28 * w.max()
    return mf.WeightedLaw((3.0 * K[keep] - b) / b, w[keep], name=f"twopoint-batch(b={b})")


def make_law(name, b):
    return mf.gaussmix_batch_law(b) if name == "gaussmix" else twopoint_batch(b)


def task_zero(args):
    name, b, b1, b2 = args
    t0 = time.time()
    law = make_law(name, b)
    s2, k3 = KAPPA[name]
    c = mf.c_first_order(b1, b2)
    guess = 0.5 * c * k3 / (s2 * b)
    fun = lambda G: mf.phi_exact(law, G, b1, b2)  # noqa: E731
    Gs = mf.zero_near(fun, guess, max(abs(guess), 1e-6))
    return dict(law=name, b=b, b1=b1, b2=b2, Gstar=Gs, bG_over_k=b * Gs * s2 / k3, sec=time.time() - t0)


def part_h2(pool):
    tasks = [("gaussmix", b, b1, b2) for (b1, b2) in BETAS for b in B_GM] + \
            [("twopoint", b, b1, b2) for (b1, b2) in BETAS for b in B_TP]
    out = pool.map(task_zero, tasks, chunksize=1)
    Cg = {bb: mf.C_gauss(*bb)[0] for bb in BETAS}
    for r in out:
        r["C_gauss"] = Cg[(r["b1"], r["b2"])]
    for name, Bs in (("gaussmix", B_GM), ("twopoint", B_TP)):
        print(f"\nH2, {name}: b G* sigma^2/kappa_3 (exact zeros), last column C_gauss and c/2")
        print("b1   b2     | " + " ".join(f"{b:>9d}" for b in Bs) + " | C_gauss    c/2")
        for (b1, b2) in BETAS:
            row = {r["b"]: r["bG_over_k"] for r in out if r["law"] == name and r["b1"] == b1 and r["b2"] == b2}
            print(f"{b1:<4} {b2:<6} | " + " ".join(f"{row[b]:9.5f}" for b in Bs) +
                  f" | {Cg[(b1, b2)]:.5f}  {mf.c_first_order(b1, b2) / 2:.5f}")
    print(f"\nC_gauss(0, 1e-6) = {mf.C_gauss(0.0, 1e-6)[0]:.6f} (sign descent 1/6 = {1 / 6:.6f})")
    return out


def task_h3(args):
    name, b1, omb2 = args
    b2 = 1 - omb2
    law = make_law(name, 1)
    s2, k3 = KAPPA[name]
    c = mf.c_first_order(b1, b2)
    pred = c * k3 / (2 * s2)
    fun = lambda G: mf.phi_exact(law, G, b1, b2)  # noqa: E731
    Gs = mf.zero_near(fun, pred, abs(pred) / 2)
    return dict(law=name, b1=b1, b2=b2, Gstar=Gs, pred=pred, ratio=Gs / pred)


def part_h3(pool):
    tasks = [(name, b1, omb2) for name in ("gaussmix", "twopoint") for b1 in (0.0, 0.9)
             for omb2 in (0.1, 0.03, 0.01, 0.003, 0.001) if b1**2 < 1 - omb2]
    out = pool.map(task_h3, tasks, chunksize=1)
    print("\nH3 (batch size 1): G* / (c E[xi^3]/(2 E[xi^2])) as beta2 -> 1; (ratio-1)/(1-beta2) estimates the next term")
    for r in out:
        print(f"  {r['law']:9s} b1={r['b1']} 1-b2={1 - r['b2']:.4g}: G*={r['Gstar']:.6e} pred={r['pred']:.6e} "
              f"ratio={r['ratio']:.5f} (ratio-1)/(1-b2)={(r['ratio'] - 1) / (1 - r['b2']):+.3f}")
    return out


def part_h1(long=False):
    settings = [("gaussmix", 0.0, 0.9, 0.0), ("gaussmix", 0.9, 0.99, 0.0), ("gaussmix", 0.9, 0.99, 1e-8),
                ("gaussmix", 0.9, 0.99, 10.0), ("twopoint", 0.0, 0.5, 0.0), ("twopoint", 0.5, 0.9, 0.0)]
    TS = [(200000, 11)] * len(settings)
    if long:   # the setting with z = -2.1 in part h1, with a new seed and 1x / 4x the horizon
        settings = [("twopoint", 0.0, 0.5, 0.0)] * 3
        TS = [(200000, 12), (800000, 12), (800000, 13)]
    out = []
    for (name, b1, b2, eps), (T, seed) in zip(settings, TS):
        law = make_law(name, 1)
        fun = lambda G: mf.phi_exact(law, G, b1, b2, eps=eps)  # noqa: E731
        zs, xs, fs, mono = mf.find_zeros(fun, -1.0, 1.0, n=40)
        Gs = zs[0] if len(zs) == 1 else float("nan")
        # Adam with decreasing steps on x^2/2 + noise
        rng = np.random.default_rng(seed)
        nch, lr0 = 1000, 0.05 if eps < 1 else 0.5
        draw = law.sampler()
        x = np.zeros(nch)
        m = np.zeros(nch)
        v = np.full(nch, 1.0)
        acc, nacc = np.zeros(nch), 0
        t0 = time.time()
        for t in range(1, T + 1):
            g = x + draw(rng, nch)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            x -= lr0 / t**0.6 * m / (np.sqrt(v) + eps)
            if t > T // 2:
                acc += x
                nacc += 1
        per = acc / nacc
        mean, se = float(per.mean()), float(per.std(ddof=1) / math.sqrt(nch))
        r = dict(law=name, b1=b1, b2=b2, eps=eps, zeros=zs, monotone_on_grid=mono, Gstar=Gs, sim_mean_x=mean,
                 sim_se=se, nchains=nch, T=T, seed=seed, lr="%g/t^0.6" % lr0, sec=time.time() - t0)
        out.append(r)
        print(f"H1 {name:9s} b1={b1} b2={b2} eps={eps:g}: zeros of phi on [-1,1]: {['%.6f' % z for z in zs]} "
              f"(monotone on the 41-point grid: {mono}); Adam lr={lr0}/t^0.6, {T} steps, {nch} chains, gradient x "
              f"averaged over the second half: {mean:.6f} +- {se:.6f} (z = {(mean - Gs) / se:+.2f})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    parts = ["h2", "h3", "h1"] if a.part == "all" else a.part.split(",")
    with Pool(a.workers) as pool:
        if "h3" in parts:
            res["h3"] = part_h3(pool)
            json.dump(res, open(OUT, "w"), indent=1)
        if "h2" in parts:
            res["h2"] = part_h2(pool)
            json.dump(res, open(OUT, "w"), indent=1)
    if "h1" in parts:
        res["h1"] = part_h1()
        json.dump(res, open(OUT, "w"), indent=1)
    if "h1long" in parts:
        res["h1long"] = part_h1(long=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
