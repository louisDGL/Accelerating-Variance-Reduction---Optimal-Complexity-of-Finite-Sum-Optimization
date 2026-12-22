"""N1 check 1: validation of the exact evaluator of Adam's stationary mean field (lead H9, and its eps > 0 variant).

Three tests (dimension one, notation of paper/adam/process/BRIEF.md):
  A. finite memory (2 or 3 lags): the Laplace-integral formula against brute-force enumeration of all atoms
     (lattice batch laws), eps = 0 and eps > 0;
  B. infinite memory: the aligned-grid evaluator phi_exact against the same formula with K explicit lags
     (K such that beta2^K < 1e-12), for a lattice law and a Gaussian mixture;
  C. phi_exact against long simulations (phi_sim: independent chains, standard errors from 10 groups), including
     eps > 0 and a rare-event Bernoulli law.
  D. (added 2026-12-22) D1: the lattice cases of C again with independent seeds and 8x the samples (C showed
     z = +1.7 and +2.1 there, with the same noise stream for both cases); D2: the aligned grid against the explicit-lag
     formula at the zeros of the rare-event model (p_eq/pi down to 1e-15); D3: simulations of the rare-event model at
     p = (0.5, 1, 2) p_eq, in the collapsed regime (b pi = 0.01 and 0.02, eps = 0, and eps = 1e-4).
  E. (added 2026-12-22) the lattice cases at G = 0 with 6 more independent seeds each.
  F. (added 2026-12-22) beta1 = 0: phi at and around the rare-event zeros by a conditional Monte Carlo that does not
     use the Laplace-transform formula (see task_F); G: the same for b1 > 0 (task_G).
Run from the repository root:  python3 adam/checks/n1_validate.py --part ABC   (about 2-4 minutes on one core);
python3 adam/checks/n1_validate.py --part D --workers 8   (about 2 minutes on 8 cores);
python3 adam/checks/n1_validate.py --part E --workers 12  (E: 6 more seeds of the lattice cases, 1 minute on 12 cores);
python3 adam/checks/n1_validate.py --part F --workers 4   (F: the rare-event zeros for beta1 = 0 by an independent
conditional Monte Carlo over the renewal structure of the occurrences, down to p_eq/pi = 5e-59; a few minutes);
python3 adam/checks/n1_validate.py --part G --workers 5   (G: the same for b1 = 0.9 and 0.95);
python3 adam/checks/n1_validate.py --part G2 --workers 3  (G2: the one |z| > 3 value of G again, new seeds).
Writes adam/results/n1_validate.json (parts merged: the file is re-read just before each write).
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.getcwd())
from adam.lab import meanfield as mf  # noqa: E402

OUT = "adam/results/n1_validate.json"


def lags(b1, b2, K):
    return [(1 - b1) * b1**k for k in range(K)], [(1 - b2) * b2**k for k in range(K)]


def save(upd):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.update(upd)
    tmp = f"{OUT}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, OUT)


def rare_zero(L, b, b1, b2, eps):
    import importlib.util
    spec = importlib.util.spec_from_file_location("n1_rare", "adam/checks/n1_rare.py")
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    pi = L / b
    law = r.rare_law(pi, b)
    xs, extra, _ = r.zero_log(lambda x: r.phi_p(law, pi * math.exp(x), b1, b2, eps))
    return r, law, pi, pi * math.exp(xs), int(extra)


def task_D(args):
    kind = args[0]
    t0 = time.time()
    if kind == "D1":
        _, name, b1, b2, Gs, seed = args
        law = mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3)
        ms, se = mf.phi_sim(law.sampler(), Gs, b1, b2, nchains=8000, T=40000, ngroups=20, seed=seed)
        out = []
        for G, mm, ss in zip(Gs, ms, se):
            ex = mf.phi_exact(law, G, b1, b2)
            out.append(dict(part="D1", case=name, b1=b1, b2=b2, eps=0.0, G=G, exact=ex, sim=float(mm), se=float(ss),
                            z=float((mm - ex) / ss), nchains=8000, T=40000, ngroups=20, seed=seed))
        return out, time.time() - t0
    if kind == "D2":
        _, L, b, b1, b2 = args
        r, law, pi, peq, extra = rare_zero(L, b, b1, b2, 0.0)
        out = []
        for fac in (1.0, 0.5, 2.0):
            p = peq * fac
            a = r.phi_p(law, p, b1, b2, 0.0)
            mu2 = law.moment(p, 2)
            K = int(math.ceil((math.log(mu2 / ((1 - b2) * p * p)) + 40) / -math.log(b2)))
            w = [(1 - b1) * b1**k for k in range(K)]
            u = [(1 - b2) * b2**k for k in range(K)]
            bb = mf.phi_exact_lags(law, p, w, u, h=0.05, thi=math.log(mu2 / ((1 - b2) * p * p)) + 8)
            out.append(dict(part="D2", L=L, b=b, b1=b1, b2=b2, p_over_peq=fac, peq_over_pi=peq / pi, grid=a,
                            explicit_lags=bb, K=K, diff=a - bb))
        return out, time.time() - t0
    _, L, b, b1, b2, eps, seed = args
    r, law, pi, peq, extra = rare_zero(L, b, b1, b2, eps)
    Ps = [0.5 * peq, peq, 2.0 * peq]
    ms, se = mf.phi_sim(law.sampler(), Ps, b1, b2, eps=eps, nchains=20000, T=30000, ngroups=20, seed=seed)
    out = []
    for fac, p, mm, ss in zip((0.5, 1.0, 2.0), Ps, ms, se):
        ex = r.phi_p(law, p, b1, b2, eps)
        out.append(dict(part="D3", L=L, b=b, b1=b1, b2=b2, eps=eps, p_over_peq=fac, peq_over_pi=peq / pi, exact=ex,
                        sim=float(mm), se=float(ss), z=float((mm - ex) / ss), nchains=20000, T=30000, ngroups=20,
                        seed=seed))
    return out, time.time() - t0


def part_D(workers):
    tasks = [("D1", "lattice{-1,2} b=3", 0.9, 0.95, [0.0, 0.03], 101),
             ("D1", "lattice{-1,2} b=3", 0.0, 0.5, [0.0, 0.03], 202),
             ("D2", 0.01, 8, 0.0, 0.95), ("D2", 0.003, 8, 0.0, 0.95), ("D2", 0.01, 8, 0.9, 0.95),
             ("D3", 0.01, 8, 0.0, 0.95, 0.0, 303), ("D3", 0.02, 8, 0.9, 0.95, 0.0, 404),
             ("D3", 0.01, 8, 0.0, 0.95, 1e-4, 505)]
    with Pool(workers) as pool:
        outs = pool.map(task_D, tasks, chunksize=1)
    rows = [x for o, _ in outs for x in o]
    for x in rows:
        if x["part"] == "D1":
            print(f"D1 {x['case']} b1={x['b1']} b2={x['b2']} G={x['G']:+.3f}: exact={x['exact']:+.6f} "
                  f"sim={x['sim']:+.6f} +- {x['se']:.6f} (z={x['z']:+.2f}; 8000 chains x 40000 steps, seed "
                  f"{x['seed']})")
        elif x["part"] == "D2":
            print(f"D2 b pi={x['L']} b={x['b']} b1={x['b1']} b2={x['b2']} p = {x['p_over_peq']} p_eq (p_eq/pi = "
                  f"{x['peq_over_pi']:.4g}): grid={x['grid']:+.3e} {x['K']} explicit lags={x['explicit_lags']:+.3e} "
                  f"diff={x['diff']:+.1e}")
        else:
            print(f"D3 b pi={x['L']} b={x['b']} b1={x['b1']} b2={x['b2']} eps={x['eps']:g} p = {x['p_over_peq']} "
                  f"p_eq (p_eq/pi = {x['peq_over_pi']:.4g}): exact={x['exact']:+.6f} sim={x['sim']:+.6f} +- "
                  f"{x['se']:.6f} (z={x['z']:+.2f}; 20000 chains x 30000 steps, seed {x['seed']})")
    zs = [abs(x["z"]) for x in rows if "z" in x]
    d2 = max(abs(x["diff"]) for x in rows if x["part"] == "D2")
    print(f"D  max |z| = {max(zs):.2f} over {len(zs)} simulated values; max |grid - explicit lags| (rare) = {d2:.1e}")
    save({"D": rows, "summary_D": dict(max_abs_z=max(zs), n_sim=len(zs), max_abs_D2=d2,
                                        seconds=[s for _, s in outs])})


def task_E(args):
    b1, b2, seed = args
    law = mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3)
    t0 = time.time()
    ms, se = mf.phi_sim(law.sampler(), [0.0], b1, b2, nchains=8000, T=60000, ngroups=20, seed=seed)
    return dict(part="E", b1=b1, b2=b2, G=0.0, sim=float(ms[0]), se=float(se[0]), seed=seed, nchains=8000, T=60000,
                ngroups=20, sec=time.time() - t0)


def part_E(workers):
    """The lattice b = 3 cases of C/D1 again, G = 0, with 6 more independent seeds per (b1, b2) (C and D1 gave
    z = +2.1 and -2.5 for (b1, b2) = (0, 0.5))."""
    tasks = [(b1, b2, 600 + 10 * k + (b1 > 0)) for (b1, b2) in ((0.0, 0.5), (0.9, 0.95)) for k in range(6)]
    with Pool(workers) as pool:
        rows = pool.map(task_E, tasks, chunksize=1)
    law = mf.lattice_batch_law([-1, 2], [2 / 3, 1 / 3], 3)
    summ = {}
    for (b1, b2) in ((0.0, 0.5), (0.9, 0.95)):
        ex = mf.phi_exact(law, 0.0, b1, b2)
        rr = [r for r in rows if r["b1"] == b1 and r["b2"] == b2]
        for r in rr:
            r["exact"] = ex
            r["z"] = (r["sim"] - ex) / r["se"]
            print(f"E  lattice b=3 b1={b1} b2={b2} G=0 seed {r['seed']}: sim={r['sim']:+.6f} +- {r['se']:.6f} "
                  f"(z={r['z']:+.2f})")
        w = np.array([1 / r["se"] ** 2 for r in rr])
        mm = float(np.sum(w * np.array([r["sim"] for r in rr])) / w.sum())
        se = float(1 / math.sqrt(w.sum()))
        zz = np.array([r["z"] for r in rr])
        summ[f"{b1},{b2}"] = dict(exact=ex, pooled=mm, pooled_se=se, z=(mm - ex) / se,
                                  chi2=float(np.sum(((np.array([r["sim"] for r in rr]) - mm) /
                                                     np.array([r["se"] for r in rr])) ** 2)), dof=len(rr) - 1,
                                  z_list=zz.tolist())
        print(f"E  pooled over {len(rr)} seeds (b1={b1}, b2={b2}): sim={mm:+.7f} +- {se:.7f}, exact={ex:+.7f}, "
              f"z={(mm - ex) / se:+.2f}; scatter chi2 = {summ[f'{b1},{b2}']['chi2']:.1f} on {len(rr) - 1} dof")
    save({"E": rows, "summary_E": summ})


def task_F(args):
    """Independent check of the rare-event zeros for beta1 = 0 (conditional Monte Carlo, no Laplace transform):
    phi(p) = E[g0 / sqrt((1-b2) g0^2 + b2 V)], V = stationary v, independent of g0 = p - K0/b.  V is sampled
    exactly from the renewal structure of the occurrences (lags with K >= 1 form a Bernoulli(q) process,
    q = 1 - (1-pi)^b): V = p^2 + sum_{occurrence lags k} (1-b2) b2^k (K_k^2/b^2 - 2 p K_k/b), lags beyond kmax
    (b2^kmax = 1e-14 p^2 b^2) dropped; the expectation over K0 is exact.  Standard error from i.i.d. samples."""
    from scipy.stats import binom
    L, b, b2, facs, seed, nsamp = args
    r, law, pi, peq, extra = rare_zero(L, b, 0.0, b2, 0.0)
    rng = np.random.default_rng(seed)
    K = np.arange(b + 1)
    pk = binom.pmf(K, b, pi)
    q = 1.0 - pk[0]
    cdf1 = np.cumsum(pk[1:] / q)
    CH = 100000
    out = []
    t0 = time.time()
    for fac in facs:
        p = peq * fac
        kmax = int(math.ceil(math.log(1e-14 * p * p * b * b) / math.log(b2)))
        M = int(q * kmax + 10 * math.sqrt(q * kmax) + 20)
        vals, short = [], 0
        for _ in range(nsamp // CH):
            lags = np.cumsum(rng.geometric(q, size=(CH, M)), axis=1) - 1
            short += int((lags[:, -1] <= kmax).sum())
            Ks = np.minimum(1 + np.searchsorted(cdf1, rng.random((CH, M))), b)
            w = np.where(lags <= kmax, (1 - b2) * np.exp(np.minimum(lags, kmax + 1) * math.log(b2)), 0.0)
            V = p * p + (w * (Ks * Ks / (b * b) - 2.0 * p * Ks / b)).sum(axis=1)
            acc = np.zeros(CH)
            for k0 in range(b + 1):
                if pk[k0] < 1e-30:
                    continue
                g0 = p - k0 / b
                acc += pk[k0] * g0 / np.sqrt((1 - b2) * g0 * g0 + b2 * V)
            vals.append(acc)
        vals = np.concatenate(vals)
        mc, se = float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(len(vals)))
        ex = r.phi_p(law, p, 0.0, b2, 0.0)
        out.append(dict(part="F", L=L, b=b, b1=0.0, b2=b2, p_over_peq=fac, peq_over_pi=peq / pi, exact=ex, mc=mc,
                        se=se, z=(mc - ex) / se, nsamp=len(vals), kmax=kmax, M=M, truncated_samples=short, seed=seed))
    return out, time.time() - t0


def task_G(args):
    """As task_F for b1 > 0: given the occurrence history of the previous step (Bernoulli(q) lags, K >= 1 at each),
    m' = p - sum_occ w_k K_k/b and v' = p^2 + sum_occ u_k (K_k^2/b^2 - 2 p K_k/b) are exact; the current step adds
    m = b1 m' + (1-b1) g0, v = b2 v' + (1-b2) g0^2, averaged exactly over K0.  No Laplace transform."""
    from scipy.stats import binom
    L, b, b1, b2, facs, seed, nsamp = args
    r, law, pi, peq, extra = rare_zero(L, b, b1, b2, 0.0)
    rng = np.random.default_rng(seed)
    K = np.arange(b + 1)
    pk = binom.pmf(K, b, pi)
    q = 1.0 - pk[0]
    cdf1 = np.cumsum(pk[1:] / q)
    CH = 100000
    out = []
    t0 = time.time()
    for fac in facs:
        p = peq * fac
        kmax = int(math.ceil(math.log(1e-14 * p * p * b * b) / math.log(b2)))
        M = int(q * kmax + 10 * math.sqrt(q * kmax) + 20)
        vals, short = [], 0
        for _ in range(nsamp // CH):
            lags = np.cumsum(rng.geometric(q, size=(CH, M)), axis=1) - 1
            short += int((lags[:, -1] <= kmax).sum())
            Ks = np.minimum(1 + np.searchsorted(cdf1, rng.random((CH, M))), b)
            ins = lags <= kmax
            lg = np.minimum(lags, kmax + 1)
            wu = np.where(ins, (1 - b2) * np.exp(lg * math.log(b2)), 0.0)
            ww = np.where(ins, (1 - b1) * np.exp(lg * math.log(b1)), 0.0)
            vp = p * p + (wu * (Ks * Ks / (b * b) - 2.0 * p * Ks / b)).sum(axis=1)
            mp = p - (ww * Ks / b).sum(axis=1)
            acc = np.zeros(CH)
            for k0 in range(b + 1):
                if pk[k0] < 1e-30:
                    continue
                g0 = p - k0 / b
                acc += pk[k0] * (b1 * mp + (1 - b1) * g0) / np.sqrt(b2 * vp + (1 - b2) * g0 * g0)
            vals.append(acc)
        vals = np.concatenate(vals)
        mc, se = float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(len(vals)))
        ex = r.phi_p(law, p, b1, b2, 0.0)
        out.append(dict(part="G", L=L, b=b, b1=b1, b2=b2, p_over_peq=fac, peq_over_pi=peq / pi, exact=ex, mc=mc,
                        se=se, z=(mc - ex) / se, nsamp=len(vals), kmax=kmax, M=M, truncated_samples=short, seed=seed))
    return out, time.time() - t0


def part_G(workers):
    tasks = [(0.01, 8, 0.9, 0.95, (0.5, 1.0, 2.0), 801, 2000000),
             (0.003, 8, 0.9, 0.95, (0.1, 1.0, 10.0), 802, 2000000),
             (0.001, 8, 0.9, 0.95, (0.01, 1.0, 100.0), 803, 2000000),
             (0.003, 8, 0.95, 0.95, (0.1, 1.0, 10.0), 804, 2000000),
             (0.001, 8, 0.9, 0.99, (0.1, 1.0, 10.0), 805, 2000000)]
    with Pool(workers) as pool:
        outs = pool.map(task_G, tasks, chunksize=1)
    rows = [x for o, _ in outs for x in o]
    for x in rows:
        print(f"G  b pi={x['L']} b={x['b']} b1={x['b1']} b2={x['b2']} p = {x['p_over_peq']:g} p_eq (p_eq/pi = "
              f"{x['peq_over_pi']:.4g}): exact={x['exact']:+.6f} conditional MC={x['mc']:+.6f} +- {x['se']:.6f} "
              f"(z={x['z']:+.2f}; {x['nsamp']} samples, kmax={x['kmax']}, truncated samples {x['truncated_samples']})")
    print(f"G  max |z| = {max(abs(x['z']) for x in rows):.2f} over {len(rows)} values")
    save({"G": rows, "summary_G": dict(max_abs_z=max(abs(x["z"]) for x in rows), n=len(rows),
                                        seconds=[s_ for _, s_ in outs])})


def task_G2(args):
    kind = args[0]
    if kind == "lags":
        _, L, b, b1, b2, fac = args
        r, law, pi, peq, extra = rare_zero(L, b, b1, b2, 0.0)
        p = peq * fac
        mu2 = law.moment(p, 2)
        K = int(math.ceil((math.log(mu2 / ((1 - b2) * p * p)) + 40) / -math.log(b2)))
        w = [(1 - b1) * b1**k for k in range(K)]
        u = [(1 - b2) * b2**k for k in range(K)]
        bb = mf.phi_exact_lags(law, p, w, u, h=0.05, thi=math.log(mu2 / ((1 - b2) * p * p)) + 8)
        return [dict(part="G2-lags", L=L, b=b, b1=b1, b2=b2, p_over_peq=fac, grid=r.phi_p(law, p, b1, b2, 0.0),
                     explicit_lags=bb, K=K)], 0.0
    return task_G(args[1:])


def part_G2(workers):
    """The one value of G with |z| > 3 ((0.9, 0.95), b pi = 0.003, p = 0.1 p_eq) with two new seeds and twice the
    samples, and the grid evaluator against explicit lags at that point."""
    tasks = [("lags", 0.003, 8, 0.9, 0.95, 0.1), ("G", 0.003, 8, 0.9, 0.95, (0.1,), 901, 4000000),
             ("G", 0.003, 8, 0.9, 0.95, (0.1,), 902, 4000000)]
    with Pool(workers) as pool:
        outs = pool.map(task_G2, tasks, chunksize=1)
    rows = [x for o, _ in outs for x in o]
    for x in rows:
        if x["part"] == "G2-lags":
            print(f"G2 grid={x['grid']:+.9f} explicit lags ({x['K']})={x['explicit_lags']:+.9f}")
        else:
            print(f"G2 seed {x['seed']}: exact={x['exact']:+.6f} conditional MC={x['mc']:+.6f} +- {x['se']:.6f} "
                  f"(z={x['z']:+.2f}; {x['nsamp']} samples)")
    save({"G2": rows})


def part_F(workers):
    tasks = [(0.01, 8, 0.95, (0.5, 1.0, 2.0), 701, 2000000), (0.003, 8, 0.95, (0.1, 1.0, 10.0), 702, 2000000),
             (0.001, 8, 0.95, (0.01, 1.0, 100.0), 703, 2000000), (0.001, 8, 0.99, (0.1, 1.0, 10.0), 704, 2000000)]
    with Pool(workers) as pool:
        outs = pool.map(task_F, tasks, chunksize=1)
    rows = [x for o, _ in outs for x in o]
    for x in rows:
        print(f"F  b pi={x['L']} b={x['b']} b1=0 b2={x['b2']} p = {x['p_over_peq']:g} p_eq (p_eq/pi = "
              f"{x['peq_over_pi']:.4g}): exact={x['exact']:+.6f} conditional MC={x['mc']:+.6f} +- {x['se']:.6f} "
              f"(z={x['z']:+.2f}; {x['nsamp']} samples, kmax={x['kmax']}, truncated samples {x['truncated_samples']})")
    print(f"F  max |z| = {max(abs(x['z']) for x in rows):.2f} over {len(rows)} values")
    save({"F": rows, "summary_F": dict(max_abs_z=max(abs(x["z"]) for x in rows), n=len(rows),
                                        seconds=[s_ for _, s_ in outs])})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="ABC")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if "G2" in a.part:
        part_G2(a.workers)
    elif "G" in a.part:
        part_G(a.workers)
    if "F" in a.part:
        part_F(a.workers)
    if "E" in a.part:
        part_E(a.workers)
    if "D" in a.part:
        part_D(a.workers)
    if "A" not in a.part:
        return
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
    save(res)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
