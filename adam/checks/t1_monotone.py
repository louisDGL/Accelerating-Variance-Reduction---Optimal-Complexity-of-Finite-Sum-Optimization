"""T1 (Adam study): is Adam's scalar mean field monotone, and can it have several zeros?

Model (one coordinate, eps = 0 unless stated): at a frozen gradient G the stochastic gradients are g_k = G + xi_k
(k = lag), m = sum_k w_k g_k, v = sum_k u_k g_k^2 with w_k = (1-b1) b1^k, u_k = (1-b2) b2^k, and the mean field is
phi(G) = E[m / sqrt(v)].

Evaluators (three independent ones):
  phi_laplace : the one-dimensional integral of lead H9,
                phi(G) = pi^(-1/2) int_0^inf lam^(-1/2) [sum_j w_j a_j/c_j] prod_k c_k dlam,
                c_k = E exp(-lam u_k g^2), a_j = E[g exp(-lam u_j g^2)], trapezoid rule in s = log(lam),
                lags >= K replaced by their first-order value (error second order in b2^K);
  phi_enum    : exact enumeration over r^K histories of a finitely supported noise, memory truncated at K lags;
  phi_mc      : time average over simulated chains.

Parts:
  1. checks of phi_laplace against phi_enum and phi_mc, and of the step of the quadrature;
  2. the expansion phi(G) = 1 - sigma^2 D / G^2 + O(G^-3), D = 1/2 - (3/2)(1-b2)/(1+b2) + c,
     c = (1-b1)(1-b2)/(1-b1 b2): when D < 0 the mean field exceeds 1 and is not monotone, for every noise law;
  3. search over two- and three-point noise laws and a grid of (b1, b2) for mean fields with several sign changes;
  4. the explicit example (several zeros) and Adam runs on F(w) = w^2/2 from two starting points.

Run from the repository root (a few minutes, 2 processes):
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 python3 adam/checks/t1_monotone.py
Writes adam/results/t1_monotone.json.
"""
import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

SQRTPI = math.sqrt(math.pi)


# ----------------------------------------------------------------------------------------------------------------
# evaluators
# ----------------------------------------------------------------------------------------------------------------
def phi_laplace(Gs, atoms, probs, b1s, b2, ds=0.125, kfac=34.0):
    """Mean field at each G of Gs for each b1 of b1s (array len(b1s) x len(Gs)); finitely supported noise."""
    Gs = np.atleast_1d(np.asarray(Gs, float))
    atoms = np.asarray(atoms, float)
    probs = np.asarray(probs, float)
    b1s = np.atleast_1d(np.asarray(b1s, float))
    g = Gs[:, None] + atoms[None, :]  # (nG, r)
    g2 = g * g
    Eg2 = (probs * g2).sum(1)
    gmin2 = np.maximum(g2.min(1), 1e-300)
    K = 1 if b2 == 0 else int(math.ceil(kfac / math.log(1.0 / b2)))
    K = max(K, 3)
    smin = math.log(1e-13 / Eg2.max())
    smax = math.log(80.0 / ((1.0 - b2) * gmin2.min()))
    s = np.arange(smin, smax + ds, ds)
    lam = np.exp(s)
    logC = np.zeros((len(Gs), len(s)))
    R = np.zeros((len(b1s), len(Gs), len(s)))
    for k in range(K):
        uk = (1.0 - b2) * b2 ** k
        e = lam[None, :, None] * uk * g2[:, None, :]  # (nG, nL, r)
        emin = e.min(2)
        d = np.exp(-(e - emin[:, :, None]))
        den = (probs * d).sum(2)
        num = (probs * g[:, None, :] * d).sum(2)
        logC += -emin + np.log(den)
        ratio = num / den
        for ib, b1 in enumerate(b1s):
            wk = (1.0 - b1) * b1 ** k
            if wk != 0.0:
                R[ib] += wk * ratio
    # lags >= K: lam u_k g^2 << 1 wherever the integrand is not negligible
    if b2 > 0:
        logC += -lam[None, :] * b2 ** K * Eg2[:, None]
    for ib, b1 in enumerate(b1s):
        R[ib] += b1 ** K * Gs[:, None]
    f = np.exp(0.5 * s)[None, None, :] * np.exp(logC)[None, :, :] * R / SQRTPI
    out = ds * (f.sum(2) - 0.5 * (f[:, :, 0] + f[:, :, -1]))
    out += 2.0 / SQRTPI * math.exp(0.5 * smin) * Gs[None, :]  # int_0^{lam_min}: integrand ~ lam^(-1/2) G
    return out


def phi_enum(G, atoms, probs, b1, b2, K):
    """Exact enumeration over all histories of length K (lags >= K dropped: error O(b1^K + b2^K))."""
    atoms = np.asarray(atoms, float)
    probs = np.asarray(probs, float)
    r = len(atoms)
    m = np.zeros(1)
    v = np.zeros(1)
    p = np.ones(1)
    for k in range(K):
        gk = G + atoms
        m = (m[:, None] + (1 - b1) * b1 ** k * gk[None, :]).ravel()
        v = (v[:, None] + (1 - b2) * b2 ** k * (gk * gk)[None, :]).ravel()
        p = (p[:, None] * probs[None, :]).ravel()
    return float((p * m / np.sqrt(v)).sum())


def phi_mc(G, atoms, probs, b1, b2, nchains=4000, T=3000, burn=500, seed=0, eps=0.0):
    rng = np.random.default_rng(seed)
    atoms = np.asarray(atoms, float)
    m = np.full(nchains, float(G))
    v = np.full(nchains, float(G) ** 2 + float((np.asarray(probs) * atoms ** 2).sum()))
    acc = np.zeros(nchains)
    for t in range(T):
        gg = G + atoms[rng.choice(len(atoms), size=nchains, p=probs)]
        m = b1 * m + (1 - b1) * gg
        v = b2 * v + (1 - b2) * gg * gg
        if t >= burn:
            acc += m / (np.sqrt(v) + eps)
    per_chain = acc / (T - burn)
    return float(per_chain.mean()), float(per_chain.std() / math.sqrt(nchains))


# ----------------------------------------------------------------------------------------------------------------
# search
# ----------------------------------------------------------------------------------------------------------------
def center(atoms, probs):
    atoms = np.asarray(atoms, float)
    probs = np.asarray(probs, float) / np.sum(probs)
    atoms = atoms - (probs * atoms).sum()
    return atoms / np.abs(atoms).max(), probs


def g_grid(atoms, n=121):
    lo, hi = -atoms.max(), -atoms.min()  # every zero lies in [lo, hi]: outside, all gradients have one sign
    base = np.linspace(lo - 0.05, hi + 0.05, n)
    near = [-a + sgn * d for a in atoms for sgn in (-1, 1) for d in (2e-3, 6e-3, 2e-2, 5e-2)]
    return np.unique(np.concatenate([base, near]))


def sign_changes(vals):
    sg = np.sign(vals)
    sg = sg[sg != 0]
    return int((sg[1:] != sg[:-1]).sum())


B2S = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
B1S = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95]


def scan_law(args):
    atoms, probs, b2s = args
    atoms, probs = center(atoms, probs)
    Gs = g_grid(atoms)
    rows = []
    for b2 in b2s:
        ph = phi_laplace(Gs, atoms, probs, B1S, b2)
        for ib, b1 in enumerate(B1S):
            if b1 * b1 >= b2 and probs.max() * b1 >= math.sqrt(b2):
                continue  # E|m|/sqrt(v) may be infinite at an atom
            nsc = sign_changes(ph[ib])
            dec = float(np.min(np.diff(ph[ib])))  # most negative increment on the grid
            rows.append((b1, b2, nsc, dec, float(ph[ib].max()), float(ph[ib].min())))
    return atoms.tolist(), probs.tolist(), rows


def make_laws(nrand, seed=1):
    rng = np.random.default_rng(seed)
    laws = []
    for p in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4):  # two-point laws
        laws.append(([-p, 1 - p], [1 - p, p]))
    # structured three-point laws: a heavy far atom, a light near atom, one atom on the other side
    for p3, p1 in itertools.product((0.55, 0.65, 0.8), (0.05, 0.15, 0.3)):
        if p3 + p1 < 0.97:
            laws.append(([-3.0, -1.0, 6.0], [p3, p1, 1 - p3 - p1]))
            laws.append(([-3.0, -1.0, 1.0], [p3, p1, 1 - p3 - p1]))
    for _ in range(nrand):
        r = 3 if rng.random() < 0.8 else 4
        gaps = np.exp(rng.uniform(math.log(0.05), math.log(5.0), size=r - 1))
        atoms = np.concatenate([[0.0], np.cumsum(gaps)])
        probs = rng.dirichlet(np.full(r, 0.5))
        probs = np.maximum(probs, 1e-3)
        laws.append((atoms.tolist(), (probs / probs.sum()).tolist()))
    return laws


# ----------------------------------------------------------------------------------------------------------------
# Adam on F(w) = w^2/2 (gradient G = w), decreasing steps
# ----------------------------------------------------------------------------------------------------------------
def adam_run(w0, atoms, probs, b1, b2, T, eta0=0.5, t0=50.0, theta=0.75, seed=0, eps=0.0):
    rng = np.random.default_rng(seed)
    xi = np.asarray(atoms, float)[rng.choice(len(atoms), size=T, p=probs)]
    try:
        import numba

        @numba.njit(cache=False)
        def loop(w, xi, b1, b2, eta0, t0, theta, eps):
            m = w
            v = w * w + 1e-300
            tail = 0.0
            cnt = 0
            T = xi.shape[0]
            for t in range(T):
                gg = w + xi[t]
                m = b1 * m + (1 - b1) * gg
                v = b2 * v + (1 - b2) * gg * gg
                w = w - eta0 * (t + 1 + t0) ** (-theta) * m / (math.sqrt(v) + eps)
                if t >= T - T // 10:
                    tail += w
                    cnt += 1
            return w, tail / cnt

        return loop(float(w0), xi, b1, b2, eta0, t0, theta, eps)
    except Exception:
        w = float(w0)
        m, v, tail, cnt = w, w * w + 1e-300, 0.0, 0
        for t in range(T):
            gg = w + xi[t]
            m = b1 * m + (1 - b1) * gg
            v = b2 * v + (1 - b2) * gg * gg
            w -= eta0 * (t + 1 + t0) ** (-theta) * m / (math.sqrt(v) + eps)
            if t >= T - T // 10:
                tail += w
                cnt += 1
        return w, tail / cnt


def zeros_of(Gs, vals):
    out = []
    for i in range(len(Gs) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            z = Gs[i] - vals[i] * (Gs[i + 1] - Gs[i]) / (vals[i + 1] - vals[i])
            out.append((float(z), "up" if vals[i + 1] > vals[i] else "down"))
    return out


def main():
    t_start = time.time()
    res = {}

    # ---- 1. checks of the evaluator ----------------------------------------------------------------------------
    print("== 1. checks of the Laplace formula (H9) ==")
    checks = []
    atoms, probs = center([-3.0, -1.0, 6.0], [0.65, 0.15, 0.20])
    for (b1, b2, G) in [(0.2, 0.1, 0.13), (0.0, 0.3, -0.2), (0.3, 0.3, 0.31), (0.25, 0.1, 0.45), (0.1, 0.05, 0.2)]:
        a = float(phi_laplace([G], atoms, probs, [b1], b2)[0, 0])
        a2 = float(phi_laplace([G], atoms, probs, [b1], b2, ds=0.0625, kfac=44.0)[0, 0])
        e = phi_enum(G, atoms, probs, b1, b2, K=13)
        mc, se = phi_mc(G, atoms, probs, b1, b2)
        checks.append(dict(b1=b1, b2=b2, G=G, laplace=a, laplace_fine=a2, enum_K13=e, mc=mc, mc_se=se))
        print(f"b1={b1} b2={b2} G={G}: laplace {a:.8f} (finer grid {a2:.8f})  enum(K=13) {e:.8f}  MC {mc:.5f}+-{se:.5f}")
    for (b1, b2, G) in [(0.9, 0.99, 0.05), (0.9, 0.9, -0.1), (0.5, 0.7, 0.2)]:
        a = float(phi_laplace([G], atoms, probs, [b1], b2)[0, 0])
        mc, se = phi_mc(G, atoms, probs, b1, b2, T=6000, burn=1500)
        checks.append(dict(b1=b1, b2=b2, G=G, laplace=a, mc=mc, mc_se=se))
        print(f"b1={b1} b2={b2} G={G}: laplace {a:.8f}  MC {mc:.5f}+-{se:.5f}")
    res["checks"] = checks

    # ---- 2. expansion at infinity -------------------------------------------------------------------------------
    print("== 2. phi(G) = 1 - sigma^2 D/G^2 + ..., Rademacher noise (sigma = 1) ==")
    exp_rows = []
    for (b1, b2) in [(0.25, 0.1), (0.3, 0.1), (0.1, 0.1), (0.0, 0.1), (0.9, 0.3), (0.9, 0.6), (0.4, 0.15), (0.9, 0.99)]:
        c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
        D = 0.5 - 1.5 * (1 - b2) / (1 + b2) + c
        thr = b2 * (2 - b2) / (1 - b2 + b2 * b2)
        Gs = np.array([4.0, 8.0, 16.0])
        ph = phi_laplace(Gs, [-1.0, 1.0], [0.5, 0.5], [b1], b2)[0]
        meas = ((1 - ph) * Gs ** 2).tolist()
        exp_rows.append(dict(b1=b1, b2=b2, D=D, threshold_b1=thr, G=Gs.tolist(), phi=ph.tolist(), G2_times_1_minus_phi=meas))
        print(f"b1={b1} b2={b2}: D={D:+.5f} (D<0 iff b1>{thr:.4f}; sqrt(b2)={math.sqrt(b2):.4f});"
              f" (1-phi)G^2 at G=4,8,16: {meas[0]:+.5f} {meas[1]:+.5f} {meas[2]:+.5f}; phi(4)={ph[0]:.6f}")
    res["expansion"] = exp_rows

    # ---- 3. search ----------------------------------------------------------------------------------------------
    nrand = int(os.environ.get("T1_NRAND", "110"))
    laws = make_laws(nrand)
    print(f"== 3. search: {len(laws)} laws x b2 in {B2S} x b1 in {B1S} ==")
    jobs = [(a, p, B2S if i % 3 == 0 else B2S[:-1]) for i, (a, p) in enumerate(laws)]
    with Pool(2) as pool:
        out = pool.map(scan_law, jobs, chunksize=4)
    table = {}
    multi = []
    for atoms_, probs_, rows in out:
        for (b1, b2, nsc, dec, mx, mn) in rows:
            key = (b1, b2)
            t = table.setdefault(key, dict(n=0, multi=0, nonmono=0, max_sc=0, worst_dec=0.0))
            t["n"] += 1
            t["multi"] += nsc > 1
            t["nonmono"] += dec < -1e-7
            t["max_sc"] = max(t["max_sc"], nsc)
            t["worst_dec"] = min(t["worst_dec"], dec)
            if nsc > 1:
                multi.append(dict(b1=b1, b2=b2, atoms=atoms_, probs=probs_, sign_changes=nsc))
    print("fraction of laws with a non-monotone mean field on the grid / with more than one sign change")
    print("b2 \\ b1 " + "".join(f"{b1:>14}" for b1 in B1S))
    for b2 in B2S:
        line = f"{b2:<8}"
        for b1 in B1S:
            t = table.get((b1, b2))
            line += f"{'--':>14}" if t is None else f"{t['nonmono']:>6}/{t['multi']:>3}/{t['n']:<3}"
        print(line)
    res["search"] = [dict(b1=k[0], b2=k[1], **{kk: (int(vv) if kk != "worst_dec" else vv) for kk, vv in v.items()})
                     for k, v in sorted(table.items())]
    res["search_multi_examples"] = multi[:60]
    res["search_n_laws"] = len(laws)
    print(f"{len(multi)} (law, b1, b2) cases with more than one sign change")
    bounded = [m for m in multi if m["b1"] ** 2 < m["b2"]]
    print(f"   of which {len(bounded)} with b1^2 < b2")
    for m in (bounded[:8] or multi[:8]):
        print("  ", m)

    # ---- 4. explicit example ------------------------------------------------------------------------------------
    print("== 4. explicit example ==")
    ex = []
    cands = [m for m in multi if m["b1"] ** 2 < m["b2"]] or multi
    seen = set()
    for m in cands:
        key = (tuple(np.round(m["atoms"], 6)), m["b1"], m["b2"])
        if key in seen or len(ex) >= 3:
            continue
        seen.add(key)
        atoms = np.array(m["atoms"])
        probs = np.array(m["probs"])
        b1, b2 = m["b1"], m["b2"]
        Gs = np.unique(np.concatenate([np.linspace(-atoms.max(), -atoms.min(), 801),
                                       [-a + s_ * d for a in atoms for s_ in (-1, 1) for d in (1e-3, 3e-3)]]))
        Gs = Gs[np.min(np.abs(Gs[:, None] + atoms[None, :]), axis=1) > 5e-4]
        ph = phi_laplace(Gs, atoms, probs, [b1], b2)[0]
        zs = zeros_of(Gs, ph)
        runs = []
        stable = [z for z, kind in zs if kind == "up"]
        for z in stable:
            for seed in (0, 1):
                wT, wbar = adam_run(z + 0.02 * (1 if seed else -1), atoms, probs, b1, b2, T=2_000_000, seed=seed)
                runs.append(dict(start=z + 0.02 * (1 if seed else -1), seed=seed, w_final=wT, w_tail_mean=wbar))
        mcs = []
        for z, kind in zs:
            for dz in (-0.01, 0.01):
                mc, se = phi_mc(z + dz, atoms, probs, b1, b2, nchains=4000, T=4000, burn=500, seed=3)
                mcs.append(dict(G=z + dz, mc=mc, se=se))
        ex.append(dict(b1=b1, b2=b2, atoms=atoms.tolist(), probs=probs.tolist(), zeros=zs, adam_runs=runs, mc_near_zeros=mcs,
                       phi_max=float(ph.max()), phi_min=float(ph.min())))
        print(f"b1={b1} b2={b2} atoms={np.round(atoms, 5).tolist()} probs={np.round(probs, 5).tolist()}")
        print("   zeros (G, crossing):", [(round(z, 5), k) for z, k in zs])
        for r_ in runs:
            print(f"   Adam on w^2/2 from w0={r_['start']:.4f} (seed {r_['seed']}): mean of the last tenth {r_['w_tail_mean']:.5f}")
        for q in mcs:
            print(f"   MC phi({q['G']:.4f}) = {q['mc']:+.5f} +- {q['se']:.5f}")
    res["examples"] = ex
    res["seconds"] = time.time() - t_start
    os.makedirs("adam/results", exist_ok=True)
    with open("adam/results/t1_monotone.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote adam/results/t1_monotone.json ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
