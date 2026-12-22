"""T1 (Adam study): Adam's scalar mean field: potential for beta1 = beta2, monotonicity, several zeros.

Model (one coordinate): at a frozen gradient G the stochastic gradients are g_k = G + xi_k (k = lag),
m = sum_k w_k g_k, v = sum_k u_k g_k^2 with w_k = (1-b1) b1^k, u_k = (1-b2) b2^k, and the mean field is
phi(G) = E[m / (sqrt(v) + eps)] (eps = 0 unless stated). Note: paper/adam/notes/t1_convergence.tex.

Evaluators (three independent ones):
  phi_laplace : phi(G) = pi^(-1/2) int_0^inf lam^(-1/2) [sum_j w_j a_j/c_j] prod_k c_k dlam (lead H9, eps = 0),
                c_k = E exp(-lam u_k g^2), a_j = E[g exp(-lam u_j g^2)], trapezoid rule in s = log(lam),
                lags >= K replaced by their first-order value (error second order in b2^K);
  phi_enum    : exact enumeration over r^K histories of a finitely supported noise, lags >= K replaced by their
                means (error second order in b1^K, b2^K); any eps >= 0;
  phi_mc      : time average over simulated chains.

Parts:
  1. checks of phi_laplace against phi_enum and phi_mc;
  2. beta1 = beta2 (Proposition "potential", Theorem A of the note): phi = d/dG E nu_u(G 1 + X), its zero is the
     minimizer; Adam (eps = 0, lattice noise) on a quadratic in dimension 1 and 2 converges to it;
  3. the expansion phi(G) = 1 - sigma^2 D / G^2 + O(G^-3) (Proposition "overshoot"), D = 1/2 + c - (3/2)(1-b2)/(1+b2);
  4. search over two-, three- and four-point laws and a grid of (b1, b2): non-monotone fields, several zeros;
  5. targeted search of three zeros in a family of three-point laws, inside b1^2 < b2 (5) and outside (5b);
  6. explicit examples with three zeros: zeros on a fine grid, the three evaluators between the zeros, and Adam runs
     on F(w) = w^2/2 from two starting points (large and small step sizes, eps = 0 and eps > 0).

Run from the repository root (about 6 minutes on 16 cores; T1_PROCS sets the number of worker processes):
    python3 adam/tools/cluster.py run -c 16 -t 9 -- python3 adam/checks/t1_monotone.py
Writes adam/results/t1_monotone.json.
"""
import itertools
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

try:
    import numba

    njit = numba.njit(cache=False)
except Exception:  # pragma: no cover
    def njit(f):
        return f

SQRTPI = math.sqrt(math.pi)


# ----------------------------------------------------------------------------------------------------------------
# evaluators
# ----------------------------------------------------------------------------------------------------------------
def phi_laplace(Gs, atoms, probs, b1s, b2, ds=0.125, kfac=34.0):
    """Mean field (eps = 0) at each G of Gs for each b1 of b1s (array len(b1s) x len(Gs)); finite support."""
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


def _histories(atoms, probs, K):
    idx = np.array(np.meshgrid(*[range(len(atoms))] * K, indexing="ij")).reshape(K, -1)
    return np.asarray(atoms, float)[idx], np.prod(np.asarray(probs, float)[idx], axis=0)


def phi_enum(Gs, atoms, probs, b1, b2, K, eps=0.0, psi=False):
    """Enumeration over the r^K histories of the K newest lags; older lags replaced by their means.
    psi=True returns E sqrt(v) instead (the potential of the case b1 = b2, eps = 0)."""
    Gs = np.atleast_1d(np.asarray(Gs, float))
    xi, p = _histories(atoms, probs, K)
    wk = (1 - b1) * b1 ** np.arange(K)
    uk = (1 - b2) * b2 ** np.arange(K)
    s2 = float((np.asarray(probs) * np.asarray(atoms, float) ** 2).sum())
    out = np.empty(len(Gs))
    for i, G in enumerate(Gs):
        g = G + xi
        m = (wk[:, None] * g).sum(0) + b1 ** K * G
        v = (uk[:, None] * g * g).sum(0) + b2 ** K * (G * G + s2)
        out[i] = float((p * np.sqrt(v)).sum()) if psi else float((p * m / (np.sqrt(v) + eps)).sum())
    return out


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


def zeros_of(Gs, vals):
    out = []
    for i in range(len(Gs) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            z = Gs[i] - vals[i] * (Gs[i + 1] - Gs[i]) / (vals[i + 1] - vals[i])
            out.append((float(z), "up" if vals[i + 1] > vals[i] else "down"))
    return out


def fine_grid(atoms, lo, hi, n=600, dmin=1e-5, dmax=0.3, nd=60):
    base = np.linspace(lo, hi, n)
    near = [-a + sg * d for a in atoms for sg in (-1, 1) for d in np.geomspace(dmin, dmax, nd)]
    G = np.unique(np.concatenate([base, near]))
    G = G[(G >= lo) & (G <= hi)]
    return G[np.min(np.abs(G[:, None] + np.asarray(atoms)[None, :]), axis=1) > 0.5 * dmin]


# ----------------------------------------------------------------------------------------------------------------
# Adam on a quadratic (gradient G = H w), steps eta_t = eta0 (t + t0)^(-theta), m_0 = v_0 = 0, no bias correction
# ----------------------------------------------------------------------------------------------------------------
@njit
def _adam1d(w0, atoms, cum, b1, b2, eps, eta0, t0, theta, T, seed):
    np.random.seed(seed)
    w = w0
    m = 0.0
    v = 0.0
    tail = 0.0
    cnt = 0
    for t in range(T):
        u = np.random.random()
        j = 0
        while u > cum[j]:
            j += 1
        g = w + atoms[j]
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        den = math.sqrt(v) + eps
        if den > 0.0:
            w -= eta0 * (t + 1 + t0) ** (-theta) * m / den
        if t >= T - T // 10:
            tail += w
            cnt += 1
    return w, tail / cnt


@njit
def _adam2d(w0, H, atoms1, cum1, atoms2, cum2, b1, b2, eps, eta0, t0, theta, T, seed):
    np.random.seed(seed)
    w = w0.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    tail = np.zeros(2)
    cnt = 0
    g = np.zeros(2)
    for t in range(T):
        u = np.random.random()
        j = 0
        while u > cum1[j]:
            j += 1
        g[0] = H[0, 0] * w[0] + H[0, 1] * w[1] + atoms1[j]
        u = np.random.random()
        j = 0
        while u > cum2[j]:
            j += 1
        g[1] = H[1, 0] * w[0] + H[1, 1] * w[1] + atoms2[j]
        eta = eta0 * (t + 1 + t0) ** (-theta)
        for i in range(2):
            m[i] = b1 * m[i] + (1 - b1) * g[i]
            v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i]
            den = math.sqrt(v[i]) + eps
            if den > 0.0:
                w[i] -= eta * m[i] / den
        if t >= T - T // 10:
            tail += w
            cnt += 1
    return tail / cnt


def cumul(probs):
    c = np.cumsum(np.asarray(probs, float))
    c[-1] = 2.0
    return c


def adam_task(args):
    w0, atoms, probs, b1, b2, eps, eta0, t0, theta, T, seed = args
    return _adam1d(float(w0), np.asarray(atoms, float), cumul(probs), b1, b2, eps, eta0, t0, theta, int(T), int(seed))


# ----------------------------------------------------------------------------------------------------------------
# searches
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
TOL_DEC = 1e-6  # a decrease of phi between two grid points smaller than this is not counted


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


LB2_IN = [-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0]
R_IN = [0.8, 0.9, 0.95, 0.99]
LB2_OUT = [-6.0, -5.0, -4.0, -3.0, -2.5, -2.0, -1.5, -1.0]
R_OUT = [1.2, 1.5, 1.9]  # the heaviest atom has p1 > 1/2, and phi is finite at it only if p1 r < 1: r < 2


def targeted(args):
    """Three-point laws -(1+gap) (p1 above 1/2), -1 (p2), a3 > 0; b1 = r sqrt(b2); returns, for each (log10 b2, r),
    the best case with a bump above zero followed by a dip below zero to the right of G = 1 (margin = min(bump, -dip)),
    and the numbers of draws evaluated and of draws with such a bump and dip (three zeros).
    K > 0: enumeration with K lags (small b1, b2 only); K = 0: phi_laplace."""
    seed, ndraw, K, lb2s, rs, p1max = args
    rng = np.random.default_rng(seed)
    best = {}
    stats = {}  # (log10 b2, r) -> [draws evaluated, draws with three zeros]
    for _ in range(ndraw):
        lb2 = float(rng.choice(lb2s))
        b2 = 10.0 ** lb2
        r = float(rng.choice(rs))
        gap = math.exp(rng.uniform(math.log(0.01), math.log(2.0)))
        p1 = rng.uniform(0.5, p1max)
        p2 = rng.uniform(0.08, 0.45)
        p3 = 1 - p1 - p2
        if p3 < 0.03 or p1 * r >= 0.98:  # p_max b1 < sqrt(b2): the mean field is finite at the atoms
            continue
        a3 = ((1 + gap) * p1 + p2) / p3
        atoms = np.array([-(1 + gap), -1.0, a3])
        probs = np.array([p1, p2, p3])
        b1 = r * math.sqrt(b2)
        Gs = 1.0 + gap * np.concatenate([np.geomspace(1e-5, 0.5, 120), np.linspace(0.502, 0.9995, 120)])
        ph = phi_enum(Gs, atoms, probs, b1, b2, K) if K > 0 else phi_laplace(Gs, atoms, probs, [b1], b2)[0]
        key = (lb2, r)
        st = stats.setdefault(key, [0, 0])
        st[0] += 1
        i = int(np.argmax(ph[:120]))
        if ph[i] <= 0:
            continue
        dip = ph[i:].min()
        if dip >= 0:
            continue
        st[1] += 1
        margin = float(min(ph[i], -dip))
        if key not in best or margin > best[key]["margin"]:
            best[key] = dict(log10_b2=lb2, r=r, b1=b1, b2=b2, margin=margin, bump=float(ph[i]), dip=float(dip),
                             atoms=atoms.tolist(), probs=probs.tolist())
    return best, stats


# ----------------------------------------------------------------------------------------------------------------
# explicit examples
# ----------------------------------------------------------------------------------------------------------------
def study_example(name, atoms, probs, b1, b2, pool, K_enum, eps_run):
    atoms = np.asarray(atoms, float)
    probs = np.asarray(probs, float)
    K_enum = min(K_enum, int(math.log(3e5) / math.log(len(atoms))))
    enum_ok = b2 ** K_enum <= 2e-3 and b1 ** K_enum <= 2e-3  # otherwise the truncated enumeration is not reliable
    lo, hi = -atoms.max(), -atoms.min()
    Gs = fine_grid(atoms, lo + 1e-3, hi - 1e-3)
    ph = phi_laplace(Gs, atoms, probs, [b1], b2)[0]
    zs = zeros_of(Gs, ph)
    out = dict(name=name, b1=b1, b2=b2, b1sq_over_b2=b1 * b1 / b2, atoms=atoms.tolist(), probs=probs.tolist(),
               zeros=zs, phi_max=float(ph.max()), phi_min=float(ph.min()))
    print(f"[{name}] b1={b1:.6g} b2={b2:.6g} b1^2/b2={b1 * b1 / b2:.3f} atoms={np.round(atoms, 5).tolist()} "
          f"probs={np.round(probs, 5).tolist()}")
    print("   zeros of phi (phi_laplace, fine grid):", [(round(z, 6), k) for z, k in zs])
    if len(zs) < 3:
        return out
    z = [q[0] for q in zs]
    # test points: outside the extreme zeros and between consecutive zeros (where |phi| is largest on the grid)
    pts = [z[0] - 0.5 * (z[1] - z[0])]
    for a, b in zip(z[:-1], z[1:]):
        sel = (Gs > a) & (Gs < b)
        pts.append(float(Gs[sel][np.argmax(np.abs(ph[sel]))]) if sel.any() else 0.5 * (a + b))
    pts.append(z[-1] + 0.5 * (z[-1] - z[-2]))
    lap = phi_laplace(pts, atoms, probs, [b1], b2)[0]
    nan = np.full(len(pts), float("nan"))
    en = phi_enum(pts, atoms, probs, b1, b2, K_enum) if enum_ok else nan
    en_eps = phi_enum(pts, atoms, probs, b1, b2, K_enum, eps=eps_run) if enum_ok else nan
    mcs = pool.starmap(phi_mc, [(p, atoms, probs, b1, b2, 8000, 5000, 500, 7 + i) for i, p in enumerate(pts)])
    out["between_zeros"] = [dict(G=p, laplace=float(a), enum=float(e), enum_eps=float(ee), mc=m, mc_se=se)
                            for p, a, e, ee, (m, se) in zip(pts, lap, en, en_eps, mcs)]
    for q in out["between_zeros"]:
        print(f"   phi({q['G']:.6f}): laplace {q['laplace']:+.6f}  enum(K={K_enum}) {q['enum']:+.6f}  "
              f"MC {q['mc']:+.6f} +- {q['mc_se']:.6f}   [eps={eps_run:g}: enum {q['enum_eps']:+.6f}]")
    # zeros with eps > 0 (enumeration on the fine grid restricted to the neighbourhood of the zeros)
    if enum_ok:
        sel = (Gs > z[0] - 2 * (z[1] - z[0])) & (Gs < z[-1] + 0.5 * (z[-1] - z[-2]))
        zs_eps = zeros_of(Gs[sel], phi_enum(Gs[sel], atoms, probs, b1, b2, K_enum, eps=eps_run))
        out["zeros_eps"] = dict(eps=eps_run, zeros=zs_eps)
        print(f"   zeros with eps={eps_run:g} (phi_enum, K={K_enum}):", [(round(a, 6), k) for a, k in zs_eps])
    else:
        print(f"   (enumeration with K={K_enum} lags not reliable for these b1, b2: no enum column, no zeros for eps > 0)")
    # Adam on F(w) = w^2/2 from the left and from the right of all zeros
    stable = [a for a, k in zs if k == "up"]
    barrier = min(abs(q["laplace"]) * (b - a) for q, a, b in zip(out["between_zeros"][1:-1], z[:-1], z[1:]))
    starts = dict(left=z[0] - 0.25 * (hi - lo), right=z[-1] + 0.25 * (hi - lo))
    nseed, T = 24, 5_000_000
    scheds = dict(large=dict(eta0=0.5 * (hi - lo), t0=50.0, theta=0.75),
                  small=dict(eta0=0.1 * barrier * (1 + 1e6) ** 0.75, t0=1e6, theta=0.75))
    runs = []
    for sname, sch in scheds.items():
        for eps in (0.0, eps_run):
            for stn, w0 in starts.items():
                res = pool.map(adam_task, [(w0, atoms, probs, b1, b2, eps, sch["eta0"], sch["t0"], sch["theta"], T, sd)
                                           for sd in range(nseed)])
                tails = np.array([r[1] for r in res])
                near = np.argmin(np.abs(tails[:, None] - np.array(stable)[None, :]), axis=1)
                counts = [int((near == j).sum()) for j in range(len(stable))]
                dist = float(np.max(np.min(np.abs(tails[:, None] - np.array(stable)[None, :]), axis=1)))
                runs.append(dict(schedule=sname, first_step=sch["eta0"] * (1 + sch["t0"]) ** (-sch["theta"]), eps=eps,
                                 start=stn, w0=w0, T=T, seeds=nseed, stable_zeros=stable, counts=counts,
                                 max_dist_to_nearest_stable_zero=dist))
                print(f"   Adam, {sname} steps (first step {runs[-1]['first_step']:.3g}), eps={eps:g}, start {stn} "
                      f"(w0={w0:.4f}): seeds ending nearest to the stable zeros {np.round(stable, 5).tolist()}: {counts}"
                      f"  (max distance of a tail mean to its zero {dist:.2e})")
    out["adam_runs"] = runs
    return out


def main():
    t_start = time.time()
    nproc = int(os.environ.get("T1_PROCS", "0")) or min(len(os.sched_getaffinity(0)), 24)
    print(f"{nproc} worker processes")
    pool = Pool(nproc)
    res = {}

    # ---- 1. checks of the evaluators ---------------------------------------------------------------------------
    print("== 1. checks of the Laplace formula (H9) ==")
    checks = []
    atoms, probs = center([-3.0, -1.0, 6.0], [0.65, 0.15, 0.20])
    cases = [(0.2, 0.1, 0.13), (0.0, 0.3, -0.2), (0.3, 0.3, 0.31), (0.25, 0.1, 0.45), (0.1, 0.05, 0.2),
             (0.9, 0.99, 0.05), (0.9, 0.9, -0.1), (0.5, 0.7, 0.2)]
    mcs = pool.starmap(phi_mc, [(G, atoms, probs, b1, b2, 4000, 6000, 1500) for (b1, b2, G) in cases])
    for (b1, b2, G), (mc, se) in zip(cases, mcs):
        a = float(phi_laplace([G], atoms, probs, [b1], b2)[0, 0])
        a2 = float(phi_laplace([G], atoms, probs, [b1], b2, ds=0.0625, kfac=44.0)[0, 0])
        e = float(phi_enum([G], atoms, probs, b1, b2, K=13)[0]) if b2 <= 0.3 else None
        checks.append(dict(b1=b1, b2=b2, G=G, laplace=a, laplace_fine=a2, enum_K13=e, mc=mc, mc_se=se))
        print(f"b1={b1} b2={b2} G={G}: laplace {a:.8f} (finer grid {a2:.8f})  enum(K=13) "
              f"{'%.8f' % e if e is not None else '--'}  MC {mc:.5f}+-{se:.5f}")
    res["checks"] = checks

    # ---- 2. beta1 = beta2: potential and Theorem A --------------------------------------------------------------
    print("== 2. beta1 = beta2: phi = dPsi/dG, zero = argmin Psi; Adam (eps = 0, lattice noise) converges to it ==")
    pot = []
    law2 = ([-0.25, 0.75], [0.75, 0.25])  # two-point, skewed, mean 0
    law3 = tuple(x.tolist() for x in center([-3.0, -1.0, 6.0], [0.65, 0.15, 0.20]))
    for (atoms, probs), b in [(law2, 0.3), (law2, 0.5), (law3, 0.3), (law3, 0.5)]:
        K = 11 if len(atoms) == 3 else 16
        Gq = np.linspace(-0.6, 0.6, 13)
        h = 1e-4
        dpsi = (phi_enum(Gq + h, atoms, probs, b, b, K, psi=True) - phi_enum(Gq - h, atoms, probs, b, b, K, psi=True)) / (2 * h)
        ph = phi_laplace(Gq, atoms, probs, [b], b)[0]
        Gf = fine_grid(atoms, -max(atoms) + 1e-3, -min(atoms) - 1e-3)
        phf = phi_laplace(Gf, atoms, probs, [b], b)[0]
        zs = zeros_of(Gf, phf)
        Gl = zs[0][0] + np.linspace(-0.05, 0.05, 101)
        psil = phi_enum(Gl, atoms, probs, b, b, K, psi=True)
        row = dict(atoms=list(atoms), probs=list(probs), beta=b, K=K, max_abs_dPsi_minus_phi=float(np.max(np.abs(dpsi - ph))),
                   min_increment_phi=float(np.min(np.diff(phf))), zeros=zs, argmin_psi_on_grid=float(Gl[np.argmin(psil)]),
                   phi_range=[float(phf.min()), float(phf.max())])
        pot.append(row)
        print(f"law {np.round(atoms, 4).tolist()} {np.round(probs, 3).tolist()} beta={b}: max|dPsi/dG - phi| = "
              f"{row['max_abs_dPsi_minus_phi']:.2e} (enumeration K={K}, h=1e-4); smallest increment of phi on the grid "
              f"{row['min_increment_phi']:.2e}; zero(s) {[round(z, 6) for z, _ in zs]}; argmin Psi on a grid of step 1e-3 "
              f"{row['argmin_psi_on_grid']:.6f}; range of phi [{phf.min():.4f}, {phf.max():.4f}]")
    res["potential"] = pot
    thmA = []
    T = 8_000_000
    for (atoms, probs), b, zrow in [(law2, 0.5, pot[1]), (law3, 0.5, pot[3])]:
        gdag = zrow["zeros"][0][0]
        for w0 in (-2.0, 2.0):
            r_ = pool.map(adam_task, [(w0, atoms, probs, b, b, 0.0, 0.5, 50.0, 0.75, T, sd) for sd in range(8)])
            tails = np.array([x[1] for x in r_])
            thmA.append(dict(dim=1, atoms=list(atoms), probs=list(probs), beta=b, eps=0.0, w0=w0, T=T, zero=gdag,
                             tail_mean=float(tails.mean()), tail_sd_over_seeds=float(tails.std()),
                             max_abs_dev=float(np.max(np.abs(tails - gdag)))))
            print(f"Adam 1D, beta1=beta2={b}, eps=0, law {np.round(atoms, 4).tolist()}, w0={w0}: mean over 8 seeds of the "
                  f"mean of the last tenth {tails.mean():.5f} (sd {tails.std():.1e}); zero of phi {gdag:.5f}; "
                  f"max deviation {np.max(np.abs(tails - gdag)):.1e}")
    H = np.array([[2.0, 1.0], [1.0, 3.0]])
    gd = np.array([pot[1]["zeros"][0][0], pot[3]["zeros"][0][0]])
    wpred = np.linalg.solve(H, gd)
    tails = np.array([_adam2d(np.array([1.5, -1.5]), H, np.array(law2[0]), cumul(law2[1]), np.array(law3[0]),
                              cumul(law3[1]), 0.5, 0.5, 0.0, 0.3, 50.0, 0.75, T, sd) for sd in range(4)])
    thmA.append(dict(dim=2, H=H.tolist(), beta=0.5, eps=0.0, T=T, G_dagger=gd.tolist(), W_pred=wpred.tolist(),
                     tail_mean=tails.mean(0).tolist(), max_abs_dev=float(np.max(np.abs(tails - wpred)))))
    print(f"Adam 2D, H={H.tolist()}, beta1=beta2=0.5, eps=0: predicted limit H^-1 G_dagger = {np.round(wpred, 5).tolist()}; "
          f"mean of the last tenth (4 seeds) {np.round(tails.mean(0), 5).tolist()}; max deviation "
          f"{np.max(np.abs(tails - wpred)):.1e}")
    res["theoremA_runs"] = thmA

    # ---- 3. expansion at infinity -------------------------------------------------------------------------------
    print("== 3. phi(G) = 1 - sigma^2 D/G^2 + ..., Rademacher noise (sigma = R = 1) ==")
    exp_rows = []
    for (b1, b2) in [(0.25, 0.1), (0.3, 0.1), (0.1, 0.1), (0.0, 0.1), (0.9, 0.3), (0.9, 0.6), (0.4, 0.15), (0.9, 0.99)]:
        c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
        D = 0.5 - 1.5 * (1 - b2) / (1 + b2) + c
        thr = b2 * (2 - b2) / (1 - b2 + b2 * b2)
        Gs = np.array([6.0, 12.0, 24.0, 48.0])
        ph = phi_laplace(Gs, [-1.0, 1.0], [0.5, 0.5], [b1], b2)[0]
        meas = ((1 - ph) * Gs ** 2).tolist()
        bound_ok = bool(np.all(np.abs(ph - 1 + D / Gs ** 2) <= 23.0 / Gs ** 3))
        exp_rows.append(dict(b1=b1, b2=b2, D=D, threshold_b1=thr, G=Gs.tolist(), phi=ph.tolist(), G2_times_1_minus_phi=meas,
                             within_bound_23_over_G3=bound_ok))
        print(f"b1={b1} b2={b2}: D={D:+.5f} (D<0 iff b1>{thr:.4f}; sqrt(b2)={math.sqrt(b2):.4f});"
              f" (1-phi)G^2 at G=6,12,24,48: " + " ".join(f"{x:+.5f}" for x in meas)
              + f"; phi(6)={ph[0]:.6f}; |phi-1+D/G^2| <= 23/G^3: {bound_ok}")
    res["expansion"] = exp_rows

    # ---- 4. search ----------------------------------------------------------------------------------------------
    nrand = int(os.environ.get("T1_NRAND", "280"))
    laws = make_laws(nrand)
    print(f"== 4. search: {len(laws)} laws x b2 in {B2S} x b1 in {B1S} ==")
    out = pool.map(scan_law, [(a, p, B2S) for (a, p) in laws], chunksize=2)
    table = {}
    multi = []
    worst_le = dict(dec=0.0)
    n_le = n_le_nonmono = n_bd = n_bd_nonmono = n_bd_multi = 0
    for atoms_, probs_, rows in out:
        for (b1, b2, nsc, dec, mx, mn) in rows:
            t = table.setdefault((b1, b2), dict(n=0, multi=0, nonmono=0, max_sc=0, worst_dec=0.0))
            t["n"] += 1
            t["multi"] += nsc > 1
            t["nonmono"] += dec < -TOL_DEC
            t["max_sc"] = max(t["max_sc"], nsc)
            t["worst_dec"] = min(t["worst_dec"], dec)
            if b1 <= b2:
                n_le += 1
                n_le_nonmono += dec < -TOL_DEC
                if dec < worst_le["dec"]:
                    worst_le = dict(dec=dec, b1=b1, b2=b2, atoms=atoms_, probs=probs_)
            if b1 * b1 < b2:
                n_bd += 1
                n_bd_nonmono += dec < -TOL_DEC
                n_bd_multi += nsc > 1
            if nsc > 1:
                multi.append(dict(b1=b1, b2=b2, atoms=atoms_, probs=probs_, sign_changes=nsc, phi_max=mx))
    print("cells: laws with a non-monotone mean field on the grid / with more than one sign change / laws tested")
    print("b2 \\ b1 " + "".join(f"{b1:>14}" for b1 in B1S))
    for b2 in B2S:
        line = f"{b2:<8}"
        for b1 in B1S:
            t = table.get((b1, b2))
            line += f"{'--':>14}" if t is None else f"{t['nonmono']:>6}/{t['multi']:>3}/{t['n']:<3}"
        print(line)
    print(f"b1 <= b2: {n_le_nonmono} non-monotone of {n_le} (law, b1, b2) cases; most negative increment {worst_le}")
    print(f"b1^2 < b2: {n_bd_nonmono} non-monotone, {n_bd_multi} with several sign changes, of {n_bd} cases")
    print(f"all: {len(multi)} (law, b1, b2) cases with more than one sign change")
    res["search"] = [dict(b1=k[0], b2=k[1], **{kk: (int(vv) if kk != "worst_dec" else vv) for kk, vv in v.items()})
                     for k, v in sorted(table.items())]
    res["search_summary"] = dict(n_laws=len(laws), tol_dec=TOL_DEC, b1_le_b2=dict(cases=n_le, nonmono=int(n_le_nonmono), worst=worst_le),
                                 bounded=dict(cases=n_bd, nonmono=int(n_bd_nonmono), multi=int(n_bd_multi)),
                                 multi_total=len(multi))
    res["search_multi_examples"] = multi[:80]

    # ---- 5. targeted search inside b1^2 < b2 ---------------------------------------------------------------------
    print("== 5. targeted search of three zeros with b1 = r sqrt(b2), r < 1 (three-point laws) ==")
    ndraw = int(os.environ.get("T1_NDRAW", "2500"))
    nseeds = 16  # independent of the number of worker processes, so that the output is reproducible

    def run_targeted(K, lb2s, rs, p1max, nd):
        parts = pool.map(targeted, [(100 + i, nd, K, lb2s, rs, p1max) for i in range(nseeds)], chunksize=1)
        best, stats = {}, {}
        for part, st in parts:
            for key, v in part.items():
                if key not in best or v["margin"] > best[key]["margin"]:
                    best[key] = v
            for key, (n_ev, n_hit) in st.items():
                acc = stats.setdefault(key, [0, 0])
                acc[0] += n_ev
                acc[1] += n_hit
        for key in sorted(best):
            v = best[key]
            print(f"   b2=1e{v['log10_b2']:g} r={v['r']}: best margin {v['margin']:.4f} (bump {v['bump']:+.4f}, dip "
                  f"{v['dip']:+.4f}) atoms {np.round(v['atoms'], 4).tolist()} probs {np.round(v['probs'], 4).tolist()}")
        none = [k for k in sorted({(a, b) for a in lb2s for b in rs}) if k not in best]
        cells = [dict(log10_b2=a, r=b, evaluated=stats.get((a, b), [0, 0])[0], three_zeros=stats.get((a, b), [0, 0])[1])
                 for a in lb2s for b in rs]
        n_ev = sum(c["evaluated"] for c in cells)
        print(f"   {nseeds * nd} draws, {n_ev} evaluated (the others are rejected before evaluation: p3 < 0.03 or p1 r >= 0.98)")
        print("   (log10 b2, r): draws with three zeros / draws evaluated")
        for a in lb2s:
            print("     " + "  ".join(f"({a:g}, {c['r']}): {c['three_zeros']}/{c['evaluated']}" for c in cells if c["log10_b2"] == a))
        print(f"   no three-zero case found for (log10 b2, r) in {none}")
        return best, none, dict(draws=nseeds * nd, evaluated=n_ev, cells=cells)

    best, none, counts = run_targeted(5, LB2_IN, R_IN, 0.62, ndraw)
    res["targeted"] = dict(draws=nseeds * ndraw, best=[best[k] for k in sorted(best)], none=none)
    res["targeted_counts"] = counts
    print("== 5b. the same family with b1 = r sqrt(b2), 1 < r < 2 (unbounded steps; phi_laplace; draws with p1 r >= 0.98 rejected) ==")
    ndraw_out = int(os.environ.get("T1_NDRAW_OUT", "600"))
    best_out, none_out, counts_out = run_targeted(0, LB2_OUT, R_OUT, 0.75, ndraw_out)
    res["targeted_unbounded"] = dict(draws=nseeds * ndraw_out, best=[best_out[k] for k in sorted(best_out)], none=none_out)
    res["targeted_unbounded_counts"] = counts_out

    # ---- 6. explicit examples -----------------------------------------------------------------------------------
    print("== 6. explicit examples with three zeros ==")
    ex = []
    p1, p2 = 0.51, 0.25
    p3 = 1 - p1 - p2
    ex.append(study_example("B: inside b1^2 < b2", [-1.1, -1.0, (1.1 * p1 + p2) / p3], [p1, p2, p3], 0.95e-3, 1e-6,
                            pool, K_enum=5, eps_run=1e-5))
    if best:
        v = max(best.values(), key=lambda q: q["margin"] * (1.0 if q["b2"] < 1e-3 else 30.0))
        ex.append(study_example("B2: best targeted case", v["atoms"], v["probs"], v["b1"], v["b2"], pool, K_enum=6,
                                eps_run=1e-5))
    if best_out:
        v = max(best_out.values(), key=lambda q: q["margin"] * (1.0 if q["b2"] < 0.02 else 3.0))
        ex.append(study_example("C: b1^2 > b2 (unbounded steps), best targeted case", v["atoms"], v["probs"], v["b1"],
                                v["b2"], pool, K_enum=11, eps_run=1e-4))
    seen = set()
    for mm in sorted(multi, key=lambda q: (q["b1"] ** 2 >= q["b2"], -q["b2"])):
        key = (mm["b1"], mm["b2"])
        if key in seen or len(seen) >= 2:
            continue
        seen.add(key)
        ex.append(study_example("D: from the search", mm["atoms"], mm["probs"], mm["b1"], mm["b2"], pool, K_enum=11,
                                eps_run=1e-4))
    res["examples"] = ex
    res["seconds"] = time.time() - t_start
    pool.close()
    os.makedirs("adam/results", exist_ok=True)
    with open("adam/results/t1_monotone.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote adam/results/t1_monotone.json ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
