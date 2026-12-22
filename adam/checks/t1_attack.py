"""Numerical attack on note T1 (paper/adam/notes/t1_convergence.tex), written independently of t1_monotone.py.

Own evaluators (no import of the author's functions):
  Hist.phi : exact enumeration of the r^K newest lags of a finitely supported noise; the history is summarized by
             three numbers per history (M = sum w_k xi_k, A = sum u_k xi_k, Q = sum u_k xi_k^2), so that for every G
             m = G + M (tail lags: their mean) and v = G^2 + 2 G A + Q + b2^K sigma^2 (tail: its mean);
  mc_phi   : stationary representation with K i.i.d. lags (any law), common random numbers across G;
  adam_run : Adam itself (numba), m_0 = v_0 = 0, no bias correction, convention 0/0 = 0.

Sections (run all, or name them on the command line; times on one core):
  zeros  (5 s)   zeros of Examples B, C and of the second law of Section "Several zeros", phi at the claimed zeros;
  dyn    (3 min) Adam runs of Example B (24 seeds, two starts, small and large steps, eps = 0 and 1e-5);
  over   (10 s)  Proposition "overshoot": D, the bound 23 R^3/G^3 for G >= 6R, overshoot above 1, beta2* = 0.2168;
  pot    (2 min) Proposition "potential": zeros 0.191079, 0.119527, 0.183674, 0.130812; dPsi/dG = phi; 2D limit;
  thm    (1 min) Theorems A (lattice law whose zero is minus an atom; Pareto(2.5) tail), B (eps > 0, far start,
                 dependent coordinates, non-quadratic F) and D (eps = 0, atomless laws, inside/outside (AC));
  btrend (3 min) Theorem B check against the horizon (16 seeds);
  sign   (5 s)   Theorem A at beta = 0 (sign descent) with an interval of minimizers;
  ex1e4  (20 s)  a law of the note's targeted family with three zeros at beta2 = 1e-4, beta1 = 0.99e-2;
  opt3, opt3b, opt3c (4-20 min each)  optimizer searches of three zeros for beta2 = 1e-5 ... 1e-1;
  mono, mono2 (4 min, 1 min)  searches of a non-monotone field with beta1 <= beta2 (Conjecture "monotone").
Heavy sections through the cluster helper, e.g.
  python3 adam/tools/cluster.py run -c 2 -t 20 -- python3 adam/checks/t1_attack.py opt3c
Run from the repository root:  OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/checks/t1_attack.py [sections]
Writes adam/results/t1_attack.json (merged with the sections already stored).
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize
import numba

OUT = os.path.join("adam", "results", "t1_attack.json")


# ------------------------------------------------------------------------------------------------ evaluators
class Hist:
    """Enumerated histories of the K newest lags of a finite law."""

    def __init__(self, atoms, probs, b1, b2, K):
        atoms = np.asarray(atoms, float)
        probs = np.asarray(probs, float)
        idx = np.array(list(itertools.product(range(len(atoms)), repeat=K)), dtype=np.int64).T  # (K, r^K)
        xi = atoms[idx]
        P = np.prod(probs[idx], axis=0)
        w = (1 - b1) * b1 ** np.arange(K)
        u = (1 - b2) * b2 ** np.arange(K)
        self.M = w @ xi
        self.A = u @ xi
        self.Q = u @ (xi * xi) - b2 ** K * 0.0  # first K lags; G^2 (1 - b2^K) + tail b2^K G^2 = G^2
        self.P = P
        self.s2 = float(probs @ atoms ** 2)
        self.b2K = b2 ** K
        self.mean = float(probs @ atoms)

    def phi(self, Gs, eps=0.0):
        Gs = np.atleast_1d(np.asarray(Gs, float))
        out = np.empty(len(Gs))
        for i, G in enumerate(Gs):
            m = G + self.M
            v = G * G + 2 * G * self.A + self.Q + self.b2K * self.s2
            v = np.maximum(v, 0.0)
            den = np.sqrt(v) + eps
            r = np.where(den > 0, m / np.where(den > 0, den, 1.0), 0.0)
            out[i] = float(self.P @ r)
        return out

    def psi(self, Gs):  # E sqrt(v): the potential of the case b1 = b2, eps = 0
        Gs = np.atleast_1d(np.asarray(Gs, float))
        return np.array([float(self.P @ np.sqrt(np.maximum(
            G * G + 2 * G * self.A + self.Q + self.b2K * self.s2, 0))) for G in Gs])


def summaries(sampler, b1, b2, K, n, seed, chunk=200000):
    """Per-sample (M, A, Q) of the stationary history (K lags) for an arbitrary law; common random numbers."""
    rng = np.random.default_rng(seed)
    w = (1 - b1) * b1 ** np.arange(K)
    u = (1 - b2) * b2 ** np.arange(K)
    Ms, As, Qs = [], [], []
    done = 0
    while done < n:
        k = min(chunk, n - done)
        xi = sampler(rng, (k, K))
        Ms.append(xi @ w)
        As.append(xi @ u)
        Qs.append((xi * xi) @ u)
        done += k
    return np.concatenate(Ms), np.concatenate(As), np.concatenate(Qs)


def mc_phi(G, S, eps=0.0):
    M, A, Q = S
    m = G + M
    v = np.maximum(G * G + 2 * G * A + Q, 0)
    x = m / (np.sqrt(v) + eps)
    return float(x.mean()), float(x.std() / math.sqrt(len(x)))


def sign_changes(Gs, vals):
    out = []
    for i in range(len(Gs) - 1):
        if vals[i] * vals[i + 1] < 0:
            out.append((Gs[i], Gs[i + 1], "up" if vals[i + 1] > vals[i] else "down"))
    return out


def refine_zeros(f, Gs, vals):
    zs = []
    for a, b, d in sign_changes(Gs, vals):
        zs.append((brentq(lambda g: f(g), a, b, xtol=1e-12), d))
    return zs


def bump_dip_margin(vals):
    """max over i<j of min(vals[i], -vals[j]): positive iff a positive value is followed by a negative one."""
    runmax = np.maximum.accumulate(vals)
    return float(np.max(np.minimum(runmax[:-1], -vals[1:])))


# ------------------------------------------------------------------------------------------------ Adam (numba)
@numba.njit(cache=False)
def adam_run(w0, atoms, cum, b1, b2, eps, eta0, t0, theta, T, seed, tailfrac):
    """1D Adam on F(w) = w^2/2 (G = w), finite noise law; eta_t = eta0 ((t + t0)/(1 + t0))^(-theta), t >= 1."""
    np.random.seed(seed)
    w = w0
    m = 0.0
    v = 0.0
    acc = 0.0
    n = 0
    tstart = int(T * (1.0 - tailfrac))
    for t in range(1, T + 1):
        x = np.random.random()
        j = 0
        while x > cum[j]:
            j += 1
        g = w + atoms[j]
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g * g
        den = math.sqrt(v) + eps
        step = m / den if den > 0 else 0.0
        w -= eta0 * ((t + t0) / (1.0 + t0)) ** (-theta) * step
        if t > tstart:
            acc += w
            n += 1
    return w, acc / n


@numba.njit(cache=False)
def draw(kind, par):
    """kind 0: Exp(1)-1 scaled by par; 1: par*(U^k... ) handled by kind 1 with k = par: c (U^k - 1/(k+1));
    2: centred Pareto(alpha = par) with x_m = 1."""
    if kind == 0:
        return par * (-math.log(1.0 - np.random.random()) - 1.0)
    elif kind == 1:
        return np.random.random() ** par - 1.0 / (par + 1.0)
    else:
        a = par
        return (1.0 - np.random.random()) ** (-1.0 / a) - a / (a - 1.0)


@numba.njit(cache=False)
def adam_cont(w0, kind, par, b1, b2, eps, eta0, t0, theta, T, seed, tailfrac):
    """1D Adam, F(w) = w^2/2, continuous noise law drawn by `draw`."""
    np.random.seed(seed)
    w = w0
    m = 0.0
    v = 0.0
    acc = 0.0
    n = 0
    tstart = int(T * (1.0 - tailfrac))
    for t in range(1, T + 1):
        g = w + draw(kind, par)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g * g
        den = math.sqrt(v) + eps
        step = m / den if den > 0 else 0.0
        w -= eta0 * ((t + t0) / (1.0 + t0)) ** (-theta) * step
        if t > tstart:
            acc += w
            n += 1
    return w, acc / n


@numba.njit(cache=False)
def adam_2d(W0, H, kappa, atoms, cum, b1, b2, eps, eta0, t0, theta, T, seed, tailfrac):
    """2D Adam on F(W) = W'HW/2 + kappa sum log cosh W_i (grad HW + kappa tanh W); noise (x, -x) with x from the
    finite law: perfectly dependent coordinates."""
    np.random.seed(seed)
    W = W0.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    acc = np.zeros(2)
    n = 0
    tstart = int(T * (1.0 - tailfrac))
    for t in range(1, T + 1):
        x = np.random.random()
        j = 0
        while x > cum[j]:
            j += 1
        xi0 = atoms[j]
        G0 = H[0, 0] * W[0] + H[0, 1] * W[1] + kappa * math.tanh(W[0])
        G1 = H[1, 0] * W[0] + H[1, 1] * W[1] + kappa * math.tanh(W[1])
        g0 = G0 + xi0
        g1 = G1 - xi0
        eta = eta0 * ((t + t0) / (1.0 + t0)) ** (-theta)
        m[0] = b1 * m[0] + (1 - b1) * g0
        m[1] = b1 * m[1] + (1 - b1) * g1
        v[0] = b2 * v[0] + (1 - b2) * g0 * g0
        v[1] = b2 * v[1] + (1 - b2) * g1 * g1
        for i in range(2):
            den = math.sqrt(v[i]) + eps
            if den > 0:
                W[i] -= eta * m[i] / den
        if t > tstart:
            acc += W
            n += 1
    return W, acc / n


def cumul(p):
    c = np.cumsum(np.asarray(p, float))
    c[-1] = 1.0 + 1e-12
    return c


# ------------------------------------------------------------------------------------------------ sections
def sec_zeros(res):
    print("== zeros of the examples with three zeros (own enumeration, K = 6 lags; tail weight b2^6 = 1e-36) ==")
    out = []
    a3 = (1.1 * 0.51 + 0.25) / 0.24
    cases = [
        ("B", [-1.1, -1.0, a3], [0.51, 0.25, 0.24], 0.95e-3, 1e-6, 0.0, [1.002561, 1.013344, 1.065992]),
        ("B eps=1e-5", [-1.1, -1.0, a3], [0.51, 0.25, 0.24], 0.95e-3, 1e-6, 1e-5, [1.002689, 1.013106, 1.065766]),
        ("B second law", [-1.35955, -1.0, 3.64684], [0.50547, 0.24022, 0.25431], 0.95e-3, 1e-6, 0.0,
         [1.003479, 1.020812, 1.294185]),
        ("C", [-1.35955, -1.0, 3.76624], [0.51139, 0.24022, 0.24839], 1.5e-3, 1e-6, 0.0, [1.002539, 1.014839, 1.310313]),
        ("C eps=1e-4", [-1.35955, -1.0, 3.76624], [0.51139, 0.24022, 0.24839], 1.5e-3, 1e-6, 1e-4,
         [1.003213, 1.013140, 1.308461]),
    ]
    for name, atoms, probs, b1, b2, eps, claimed in cases:
        h = Hist(atoms, probs, b1, b2, 6)
        lo, hi = -max(atoms) - 0.05, -min(atoms) + 0.05
        Gs = np.unique(np.concatenate([np.linspace(lo, hi, 4001)] +
                                      [-a + s * 1e-6 * 1.15 ** np.arange(80) for a in atoms for s in (-1, 1)]))
        vals = h.phi(Gs, eps)
        zs = refine_zeros(lambda g: h.phi([g], eps)[0], Gs, vals)
        row = dict(name=name, atoms=atoms, probs=probs, b1=b1, b2=b2, eps=eps, mean=h.mean,
                   zeros=[(round(z, 7), d) for z, d in zs], claimed=claimed)
        if name == "B":
            pts = [0.997170, 1.005393, 1.037746, 1.092317]
            row["between"] = dict(G=pts, phi=h.phi(pts).tolist(),
                                  claimed=[-0.443736, 0.005794, -0.005487, 0.059120])
            # independent MC with common random numbers at the two middle points
            rng = np.random.default_rng(7)
            n, K = 4_000_000, 4
            idx = rng.choice(3, size=(n, K), p=probs)
            xi = np.asarray(atoms)[idx]
            w = (1 - b1) * b1 ** np.arange(K)
            u = (1 - b2) * b2 ** np.arange(K)
            S = (xi @ w, xi @ u, (xi * xi) @ u)
            row["between_mc"] = [mc_phi(g, S) for g in pts[1:3]]
            print(f"  B between-zero values (enum) {np.round(row['between']['phi'], 6).tolist()}; MC (4e6) "
                  f"{[(round(a, 6), round(b, 6)) for a, b in row['between_mc']]}")
        if name == "C":
            pts = [1.005393, 1.127598]
            row["between"] = dict(G=pts, phi=h.phi(pts).tolist(), claimed=[0.011639, -0.015769])
            print(f"  C between-zero values {np.round(row['between']['phi'], 6).tolist()} (claimed 0.011639, -0.015769)")
        row["phi_at_claimed"] = h.phi(claimed, eps).tolist()
        out.append(row)
        print(f"  {name}: phi at the claimed zeros {np.round(row['phi_at_claimed'], 6).tolist()}")
        print(f"  {name}: mean {h.mean:.2e}; zeros {[(round(z, 6), d) for z, d in zs]}  claimed {claimed}")
    res["zeros"] = out


def sec_dyn(res):
    print("== Adam runs, Example B (own numba code; 24 seeds per configuration, 5e6 steps) ==")
    a3 = (1.1 * 0.51 + 0.25) / 0.24
    atoms = np.array([-1.1, -1.0, a3])
    cum = cumul([0.51, 0.25, 0.24])
    b1, b2 = 0.95e-3, 1e-6
    zeros_up = np.array([1.002561, 1.065992])
    out = []
    T = 5_000_000
    for sched, (eta0, t0) in {"small": (6.25e-6, 1e6), "large": (2.24 * 51 ** -0.75, 50.0)}.items():
        for eps in (0.0, 1e-5):
            for w0 in (-0.117, 2.186):
                tails = np.array([adam_run(w0, atoms, cum, b1, b2, eps, eta0, t0, 0.75, T, 1000 + s, 0.1)[1]
                                  for s in range(24)])
                cls = np.argmin(np.abs(tails[:, None] - zeros_up[None, :]), axis=1)
                counts = [int((cls == 0).sum()), int((cls == 1).sum())]
                dist = float(np.max(np.abs(tails - zeros_up[cls])))
                out.append(dict(schedule=sched, eps=eps, w0=w0, counts_first_third=counts, max_dist=dist,
                                tail_min=float(tails.min()), tail_max=float(tails.max())))
                print(f"  {sched:5s} eps={eps:g} w0={w0}: first/third zero {counts}, largest distance {dist:.2e}, "
                      f"tail means in [{tails.min():.5f}, {tails.max():.5f}]")
    res["dyn"] = out


def sec_over(res):
    print("== Proposition overshoot: D, bound 23 R^3/G^3 (G >= 6R), overshoot above 1 ==")
    laws = {"rademacher": ([-1.0, 1.0], [0.5, 0.5]), "skew2": ([-0.25, 0.75], [0.75, 0.25]),
            "skew3": ([-7 / 23, -1 / 69, 1.0], [0.65, 0.15, 0.2])}
    pairs = [(0.25, 0.1), (0.3, 0.1), (0.1, 0.02), (0.2, 0.05), (0.05, 0.1), (0.1, 0.1), (0.0, 0.3), (0.5, 0.3),
             (0.9, 0.5), (0.6, 0.3), (0.45, 0.2168), (0.47, 0.22)]
    out = []
    worst_ratio = 0.0
    for (b1, b2) in pairs:
        c = (1 - b1) * (1 - b2) / (1 - b1 * b2)
        D = 0.5 + c - 1.5 * (1 - b2) / (1 + b2)
        for lname, (atoms, probs) in laws.items():
            R = max(abs(a) for a in atoms)
            bm = max(b1, b2)
            K = max(4, int(math.ceil(7 / math.log10(1 / bm)))) if bm > 0 else 1  # tail error ~ bm^(2K) < 1e-14
            if len(atoms) ** K > 2 ** 20:
                continue
            h = Hist(atoms, probs, b1, b2, K)
            s2 = h.s2
            Gs = R * np.array([6, 8, 12, 24, 48, 96, 192])
            ph = h.phi(Gs)
            fit = Gs ** 2 * (1 - ph) / s2
            err = np.abs(ph - 1 + s2 * D / Gs ** 2)
            ratio = float(np.max(err / (23 * R ** 3 / Gs ** 3)))
            worst_ratio = max(worst_ratio, ratio)
            phm = h.phi(-Gs)
            errm = np.abs(phm + 1 - s2 * D / Gs ** 2)  # phi(-G) = -1 + sigma^2 D/G^2 + O(G^-3)
            ratio_m = float(np.max(errm / (23 * R ** 3 / Gs ** 3)))
            worst_ratio = max(worst_ratio, ratio_m)
            out.append(dict(b1=b1, b2=b2, law=lname, K=K, D=D, G=Gs.tolist(), phi=ph.tolist(),
                            G2_1mphi_over_s2=fit.tolist(), max_err_over_bound=ratio, max_err_over_bound_neg=ratio_m,
                            phi_above_1=bool(np.any(ph > 1))))
        rows_here = [r for r in out if r['b1'] == b1 and r['b2'] == b2]
        print(f"  b1={b1} b2={b2}: D = {D:+.6f}; G^2(1-phi)/sigma^2 at G=192R: " +
              ", ".join(f"{r['law']} (K={r['K']}) {r['G2_1mphi_over_s2'][-1]:+.6f}" for r in rows_here) +
              f"; err/bound {[round(max(r['max_err_over_bound'], r['max_err_over_bound_neg']), 4) for r in rows_here]}"
              f"; phi>1 somewhere: {[r['phi_above_1'] for r in rows_here]}")
    print(f"  largest |phi - 1 + s2 D/G^2| / (23 R^3/G^3) over all cases and G in 6R..192R: {worst_ratio:.4f}")
    # threshold: root of s^3 + 2 s^2 + s - 1
    s = brentq(lambda s: s ** 3 + 2 * s * s + s - 1, 0, 1)
    tau = lambda b2: b2 * (2 - b2) / (1 - b2 + b2 * b2)
    # D >= b2/(1+b2) for b1 <= b2 on a grid
    mind = min((0.5 + (1 - b1) * (1 - b2) / (1 - b1 * b2) - 1.5 * (1 - b2) / (1 + b2)) - b2 / (1 + b2)
               for b2 in np.linspace(0, 0.999, 400) for b1 in np.linspace(0, b2, 50))
    print(f"  s* = {s:.6f}, beta2* = {s * s:.6f}; tau(0.1) = {tau(0.1):.4f} < sqrt(0.1) = {math.sqrt(0.1):.4f}; "
          f"tau(b2*) - sqrt(b2*) = {tau(s * s) - s:.2e}; min over grid of D - b2/(1+b2) for b1 <= b2: {mind:.2e}")
    res["over"] = dict(rows=out, worst_err_over_bound=worst_ratio, s_star=s, beta2_star=s * s, min_D_minus=mind)
    # how large must G be for the overshoot to be visible (first G with phi > 1) and the true maximum
    for (b1, b2) in [(0.25, 0.1), (0.3, 0.1), (0.2, 0.05)]:
        h = Hist([-1.0, 1.0], [0.5, 0.5], b1, b2, 14)
        Gs = np.linspace(0.0, 20, 2001)
        ph = h.phi(Gs)
        i = np.argmax(ph)
        print(f"  Rademacher b1={b1} b2={b2}: max phi = {ph[i]:.6f} at G = {Gs[i]:.2f}; phi>1 first at "
              f"G = {Gs[np.argmax(ph > 1)]:.2f}")


def sec_pot(res):
    print("== Proposition potential: zeros = argmin E sqrt(v), dPsi/dG = phi (own enumeration) ==")
    laws = {"two-point": ([-0.25, 0.75], [0.75, 0.25], 20), "three-point": ([-7 / 23, -1 / 69, 1.0], [0.65, 0.15, 0.2], 12)}
    claimed = {("two-point", 0.3): 0.191079, ("two-point", 0.5): 0.119527, ("three-point", 0.3): 0.183674,
               ("three-point", 0.5): 0.130812}
    out = []
    zs = {}
    for lname, (atoms, probs, K) in laws.items():
        for beta in (0.3, 0.5):
            h = Hist(atoms, probs, beta, beta, K)
            z = brentq(lambda g: h.phi([g])[0], -0.9, 0.9, xtol=1e-12)
            Gs = np.linspace(z - 0.05, z + 0.05, 201)
            ps = h.psi(Gs)
            gmin = Gs[np.argmin(ps)]
            hh = 1e-5
            dpsi = (h.psi(Gs + hh) - h.psi(Gs - hh)) / (2 * hh)
            dmax = float(np.max(np.abs(dpsi - h.phi(Gs))))
            inc = np.diff(h.phi(np.linspace(-1.2, 1.2, 481)))
            zs[(lname, beta)] = z
            out.append(dict(law=lname, beta=beta, K=K, zero=z, claimed=claimed[(lname, beta)], argmin_psi_grid=gmin,
                            max_dpsi_minus_phi=dmax, min_increment=float(inc.min())))
            print(f"  {lname} beta={beta} K={K}: zero {z:.6f} (claimed {claimed[(lname, beta)]}), argmin Psi on grid "
                  f"{gmin:.4f}, max|dPsi - phi| = {dmax:.1e}, min increment of phi {inc.min():.2e}")
    Hm = np.array([[2.0, 1.0], [1.0, 3.0]])
    G = np.array([zs[("two-point", 0.5)], zs[("three-point", 0.5)]])
    W = np.linalg.solve(Hm, G)
    print(f"  2D predicted limit H^-1 G* = {np.round(W, 5).tolist()} (claimed [0.04555, 0.02842])")
    res["pot"] = dict(rows=out, W2d=W.tolist())


def sec_thm(res):
    print("== dynamic checks of Theorems A, B, D (own numba Adam; 8 seeds; mean of the last tenth) ==")
    out = {}
    # ---- Theorem A, eps = 0, lattice law whose zero is minus an atom (symmetric: zero = 0 = -atom 0)
    for beta in (0.1, 0.5):
        for p0 in (0.5, 0.9):
            atoms = np.array([-1.0, 0.0, 1.0])
            cum = cumul([(1 - p0) / 2, p0, (1 - p0) / 2])
            rows = []
            for T in (10 ** 5, 10 ** 6, 10 ** 7):
                fin = np.array([adam_run(1.5, atoms, cum, beta, beta, 0.0, 0.5, 50.0, 0.75, T, 2000 + s, 0.1)
                                for s in range(8)])
                rows.append(dict(T=T, mean_abs_final=float(np.mean(np.abs(fin[:, 0]))),
                                 mean_abs_tail=float(np.mean(np.abs(fin[:, 1])))))
            Ts = np.array([r["T"] for r in rows], float)
            ys = np.array([r["mean_abs_final"] for r in rows])
            slope = float(np.polyfit(np.log(Ts), np.log(ys), 1)[0])
            out[f"A_sym_beta{beta}_p0{p0}"] = dict(rows=rows, slope_logabs_vs_logT=slope)
            print(f"  Thm A, eps=0, beta={beta}, xi in {{-1,0,1}} with P(0)={p0} (zero = 0 = -atom): mean |w_T| over 8 seeds "
                  f"{['%.2e' % r['mean_abs_final'] for r in rows]} at T = 1e5,1e6,1e7; slope {slope:.2f}")
    # ---- Theorem A with a heavy-tailed law (finite variance, infinite third moment): centred Pareto(2.5)
    beta = 0.9
    a = 2.5
    samp = lambda rng, shape: (1 - rng.random(shape)) ** (-1 / a) - a / (a - 1)
    S = summaries(samp, beta, beta, 220, 4_000_000, 11)
    f = lambda g: mc_phi(g, S)[0]
    z = brentq(f, -1.0, 1.0, xtol=1e-7)
    se = mc_phi(z, S)[1]
    slope_phi = (f(z + 0.01) - f(z - 0.01)) / 0.02
    fin = np.array([adam_cont(3.0, 2, a, beta, beta, 0.0, 0.3, 50.0, 0.75, 10 ** 7, 3000 + s, 0.1) for s in range(8)])
    out["A_pareto2.5_beta0.9"] = dict(zero_mc=z, zero_se=se / slope_phi, tail_mean=float(fin[:, 1].mean()),
                                      tail_sd=float(fin[:, 1].std()), tails=fin[:, 1].tolist())
    print(f"  Thm A, eps=0, beta1=beta2=0.9, centred Pareto(2.5): zero (MC, 4e6 histories, 220 lags) {z:.5f} "
          f"+- {se / slope_phi:.5f}; Adam tail mean {fin[:, 1].mean():.5f} (sd over 8 seeds {fin[:, 1].std():.5f})")
    # ---- Theorem B: eps > 0, b1^2 < b2, two-point skewed law, far start, 2D dependent coordinates, non-quadratic F
    b1, b2, eps = 0.5, 0.6, 0.05
    atoms = np.array([-0.25, 0.75])
    probs = [0.75, 0.25]
    h = Hist(atoms, probs, b1, b2, 18)
    Gg = np.linspace(-2, 2, 801)
    ph = h.phi(Gg, eps)
    sc = bool(np.all(np.diff(ph) > 0))
    z1 = brentq(lambda g: h.phi([g], eps)[0], -0.9, 0.9, xtol=1e-12)
    hm = Hist(-atoms, probs, b1, b2, 18)
    z2 = brentq(lambda g: hm.phi([g], eps)[0], -0.9, 0.9, xtol=1e-12)
    Hm = np.array([[2.0, 1.0], [1.0, 3.0]])
    kap = 0.5
    W = np.zeros(2)
    for _ in range(100):  # Newton for H W + kap tanh W = (z1, z2)
        Fv = Hm @ W + kap * np.tanh(W) - np.array([z1, z2])
        J = Hm + kap * np.diag(1 / np.cosh(W) ** 2)
        W = W - np.linalg.solve(J, Fv)
    fins = np.array([adam_2d(np.array([30.0, -40.0]), Hm, kap, atoms, cumul(probs), b1, b2, eps, 0.5, 50.0, 0.75,
                             10 ** 7, 4000 + s, 0.1)[1] for s in range(8)])
    out["B_2d"] = dict(b1=b1, b2=b2, eps=eps, zeros=[z1, z2], monotone_on_grid=sc, W_pred=W.tolist(),
                       tail_mean=fins.mean(0).tolist(), tail_sd=fins.std(0).tolist(), W_minimizer=[0.0, 0.0])
    print(f"  Thm B, eps={eps}, (b1,b2)=({b1},{b2}), noise (x,-x), x in {{-0.25,0.75}}: zeros {z1:.6f}, {z2:.6f} "
          f"(phi increasing on grid: {sc}); predicted W* {np.round(W, 5).tolist()}, Adam from (30,-40), 1e7 steps: "
          f"{np.round(fins.mean(0), 5).tolist()} (sd {np.round(fins.std(0), 5).tolist()})")
    # ---- Theorem D: eps = 0, b1^2 < b2, atomless laws; inside (AC): Exp(1)-1 (gamma = 1), U^2 - 1/3 (gamma = 1/2,
    # needs theta > 2/3); outside: U^5 - 1/6 (gamma = 1/5 < 1/theta - 1 for theta = 0.75)
    b1, b2 = 0.5, 0.6
    for kind, par, name, gam in [(0, 1.0, "Exp(1)-1", 1.0), (1, 2.0, "U^2-1/3", 0.5), (1, 5.0, "U^5-1/6", 0.2)]:
        if kind == 0:
            samp = lambda rng, shape: rng.exponential(1.0, shape) - 1.0
        else:
            samp = (lambda k: (lambda rng, shape: rng.random(shape) ** k - 1 / (k + 1)))(par)
        S = summaries(samp, b1, b2, 60, 4_000_000, 13)
        f = lambda g: mc_phi(g, S)[0]
        Gg = np.linspace(-1.5, 1.5, 61)
        vals = np.array([f(g) for g in Gg])
        z = brentq(f, -1.0, 1.0, xtol=1e-8)
        sl = (f(z + 0.01) - f(z - 0.01)) / 0.02
        se = mc_phi(z, S)[1] / sl
        fin = np.array([adam_cont(2.0, kind, par, b1, b2, 0.0, 0.3, 50.0, 0.75, 10 ** 7, 5000 + s, 0.1)
                        for s in range(8)])
        out[f"D_{name}"] = dict(gamma=gam, inside_AC_theta075=gam > 1 / 0.75 - 1, zero_mc=z, zero_se=se,
                                increasing_on_grid=bool(np.all(np.diff(vals) > 0)),
                                tail_mean=float(fin[:, 1].mean()), tail_sd=float(fin[:, 1].std()))
        print(f"  Thm D, eps=0, (0.5,0.6), {name} (gamma={gam}, inside (AC) with theta=0.75: {gam > 1/3}): zero (MC 4e6) "
              f"{z:.5f} +- {se:.5f}, phi increasing on grid {bool(np.all(np.diff(vals) > 0))}; Adam tail mean "
              f"{fin[:, 1].mean():.5f} (sd {fin[:, 1].std():.5f}, 8 seeds, 1e7 steps)")
    res["thm"] = out


def three_point(x):
    """x = (log delta, p1, p2): atoms -(1+delta), -1, a3 (mean zero)."""
    d = math.exp(x[0])
    p1, p2 = x[1], x[2]
    p3 = 1 - p1 - p2
    if p1 <= 0 or p2 <= 0 or p3 <= 0.005:
        return None
    a3 = ((1 + d) * p1 + p2) / p3
    return [-(1 + d), -1.0, a3], [p1, p2, p3]


def margin_of(atoms, probs, b1, b2, K, eps=0.0, n=600):
    h = Hist(atoms, probs, b1, b2, K)
    lo, hi = -max(atoms), -min(atoms)
    Gs = np.unique(np.concatenate([np.linspace(lo, hi, n)] +
                                  [-a + s * np.geomspace(1e-7, 0.2, 120) for a in atoms for s in (-1, 1)]))
    Gs = Gs[(Gs >= lo - 0.01) & (Gs <= hi + 0.01)]
    vals = h.phi(Gs, eps)
    return bump_dip_margin(vals), Gs, vals


def four_point(x):
    """x = (log delta, log a3, p1, p2, p3): atoms -(1+delta), -1, a3, a4 (a4 from mean zero, a4 > a3)."""
    d, a3 = math.exp(x[0]), math.exp(x[1])
    p1, p2, p3 = x[2], x[3], x[4]
    p4 = 1 - p1 - p2 - p3
    if min(p1, p2, p3) <= 0 or p4 <= 0.005:
        return None
    a4 = ((1 + d) * p1 + p2 - a3 * p3) / p4
    if a4 <= a3:
        return None
    return [-(1 + d), -1.0, a3, a4], [p1, p2, p3, p4]


def sec_opt3b(res):
    print("== optimizer search of three zeros, r = b1/sqrt(b2) up to 0.9999, three- and four-point laws ==", flush=True)
    out = []
    rng = np.random.default_rng(6)
    for b2 in (1e-4, 3e-4, 1e-3, 1e-2):
        K = min(7, max(3, int(math.ceil(12 / math.log10(1 / b2)))))
        for fam in ("three", "four"):
            best = (-1.0, None)
            for start in range(10):
                if fam == "three":
                    x0 = np.array([math.log(rng.uniform(0.02, 1.0)), rng.uniform(0.5, 0.6), rng.uniform(0.1, 0.4),
                                   rng.uniform(0.9, 0.999)])
                else:
                    x0 = np.array([math.log(rng.uniform(0.02, 1.0)), math.log(rng.uniform(0.05, 2.0)),
                                   rng.uniform(0.5, 0.6), rng.uniform(0.1, 0.3), rng.uniform(0.02, 0.15),
                                   rng.uniform(0.9, 0.999)])

                def obj(x):
                    law = three_point(x[:3]) if fam == "three" else four_point(x[:5])
                    if law is None or not (0.0 <= x[-1] < 0.9999):
                        return 1.0
                    return -margin_of(law[0], law[1], x[-1] * math.sqrt(b2), b2, K, n=300)[0]

                r = minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-6, fatol=1e-8))
                if -r.fun > best[0]:
                    best = (-r.fun, r.x.copy())
            x = best[1]
            law = three_point(x[:3]) if fam == "three" else four_point(x[:5])
            b1 = x[-1] * math.sqrt(b2)
            mg, Gs, vals = margin_of(law[0], law[1], b1, b2, K + 1, n=3000)
            h = Hist(law[0], law[1], b1, b2, K + 1)
            zs = refine_zeros(lambda g: h.phi([g])[0], Gs, vals) if mg > 0 else []
            out.append(dict(b2=b2, family=fam, K=K + 1, b1=b1, r=x[-1], atoms=law[0], probs=law[1], margin=mg,
                            zeros=[(z, d) for z, d in zs]))
            print(f"  b2={b2:g} {fam}: best margin {mg:+.2e} (b1={b1:.3e}, r={x[-1]:.4f}, atoms "
                  f"{np.round(law[0], 5).tolist()}, probs {np.round(law[1], 5).tolist()}); zeros "
                  f"{[(round(z, 6), d) for z, d in zs]}", flush=True)
    res["opt3b"] = out


def sec_sign(res):
    print("== Theorem A at beta = 0, eps = 0 (sign descent), xi = +-1: the minimizers form [-1, 1] ==", flush=True)
    atoms = np.array([-1.0, 1.0])
    cum = cumul([0.5, 0.5])
    rows = []
    for s in range(16):
        w1 = adam_run(0.3, atoms, cum, 0.0, 0.0, 0.0, 0.5, 50.0, 0.75, 10 ** 6, 6000 + s, 0.01)[0]
        w2 = adam_run(0.3, atoms, cum, 0.0, 0.0, 0.0, 0.5, 50.0, 0.75, 10 ** 7, 6000 + s, 0.01)[0]
        rows.append((w1, w2))
    rows = np.array(rows)
    print(f"  16 seeds, start 0.3, eta_t = 0.5 ((t+50)/51)^(-3/4): w at 1e6 and 1e7 steps: spread over seeds "
          f"{rows[:, 1].std():.3f}, max |w(1e7) - w(1e6)| = {np.max(np.abs(rows[:, 1] - rows[:, 0])):.4f}, "
          f"range [{rows[:, 1].min():.3f}, {rows[:, 1].max():.3f}]", flush=True)
    res["sign"] = dict(w_1e6=rows[:, 0].tolist(), w_1e7=rows[:, 1].tolist())


def sec_opt3c(res):
    print("== three zeros at fixed r = b1/sqrt(b2): optimize the three-point law (12 starts) ==", flush=True)
    out = []
    rng = np.random.default_rng(8)
    for b2 in (1e-4, 1e-3, 1e-2, 1e-1):
        K = min(6, max(3, int(math.ceil(12 / math.log10(1 / b2)))))
        for r_ in (0.9, 0.99, 0.999, 0.9999):
            best = (-1.0, None)
            for start in range(12):
                x0 = np.array([math.log(rng.uniform(0.05, 1.0)), rng.uniform(0.5, 0.58), rng.uniform(0.1, 0.4)])

                def obj(x):
                    law = three_point(x)
                    if law is None:
                        return 1.0
                    return -margin_of(law[0], law[1], r_ * math.sqrt(b2), b2, K, n=300)[0]

                rr = minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-6, fatol=1e-8))
                if -rr.fun > best[0]:
                    best = (-rr.fun, rr.x.copy())
            law = three_point(best[1])
            b1 = r_ * math.sqrt(b2)
            mg, Gs, vals = margin_of(law[0], law[1], b1, b2, K + 1, n=3000)
            h = Hist(law[0], law[1], b1, b2, K + 1)
            zs = refine_zeros(lambda g: h.phi([g])[0], Gs, vals) if mg > 0 else []
            out.append(dict(b2=b2, r=r_, b1=b1, K=K + 1, atoms=law[0], probs=law[1], margin=mg, zeros=zs))
            print(f"  b2={b2:g} r={r_}: best margin {mg:+.2e}; atoms {np.round(law[0], 5).tolist()}, probs "
                  f"{np.round(law[1], 5).tolist()}; zeros {[(round(z, 6), d) for z, d in zs]}", flush=True)
    res["opt3c"] = out


def sec_btrend(res):
    print("== Theorem B (2D, eps = 0.05, far start): deviation of the tail mean from W* against the horizon ==", flush=True)
    b1, b2, eps = 0.5, 0.6, 0.05
    atoms = np.array([-0.25, 0.75])
    probs = [0.75, 0.25]
    h = Hist(atoms, probs, b1, b2, 20)
    z1 = brentq(lambda g: h.phi([g], eps)[0], -0.9, 0.9, xtol=1e-13)
    hm = Hist(-atoms, probs, b1, b2, 20)
    z2 = brentq(lambda g: hm.phi([g], eps)[0], -0.9, 0.9, xtol=1e-13)
    Hm = np.array([[2.0, 1.0], [1.0, 3.0]])
    kap = 0.5
    W = np.zeros(2)
    for _ in range(100):
        W = W - np.linalg.solve(Hm + kap * np.diag(1 / np.cosh(W) ** 2), Hm @ W + kap * np.tanh(W) - np.array([z1, z2]))
    rows = []
    for T in (10 ** 6, 3 * 10 ** 6, 10 ** 7, 3 * 10 ** 7):
        fins = np.array([adam_2d(np.array([30.0, -40.0]), Hm, kap, atoms, cumul(probs), b1, b2, eps, 0.5, 50.0, 0.75,
                                 T, 7000 + s, 0.1)[1] for s in range(16)])
        dev = fins.mean(0) - W
        se = fins.std(0) / math.sqrt(16)
        rows.append(dict(T=T, dev=dev.tolist(), se=se.tolist()))
        print(f"  T={T:.0e}: tail mean - W* = {np.round(dev, 6).tolist()} (standard error {np.round(se, 6).tolist()}, "
              f"16 seeds)", flush=True)
    Ts = np.array([r_["T"] for r_ in rows], float)
    d0 = np.array([abs(r_["dev"][0]) for r_ in rows])
    print(f"  fitted exponent of |dev_1| in T: {np.polyfit(np.log(Ts), np.log(d0), 1)[0]:.2f}", flush=True)
    res["btrend"] = dict(W_pred=W.tolist(), zeros=[z1, z2], rows=rows)


def sec_mono2(res):
    print("== light search of a non-monotone field with b1 <= b2 (eps = 0; 24 laws with 2-4 atoms) ==", flush=True)
    rng = np.random.default_rng(23)
    laws = []
    for i in range(24):
        r = int(rng.integers(2, 5))
        x = np.sort(rng.normal(size=r) * np.exp(rng.normal(size=r)))
        p = rng.dirichlet(0.4 * np.ones(r))
        p = np.maximum(p, 2e-3)
        p /= p.sum()
        x = x - p @ x
        x = x / np.max(np.abs(x))
        laws.append((x.tolist(), p.tolist()))
    out = []
    for b2, K in ((1e-3, 3), (1e-2, 4), (0.1, 7)):
        worst = (1.0, None)
        n = 0
        for frac in (0.0, 0.5, 0.9, 0.99):
            b1 = frac * b2
            for (x, p) in laws:
                h = Hist(x, p, b1, b2, K)
                lo, hi = -max(x) - 0.05, -min(x) + 0.05
                Gs = np.unique(np.concatenate([np.linspace(lo, hi, 300)] +
                                              [-a + s_ * np.geomspace(1e-3, 0.1, 15) for a in x for s_ in (-1, 1)]))
                inc = float(np.min(np.diff(h.phi(Gs))))
                n += 1
                if inc < worst[0]:
                    worst = (inc, dict(b1=b1, atoms=x, probs=p))
        out.append(dict(b2=b2, K=K, cases=n, min_increment=worst[0], case=worst[1]))
        print(f"  b2={b2:g} (K={K}): {n} cases, smallest increment of phi on the grid {worst[0]:+.2e}", flush=True)
    res["mono2"] = out


def sec_ex1e4(res):
    print("== three zeros at beta2 = 1e-4, beta1 = 0.99e-2 (r = 0.99), a law of the note's targeted family ==", flush=True)
    b2, b1 = 1e-4, 0.99e-2
    d, p1, p2 = 0.98887, 0.5091, 0.19409
    p3 = 1 - p1 - p2
    atoms = [-(1 + d), -1.0, ((1 + d) * p1 + p2) / p3]
    probs = [p1, p2, p3]
    row = dict(b1=b1, b2=b2, atoms=atoms, probs=probs, p1_times_r=p1 * 0.99)
    Gf = np.linspace(1.0, 2.0, 20001)
    for K in (3, 5):
        h = Hist(atoms, probs, b1, b2, K)
        for eps in ((0.0, 1e-5, 1e-4, 1e-3) if K == 5 else (0.0,)):
            v = h.phi(Gf, eps)
            zs = refine_zeros(lambda g: h.phi([g], eps)[0], Gf, v)
            row[f"K{K}_eps{eps:g}"] = dict(margin=bump_dip_margin(v), zeros=zs)
            print(f"  K={K} eps={eps:g}: margin {bump_dip_margin(v):+.3e}, zeros {[(round(z, 6), dd) for z, dd in zs]}",
                  flush=True)
    h = Hist(atoms, probs, b1, b2, 5)
    Gn = np.linspace(1.0, 1.0 + d, 242)[1:-1]
    row["note_criterion_240pts_margin"] = bump_dip_margin(h.phi(Gn))
    zs = row["K5_eps0"]["zeros"]
    mid = [(zs[0][0] + zs[1][0]) / 2, (zs[1][0] + zs[2][0]) / 2]
    row["mid"] = mid
    row["mid_enum"] = h.phi(mid).tolist()
    # Monte Carlo with exact stationary histories (3 lags; tail weight b2^3 = 1e-12), common random numbers
    rng = np.random.default_rng(29)
    w = (1 - b1) * b1 ** np.arange(3)
    u = (1 - b2) * b2 ** np.arange(3)
    acc = [[], []]
    for _ in range(8):
        xi = np.asarray(atoms)[rng.choice(3, size=(5_000_000, 3), p=probs)]
        M, A, Q = xi @ w, xi @ u, (xi * xi) @ u
        for j, G in enumerate(mid):
            acc[j].append((G + M) / np.sqrt(G * G + 2 * G * A + Q))
    mc = [(float(np.mean(np.concatenate(a))), float(np.std(np.concatenate(a)) / math.sqrt(4e7))) for a in acc]
    row["mid_mc_4e7"] = mc
    print(f"  240-point criterion of the note: margin {row['note_criterion_240pts_margin']:+.3e}; phi at "
          f"{np.round(mid, 6).tolist()}: enumeration {np.round(row['mid_enum'], 7).tolist()}, Monte Carlo (4e7) "
          f"{[(round(a, 6), round(b, 6)) for a, b in mc]}", flush=True)
    res["ex1e4"] = row


def sec_table(res):
    print("== search table of the note, recomputed cell by cell with the own evaluator on the note's laws and grid ==",
          flush=True)
    sys.path.insert(0, os.path.join("adam", "checks"))
    import t1_monotone as T1  # used ONLY for the definition of the test set (laws, centring, grid), not to evaluate
    laws = T1.make_laws(280)
    claimed = {(0.1, 0.02): 54, (0.2, 0.05): 49, (0.3, 0.1): 22, (0.1, 0.05): 0, (0.2, 0.1): 0, (0.0, 0.1): 0,
               (0.1, 0.1): 0}
    out = []
    for (b1, b2), cl in claimed.items():
        K = {0.02: 6, 0.05: 7, 0.1: 8}[b2]
        n = nonmono = multi = 0
        worst = 0.0
        for (a, p) in laws:
            a, p = T1.center(a, p)
            Gs = T1.g_grid(a)
            vals = Hist(a, p, b1, b2, K).phi(Gs)
            dec = float(np.min(np.diff(vals)))
            n += 1
            nonmono += dec < -1e-6
            multi += len(sign_changes(Gs, vals)) > 1
            worst = min(worst, dec)
        out.append(dict(b1=b1, b2=b2, K=K, laws=n, nonmono=nonmono, claimed_nonmono=cl, multi=multi,
                        largest_decrease=-worst))
        print(f"  (b1,b2)=({b1},{b2}): {nonmono} of {n} non-monotone (claimed {cl}), {multi} with several sign changes, "
              f"largest decrease {-worst:.4f}", flush=True)
    res["table"] = out


def sec_opt3(res):
    print("== optimizer search of three zeros inside b1^2 < b2 (three-point family of the note, then four atoms) ==")
    out = []
    rng = np.random.default_rng(5)
    for b2 in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        K = min(6, max(3, int(math.ceil(12 / math.log10(1 / b2)))))
        best = (-1.0, None)
        for start in range(12):
            r0 = rng.uniform(0.7, 0.99)
            x0 = np.array([math.log(rng.uniform(0.02, 1.0)), rng.uniform(0.5, 0.6), rng.uniform(0.1, 0.4), r0])

            def obj(x):
                law = three_point(x[:3])
                if law is None or not (0.0 <= x[3] < 0.995):
                    return 1.0
                b1 = x[3] * math.sqrt(b2)
                return -margin_of(law[0], law[1], b1, b2, K, n=300)[0]

            r = minimize(obj, x0, method="Nelder-Mead", options=dict(maxiter=250, xatol=1e-5, fatol=1e-7))
            if -r.fun > best[0]:
                best = (-r.fun, r.x.copy())
        law = three_point(best[1][:3])
        b1 = best[1][3] * math.sqrt(b2)
        mg, Gs, vals = margin_of(law[0], law[1], b1, b2, K + 1, n=2000)
        h = Hist(law[0], law[1], b1, b2, K + 1)
        zs = refine_zeros(lambda g: h.phi([g])[0], Gs, vals) if mg > 0 else []
        out.append(dict(b2=b2, K=K + 1, b1=b1, r=best[1][3], atoms=law[0], probs=law[1], margin=mg,
                        zeros=[(z, d) for z, d in zs]))
        print(f"  b2={b2:g}: best margin {mg:+.2e} (b1={b1:.3e}, r={best[1][3]:.3f}, atoms "
              f"{np.round(law[0], 5).tolist()}, probs {np.round(law[1], 5).tolist()}); zeros "
              f"{[(round(z, 6), d) for z, d in zs]}")
    res["opt3"] = out


def sec_mono(res):
    print("== search of a non-monotone field with b1 <= b2 (eps = 0; own enumeration) ==")
    rng = np.random.default_rng(17)
    laws = []
    for i in range(48):
        r = rng.integers(2, 5)
        x = np.sort(rng.normal(size=r) * np.exp(rng.normal(size=r)))
        p = rng.dirichlet(0.4 * np.ones(r))
        p = np.maximum(p, 2e-3)
        p /= p.sum()
        x = x - p @ x
        x = x / np.max(np.abs(x))
        laws.append((x.tolist(), p.tolist()))
    worst = (0.0, None)
    n_cases = 0
    for b2 in (1e-3, 1e-2, 0.05, 0.1, 0.2):
        K = max(3, int(math.ceil(13 / math.log10(1 / b2))))
        K = min(K, 9)
        for frac in (0.0, 0.5, 0.9, 0.99):
            b1 = frac * b2
            for (x, p) in laws:
                if len(x) ** K > 300000:
                    continue
                h = Hist(x, p, b1, b2, K)
                lo, hi = -max(x) - 0.05, -min(x) + 0.05
                Gs = np.unique(np.concatenate([np.linspace(lo, hi, 300)] +
                                              [-a + s * np.geomspace(1e-5, 0.1, 25) for a in x for s in (-1, 1)]))
                vals = h.phi(Gs)
                dec = float(np.min(np.diff(vals)))
                n_cases += 1
                if dec < worst[0]:
                    worst = (dec, dict(b1=b1, b2=b2, atoms=x, probs=p))
    print(f"  {n_cases} cases; most negative increment {worst[0]:.2e} {worst[1] if worst[1] else ''}")
    res["mono"] = dict(cases=n_cases, worst_increment=worst[0], worst_case=worst[1])


SECTIONS = dict(table=sec_table, zeros=sec_zeros, ex1e4=sec_ex1e4, sign=sec_sign, btrend=sec_btrend, mono2=sec_mono2, opt3c=sec_opt3c, opt3b=sec_opt3b, dyn=sec_dyn, over=sec_over, pot=sec_pot, thm=sec_thm, opt3=sec_opt3, mono=sec_mono)

if __name__ == "__main__":
    names = sys.argv[1:] or list(SECTIONS)
    for nm in names:
        t = time.time()
        part = {}
        SECTIONS[nm](part)
        print(f"  [{nm}: {time.time() - t:.0f} s]")
        res = {}
        if os.path.exists(OUT):  # merge with what other runs stored meanwhile
            with open(OUT) as fh:
                res = json.load(fh)
        res.update(part)
        with open(OUT, "w") as fh:
            json.dump(res, fh, indent=0, default=float)
