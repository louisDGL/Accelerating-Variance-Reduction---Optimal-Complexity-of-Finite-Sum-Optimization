"""Prototype of the streaming design of the Adam study (agent design-stream, 2026-12-22).

Question: a streaming rule (no table) for skewed gradient noise and rare events, where Adam settles at a biased point
(note T2) and collapses the probability of rare classes (notes N1, T5).  Candidates, all coordinatewise:
  * adoptef   ADOPT order (each gradient divided by a second moment that excludes it) + ERROR-FEEDBACK clipping of the
              normalized gradient (the clipped excess is carried to the next steps instead of being dropped);
  * rich      Adam with a Richardson extrapolation in beta2 (two second-moment buffers, first-order bias cancelled);
  * skew      Adam fed g + c k3/(2 s2), k3 and s2 running estimates of the third and second central moments
              (the first-order law of note T2 turned into an online offset);
against the baselines of the brief: SGD with momentum, Adam (4 settings), AMSGrad, ADOPT with and without its clipping
(and ADOPT at two shorter memories, to separate the effect of beta2 from that of the carry).

Parts (run from the repository root; every number of paper/adam/notes/design_stream.md is printed by one of them):
  python3 adam/experiments/proto_stream.py --part mf                 # exact mean-field zeros (1D rare-logit model)
  python3 adam/experiments/proto_stream.py --part s1 --workers 16    # unigram Zipf softmax, streaming minibatches
  python3 adam/experiments/proto_stream.py --part s2 --workers 16    # imbalanced multiclass logistic regression
  python3 adam/experiments/proto_stream.py --part show               # print the stored tables
Results are merged into adam/results/proto_stream.json (one key per part).  The functions FiniteLaw, phi_exact and
bernoulli_noise_law are COPIED from adam/lab/meanfield.py (agent N1; exact evaluator of lead H9).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.stats import binom

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "adam", "results", "proto_stream.json")
SQPI = math.sqrt(math.pi)


# ================================================================================================ part mf
class FiniteLaw:
    """Finite noise law (atoms x, weights p).  Copied from WeightedLaw of adam/lab/meanfield.py (finite case)."""

    def __init__(self, x, p):
        x, p = np.asarray(x, float), np.asarray(p, float)
        keep = p > 0
        self.x, self.p = x[keep], p[keep] / p[keep].sum()
        self.logp = np.log(self.p)

    def moment(self, G, r):
        return float(np.dot(self.p, (G + self.x) ** r))

    def refine(self, smax):
        return self

    def logC_R(self, G, s, chunk=256):
        s = np.asarray(s, float)
        x = G + self.x
        x2 = x * x
        L, R = np.empty(s.shape), np.empty(s.shape)
        for i in range(0, len(s), chunk):
            E = self.logp[None, :] - s[i:i + chunk, None] * x2[None, :]
            M = E.max(axis=1)
            W = np.exp(E - M[:, None])
            S0 = W.sum(axis=1)
            L[i:i + chunk] = M + np.log(S0)
            R[i:i + chunk] = (W @ x) / S0
        return L, R


def bernoulli_noise_law(pi, b):
    """xi = pi - J/b, J ~ Bin(b, pi) (copied from adam/lab/meanfield.py)."""
    J = np.arange(b + 1)
    w = binom.pmf(J, b, pi)
    keep = w > 1e-24 * w.max()
    return FiniteLaw(pi - J[keep] / b, w[keep])


def phi_exact(law, G, b1, b2, h0=0.1, tlo=-60.0, thi=6.0, series_cut=1e-9, tail_tol=1e-17):
    """Exact stationary mean field E[m/sqrt(v)] of Adam (eps = 0), copied from adam/lab/meanfield.py."""
    mu1, mu2, mu3, mu4 = (law.moment(G, r) for r in (1, 2, 3, 4))
    L2 = -math.log(b2)
    m = max(1, int(math.ceil(L2 / h0 - 1e-12)))
    h = L2 / m
    for attempt in range(12):
        N = int(math.ceil((thi - tlo) / h)) + 1
        t = tlo + h * np.arange(N)
        lam = np.exp(t) / mu2
        s = lam * (1.0 - b2)
        small = s * mu2 < series_cut
        L, R = np.empty(N), np.empty(N)
        L[small] = -s[small] * mu2 + 0.5 * s[small] ** 2 * (mu4 - mu2 ** 2)
        R[small] = mu1 - s[small] * (mu3 - mu1 * mu2)
        if (~small).any():
            L[~small], R[~small] = law.logC_R(G, s[~small])
        P, T = np.empty(N), np.empty(N)
        for r in range(min(m, N)):
            sr = s[r]
            P0 = -mu2 * sr / (1 - b2) + 0.5 * (mu4 - mu2 ** 2) * sr ** 2 / (1 - b2 ** 2)
            T0 = mu1 - (mu3 - mu1 * mu2) * sr * (1 - b1) / (1 - b1 * b2)
            Lr, Rr = L[r::m], R[r::m]
            P[r::m] = P0 + np.concatenate([[0.0], np.cumsum(Lr[1:])])
            if b1 == 0.0:
                T[r::m] = Rr
                T[r] = T0
            else:
                T[r] = T0
                if len(Rr) > 1:
                    T[r + m::m] = lfilter([1 - b1], [1.0, -b1], Rr[1:], zi=[b1 * T0])[0]
        f = np.sqrt(lam) * T * np.exp(P)
        fmax = np.abs(f).max()
        tail = np.abs(f[-max(3, m):]).max() / fmax if fmax > 0 else 0.0
        if tail < tail_tol or attempt == 11:
            break
        thi += 8.0 if attempt < 4 else 4.0 * attempt
    return (mu1 * 2.0 * math.sqrt(lam[0]) + h * (f.sum() - 0.5 * f[0])) / SQPI


def cfo(b1, b2):
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


def zero_rho(field, lo=-80.0, hi=3.0, n=84):
    """Largest sign change (from - to +, the field pushes the logit down when positive) of field(rho) on a grid of
    u = ln rho, then Brent; returns rho = p_eq/pi (0.0 if the field is positive on the whole grid: collapse below
    e^lo)."""
    us = np.linspace(lo, hi, n)
    vals = np.array([field(math.exp(u)) for u in us])
    idx = np.where((vals[:-1] < 0) & (vals[1:] >= 0))[0]
    if len(idx) == 0:
        return 0.0 if vals[0] > 0 else float("inf")
    i = idx[-1]
    u0 = brentq(lambda u: field(math.exp(u)), us[i], us[i + 1], xtol=1e-10)
    return math.exp(u0)


def part_mf(args):
    """p_eq/pi of the rare-logit model (g = p - K/b, K ~ Bin(b, pi)) for Adam, Adam+Richardson in beta2, Adam with
    the oracle first-order offset, and the ADOPT order (exactly 1, note T5 Prop. 'delayed' (a))."""
    b = 512
    lams = [3.0, 1.0, 0.3, 0.1, 0.05, 0.03, 0.01]
    betas = [(0.9, 0.95), (0.9, 0.99), (0.9, 0.999)]
    rows = []
    for (b1, b2) in betas:
        b2p = 1 - 2 * (1 - b2)                      # second memory, twice as short
        c1, c2 = cfo(b1, b2), cfo(b1, b2p)
        alpha = c2 / (c2 - c1)                       # alpha c1 + (1-alpha) c2 = 0
        for lam in lams:
            pi = lam / b
            law = bernoulli_noise_law(pi, b)
            k3s2 = -(1 - 2 * pi) / b                 # kappa_3/sigma^2 of the noise in gradient units
            delta = cfo(b1, b2) * k3s2 / 2.0         # oracle offset c kappa_3/(2 sigma^2) (< 0 here)
            f_adam = lambda r: phi_exact(law, pi * r - pi, b1, b2)
            f_rich = lambda r: alpha * phi_exact(law, pi * r - pi, b1, b2) + (1 - alpha) * phi_exact(law, pi * r - pi, b1, b2p)
            f_off = lambda r: phi_exact(law, pi * r - pi + delta, b1, b2)
            t0 = time.time()
            r_adam, r_rich, r_off = zero_rho(f_adam), zero_rho(f_rich), zero_rho(f_off)
            row = dict(b1=b1, b2=b2, b2p=b2p, alpha=alpha, lam=lam, kappa=(1 - b2) / lam, rho_adam=r_adam,
                       rho_rich=r_rich, rho_offset=r_off, rho_adopt=1.0, secs=time.time() - t0)
            rows.append(row)
            print(f"(b1,b2)=({b1},{b2}) lam={lam:<5} kappa={(1-b2)/lam:8.3f}  Adam {r_adam:.4e}  Richardson {r_rich:.4e}"
                  f"  oracle offset {r_off:.4e}  ADOPT 1", flush=True)
    return dict(b=b, rows=rows, note="p_eq/pi; eps = 0; Richardson: alpha*phi(b2)+(1-alpha)*phi(b2'), 1-b2'=2(1-b2)")


def part_mfcap(args):
    """Collapse regime: p_eq/pi of Adam, of Adam fed the oracle first-order offset delta1 = c kappa_3/(2 sigma^2),
    and of Adam fed the CAPPED oracle offset sign(delta1) min(|delta1|, sigma^4/|kappa_3|) (the design), b = 512.
    Also the scaling-limit law rho = max(0, 1 - kappa/2) (T5's formula; identity derived in design_stream.md)."""
    b = 512
    cases = [((0.9, 0.95), [0.05, 0.03, 0.02, 0.01, 0.005, 0.002]), ((0.9, 0.99), [0.01, 0.005, 0.003, 0.002, 0.001]),
             ((0.0, 0.99), [0.01, 0.005, 0.002]), ((0.95, 0.95), [0.03, 0.01, 0.005])]
    rows = []
    for (b1, b2), lams in cases:
        c = cfo(b1, b2)
        for lam in lams:
            pi = lam / b
            law = bernoulli_noise_law(pi, b)
            sig2 = pi * (1 - pi) / b
            k3 = -pi * (1 - pi) * (1 - 2 * pi) / b ** 2
            d1 = c * k3 / (2 * sig2)
            dcap = math.copysign(min(abs(d1), sig2 ** 2 / abs(k3)), d1)
            r_adam = zero_rho(lambda r: phi_exact(law, pi * r - pi, b1, b2))
            r_off = zero_rho(lambda r: phi_exact(law, pi * r - pi + d1, b1, b2))
            r_cap = zero_rho(lambda r: phi_exact(law, pi * r - pi + dcap, b1, b2))
            kap = (1 - b2) / lam
            row = dict(b1=b1, b2=b2, lam=lam, kappa=kap, c_over_lam=c / lam, rho_adam=r_adam, rho_offset=r_off,
                       rho_capped=r_cap, capped=bool(abs(dcap) < abs(d1)), rho_scaling=max(0.0, 1 - kap / 2))
            rows.append(row)
            print(f"({b1},{b2}) lam={lam:<6} kappa={kap:7.3f} c/lam={c/lam:7.3f}  Adam {r_adam:.4e}  offset {r_off:.4e}  "
                  f"capped {r_cap:.4e} (cap active: {row['capped']})  scaling law {row['rho_scaling']:.3f}", flush=True)
    return dict(b=b, rows=rows)


def part_mflimit(args):
    """Approach to the scaling limit: exact p_eq/pi of Adam at lambda = (1-b2)/kappa (b = 512) as b2 -> 1, against
    rho(kappa) = max(0, 1 - kappa/2) (identity of design_stream.md, Section 2)."""
    b = 512
    rows = []
    for b1 in (0.0, 0.9):
        for b2 in (0.99, 0.999):
            for kap in (0.5, 1.0, 1.5, 3.0):
                lam = (1 - b2) / kap
                pi = lam / b
                law = bernoulli_noise_law(pi, b)
                r = zero_rho(lambda x: phi_exact(law, pi * x - pi, b1, b2))
                rows.append(dict(b1=b1, b2=b2, kappa=kap, lam=lam, rho_adam=r, rho_limit=max(0.0, 1 - kap / 2)))
                print(f"b1={b1} b2={b2} kappa={kap}: exact {r:.4f}   limit {max(0.0, 1 - kap / 2):.4f}", flush=True)
    return dict(b=b, rows=rows)


# ================================================================================================ rules
class Rule:
    """Coordinatewise rule acting on an array of shape (R, P); direction(g, t) with t = 1, 2, ..."""

    def __init__(self, shape, **hp):
        self.hp = hp
        self.shape = shape


class SGDM(Rule):
    def __init__(self, shape, mu=0.9):
        super().__init__(shape, mu=mu)
        self.buf = np.zeros(shape)
        self.mu = mu

    def direction(self, g, t):
        self.buf *= self.mu
        self.buf += g
        return self.buf


class Adam(Rule):
    def __init__(self, shape, b1=0.9, b2=0.999, eps=1e-8, amsgrad=False):
        super().__init__(shape, b1=b1, b2=b2, eps=eps, amsgrad=amsgrad)
        self.b1, self.b2, self.eps, self.ams = b1, b2, eps, amsgrad
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        if amsgrad:
            self.vmax = np.zeros(shape)

    def direction(self, g, t):
        b1, b2 = self.b1, self.b2
        self.m *= b1
        self.m += (1 - b1) * g
        self.v *= b2
        self.v += (1 - b2) * g * g
        mh = self.m / (1 - b1 ** t)
        if self.ams:                                  # PyTorch form: max of the raw v, then bias correction
            np.maximum(self.vmax, self.v, out=self.vmax)
            den = np.sqrt(self.vmax / (1 - b2 ** t)) + self.eps
        else:
            den = np.sqrt(self.v / (1 - b2 ** t)) + self.eps
        return mh / den


class ADOPT(Rule):
    """ADOPT, Algorithm 1 (clip=None) or Algorithm 2 (clip='t^1/4') of arXiv:2411.02853 (read on the rendered page 7):
    v_0 = g_0^2; m_t = b1 m_{t-1} + (1-b1) Clip(g_t / max(sqrt(v_{t-1}), eps), c_t); theta -= lr m_t;
    v_t = b2 v_{t-1} + (1-b2) g_t^2.  The first call only initializes v (no move).
    ef=True: ERROR-FEEDBACK clipping (the design of this note): h = g/max(sqrt(v_{t-1}),eps) + e; d = Clip(h, c);
    e = h - d; m = b1 m + (1-b1) d."""

    def __init__(self, shape, b1=0.9, b2=0.9999, eps=1e-6, clip=None, ef=False, c=2.0):
        super().__init__(shape, b1=b1, b2=b2, eps=eps, clip=clip, ef=ef, c=c)
        self.b1, self.b2, self.eps, self.clip, self.ef, self.c = b1, b2, eps, clip, ef, c
        self.m = np.zeros(shape)
        self.v = None
        self.e = np.zeros(shape) if ef else None

    def direction(self, g, t):
        if self.v is None:
            self.v = g * g
            return np.zeros(self.shape)
        h = g / np.maximum(np.sqrt(self.v), self.eps)
        if self.ef:
            h += self.e
            d = np.clip(h, -self.c, self.c)
            self.e = h - d
        elif self.clip == "t^1/4":
            c = (t - 1) ** 0.25
            d = np.clip(h, -c, c)
        else:
            d = h
        self.m *= self.b1
        self.m += (1 - self.b1) * d
        self.v *= self.b2
        self.v += (1 - self.b2) * g * g
        return self.m


class AdamRichardson(Rule):
    """Adam with two second-moment buffers (b2 and b2', 1-b2' = 2(1-b2)) and the direction
    alpha m/sqrt(v) + (1-alpha) m/sqrt(v'), alpha = c(b2')/(c(b2')-c(b2)) (cancels the first-order bias of note T2)."""

    def __init__(self, shape, b1=0.9, b2=0.99, eps=1e-8):
        super().__init__(shape, b1=b1, b2=b2, eps=eps)
        self.b1, self.b2, self.eps = b1, b2, eps
        self.b2p = 1 - 2 * (1 - b2)
        c1, c2 = cfo(b1, b2), cfo(b1, self.b2p)
        self.alpha = c2 / (c2 - c1)
        self.m, self.v, self.vp = np.zeros(shape), np.zeros(shape), np.zeros(shape)

    def direction(self, g, t):
        b1, b2, b2p = self.b1, self.b2, self.b2p
        self.m *= b1
        self.m += (1 - b1) * g
        g2 = g * g
        self.v *= b2
        self.v += (1 - b2) * g2
        self.vp *= b2p
        self.vp += (1 - b2p) * g2
        mh = self.m / (1 - b1 ** t)
        d1 = mh / (np.sqrt(self.v / (1 - b2 ** t)) + self.eps)
        d2 = mh / (np.sqrt(self.vp / (1 - b2p ** t)) + self.eps)
        return self.alpha * d1 + (1 - self.alpha) * d2


class AdamSkew(Rule):
    """Adam fed g + delta: mu, s2, s3 = running (bias-corrected, memory bs) mean, second and third central moments of
    g; c = (1-b1)(1-b2)/(1-b1 b2) (first-order law of note T2 as b2 -> 1).
    cap=False: delta = c s3/(2 s2)                                   (first-order offset, seed S6);
    cap=True:  delta = sign(s3) min(c |s3|/(2 s2), s2^2/|s3|)        (THE DESIGN: offset capped at the event mass
               s2^2/|s3| = sigma^4/|kappa_3|, which is the class probability pi for Poisson-type counts; in the scaling
               limit of note T5 Adam's equilibrium is exactly rho = max(0, 1 - kappa/2), so the capped offset is exact
               for count noise at every kappa and equal to the first-order offset of T2 when kappa < 2)."""

    def __init__(self, shape, b1=0.9, b2=0.99, eps=1e-8, bs=0.999, cap=False, center="slow", bf=0.9, mask=None):
        super().__init__(shape, b1=b1, b2=b2, eps=eps, bs=bs, cap=cap, center=center, bf=bf)
        self.mask = None if mask is None else np.asarray(mask, float)[None, :]   # offset only where mask = 1
        self.adam = Adam(shape, b1, b2, eps)
        self.c = cfo(b1, b2)
        self.bs = bs
        self.cap = cap
        self.center, self.bf = center, bf
        self.mu, self.s2, self.s3 = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        # center="fast": x_t = g_t - mu_f(t-1), mu_f an EMA of memory bf (tracks a drifting mean within ~1/(1-bf)
        # steps); for i.i.d. noise E x^2 = sigma^2 * 2/(1+bf) and E x^3 = kappa_3 (1 - (1-bf)^3/(1-bf^3)) exactly,
        # so s2, s3 are rescaled by these factors.
        self.k2 = 2.0 / (1 + bf) if center == "fast" else 1.0
        self.k3 = 1 - (1 - bf) ** 3 / (1 - bf ** 3) if center == "fast" else 1.0

    def direction(self, g, t):
        bs = self.bs
        corr = 1 - bs ** t
        if self.center == "fast":
            mu_old = self.mu / (1 - self.bf ** (t - 1)) if t > 1 else g
            x = g - mu_old
            self.mu *= self.bf
            self.mu += (1 - self.bf) * g
        else:
            mu_old = self.mu / corr if t > 1 else g
            x = g - mu_old
            self.mu *= bs
            self.mu += (1 - bs) * g
        self.s2 *= bs
        self.s2 += (1 - bs) * x * x
        self.s3 *= bs
        self.s3 += (1 - bs) * x * x * x
        s2 = self.s2 / corr / self.k2
        s3 = self.s3 / corr / self.k3
        off = np.where(s2 > 0, self.c * s3 / (2 * np.maximum(s2, 1e-300)), 0.0)
        if self.cap:
            mass = s2 * s2 / np.maximum(np.abs(s3), 1e-300)
            off = np.sign(off) * np.minimum(np.abs(off), mass)
        if self.mask is not None:
            off = off * self.mask
        return self.adam.direction(g + off, t)


METHODS = {
    "sgdm": (SGDM, dict(mu=0.9), "sgd"),
    "adam_0.9_0.999": (Adam, dict(b1=0.9, b2=0.999), "ada"),
    "adam_0.9_0.99": (Adam, dict(b1=0.9, b2=0.99), "ada"),
    "adam_0.9_0.95": (Adam, dict(b1=0.9, b2=0.95), "ada"),
    "adam_0.95_0.95": (Adam, dict(b1=0.95, b2=0.95), "ada"),
    "amsgrad_0.9_0.999": (Adam, dict(b1=0.9, b2=0.999, amsgrad=True), "ada"),
    "adopt": (ADOPT, dict(b1=0.9, b2=0.9999), "ada"),
    "adopt_clip": (ADOPT, dict(b1=0.9, b2=0.9999, clip="t^1/4"), "ada"),
    "adopt_0.999": (ADOPT, dict(b1=0.9, b2=0.999), "ada"),
    "adopt_0.95": (ADOPT, dict(b1=0.9, b2=0.95), "ada"),
    "adoptef_0.9999": (ADOPT, dict(b1=0.9, b2=0.9999, ef=True, c=2.0), "ada"),
    "adoptef_0.999": (ADOPT, dict(b1=0.9, b2=0.999, ef=True, c=2.0), "ada"),
    "adoptef_0.95": (ADOPT, dict(b1=0.9, b2=0.95, ef=True, c=2.0), "ada"),
    "rich_0.9_0.99": (AdamRichardson, dict(b1=0.9, b2=0.99), "ada"),
    "rich_0.9_0.999": (AdamRichardson, dict(b1=0.9, b2=0.999), "ada"),
    "skew_0.9_0.99": (AdamSkew, dict(b1=0.9, b2=0.99), "ada"),
    "skew_0.9_0.999": (AdamSkew, dict(b1=0.9, b2=0.999), "ada"),
    "skewcap_0.9_0.95": (AdamSkew, dict(b1=0.9, b2=0.95, bs=0.9999, cap=True), "ada"),
    "skewcap_0.9_0.99": (AdamSkew, dict(b1=0.9, b2=0.99, bs=0.9999, cap=True), "ada"),
    "skewcap_0.9_0.999": (AdamSkew, dict(b1=0.9, b2=0.999, bs=0.9999, cap=True), "ada"),
    "skewcap_0.95_0.95": (AdamSkew, dict(b1=0.95, b2=0.95, bs=0.9999, cap=True), "ada"),
    "skewcap_0.9_0.95_bs999": (AdamSkew, dict(b1=0.9, b2=0.95, bs=0.999, cap=True), "ada"),
    "skewcapf_0.9_0.95": (AdamSkew, dict(b1=0.9, b2=0.95, bs=0.9999, cap=True, center="fast"), "ada"),
    "skewcapf_0.9_0.99": (AdamSkew, dict(b1=0.9, b2=0.99, bs=0.9999, cap=True, center="fast"), "ada"),
    "skewcapf_0.9_0.999": (AdamSkew, dict(b1=0.9, b2=0.999, bs=0.9999, cap=True, center="fast"), "ada"),
    "skewcapf_0.95_0.95": (AdamSkew, dict(b1=0.95, b2=0.95, bs=0.9999, cap=True, center="fast"), "ada"),
    # exploratory (after the failed pre-registered MNIST test): offset on the intercept (logit-bias) coordinates only
    "skewcapb_0.9_0.99": (AdamSkew, dict(b1=0.9, b2=0.99, bs=0.9999, cap=True, center="fast", bias_only=True), "ada"),
    "skewcapb_0.95_0.95": (AdamSkew, dict(b1=0.95, b2=0.95, bs=0.9999, cap=True, center="fast", bias_only=True), "ada"),
}


def schedule(T):
    """Constant for the first half, cosine to zero over the second half (same for every method)."""
    t = np.arange(1, T + 1)
    s = np.ones(T)
    h = T // 2
    s[h:] = 0.5 * (1 + np.cos(np.pi * (t[h:] - h) / (T - h)))
    return s


# ================================================================================================ problem S1
class Unigram:
    """Unigram softmax model: logits z in R^V, p = softmax(z), true frequencies pi (Zipf, exponent s).  Minibatch of b
    tokens drawn i.i.d. from pi; gradient of the mean cross-entropy: g = p - counts/b.  z_0 = 0."""

    LAM_EDGES = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, np.inf]

    def __init__(self, V=10000, s=1.0, b=256, T=20000, init="uniform"):
        self.V, self.s, self.b, self.T, self.init_mode = V, s, b, T, init
        w = 1.0 / np.arange(1, V + 1) ** s
        self.pi = w / w.sum()
        self.cdf = np.cumsum(self.pi)
        self.cdf[-1] = 1.0
        self.rare = np.arange(V - V // 10, V)       # rarest decile
        self.head = np.arange(0, V // 10)
        self.bias_mask = np.ones(V, bool)          # every coordinate is a logit

    def init(self, R):
        if self.init_mode == "truth":
            return np.tile(np.log(self.pi), (R, 1))
        return np.zeros((R, self.V))

    def stream(self, seeds):
        rngs = [np.random.default_rng([int(sd), self.b, 101 if self.init_mode == "uniform" else 303]) for sd in seeds]
        V, b = self.V, self.b
        off = (V * np.arange(len(seeds)))[:, None]
        while True:
            u = np.stack([r.random(b) for r in rngs])
            idx = np.minimum(np.searchsorted(self.cdf, u), V - 1)
            yield np.bincount((idx + off).ravel(), minlength=len(seeds) * V).reshape(len(seeds), V)

    def grad(self, z, counts_rows):
        zz = z - z.max(axis=1, keepdims=True)
        e = np.exp(zz)
        p = e / e.sum(axis=1, keepdims=True)
        return p - counts_rows / self.b

    def metrics(self, z):
        zz = z - z.max(axis=1, keepdims=True)
        logp = zz - np.log(np.exp(zz).sum(axis=1, keepdims=True))
        p = np.exp(logp)
        lpi = np.log(self.pi)
        kl = (self.pi[None, :] * (lpi[None, :] - logp)).sum(axis=1)
        rm = p[:, self.rare].sum(axis=1) / self.pi[self.rare].sum() - 1.0
        mal = np.abs(logp[:, self.rare] - lpi[None, self.rare]).mean(axis=1)
        hm = np.abs(logp[:, self.head] - lpi[None, self.head]).mean(axis=1)
        out = dict(kl=kl, rare_relmass=rm, rare_mean_abs_log=mal, head_mean_abs_log=hm)
        lam = self.b * self.pi
        lr_ = logp - lpi[None, :]
        for lo, hi in zip(self.LAM_EDGES[:-1], self.LAM_EDGES[1:]):
            sel = (lam >= lo) & (lam < hi)
            if sel.any():
                out[f"bias_lam[{lo:g},{hi:g})"] = lr_[:, sel].mean(axis=1)       # mean signed log(p/pi)
                out[f"abslog_lam[{lo:g},{hi:g})"] = np.abs(lr_[:, sel]).mean(axis=1)
        return out


# ================================================================================================ problem S2
class ImbalancedLogistic:
    """Multiclass logistic regression, K classes with Zipf priors (exponent s), x | y ~ N(mu_y, I_d),
    mu_y ~ N(0, r^2 I_d / d) (fixed instance).  The Bayes posterior is softmax(M x + log pi - |mu|^2/2): the model
    softmax(W x + c) is well specified and the excess population loss is E_x KL(post* || model), estimated on a fixed
    sample of n_test points.  Streaming minibatches of b fresh samples; W_0 = 0, c_0 = 0."""

    def __init__(self, K=100, d=20, s=1.2, r=3.0, b=32, T=10000, n_test=20000, inst=12345):
        self.K, self.d, self.s, self.b, self.T = K, d, s, b, T
        w = 1.0 / np.arange(1, K + 1) ** s
        self.pi = w / w.sum()
        self.cdf = np.cumsum(self.pi)
        self.cdf[-1] = 1.0
        rng = np.random.default_rng(inst)
        self.M = rng.normal(0, r / math.sqrt(d), size=(K, d))
        self.cstar = np.log(self.pi) - 0.5 * (self.M ** 2).sum(axis=1)
        yt = np.minimum(np.searchsorted(self.cdf, rng.random(n_test)), K - 1)
        self.Xt = self.M[yt] + rng.normal(size=(n_test, d))
        lt = self.Xt @ self.M.T + self.cstar
        lt -= lt.max(axis=1, keepdims=True)
        self.logpost = lt - np.log(np.exp(lt).sum(axis=1, keepdims=True))
        self.post = np.exp(self.logpost)
        self.rare = np.arange(K - K // 10, K)
        self.P = K * (d + 1)
        self.bias_mask = np.arange(self.P) >= K * d

    def init(self, R):
        return np.zeros((R, self.P))

    def stream(self, seeds):
        rngs = [np.random.default_rng([int(sd), self.b, 202]) for sd in seeds]
        K, d, b = self.K, self.d, self.b
        while True:
            Xs, Ys = [], []
            for r in rngs:
                y = np.minimum(np.searchsorted(self.cdf, r.random(b)), K - 1)
                Xs.append(self.M[y] + r.normal(size=(b, d)))
                Ys.append(y)
            yield np.stack(Xs), np.stack(Ys)

    def grad(self, theta, batch_rows):
        X, Y = batch_rows                              # (R, b, d), (R, b)
        R = theta.shape[0]
        K, d, b = self.K, self.d, self.b
        W = theta[:, :K * d].reshape(R, K, d)
        c = theta[:, K * d:]
        L = np.matmul(X, W.transpose(0, 2, 1)) + c[:, None, :]
        L -= L.max(axis=2, keepdims=True)
        P = np.exp(L)
        P /= P.sum(axis=2, keepdims=True)
        P[np.arange(R)[:, None], np.arange(b)[None, :], Y] -= 1.0
        gW = np.matmul(P.transpose(0, 2, 1), X) / b
        gc = P.mean(axis=1)
        return np.concatenate([gW.reshape(R, K * d), gc], axis=1)

    def metrics(self, theta):
        R = theta.shape[0]
        K, d = self.K, self.d
        out = dict(excess=[], rare_relmass=[])
        for i in range(R):
            W = theta[i, :K * d].reshape(K, d)
            c = theta[i, K * d:]
            L = self.Xt @ W.T + c
            L -= L.max(axis=1, keepdims=True)
            logq = L - np.log(np.exp(L).sum(axis=1, keepdims=True))
            out["excess"].append(float((self.post * (self.logpost - logq)).sum(axis=1).mean()))
            q = np.exp(logq)
            out["rare_relmass"].append(float(q[:, self.rare].sum(axis=1).mean() / self.post[:, self.rare].sum(axis=1).mean() - 1))
        return {k: np.array(v) for k, v in out.items()}


# ================================================================================================ problem S3
MNIST = os.path.join(ROOT, "_scratch", "neurips_review", "repro", "data", "mnist.npz")


class MnistZipf:
    """Ridge softmax regression on MNIST (pixels/255 plus a constant feature; lambda = 1e-4 on all weights) with the
    classes subsampled to a Zipf profile: the class of rank k (random order, instance seed) keeps round(nmax k^-s)
    training images.  Streaming minibatches drawn with replacement from this set; metric: F(theta) - F*, F the full
    regularized objective on the set (the population of the stream), F* from L-BFGS (passed in cfg).  W_0 = 0."""

    def __init__(self, b=128, T=5000, s=2.0, nmax=6000, lam=1e-4, inst=0, Fstar=None):
        d = np.load(MNIST)
        X = d["x_train"].reshape(-1, 784).astype(float) / 255.0
        y = d["y_train"].astype(int)
        rng = np.random.default_rng(inst)
        order = rng.permutation(10)
        Xs, ys = [], []
        for rank, cls in enumerate(order):
            idx = np.where(y == cls)[0]
            nk = int(round(nmax * (rank + 1) ** (-s)))
            sel = rng.choice(idx, size=min(nk, len(idx)), replace=False)
            Xs.append(X[sel])
            ys.append(np.full(len(sel), rank))
        self.X = np.hstack([np.vstack(Xs), np.ones((sum(len(a) for a in ys), 1))])
        self.y = np.concatenate(ys)
        self.n, self.p = self.X.shape
        self.K, self.lam, self.b, self.T = 10, lam, b, T
        self.P = self.K * self.p
        self.freq = np.bincount(self.y, minlength=10) / self.n
        self.rare = np.array([9])
        self.Fstar = Fstar
        self.bias_mask = (np.arange(self.P) % self.p) == self.p - 1

    def init(self, R):
        return np.zeros((R, self.P))

    def stream(self, seeds):
        rngs = [np.random.default_rng([int(sd), self.b, 404]) for sd in seeds]
        while True:
            yield np.stack([r.integers(0, self.n, size=self.b) for r in rngs])

    def grad(self, theta, idx_rows):
        R = theta.shape[0]
        K, p, b = self.K, self.p, self.b
        W = theta.reshape(R, K, p)
        X = self.X[idx_rows]                            # (R, b, p)
        L = np.matmul(X, W.transpose(0, 2, 1))
        L -= L.max(axis=2, keepdims=True)
        P = np.exp(L)
        P /= P.sum(axis=2, keepdims=True)
        P[np.arange(R)[:, None], np.arange(b)[None, :], self.y[idx_rows]] -= 1.0
        g = np.matmul(P.transpose(0, 2, 1), X) / b + self.lam * W
        return g.reshape(R, K * p)

    def full(self, w):
        W = w.reshape(self.K, self.p)
        L = self.X @ W.T
        L -= L.max(axis=1, keepdims=True)
        lse = np.log(np.exp(L).sum(axis=1))
        f = float(np.mean(lse - L[np.arange(self.n), self.y]) + 0.5 * self.lam * np.dot(w, w))
        P = np.exp(L - lse[:, None])
        P[np.arange(self.n), self.y] -= 1.0
        return f, ((P.T @ self.X) / self.n + self.lam * W).ravel(), np.exp(L - lse[:, None])

    def solve(self):
        from scipy.optimize import minimize
        res = minimize(lambda w: self.full(w)[:2], np.zeros(self.P), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10, maxcor=30))
        return float(res.fun), float(np.linalg.norm(res.jac)), int(res.nit)

    def metrics(self, theta):
        ex, rm = [], []
        for i in range(theta.shape[0]):
            f, _, P = self.full(theta[i])
            ex.append(f - self.Fstar)
            rm.append(float(P[:, self.rare].sum(axis=1).mean() / self.freq[self.rare].sum() - 1))
        return dict(excess=np.array(ex), rare_relmass=np.array(rm))


# ================================================================================================ runner
def run(problem, method, lrs, seeds, checkpoints=()):
    """Runs len(lrs) x len(seeds) copies at once (rows); common random numbers across methods and lrs."""
    cls, hp, _ = METHODS[method]
    hp = dict(hp)
    if hp.pop("bias_only", False):
        hp["mask"] = problem.bias_mask
    R = len(lrs) * len(seeds)
    lr = np.repeat(np.asarray(lrs, float), len(seeds))[:, None]
    row_seed = np.tile(np.arange(len(seeds)), len(lrs))
    theta = problem.init(R)
    rule = cls(theta.shape, **hp)
    sch = schedule(problem.T)
    st = problem.stream(seeds)
    ck = {}
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for t in range(1, problem.T + 1):
            batch = next(st)
            if isinstance(batch, tuple):
                rows = tuple(x[row_seed] for x in batch)
            else:
                rows = batch[row_seed]
            g = problem.grad(theta, rows)
            d = rule.direction(g, t)
            theta -= (sch[t - 1] * lr) * d
            bad = ~np.isfinite(theta).all(axis=1)
            if bad.any():
                theta[bad] = 0.0                        # diverged rows are frozen at 0 and flagged
                lr[bad] = 0.0
            if t in checkpoints:
                ck[t] = problem.metrics(theta)
        met = problem.metrics(theta)
    diverged = (lr[:, 0] == 0.0)
    return met, ck, diverged, lr, row_seed


def grid_for(kind):
    if kind == "sgd":
        return [0.25 * 2.0 ** k for k in range(-1, 6)]
    return [1e-3 * 2.0 ** k for k in range(-2, 5)]


def tune_and_report(problem, method, key, tune_seeds=(0, 1), rep_seeds=(10, 11, 12, 13, 14)):
    """Ratio-2 grid of 7 points (extended by one point while the best is at an edge, at most 3 times), then one
    refinement by sqrt(2) on both sides; criterion: mean over the tuning seeds of the final metric `key`
    (diverged = +inf).  Then the reporting seeds at the selected rate."""
    kind = METHODS[method][2]
    tried = {}

    def evaluate(lrs):
        lrs = [x for x in lrs if x not in tried]
        if not lrs:
            return
        met, _, div, _, _ = run(problem, method, lrs, tune_seeds)
        vals = met[key].reshape(len(lrs), len(tune_seeds))
        dv = div.reshape(len(lrs), len(tune_seeds))
        for i, x in enumerate(lrs):
            v = vals[i]
            tried[x] = float(np.inf) if (dv[i].any() or not np.isfinite(v).all()) else float(np.mean(np.abs(v)))

    grid = grid_for(kind)
    evaluate(grid)
    for _ in range(3):
        best = min(tried, key=tried.get)
        lo, hi = min(tried), max(tried)
        if best == lo:
            evaluate([lo / 2])
        elif best == hi:
            evaluate([hi * 2])
        else:
            break
    best = min(tried, key=tried.get)
    evaluate([best * math.sqrt(2), best / math.sqrt(2)])
    best = min(tried, key=tried.get)
    T = problem.T
    cks = (T // 10, T // 2)
    met, ck, div, _, _ = run(problem, method, [best], rep_seeds, checkpoints=cks)
    rep = {k: [float(x) for x in v] for k, v in met.items()}
    rep_ck = {str(t): {k: [float(x) for x in v] for k, v in m.items()} for t, m in ck.items()}
    return dict(method=method, hp={k: v for k, v in METHODS[method][1].items()}, n_configs=len(tried),
                tuning={f"{x:.6g}": v for x, v in sorted(tried.items())}, lr=best, report=rep, checkpoints=rep_ck,
                diverged_report=int(div.sum()))


def _task(args):
    part, cfg, method = args
    np.seterr(all="ignore")
    t0 = time.time()
    if part == "s1":
        prob = Unigram(**cfg)
        key = "kl"
    elif part == "s3":
        prob = MnistZipf(**cfg)
        key = "excess"
    else:
        prob = ImbalancedLogistic(**cfg)
        key = "excess"
    res = tune_and_report(prob, method, key)
    res["secs"] = time.time() - t0
    res["cfg"] = cfg
    return res


def oracle_s1(cfg, seeds=(10, 11, 12, 13, 14)):
    """Statistical reference (not an optimizer): smoothed empirical frequencies of all the T*b tokens seen."""
    prob = Unigram(**cfg)
    st = prob.stream(seeds)
    tot = np.zeros((len(seeds), prob.V))
    for _ in range(prob.T):
        tot += next(st)
    p = (tot + 0.5) / (tot.sum(axis=1, keepdims=True) + 0.5 * prob.V)
    met = prob.metrics(np.log(p))
    return {k: [float(x) for x in v] for k, v in met.items()}


def _truth_task(args):
    cfg, method, lr = args
    np.seterr(all="ignore")
    t0 = time.time()
    prob = Unigram(init="truth", **cfg)
    met, ck, div, _, _ = run(prob, method, [lr], (10, 11, 12, 13, 14), checkpoints=(cfg["T"] // 10, cfg["T"] // 2))
    return dict(method=method, cfg=cfg, lr=lr, report={k: [float(x) for x in v] for k, v in met.items()},
                checkpoints={str(t): {k: [float(x) for x in v] for k, v in m.items()} for t, m in ck.items()},
                diverged_report=int(div.sum()), n_configs=0, secs=time.time() - t0)


def part_s1truth(args, data):
    """Start AT the truth (z0 = log pi) and run each method at the rate selected in the uniform-start tuning (parts
    s1, s1_b): the final distance to the truth is the stationary bias plus the noise left by the schedule."""
    tasks = []
    for key in args.src.split(","):
        for r in data.get(key, {}).get("results", []):
            if args.methods and r["method"] not in args.methods:
                continue
            tasks.append((dict(r["cfg"]), r["method"], r["lr"]))
    out = []
    from multiprocessing import Pool
    with Pool(max(1, args.workers)) as pool:
        for res in pool.imap_unordered(_truth_task, tasks):
            out.append(res)
            print_res(res, "s1")
    return dict(results=out)


def summarize(res, key):
    v = np.array(res["report"][key])
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def part_sx(args, part):
    if part == "s1":
        cfgs = [dict(V=args.V, s=1.0, b=b, T=args.T) for b in args.bs]
    elif part == "s3":
        base = MnistZipf(b=args.bs[0], T=args.T)
        fstar, gn, nit = base.solve()
        print(f"MNIST-Zipf: n = {base.n}, class frequencies {np.round(base.freq, 4).tolist()}, F* = {fstar:.12f} "
              f"(L-BFGS, |grad| = {gn:.2e}, {nit} iterations)", flush=True)
        cfgs = [dict(b=b, T=args.T, Fstar=fstar) for b in args.bs]
    else:
        cfgs = [dict(K=100, d=20, s=1.2, r=3.0, b=b, T=args.T) for b in args.bs]
        if args.inst is not None:                      # fresh instance (pre-registered re-test)
            for cfg in cfgs:
                cfg["inst"] = args.inst
    methods = args.methods or list(METHODS)
    tasks = [(part, cfg, m) for cfg in cfgs for m in methods]
    out = []
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for res in pool.imap_unordered(_task, tasks):
                out.append(res)
                print_res(res, part)
    else:
        for tk in tasks:
            res = _task(tk)
            out.append(res)
            print_res(res, part)
    extra = {}
    if part == "s1":
        extra["oracle"] = [dict(cfg=cfg, report=oracle_s1(cfg)) for cfg in cfgs]
        for o in extra["oracle"]:
            print("oracle (smoothed empirical frequencies)", o["cfg"], {k: round(float(np.mean(v)), 5) for k, v in o["report"].items()})
    return dict(results=out, **extra)


def print_res(res, part):
    key = "kl" if part == "s1" else "excess"
    part = part[:2]
    mu, se = summarize(res, key)
    rm, rse = summarize(res, "rare_relmass")
    print(f"[{part} b={res['cfg']['b']}] {res['method']:<18} lr={res['lr']:.4g} configs={res['n_configs']} "
          f"{key}={mu:.5g}+-{se:.2g} rare_relmass={rm:+.4f}+-{rse:.2g} div={res['diverged_report']} ({res['secs']:.0f}s)",
          flush=True)


def show(data):
    for part0 in sorted(k for k in data if k[:2] in ("s1", "s2", "s3")):
        if part0 not in data:
            continue
        part = part0[:2]
        key = "kl" if part == "s1" else "excess"
        res = data[part0]["results"]
        print(f"\n######## {part0}")
        for b in sorted({r["cfg"]["b"] for r in res}):
            print(f"\n== {part}, b = {b} ({key}: mean +- s.e. over seeds 10-14; tuned on seeds 0-1) ==")
            rows = sorted([r for r in res if r["cfg"]["b"] == b], key=lambda r: summarize(r, key)[0])
            for r in rows:
                mu, se = summarize(r, key)
                rm, rse = summarize(r, "rare_relmass")
                extra = ""
                if part == "s1":
                    ml, mse = summarize(r, "rare_mean_abs_log")
                    extra = f" rare|log|={ml:.4f}+-{mse:.2g}"
                    k10 = np.mean(r["checkpoints"][str(r["cfg"]["T"] // 10)]["kl"])
                    extra += f" kl@T/10={k10:.4g}"
                    bl = [(k, np.mean(v)) for k, v in r["report"].items() if k.startswith("bias_lam")]
                    if bl:
                        extra += " | bias by lam: " + " ".join(f"{k[8:]}:{v:+.3f}" for k, v in bl)
                print(f"  {r['method']:<18} lr={r['lr']:<9.4g} n={r['n_configs']:<2} {key}={mu:.5g} +- {se:.2g}  "
                      f"rare_relmass={rm:+.4f} +- {rse:.2g}{extra}")
            if part == "s1" and "oracle" in data[part0]:
                for o in data[part0]["oracle"]:
                    if o["cfg"]["b"] == b:
                        print("  oracle (empirical freq.)  kl=%.5g rare_relmass=%+.4f" % (
                            np.mean(o["report"]["kl"]), np.mean(o["report"]["rare_relmass"])))
    if "mf" in data:
        print("\n== mean field: p_eq/pi (b = 512, eps = 0) ==")
        for r in data["mf"]["rows"]:
            print(f"  ({r['b1']},{r['b2']}) lam={r['lam']:<5} kappa={r['kappa']:.3g}: Adam {r['rho_adam']:.4g}  "
                  f"Richardson {r['rho_rich']:.4g}  oracle offset {r['rho_offset']:.4g}  ADOPT(-EF) 1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--bs", type=int, nargs="*", default=None)
    ap.add_argument("--T", type=int, default=None)
    ap.add_argument("--V", type=int, default=10000)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--src", default="s1_b", help="part(s) whose tuned rates part s1truth reuses")
    ap.add_argument("--inst", type=int, default=None, help="S2 instance seed (default 12345)")
    ap.add_argument("--nosave", action="store_true")
    ap.add_argument("--partfile", action="store_true", help="write adam/results/proto_stream_<part><tag>.json instead")
    args = ap.parse_args()
    data = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if args.part == "show":
        show(data)
        return
    if args.part == "merge":                          # fold the part files of cluster jobs into OUT, then delete them
        import glob
        for f in sorted(glob.glob(os.path.join(ROOT, "adam", "results", "proto_stream_*.json"))):
            data.update(json.load(open(f)))
            os.remove(f)
            print("merged", os.path.basename(f))
        with open(OUT + ".tmp", "w") as fh:
            json.dump(data, fh, separators=(",", ":"))
        os.replace(OUT + ".tmp", OUT)
        return
    t0 = time.time()
    if args.part == "mf":
        res = part_mf(args)
    elif args.part == "mfcap":
        res = part_mfcap(args)
    elif args.part == "mflimit":
        res = part_mflimit(args)
    elif args.part == "s1truth":
        res = part_s1truth(args, data)
    elif args.part in ("s1", "s2", "s3"):
        if args.bs is None:
            args.bs = {"s1": [64, 512], "s2": [32, 256], "s3": [32, 128]}[args.part]
        if args.T is None:
            args.T = {"s1": 20000, "s2": 10000, "s3": 5000}[args.part]
        res = part_sx(args, args.part)
    else:
        raise SystemExit("unknown part")
    res["secs"] = time.time() - t0
    if not args.nosave:
        out = OUT
        if args.partfile:
            out = os.path.join(ROOT, "adam", "results", f"proto_stream_{args.part}{args.tag}.json")
            data = {}
        else:
            data = json.load(open(OUT)) if os.path.exists(OUT) else {}
        data[args.part + args.tag] = res
        with open(out + ".tmp", "w") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(out + ".tmp", out)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
