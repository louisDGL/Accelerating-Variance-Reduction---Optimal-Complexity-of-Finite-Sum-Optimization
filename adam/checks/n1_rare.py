"""N1 check 2: rare events (H8, lead H11), the Reddi et al. counterexample, and a dynamic check.

Model of H8: one logit z, p = sigmoid(z), per-sample gradient p - y with y ~ Bernoulli(pi), batch b: the minibatch
gradient is g = p - K/b, K ~ Bin(b, pi).  Lambda = b pi.  Adam's stationary mean field at the frozen p is
phi(p) = E[m/(sqrt(v)+eps)] (exact evaluator adam/lab/meanfield.py, lead H9 and its eps > 0 kernel), computed with
atoms g = p - K/b directly (no cancellation when p << pi).  p_eq = the zero of phi (searched in x = log(p/pi) from
x = 0, downwards if phi(pi) > 0, upwards otherwise); below a downward zero, three more points are checked for further
sign changes.

Parts (--part, comma separated):
  table  p_eq/pi for eps = 0, Lambda on a grid of 0.1 decade from 10 to 0.001 (plus round values), six
         (beta1, beta2), b in {8, 512}; compared with (i) 1 - c/(2 Lambda), c = (1-b1)(1-b2)/(1-b1 b2), and
         (i') 1 - C(b1,b2)(1-2 pi)/Lambda with the Gaussian constant C of H2 (meanfield.C_gauss); (ii) Kar's
         periodic-arrival formula kappa/(2(exp(kappa/2)-1)), kappa = (1-b2)/Lambda (as reported by
         paper/adam/notes/lit_adam_limit.md, Q4); (iii) lead H11: zero of the most-recent-occurrence sum, and its
         crude closed form.  Prints the ranges of Lambda where each is within 10 percent of the exact ratio, and
         Lambda*ln(p_eq/pi) against the H11 slope ln(1/b2)/2 (super-exponential collapse).
  eps    the same zero for eps in {1e-8, 1e-6, 1e-4}, Lambda down to 1e-5, compared with the floor guess
         p/pi ~ eps b S of H11 and with its Lambda -> 0 limit eps b S_eps, S_eps = sum_j w_j/(sqrt(u_j) + eps b).
  reddi  g = +1010 w.p. 0.01, -10 otherwise (mean +0.2): sign of phi(beta1, beta2) and the threshold in beta2.
  dyn    the actual Adam iteration on z (constant learning rate lr, 1000 chains, starts at p = pi and below p_eq)
         against the mean-field ODE dx/d(lr t) = -(1-p) phi(p), x = log(p/pi), integrated with the exact phi.
  dynpost  window means of the dyn runs against the ODE window means (removes the residual transient), and the
         extrapolation of the difference to lr -> 0.
Run from the repository root, e.g.  python3 adam/checks/n1_rare.py --part table,eps,reddi --workers 16
(about 1 minute on 16 cores; dyn about 4 minutes on 14 cores).  Every part is merged into adam/results/n1_rare.json
(re-read just before each write, atomic replace).  Deterministic except the dyn part (seeds fixed there).
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom

sys.path.insert(0, os.getcwd())
from adam.lab import meanfield as mf  # noqa: E402

OUT = "adam/results/n1_rare.json"
BETAS = [(0.0, 0.95), (0.0, 0.99), (0.9, 0.95), (0.9, 0.99), (0.9, 0.999), (0.95, 0.95)]
LAMS = [10, 5, 3, 2, 1, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.002, 0.001]
LAMS_FINE = sorted(set([float("%.6g" % 10 ** (-k / 10)) for k in range(-10, 31)] + [float(x) for x in LAMS]),
                   reverse=True)
BS = [8, 512]
EPSS = [1e-8, 1e-6, 1e-4]
LAMS_EPS = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 3e-5, 1e-5]


def save(key, value):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res[key] = value
    tmp = f"{OUT}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(res, f, separators=(",", ":"))
    os.replace(tmp, OUT)


# ------------------------------------------------------------------------------------------------ model
def rare_law(pi, b):
    """Atoms -K/b, K ~ Bin(b, pi), so that g = p + atom (frozen p)."""
    J = np.arange(b + 1)
    w = binom.pmf(J, b, pi)
    keep = w > 1e-24 * w.max()
    return mf.WeightedLaw(-J[keep] / b, w[keep], name=f"rare(pi={pi:.3g},b={b})")


def phi_p(law, p, b1, b2, eps):
    mu2 = law.moment(p, 2)
    thi = max(6.0, math.log(mu2 / ((1 - b2) * p * p)) + 4.0)
    return mf.phi_exact(law, p, b1, b2, eps=eps, thi=thi)


def c1(b1, b2):
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


def S_h11(b1, b2):
    return (1 - b1) / (math.sqrt(1 - b2) * (1 - b1 / math.sqrt(b2)))


def S_eps(b1, b2, eb):
    """sum_j w_j / (sqrt(u_j) + eps b): up-push of one isolated occurrence when eps > 0 (S_eps -> S as eps b -> 0)."""
    j = np.arange(int(60.0 / (1 - b1 + 1e-300)) + 60 if b1 > 0 else 1)
    w = (1 - b1) * b1**j
    u = (1 - b2) * b2**j
    return float(np.sum(w / (np.sqrt(u) + eb)))


def kar(L, b2):
    k = (1 - b2) / L
    return k / (2 * math.expm1(k / 2))


def h11_sum(a, L, b1, b2):
    J = int(math.ceil(60.0 / L)) + 10
    j = np.arange(J)
    w = (1 - b1) * b1**j if b1 > 0 else (j == 0).astype(float)
    u = (1 - b2) * b2**j
    pj = L * (1 - L) ** j
    return float(np.sum(pj * (a - w) / np.sqrt(a * a + u * (1 - 2 * a))))


def h11_zero(L, b1, b2):
    """Zero in a = b p of the most-recent-occurrence sum of H11, returned as p/pi = a/L (only for L < 0.5)."""
    if L >= 0.5:
        return float("nan")
    xs, _, _ = zero_log(lambda x: h11_sum(L * math.exp(x), L, b1, b2))
    return math.exp(xs) if np.isfinite(xs) else (0.0 if xs == float("-inf") else float("nan"))


def h11_crude(L, b1, b2):
    th = math.log(1 / b2) / (2 * L)
    return math.sqrt(1 - b2) / L * (L * S_h11(b1, b2)) ** th


def zero_log(fun, x0=0.0, step=1.0, xmin=-690.0, xmax=None):
    """Zero of fun(x), x = log(p/pi).  If fun(x0) > 0, walks down by doubling steps (fun < 0 expected far below) and
    checks 3 points below the zero for further sign changes; if fun(x0) < 0, walks up to xmax (p < 1).
    Returns (x*, n_sign_changes_seen_below, values)."""
    f0 = fun(x0)
    vals = [(x0, f0)]
    if f0 == 0:
        return x0, 0, vals
    if f0 < 0:
        if xmax is None:
            return float("nan"), 0, vals
        lo, hi, st = x0, min(x0 + 0.05, xmax), 0.05
        fh = fun(hi)
        vals.append((hi, fh))
        while fh < 0 and hi < xmax:
            lo, st = hi, 2 * st
            hi = min(xmax, hi + st)
            fh = fun(hi)
            vals.append((hi, fh))
        if fh < 0:
            return float("inf"), 0, vals
        return brentq(fun, lo, hi, xtol=1e-11, rtol=1e-13), 0, vals
    x_hi, x_lo, st = x0, x0 - step, step
    f_lo = fun(x_lo)
    vals.append((x_lo, f_lo))
    while f_lo > 0 and x_lo > xmin:
        x_hi = x_lo
        st *= 2
        x_lo = max(xmin, x_lo - st)
        f_lo = fun(x_lo)
        vals.append((x_lo, f_lo))
    if f_lo > 0:
        return float("-inf"), 0, vals
    xs = brentq(fun, x_lo, x_hi, xtol=1e-11, rtol=1e-13)
    extra = 0
    for d in (2.0, 8.0, 30.0):
        xx = max(xmin, xs - d)
        fx = fun(xx)
        vals.append((xx, fx))
        extra += fx > 0
    return xs, extra, vals


def task_root(args):
    L, b, b1, b2, eps = args
    pi = L / b
    if pi >= 1:
        return None
    t0 = time.time()
    law = rare_law(pi, b)
    fun = lambda x: phi_p(law, pi * math.exp(x), b1, b2, eps)  # noqa: E731
    xs, extra, vals = zero_log(fun, xmax=math.log((1 - 1e-9) / pi))
    ratio = math.exp(xs) if np.isfinite(xs) else (0.0 if xs == float("-inf") else float("nan"))
    return dict(L=L, b=b, pi=pi, b1=b1, b2=b2, eps=eps, ratio=ratio, log10_ratio=xs / math.log(10),
                phi_at_pi=vals[0][1], extra_sign_changes_below=int(extra), nevals=len(vals), sec=time.time() - t0)


# ------------------------------------------------------------------------------------------------ parts
def runs_within(Ls, ok):
    """Maximal runs of consecutive grid points (Ls descending) where ok is True, as (L_min, L_max) pairs."""
    out, cur = [], []
    for L, o in zip(Ls, ok):
        if o:
            cur.append(L)
        elif cur:
            out.append((min(cur), max(cur)))
            cur = []
    if cur:
        out.append((min(cur), max(cur)))
    return out


def part_table(pool):
    tasks = [(L, b, b1, b2, 0.0) for (b1, b2) in BETAS for b in BS for L in LAMS_FINE if L / b < 1]
    out = [r for r in pool.map(task_root, tasks, chunksize=1) if r is not None]
    Cg = {bb: mf.C_gauss(*bb)[0] for bb in BETAS}
    for r in out:
        b1, b2, L = r["b1"], r["b2"], r["L"]
        r["first_order"] = 1 - c1(b1, b2) / (2 * L)
        r["first_order_H2C"] = 1 - Cg[(b1, b2)] * (1 - 2 * r["pi"]) / L
        r["kar_periodic"] = kar(L, b2)
        r["h11_sum_zero"] = h11_zero(L, b1, b2)
        r["h11_crude"] = h11_crude(L, b1, b2) if L < 0.5 else float("nan")
        r["theta_h11"] = math.log(1 / b2) / (2 * L)
    APPROX = ["first_order", "first_order_H2C", "kar_periodic", "h11_sum_zero", "h11_crude"]
    ranges = {}
    for (b1, b2) in BETAS:
        print(f"\n(beta1, beta2) = ({b1}, {b2}); c = {c1(b1, b2):.5f}; C_gauss = {Cg[(b1, b2)]:.5f} "
              f"(c/2 = {c1(b1, b2) / 2:.5f}); S = {S_h11(b1, b2):.3f}; H11 slope ln(1/b2)/2 = "
              f"{math.log(1 / b2) / 2:.5f}")
        print(f"{'b pi':>7} | {'b=8':>10} {'b=512':>10} | {'1-c/2L':>9} {'1-C/L':>9} {'Kar per.':>9} "
              f"{'H11 sum':>10} {'H11 crude':>10} {'theta':>6} | {'L ln(r)':>8}")
        for L in LAMS:
            rr = {r["b"]: r for r in out if r["L"] == L and r["b1"] == b1 and r["b2"] == b2}
            if 512 not in rr:
                continue
            r = rr[512]
            r8 = f"{rr[8]['ratio']:10.4g}" if 8 in rr else f"{'-':>10}"
            lnr = L * math.log(r["ratio"]) if r["ratio"] > 0 else float("nan")
            print(f"{L:7.3g} | {r8} {r['ratio']:10.4g} | {r['first_order']:9.4f} {r['first_order_H2C']:9.4f} "
                  f"{r['kar_periodic']:9.4g} {r['h11_sum_zero']:10.4g} {r['h11_crude']:10.4g} {r['theta_h11']:6.2f}"
                  f" | {lnr:8.4f}" + ("  EXTRA SIGN CHANGE" if r["extra_sign_changes_below"] else ""))
        for b in BS:
            rows = sorted([r for r in out if r["b"] == b and r["b1"] == b1 and r["b2"] == b2], key=lambda r: -r["L"])
            Ls = [r["L"] for r in rows]
            key = f"{b1},{b2},{b}"
            ranges[key] = {}
            for A in APPROX:
                ok = [bool(np.isfinite(r[A]) and r["ratio"] > 0 and abs(r[A] / r["ratio"] - 1) <= 0.1) for r in rows]
                ranges[key][A] = runs_within(Ls, ok)
            # in log: |ln A - ln r| <= 0.1 |ln r| for the collapsed points (r < 0.5)
            for A in ("h11_sum_zero", "h11_crude", "kar_periodic"):
                ok = [bool(r["ratio"] > 0 and r["ratio"] < 0.5 and np.isfinite(r[A]) and r[A] > 0 and
                           abs(math.log(r[A]) - math.log(r["ratio"])) <= 0.1 * abs(math.log(r["ratio"])))
                      for r in rows]
                ranges[key][A + "_log10pc"] = runs_within(Ls, ok)
            # slope of L ln(r) against ln L on the collapsed points (theta >= 1)
            col = [r for r in rows if r["theta_h11"] >= 1 and r["ratio"] > 0]
            if len(col) >= 3:
                xx = np.log([r["L"] for r in col])
                yy = np.array([r["L"] * math.log(r["ratio"]) for r in col])
                ranges[key]["collapse_fit_slope"] = float(np.polyfit(xx, yy, 1)[0])
                ranges[key]["collapse_fit_points"] = [r["L"] for r in col]
            print(f"  b = {b}: within 10% of p_eq/pi on (grid of 0.1 decade): " + "; ".join(
                f"{A}: {['[%.3g, %.3g]' % rr_ for rr_ in ranges[key][A]]}" for A in APPROX))
            print(f"          ln within 10% (collapsed points): " + "; ".join(
                f"{A}: {['[%.3g, %.3g]' % rr_ for rr_ in ranges[key][A + '_log10pc']]}"
                for A in ("h11_sum_zero", "h11_crude", "kar_periodic")) +
                  (f"; fitted d(L ln r)/d ln L = {ranges[key]['collapse_fit_slope']:.4f} on {len(col)} points"
                   if "collapse_fit_slope" in ranges[key] else ""))
    return out, ranges


def part_eps(pool):
    tasks = [(L, b, b1, b2, eps) for (b1, b2) in BETAS for b in BS for L in LAMS_EPS for eps in EPSS if L / b < 1]
    out = [r for r in pool.map(task_root, tasks, chunksize=1) if r is not None]
    for r in out:
        r["floor_guess_eps_b_S"] = r["eps"] * r["b"] * S_h11(r["b1"], r["b2"])
        r["floor_limit_eps_b_Seps"] = r["eps"] * r["b"] * S_eps(r["b1"], r["b2"], r["eps"] * r["b"])
    for (b1, b2) in BETAS:
        print(f"\n(beta1, beta2) = ({b1}, {b2}), S = {S_h11(b1, b2):.3f}: p_eq/pi with eps > 0 "
              f"[floor guess eps b S | limit eps b S_eps]")
        for b in BS:
            print(f"  b = {b}: " + "  ".join(
                f"eps={e:g} [{e * b * S_h11(b1, b2):.3g} | {e * b * S_eps(b1, b2, e * b):.3g}]" for e in EPSS))
            for L in LAMS_EPS:
                rs = {r["eps"]: r for r in out if r["L"] == L and r["b"] == b and r["b1"] == b1 and r["b2"] == b2}
                print(f"    b pi = {L:7.3g}: " + "  ".join(f"{rs[e]['ratio']:11.4g}" for e in EPSS if e in rs))
    return out


def part_reddi():
    law = mf.WeightedLaw([1010.0, -10.0], [0.01, 0.99], name="reddi")
    out = dict(scan=[], thresholds={})
    for b1 in (0.0, 0.9):
        b2s = [x for x in (0.5, 0.82, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999) if b1**2 < x]
        for b2 in b2s:
            ph = mf.phi_exact(law, 0.0, b1, b2)
            out["scan"].append(dict(b1=b1, b2=b2, phi=ph))
            print(f"reddi b1={b1} b2={b2}: phi = {ph:+.6f} ({'WRONG sign' if ph < 0 else 'right sign'})", flush=True)
        f = lambda y: mf.phi_exact(law, 0.0, b1, 1 - math.exp(y))  # noqa: E731  (y = log(1-b2))
        lo, hi = math.log(1e-5), math.log(1 - max(b1**2 + 1e-3, 0.5))
        if f(lo) * f(hi) < 0:
            y = brentq(f, lo, hi, xtol=1e-12)
            out["thresholds"][str(b1)] = 1 - math.exp(y)
            print(f"reddi b1={b1}: phi < 0 (Adam moves the wrong way) iff beta2 < {1 - math.exp(y):.6f}", flush=True)
        else:
            out["thresholds"][str(b1)] = None
            print(f"reddi b1={b1}: no sign change on beta2 in [{1 - math.exp(hi):.4f}, {1 - 1e-5}]", flush=True)
    out["sign_descent"] = 0.01 - 0.99   # beta1 = beta2 = 0: E sign g
    return out


# ------------------------------------------------------------------------------------------------ dynamics
DYN_CASES = [(0.9, 0.99, 64, 0.05, (1e-3, 3e-4)),          # mild: p_eq/pi ~ 0.91
             (0.9, 0.95, 64, 0.02, (1e-3, 3e-4)),          # intermediate: ~ 0.15
             (0.0, 0.95, 64, 0.01, (2e-3, 1e-3, 5e-4))]    # collapsed: ~ 2.4e-3
DYN_MAX_STEPS = 1_500_000
DYN_CHAINS = 1000


def dyn_prepare(case):
    b1, b2, b, L, lrs = case
    pi = L / b
    law = rare_law(pi, b)
    fun = lambda x: phi_p(law, pi * math.exp(x), b1, b2, 0.0)  # noqa: E731
    xeq, extra, _ = zero_log(fun)
    xg = np.linspace(xeq - 2.0, 0.3, 116)
    ph = np.array([fun(x) for x in xg])
    d = 1e-3
    slope = (fun(xeq + d) - fun(xeq - d)) / (2 * d) * (1 - pi * math.exp(xeq))
    return dict(b1=b1, b2=b2, b=b, L=L, pi=pi, lrs=list(lrs), xeq=xeq, extra=int(extra), xg=xg.tolist(),
                ph=ph.tolist(), slope=slope)


def ode_tau(prep, x0, tau_max):
    """x(tau), tau = lr t, for dx/dtau = -(1 - pi e^x) phi(pi e^x); RK4 on the tabulated phi (linear interp),
    at most 20000 steps (|dx/dtau| <= 1 and the phi table has spacing 0.02 in x)."""
    xg, ph, pi = np.array(prep["xg"]), np.array(prep["ph"]), prep["pi"]
    dtau = max(0.002, min(0.02, tau_max / 20000))

    def F(x):
        return -(1 - pi * math.exp(x)) * float(np.interp(x, xg, ph))
    n = int(math.ceil(tau_max / dtau))
    xs = np.empty(n + 1)
    xs[0] = x = x0
    for i in range(n):
        k1 = F(x)
        k2 = F(x + 0.5 * dtau * k1)
        k3 = F(x + 0.5 * dtau * k2)
        k4 = F(x + dtau * k3)
        x += dtau * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        xs[i + 1] = x
    return dtau * np.arange(n + 1), xs


def dyn_task(args):
    b1, b2, b, L, lr, x0, steps, window, seed = args
    pi = L / b
    rng = np.random.default_rng(seed)
    p0 = pi * math.exp(x0)
    z = np.full(DYN_CHAINS, math.log(p0 / (1 - p0)))
    m = np.zeros(DYN_CHAINS)
    v = np.full(DYN_CHAINS, pi * (1 - pi) / b)
    rec = sorted(set(np.unique(np.geomspace(10, steps, 50).astype(int)).tolist() +
                     np.linspace(steps / 60, steps, 60).astype(int).tolist()))
    ri, out_t, med, q1, q3, mean = 0, [], [], [], [], []
    acc = np.zeros(DYN_CHAINS)
    t0 = time.time()
    for t in range(1, steps + 1):
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - rng.binomial(b, pi, DYN_CHAINS) / b
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * g * g
        z -= lr * m / np.sqrt(v)
        if t > steps - window:
            acc += np.log(p / pi)          # x at the start of step t
        if ri < len(rec) and t == rec[ri]:
            x = np.log(1.0 / (1.0 + np.exp(-z)) / pi)
            a, md, c = np.percentile(x, [25, 50, 75])
            out_t.append(t)
            med.append(float(md))
            q1.append(float(a))
            q3.append(float(c))
            mean.append(float(x.mean()))
            ri += 1
    per = acc / window
    return dict(b1=b1, b2=b2, b=b, L=L, lr=lr, x0=x0, steps=steps, window=window, seed=seed, nchains=DYN_CHAINS,
                t=out_t, median=med, q1=q1, q3=q3, mean=mean, window_mean=float(per.mean()),
                window_se=float(per.std(ddof=1) / math.sqrt(DYN_CHAINS)), window_median=float(np.median(per)),
                sec=time.time() - t0)


def part_dyn(pool):
    preps = pool.map(dyn_prepare, DYN_CASES, chunksize=1)
    tasks, meta = [], []
    for ci, prep in enumerate(preps):
        xeq, slope = prep["xeq"], prep["slope"]
        for start in ("pi", "below"):
            x0 = 0.0 if start == "pi" else xeq - 1.0
            tau_max = 12.0 / slope + 2.0 * abs(x0 - xeq) / max(1e-12, abs(np.interp(x0, prep["xg"], prep["ph"])))
            taus, xs = ode_tau(prep, x0, tau_max)
            near = np.nonzero(np.abs(xs - xeq) < 0.05)[0]
            tau_arr = float(taus[near[0]]) if len(near) else float(tau_max)
            for k, lr in enumerate(prep["lrs"]):
                steps = int(min(DYN_MAX_STEPS, (tau_arr + 4.0 / slope) / lr))
                window = int(min(steps // 2, 2.0 / (slope * lr)))
                tasks.append((prep["b1"], prep["b2"], prep["b"], prep["L"], lr, x0, steps, window,
                              1000 + 10 * ci + 2 * k + (start == "below")))
                meta.append(dict(case=ci, start=start, tau_arr=tau_arr, taus=taus, xs=xs))
    sims = pool.map(dyn_task, tasks, chunksize=1)
    out = dict(cases=[{k: v for k, v in p.items() if k not in ("xg", "ph")} for p in preps], runs=[])
    for prep in preps:
        print(f"dyn case b1={prep['b1']} b2={prep['b2']} b={prep['b']} b pi={prep['L']}: predicted x_eq = "
              f"ln(p_eq/pi) = {prep['xeq']:+.4f} (p_eq/pi = {math.exp(prep['xeq']):.4g}); relaxation rate at x_eq "
              f"(1-p) dphi/dx = {prep['slope']:.4g} per unit of lr*t", flush=True)
    for sim, mt in zip(sims, meta):
        prep = preps[mt["case"]]
        lr = sim["lr"]
        tt = np.array(sim["t"])
        xo = np.interp(tt * lr, mt["taus"], mt["xs"])
        dev = np.array(sim["median"]) - xo
        k = int(np.nonzero(tt >= 0.05 * sim["steps"])[0][0])    # mean speed over the first 5 percent of the run
        speed_sim = (sim["mean"][k] - sim["x0"]) / (tt[k] * lr)
        speed_mf = (xo[k] - sim["x0"]) / (tt[k] * lr)
        sim["ode_at_t"] = xo.tolist()
        sim["max_abs_median_minus_ode"] = float(np.abs(dev).max())
        sim["initial_speed_sim_per_lr"] = float(speed_sim)
        sim["initial_speed_meanfield_per_lr"] = speed_mf
        sim["xeq"] = prep["xeq"]
        sim["start"] = mt["start"]
        sim["tau_arrival_ode"] = mt["tau_arr"]
        out["runs"].append(sim)
        print(f"  lr={lr:g} start={mt['start']:5s} (x0={sim['x0']:+.3f}) {sim['steps']} steps: window "
              f"({sim['window']} steps) mean x = {sim['window_mean']:+.4f} +- {sim['window_se']:.4f} (median "
              f"{sim['window_median']:+.4f}) vs x_eq {prep['xeq']:+.4f}; max |median - ODE| = "
              f"{sim['max_abs_median_minus_ode']:.3f}; mean speed dx/d(lr t): sim {speed_sim:+.4f}, mean-field ODE "
              f"{speed_mf:+.4f} (over t <= {tt[k]}); ODE arrival (|x-x_eq|<0.05) at lr t = {mt['tau_arr']:.1f}"
              f" ({sim['sec']:.0f} s)", flush=True)
        for i in range(0, len(tt), max(1, len(tt) // 8)):
            print(f"      t={tt[i]:8d}: sim median {sim['median'][i]:+.3f} [IQR {sim['q1'][i]:+.3f}, "
                  f"{sim['q3'][i]:+.3f}]  ODE {xo[i]:+.3f}")
    return out


def part_dynpost(pool):
    """Transient-corrected comparison of the dyn runs: each run's window mean of x against the window mean of the ODE
    solution started at the same point (same window), then a linear extrapolation in lr per (case, start)."""
    dyn = json.load(open(OUT))["dyn"]
    preps = pool.map(dyn_prepare, DYN_CASES, chunksize=1)
    rows = []
    for run in dyn["runs"]:
        ci = [i for i, c in enumerate(DYN_CASES) if c[0] == run["b1"] and c[1] == run["b2"] and c[3] == run["L"]][0]
        prep = preps[ci]
        lr, steps, window = run["lr"], run["steps"], run["window"]
        taus, xs = ode_tau(prep, run["x0"], steps * lr)
        sel = taus > (steps - window) * lr
        ode_win = float(xs[sel].mean())
        d = run["window_mean"] - ode_win
        rows.append(dict(case=ci, b1=run["b1"], b2=run["b2"], L=run["L"], start=run["start"], lr=lr, steps=steps,
                         window=window, xeq=prep["xeq"], sim_window_mean=run["window_mean"], se=run["window_se"],
                         ode_window_mean=ode_win, sim_minus_ode=d, z=d / run["window_se"],
                         sim_minus_xeq=run["window_mean"] - prep["xeq"]))
        print(f"dynpost b1={run['b1']} b2={run['b2']} b pi={run['L']} start={run['start']:5s} lr={lr:g}: window mean "
              f"x sim {run['window_mean']:+.4f} +- {run['window_se']:.4f}, ODE {ode_win:+.4f} (x_eq "
              f"{prep['xeq']:+.4f}): sim - ODE = {d:+.4f} (z = {d / run['window_se']:+.2f})", flush=True)
    extrap = []
    for ci in range(len(DYN_CASES)):
        for start in ("pi", "below"):
            rr = [r for r in rows if r["case"] == ci and r["start"] == start]
            lrs = np.array([r["lr"] for r in rr])
            ds = np.array([r["sim_minus_ode"] for r in rr])
            ws = 1 / np.array([r["se"] for r in rr]) ** 2
            A = np.vstack([np.ones_like(lrs), lrs]).T
            cov = np.linalg.inv(A.T @ (A * ws[:, None]))
            coef = cov @ (A.T @ (ws * ds))
            e = dict(case=ci, start=start, lrs=lrs.tolist(), intercept=float(coef[0]),
                     intercept_se=float(math.sqrt(cov[0, 0])), slope=float(coef[1]))
            extrap.append(e)
            print(f"dynpost case {ci} start={start}: (sim - ODE) extrapolated to lr -> 0: {e['intercept']:+.4f} +- "
                  f"{e['intercept_se']:.4f} (slope {e['slope']:+.1f} per unit lr; lrs {lrs.tolist()})", flush=True)
    return dict(rows=rows, extrapolation=extrap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="table,eps,reddi,dyn")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    parts = a.part.split(",")
    with Pool(a.workers) as pool:
        if "table" in parts:
            tab, ranges = part_table(pool)
            save("table", tab)
            save("table_ranges_10pc", ranges)
        if "eps" in parts:
            save("eps", part_eps(pool))
        if "dyn" in parts:
            save("dyn", part_dyn(pool))
        if "dynpost" in parts:
            save("dyn_post", part_dynpost(pool))
    if "reddi" in parts:
        save("reddi", part_reddi())
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
