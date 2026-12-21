"""N1 check 2: rare events (H8, lead H11), the Reddi et al. counterexample, and a dynamic check.

Model of H8: one logit z, p = sigmoid(z), per-sample gradient p - y with y ~ Bernoulli(pi), batch b: the minibatch
gradient is g = p - K/b, K ~ Bin(b, pi).  Lambda = b pi.  Adam's stationary mean field at the frozen p is
phi(p) = E[m/(sqrt(v)+eps)] (exact evaluator adam/lab/meanfield.py, lead H9 and its eps > 0 kernel), computed with
atoms g = p - K/b directly (no cancellation when p << pi).  p_eq = the zero of phi in (0, pi) (phi(0+) < 0 < phi(pi)
when Lambda is small); every bracket is checked for further sign changes below the zero.

Parts (--part):
  table  p_eq/pi for eps = 0, Lambda from 10 to 0.001, six (beta1, beta2), b in {8, 512}; compared with
         (i) 1 - c/(2 Lambda), c = (1-b1)(1-b2)/(1-b1 b2), and (i') 1 - C(b1,b2)(1-2 pi)/Lambda with the Gaussian
         constant C of H2 (meanfield.C_gauss); (ii) Kar's periodic-arrival formula kappa/(2(exp(kappa/2)-1)),
         kappa = (1-b2)/Lambda; (iii) lead H11: zero of the most-recent-occurrence sum, and its crude closed form.
  eps    the same zero for eps in {1e-8, 1e-6, 1e-4}, compared with the floor guess p/pi ~ eps b S of H11.
  reddi  g = +1010 w.p. 0.01, -10 otherwise (mean +0.2): sign of phi(beta1, beta2) and the threshold in beta2.
  dyn    the actual Adam iteration on z (constant learning rate, from p = pi, many chains) against the mean-field
         ODE dz/dt = -lr phi(p) integrated with the exact phi.
Run from the repository root, e.g.  python3 adam/checks/n1_rare.py --part all --workers 2
Writes adam/results/n1_rare.json (parts are merged into the existing file).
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
BS = [8, 512]
EPSS = [1e-8, 1e-6, 1e-4]
LAMS_EPS = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]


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


def zero_log(fun, x0=0.0, step=1.0, xmin=-690.0):
    """Zero of fun(x) (x = log(p/pi)), with fun(0) > 0 expected and fun < 0 far below.  Walks down by doubling steps;
    returns (x*, n_sign_changes_seen, values) after checking 3 points below x* for further sign changes."""
    f0 = fun(x0)
    vals = [(x0, f0)]
    if f0 <= 0:
        return float("nan"), 0, vals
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
    xs = brentq(fun, x_lo, x_hi, xtol=1e-9, rtol=1e-12)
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
    xs, extra, vals = zero_log(fun)
    return dict(L=L, b=b, pi=pi, b1=b1, b2=b2, eps=eps, ratio=math.exp(xs) if np.isfinite(xs) else
                (0.0 if xs == float("-inf") else float("nan")), log10_ratio=xs / math.log(10),
                phi_at_pi=vals[0][1], extra_sign_changes_below=int(extra), nevals=len(vals), sec=time.time() - t0)


# ------------------------------------------------------------------------------------------------ parts
def part_table(pool):
    tasks = [(L, b, b1, b2, 0.0) for (b1, b2) in BETAS for b in BS for L in LAMS if L / b < 1]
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
    for (b1, b2) in BETAS:
        print(f"\n(beta1, beta2) = ({b1}, {b2}); c = {c1(b1, b2):.5f}; C_gauss = {Cg[(b1, b2)]:.5f} "
              f"(c/2 = {c1(b1, b2) / 2:.5f}); S = {S_h11(b1, b2):.3f}")
        print(f"{'b pi':>7} | {'b=8':>10} {'b=512':>10} | {'1-c/2L':>9} {'1-C/L':>9} {'Kar per.':>9} "
              f"{'H11 sum':>10} {'H11 crude':>10} {'theta':>6}")
        for L in LAMS:
            rr = {r["b"]: r for r in out if r["L"] == L and r["b1"] == b1 and r["b2"] == b2}
            if 512 not in rr:
                continue
            r = rr[512]
            r8 = f"{rr[8]['ratio']:10.4g}" if 8 in rr else f"{'-':>10}"
            print(f"{L:7.3g} | {r8} {r['ratio']:10.4g} | {r['first_order']:9.4f} {r['first_order_H2C']:9.4f} "
                  f"{r['kar_periodic']:9.4g} {r['h11_sum_zero']:10.4g} {r['h11_crude']:10.4g} {r['theta_h11']:6.2f}"
                  + ("  EXTRA SIGN CHANGE" if r["extra_sign_changes_below"] else ""))
    return out


def part_eps(pool):
    tasks = [(L, b, b1, b2, eps) for (b1, b2) in BETAS for b in BS for L in LAMS_EPS for eps in EPSS if L / b < 1]
    out = [r for r in pool.map(task_root, tasks, chunksize=1) if r is not None]
    for r in out:
        r["floor_guess_eps_b_S"] = r["eps"] * r["b"] * S_h11(r["b1"], r["b2"])
    for (b1, b2) in BETAS:
        print(f"\n(beta1, beta2) = ({b1}, {b2}), S = {S_h11(b1, b2):.3f}: p_eq/pi with eps > 0 "
              f"[floor guess eps b S in brackets]")
        for b in BS:
            print(f"  b = {b}: " + "  ".join(f"eps={e:g} [{e * b * S_h11(b1, b2):.2g}]" for e in EPSS))
            for L in LAMS_EPS:
                rs = {r["eps"]: r for r in out if r["L"] == L and r["b"] == b and r["b1"] == b1 and r["b2"] == b2}
                print(f"    b pi = {L:6.3g}: " + "  ".join(f"{rs[e]['ratio']:10.4g}" for e in EPSS if e in rs))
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
            y = brentq(f, lo, hi, xtol=1e-10)
            out["thresholds"][str(b1)] = 1 - math.exp(y)
            print(f"reddi b1={b1}: phi < 0 (Adam moves the wrong way) iff beta2 < {1 - math.exp(y):.6f}", flush=True)
        else:
            out["thresholds"][str(b1)] = None
            print(f"reddi b1={b1}: no sign change on beta2 in [{1 - math.exp(hi):.4f}, {1 - 1e-5}]", flush=True)
    # sign-descent reference (beta1 = beta2 = 0): E sign g = 0.01 - 0.99
    out["sign_descent"] = 0.01 - 0.99
    return out


def adam_logit_sim(pi, b, b1, b2, eps, lr, steps, nchains, seed, nrec=60):
    rng = np.random.default_rng(seed)
    z = np.full(nchains, math.log(pi / (1 - pi)))
    m = np.zeros(nchains)
    v = np.full(nchains, pi * (1 - pi) / b)
    rec_t, rec_med, rec_q1, rec_q3, rec_meanlog = [], [], [], [], []
    every = max(1, steps // nrec)
    for t in range(1, steps + 1):
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - rng.binomial(b, pi, nchains) / b
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        z -= lr * m / (np.sqrt(v) + eps)
        if t % every == 0:
            lp = np.log(1.0 / (1.0 + np.exp(-z)) / pi)
            rec_t.append(t)
            q1, md, q3 = np.percentile(lp, [25, 50, 75])
            rec_med.append(md)
            rec_q1.append(q1)
            rec_q3.append(q3)
            rec_meanlog.append(float(lp.mean()))
    return dict(t=rec_t, median_log_ratio=rec_med, q1=rec_q1, q3=rec_q3, mean_log_ratio=rec_meanlog)


def ode_traj(pi, b, b1, b2, eps, lr, steps, x_eq):
    """Mean-field ODE in x = log(p/pi): dx/dt = -lr (1-p) phi(p); phi tabulated on a grid of x, linear interp."""
    law = rare_law(pi, b)
    xg = np.linspace(min(x_eq - 1.0, -0.5), 0.5, 80)
    ph = np.array([phi_p(law, pi * math.exp(x), b1, b2, eps) for x in xg])
    x, tt, xs = 0.0, 0, []
    dt = max(1, int(0.02 / lr))
    rec = []
    while tt <= steps:
        rec.append((tt, x))
        f = np.interp(x, xg, ph)
        x -= lr * dt * (1 - pi * math.exp(x)) * f
        tt += dt
    return dict(t=[r[0] for r in rec], x=[r[1] for r in rec], phi_at_pi=float(np.interp(0.0, xg, ph)))


def part_dyn(table):
    cases = [(0.9, 0.99, 64, 0.05, 1e-3), (0.9, 0.99, 64, 0.05, 3e-4), (0.0, 0.95, 64, 0.05, 1e-3)]
    out = []
    for (b1, b2, b, L, lr) in cases:
        pi = L / b
        xeq = None
        for r in table:
            if r["b1"] == b1 and r["b2"] == b2 and r["b"] == b and r["L"] == L and r["eps"] == 0.0:
                xeq = math.log(r["ratio"])
        if xeq is None:
            law = rare_law(pi, b)
            xeq, _, _ = zero_log(lambda x: phi_p(law, pi * math.exp(x), b1, b2, 0.0))
        steps = int(min(4e5, max(2e4, 3.0 * (abs(xeq) + 3.0) / lr)))
        t0 = time.time()
        sim = adam_logit_sim(pi, b, b1, b2, 0.0, lr, steps, nchains=1000, seed=7)
        ode = ode_traj(pi, b, b1, b2, 0.0, lr, steps, xeq)
        tail = np.array(sim["median_log_ratio"][-10:])
        res = dict(b1=b1, b2=b2, b=b, L=L, pi=pi, lr=lr, steps=steps, nchains=1000, x_eq=xeq, sim=sim, ode=ode,
                   sim_final_median_log_ratio=float(tail.mean()), sec=time.time() - t0)
        # initial speed (first 5% of the run) in units of lr per step
        k = max(1, len(sim["t"]) // 20)
        res["sim_initial_speed_per_lr"] = sim["median_log_ratio"][k - 1] / (sim["t"][k - 1] * lr)
        res["ode_initial_speed_per_lr"] = -ode["phi_at_pi"] * (1 - pi)
        out.append(res)
        print(f"dyn b1={b1} b2={b2} b={b} b pi={L} lr={lr}: predicted log(p_eq/pi) = {xeq:+.3f}; simulated median "
              f"over the last 10 records = {tail.mean():+.3f} (IQR at end [{sim['q1'][-1]:+.3f}, {sim['q3'][-1]:+.3f}]);"
              f" initial speed d log p/dt / lr: sim {res['sim_initial_speed_per_lr']:+.3f}, mean field "
              f"{res['ode_initial_speed_per_lr']:+.3f}; {steps} steps ({res['sec']:.0f} s)", flush=True)
        for i in range(0, len(sim["t"]), max(1, len(sim["t"]) // 8)):
            tt = sim["t"][i]
            xo = float(np.interp(tt, ode["t"], ode["x"]))
            print(f"    t={tt:7d}: sim median log(p/pi) = {sim['median_log_ratio'][i]:+.3f}   ODE = {xo:+.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    parts = ["table", "eps", "reddi", "dyn"] if a.part == "all" else a.part.split(",")
    with Pool(a.workers) as pool:
        if "table" in parts:
            res["table"] = part_table(pool)
            json.dump(res, open(OUT, "w"), indent=1)
        if "eps" in parts:
            res["eps"] = part_eps(pool)
            json.dump(res, open(OUT, "w"), indent=1)
    if "reddi" in parts:
        res["reddi"] = part_reddi()
        json.dump(res, open(OUT, "w"), indent=1)
    if "dyn" in parts:
        res["dyn"] = part_dyn(res.get("table", []))
        json.dump(res, open(OUT, "w"), indent=1)
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
