"""Complementary run "wor": does the weight sqrt(2) survive sampling WITHOUT replacement?  (dimension one, polar = sign)

Statements under test (math_review.md, point 7 (c); Proposition prop:worclass), with p = b/n and g = kappa_3/6:
  S1  Muon's first-order zero becomes (1 - 2p) g/b;
  S2  for two nested batches (2b distinct samples, two halves) the weight that cancels the first order is
      alpha_n = sqrt2 (1-2p)^(3/2) / ((1-4p) (1-p)^(1/2));
  S3  with the weight sqrt2 the zero of the corrected field is about -(3/2) g/n, independent of b.

Design, fixed before any result.
  Population: n values of Exp(1) - 1 drawn once (seed [20261210, 1000003, n]), centred and scaled to variance 1 (1/n
  normalization); kappa_3, kappa_4, kappa_5 are the population's own cumulants.  n in {2000, 200}, b in {4, 8, 16, 32}.
  Samplings: "wr" 2b indices i.i.d. uniform; "wor" 2b distinct indices (partial Fisher-Yates on a persistent
  permutation per chunk row: an exact uniform ordered sample whatever the starting permutation), halves of b.
  One replication = S nested pairs (m1, m2, mbar = (m1 + m2)/2), common random numbers for all fields:
      Phi_b(G)  = 1 - 2 F_b(-G)   (empirical law of m1 and m2 pooled, 2S values),   Phi_2b(G) = 1 - 2 F_2b(-G),
      corrected fields  a Phi_2b - Phi_b  for a in {sqrt2, alpha_n, 2}.
  The empirical fields are step functions, evaluated exactly on the sorted samples; each zero is found by bisection
  on [-1/sqrt b, 1/sqrt b] for three tolerances (1e-6, 1e-9, 1e-12): the reported zero is the last one, the
  differences are the stability check.  Also recorded: Phi_b(0), Phi_2b(0) (their ratio is the weight for which
  G = 0 is a zero), central-difference slopes, and the moments of the batch means (exact values known: sampler check).
  Standard errors: over independent replications (seed [20261210, sampling, n, b, replication]).

Usage:  python3 extra/x_wor.py --workers 8 [--reps 32] [--scale 1.0] [--finalize] [--selftest]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import x_common as xc
from x_common import SQ2

NAME = "wor"
SEED = 20261210
NS = (2000, 200)
BS = (8, 4, 16, 32)                       # b = 8 first (the case quoted in the note)
SAMP_ID = {"wr": 0, "wor": 1}
TOLS = (1e-6, 1e-9, 1e-12)
CHUNK = 2048
FIELDS = ("muon_b", "muon_2b", "sqrt2", "alpha", "naive")
# pairs per replication, set from the measured unit costs (see the section file); multiples of CHUNK
S_REP = {("wor", 2000): 2048 * 2048, ("wr", 2000): 2048 * 2048, ("wor", 200): 2048 * 1024, ("wr", 200): 2048 * 1024}
NAIVE = (SQ2 - 1.0) / (2.0 * SQ2 - 1.0)


def population(n):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1000003, n]))
    x = rng.exponential(1.0, n) - 1.0
    z = (x - x.mean()) / x.std()
    k3 = float((z ** 3).mean())
    k4 = float((z ** 4).mean() - 3.0)
    k5 = float((z ** 5).mean() - 10.0 * k3)
    return z, {"k3": k3, "k4": k4, "k5": k5, "zmin": float(z.min()), "zmax": float(z.max())}


def alpha_n(b, n):
    p = b / n
    return SQ2 * (1 - 2 * p) ** 1.5 / ((1 - 4 * p) * np.sqrt(1 - p))


def first_order(samp, n, b, g, a=None, which=None):
    """First-order zeros from prop:worclass (p = 0 with replacement): slope_b ~ sqrt(b/(1-p)), zero (1-2p) g/b."""
    p = b / n if samp == "wor" else 0.0
    s1, z1 = np.sqrt(b / (1 - p)), (1 - 2 * p) * g / b
    s2, z2 = np.sqrt(2 * b / (1 - 2 * p)), (1 - 4 * p) * g / (2 * b)
    if which == "muon_b":
        return z1
    if which == "muon_2b":
        return z2
    return (a * s2 * z2 - s1 * z1) / (a * s2 - s1)


def draw(rng, z, b, S, samp, keep_idx=False):
    """Sums of the two halves of S nested batches. Returns (s1, s2[, idx])."""
    n = len(z)
    assert S % CHUNK == 0
    s1 = np.empty(S)
    s2 = np.empty(S)
    idx_all = np.empty((S, 2 * b), dtype=np.int64) if keep_idx else None
    if samp == "wr":
        for c in range(S // CHUNK):
            idx = rng.integers(0, n, (CHUNK, 2 * b))
            v = z[idx]
            sl = slice(c * CHUNK, (c + 1) * CHUNK)
            s1[sl] = v[:, :b].sum(1)
            s2[sl] = v[:, b:].sum(1)
            if keep_idx:
                idx_all[sl] = idx
        return (s1, s2, idx_all) if keep_idx else (s1, s2)
    perm = np.tile(np.arange(n, dtype=np.int16), CHUNK)       # one permutation per chunk row, never reset
    off = np.arange(CHUNK, dtype=np.int64) * n
    for c in range(S // CHUNK):
        acc = np.zeros((2, CHUNK))
        sl = slice(c * CHUNK, (c + 1) * CHUNK)
        for j in range(2 * b):
            pj = off + j
            pk = off + rng.integers(j, n, CHUNK)
            a = perm[pj]
            e = perm[pk]
            perm[pj] = e
            perm[pk] = a                                       # if pk == pj then a == e: no change
            acc[0 if j < b else 1] += z[e]
            if keep_idx:
                idx_all[sl, j] = e
        s1[sl] = acc[0]
        s2[sl] = acc[1]
    return (s1, s2, idx_all) if keep_idx else (s1, s2)


def bisect(h, c, tol):
    lo, hi = -c, c
    if not (h(lo) < 0.0 < h(hi)):
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if h(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def task(args):
    samp, n, b, rep, S = args
    t0 = time.time()
    z, _ = population(n)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, SAMP_ID[samp], n, b, rep]))
    s1, s2 = draw(rng, z, b, S, samp)
    m1, m2 = s1 / b, s2 / b
    mb = 0.5 * (m1 + m2)
    mom = {"var_b": float(0.5 * ((m1 * m1).mean() + (m2 * m2).mean())), "cov12": float((m1 * m2).mean()),
           "mu3_b": float(0.5 * ((m1 ** 3).mean() + (m2 ** 3).mean())), "mu3_2b": float((mb ** 3).mean()),
           "mean_b": float(0.5 * (m1.mean() + m2.mean()))}
    del s1, s2
    m1.sort(); m2.sort(); mb.sort()

    def hb(G):
        return 1.0 - (np.searchsorted(m1, -G) + np.searchsorted(m2, -G)) / float(S)

    def h2(G):
        return 1.0 - 2.0 * np.searchsorted(mb, -G) / float(S)

    al = alpha_n(b, n)
    fields = {"muon_b": hb, "muon_2b": h2, "sqrt2": lambda G: SQ2 * h2(G) - hb(G),
              "alpha": lambda G: al * h2(G) - hb(G), "naive": lambda G: 2.0 * h2(G) - hb(G)}
    c = 1.0 / np.sqrt(b)
    eps = 0.05 / np.sqrt(b)
    out = {"samp": samp, "n": n, "b": b, "rep": rep, "S": S, "mom": mom,
           "phi_b0": hb(0.0), "phi_2b0": h2(0.0),
           "slope_b": (hb(eps) - hb(-eps)) / (2 * eps), "slope_2b": (h2(eps) - h2(-eps)) / (2 * eps),
           "zeros": {f: [bisect(h, c, tol) for tol in TOLS] for f, h in fields.items()}}
    out["secs"] = time.time() - t0
    return out


def plan(reps, scale):
    tasks = []
    for rep in range(reps):                                   # round-robin: a killed job keeps every case
        for n in NS:
            for samp in ("wor", "wr"):
                for b in BS:
                    S = max(CHUNK, int(S_REP[(samp, n)] * scale) // CHUNK * CHUNK)
                    tasks.append((samp, n, b, rep, S))
    return tasks


# ----------------------------------------------------------------------------------------------------------------------
def combine(vals, ses, w):
    """Weighted mean of independent estimates with a-priori weights; chi2 of homogeneity around it."""
    vals, ses, w = map(np.asarray, (vals, ses, w))
    m = float((w * vals).sum() / w.sum())
    se = float(np.sqrt((w * w * ses * ses).sum()) / w.sum())
    chi2 = float((((vals - m) / ses) ** 2).sum())
    return {"value": m, "se": se, "chi2": chi2, "dof": int(len(vals) - 1), "cases": int(len(vals))}


def finalize(wall=None, lines=f"{NAME}_lines.jsonl", tag=NAME, jobs=None):
    rows = xc.read_lines(lines)
    seen, by = set(), {}
    for r in rows:
        k = (r["samp"], r["n"], r["b"], r["rep"])
        if k in seen:
            continue
        seen.add(k)
        by.setdefault((r["samp"], r["n"], r["b"]), []).append(r)
    pops = {n: population(n)[1] for n in NS}
    cases = {}
    for (samp, n, b), rs in sorted(by.items()):
        R = len(rs)
        if R < 2:
            continue
        g = pops[n]["k3"] / 6.0
        p = b / n
        al = alpha_n(b, n)
        Z = {f: np.array([r["zeros"][f][-1] for r in rs]) for f in FIELDS}
        c = {"samp": samp, "n": n, "b": b, "reps": R, "S_rep": rs[0]["S"], "pairs": int(sum(r["S"] for r in rs)),
             "core_seconds": float(sum(r["secs"] for r in rs)), "alpha_n": float(al), "p": p,
             "nan": {f: int(np.isnan(Z[f]).sum()) for f in FIELDS}}
        c["zero"], c["pred1"], c["over_pred1"], c["tol_shift"] = {}, {}, {}, {}
        weights = {"sqrt2": SQ2, "alpha": al, "naive": 2.0}
        for f in FIELDS:
            m, se = xc.mean_se(Z[f])
            pr = first_order(samp, n, b, g, a=weights.get(f), which=f if f.startswith("muon") else None)
            c["zero"][f] = [float(m), float(se)]
            c["pred1"][f] = float(pr)
            c["over_pred1"][f] = [float(m / pr), float(se / abs(pr))] if abs(pr) > 1e-12 else None
            d = np.array([[r["zeros"][f][i] - r["zeros"][f][-1] for i in range(len(TOLS) - 1)] for r in rs])
            c["tol_shift"][f] = {"max_abs": float(np.abs(d).max()), "mean_tol1e-6": float(d[:, 0].mean()),
                                 "over_se": float(np.abs(d).max() / se)}
        lead = -1.5 * g / n                                    # statement S3 (leading term)
        c["sqrt2_over_lead"] = [float(c["zero"]["sqrt2"][0] / lead), float(c["zero"]["sqrt2"][1] / abs(lead))]
        c["lead"] = float(lead)
        c["bz_muon_b"] = [b * c["zero"]["muon_b"][0], b * c["zero"]["muon_b"][1]]
        k = pops[n]
        c["bz_cf2"] = g - (k["k5"] / 40.0 - k["k3"] * k["k4"] / 12.0 + 17.0 * k["k3"] ** 3 / 324.0) / b
        c["ratio_sqrt2_muon2b"] = list(map(float, xc.ratio_jackknife(Z["sqrt2"], Z["muon_2b"])))
        c["ratio_alpha_muon2b"] = list(map(float, xc.ratio_jackknife(Z["alpha"], Z["muon_2b"])))
        c["ratio_alpha_sqrt2"] = list(map(float, xc.ratio_jackknife(Z["alpha"], Z["sqrt2"])))
        c["ratio_naive_muonb"] = list(map(float, xc.ratio_jackknife(Z["naive"], Z["muon_b"])))
        c["ratio_naive_muonb_pred"] = float(c["pred1"]["naive"] / c["pred1"]["muon_b"])
        pb = np.array([r["phi_b0"] for r in rs]); p2 = np.array([r["phi_2b0"] for r in rs])
        a_star, a_se = xc.ratio_jackknife(pb, p2)              # weight for which G = 0 is a zero
        c["a_star_over_sqrt2_m1"] = [float(a_star / SQ2 - 1.0), float(a_se / SQ2)]
        c["alpha_over_sqrt2_m1"] = float(al / SQ2 - 1.0)
        sb = np.array([r["slope_b"] for r in rs]); s2 = np.array([r["slope_2b"] for r in rs])
        c["slope_ratio"] = list(map(float, xc.ratio_jackknife(s2, sb)))
        pp = p if samp == "wor" else 0.0
        c["slope_ratio_pred"] = float(SQ2 * np.sqrt((1 - pp) / (1 - 2 * pp)))
        c["mom"] = {q: list(map(float, xc.mean_se([r["mom"][q] for r in rs]))) for q in rs[0]["mom"]}
        if samp == "wor":                                      # exact finite-population moments of the batch mean
            c["mom_exact"] = {"var_b": (n - b) / (b * (n - 1.0)), "cov12": -1.0 / (n - 1.0), "mean_b": 0.0,
                              "mu3_b": (n - b) * (n - 2 * b) / ((n - 1.0) * (n - 2.0)) * k["k3"] / b ** 2,
                              "mu3_2b": (n - 2 * b) * (n - 4 * b) / ((n - 1.0) * (n - 2.0)) * k["k3"] / (2 * b) ** 2}
        else:
            c["mom_exact"] = {"var_b": 1.0 / b, "cov12": 0.0, "mean_b": 0.0, "mu3_b": k["k3"] / b ** 2,
                              "mu3_2b": k["k3"] / (2 * b) ** 2}
        c["mom_zmax"] = float(max(abs(c["mom"][q][0] - c["mom_exact"][q]) / c["mom"][q][1] for q in c["mom"]))
        cases[f"{samp}_n{n}_b{b}"] = c

    # paired statistics wor / wr, and pooled statistics with a-priori weights (functions of the design only)
    pooled, lists = {}, {}

    def add(key, n, val, se, w):
        for kk in (key, f"{key}_n{n}"):
            lists.setdefault(kk, []).append((val, se, w))

    for n in NS:
        for b in sorted(BS):
            cw, cr = cases.get(f"wor_n{n}_b{b}"), cases.get(f"wr_n{n}_b{b}")
            if cw is None:
                continue
            p = b / n
            # S3: sqrt2 zero over -(3/2) g/n and over the full first-order formula; weight = (pred/se_apriori)^2
            add("S3_lead", n, cw["sqrt2_over_lead"][0], cw["sqrt2_over_lead"][1], cw["lead"] ** 2 * b * cw["pairs"])
            add("S3_full", n, cw["over_pred1"]["sqrt2"][0], cw["over_pred1"]["sqrt2"][1],
                cw["pred1"]["sqrt2"] ** 2 * b * cw["pairs"])
            # S2: (a*/sqrt2 - 1) / (alpha_n/sqrt2 - 1); relative variance of a* ~ b / pairs
            d = cw["alpha_over_sqrt2_m1"]
            cw["S2_Q"] = [cw["a_star_over_sqrt2_m1"][0] / d, cw["a_star_over_sqrt2_m1"][1] / d]
            add("S2_Q", n, cw["S2_Q"][0], cw["S2_Q"][1], d * d * cw["pairs"] / b)
            if cr is None:
                continue
            for f, pf in (("muon_b", p), ("muon_2b", 2 * p)):  # S1: q = (1 - zero_wor / zero_wr) / (2 p)
                A, sA = cw["zero"][f]; B, sB = cr["zero"][f]
                r = A / B
                sr = abs(r) * np.sqrt((sA / A) ** 2 + (sB / B) ** 2)
                cw[f"S1_ratio_{f}"] = [float(r), float(sr), float(1 - 2 * pf)]
                cw[f"S1_q_{f}"] = [float((1 - r) / (2 * pf)), float(sr / (2 * pf))]
                bb = b if f == "muon_b" else 2 * b
                add(f"S1_q_{f}", n, cw[f"S1_q_{f}"][0], cw[f"S1_q_{f}"][1],
                    4 * pf * pf / (bb * (1.0 / cw["pairs"] + 1.0 / cr["pairs"])))
            # secondary: differences wor - wr (removes the with-replacement residual), unpaired
            dz = cw["zero"]["sqrt2"][0] - cr["zero"]["sqrt2"][0]
            sd = float(np.hypot(cw["zero"]["sqrt2"][1], cr["zero"]["sqrt2"][1]))
            cw["S3_diff_over_lead"] = [float(dz / cw["lead"]), float(sd / abs(cw["lead"]))]
            add("S3_diff_lead", n, cw["S3_diff_over_lead"][0], cw["S3_diff_over_lead"][1],
                cw["lead"] ** 2 * b / (1.0 / cw["pairs"] + 1.0 / cr["pairs"]))
            num = (1 + cw["a_star_over_sqrt2_m1"][0]) / (1 + cr["a_star_over_sqrt2_m1"][0]) - 1
            sn = float(np.hypot(cw["a_star_over_sqrt2_m1"][1], cr["a_star_over_sqrt2_m1"][1]))
            cw["S2_Q_rel_wr"] = [float(num / d), float(sn / d)]
            add("S2_Q_rel_wr", n, cw["S2_Q_rel_wr"][0], cw["S2_Q_rel_wr"][1],
                d * d / (b * (1.0 / cw["pairs"] + 1.0 / cr["pairs"])))
            # ---- statistics ADDED AFTER the first 32 replications were seen (post hoc; flagged in the section file)
            wdiff = b / (1.0 / cw["pairs"] + 1.0 / cr["pairs"])
            full = cw["pred1"]["sqrt2"]                        # full first-order formula (it is 0 with replacement)
            cw["S3_diff_over_full"] = [float(dz / full), float(sd / abs(full))]
            add("S3_diff_full", n, cw["S3_diff_over_full"][0], cw["S3_diff_over_full"][1], full ** 2 * wdiff)
            da = cw["zero"]["alpha"][0] - cr["zero"]["sqrt2"][0]   # what is left of the shift with the weight alpha_n
            sa = float(np.hypot(cw["zero"]["alpha"][1], cr["zero"]["sqrt2"][1]))
            cw["S2_left_over_lead"] = [float(da / cw["lead"]), float(sa / abs(cw["lead"]))]
            add("S2_left", n, cw["S2_left_over_lead"][0], cw["S2_left_over_lead"][1], cw["lead"] ** 2 * wdiff)
    for kk, L in lists.items():
        if len(L) >= 1:
            v, s, w = zip(*L)
            pooled[kk] = combine(v, s, w)

    # post hoc: q(b) = q_inf + c / b, weighted least squares on the cases (standard errors from the replications)
    fits = {}
    for key, sel in (("n200", (200,)), ("n2000", (2000,)), ("all", NS)):
        pts = [(1.0 / b,) + tuple(cases[f"wor_n{n}_b{b}"]["S1_q_muon_b"]) for n in sel for b in BS
               if "S1_q_muon_b" in cases.get(f"wor_n{n}_b{b}", {})]
        if len(pts) >= 3:
            x, y, s = map(np.array, zip(*pts))
            A = np.stack([np.ones_like(x), x], 1) / s[:, None]
            cov = np.linalg.inv(A.T @ A)
            beta = cov @ A.T @ (y / s)
            fits[key] = {"q_inf": [float(beta[0]), float(np.sqrt(cov[0, 0]))],
                         "slope": [float(beta[1]), float(np.sqrt(cov[1, 1]))],
                         "chi2": float((((y - beta[0] - beta[1] * x) / s) ** 2).sum()), "dof": int(len(x) - 2)}

    # known answers (exact, no Monte Carlo): wor_exact.json written by --exact; b = 2 runs by --knownanswer
    valid = {}
    ex_path = os.path.join(xc.OUT, f"{NAME}_exact.json")
    if os.path.exists(ex_path):
        import json
        with open(ex_path) as fh:
            ex = json.load(fh)
        valid["exact"] = ex
        valid["b4"] = {}
        for n in NS:
            for samp in ("wr", "wor"):
                c = cases.get(f"{samp}_n{n}_b4")
                if c is not None:
                    e = ex["b4"][str(n)][samp]
                    m, s = c["zero"]["muon_b"]
                    valid["b4"][f"{samp}_n{n}"] = {"exact": e, "mc": m, "se": s, "z": (m - e) / s}
                    if "phi0" in ex:                           # field value at G = 0, same case
                        e0 = ex["phi0"][str(n)][samp]["phi4"]
                        m0, s0 = xc.mean_se([r["phi_b0"] for r in by[(samp, n, 4)]])
                        valid.setdefault("phi0_b4", {})[f"{samp}_n{n}"] = {"exact": e0, "mc": float(m0),
                                                                           "se": float(s0), "z": float((m0 - e0) / s0)}
        b2 = {}
        for r in xc.read_lines(f"{NAME}_b2_lines.jsonl"):
            b2.setdefault(r["samp"], {})[r["rep"]] = r
        valid["b2"] = {}
        for samp, d2 in b2.items():
            for f in FIELDS:
                m, s = xc.mean_se([r["zeros"][f][-1] for r in d2.values()])
                e = ex["b2_n200"][samp][f]
                valid["b2"][f"{samp}_{f}"] = {"exact": e, "mc": float(m), "se": float(s), "z": float((m - e) / s),
                                              "reps": len(d2)}

    done = sum(len(v) for v in by.values())
    res = {"meta": xc.meta(name=NAME, seed=SEED, ns=NS, bs=BS, tols=TOLS, chunk=CHUNK, fields=FIELDS,
                           S_rep={f"{k[0]}_{k[1]}": v for k, v in S_REP.items()},
                           seeds="population [20261210, 1000003, n]; task [20261210, sampling (wr 0, wor 1), n, b, rep]",
                           tasks_done=done, wall_seconds=wall, lines_file=lines, jobs=jobs,
                           core_seconds=float(sum(r["secs"] for r in rows))),
           "population": {str(n): pops[n] for n in NS}, "cases": cases, "pooled": pooled, "fits_q": fits,
           "validation": valid}
    xc.dump(f"{tag}.json", res)

    mac = {}
    src = f"results/bias_law/two_batch/extra/{tag}.json"

    def put(name, key, digits=None):
        if key in pooled and np.isfinite(pooled[key]["se"]):
            mac[name] = (xc.pm(pooled[key]["value"], pooled[key]["se"], digits), f"{src}: pooled.{key} (value, se)")

    put("XworResidOverPred", "S3_lead")
    put("XworResidOverPredLarge", "S3_lead_n2000")
    put("XworResidOverPredSmall", "S3_lead_n200")
    put("XworResidOverFull", "S3_full")
    put("XworMuonShrink", "S1_q_muon_b")
    put("XworWeightExcess", "S2_Q")
    put("XworWeightExcessRel", "S2_Q_rel_wr")
    put("XworShiftOverPred", "S3_diff_lead")
    put("XworShiftOverPredSmall", "S3_diff_lead_n200")
    put("XworShiftOverPredLarge", "S3_diff_lead_n2000")
    put("XworShiftOverFull", "S3_diff_full")
    put("XworAlphaLeft", "S2_left")
    if "n200" in fits:
        mac["XworMuonShrinkLimit"] = (xc.pm(*fits["n200"]["q_inf"]), f"{src}: fits_q.n200.q_inf (value, se)")
    for nm, key in (("XworMuonShrinkFour", "wor_n200_b4"), ("XworMuonShrinkThirtyTwo", "wor_n200_b32")):
        if key in cases and "S1_q_muon_b" in cases[key]:
            mac[nm] = (xc.pm(*cases[key]["S1_q_muon_b"]), f"{src}: cases.{key}.S1_q_muon_b (value, se)")
    for nm, key in (("XworRatioLarge", "wor_n2000_b8"), ("XworRatioLargeWr", "wr_n2000_b8"),
                    ("XworRatioSmall", "wor_n200_b8"), ("XworRatioSmallThirtyTwo", "wor_n200_b32")):
        if key in cases:
            r, s = cases[key]["ratio_sqrt2_muon2b"]
            mac[nm] = (xc.pm(r, s), f"{src}: cases.{key}.ratio_sqrt2_muon2b (jackknife over replications)")
            r, s = cases[key]["ratio_alpha_muon2b"]
            mac[nm.replace("Ratio", "RatioAlpha")] = (xc.pm(r, s), f"{src}: cases.{key}.ratio_alpha_muon2b (jackknife)")
    for n, nm in ((2000, "Large"), (200, "Small")):
        mac[f"XworKappa{nm}"] = (f"{pops[n]['k3']:.3f}", f"{src}: population.{n}.k3")
    if "wr_n2000_b8" in cases:
        r, s = cases["wr_n2000_b8"]["ratio_naive_muonb"]
        mac["XworNaiveRatio"] = (xc.pm(r, s), f"{src}: cases.wr_n2000_b8.ratio_naive_muonb (jackknife)")
    xc.write_macros(tag, mac)
    return res


def table(res):
    """Markdown table for the section file."""
    out = ["| n | b | Muon(b) wr | Muon(b) wor | wor/((1-2p)g/b) | q | sqrt2 wr | sqrt2 wor | /(-1.5 g/n) | alpha_n wor | "
           "sqrt2/Muon(2b) wor | Q |", "|" + "---|" * 12]
    f = lambda v: f"{v[0]:.3e} ({v[1]:.1e})"
    r = lambda v: f"{v[0]:.3f} ({v[1]:.3f})"
    for n in NS:
        for b in sorted(BS):
            cw, cr = res["cases"].get(f"wor_n{n}_b{b}"), res["cases"].get(f"wr_n{n}_b{b}")
            if cw is None or cr is None:
                continue
            out.append(f"| {n} | {b} | {f(cr['zero']['muon_b'])} | {f(cw['zero']['muon_b'])} | "
                       f"{r(cw['over_pred1']['muon_b'])} | {r(cw['S1_q_muon_b'])} | {f(cr['zero']['sqrt2'])} | "
                       f"{f(cw['zero']['sqrt2'])} | {r(cw['sqrt2_over_lead'])} | {f(cw['zero']['alpha'])} | "
                       f"{cw['ratio_sqrt2_muon2b'][0]:.4f} ({cw['ratio_sqrt2_muon2b'][1]:.4f}) | {r(cw['S2_Q'])} |")
    return "\n".join(out)


def exact_checks():
    """Exact zeros (no Monte Carlo) on the fixed populations, by counting. The law of a sum of 4 draws comes from the
    sorted pair sums; without replacement by inclusion-exclusion over the coincidences of 4 indices:
        #distinct = p(1111) - 6 p(211) + 3 p(22) + 8 p(31) - 6 p(4).
    Gives Muon(4)'s zero for both n and both samplings, and all five zeros at b = 2 for n = 200."""
    out = {"b4": {}, "b2_n200": {}, "phi0": {}}
    for n in (200, 2000):
        z, _ = population(n)
        zs = np.sort(z)
        P = np.sort((z[:, None] + z[None, :]).ravel())
        Pd = P[::-1]

        def F(t4, t2):
            c1111 = float(np.searchsorted(P, t4 - Pd, side="left").sum())
            c211 = float(np.searchsorted(P, t4 - 2 * z, side="left").sum())
            c22 = float(np.searchsorted(zs, t4 / 2 - zs, side="left").sum())
            c31 = float(np.searchsorted(zs, t4 - 3 * zs, side="left").sum())
            c4 = float((4 * zs < t4).sum())
            c11 = float(np.searchsorted(P, t2, side="left"))
            c2 = float((2 * zs < t2).sum())
            return {"wr": (c1111 / float(n) ** 4, c11 / float(n) ** 2),
                    "wor": ((c1111 - 6 * c211 + 3 * c22 + 8 * c31 - 6 * c4) / (n * (n - 1.) * (n - 2) * (n - 3)),
                            (c11 - c2) / (n * (n - 1.)))}

        def solve(h, samp, lo, hi, it):
            for _ in range(it):
                mid = 0.5 * (lo + hi)
                if h(*F(-4 * mid, -2 * mid)[samp]) < 0:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        f0 = F(0.0, 0.0)
        out["phi0"][str(n)] = {samp: {"phi4": 1 - 2 * f0[samp][0], "phi2": 1 - 2 * f0[samp][1]} for samp in f0}
        out["b4"][str(n)] = {samp: solve(lambda f4, f2: 1 - 2 * f4, samp, 0.0, 0.15, 30 if n == 2000 else 44)
                             for samp in ("wr", "wor")}
        e = out["b4"][str(n)]
        e["q"] = (1 - e["wor"] / e["wr"]) / (2 * 4 / n)
        print(f"exact n={n} b=4: {e}", flush=True)
        if n == 200:
            al = alpha_n(2, n)
            fl = {"muon_b": lambda f4, f2: 1 - 2 * f2, "muon_2b": lambda f4, f2: 1 - 2 * f4,
                  "sqrt2": lambda f4, f2: SQ2 * (1 - 2 * f4) - (1 - 2 * f2),
                  "alpha": lambda f4, f2: al * (1 - 2 * f4) - (1 - 2 * f2),
                  "naive": lambda f4, f2: 2 * (1 - 2 * f4) - (1 - 2 * f2)}
            for samp in ("wr", "wor"):
                out["b2_n200"][samp] = {f: solve(h, samp, -0.4, 0.4, 45) for f, h in fl.items()}
                print(f"exact n=200 b=2 {samp}: {out['b2_n200'][samp]}", flush=True)
    out["meta"] = xc.meta(name=NAME, what="exact zeros by counting, see exact_checks()")
    xc.dump(f"{NAME}_exact.json", out)


def selftest():
    import tb_lib
    rng = np.random.default_rng(1)
    for n, b in ((200, 32), (200, 4), (2000, 8)):
        z, k = population(n)
        s1, s2, idx = draw(rng, z, b, 4 * CHUNK, "wor", keep_idx=True)
        srt = np.sort(idx, axis=1)
        assert not (srt[:, 1:] == srt[:, :-1]).any(), "duplicates"
        assert np.allclose(s1, z[idx[:, :b]].sum(1)) and np.allclose(s2, z[idx[:, b:]].sum(1))
        cnt = np.bincount(idx.ravel(), minlength=n)
        e = idx.size / n
        chi2 = ((cnt - e) ** 2 / e).sum() / (1 - 2 * b / n)   # inclusion counts: variance e (1 - 2b/n)
        first = np.bincount(idx[:, 0], minlength=n); last = np.bincount(idx[:, -1], minlength=n)
        e1 = idx.shape[0] / n
        print(f"n={n} b={b}: distinct ok; inclusion chi2/dof = {chi2 / (n - 1):.3f}; first-slot chi2/dof = "
              f"{((first - e1) ** 2 / e1).sum() / (n - 1):.3f}; last-slot chi2/dof = "
              f"{((last - e1) ** 2 / e1).sum() / (n - 1):.3f}", flush=True)
    # same law as tb_lib.distinct_batches (rejection sampler of the study) on a small case
    n, b = 200, 4
    z, k = population(n)
    S = 64 * CHUNK
    s1, s2 = draw(rng, z, b, S, "wor")
    B = tb_lib.distinct_batches(rng, n, (S, 2 * b))
    t1, t2 = z[B[:, :b]].sum(1), z[B[:, b:]].sum(1)
    for nm, u, v in (("median half", np.median(s1), np.median(t1)), ("median full", np.median(s1 + s2), np.median(t1 + t2)),
                     ("mean cube", (s1 ** 3).mean(), (t1 ** 3).mean()), ("cov", (s1 * s2).mean(), (t1 * t2).mean())):
        print(f"  Fisher-Yates vs tb_lib.distinct_batches, {nm}: {u:.5f} vs {v:.5f}", flush=True)
    print(f"  exact: mean cube {b * (n - b) * (n - 2 * b) / ((n - 1) * (n - 2)) * k['k3']:.5f}, "
          f"cov {-b * b / (n - 1):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--exact", action="store_true", help="exact zeros by counting -> wor_exact.json (30 s)")
    ap.add_argument("--knownanswer", type=int, default=0, help="replications of the b = 2 known-answer test")
    ap.add_argument("--tag", default=NAME, help="prefix of the output files (tests: wor_test)")
    ap.add_argument("--wall", type=float, default=None, help="with --finalize: wall seconds of the jobs, for the meta")
    ap.add_argument("--jobs", default=None, help="with --finalize: Slurm job ids, for the meta")
    ap.add_argument("--budget", type=float, default=1e9, help="stop submitting results after this many seconds")
    a = ap.parse_args()
    assert a.tag.startswith(NAME)
    lines = f"{a.tag}_lines.jsonl"
    if a.selftest:
        selftest()
        sys.exit(0)
    if a.exact:
        exact_checks()
        sys.exit(0)
    if a.knownanswer:                                          # b = 2, n = 200: Monte Carlo against the exact zeros
        kl = f"{NAME}_b2_lines.jsonl"
        have = {(r["samp"], r["rep"]) for r in xc.read_lines(kl)}
        todo = [(s, 200, 2, rep, 2 ** 21) for rep in range(a.knownanswer) for s in ("wor", "wr") if (s, rep) not in have]
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(task, todo)):
                xc.append_line(kl, r)
                print(f"known answer {i + 1}/{len(todo)} {r['samp']} rep={r['rep']} {r['secs']:.1f}s", flush=True)
        print(f"{len(todo)} known-answer tasks appended to {kl}", flush=True)
        sys.exit(0)
    if a.finalize:
        res = finalize(wall=a.wall, lines=lines, tag=a.tag, jobs=a.jobs)
        print(table(res))
        sys.exit(0)
    t0 = time.time()
    done = {(r["samp"], r["n"], r["b"], r["rep"]) for r in xc.read_lines(lines)}
    tasks = [t for t in plan(a.reps, a.scale) if t[:4] not in done]
    print(f"{len(tasks)} tasks to run ({len(done)} already in {lines}), {a.workers} workers", flush=True)
    for n in NS:
        print(f"population n={n}: {population(n)[1]}", flush=True)
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(task, tasks)):
            xc.append_line(lines, r)
            print(f"[{time.time() - t0:7.1f}s] {i + 1}/{len(tasks)} {r['samp']} n={r['n']} b={r['b']} rep={r['rep']} "
                  f"S={r['S']} {r['secs']:.1f}s sqrt2={r['zeros']['sqrt2'][-1]:+.3e} muon_b={r['zeros']['muon_b'][-1]:+.4e}",
                  flush=True)
            if time.time() - t0 > a.budget:
                print("budget reached: stopping", flush=True)
                pool.terminate()
                break
    res = finalize(wall=time.time() - t0, lines=lines, tag=a.tag)
    print(table(res))
    print(f"done in {time.time() - t0:.0f}s", flush=True)
