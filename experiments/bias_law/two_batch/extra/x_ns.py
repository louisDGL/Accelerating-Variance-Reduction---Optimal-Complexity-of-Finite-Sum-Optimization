"""Complementary run "ns": does the sqrt(2) cancellation survive Muon's actual map (five Newton-Schulz iterations)?

Size 2 x 3, additive noise with i.i.d. entries Exp(1) - 1 exactly as in phaseA_mean_field.py (batch means are exact
Gamma(b, 1)/b - 1 draws, nested pair xi_2b = (xi_b + xi_b')/2). Two maps, evaluated on the SAME samples inside a
replication (paired comparison):
    exact   polar(G) = (G G^T)^(-1/2) G             (closed form Proj2 of phase A)
    ns      X = G / (|G|_F + eps), then five times  X <- a X + b (X X^T) X + c (X X^T)^2 X,
            (a, b, c) = (3.4445, -4.7750, 2.0315), eps = 1e-7   (Muon's quintic; float64 here)
For each map and each batch size b the four fields of phase A
    plain  Phi_b,   plain2  Phi_2b,   corr  sqrt(2) Phi_2b - Phi_b,   naive  2 Phi_2b - Phi_b   (weight 2)
are reduced to the scalar equation <field(c E), E> = 0, E the all-ones matrix (both maps commute with row and
column permutations and the noise entries are exchangeable, so field(c E) is a multiple of E), solved by the secant
method of phase A with common random numbers; the Monte-Carlo error is the standard error over replications.

Checks stored with the results: (i) the entrywise mean of the NS field at c = 0.5/b, whose part orthogonal to E must
vanish within its noise; (ii) the four NS zeros recomputed with eps = 0 on the first replications; (iii) --selftest
compares the fast kernel with a matmul reference and with U f(sigma) V^T from an SVD.

Usage (from the study directory):  python3 extra/x_ns.py --workers 24 [--S 2000000] [--reps 48]
                                   python3 extra/x_ns.py --finalize        (aggregate the existing lines only)
                                   python3 extra/x_ns.py --selftest
Output: results/bias_law/two_batch/extra/ns_lines.jsonl, ns.json, ns_macros.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_common as xc                                         # noqa: E402  (puts the study directory on sys.path)
from phaseA_mean_field import NAIVE_RATIO, Proj2, secant      # noqa: E402  (read-only import)

NAME = "ns"
LINES = "ns_lines.jsonl"
JOBS = "ns_jobs.jsonl"          # one line per compute job (the two jobs of 10 December were entered from their logs)
SEED = 20261210
TAG = 715                       # identifies this run in the seed sequence
K, D = 2, 3
SQ2 = xc.SQ2
NS_A, NS_B, NS_C = 3.4445, -4.7750, 2.0315
NS_STEPS = 5
EPS = 1e-7
CHUNK = 4096
BS = [2, 4, 8, 16, 32]
B_ORDER = [16, 8, 32, 4, 2]     # inside a replication; replications are the outer loop
FIELDS = ("plain", "plain2", "corr", "naive")
MAPS = ("exact", "ns")
START = {"plain": 0.3, "plain2": 0.15, "corr": 0.02, "naive": 0.07}     # second secant point, times 1/b (phase A)
WORD = {2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo"}


# ----------------------------------------------------------------------------------------------------------------------
# Newton-Schulz map
# ----------------------------------------------------------------------------------------------------------------------
def ns_reference(G, eps=EPS, steps=NS_STEPS):
    """Stack (S, 2, 3) -> stack (S, 2, 3), written with matmul exactly as the definition."""
    X = G / (np.sqrt((G * G).sum(axis=(1, 2), keepdims=True)) + eps)
    for _ in range(steps):
        A = X @ X.transpose(0, 2, 1)
        X = NS_A * X + (NS_B * A + NS_C * (A @ A)) @ X
    return X


def ns_rows(Xt, eps=EPS, steps=NS_STEPS):
    """Same map on a transposed chunk Xt of shape (6, n): rows 0-2 = first row of each matrix, rows 3-5 = second row.
    The 2 x 2 products are written out (A = X X^T = [[a, e], [e, f]]); returns the (6, n) result."""
    nrm = np.sqrt(np.einsum("in,in->n", Xt, Xt)) + eps
    u = Xt[:3] / nrm
    v = Xt[3:] / nrm
    for _ in range(steps):
        a = np.einsum("in,in->n", u, u)
        e = np.einsum("in,in->n", u, v)
        f = np.einsum("in,in->n", v, v)
        ee = e * e
        p11 = NS_A + NS_B * a + NS_C * (a * a + ee)
        p12 = (NS_B + NS_C * (a + f)) * e
        p22 = NS_A + NS_B * f + NS_C * (f * f + ee)
        u, v = p11 * u + p12 * v, p12 * u + p22 * v
    return np.concatenate([u, v], axis=0)


def quintic_scalar(s, steps=NS_STEPS):
    for _ in range(steps):
        s2 = s * s
        s = s * (NS_A + s2 * (NS_B + NS_C * s2))
    return s


class Stack:
    """A stack of noise matrices N (S, 2, 3), or the mean of two stacks, with the projections on E of both maps."""

    def __init__(self, N, N_other=None):
        self.N, self.M = N, N_other
        self.S = N.shape[0]
        self.proj = None            # phase A's sufficient statistics, one Proj2 per chunk, built at the first use

    def chunk(self, i0):
        blk = self.N[i0:i0 + CHUNK]
        if self.M is not None:
            blk = 0.5 * (blk + self.M[i0:i0 + CHUNK])
        return blk

    def exact_sum(self, c):
        """Sum over the stack of <polar(c E + N), E> (closed form of phase A, chunked to bound the memory)."""
        if self.proj is None:
            self.proj = [Proj2(self.chunk(i0)) for i0 in range(0, self.S, CHUNK)]
        tot = 0.0
        for p in self.proj:
            tot += float(p(c).sum())
        return tot

    def ns_entries(self, c, eps=EPS):
        """Sum over the stack of NS(c E + N), entry by entry (6 numbers, row-major)."""
        tot = np.zeros(K * D)
        for i0 in range(0, self.S, CHUNK):
            blk = self.chunk(i0)
            Xt = np.ascontiguousarray(blk.reshape(-1, K * D).T) + c
            tot += ns_rows(Xt, eps).sum(axis=1)
        return tot

    def ns_sum(self, c, eps=EPS):
        return float(self.ns_entries(c, eps).sum())


class Fields:
    """The scalar fields h(c) = <field(c E), E> / (K d) of one replication, cached per evaluation point."""

    def __init__(self, N1, N2, eps=EPS):
        self.s1, self.s2, self.sm = Stack(N1), Stack(N2), Stack(N1, N2)
        self.S = N1.shape[0]
        self.eps = eps
        self.cache = {}
        self.n_eval = {m: 0 for m in MAPS}       # stack evaluations (one stack of S matrices at one c)

    def _sum(self, stack, mp, c):
        self.n_eval[mp] += 1
        return stack.exact_sum(c) if mp == "exact" else stack.ns_sum(c, self.eps)

    def hb(self, mp, c):
        key = (mp, "b", float(c))
        if key not in self.cache:
            self.cache[key] = 0.5 * (self._sum(self.s1, mp, c) + self._sum(self.s2, mp, c)) / (self.S * K * D)
        return self.cache[key]

    def h2(self, mp, c):
        key = (mp, "2b", float(c))
        if key not in self.cache:
            self.cache[key] = self._sum(self.sm, mp, c) / (self.S * K * D)
        return self.cache[key]

    def field(self, mp, name):
        if name == "plain":
            return lambda c: self.hb(mp, c)
        if name == "plain2":
            return lambda c: self.h2(mp, c)
        w = SQ2 if name == "corr" else 2.0
        return lambda c: w * self.h2(mp, c) - self.hb(mp, c)

    def zeros(self, mp, b):
        out = {}
        for name in FIELDS:
            z, res = secant(self.field(mp, name), 0.0, START[name] / b)
            out[name], out["res_" + name] = float(z), float(res)
        return out


def draw(b, rep, S):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, b, rep]))
    Ns = []
    for _ in range(2):
        N = rng.gamma(b, 1.0, size=(S, K, D))
        N /= b
        N -= 1.0
        Ns.append(N)
    return Ns


def one_task(args):
    b, rep, S, n_eps0 = args
    t0 = time.time()
    N1, N2 = draw(b, rep, S)
    F = Fields(N1, N2)
    out = {"b": b, "rep": rep, "S": S}
    eps_fd = 0.02 / np.sqrt(b)
    for mp in MAPS:
        r = {"hb0": F.hb(mp, 0.0), "h2b0": F.h2(mp, 0.0)}
        r["slope_b"] = (F.hb(mp, eps_fd) - F.hb(mp, -eps_fd)) / (2 * eps_fd)
        r["slope_2b"] = (F.h2(mp, eps_fd) - F.h2(mp, -eps_fd)) / (2 * eps_fd)
        r.update(F.zeros(mp, b))
        out[mp] = r
    out["n_eval"] = dict(F.n_eval)
    # symmetry check: entrywise mean of the NS field at c = 0.5 / b (Phi_b from both halves, Phi_2b from the mean)
    c_sym = 0.5 / b
    out["sym_c"] = c_sym
    out["sym_b"] = (0.5 * (F.s1.ns_entries(c_sym) + F.s2.ns_entries(c_sym)) / S).tolist()
    out["sym_2b"] = (F.sm.ns_entries(c_sym) / S).tolist()
    # eps = 0 check on the first replications: same samples, the four NS zeros again
    if rep < n_eps0:
        F0 = Fields(N1, N2, eps=0.0)
        out["ns_eps0"] = F0.zeros("ns", b)
    out["seconds"] = time.time() - t0
    return out


# ----------------------------------------------------------------------------------------------------------------------
# aggregation
# ----------------------------------------------------------------------------------------------------------------------
def jack_ratio_diff(n1, d1, n0, d0):
    """(mean n1 / mean d1) - (mean n0 / mean d0) with a delete-one jackknife standard error (paired replications)."""
    n1, d1, n0, d0 = (np.asarray(v, dtype=float) for v in (n1, d1, n0, d0))
    n = len(n1)
    est = n1.mean() / d1.mean() - n0.mean() / d0.mean()
    loo = (n1.sum() - n1) / (d1.sum() - d1) - (n0.sum() - n0) / (d0.sum() - d0)
    return float(est), float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def aggregate(rows):
    scale = float(np.sqrt(K * D))
    summ = []
    for b in BS:
        rb = sorted([r for r in rows if r["b"] == b], key=lambda r: r["rep"])
        R = len(rb)
        if R < 2:
            continue
        row = {"b": b, "reps": R, "nuc_scale": scale}
        col = {mp: {k: np.array([r[mp][k] for r in rb]) for k in FIELDS + ("hb0", "h2b0", "slope_b", "slope_2b")}
               for mp in MAPS}
        for mp in MAPS:
            e = {}
            for k, v in col[mp].items():
                m, se = xc.mean_se(v)
                e[k], e[k + "_se"] = float(m), float(se)
            e["max_abs_residual"] = float(max(abs(r[mp]["res_" + k]) for r in rb for k in FIELDS))
            for nm, num, den in (("corr_over_plain2", "corr", "plain2"), ("naive_over_plain", "naive", "plain")):
                q, qse = xc.ratio_jackknife(col[mp][num], col[mp][den])
                e[nm], e[nm + "_se"] = float(q), float(qse)
            pr = col[mp]["naive"] / col[mp]["plain"]                      # phase A's estimator, for the comparison
            e["naive_over_plain_perrep"], e["naive_over_plain_perrep_se"] = (float(x) for x in xc.mean_se(pr))
            q, qse = xc.ratio_jackknife(col[mp]["slope_2b"], col[mp]["slope_b"])
            e["slope_ratio"], e["slope_ratio_se"] = float(q), float(qse)
            e["corr_resolved_2se"] = bool(abs(e["corr"]) > 2 * e["corr_se"])
            e["naive_ratio_resolved_3se"] = bool(abs(e["naive"]) > 3 * e["naive_se"] and abs(e["plain"]) > 3 * e["plain_se"])
            e["corr_over_plain2_bound_2se"] = float(abs(e["corr_over_plain2"]) + 2 * e["corr_over_plain2_se"])
            e["b_nuc_plain"], e["b_nuc_plain_se"] = b * scale * e["plain"], b * scale * e["plain_se"]
            e["bsq_nuc_corr"], e["bsq_nuc_corr_se"] = b * b * scale * e["corr"], b * b * scale * e["corr_se"]
            row[mp] = e
        dif = {}
        for k in FIELDS:
            m, se = xc.mean_se(col["ns"][k] - col["exact"][k])
            dif[k], dif[k + "_se"] = float(m), float(se)
        for nm, num, den in (("corr_over_plain2", "corr", "plain2"), ("naive_over_plain", "naive", "plain")):
            dif[nm], dif[nm + "_se"] = jack_ratio_diff(col["ns"][num], col["ns"][den], col["exact"][num], col["exact"][den])
        q, qse = xc.ratio_jackknife(col["ns"]["plain"], col["exact"]["plain"])
        dif["plain_ns_over_exact"], dif["plain_ns_over_exact_se"] = float(q), float(qse)
        row["ns_minus_exact"] = dif
        # symmetry: component of the NS field orthogonal to E, entry by entry
        sym = {}
        for key in ("sym_b", "sym_2b"):
            M = np.array([r[key] for r in rb])                             # (R, 6)
            par = M.mean(axis=1, keepdims=True)
            m, se = xc.mean_se(M - par)
            z = m / se
            sym[key] = {"parallel": float(par.mean()), "parallel_se": float(xc.mean_se(par[:, 0])[1]),
                        "orth_mean": m.tolist(), "orth_se": se.tolist(), "max_abs_z": float(np.abs(z).max()),
                        "max_abs_orth": float(np.abs(m).max())}
        sym["c"] = rb[0]["sym_c"]
        row["symmetry"] = sym
        e0 = [r for r in rb if "ns_eps0" in r]
        if e0:
            row["eps0"] = {"reps": len(e0), "max_abs_zero_difference":
                           float(max(abs(r["ns_eps0"][k] - r["ns"][k]) for r in e0 for k in FIELDS))}
        summ.append(row)
    return summ


def validation(summ):
    """Exact-polar zeros against the predictions and against phase A's 2 x 3 file when it exists."""
    val = {"naive_ratio_predicted": NAIVE_RATIO, "exact_naive_over_plain": []}
    for row in summ:
        e = row["exact"]
        val["exact_naive_over_plain"].append({"b": row["b"], "ratio": e["naive_over_plain"], "se": e["naive_over_plain_se"],
                                             "z_vs_prediction": (e["naive_over_plain"] - NAIVE_RATIO) / e["naive_over_plain_se"]})
    path = os.path.join(xc.MAIN, "phaseA_2x3.json")
    val["phaseA_2x3_found"] = os.path.exists(path)
    if val["phaseA_2x3_found"]:
        try:
            with open(path) as f:
                pa = json.load(f)
            ref = {r["b"]: r for r in pa["summary"]}
            cmp_rows, zs = [], []
            for row in summ:
                if row["b"] not in ref:
                    continue
                c = {"b": row["b"]}
                for k in FIELDS:
                    d = row["exact"][k] - ref[row["b"]][k]
                    se = float(np.hypot(row["exact"][k + "_se"], ref[row["b"]][k + "_se"]))
                    c[k] = {"here": row["exact"][k], "phaseA": ref[row["b"]][k], "diff": d, "se": se, "z": d / se}
                    zs.append(d / se)
                cmp_rows.append(c)
            val["phaseA_2x3"] = {"S": pa.get("S_pairs_per_replication"), "reps": pa.get("reps"), "rows": cmp_rows,
                                 "n_compared": len(zs), "max_abs_z": float(np.max(np.abs(zs))) if zs else None,
                                 "chi2": float(np.sum(np.square(zs))) if zs else None}
        except Exception as ex:                                           # file being written by the other session
            val["phaseA_2x3_error"] = repr(ex)
    return val


def symmetry_overall(summ):
    """All z-scores of the components of the NS field orthogonal to E (6 entries, 5 degrees of freedom, per b and field)."""
    z = np.array([np.array(r["symmetry"][k]["orth_mean"]) / np.array(r["symmetry"][k]["orth_se"])
                  for r in summ for k in ("sym_b", "sym_2b")]).ravel()
    return {"n_z": int(z.size), "max_abs_z": float(np.abs(z).max()), "n_abs_z_above_2": int((np.abs(z) > 2).sum()),
            "expected_above_2": float(0.0455 * z.size), "rms_z": float(np.sqrt(np.mean(z * z))),
            "rms_z_expected": float(np.sqrt(5.0 / 6.0)),
            "max_abs_orth": float(max(r["symmetry"][k]["max_abs_orth"] for r in summ for k in ("sym_b", "sym_2b"))),
            "min_abs_parallel": float(min(abs(r["symmetry"][k]["parallel"]) for r in summ for k in ("sym_b", "sym_2b")))}


def macros(summ):
    by = {r["b"]: r for r in summ}
    src = lambda b, key: f"extra/ns.json summary b={b}: {key}"
    mac = {}
    res = [r["b"] for r in summ if r["ns"]["naive_ratio_resolved_3se"]]
    if res:
        b = max(res)
        e, x, d = by[b]["ns"], by[b]["exact"], by[b]["ns_minus_exact"]
        mac["XnsNaiveB"] = (str(b), "extra/ns.json: largest b where the weight-2 ratio of NS is resolved (both zeros beyond 3 s.e.)")
        mac["XnsNaiveRatio"] = (xc.pm(e["naive_over_plain"], e["naive_over_plain_se"]), src(b, "ns.naive_over_plain (weight-2 zero / Muon(b) zero, Newton-Schulz, jackknife s.e.)"))
        mac["XnsNaiveRatioExact"] = (xc.pm(x["naive_over_plain"], x["naive_over_plain_se"]), src(b, "exact.naive_over_plain (same samples, exact polar)"))
        mac["XnsNaiveRatioDiff"] = (xc.pm(d["naive_over_plain"], d["naive_over_plain_se"]), src(b, "ns_minus_exact.naive_over_plain (paired jackknife s.e.)"))
    for b in BS:
        if b not in by:
            continue
        for mp, tag in (("ns", ""), ("exact", "Exact")):
            e = by[b][mp]
            mac[f"XnsCorrRatio{tag}{WORD[b]}"] = (xc.pm(100 * e["corr_over_plain2"], 100 * e["corr_over_plain2_se"]),
                                                  src(b, f"{mp}.corr_over_plain2, PERCENT, signed (corrected zero / Muon(2b) zero, jackknife s.e.)"))
            mac[f"XnsCorrBound{tag}{WORD[b]}"] = (f"{np.ceil(1e4 * e['corr_over_plain2_bound_2se']) / 100:.2f}",
                                                  src(b, f"{mp}.corr_over_plain2_bound_2se, PERCENT: |ratio| + 2 s.e. (corrected zero "
                                                         + ("resolved" if e["corr_resolved_2se"] else "NOT resolved") + " at 2 s.e.)"))
        d = by[b]["ns_minus_exact"]
        mac[f"XnsCorrRatioDiff{WORD[b]}"] = (xc.pm(100 * d["corr_over_plain2"], 100 * d["corr_over_plain2_se"]),
                                             src(b, "ns_minus_exact.corr_over_plain2, PERCENT (paired jackknife s.e.)"))
    if summ:
        b = max(by)
        e, x, d = by[b]["ns"], by[b]["exact"], by[b]["ns_minus_exact"]
        mac["XnsBmax"] = (str(b), "extra/ns.json: largest batch size")
        mac["XnsMuonConst"] = (xc.pm(e["b_nuc_plain"], e["b_nuc_plain_se"]), src(b, "ns.b_nuc_plain = b x nuclear norm of the zero of Phi_b, Newton-Schulz"))
        mac["XnsMuonConstExact"] = (xc.pm(x["b_nuc_plain"], x["b_nuc_plain_se"]), src(b, "exact.b_nuc_plain (same samples, exact polar)"))
        mac["XnsMuonZeroRatio"] = (xc.pm(d["plain_ns_over_exact"], d["plain_ns_over_exact_se"]), src(b, "ns_minus_exact.plain_ns_over_exact: Muon zero of NS / of the exact polar"))
        mac["XnsSlopeRatio"] = (xc.pm(e["slope_ratio"], e["slope_ratio_se"]), src(b, "ns.slope_ratio: slope of Phi_2b / slope of Phi_b at 0, Newton-Schulz (prediction sqrt 2)"))
        mac["XnsReps"] = (str(min(r["reps"] for r in summ)), "extra/ns.json: replications per batch size (smallest)")
        mac["XnsPairs"] = (xc.sci(float(min(r["reps"] for r in summ)) * 1e6, 1), "extra/ns.json: nested pairs per batch size = reps x S (S = 1e6)")
    return mac


def finalize(wall=None, args=None):
    rows = xc.read_lines(LINES)
    seen, uniq = set(), []
    for r in rows:                                   # one line per (b, rep): a resubmission may repeat tasks
        if (r["b"], r["rep"]) not in seen:
            seen.add((r["b"], r["rep"]))
            uniq.append(r)
    rows = uniq
    if not rows:
        print("no lines yet")
        return
    summ = aggregate(rows)
    S = sorted({r["S"] for r in rows})
    res = {"meta": xc.meta(name=NAME, size="2x3", noise="i.i.d. entries Exp(1) - 1; batch means exact Gamma(b,1)/b - 1; nested pair",
                           maps={"exact": "closed-form polar (phaseA_mean_field.Proj2)",
                                 "ns": f"X = G/(|G|_F + {EPS}); {NS_STEPS} x quintic ({NS_A}, {NS_B}, {NS_C}); float64"},
                           method="scalar equation along the all-ones matrix, common random numbers, phase A's secant; same samples for both maps",
                           batch_sizes=BS, S_pairs_per_replication=S, seed=[SEED, TAG, "b", "rep"], tasks_done=len(rows),
                           reps_per_b={str(b): sum(r["b"] == b for r in rows) for b in BS},
                           core_seconds=float(sum(r["seconds"] for r in rows)), jobs=xc.read_lines(JOBS),
                           wall_seconds=float(sum(j["wall_seconds"] for j in xc.read_lines(JOBS))),
                           workers=(args.workers if args else None)),
           "naive_ratio_predicted": NAIVE_RATIO, "summary": summ, "validation": validation(summ),
           "symmetry_overall": symmetry_overall(summ), "replications": rows}
    p = xc.dump(f"{NAME}.json", res)
    pm_ = xc.write_macros(NAME, macros(summ))
    for r in summ:
        for mp in MAPS:
            e = r[mp]
            print(f"b={r['b']:3d} {mp:5s} R={r['reps']:3d}  plain={e['plain']:.6f}+-{e['plain_se']:.1e}  plain2={e['plain2']:.6f}+-{e['plain2_se']:.1e}  "
                  f"corr={e['corr']:+.2e}+-{e['corr_se']:.1e}  naive={e['naive']:.6f}+-{e['naive_se']:.1e}  "
                  f"corr/plain2={e['corr_over_plain2']:+.4f}+-{e['corr_over_plain2_se']:.4f}  naive/plain={e['naive_over_plain']:.4f}+-{e['naive_over_plain_se']:.4f}  "
                  f"slopes {e['slope_ratio']:.4f}")
        d = r["ns_minus_exact"]
        print(f"      ns-exact: corr/plain2 {d['corr_over_plain2']:+.4f}+-{d['corr_over_plain2_se']:.4f}  naive/plain {d['naive_over_plain']:+.4f}+-{d['naive_over_plain_se']:.4f}"
              f"  sym max|z| {r['symmetry']['sym_b']['max_abs_z']:.2f} / {r['symmetry']['sym_2b']['max_abs_z']:.2f}"
              + (f"  eps0 max diff {r['eps0']['max_abs_zero_difference']:.1e}" if "eps0" in r else ""))
    print("written", p, pm_, flush=True)


def selftest():
    rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 0]))
    G = rng.gamma(4, 1.0, size=(5000, K, D)) / 4 - 1.0 + 0.1
    ref = ns_reference(G)
    fast = ns_rows(np.ascontiguousarray(G.reshape(-1, K * D).T)).T.reshape(-1, K * D).reshape(-1, K, D)
    print("fast kernel vs matmul reference, max abs diff:", np.abs(ref - fast).max())
    U, s, Vt = np.linalg.svd(G, full_matrices=False)
    fs = quintic_scalar(s / (np.sqrt((s * s).sum(1, keepdims=True)) + EPS))
    spec = np.einsum("sik,sk,skj->sij", U, fs, Vt)
    print("matmul reference vs U f(sigma) V^T, max abs diff:", np.abs(ref - spec).max())
    print("singular values of NS(G): min %.4f max %.4f" % (fs.min(), fs.max()))
    print("oddness, max |NS(-G) + NS(G)|:", np.abs(ns_reference(-G) + ref).max())
    print("homogeneity, max |NS(7 G) - NS(G)| (eps=1e-7):", np.abs(ns_reference(7 * G) - ref).max(),
          " (eps=0):", np.abs(ns_reference(7 * G, 0.0) - ns_reference(G, 0.0)).max())
    P, Q = np.array([[0, 1], [1, 0.0]]), np.eye(3)[[2, 0, 1]]
    print("equivariance, max |NS(P G Q) - P NS(G) Q|:", np.abs(ns_reference(P @ G @ Q) - P @ ref @ Q).max())
    st = Stack(G - 0.1)
    print("Stack.ns_sum vs reference:", st.ns_sum(0.1), ref.sum(), "  Stack.exact_sum vs SVD polar:", st.exact_sum(0.1),
          np.einsum("sik,skj->", U, Vt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--S", type=int, default=1_000_000)
    ap.add_argument("--reps", type=int, default=48)
    ap.add_argument("--eps0-reps", type=int, default=2)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--time-one", type=int, default=0, help="time one task with this S, write nothing")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.time_one:
        r = one_task((8, 10 ** 6, a.time_one, 1))
        print(json.dumps({k: v for k, v in r.items()}, default=float, indent=1))
        return
    if a.finalize:
        return finalize()
    done = {(r["b"], r["rep"]) for r in xc.read_lines(LINES)}
    tasks = [(b, rep, a.S, a.eps0_reps) for rep in range(a.reps) for b in B_ORDER if (b, rep) not in done]
    print(f"{len(tasks)} tasks ({len(done)} already done), S={a.S}, reps={a.reps}, workers={a.workers}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one_task, tasks, chunksize=1)):
            xc.append_line(LINES, r)
            print(f"  {i + 1}/{len(tasks)} b={r['b']} rep={r['rep']} {r['seconds']:.0f} s  ns corr={r['ns']['corr']:+.2e} "
                  f"exact corr={r['exact']['corr']:+.2e}  evals {r['n_eval']}  wall {time.time() - t0:.0f} s", flush=True)
    xc.append_line(JOBS, {"job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename.split(".")[0], "workers": a.workers,
                          "S": a.S, "reps_target": a.reps, "tasks": len(tasks), "wall_seconds": time.time() - t0})
    finalize(wall=time.time() - t0, args=a)


if __name__ == "__main__":
    main()
