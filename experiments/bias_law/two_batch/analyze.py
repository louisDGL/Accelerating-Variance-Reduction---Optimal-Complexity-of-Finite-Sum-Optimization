"""Two-batch study: every number and figure of the report, from the merged result files.

Reads results/bias_law/two_batch/{phaseA_1x1, phaseA_1x3, phaseA_2x3, phaseA_direct, phaseA_extra, phaseB_zeros,
phaseB_runs, phaseC_cooldown, phaseD_momentum}.json (written by phaseA_mean_field.py and tb_merge.py); writes
    results/bias_law/two_batch/report_numbers.json           every derived number, with its provenance
    theory/bias_law/notes/two_batch_correction_numbers.tex   the same as LaTeX macros, and the rows of the tables
    figures/bias_law/fig_twobatch_bias.{pdf,png}             the figure of the report
No number of the report is typed by hand. Usage: python3 analyze.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "results", "bias_law", "two_batch")
NOTES = os.path.join(ROOT, "theory", "bias_law", "notes")
sys.path.insert(0, os.path.join(ROOT, "experiments", "bias_law", "paper_figures"))
from common import style, OI, save  # noqa: E402  (plot style of the bias-law figures)

SQ2 = float(np.sqrt(2.0))
NUM = {}            # name -> (latex string, provenance)
WORD = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo", 64: "Sixtyfour", 128: "Onetwoeight",
        256: "Twofivesix"}


def put(name, tex, src):
    assert name.isalpha(), name
    assert name not in NUM, name
    NUM[name] = (tex, src)


def sci(x, digits=1):
    """LaTeX for a number in scientific notation, e.g. 2.3\\cdot10^{-4}."""
    if x == 0 or not np.isfinite(x):
        return "0" if x == 0 else r"\infty"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    if round(abs(m), digits) >= 10.0:
        m, e = m / 10.0, e + 1
    return f"{m:.{digits}f}\\cdot10^{{{e}}}"


def sci_up(x, digits=1):
    """Scientific notation with the mantissa rounded upwards: for upper limits."""
    e = int(np.floor(np.log10(abs(x))))
    m = np.ceil(x / 10.0 ** e * 10 ** digits - 1e-9) / 10 ** digits
    if m >= 10.0:
        m, e = m / 10.0, e + 1
    return f"{m:.{digits}f}\\cdot10^{{{e}}}"


def pm(x, se, digits=None):
    """value +- s.e. with the digits set by the s.e."""
    if digits is None:
        digits = max(0, int(-np.floor(np.log10(se))) + 1) if se > 0 else 4
    return f"{x:.{digits}f}\\pm{se:.{digits}f}"


def scipm(x, se):
    """(m +- s) 10^e with the exponent of x."""
    if x == 0 or not np.isfinite(x):
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    d = 2 if se / 10.0 ** e >= 0.005 or se == 0 else 3 if se / 10.0 ** e >= 0.0005 else 4
    return f"({x / 10.0 ** e:.{d}f}\\pm{se / 10.0 ** e:.{d}f})\\cdot10^{{{e}}}"


def pct(x, se):
    """A fraction and its s.e., in percent, with the digits set by the s.e."""
    d = 2 if 100 * se < 0.095 else 1
    return f"{100 * x:.{d}f}\\pm{100 * se:.{d}f}"


def pct_or_lim(x, se, ok):
    """A fraction in percent with its s.e. or, when its numerator is not resolved, the upper limit value + 2 s.e.,
    rounded upwards."""
    if ok:
        return pct(x, se)
    u = 100 * (x + 2 * se)
    assert np.isfinite(u) and u > 0, (x, se)
    v = np.ceil(10 * u - 1e-9) / 10
    return f"<{v:.1f}" if v < 10 else f"<{np.ceil(u - 1e-9):.0f}"


def gap_resolved(e):
    """Excess loss at a pooled mean: resolved above three noise floors in norm units (nine in squares); the floor is the
    expectation tr(Sigma Cov) / (2 chains) of the excess loss of a noisy mean without bias."""
    return e["pooled_gap"] > 9 * e.get("pooled_gap_floor", 0.0)


def dist_resolved(e):
    """Distance to the minimizer of a pooled mean: resolved above three noise floors sqrt(tr Cov / chains)."""
    return e["pooled_dist"] > 3 * np.sqrt(e["tail_var_trace"] / e["chains"])


def rng_str(vals):
    """Range 'min to max' of percentages: two decimals below 1, one below 10, none above."""
    f = lambda v: f"{v:.2f}" if v < 0.995 else (f"{v:.1f}" if v < 9.95 else f"{v:.0f}")
    return f"{f(min(vals))} to {f(max(vals))}"


def up(v, nd):
    """v rounded upwards to nd decimals (for a bound printed after "at most")."""
    return f"{math.ceil(v * 10 ** nd - 1e-9) / 10 ** nd:.{nd}f}"


def down(v, nd):
    """v rounded downwards to nd decimals (for a bound printed after "at least")."""
    return f"{math.floor(v * 10 ** nd + 1e-9) / 10 ** nd:.{nd}f}"


ROUNDING = 1e-11                                             # tail averages below this are rounding of the running sum


def lim(e):
    """Pooled bias of runs: value and jackknife s.e., or an upper limit when it is within three noise floors (the
    nuclear norm of a noisy mean is positive even when the bias is zero)."""
    if e["bias"] < 1e-9:                                     # the rounding error of the computed minimizer
        return sci(e["bias"], 0)
    if e["bias"] > 3 * e.get("bias_noise_floor", 0.0):
        return scipm(e["bias"], e["bias_se"])
    return "<" + sci_up(e["bias"] + 2 * e["bias_se"])


def resolved(e):
    return e["bias"] > 3 * e.get("bias_noise_floor", 0.0)


def kept_ratio(r, m2):
    """|grad F|_* at the pooled tail average of a method over that of its reference, with the standard error of the
    ratio (independent chains, delta method)."""
    kg = r["bias"] / m2["bias"]
    return kg, kg * np.hypot(r["bias_se"] / r["bias"], m2["bias_se"] / m2["bias"])


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def load_extra(name):
    """A result file of the complementary runs (results/.../extra/, written by extra/x_*.py), or None."""
    try:
        with open(os.path.join(RES, "extra", name)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def sgd_row(b, c=0.25):
    """Averaged minibatch SGD on the finite sum of phase B (extra/x_sgd.py, part 1), or None."""
    s = load_extra("sgd.json")
    for r in (s or {}).get("part1", {}).get("rows", []):
        if r["method"] == "sgd" and r["b"] == b and abs(r["c"] - c) < 1e-12:
            return r
    return None


def sgd_gap(b, c=0.25):
    """Excess loss F - F(W_LS) of the tail average of one chain of averaged SGD at the last checkpoint: mean and s.e.
    over the chains, from the per-chain arrays of extra/sgd_tasks.jsonl and the instance stored in phaseB_runs.json
    (keys W_ls, sigma); None if a file or a key is absent."""
    runs = load("phaseB_runs.json")
    path = os.path.join(RES, "extra", "sgd_tasks.jsonl")
    if not (runs and "W_ls" in runs and os.path.exists(path)):
        return None
    W, S = np.array(runs["W_ls"]), np.array(runs["sigma"])
    tails = []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("part") == "B" and r.get("method") == "sgd" and r["b"] == b and abs(r["c"] - c) < 1e-12:
                tails.append(np.array(r["tail"])[-1])
    if not tails:
        return None
    D = np.concatenate(tails) - W
    g = 0.5 * np.einsum("cij,jk,cik->c", D, S, D)
    return float(g.mean()), float(g.std(ddof=1) / np.sqrt(len(g))), int(len(g))


def extra_sgd(B, Cres):
    """Macros that compare the main runs with averaged SGD (extra/sgd.json); nothing if the file is absent."""
    s = load_extra("sgd.json")
    if not s:
        return
    src = "extra/sgd.json part1"
    for b in (1, 8):
        r = sgd_row(b)
        if not (r and B and ("R2", b) in B["runs"]):
            continue
        e, w = r["checkpoints"][-1], WORD[b]
        if "BsgdChains" not in NUM:
            put("BsgdChains", str(r["chains"]), src + ": chains of each row")
        for m, tag in (("R2", "Rtwo"), ("muon_2b", "Mtwob"), ("saga_muon_fixed", "SagaMuon")):
            if (m, b) not in B["runs"]:
                continue
            f = B["runs"][(m, b)]["checkpoints"][-1]
            ratio = f["tail_dist_mean"] / e["tail_dist_mean"]
            se = ratio * np.hypot(f["tail_dist_se"] / f["tail_dist_mean"], e["tail_dist_se"] / e["tail_dist_mean"])
            put(f"Bsgd{tag}OverSgdAvg{w}", pm(ratio, se),
                f"phaseB_runs.json {m} b={b} tail_dist_mean / {src} sgd c=1/4 b={b} tail_dist_mean (independent means, delta method)")
            sg = sgd_gap(b)
            if sg and "tail_gap_mean" in f:
                rg = f["tail_gap_mean"] / sg[0]
                rgs = rg * np.hypot(f["tail_gap_se"] / f["tail_gap_mean"], sg[1] / sg[0])
                put(f"Bsgd{tag}GapOverSgdAvg{w}", pm(rg, rgs),
                    f"phaseB_runs.json {m} b={b} tail_gap_mean / excess loss of one averaged SGD run (extra/sgd_tasks.jsonl, c=1/4, {sg[2]} chains), independent means, delta method")
    cd = load_extra("cdiag.json")                            # bias on the cooldown instance (b = 16, decaying lengths)
    if Cres and cd:
        S, c = Cres
        for m, tag in (("muon_2b", "Mtwob"), ("R2", "Rtwo"), ("R1", "Rone")):
            ck = cd["methods"][m]["by_checkpoint"]
            last = ck[max(ck, key=int)]
            sq = last["sqbias_deb"]
            sq = sq[0] if isinstance(sq, (list, tuple)) else sq
            fl = S[(m, 16)]["best"]["median"]
            put(f"CbiasOverFloor{tag}", f"{sq / fl:.2f}",
                f"extra/cdiag.json methods.{m} last checkpoint sqbias_deb / phaseC_cooldown.json {m} b=16 best median (two schedules; no error bar)")
            put(f"CfloorOverBias{tag}", f"{fl / sq:.1f}",
                f"phaseC_cooldown.json {m} b=16 best median / extra/cdiag.json methods.{m} last checkpoint sqbias_deb (two schedules; no error bar)")
            cr = load_extra("coolr.json")                    # the same floor on the grid refined around the selection
            if m == "R2" and cr and not cr.get("missing_shards"):
                fine = cr["per_instance"]["0"]["16"][m]["fine"]["median"]
                put("XcoolrFineFloorRtwo", sci(fine), "extra/coolr.json per_instance.0.16.R2.fine.median: median squared error at the cell "
                    "selected on the grid refined around the coarse selection, the talk's instance, b = 16")
                put("XcoolrFloorOverBiasRtwo", f"{fine / sq:.1f}", f"extra/coolr.json per_instance.0.16.{m}.fine.median (the cell "
                    f"selected on the grid refined around the coarse selection, the talk's instance) / extra/cdiag.json "
                    f"methods.{m} last checkpoint sqbias_deb (two schedules; no error bar)")
    if Cres and "part2" in s:
        S, c = Cres
        P = {e["b"]: e["selected"] for e in s["part2"]["batches"]}
        put("CsgdLrgrid", ",\\,".join(f"{x:g}" for x in sorted(s["part2"]["lr0_extension"] + s["part2"]["lr0_grid"])),
            "extra/sgd.json part2: grid of lr0 with its extension")
        for b, sel in P.items():
            for m, tag in (("R2", "Rtwo"), ("muon_2b", "Mtwob")):
                if (m, b) in S:
                    put(f"Csgd{tag}OverSgd{WORD[b]}", f"{S[(m, b)]['best']['median'] / sel['median']:.1f}",
                        f"phaseC_cooldown.json {m} b={b} best median / extra/sgd.json part2 selected median (10 evaluation seeds each)")


# ----------------------------------------------------------------------------------------------------------------------
# Phase A: zeros of the mean fields, i.i.d. noise
# ----------------------------------------------------------------------------------------------------------------------
def phase_a():
    out = {}
    a11 = load("phaseA_1x1.json")
    if a11:
        rows = a11["rows"]
        big = rows[-1]
        put("AoneNaive", f"{big['naive_over_plain']:.4f}", f"phaseA_1x1.json, b={big['b']}")
        put("AonePlainConst", f"{big['b'] * big['plain']:.4f}", f"phaseA_1x1.json, b={big['b']}: b x zero")
        put("AoneCorrConst", sci(abs(big['b'] ** 2 * big['corr'])), f"phaseA_1x1.json, b={big['b']}: b^2 x |zero|")
        r4 = [r for r in rows if r["b"] == 4][0]
        put("AoneCorrAtFour", sci(abs(r4["corr"])), "phaseA_1x1.json, b=4, |zero|")
        put("AonePlainAtFour", sci(abs(r4["plain"])), "phaseA_1x1.json, b=4")
        put("AonePlainTwoAtFour", sci(abs(r4["plain2"])), "phaseA_1x1.json, b=4: zero of Phi_8")
        sl = np.polyfit(np.log([r["b"] for r in rows if r["b"] >= 64]),
                        np.log([abs(r["corr"]) for r in rows if r["b"] >= 64]), 1)[0]
        put("AoneCorrSlope", f"{sl:.2f}", "phaseA_1x1.json, log-log slope of |zero| over b >= 64")
        put("AoneCorrLimit", f"{big['b'] ** 2 * big['corr'] * 1e4:.2f}\\cdot10^{{-4}}", f"phaseA_1x1.json, b={big['b']}: b^2 x corrected zero, signed (formal value -1/1080 = -9.26e-4)")
        put("AoneCorrLimitE", f"{big['b'] ** 2 * big['corr'] * 1e4:.2f}", f"phaseA_1x1.json, b={big['b']}: 1e4 x b^2 x corrected zero, signed")
        sel = [r for r in rows if r["b"] in (1, 2, 4, 8, 64)]
        put("AoneBsqList", ",\\ ".join(f"{r['b'] ** 2 * r['corr'] * 1e4:+.2f}" for r in sel), "phaseA_1x1.json: 1e4 x b^2 x corrected zero at b = " + ", ".join(str(r["b"]) for r in sel))
        for bq in (8, 64):
            rq = [r for r in rows if r["b"] == bq][0]
            put("AoneKept" + WORD[bq], f"{100 * rq['corr'] / rq['plain2']:.3f}", f"phaseA_1x1.json b={bq}: corrected zero / zero of Muon(2b), percent, with its sign")
        out["1x1"] = rows
    sec = {}
    for size, tag in (("1x3", "Athree"), ("2x3", "Atwo")):
        a = load(f"phaseA_{size}.json")
        if not a:
            continue
        sc = np.sqrt(a["K"] * a["d"])
        S = a["summary"]
        sec[size] = {r["b"]: r for r in S}
        out[size] = (S, sc)
        put(tag + "Pairs", sci(a["S_pairs_per_replication"] * a["reps"], 0), f"phaseA_{size}.json: S x reps, per batch size")
        last = S[-1]
        put(tag + "PlainConst", pm(last["b"] * sc * last["plain"], last["b"] * sc * last["plain_se"]),
            f"phaseA_{size}.json, b={last['b']}: b |G_b|_*")
        fits = {(f["key"], f["bmin"], f["bmax"]): f for f in a["fits"]}
        f = fits[("plain", 4, S[-1]["b"])]
        put(tag + "PlainSlope", pm(f["slope"], f["boot_se"]), f"phaseA_{size}.json fit plain b>=4")
        for b in (2, 8, 32):
            r = sec[size][b]
            put(tag + "Naive" + WORD[b], pm(r["naive_over_plain"], r["naive_over_plain_se"]), f"phaseA_{size}.json b={b}: zero(weight 2) / zero(Muon b)")
            put(tag + "SlopeRatio" + WORD[b], f"{r['slope_2b'] / r['slope_b']:.3f}", f"phaseA_{size}.json b={b}: slope of Phi_2b / slope of Phi_b at 0")
        ok = [r for r in S if abs(r["corr"]) > 2 * r["corr_se"]]
        put(tag + "SecResolved", ", ".join(str(r["b"]) for r in ok) if ok else "none", f"phaseA_{size}.json (secant): b with |corr| > 2 s.e.")
    d = load("phaseA_direct.json")
    out["direct"] = {}
    if d:
        for size, tag in (("1x3", "Athree"), ("2x3", "Atwo"), ("3x3", "Asq")):
            e = d["sizes"].get(size)
            if not e:
                continue
            sc = e["rows"][0]["nuc_scale"]
            out["direct"][size] = e
            put(tag + "DirPairs", sci(sum(r["pairs"] for r in e["rows"]), 1), f"phaseA_direct.json {size}: nested pairs, all batch sizes")
            put(tag + "DirResolved", ", ".join(str(b) for b in e["resolved_b"]) or "none", f"phaseA_direct.json {size}: b with |corrected zero| > 2 s.e.")
            put(tag + "DirBmax", str(e["rows"][-1]["b"]), f"phaseA_direct.json {size}: largest batch size")
            put(tag + "DirBlist", ",".join(str(r["b"]) for r in e["rows"]), f"phaseA_direct.json {size}: batch sizes")
            put(tag + "DirBsqList", ",\\ ".join(f"{1e3 * r['b'] ** 2 * sc * r['corr_zero']:.2f}\\pm{1e3 * r['b'] ** 2 * sc * r['corr_zero_se']:.2f}" for r in e["rows"]),
                f"phaseA_direct.json {size}: 1e3 x b^2 x corrected zero (nuclear norm, signed) and its s.e., at b = " + ", ".join(str(r["b"]) for r in e["rows"]))
            for r in e["rows"]:
                b = r["b"]
                z, zse = sc * r["corr_zero"], sc * r["corr_zero_se"]
                put(tag + "DirZero" + WORD[b], scipm(z, zse), f"phaseA_direct.json {size} b={b}: corrected zero (one Newton step), nuclear norm, signed, s.e.")
                put(tag + "DirBsq" + WORD[b], pm(b * b * z, b * b * zse), f"phaseA_direct.json {size} b={b}: b^2 x corrected zero (nuclear norm, signed)")
                # Muon at batch 2b (the same gradients): secant zero when available, otherwise the one-step value
                if size in sec and b in sec[size]:
                    den, den_src = sec[size][b]["plain2"] * sc, f"phaseA_{size}.json plain2"
                else:
                    den, den_src = abs(r["plain2_newton"]) * sc, "one-step zero of Phi_2b (first order)"
                put(tag + "DirRatio" + WORD[b], f"{100 * abs(z) / den:.2f}", f"phaseA_direct.json {size} b={b}: |corrected zero| / zero of Muon(2b) [{den_src}], percent")
                put(tag + "DirRatioHi" + WORD[b], f"{100 * (abs(z) + 2 * zse) / den:.2f}", f"same, with |zero| + 2 s.e., percent")
                put(tag + "DirPairs" + WORD[b], sci(r["pairs"], 1), f"phaseA_direct.json {size} b={b}: pairs")
            for key, nm in (("fit_corr_zero", "DirSlope"), ("fit_corr_zero_b_ge_2", "DirSlopeBgeTwo"), ("fit_corr_zero_b_ge_4", "DirSlopeBgeFour"),
                            ("fit_hc0_b_ge_2", "DirHcSlope"), ("fit_hb0_b_ge_2", "DirHbSlope")):
                if key in e:
                    f = e[key]
                    put(tag + nm, pm(f["slope"], f["slope_se"], 2), f"phaseA_direct.json {size} {key}: weighted log-log fit over b in {f.get('b')}, chi2 {f['chi2']:.1f} / {f['dof']} dof")
            # consistency of the one-step zero with the secant zero where the secant resolves it
            if size in sec:
                chk = [(b, sc * sec[size][b]["corr"], sc * sec[size][b]["corr_se"], sc * r["corr_zero"]) for r in e["rows"]
                       for b in [r["b"]] if b in sec[size] and abs(sec[size][b]["corr"]) > 3 * sec[size][b]["corr_se"]]
                if chk:
                    txt = "; ".join(f"b={b}: secant {scipm(s, sse)}, one step {sci(n, 2)}" for b, s, sse, n in chk)
                    put(tag + "DirCheck", txt, f"phaseA_{size}.json against phaseA_direct.json where the secant zero is resolved at 3 s.e.")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Complements: noise of the step, radial component
# ----------------------------------------------------------------------------------------------------------------------
def extra():
    x = load("phaseA_extra.json")
    if not x:
        return None
    N = {r["b"]: r for r in x["step_noise"]}
    for b in (1, 8, 64):
        if b not in N:
            continue
        r = N[b]
        for k, kk in (("muon_b", "Mb"), ("muon_2b", "Mtwob"), ("R1", "Rone"), ("R2", "Rtwo")):
            put(f"Enoise{kk}{WORD[b]}", f"{r[k]['second_moment']:.3f}", f"phaseA_extra.json b={b} {k}: E|O|_F^2 at G = 0")
        for k, kk in (("muon_b", "Mb"), ("R1", "Rone"), ("R2", "Rtwo")):
            put(f"Evar{kk}{WORD[b]}", f"{r[k]['avg_variance_over_muon_2b']:.2f}", f"phaseA_extra.json b={b} {k}: 2 cov / cov(Muon 2b)")
        put(f"EopRone{WORD[b]}", f"{r['R1']['max_op_norm']:.2f}", f"phaseA_extra.json b={b}: largest operator norm of R1 over 20000 draws")
    put("EgaussRone", f"{x['gaussian_1d']['R1_second_moment']:.3f}", "3 - sqrt(2): sign steps, Gaussian noise")
    put("EgaussRtwo", f"{x['gaussian_1d']['R2_second_moment']:.3f}", "5/2 - sqrt(2)")
    R = x["radial"]
    if R:
        bs = sorted({r["b"] for r in R}); radii = sorted({r["r"] for r in R})
        put("ErBatches", ", ".join(map(str, bs)), "phaseA_extra.json radial: batch sizes")
        put("ErDirs", str(R[0]["directions"]), "phaseA_extra.json radial: directions")
        put("ErPairs", sci(R[0]["pairs"], 0), "phaseA_extra.json radial: pairs per batch size")
        for kind, nm in (("corr", "Corr"), ("m2b", "Mtwob")):
            bad = [r for r in R if r[kind]["n_negative_3se"] > 0]
            rmax_bad = max([r["r"] for r in bad], default=0.0)
            put(f"ErNeg{nm}", f"{rmax_bad:g}" if bad else "none", f"phaseA_extra.json: largest r (in units of b^(-1/2)) with a direction whose radial component is negative by 3 s.e., {kind}")
            pos = [rad for rad in radii if all(r[kind]["min"] - 3 * r[kind]["min_se"] > 0 for r in R if r["r"] == rad)]
            first = min([rad for rad in radii if all(q in pos for q in radii if q >= rad)], default=None)
            put(f"ErPosFrom{nm}", f"{first:g}" if first is not None else "n/a", f"phaseA_extra.json: smallest r from which the minimum over directions and batch sizes stays positive by 3 s.e., {kind}")
        far = [r for r in R if r["r"] == max(radii)]
        put("ErFarCorr", f"{min(r['corr']['min'] for r in far):.3f}", f"phaseA_extra.json: min radial component of the corrected field at r = {max(radii):g}")
    return x


# ----------------------------------------------------------------------------------------------------------------------
# Phase B: the finite sum of the paper's Figure 3
# ----------------------------------------------------------------------------------------------------------------------
BM = {"muon_b": "Mb", "muon_2b": "Mtwob", "R1": "Rone", "R2": "Rtwo", "naive": "Naive", "saga_muon_fixed": "SagaMuon",
      "saga_muon_nuc": "SagaNuc", "saga_euclid": "Saga"}


def phase_b():
    zeros = load("phaseB_zeros.json")
    runs = load("phaseB_runs.json")
    out = {"zeros": None, "runs": None}
    if zeros:
        Z = {row["b"]: row for row in zeros["summary"]}
        zsrc = "phaseB_zeros.json"
        bb = load_extra("bigb.json")                         # the same instance: more replications at b >= 8, b up to 256
        if bb is None:                                       # its macros must then be absent too (the note needs both)
            assert not os.path.exists(os.path.join(RES, "extra", "bigb_macros.json")), \
                "extra/bigb_macros.json exists but extra/bigb.json cannot be read: the zeros would silently be those of the main file"
        else:                                                # present: it must be the complete run, never a silent fallback
            assert bb.get("summary") and not bb.get("smoke") and not bb.get("n_missing_shards") \
                and not bb.get("main_phase_shards_missing"), "extra/bigb.json is a smoke file or an incomplete run"
            pooled = {row["b"]: row for row in bb["summary"]}
            assert all(set(row["pairs_per_replication"]) == {zeros["S_pairs"]} for row in bb["summary"]), \
                "a pooled row of extra/bigb.json does not use the number of pairs printed by the note (BzeroPairs)"
            for b, row in Z.items():                         # a row without new replications must be the row of the main file
                if pooled[b]["reps"] == row["reps"]:
                    for k in ("muon_b", "muon_2b", "corrected", "naive"):
                        assert abs(pooled[b][k]["gnorm_of_mean_root"] / row[k]["gnorm_of_mean_root"] - 1) < 1e-9, (b, k)
                else:
                    assert pooled[b]["reps"] > row["reps"] and pooled[b].get("reps_old") == row["reps"], b
            out["zeros_main"] = Z
            Z = pooled
            zsrc = ("extra/bigb.json, summary (the replications of phaseB_zeros.json pooled with those of the "
                    "complementary run bigb)")
        out["zeros"], out["zsrc"] = Z, zsrc
        put("BzeroExactOne", f"{zeros['exact_b1']['gnorm_W_lad']:.4f}", "phaseB_zeros.json: |grad F(W_LAD)|_* (exact zero of Muon at b = 1)")
        put("BzeroPairs", sci(zeros["S_pairs"], 0), "phaseB_zeros.json: pairs per replication")
        MAINB = sorted(row["b"] for row in zeros["summary"])  # the batch sizes of the main phases: 1, ..., 64
        rp = sorted({Z[b]["reps"] for b in MAINB})
        put("BzeroReps", f"{rp[0]} to {rp[-1]}", f"{zsrc}: replications per batch size, b in {MAINB} (smallest and largest)")
        for b in MAINB:
            row = Z[b]
            w = WORD[b]
            for k, kk in (("muon_b", "Mb"), ("muon_2b", "Mtwob"), ("corrected", "Corr"), ("naive", "Naive")):
                put(f"Bzero{kk}{w}", sci(row[k]["gnorm_of_mean_root"]), f"{zsrc} b={b} {k}: |grad F|_* at the mean root (jackknife s.e. {row[k]['gnorm_of_mean_root_jk_se']:.1e}, {row['reps']} replications)")
            c, m2, m1 = row["corrected"], row["muon_2b"], row["muon_b"]
            g = m2["gnorm_of_mean_root"] / c["gnorm_of_mean_root"]
            gse = g * np.hypot(c["gnorm_of_mean_root_jk_se"] / c["gnorm_of_mean_root"], m2["gnorm_of_mean_root_jk_se"] / m2["gnorm_of_mean_root"])
            put(f"BzeroGain{w}", f"{g:.1f}", f"{zsrc} b={b}: muon_2b / corrected, mean roots (s.e. {gse:.1f})")
            put(f"BzeroGainSe{w}", f"{gse:.1f}", f"{zsrc} b={b}: s.e. of the gain (jackknife, delta method)")
            put(f"BzeroCorrSig{w}", f"{c['gnorm_of_mean_root'] / c['gnorm_of_mean_root_jk_se']:.1f}", f"{zsrc} b={b}: corrected zero in units of its s.e.")
            put(f"BzeroNaiveRatio{w}", f"{row['naive']['gnorm_of_mean_root'] / m1['gnorm_of_mean_root']:.3f}", f"{zsrc} b={b}: naive / muon_b")
            put(f"BzeroNaiveOverMtwob{w}", f"{row['naive']['gnorm_of_mean_root'] / m2['gnorm_of_mean_root']:.3f}", f"{zsrc} b={b}: naive / muon_2b, nuclear norms at the mean roots (first-order prediction 0.453)")
            put(f"BzeroKept{w}", f"{100 / g:.1f}\\pm{100 * gse / g ** 2:.1f}", f"{zsrc} b={b}: corrected / muon_2b, nuclear norms at the mean roots, percent (jackknife, delta method)")
            put(f"BzeroFrac{w}", pct(c["signed_fraction_of_muon_2b"], c["signed_fraction_of_muon_2b_se"]), f"{zsrc} b={b}: signed fraction of the zero of Muon(2b) kept by the corrected zero, percent (paired jackknife over {row['reps']} replications)")
            if "dist_ratio_to_muon_2b" in c:                 # the same zeros in distance to the minimizer (finding RC1)
                nv = row["naive"]
                put(f"BzeroDistKept{w}", pct(c["dist_ratio_to_muon_2b"], c["dist_ratio_to_muon_2b_se"]), f"{zsrc} b={b}: distance to W_LS of the corrected zero / that of the zero of Muon(2b), mean roots, percent (paired jackknife over {row['reps']} replications)")
                put(f"BzeroDistNaive{w}", pct(nv["dist_ratio_to_muon_2b"], nv["dist_ratio_to_muon_2b_se"]), f"{zsrc} b={b}: distance to W_LS of the zero of the field with the weight 2 / that of the zero of Muon(2b), mean roots, percent (paired jackknife over {row['reps']} replications)")
                put(f"BzeroFlatCorr{w}", f"{100 * c['flat_share']:.1f}", f"{zsrc} b={b}: share (percent) of the squared distance to W_LS of the corrected zero carried by the eigenvector of the second-moment matrix of the inputs with the smallest eigenvalue")
                put(f"BzeroFlatMtwob{w}", f"{100 * m2['flat_share']:.1f}", f"{zsrc} b={b}: share (percent) of the squared distance to W_LS of the zero of Muon(2b) carried by the eigenvector of the second-moment matrix of the inputs with the smallest eigenvalue")
            if "gap_ratio_to_muon_2b" in c:                  # and in excess loss F - F(W_LS), quadratic in the deviation
                put(f"BzeroGapKept{w}", pct(c["gap_ratio_to_muon_2b"], c["gap_ratio_to_muon_2b_se"]), f"{zsrc} b={b}: excess loss F - F(W_LS) at the corrected zero / at the zero of Muon(2b), mean roots, percent (paired jackknife over {row['reps']} replications)")
                put(f"BzeroGapNaive{w}", pct(row["naive"]["gap_ratio_to_muon_2b"], row["naive"]["gap_ratio_to_muon_2b_se"]), f"{zsrc} b={b}: excess loss F - F(W_LS) at the zero of the field with the weight 2 / at the zero of Muon(2b), mean roots, percent (paired jackknife over {row['reps']} replications)")
                rt_ = float(np.sqrt(c["gap_ratio_to_muon_2b"]))
                put(f"BzeroGapRootKept{w}", f"{100 * rt_:.0f}", f"{zsrc} b={b}: square root of the excess-loss ratio corrected zero / zero of Muon(2b), percent (the ratio of the norms |(W - W_LS) Sigma^(1/2)|_F; s.e. {100 * c['gap_ratio_to_muon_2b_se'] / (2 * rt_):.2f}, delta method)")
        bz = [b for b in sorted(Z) if 2 <= b <= max(MAINB)]   # ranges quoted in the verdict: every batch size with zeros
                                                             # in 2 <= b <= 64 (distance: 2 <= b <= 8), pooled sizes included
        if bz and all("gap_ratio_to_muon_2b" in Z[b]["corrected"] for b in bz):
            cz = lambda b: Z[b]["corrected"]
            if "sigma_eigenvalues" in zeros:
                ev_ = sorted(zeros["sigma_eigenvalues"])
                put("BsigmaEigMinRoot", f"{np.sqrt(ev_[0]):.2f}", "phaseB_zeros.json: square root of the smallest eigenvalue of the second-moment matrix of the inputs (the weight of the flattest direction in the norm |(W - W_LS) Sigma^(1/2)|_F of the excess loss)")
            put("BzeroKeptRange", rng_str([100 * cz(b)["gnorm_of_mean_root"] / Z[b]["muon_2b"]["gnorm_of_mean_root"] for b in bz]), f"{zsrc}: range over b in {bz} of corrected / muon_2b, nuclear norms of the gradient at the mean roots, percent")
            put("BzeroGapKeptRange", rng_str([100 * cz(b)["gap_ratio_to_muon_2b"] for b in bz]), f"{zsrc}: range over b in {bz} of the excess-loss ratio corrected zero / zero of Muon(2b), percent")
            put("BzeroGapRootKeptRange", rng_str([100 * np.sqrt(cz(b)["gap_ratio_to_muon_2b"]) for b in bz]), f"{zsrc}: range over b in {bz} of the square root of the excess-loss ratio, percent")
            bsm = [b for b in bz if b <= 8]
            put("BzeroDistKeptRangeSmall", rng_str([100 * cz(b)["dist_ratio_to_muon_2b"] for b in bsm]), f"{zsrc}: range over b in {bsm} of the distance ratio corrected zero / zero of Muon(2b), percent")
        ex = lambda k, b0, b1: np.log(Z[b0][k]["gnorm_of_mean_root"] / Z[b1][k]["gnorm_of_mean_root"]) / np.log(b1 / b0)
        if 4 in Z and 32 in Z:
            put("BzeroCorrExp", f"{ex('corrected', 4, 32):.2f}", f"{zsrc}: log-ratio exponent of the corrected zero between b=4 and b=32")
            put("BzeroMuonExp", f"{ex('muon_2b', 4, 32):.2f}", f"{zsrc}: same for Muon(2b)")
        if 8 in Z and 64 in Z:
            put("BzeroCorrExpLate", f"{ex('corrected', 8, 64):.2f}", f"{zsrc}: log-ratio exponent of the corrected zero (nuclear norm) between b=8 and b=64")
            rel = lambda b: Z[b]["corrected"]["gnorm_of_mean_root_jk_se"] / Z[b]["corrected"]["gnorm_of_mean_root"]
            put("BzeroCorrExpLateSe", f"{np.hypot(rel(8), rel(64)) / np.log(8.0):.2f}", f"{zsrc}: s.e. of that exponent (jackknife s.e. of the two nuclear norms, delta method)")
            put("BzeroMuonExpLate", f"{ex('muon_2b', 8, 64):.2f}", f"{zsrc}: same for Muon(2b)")
            if "dist_of_mean_root" in Z[8]["corrected"]:
                dz = lambda b, k="corrected": Z[b][k]["dist_of_mean_root"]
                drel = lambda b: Z[b]["corrected"]["dist_of_mean_root_jk_se"] / dz(b)
                put("BzeroDistExpLate", f"{np.log(dz(8) / dz(64)) / np.log(8.0):.2f}", f"{zsrc}: log-ratio exponent of the distance to W_LS of the corrected zero between b=8 and b=64")
                put("BzeroDistExpLateSe", f"{np.hypot(drel(8), drel(64)) / np.log(8.0):.2f}", f"{zsrc}: s.e. of that exponent (jackknife s.e. of the two distances, delta method)")
                put("BzeroDistMuonExpLate", f"{np.log(dz(8, 'muon_2b') / dz(64, 'muon_2b')) / np.log(8.0):.2f}", f"{zsrc}: same exponent for the zero of Muon(2b)")
            sg = lambda b: Z[b]["corrected"]["signed_fraction_of_muon_2b"] * Z[b]["muon_2b"]["gnorm_of_mean_root"]
            put("BzeroSignedExp", f"{np.log(sg(8) / sg(32)) / np.log(4):.2f}", f"{zsrc}: log-ratio exponent between b=8 and b=32 of the component of the corrected zero along the zero of Muon(2b)")
        others = {k: v for k, v in zeros.get("instances", {}).items() if k != "4"}
        out["others"] = others
        for b in (2, 8, 32):
            vals, fr, dv, gv = [], [], [], []
            for k, v in sorted(others.items()):
                row = [r for r in v["summary"] if r["b"] == b]
                if row:
                    vals.append(100 * row[0]["corrected"]["gnorm_of_mean_root"] / row[0]["muon_2b"]["gnorm_of_mean_root"])
                    fr.append(pct(row[0]["corrected"]["signed_fraction_of_muon_2b"], row[0]["corrected"]["signed_fraction_of_muon_2b_se"]))
                    if "dist_ratio_to_muon_2b" in row[0]["corrected"]:
                        dv.append((100 * row[0]["corrected"]["dist_ratio_to_muon_2b"], 100 * row[0]["corrected"]["dist_ratio_to_muon_2b_se"]))
                    if "gap_ratio_to_muon_2b" in row[0]["corrected"]:
                        gv.append((100 * row[0]["corrected"]["gap_ratio_to_muon_2b"], 100 * row[0]["corrected"]["gap_ratio_to_muon_2b_se"]))
            if gv:
                put(f"BzeroGapKeptOther{WORD[b]}", " and ".join(f"{v:.1f}" for v, _ in gv), f"phaseB_zeros.json b={b}: excess loss, corrected zero / zero of Muon(2b), percent, on the instances {sorted(others)} (paired jackknife s.e. " + ", ".join(f"{e:.2f}" for _, e in gv) + ")")
            if dv:
                put(f"BzeroDistKeptOther{WORD[b]}", " and ".join(f"{v:.0f}" for v, _ in dv), f"phaseB_zeros.json b={b}: distance to W_LS, corrected zero / zero of Muon(2b), percent, on the instances {sorted(others)} (paired jackknife s.e. " + ", ".join(f"{e:.1f}" for _, e in dv) + ")")
            if vals:
                put(f"BzeroKeptOther{WORD[b]}", " and ".join(f"{v:.1f}" for v in vals), f"phaseB_zeros.json b={b}: corrected / muon_2b (nuclear norms, percent) on the instances {sorted(others)}")
                put(f"BzeroFracOther{WORD[b]}", "$ and $".join(fr), f"phaseB_zeros.json b={b}: signed fraction (percent) on the instances {sorted(others)}")
        if zeros.get("sigma_eigenvalues"):
            lam = zeros["sigma_eigenvalues"]
            put("BsigmaEigMin", f"{lam[0]:.3f}", "phaseB_zeros.json: smallest eigenvalue of the second-moment matrix X^T X / n of the inputs of the instance of Figure 3")
            put("BsigmaEigMax", f"{lam[-1]:.2f}", "phaseB_zeros.json: largest eigenvalue of the second-moment matrix of the inputs")
            put("BsigmaCond", f"{lam[-1] / lam[0]:.1f}", "phaseB_zeros.json: condition number of the second-moment matrix of the inputs")
        put("BzeroOtherReps", "--".join(str(x) for x in sorted({r["reps"] for v in others.values() for r in v["summary"]})), "phaseB_zeros.json: replications on the other instances")
    if runs:
        cps = runs["checkpoints"]
        R = {(r["method"], r["b"]): r for r in runs["runs"]}
        out["runs"], out["cps"] = R, cps
        put("BT", str(runs["T"]), "phaseB_runs.json")
        put("BlastLength", sci(runs["length_at_checkpoints"][-1]), "phaseB_runs.json: eta_T")
        ch = lambda m: sorted({R[k]["checkpoints"][-1]["chains"] for k in R if k[0] == m})
        put("Bchains", "/".join(map(str, ch("muon_2b"))), "phaseB_runs.json: chains of Muon(2b)")
        put("BchainsR", "/".join(map(str, ch("R2"))), "phaseB_runs.json: chains of R2")
        put("BchainsSaga", "/".join(map(str, ch("saga_euclid"))), "phaseB_runs.json: chains of Euclidean SAGA")
        for (m, b), rec in R.items():
            e = rec["checkpoints"][-1]
            w = WORD[b]; mm = BM[m]
            put(f"Brun{mm}{w}", lim(e), f"phaseB_runs.json {m} b={b}: |grad F|_* at the tail average pooled over {e['chains']} chains, at T, jackknife s.e. (noise floor {e['bias_noise_floor']:.1e}; upper limit = value + 2 s.e. when below three floors)")
            if "signed_fraction_of_muon_2b" in e and m in ("R1", "R2", "naive", "saga_muon_fixed"):
                put(f"BrunFrac{mm}{w}", pct(e["signed_fraction_of_muon_2b"], e["signed_fraction_of_muon_2b_se"]), f"phaseB_runs.json {m} b={b}: signed fraction of the bias of Muon(2b) at T, percent (jackknife over the chains of both)")
                if m == "R2":
                    put(f"BrunFracTrace{mm}{w}", ",\\ ".join(f"{100 * c['signed_fraction_of_muon_2b']:.1f}" for c in rec["checkpoints"]), f"phaseB_runs.json {m} b={b}: signed fraction of the bias of Muon(2b) kept by the pooled tail average of {m}, at the checkpoints {cps}, percent")
            put(f"Blast{mm}{w}", sci(e["last_dist_median"]), f"phaseB_runs.json {m} b={b}: median over chains of |W_T - W_LS|_F")
            put(f"Btail{mm}{w}", sci(e["tail_dist_mean"]), f"phaseB_runs.json {m} b={b}: mean over chains of |tail average - W_LS|_F at T")
        Z = out["zeros"]
        for b in sorted({k[1] for k in R}):
            w = WORD[b]
            if Z and b in Z and ("R2", b) in R:
                for m in ("R1", "R2"):
                    e = R[(m, b)]["checkpoints"][-1]
                    zc = Z[b]["corrected"]
                    rz = e["bias"] / zc["gnorm_of_mean_root"]
                    rz_se = rz * float(np.hypot(e["bias_se"] / e["bias"], zc["gnorm_of_mean_root_jk_se"] / zc["gnorm_of_mean_root"]))
                    put(f"BrunOverZero{BM[m]}{w}", f"{rz:.2f}", f"phaseB_runs.json {m} b={b}: bias (|grad F|_* at the pooled tail average) at T / {out['zsrc']} b={b}: corrected, gnorm_of_mean_root (s.e. of the ratio {rz_se:.2f}, delta method, the two estimates being independent)")
                e = R[("muon_2b", b)]["checkpoints"][-1]
                put(f"BrunOverZeroMtwob{w}", f"{e['bias'] / Z[b]['muon_2b']['gnorm_of_mean_root']:.3f}", f"phaseB_runs.json muon_2b b={b}: bias at T / {out['zsrc']} b={b}: muon_2b, gnorm_of_mean_root")
            if ("R2", b) in R and ("muon_2b", b) in R:
                e2, em = R[("R2", b)]["checkpoints"][-1], R[("muon_2b", b)]["checkpoints"][-1]
                e1 = R[("R1", b)]["checkpoints"][-1]
                put(f"BgainRunRtwo{w}", f"{em['bias'] / e2['bias']:.1f}", f"phaseB_runs.json b={b}: bias of Muon(2b) / bias of R2, runs at T")
                put(f"BgainRunRone{w}", f"{em['bias'] / e1['bias']:.1f}", f"phaseB_runs.json b={b}: bias of Muon(2b) / bias of R1, runs at T")
                for m_, e_ in (("R1", e1), ("R2", e2)):          # the same runs in excess loss F - F(W_LS)
                    if "gap_ratio_to_muon_2b" in e_ and "tail_gap_mean" in em:
                        put(f"BrunGapKept{BM[m_]}{w}", pct(e_["gap_ratio_to_muon_2b"], e_["gap_ratio_to_muon_2b_se"]), f"phaseB_runs.json b={b}: excess loss at the pooled tail average of {m_} / at that of Muon(2b), at T, percent (jackknife over the chains of both)")
                        rt = e_["tail_gap_mean"] / em["tail_gap_mean"]
                        rts = rt * np.hypot(e_["tail_gap_se"] / e_["tail_gap_mean"], em["tail_gap_se"] / em["tail_gap_mean"])
                        put(f"BtailGapRatio{BM[m_]}{w}", f"{100 * rt:.1f}", f"phaseB_runs.json b={b}: excess loss of the tail average of one run (mean over chains), {m_} / Muon(2b), at T, percent (s.e. {100 * rts:.2f}, delta method)")
                        rl = e_["last_gap_mean"] / em["last_gap_mean"]
                        rls = rl * np.hypot(e_["last_gap_se"] / e_["last_gap_mean"], em["last_gap_se"] / em["last_gap_mean"])
                        rm = e_["last_gap_median"] / em["last_gap_median"]
                        rms = rm * np.hypot(e_.get("last_gap_median_se", np.nan) / e_["last_gap_median"], em.get("last_gap_median_se", np.nan) / em["last_gap_median"])
                        put(f"BlastGapRatio{BM[m_]}{w}", f"{100 * rm:.0f}", f"phaseB_runs.json b={b}: excess loss of the last iterate (median over chains, as the distance of Table 1), {m_} / Muon(2b), at T, percent (s.e. of this ratio of medians {100 * rms:.0f}, bootstrap over the chains; ratio of the means: {100 * rl:.1f}, s.e. {100 * rls:.1f}, delta method)")
                        if np.isfinite(rms):
                            put(f"BlastGapRatioPm{BM[m_]}{w}", f"{100 * rm:.0f}\\pm{100 * rms:.0f}", f"phaseB_runs.json b={b}: excess loss of the last iterate, median over chains, {m_} / Muon(2b), at T, percent, +- s.e.: each median has the s.d. of the median over 1000 bootstrap resamples of its chains (tb_merge.chain_stats, fixed seed); the relative s.e. of the two methods, whose chains are independent, are added in quadrature")
                        eh_, emh = R[(m_, b)]["checkpoints"][-2], R[("muon_2b", b)]["checkpoints"][-2]
                        put(f"BtailGapRatioHalf{BM[m_]}{w}", f"{100 * eh_['tail_gap_mean'] / emh['tail_gap_mean']:.1f}", f"phaseB_runs.json b={b}: excess loss of the tail average of one run (mean over chains), {m_} / Muon(2b), at the checkpoint {cps[-2]} (T/2), percent")
                        put(f"BrunBiasShare{BM[m_]}{w}", f"{100 * e_['pooled_gap'] / e_['tail_gap_mean']:.0f}", f"phaseB_runs.json b={b}: excess loss at the pooled tail average of {m_} (bias) / mean excess loss of the tail average of one run, at T, percent (Muon(2b): {100 * em['pooled_gap'] / em['tail_gap_mean']:.0f})")
                for m_, e_ in (("R1", e1), ("R2", e2)):          # bias of the runs in distance to the minimizer (finding RC1)
                    if "dist_ratio_to_muon_2b" in e_:
                        put(f"BrunDistKept{BM[m_]}{w}", pct(e_["dist_ratio_to_muon_2b"], e_["dist_ratio_to_muon_2b_se"]), f"phaseB_runs.json b={b}: distance to W_LS of the pooled tail average of {m_} / that of Muon(2b), at T, percent (jackknife over the chains of both)")
                        put(f"BrunFlat{BM[m_]}{w}", f"{100 * e_['flat_share']:.1f}", f"phaseB_runs.json b={b}: share (percent) of the squared distance to W_LS of the pooled tail average of {m_} along the flattest eigenvector of the second-moment matrix of the inputs")
                put(f"BtailRatioRtwo{w}", f"{e2['tail_dist_mean'] / em['tail_dist_mean']:.2f}", f"phaseB_runs.json b={b}: one-run averaged distance, R2 / Muon(2b), at T")
                put(f"BtailRatioRone{w}", f"{e1['tail_dist_mean'] / em['tail_dist_mean']:.2f}", f"phaseB_runs.json b={b}: one-run averaged distance, R1 / Muon(2b), at T")
                rd_ = e2["last_dist_median"] / em["last_dist_median"]
                rds_ = rd_ * np.hypot(e2.get("last_dist_median_se", np.nan) / e2["last_dist_median"], em.get("last_dist_median_se", np.nan) / em["last_dist_median"])
                put(f"BlastRatioRtwo{w}", f"{rd_:.2f}", f"phaseB_runs.json b={b}: last-iterate distance (median), R2 / Muon(2b), at T (s.e. of this ratio of medians {rds_:.2f}, bootstrap over the chains)")
                if np.isfinite(rds_):
                    put(f"BlastRatioPmRtwo{w}", f"{rd_:.2f}\\pm{rds_:.2f}", f"phaseB_runs.json b={b}: last-iterate distance, median over chains, R2 / Muon(2b), at T, +- s.e.: each median has the s.d. of the median over 1000 bootstrap resamples of its chains (tb_merge.chain_stats, fixed seed); the relative s.e. of the two methods, whose chains are independent, are added in quadrature")
                # first checkpoint from which one averaged run of R2 is closer than one of Muon(2b)
                better = [R[("R2", b)]["checkpoints"][j]["tail_dist_mean"] < R[("muon_2b", b)]["checkpoints"][j]["tail_dist_mean"] for j in range(len(cps))]
                first = next((cps[j] for j in range(len(cps)) if all(better[j:])), None)
                put(f"BbreakEven{w}", str(first) if first else "none", f"phaseB_runs.json b={b}: first checkpoint from which the averaged run of R2 is closer to W_LS than that of Muon(2b) (checkpoints {cps})")
                # noise of the averaged iterate: standard deviation over chains (trace), R2 over Muon(2b)
                put(f"BsdRatioRtwo{w}", f"{np.sqrt(e2['tail_var_trace'] / em['tail_var_trace']):.2f}", f"phaseB_runs.json b={b}: s.d. over chains of the tail average, R2 / Muon(2b)")
                put(f"BsdRatioRone{w}", f"{np.sqrt(e1['tail_var_trace'] / em['tail_var_trace']):.2f}", f"phaseB_runs.json b={b}: same for R1")
    return out


def table_b(B, b):
    """LaTeX rows of the comparison at batch size b (decaying lengths, instance of Figure 3), at the last checkpoint."""
    R, Z = B["runs"], B["zeros"]
    spec = [("muon_b", "Muon, batch $b$", "muon_b"), ("muon_2b", "Muon, batch $2b$", "muon_2b"),
            ("R1", "two-batch R1 ($\\sqrt2$)", "corrected"), ("R2", "two-batch R2 ($\\sqrt2$)", "corrected"),
            ("saga_muon_fixed", "SAGA+Muon, lengths $\\eta_t$", None), ("saga_muon_nuc", "SAGA+Muon, the paper's scaled length", None),
            ("saga_euclid", "SAGA (Euclidean), step $1/(4\\max_i\\|x_i\\|^2)$", None)]   # gamma_euc of phaseB_dynamics.py
    buf, tab = "1 gradient", "$n\\times K$ table"
    cost = {"muon_b": ("$b$", "1", "--"), "muon_2b": ("$2b$", "1", "--"), "naive": ("$2b$", "2", buf), "R1": ("$2b$", "2", buf),
            "R2": ("$2b$", "3", buf), "saga_muon_fixed": ("$b$", "1", tab), "saga_muon_nuc": ("$b$", "1", tab),
            "saga_euclid": ("$b$", "0", tab)}
    rows = []
    for m, label, zk in spec:
        if (m, b) not in R:
            continue
        e = R[(m, b)]["checkpoints"][-1]
        zero = f"${sci(Z[b][zk]['gnorm_of_mean_root'], 2)}$" if (Z and zk and b in Z) else "0"
        g, p, mem = cost[m]
        bias_cell, tail_cell = lim(e), sci(e["tail_dist_mean"])
        gap_cell = sci(e["tail_gap_mean"]) if "tail_gap_mean" in e else "--"       # excess loss of one averaged run
        if m in ("saga_muon_nuc", "saga_euclid") and max(e["bias"], e["tail_dist_mean"]) < ROUNDING:
            # Same offset of the tail average for every chain, both methods and all batch sizes, growing with the
            # averaging window, while the last iterate is within 2e-14 of the minimizer: rounding of the running sum of
            # the tail average, not a distance reached (process/reviews/final2_numbers_headline.md, finding 4).
            bias_cell = tail_cell = "<10^{-11}"
            gap_cell = "<10^{-22}"                           # the square of that rounding offset
        rows.append(f"{label} & {g} & {p} & {zero} & ${bias_cell}$ & ${gap_cell}$ & ${tail_cell}$ & "
                    f"${sci(e['last_dist_median'])}$ \\\\")
    r = sgd_row(b)
    if r:                                                    # table-free and unbiased on a quadratic (complementary run)
        e = r["checkpoints"][-1]
        sg = sgd_gap(b)
        rows.append(f"SGD, averaged & $b$ & 0 & 0 & ${lim(e)}$ & ${sci(sg[0]) if sg else '--'}$ & ${sci(e['tail_dist_mean'])}$ & "
                    f"${sci(e['last_dist_median'])}$ \\\\")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------------------------------
# Phase C: geometric cooldown on the deck's benchmark
# ----------------------------------------------------------------------------------------------------------------------
CM = {"muon_b": "Mb", "muon_2b": "Mtwob", "R1": "Rone", "R2": "Rtwo", "saga_muon": "SagaMuon", "saga_euclid": "Saga"}


def phase_c():
    c = load("phaseC_cooldown.json")
    if not c:
        return None
    for r in c["summary"]:
        for cell in r["grid"] + [r["best"]]:
            for k in ("median", "min", "max", "select_median"):
                cell[k] = float("inf") if cell[k] is None else cell[k]
    S = {(r["method"], r["b"]): r for r in c["summary"]}
    put("Cpasses", str(c["passes"]), "phaseC_cooldown.json"); put("Cseeds", str(len(c["eval_seeds"])), "phaseC_cooldown.json: evaluation seeds")
    put("CseedsSelect", str(len(c["select_seeds"])), "phaseC_cooldown.json: selection seeds")
    put("Ccells", str(len(c["q_grid"]) * len(c["lr0_grid"])), "phaseC_cooldown.json: cells of the (q, lr0) grid")
    put("Cqgrid", ",\\,\\allowbreak ".join(f"{q:g}" for q in c["q_grid"]), "phaseC_cooldown.json: grid of q")
    put("Clrgrid", ",\\,\\allowbreak ".join(f"{q:g}" for q in c["lr0_grid"]), "phaseC_cooldown.json: grid of lr_0")
    put("Ccgrid", ",\\,".join(f"{q:g}" for q in c["saga_c_grid"]), "phaseC_cooldown.json: grid of c (Euclidean SAGA)")
    put("Cruns", str(len(c["runs"])), "phaseC_cooldown.json: number of runs")
    for (m, b), r in S.items():
        best = r["best"]
        put(f"Cbest{CM[m]}{WORD[b]}", sci(best["median"]), f"phaseC_cooldown.json {m} b={b}: median over the evaluation seeds of the cell selected on the selection seeds, q={best['q']}, lr0 or c={best['lr0']} (edge of the grid: q {best['on_edge_q']}, lr0 {best['on_edge_lr0']}; range [{best['min']:.1e}, {best['max']:.1e}])")
    for b in sorted({k[1] for k in S}):
        put(f"CratioRtwo{WORD[b]}", f"{S[('R2', b)]['best']['median'] / S[('muon_2b', b)]['best']['median']:.2f}", f"phaseC_cooldown.json b={b}: best median of R2 / best median of Muon(2b)")
        put(f"CratioRone{WORD[b]}", f"{S[('R1', b)]['best']['median'] / S[('muon_2b', b)]['best']['median']:.2f}", f"phaseC_cooldown.json b={b}: best median of R1 / best median of Muon(2b)")
    edge = sorted({m for (m, b), r in S.items() if r["best"]["on_edge_q"] or r["best"]["on_edge_lr0"]})
    put("Cedge", ", ".join(e.replace("_", r"\_") for e in edge) or "none", "phaseC_cooldown.json: methods whose best cell is on an edge of the grid for some batch size")
    # "At b = 16, ... of ... SAGA seeds diverge": runs of the selected cells (selection and evaluation seeds) whose final
    # squared error is above that of the start. Only Euclidean SAGA at b = 16 has such runs.
    ix = {k: i for i, k in enumerate(c["runs_columns"])}
    over = {}
    for (m, b), r in S.items():
        L = [x for x in c["runs"] if x[ix["method"]] == m and x[ix["b"]] == b and x[ix["lr0"]] == r["best"]["lr0"]
             and (m == "saga_euclid" or x[ix["q"]] == r["best"]["q"])]
        assert len(L) == len(c["select_seeds"]) + len(c["eval_seeds"]), (m, b, len(L))
        over[(m, b)] = sorted(x[ix["seed"]] for x in L if x[ix["final"]] is None or not x[ix["final"]] <= 1)
    assert [k for k, v in over.items() if v] == [("saga_euclid", 16)], {k: v for k, v in over.items() if v}
    put("CsagaOver", f"{len(over[('saga_euclid', 16)])}", "phaseC_cooldown.json: runs of the selected cell of Euclidean SAGA at b = 16 "
        f"(selection and evaluation seeds) whose final normalized squared error is above 1, seeds {over[('saga_euclid', 16)]}; "
        "no run of another selected cell of the table is above 1")
    put("CsagaSeeds", f"{len(c['select_seeds']) + len(c['eval_seeds'])}", "phaseC_cooldown.json: selection and evaluation seeds of a cell")
    return S, c


def table_c(Cres):
    S, c = Cres
    labels = [("muon_b", "Muon($b$)"), ("muon_2b", "Muon($2b$)"), ("R1", "R1"), ("R2", "R2"),
              ("saga_muon", "SAGA+Muon"), ("saga_euclid", "SAGA")]
    bs = sorted({k[1] for k in S})
    rows = []
    for m, label in labels:
        cells = []
        for b in bs:
            best = S[(m, b)]["best"]
            where = (f"c={best['lr0']:g}" if m == "saga_euclid" else f"{best['q']:g},\\,{best['lr0']:g}")
            star = "^{\\dagger}" if (best["on_edge_q"] and m != "saga_euclid") or best["on_edge_lr0"] else ""
            cells.append(f"${{{sci(best['median'])}}}{star}$ & ${where}$")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    sg = load_extra("sgd.json")
    P = {e["b"]: e["selected"] for e in (sg or {}).get("part2", {}).get("batches", [])}
    if all(b in P for b in bs):
        cells = [f"${{{sci(P[b]['median'])}}}$ & ${P[b]['q']:g},\\,{P[b]['lr0']:g}$" for b in bs]
        rows.insert(4, "SGD & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows), bs


# ----------------------------------------------------------------------------------------------------------------------
# Phase D: momentum
# ----------------------------------------------------------------------------------------------------------------------
def phase_d():
    d = load("phaseD_momentum.json")
    if not d:
        return None
    D = {(r["beta"], r["method"], r["b"]): r for r in d["rows"]}
    put("DT", str(d["rows"][0]["T"]), "phaseD_momentum.json")
    put("Dchains", "/".join(sorted({str(r["chains"]) for (_, m, _), r in D.items() if m == "mom_R2"})), "phaseD_momentum.json: chains of the rows mom_R2")
    put("DchainsMuon", "/".join(sorted({str(r["chains"]) for (_, m, _), r in D.items() if m == "mom_muon_2b"})), "phaseD_momentum.json: chains of the rows mom_muon_2b")
    bw = {0.5: "Half", 0.9: "Nine"}
    for (beta, m, b), r in D.items():
        mm = {"mom_muon_b": "Mb", "mom_muon_2b": "Mtwob", "mom_R1": "Rone", "mom_R2": "Rtwo"}[m]
        put(f"D{bw[beta]}{mm}{WORD[b]}", lim(r), f"phaseD_momentum.json beta={beta} {m} b={b}: pooled bias over {r['chains']} chains, jackknife s.e. (noise floor {r['bias_noise_floor']:.1e}; upper limit when below three floors)")
        if "signed_fraction_of_muon_2b" in r and m in ("mom_R1", "mom_R2"):
            put(f"D{bw[beta]}Frac{mm}{WORD[b]}", pct(r["signed_fraction_of_muon_2b"], r["signed_fraction_of_muon_2b_se"]), f"phaseD_momentum.json beta={beta} {m} b={b}: signed fraction of the bias of momentum Muon at batch 2b, percent")
        if "gap_ratio_to_muon_2b" in r and m in ("mom_R1", "mom_R2"):
            put(f"D{bw[beta]}Gap{mm}{WORD[b]}", pct_or_lim(r["gap_ratio_to_muon_2b"], r["gap_ratio_to_muon_2b_se"], gap_resolved(r)), f"phaseD_momentum.json beta={beta} {m} b={b}: excess loss at the pooled tail average / at that of momentum Muon at batch 2b, percent (jackknife over the chains of both; estimate {100 * r['gap_ratio_to_muon_2b']:.2f}, s.e. {100 * r['gap_ratio_to_muon_2b_se']:.2f}; numerator at {r['pooled_gap'] / max(r.get('pooled_gap_floor', 0.0), 1e-300):.1f} noise floors: value plus two s.e. as an upper limit below nine, that is three in norm units)")
        if "dist_ratio_to_muon_2b" in r and m in ("mom_R1", "mom_R2"):
            put(f"D{bw[beta]}Dist{mm}{WORD[b]}", pct_or_lim(r["dist_ratio_to_muon_2b"], r["dist_ratio_to_muon_2b_se"], dist_resolved(r)), f"phaseD_momentum.json beta={beta} {m} b={b}: distance to W_LS of the pooled tail average / that of momentum Muon at batch 2b, percent (jackknife over the chains of both; estimate {100 * r['dist_ratio_to_muon_2b']:.1f}, s.e. {100 * r['dist_ratio_to_muon_2b_se']:.1f}; numerator at {r['pooled_dist'] / np.sqrt(r['tail_var_trace'] / r['chains']):.2f} noise floors: value plus two s.e. as an upper limit below three)")
            put(f"D{bw[beta]}DistFloors{mm}{WORD[b]}", f"{r['pooled_dist'] / np.sqrt(r['tail_var_trace'] / r['chains']):.1f}", f"phaseD_momentum.json beta={beta} {m} b={b}: distance to W_LS of the pooled tail average in units of its noise floor sqrt(tr Cov / chains), the root mean square of the distance of a mean without bias (its mean is smaller: the count is conservative); the ratio is printed as a value when this count is above three, as an upper limit otherwise")
    for beta in sorted({k[0] for k in D}):
        for b in sorted({k[2] for k in D}):
            if (beta, "mom_R2", b) in D and (beta, "mom_muon_2b", b) in D:
                m2, r2, r1, m1 = D[(beta, "mom_muon_2b", b)], D[(beta, "mom_R2", b)], D[(beta, "mom_R1", b)], D[(beta, "mom_muon_b", b)]
                put(f"D{bw[beta]}Beff{WORD[b]}", f"{m1['b_eff'] * m1['bias']:.3f}", f"phaseD_momentum.json beta={beta} b={b}: b_eff x bias of mom_muon_b (b_eff = {m1['b_eff']:.2f})")
                for mm_, r_ in (("Rone", r1), ("Rtwo", r2)):    # what ONE run keeps (bias and variance), and the gradient norm
                    kg, kgs = kept_ratio(r_, m2)
                    put(f"D{bw[beta]}Kept{mm_}{WORD[b]}", pct_or_lim(kg, kgs, resolved(r_)), f"phaseD_momentum.json beta={beta} b={b}: |grad F|_* at the pooled tail average, {mm_} / momentum Muon(2b), percent (independent chains, delta method; value plus two s.e. as an upper limit when the numerator is below three noise floors: {r_['bias'] / r_['bias_noise_floor']:.2f})")
                    if "tail_gap_mean" in r_ and "tail_gap_mean" in m2:
                        rg = r_["tail_gap_mean"] / m2["tail_gap_mean"]
                        rgs = rg * np.hypot(r_["tail_gap_se"] / r_["tail_gap_mean"], m2["tail_gap_se"] / m2["tail_gap_mean"])
                        put(f"D{bw[beta]}TailGapRatio{mm_}{WORD[b]}", f"{100 * rg:.1f}" if 100 * rg < 9.95 else f"{100 * rg:.0f}", f"phaseD_momentum.json beta={beta} b={b}: excess loss of the tail average of one run (mean over chains), {mm_} / momentum Muon(2b), percent (s.e. {100 * rgs:.1f}, delta method; the pooled bias is {100 * r_['pooled_gap'] / r_['tail_gap_mean']:.1f} percent of the one-run loss of {mm_}, {100 * m2['pooled_gap'] / m2['tail_gap_mean']:.0f} percent for Muon)")
                    rd = r_["tail_dist_mean"] / m2["tail_dist_mean"]
                    rds = rd * np.hypot(r_["tail_dist_se"] / r_["tail_dist_mean"], m2["tail_dist_se"] / m2["tail_dist_mean"])
                    put(f"D{bw[beta]}TailRatio{mm_}{WORD[b]}", f"{rd:.2f}", f"phaseD_momentum.json beta={beta} b={b}: distance to W_LS of the tail average of one run (mean over chains), {mm_} / momentum Muon(2b) (s.e. {rds:.3f}, delta method)")
    return D


# ----------------------------------------------------------------------------------------------------------------------
def logit_summary():
    """Macros of the note for the complementary run logit (zeros of the mean fields for a ridge logistic regression,
    four instances), computed from extra/logit.json: the largest kept fractions over the instances at the large batch
    sizes, and the distance ratio at b = 2. A cell under its noise floors enters by its upper limit (value + 2 s.e.)."""
    lg = load_extra("logit.json")
    if not lg or lg.get("missing_shards") or not lg.get("instances"):
        return
    src = "extra/logit.json: instances.*.summary"
    cells = {(name, r["b"]): r["corrected"] for name, x in lg["instances"].items() for r in x["summary"]
             if "gnorm_ratio_to_muon_2b" in r.get("corrected", {})}
    names = sorted(lg["instances"])
    late = (32, 64)
    for q, key, word in (("gnorm", "Grad", "nuclear norm of the gradient"), ("gap", "Gap", "excess loss F - F(W_*)"),
                         ("dist", "Dist", "distance to W_*")):
        val = lambda c: c[q + "_ratio_to_muon_2b"] if c[q + "_ratio_resolved"] else c[q + "_ratio_upper_limit"]
        got = [(name, bb) for name in names for bb in late if (name, bb) in cells]
        assert len(got) == len(names) * len(late), "logit: a cell of the large batch sizes is missing"
        worst = max(got, key=lambda k: val(cells[k]))
        assert cells[worst][q + "_ratio_resolved"], "logit: the largest kept fraction at large b is an upper limit"
        top = 100 * val(cells[worst])
        put(f"XlogitKept{key}MaxLate", up(top, 2) if top < 1 else up(top, 1),
            f"{src}[b].corrected.{q}_ratio_to_muon_2b, percent, rounded upwards (printed after 'at most'; unrounded {top:.3f}): largest over the {len(got)} cells (instances {names}, b in "
            f"{list(late)}) of the {word} at the corrected zero / at the zero of Muon(2b); a cell under its noise floors "
            f"enters by its upper limit; reached on {worst[0]} at b = {worst[1]} (resolved; s.e. "
            f"{100 * cells[worst][q + '_ratio_to_muon_2b_se']:.2g})")
    two = [name for name in names if (name, 2) in cells]
    d2 = [cells[(name, 2)]["dist_ratio_to_muon_2b"] for name in two]
    assert all(cells[(name, 2)]["dist_ratio_resolved"] for name in two)
    put("XlogitKeptDistMinTwo", down(min(d2), 1), f"{src}[b=2].corrected.dist_ratio_to_muon_2b: smallest over the "
        f"{len(two)} instances with both zeros at b = 2 ({two}) of the distance to W_* of the corrected zero / that of "
        f"the zero of Muon(2b), as a factor, rounded downwards (printed after 'at least'; unrounded {min(d2):.3f}, "
        f"largest {max(d2):.1f})")
    put("XlogitFoundBothTwo", f"{len(two)}", f"{src}[b=2]: instances (of {len(names)}) where the zeros of the corrected "
        "field and of Muon(2b) are both found in at least two replications")
    # "(... instances; no zero found on the other)": one instance is left out at b = 2; there the zero of Muon(2b) is
    # found in every replication and the root search of the corrected field fails in every one (not found, which is not
    # a proof that none exists)
    lost = [name for name in names if name not in two]
    assert len(lost) == 1, f"logit: {len(lost)} instances without both zeros at b = 2: rewrite the sentence of the note"
    row = [r for r in lg["instances"][lost[0]]["summary"] if r["b"] == 2][0]
    assert row["muon_2b"]["all_success"] and row["muon_2b"]["reps"] == row["reps_planned"], row["muon_2b"]["reps"]
    assert row["corrected"]["reps"] == 0 and len(row["corrected"]["reps_failed"]) == row["reps_planned"], \
        "logit: on the instance left out at b = 2 the corrected field has replications that converged"
    put("XlogitLostTwo", f"{len(lost)}", f"{src}[b=2]: instances (of {len(names)}) without a zero of the corrected field: "
        f"{lost[0]}, where the root search fails in each of the {row['reps_planned']} replications (largest residual "
        f"{row['corrected']['max_residual']:.2g}) while the zero of Muon(2b) is found in each")
    # "... planted W at ... scales": the instances are the complete product of the planted matrices and the scales, on
    # the same inputs (n, K, D and the ridge are those of every instance)
    seeds = sorted({x["planted_seed"] for x in lg["instances"].values()})
    scales = sorted({x["scale"] for x in lg["instances"].values()})
    assert len({(x["planted_seed"], x["scale"]) for x in lg["instances"].values()}) == len(names) == len(seeds) * len(scales)
    assert len({(x["problem"]["n"], x["problem"]["K"], x["problem"]["D"], x["problem"]["lam"]) for x in lg["instances"].values()}) == 1
    put("XlogitPlanted", f"{len(seeds)}", f"extra/logit.json: instances.*.planted_seed, distinct values ({seeds}): the "
        f"{len(names)} instances are these planted matrices at each of the scales {scales}, on the same inputs")
    put("XlogitScales", f"{len(scales)}", f"extra/logit.json: instances.*.scale, distinct values ({scales})")
    # The sentence "gradient, loss and distance gain together on each only from b = ..." of the verdict: a cell (instance, b) shows a sure
    # gain when its three ratios to Muon(2b) plus two s.e. (their upper limits) are below 1; a batch size where a zero
    # is not found on an instance shows none.
    tested = sorted({r["b"] for x in lg["instances"].values() for r in x["summary"]})
    sure = {bb: all((name, bb) in cells and all(cells[(name, bb)][q + "_ratio_upper_limit"] < 1
                                                for q in ("gnorm", "gap", "dist")) for name in names) for bb in tested}
    ok_from = [bb for bb in tested if all(sure[b2] for b2 in tested if b2 >= bb)]
    assert ok_from and ok_from[0] == late[0], f"logit: the gain on every instance does not start at b = {late[0]}: {sure}"
    assert not any(sure[bb] for bb in tested if bb < ok_from[0]), f"logit: a smaller batch size gains on every instance: {sure}"
    put("XlogitBMax", f"{tested[-1]}", f"{src}: largest tested batch size (tested: {tested})")
    put("XlogitLate", ",".join(str(b) for b in late), f"{src}: batch sizes of the largest kept fractions (the two largest tested)")
    assert list(late) == tested[-2:], (late, tested)
    put("XlogitGainAllFrom", f"{ok_from[0]}", f"{src}: smallest tested batch size b (tested: {tested}) such that at b and at "
        "every larger tested batch size the three ratios to Muon(2b) (gradient norm, excess loss, distance) plus two s.e. "
        f"are below 1 on each of the {len(names)} instances; at every smaller tested batch size one instance at least "
        "has a ratio whose upper limit is not below 1, or no zero found")
    worse = {}
    for bb, w in ((8, "Eight"), (16, "Sixteen")):
        over = [name for name in names if (name, bb) in cells and cells[(name, bb)]["dist_ratio_to_muon_2b"]
                - 2 * cells[(name, bb)]["dist_ratio_to_muon_2b_se"] > 1]
        worse[bb] = over
        put(f"XlogitDistWorse{w}", f"{len(over)}", f"{src}[b={bb}].corrected.dist_ratio_to_muon_2b: instances (of "
            f"{len(names)}) where the corrected zero is farther from W_* than the zero of Muon(2b) by more than two s.e. "
            f"({over})")
    # "farther than Muon's on 1 instance, also at b = 16": one instance, the same at the two batch sizes
    assert len(worse[8]) == 1 and worse[16] == worse[8], f"logit: the instances farther than Muon(2b) differ: {worse}"


def text_checks(B):
    """Assertions that tie sentences of the note to the numbers of the complementary runs (macros read from
    extra/*_macros.json), and one macro these sentences need. A run whose macros are absent is skipped."""
    # (1) "among the four largest of 65 instances of its law": rank of the paper's instance for the kept fraction of
    # the distance at b = 8, recomputed with its pooled value (the stored rank uses the value of the main file). The
    # rank itself is a point estimate: an instance within two combined s.e. of the paper's may be above or below it,
    # so the sentence gives the number of instances that are above it or within two combined s.e. of it, plus one.
    ins = load_extra("inst.json")
    if ins is None:
        assert not os.path.exists(os.path.join(RES, "extra", "inst_macros.json")), \
            "extra/inst_macros.json exists but extra/inst.json cannot be read"
    if ins and "across" in ins and "XinstDistRankFourEight" in NUM and 8 in B.get("zeros", {}):
        assert not ins.get("missing_shards"), "extra/inst.json is an incomplete run"
        blk = ins["across"]["by_b"]["corrected"]["dist"]["8"]
        c8 = B["zeros"][8]["corrected"]
        mine, mine_se = c8["dist_ratio_to_muon_2b"], c8["dist_ratio_to_muon_2b_se"]
        rank = 1 + sum(v < mine for v in blk["value"])
        assert rank == int(NUM["XinstDistRankFourEight"][0]) and blk["n"] + 1 == int(NUM["XinstDistRankOfEight"][0]), \
            "the rank of the paper's instance changes with its pooled value"
        if "zeros_main" in B:                                # the same rank with the value of the main file
            assert rank == 1 + sum(v < B["zeros_main"][8]["corrected"]["dist_ratio_to_muon_2b"] for v in blk["value"])
        z = [(v - mine) / float(np.hypot(e, mine_se)) for v, e in zip(blk["value"], blk["se"])]
        sure, maybe = sum(x > 2 for x in z), sum(x > -2 for x in z)
        words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
        assert sure <= blk["n"] + 1 - rank <= maybe and maybe + 1 in words and maybe + 1 > 1, \
            f"the paper's instance is no longer among the five largest (rank {rank}, {maybe} possibly above): rewrite the sentence"
        near = sorted((lab, x) for lab, x in zip(blk["labels"], z) if abs(x) <= 2)
        put("XinstDistAmongEight", words[maybe + 1], f"extra/inst.json: across.by_b.corrected.dist.8.value and .se, and the "
            f"pooled value of the paper's instance ({100 * mine:.1f} +- {100 * mine_se:.1f} %, extra/bigb.json): its kept "
            f"fraction of the distance at b = 8 has rank {rank} from the smallest of {blk['n'] + 1} (the same with the "
            f"value of the main file); {sure} of the {blk['n']} other instances are above it by more than two combined "
            f"s.e. and {maybe} are above it or within two combined s.e. of it (z of those within two s.e.: "
            + ", ".join(f"{lab}: {x:+.1f}" for lab, x in near) + f"), so it is among the {words[maybe + 1]} largest")
    # (1b) "at b = 64: medians <..., ..., ..., largest ...": in each metric the largest kept fraction at b = 64 is a
    # resolved cell (a value, not a limit) and no cell under its floors lies above the median; the median is then an
    # upper limit ("<", the with-limits median) where the upper limits of the unresolved cells move it (the gradient
    # norm), and the raw median where they leave it unchanged (excess loss, distance)
    if ins and "across" in ins and "XinstGradMedLimSixtyFour" in NUM:
        for key, q, moved in (("Grad", "gnorm", True), ("Gap", "gap", False), ("Dist", "dist", False)):
            c = ins["across"]["by_b"]["corrected"][q]["64"]
            v, okc = np.array(c["value"]), np.array(c["resolved"], bool)
            assert okc[int(np.argmax(v))], f"inst: the largest kept fraction ({q}) at b = 64 is an upper limit"
            assert not np.any(~okc & (v > c["raw"]["median"])), f"inst: a cell under its floors above the median ({q}, b = 64)"
            assert (c["with_limits"]["median"] > c["raw"]["median"]) == moved, \
                f"inst: the note prints the median of {q} at b = 64 as {'a limit' if moved else 'a value'}, the data say otherwise"
            assert c["with_limits"]["median"] >= c["raw"]["median"]
    # (2) "below 100 % on each at every b": every instance, every batch size, the three metrics, by more than two s.e.
    if "XinstN" in NUM:
        for key in ("Grad", "Gap", "Dist"):
            for w in ("One", "Two", "Four", "Eight", "Sixteen", "ThirtyTwo", "SixtyFour"):
                assert NUM[f"Xinst{key}GainSure{w}"][0] == NUM[f"Xinst{key}Count{w}"][0] == NUM["XinstN"][0], (key, w)
    # (3) "ahead on each": one run of R2 against Muon(2b), loss and distance, on every instance of the run runsx
    if "XrunsxInstEight" in NUM:
        for w in ("Eight", "Thirtytwo"):
            for key in ("Loss", "Dist"):
                assert NUM[f"XrunsxOneBetter{key}{w}"][0] == NUM[f"XrunsxInst{w}"][0], (key, w)
    # (4) "there ... it is above 3/2 by ... s.e. and above 2 by ..." over b >= 32: the fitted exponent is more than
    # three s.e. steeper than 3/2 and steeper than 2 by less than three s.e., for the values above the floors and for
    # the noise-subtracted ("debiased") ones (the rule of extra/x_bigb.py); the note prints the smaller of the two
    # distances to 3/2 and the distance to 2 of the first fit, the smaller one (the other is XbigbSeFromTwoDeb)
    if "XbigbExpGradGeThirtytwo" in NUM:
        fits = load_extra("bigb.json")["fits"]
        fm, fd = fits["corrected/gnorm/main/b>=32"], fits["corrected/gnorm/debiased/b>=32"]
        zh = [f["fixed"]["minus_three_halves"]["z"] for f in (fm, fd)]      # (slope + 3/2) / s.e. of the slope
        zt = [f["fixed"]["minus_two"]["z"] for f in (fm, fd)]               # (slope + 2) / s.e. of the slope
        assert all(x < -3 for x in zh), zh
        assert all(-3 < x < 0 for x in zt), zt
        src4 = "extra/bigb.json: fits[corrected/gnorm/"
        put("XbigbSeFromThreeHalves", down(min(abs(x) for x in zh), 1), src4 + "main/b>=32] and [.../debiased/b>=32]"
            ".fixed.minus_three_halves.z: smaller of the two distances, in s.e., between the exponent fitted over b >= 32 and "
            f"3/2, rounded downwards (z = {zh[0]:+.2f} for the values above their floors over b in {fm['b']}, {zh[1]:+.2f} "
            f"for the debiased values over b in {fd['b']}; negative = steeper than b^-3/2)")
        put("XbigbSeFromTwo", f"{abs(zt[0]):.1f}", src4 + f"main/b>=32].fixed.minus_two.z: distance, in s.e., between the "
            f"exponent fitted over b in {fm['b']} (values above their floors) and 2 (z = {zt[0]:+.2f}: negative = steeper "
            "than b^-2)")
        put("XbigbSeFromTwoDeb", f"{abs(zt[1]):.1f}", src4 + f"debiased/b>=32].fixed.minus_two.z: the same for the debiased "
            f"values over b in {fd['b']} (z = {zt[1]:+.2f})")
    # (5) the medians on the grid of Table 2 printed next to those of the finer grid are those of the run coolx
    if "XcoolrRtwoCoarseMedEight" in NUM:
        cx = load_extra("coolx.json")
        assert cx and not cx.get("missing_shards") and not any(cx["incomplete_instances"].values()), \
            "extra/coolx.json is absent or incomplete"
        for w in ("Eight", "Sixteen", "Thirtytwo"):
            assert NUM[f"XcoolrRtwoCoarseMed{w}"][0] == NUM[f"XcoolxRtwoMed{w}"][0], w
    # (7) the cooldown sentences on the grid refined around each selection (run coolr, windows widened in q by coolrx)
    if "XcoolrRtwoMedEight" in NUM:
        cr, cx = load_extra("coolr.json"), load_extra("coolrx.json")
        assert cr and not cr.get("missing_shards") and not any(cr["incomplete_instances"].values()), \
            "extra/coolr_macros.json exists but extra/coolr.json is absent or incomplete"
        for key in ("R2", "R1"):                             # "both gain at b = 16 only", "a gain at b = 16 only"
            assert cr["verdict"][key]["fine"]["consistent_gain_at"] == [16], (key, cr["verdict"][key])
        assert all(cr["stability"][str(b)][key]["stable"] for b in (8, 16, 32) for key in ("R2", "R1"))
        acr = {b: cr["across_instances"][str(b)]["R2"]["fine"] for b in (8, 16, 32)}
        assert acr[16]["median"] < 1 <= min(acr[8]["median"], acr[32]["median"]), {b: a["median"] for b, a in acr.items()}
        for b, w in ((8, "Eight"), (16, "Sixteen"), (32, "Thirtytwo")):   # the printed forms are those of these values
            assert NUM[f"XcoolrRtwoMed{w}"][0] == f"{acr[b]['median']:.2f}" and int(NUM[f"XcoolrRtwoBetter{w}"][0]) == acr[b]["better"], (b, w)
        # "over 16 data draws, Table 2's first": the talk's instance (0) and those of coolx
        assert int(NUM["XcoolrInstances"][0]) == acr[8]["n"] == int(NUM["XcoolxInstancesNew"][0]) + 1
        assert cr["meta"]["design"]["instances"][0] == 0
        # "wider windows in q give the same verdicts": no verdict changes and no median moves by more than 5 percent
        assert cx and not cx.get("missing_shards") and not cx.get("coolr_missing_shards") \
            and not any(cx["incomplete_instances"].values()) and cx["all_under_reference"] and cx["svd_errors"] == 0 \
            and cx["replay_of_the_new_coarse_cells"]["ok"], "extra/coolrx.json is absent, incomplete or not verified"
        assert all(set(cx["comparison_with_coolr"][str(b)]) == {"R2", "R1"} for b in (8, 16))
        for b in (8, 16):                                    # the comparison is that of the current medians
            for key in ("R2", "R1"):
                x = cx["comparison_with_coolr"][str(b)][key]
                assert x["median_extended"] == cx["across_instances"][str(b)][key]["median"] \
                    and x["median_coolr"] == cr["across_instances"][str(b)][key]["fine"]["median"], (b, key, x)
        assert not any(v["report_both"] for x in cx["comparison_with_coolr"].values() for v in x.values()), \
            cx["comparison_with_coolr"]
        assert all(cr["selected_on_an_edge_of_the_window"][f"{m}__b32"] == 0 for m in ("muon_2b", "R1", "R2")), \
            "a method selects an edge cell at b = 32, which coolrx did not widen"
    # (6) the caption of the figure prints the horizon of the main momentum phase for the pooled momentum series
    if "XmomxT" in NUM and "DT" in NUM:
        assert NUM["XmomxT"][0] == NUM["DT"][0], "the pooled momentum chains do not have the horizon of the caption"


# figure
# ----------------------------------------------------------------------------------------------------------------------
def pooled_momentum():
    """The momentum rows over the chains of the main phase pooled with those of the complementary run momx (same
    format as the rows of phaseD_momentum.json), or None when that run is absent. An incomplete run stops the analysis."""
    mx = load_extra("momx.json")
    if mx is None:                                           # absent: the figure draws the chains of the main phase,
        assert not os.path.exists(os.path.join(RES, "extra", "momx_macros.json")), \
            "extra/momx_macros.json exists but extra/momx.json cannot be read"   # and the text must not quote the run
        return None
    assert not mx.get("missing_shards") and not mx.get("main_phase_missing_shards") and mx.get("sets", {}).get("all"), \
        "extra/momx.json is an incomplete run: the figure would silently draw the chains of the main phase"
    return {(r["beta"], r["method"], r["b"]): r for r in mx["sets"]["all"]}


def figure(A, B, Cres, D):
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.58))
    # (a) i.i.d. noise: zeros of the mean fields
    ax = axes[0]
    if "1x1" in A:
        rows = [r for r in A["1x1"] if r["b"] <= 256]
        bs = np.array([r["b"] for r in rows])
        ax.loglog(bs, [abs(r["plain"]) for r in rows], "-", color="0.6", lw=0.8)
        for sgn in (1, -1):                                  # the sign changes between b = 2 and b = 4: two segments
            seg = [r for r in rows if sgn * r["corr"] > 0]
            ax.loglog([r["b"] for r in seg], [abs(r["corr"]) for r in seg], "--", color="0.6", lw=0.8)
        ax.text(2.2, abs(rows[2]["corr"]) / 12, r"$1\times1$, exact", color="0.45", fontsize=6, ha="left", va="top")
    if "2x3" in A:
        S, sc = A["2x3"]
        bs = np.array([r["b"] for r in S])
        ax.errorbar(bs, [sc * r["plain"] for r in S], yerr=[2 * sc * r["plain_se"] for r in S], fmt="o-", color=OI["blue"],
                    label=r"Muon($b$)")
        ax.errorbar(bs, [sc * r["plain2"] for r in S], yerr=[2 * sc * r["plain2_se"] for r in S], fmt="s-", color=OI["green"],
                    label=r"Muon($2b$)")
        ax.errorbar(bs, [sc * abs(r["naive"]) for r in S], yerr=[2 * sc * r["naive_se"] for r in S], fmt="^-", color=OI["orange"],
                    label=r"weight 2")
    e = A["direct"].get("2x3")
    if e:
        sc = e["rows"][0]["nuc_scale"]
        res = [r for r in e["rows"] if abs(r["corr_zero"]) > 2 * r["corr_zero_se"]]
        unres = [r for r in e["rows"] if abs(r["corr_zero"]) <= 2 * r["corr_zero_se"]]
        ax.errorbar([r["b"] for r in res], [sc * abs(r["corr_zero"]) for r in res], yerr=[2 * sc * r["corr_zero_se"] for r in res],
                    fmt="D-", color=OI["verm"], label=r"weight $\sqrt{2}$")
        if unres:
            ax.plot([r["b"] for r in unres], [sc * (abs(r["corr_zero"]) + 2 * r["corr_zero_se"]) for r in unres], "v",
                    color=OI["verm"], mfc="none", ms=3.5)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"batch size $b$"); ax.set_ylabel(r"$\|$zero of the mean field$\|_*$")
    ax.set_title(r"(a) i.i.d. skewed noise, $2\times3$", loc="left")
    ax.set_ylim(top=3e4)                                       # room above the curves for the legend
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", handlelength=1.6, borderaxespad=0.2, ncol=2, columnspacing=0.8, fontsize=6)
    # (b) the finite sum of Figure 3: zeros (lines) and runs (markers)
    ax = axes[1]
    Z, R = B["zeros"], B["runs"]
    if Z and not all("gnorm_resolved" in Z[b]["corrected"] for b in Z):     # rows of the main file (no pooled file)
        print("  figure: the zeros carry no noise-floor flags (extra/bigb.json absent): every zero is drawn as a value")
    if Z:
        bs = sorted(Z)
        for k, col in (("muon_b", OI["blue"]), ("muon_2b", OI["green"])):
            assert all(Z[b][k].get("gnorm_resolved", True) for b in bs), "panel (b): a zero of Muon is under three noise floors"
            ax.loglog(bs, [Z[b][k]["gnorm_of_mean_root"] for b in bs], "-", color=col, lw=0.9)
        cz = lambda b: Z[b]["corrected"]                     # a value above three noise floors, else value + 2 s.e. as a limit
        okb = [b for b in bs if cz(b).get("gnorm_resolved", True)]
        nob = [b for b in bs if b not in okb]
        ax.loglog(okb, [cz(b)["gnorm_of_mean_root"] for b in okb], "-", color=OI["verm"], lw=0.9)
        if nob:
            ax.plot(nob, [cz(b)["gnorm_of_mean_root"] + 2 * cz(b)["gnorm_of_mean_root_jk_se"] for b in nob], "v",
                    color=OI["verm"], mfc="none", ms=3.5)
    if R:
        for m, col, mk, lab in (("muon_b", OI["blue"], "o", r"Muon($b$)"), ("muon_2b", OI["green"], "s", r"Muon($2b$)"),
                                ("R1", OI["verm"], "D", "two-batch R1"), ("R2", "k", "x", "two-batch R2")):
            bs = sorted(b for (mm, b) in R if mm == m)
            assert all(resolved(R[(m, b)]["checkpoints"][-1]) for b in bs), "panel (b) draws values: a point is under three noise floors"
            ax.errorbar(bs, [R[(m, b)]["checkpoints"][-1]["bias"] for b in bs],
                        yerr=[2 * R[(m, b)]["checkpoints"][-1]["bias_se"] for b in bs], fmt=mk,
                        color=col, label=lab, mfc="none" if mk in "Dso" else col, ms=4, lw=0.7)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"batch size $b$"); ax.set_ylabel(r"$\|\nabla F\|_*$")
    ax.set_title(r"(b) finite sum $2\times3$: zeros, runs", loc="left")
    ax.set_ylim(2e-6, 20)                                      # the upper limit at b = 256 clear of the bottom axis
    ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.2, ncol=2, columnspacing=0.8, fontsize=6)
    # (c) what the correction keeps of the bias of Muon at the same gradient cost
    ax = axes[2]
    if Z:
        bs = sorted(Z)
        rat = lambda k, b: Z[b][k]["gnorm_of_mean_root"] / Z[b]["muon_2b"]["gnorm_of_mean_root"]
        rse = lambda k, b: rat(k, b) * np.hypot(Z[b][k]["gnorm_of_mean_root_jk_se"] / Z[b][k]["gnorm_of_mean_root"],
                                                Z[b]["muon_2b"]["gnorm_of_mean_root_jk_se"] / Z[b]["muon_2b"]["gnorm_of_mean_root"])
        ins = load_extra("inst.json")                        # 64 further instances of the same law (complementary run inst)
        if ins is not None:                                  # present: complete (text_checks stops on its macros alone)
            assert not ins.get("missing_shards") and "across" in ins, "extra/inst.json is an incomplete run"
            for q, col, al in (("gnorm", OI["verm"], 0.22), ("dist", "0.45", 0.22)):
                blk = ins["across"]["by_b"]["corrected"][q]
                ib = sorted(int(b) for b in blk if blk[b]["n_resolved"] >= 0.9 * blk[b]["n"])   # elsewhere the low
                assert ib == [1, 2, 4, 8, 16, 32], f"the caption says that the bands stop at b = 32: {q} {ib}"
                ax.fill_between(ib, [blk[str(b)]["raw"]["q10"] for b in ib],                    # quantiles are noise
                                [blk[str(b)]["raw"]["q90"] for b in ib], color=col, alpha=al, lw=0, zorder=1)
        assert all(Z[b]["naive"].get("gnorm_resolved", True) for b in bs), "panel (c): a weight-2 zero is under three floors"
        ax.errorbar(bs, [rat("naive", b) for b in bs], yerr=[2 * rse("naive", b) for b in bs], fmt="^-", color=OI["orange"],
                    label="weight 2, zeros", ms=3)
        ax.axhline((SQ2 - 1) / (2 * SQ2 - 1) * 2, color=OI["orange"], lw=0.6, ls=":")
        cz = lambda b: Z[b]["corrected"]                     # values where numerator and denominator are above three
        okb = [b for b in bs if cz(b).get("gnorm_ratio_resolved", True)]       # noise floors, else ratio + 2 s.e.
        nob = [b for b in bs if b not in okb]
        ax.errorbar(okb, [rat("corrected", b) for b in okb], yerr=[2 * rse("corrected", b) for b in okb], fmt="D-",
                    color=OI["verm"], label=r"weight $\sqrt{2}$, zeros", ms=3)
        if nob:
            assert all(abs(cz(b)["gnorm_ratio_upper_limit"] / (rat("corrected", b) + 2 * rse("corrected", b)) - 1) < 0.02 for b in nob)
            ax.plot(nob, [cz(b)["gnorm_ratio_upper_limit"] for b in nob], "v", color=OI["verm"], mfc="none", ms=3.5)
        if all("dist_ratio_to_muon_2b" in cz(b) for b in bs):                  # the same zeros in distance to the minimizer
            okd = [b for b in bs if cz(b).get("dist_ratio_resolved", True)]
            nod = [b for b in bs if b not in okd]
            ax.errorbar(okd, [cz(b)["dist_ratio_to_muon_2b"] for b in okd],
                        yerr=[2 * cz(b)["dist_ratio_to_muon_2b_se"] for b in okd], fmt="D-.", color=OI["verm"],
                        mfc="w", ms=2.6, lw=0.8)
            if nod:
                ax.plot(nod, [cz(b)["dist_ratio_upper_limit"] for b in nod], "v", color=OI["verm"], mfc="w", ms=3.5)
            ax.text(72, 0.21, "distance", color=OI["verm"], fontsize=5.5, ha="left", va="center")
    if R:
        bs = sorted(b for (mm, b) in R if mm == "R2")
        e2 = [R[("R2", b)]["checkpoints"][-1] for b in bs]; em = [R[("muon_2b", b)]["checkpoints"][-1] for b in bs]
        assert all(resolved(e) for e in e2 + em), "a run without momentum is under three noise floors: draw it as a limit"
        ax.plot(bs, [a["bias"] / c["bias"] for a, c in zip(e2, em)], "x", color="k", ms=4, label="R2, runs", zorder=8)
    if D:
        for beta, mk, col in ((0.5, "o", OI["blue"]), (0.9, "s", OI["green"])):
            bs = sorted(b for (bt, m, b) in D if bt == beta and m == "mom_R2")
            ok = [b for b in bs if resolved(D[(beta, "mom_R2", b)])]
            no = [b for b in bs if b not in ok]
            r_ = lambda b: D[(beta, "mom_R2", b)]["bias"] / D[(beta, "mom_muon_2b", b)]["bias"]
            ax.plot(ok, [r_(b) for b in ok], mk + "--", color=col, mfc="none", ms=3.5, lw=0.7, label=rf"R2, runs, $\beta={beta}$",
                    zorder=9)                                # above the crosses of the runs without momentum
            if no:                                           # the upper limit of the text: ratio plus two s.e. of the ratio
                up = [kept_ratio(D[(beta, "mom_R2", b)], D[(beta, "mom_muon_2b", b)]) for b in no]
                ax.plot(no, [kg + 2 * kgs for kg, kgs in up], "v", color=col, mfc="none", ms=5.5, mew=1.0, zorder=6)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"batch size $b$"); ax.set_ylabel(r"bias relative to Muon($2b$)")
    ax.set_title(r"(c) bias kept, same gradients", loc="left")
    ax.set_ylim(1.2e-4, 1.3)                                   # room under the curves for the legend
    ax.legend(loc="lower center", handlelength=1.3, borderaxespad=0.15, fontsize=5.5, ncol=2, columnspacing=0.7,
              labelspacing=0.22, handletextpad=0.4)
    from matplotlib.ticker import LogLocator, NullFormatter
    for ax_ in axes:                                         # labelled powers of ten on each ordinate: every decade on a
        lo, hi = ax_.get_ylim()                              # short axis, every second or third one on a long axis
        decades = np.log10(hi / lo)
        step = 1 if decades <= 4.5 else 2 if decades <= 9 else 3
        ax_.yaxis.set_major_locator(LogLocator(base=10.0 ** step, numticks=20))
        ax_.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=40))   # one unlabelled tick per decade
        ax_.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_twobatch_bias")
    plt.close(fig)


def main():
    A = phase_a()
    X = extra()
    B = phase_b()
    Cres = phase_c()
    D = phase_d()
    extra_sgd(B, Cres)
    # Complementary runs (extra/x_*.py, written by another session): their macro files, if they exist. A file being
    # rewritten or a name defined twice must not stop the analysis: it is reported and skipped.
    import glob
    for path in sorted(glob.glob(os.path.join(RES, "extra", "*_macros.json"))):
        if "firstpass" in os.path.basename(path) or "_smoke" in os.path.basename(path):   # a first pass kept by a run, or
            continue                                         # the output of a smoke test: never in the note
        try:
            with open(path) as fh:
                xm = json.load(fh)
        except (OSError, ValueError) as err:
            print(f"  extra macros: {os.path.basename(path)} not readable ({err}), skipped")
            continue
        for name, val in xm.items():
            if not (name.isalpha() and name.startswith("X")) or name in NUM:
                print(f"  extra macros: {name} of {os.path.basename(path)} skipped (bad name or defined twice)")
                continue
            put(name, val[0], "extra/" + os.path.basename(path) + ": " + val[1])
    logit_summary()                                          # the logistic run: what the note quotes of it
    text_checks(B)                                           # sentences of the note tied to the complementary runs
    wr = load_extra("wor.json")                              # sampling without replacement, in percent like Section 2
    if wr and "cases" in wr:
        for key, name in (("wor_n2000_b8", "XworPctLarge"), ("wr_n2000_b8", "XworPctLargeWr"),
                          ("wor_n200_b8", "XworPctSmall"), ("wor_n200_b32", "XworPctSmallThirtyTwo")):
            if "ratio_sqrt2_muon2b" in wr["cases"].get(key, {}):
                x_, se_ = wr["cases"][key]["ratio_sqrt2_muon2b"]
                put(name, pct(x_, se_), f"extra/wor.json: cases.{key}.ratio_sqrt2_muon2b, corrected zero / zero of Muon(2b), in percent (the macro {name.replace('Pct', 'Ratio')} gives it as a fraction)")
    hv = load_extra("heavy.json")                            # heavy tails at b = 64, in percent like the rest
    for law, nm in (("lomax25", "Low"), ("lomax35", "Mid"), ("lomax45", "High")):
        frac = f"XheavyRatio{nm}SixtyFour"                   # the run's own macro: the same ratio as a fraction
        if frac not in NUM:
            continue
        hrow = [r for r in hv["laws"][law]["table"] if r["b"] == 64][0]
        x_, se_ = hrow["corr_over_plain2"], hrow["corr_over_plain2_se"]
        assert NUM[frac][0] == pm(x_, se_), (frac, NUM[frac][0], pm(x_, se_))   # heavy.json and heavy_macros.json agree
        put(f"XheavyPct{nm}SixtyFour", pct(x_, se_), f"extra/heavy.json: laws.{law}.table[b=64].corr_over_plain2 and its jackknife s.e., corrected zero / zero of Muon(2b), in percent (the macro {frac} gives it as a fraction)")
    ph = load_extra("cdiag_posthoc.json")                    # the same benchmark in excess loss (third metric)
    if ph and "gap_ratios" in ph:
        for m_, mm in (("R2", "Rtwo"), ("R1", "Rone")):
            r = ph["gap_ratios"].get(f"{m_}_over_muon_2b")
            if r:
                put(f"XcdiagGapRatio{mm}", pm(r["gap_deb"], r["gap_deb_se"]), f"extra/cdiag_posthoc.json: gap_ratios.{m_}_over_muon_2b.gap_deb, excess loss F - F(W_*) of the pooled tail average (debiased), {m_} / Muon(2b), 8 x 40 benchmark, b = 16, tail average at T = {ph.get('T', 'not recorded')} (two-sample jackknife over chains)")
                put(f"XcdiagGapRatioShort{mm}", f"{r['gap_deb']:.2f}", f"extra/cdiag_posthoc.json: gap_ratios.{m_}_over_muon_2b.gap_deb (excess loss of the pooled tail average, debiased, {m_} / Muon(2b), 8 x 40 benchmark, b = 16), two decimals (s.e. {r['gap_deb_se']:.4f})")
                put(f"XcdiagGapPct{mm}", pct(r["gap_deb"], r["gap_deb_se"]), f"extra/cdiag_posthoc.json: gap_ratios.{m_}_over_muon_2b.gap_deb and its s.e., in percent (the macro XcdiagGapRatio{mm} gives it as a fraction)")
                put(f"XcdiagGapPctShort{mm}", f"{100 * r['gap_deb']:.0f}", f"extra/cdiag_posthoc.json: gap_ratios.{m_}_over_muon_2b.gap_deb, in percent, no decimal (s.e. {100 * r['gap_deb_se']:.2f})")
                put(f"XcdiagGapOneRunRatio{mm}", pm(r["gap_one_run"], r["gap_one_run_se"]), f"extra/cdiag_posthoc.json: gap_ratios.{m_}_over_muon_2b.gap_one_run, mean over chains of the excess loss of the tail average of one chain, {m_} / Muon(2b)")
    cd = load_extra("cdiag.json")                            # the bias of the 8 x 40 benchmark in distance (finding RC1)
    if cd and cd.get("ratios") and cd.get("checkpoints"):
        last = str(cd["checkpoints"][-1])
        for m_, mm in (("R2", "Rtwo"), ("R1", "Rone")):
            r = cd["ratios"].get(f"{m_}_over_muon_2b", {}).get(last)
            if r and r.get("sqbias_deb", 0) > 0:
                q = float(np.sqrt(r["sqbias_deb"]))
                put(f"XcdiagDistRatio{mm}", pm(q, 0.5 * r["sqbias_deb_se"] / q), f"extra/cdiag.json: square root of ratios.{m_}_over_muon_2b.{last}.sqbias_deb, the distance to W_* of the pooled tail average, {m_} / Muon(2b) (delta method)")
                put(f"XcdiagDistRatioShort{mm}", f"{q:.2f}", f"extra/cdiag.json: square root of ratios.{m_}_over_muon_2b.{last}.sqbias_deb (distance to W_* of the pooled tail average, {m_} / Muon(2b)), two decimals (s.e. {0.5 * r['sqbias_deb_se'] / q:.4f})")
                put(f"XcdiagGradRatioShort{mm}", f"{r['grad_nuc']:.2f}", f"extra/cdiag.json: ratios.{m_}_over_muon_2b.{last}.grad_nuc, two decimals (s.e. {r['grad_nuc_se']:.4f})")
                put(f"XcdiagGradPct{mm}", pct(r["grad_nuc"], r["grad_nuc_se"]), f"extra/cdiag.json: ratios.{m_}_over_muon_2b.{last}.grad_nuc and its s.e., |grad F|_* at the pooled tail average, {m_} / Muon(2b), in percent")
                put(f"XcdiagGradPctShort{mm}", f"{100 * r['grad_nuc']:.0f}", f"extra/cdiag.json: ratios.{m_}_over_muon_2b.{last}.grad_nuc, in percent, no decimal (s.e. {100 * r['grad_nuc_se']:.2f})")
                put(f"XcdiagDistPctShort{mm}", f"{100 * q:.0f}", f"extra/cdiag.json: square root of ratios.{m_}_over_muon_2b.{last}.sqbias_deb (distance to W_* of the pooled tail average, {m_} / Muon(2b)), in percent, no decimal (s.e. {50 * r['sqbias_deb_se'] / q:.2f})")
    tex = ["% Generated by experiments/bias_law/two_batch/analyze.py from results/bias_law/two_batch/. Do not edit."]
    tables = {}                                              # bodies of the two tables: provenance in report_numbers.json
    if B["runs"]:
        for b in sorted({k[1] for k in B["runs"]}):
            body = table_b(B, b)
            tex.append(f"\\newcommand{{\\tbTableB{WORD[b]}}}{{%\n{body}\n}}")
            tables[f"TableB{WORD[b]}"] = (body, f"rows of the comparison at b = {b}: phaseB_runs.json, last checkpoint (bias "
                                          "of the pooled tail average or its upper limit, excess loss and distance of one "
                                          f"tail average, median distance of the last iterate); column 'bias (zero)': "
                                          f"{B.get('zsrc', 'no zeros')}, gnorm_of_mean_root; row SGD: extra/sgd.json, part1")
    if Cres:
        rows, bs = table_c(Cres)
        tex.append(f"\\newcommand{{\\tbTableC}}{{%\n{rows}\n}}")
        tables["TableC"] = (rows, "rows of the cooldown table: phaseC_cooldown.json, summary (median over the evaluation "
                            "seeds at the cell selected on the selection seeds; dagger: cell on an edge of the grid); "
                            "row SGD: extra/sgd.json, part2")
        put("Cbatches", ", ".join(map(str, bs)), "phaseC_cooldown.json: batch sizes")
    figure(A, B, Cres, pooled_momentum() or D)               # momentum series: the pooled chains when they exist
    for name in sorted(NUM):
        tex.append(f"\\newcommand{{\\tb{name}}}{{{NUM[name][0]}}}")
    os.makedirs(NOTES, exist_ok=True)
    with open(os.path.join(NOTES, "two_batch_correction_numbers.tex"), "w") as fh:
        fh.write("\n".join(tex) + "\n")
    with open(os.path.join(RES, "report_numbers.json"), "w") as fh:
        assert not set(tables) & set(NUM)
        json.dump({k: {"tex": v[0], "source": v[1]} for k, v in sorted({**NUM, **tables}.items())}, fh, indent=1)
    print(f"{len(NUM)} numbers written; figure saved")
    if "-v" in sys.argv:
        for k in sorted(NUM):
            print(f"  {k:28s} {NUM[k][0]:44s} <- {NUM[k][1]}")


if __name__ == "__main__":
    main()
