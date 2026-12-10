"""Complementary run "heavy" of the two-batch study: zeros of the mean fields under heavy-tailed noise (1 x 3).

Question (jury read): the claim "the weight sqrt(2) cancels the 1/b bias" rests on an Edgeworth expansion that needs a
finite third moment (five moments, formally, for the order b^-2). What happens under heavy-tailed noise?

Design, fixed before any result (10 December 2026).
  Size 1 x 3: polar(v) = v/|v|. Same conventions as phaseA_mean_field.py (Proj1, secant, one_replication): the zero
  is sought along the all-ones direction, G = c 11^T, by solving <field(c 11^T), 11^T> = 0 for the signed scalar c;
  the reported zero is the signed nuclear norm sqrt(3) c. Four fields per replication, on common random numbers:
      plain  Phi_b   (2 S samples: both halves)        plain2  Phi_2b  (S samples: the nested means)
      corr   sqrt(2) Phi_2b - Phi_b                    naive   2 Phi_2b - Phi_b
  secant starting points as in one_replication (0 and 0.3/b, 0.15/b, 0.02/b, 0.07/b), tolerance 1e-10.
  Noise: three i.i.d. coordinates; a batch mean is the mean of b DRAWN variables (no closed form), in chunks.
      lomax25, lomax35, lomax45: (L - E L)/sd(L), L = rng.pareto(alpha), alpha = 2.5, 3.5, 4.5
      exp: Exp(1) - 1 drawn through the same code path (b exponentials averaged; no Gamma shortcut)  [control]
  Batch sizes 1, 2, 4, ..., 64. One task = (law, b, replication) with S nested pairs; replications independent,
  seed SeedSequence([20261210, law index, b, rep]). Standard errors over replications; ratios by delete-one
  jackknife over replications (pairs inside a replication share their random numbers).
  Pre-specified summaries: signed ratio corr/plain2 per b; local log-log exponents of |zero| between consecutive
  batch sizes (only where both points are resolved at 2 s.e. and have the same sign); weighted least-squares
  exponent of log|zero| on log b over b = 8..64 (only if the four points are resolved at 2 s.e., same sign).
  Validation: the control law against results/bias_law/two_batch/phaseA_1x3.json (z-scores per batch size).
  Added to the aggregation AFTER the run (no new computation, no change of the pre-specified numbers): the chi2 flag
  of the power-law fits, the local exponent of the ratio corr/plain2 (paired jackknife s.e.), macro formats.
  Run of record: Slurm job 113 on apophyse, --S 1500000 --reps 48 (1344 tasks).

Usage:  python3 extra/x_heavy.py --workers 24 [--S 2000000] [--reps 64] [--maxmin 17]      (from the study directory)
        python3 extra/x_heavy.py --finalize                    aggregate the existing lines, compute nothing
Output: results/bias_law/two_batch/extra/heavy_tasks.jsonl (one line per task), heavy.json, heavy_macros.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_common as xc                                                       # noqa: E402
from phaseA_mean_field import secant                                        # noqa: E402  (read-only import)

NAME = "heavy"
BASE_SEED = 20261210
LAWS = [("lomax25", 2.5), ("lomax35", 3.5), ("lomax45", 4.5), ("exp", None)]       # index = position in this list
LAW_TAG = {"lomax25": "Low", "lomax35": "Mid", "lomax45": "High", "exp": "Ctrl"}
BS = [1, 2, 4, 8, 16, 32, 64]
D = 3
SQ3 = float(np.sqrt(3.0))
SQ2 = xc.SQ2
CHUNK = 3_000_000                    # drawn variables per chunk and per half (24 MB)
KEYS = ("plain", "plain2", "corr", "naive")
NAIVE_RATIO = (SQ2 - 1.0) / (2.0 * SQ2 - 1.0)
LINES = f"{NAME}_tasks.jsonl"


def batch_means(rng, alpha, b, m):
    """m x 3 standardized batch means of b drawn variables (variance 1/b)."""
    if alpha is None:
        return rng.standard_exponential(size=(m, D, b)).mean(axis=2) - 1.0
    mu = 1.0 / (alpha - 1.0)
    sd = np.sqrt(alpha / ((alpha - 1.0) ** 2 * (alpha - 2.0)))
    return (rng.pareto(alpha, size=(m, D, b)).mean(axis=2) - mu) / sd


class P1:
    """Mean over the sample of the sum of the entries of polar(c 1^T + v), from r = sum v and a = |v|^2 (Proj1)."""

    def __init__(self, r, a):
        self.r, self.a = r, a
        self.buf = np.empty_like(r)

    def __call__(self, c):
        buf = self.buf
        np.multiply(self.r, 2.0 * c, out=buf)
        buf += self.a
        buf += D * c * c
        np.sqrt(buf, out=buf)
        np.divide(self.r + D * c, buf, out=buf)
        return float(buf.mean())


def one_task(args):
    li, b, rep, S = args
    t0 = time.time()
    law, alpha = LAWS[li]
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, li, b, rep]))
    r1 = np.empty(S); a1 = np.empty(S); r2 = np.empty(S); a2 = np.empty(S); rm = np.empty(S); am = np.empty(S)
    m = max(1, CHUNK // (D * b))
    for s in range(0, S, m):
        n = min(m, S - s)
        v1 = batch_means(rng, alpha, b, n)
        v2 = batch_means(rng, alpha, b, n)
        r1[s:s + n] = v1.sum(1); a1[s:s + n] = (v1 * v1).sum(1)
        r2[s:s + n] = v2.sum(1); a2[s:s + n] = (v2 * v2).sum(1)
        vm = 0.5 * (v1 + v2)
        rm[s:s + n] = vm.sum(1); am[s:s + n] = (vm * vm).sum(1)
    t_draw = time.time() - t0
    p1, p2, pmid = P1(r1, a1), P1(r2, a2), P1(rm, am)
    hb = lambda c: 0.5 * (p1(c) + p2(c)) / D                      # Phi_b, 2 S samples
    h2 = lambda c: pmid(c) / D                                    # Phi_2b, S samples
    hc = lambda c: SQ2 * h2(c) - hb(c)
    hn = lambda c: 2.0 * h2(c) - hb(c)
    out = {"law": law, "li": li, "b": b, "rep": rep, "S": S, "hb0": hb(0.0), "h2b0": h2(0.0)}
    eps = 0.02 / np.sqrt(b)
    out["slope_b"] = (hb(eps) - hb(-eps)) / (2 * eps)
    out["slope_2b"] = (h2(eps) - h2(-eps)) / (2 * eps)
    out["plain"], out["res_plain"] = secant(hb, 0.0, 0.3 / b)
    out["plain2"], out["res_plain2"] = secant(h2, 0.0, 0.15 / b)
    out["corr"], out["res_corr"] = secant(hc, 0.0, 0.02 / b)
    out["naive"], out["res_naive"] = secant(hn, 0.0, 0.07 / b)
    out["max_abs_noise"] = float(max(np.sqrt(a1.max()), np.sqrt(a2.max())))
    out["sec_draw"] = t_draw
    out["sec"] = time.time() - t0
    out["t_start"] = t0
    out["t_end"] = time.time()
    return out


# ----------------------------------------------------------------------------------------------------------------------
def resolved(m, se):
    return bool(np.isfinite(se) and se > 0 and abs(m) > 2.0 * se)


def local_exponents(table, key):
    """Exponent of |zero| between consecutive batch sizes: log(|z(2b)|/|z(b)|)/log 2, delta-method standard error."""
    out = []
    for r0, r1 in zip(table[:-1], table[1:]):
        m0, s0, m1, s1 = r0[key], r0[key + "_se"], r1[key], r1[key + "_se"]
        ok = resolved(m0, s0) and resolved(m1, s1) and m0 * m1 > 0
        row = {"b0": r0["b"], "b1": r1["b"], "resolved": ok}
        if ok:
            row["exponent"] = float(np.log(abs(m1) / abs(m0)) / np.log(r1["b"] / r0["b"]))
            row["se"] = float(np.hypot(s0 / m0, s1 / m1) / np.log(r1["b"] / r0["b"]))
        out.append(row)
    return out


def wls_exponent(table, key, bmin=8, bmax=64):
    rows = [r for r in table if bmin <= r["b"] <= bmax]
    ok = (len(rows) >= 3 and all(resolved(r[key], r[key + "_se"]) for r in rows)
          and all(r[key] * rows[0][key] > 0 for r in rows))
    out = {"key": key, "bmin": bmin, "bmax": bmax, "points": [r["b"] for r in rows], "resolved": bool(ok)}
    if ok:
        x = np.log([r["b"] for r in rows]); y = np.log([abs(r[key]) for r in rows])
        s = np.array([r[key + "_se"] / abs(r[key]) for r in rows])
        w = 1.0 / s ** 2
        xb = (w * x).sum() / w.sum()
        sxx = (w * (x - xb) ** 2).sum()
        slope = (w * (x - xb) * y).sum() / sxx
        icpt = (w * y).sum() / w.sum() - slope * xb
        chi2 = float((w * (y - icpt - slope * x) ** 2).sum())
        dof = len(rows) - 2
        out.update(exponent=float(slope), se=float(1.0 / np.sqrt(sxx)), chi2=chi2, dof=dof,
                   power_law_rejected_5pct=bool(dof == 2 and chi2 > 5.99),
                   se_scaled=float(np.sqrt(max(1.0, chi2 / dof)) / np.sqrt(sxx)))
    return out


def finalize(extra_meta=None):
    rows = xc.read_lines(LINES)
    if not rows:
        print("no task line: nothing to finalize")
        return None
    res = {"laws": {}}
    for law, alpha in LAWS:
        table = []
        for b in BS:
            rb = sorted([r for r in rows if r["law"] == law and r["b"] == b], key=lambda r: r["rep"])
            if len(rb) < 2:
                continue
            row = {"b": b, "reps": len(rb), "S": rb[0]["S"], "enough_reps": len(rb) >= 16}
            for key in KEYS:                                  # signed nuclear norm of the zero: sqrt(3) c
                m, se = xc.mean_se(np.array([r[key] for r in rb]) * SQ3)
                row[key], row[key + "_se"] = float(m), float(se)
                row[key + "_resolved"] = resolved(m, se)
            for key in ("hb0", "h2b0", "slope_b", "slope_2b"):
                m, se = xc.mean_se(np.array([r[key] for r in rb]))
                row[key], row[key + "_se"] = float(m), float(se)
            corr = np.array([r["corr"] for r in rb]); p2 = np.array([r["plain2"] for r in rb])
            naive = np.array([r["naive"] for r in rb]); p1 = np.array([r["plain"] for r in rb])
            for nm, num, den in (("corr_over_plain2", corr, p2), ("naive_over_plain", naive, p1),
                                 ("plain2_over_plain", p2, p1), ("corr_over_plain", corr, p1)):
                rr, se = xc.ratio_jackknife(num, den)
                row[nm], row[nm + "_se"] = float(rr), float(se)
            row["naive_over_plain_mean_of_ratios"] = float(np.mean(naive / p1))
            row["naive_over_plain_mean_of_ratios_se"] = float(np.std(naive / p1, ddof=1) / np.sqrt(len(rb)))
            row["b_plain"], row["b_plain_se"] = b * row["plain"], b * row["plain_se"]
            row["b_plain2"], row["b_plain2_se"] = b * row["plain2"], b * row["plain2_se"]
            row["max_abs_residual"] = float(max(abs(r["res_" + k]) for r in rb for k in KEYS))
            row["max_abs_noise"] = float(max(r["max_abs_noise"] for r in rb))
            table.append(row)
        res["laws"][law] = {
            "alpha": alpha, "table": table,
            "local_exponents": {k: local_exponents(table, k) for k in KEYS},
            "wls_exponent_b8_64": {k: wls_exponent(table, k) for k in KEYS},
            "ratio_local_exponents": local_exponents(table, "corr_over_plain2"),
            "ratio_predicted_alpha_below_3": (2.0 - 2.0 ** ((alpha - 1.0) / 2.0)) if alpha else None,
            "tail_exponent_predicted": (-(alpha - 1.0) / 2.0) if alpha else -2.0}

    # validation of the control law against the main phase A (Gamma shortcut, other seeds)
    val = {"reference": "results/bias_law/two_batch/phaseA_1x3.json", "rows": []}
    try:
        with open(os.path.join(xc.MAIN, "phaseA_1x3.json")) as f:
            ref = {r["b"]: r for r in json.load(f)["summary"]}
        zs = []
        for row in res["laws"]["exp"]["table"]:
            rf = ref.get(row["b"])
            if rf is None:
                continue
            v = {"b": row["b"]}
            for key in KEYS:
                a, sa = row[key], row[key + "_se"]
                c, sc = rf[key] * SQ3, rf[key + "_se"] * SQ3
                v[key + "_z"] = float((a - c) / np.hypot(sa, sc))
                v[key + "_here"], v[key + "_here_se"], v[key + "_ref"], v[key + "_ref_se"] = a, sa, c, sc
                zs.append(v[key + "_z"])
            a, sa = row["naive_over_plain_mean_of_ratios"], row["naive_over_plain_mean_of_ratios_se"]
            v["naive_over_plain_here"], v["naive_over_plain_here_se"] = a, sa
            v["naive_over_plain_ref"], v["naive_over_plain_ref_se"] = rf["naive_over_plain"], rf["naive_over_plain_se"]
            v["naive_over_plain_z"] = float((a - rf["naive_over_plain"]) / np.hypot(sa, rf["naive_over_plain_se"]))
            val["rows"].append(v)
        zs = np.array(zs)
        val.update(n_z=int(len(zs)), max_abs_z=float(np.abs(zs).max()), n_abs_z_above_2=int((np.abs(zs) > 2).sum()),
                   chi2=float((zs ** 2).sum()), naive_ratio_predicted=NAIVE_RATIO,
                   b_plain_ref_limit="0.3476 +- 0.0022 (task statement)")
    except Exception as e:                                        # the reference file is owned by another session
        val["error"] = repr(e)
    res["validation_control"] = val

    S = sorted({r["S"] for r in rows})
    design = dict(size="1x3", laws=[{"name": n, "alpha": a} for n, a in LAWS], batch_sizes=BS, S_pairs_per_task=S,
                  base_seed=BASE_SEED, seed="SeedSequence([20261210, law index, b, rep])",
                  n_tasks_done=len(rows), reps_done={law: {str(b): sum(1 for r in rows if r["law"] == law and r["b"] == b)
                                                           for b in BS} for law, _ in LAWS},
                  zero="signed nuclear norm sqrt(3) c of the zero c 11^T; secant on common random numbers",
                  core_seconds=float(sum(r["sec"] for r in rows)),
                  core_seconds_drawing=float(sum(r["sec_draw"] for r in rows)),
                  wall_seconds=float(max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)),
                  lines_file=f"results/bias_law/two_batch/extra/{LINES}")
    if extra_meta:
        design.update(extra_meta)
        computed = None
    else:                                   # finalizing again: keep the provenance of the computing job
        computed = None
        try:
            with open(os.path.join(xc.OUT, f"{NAME}.json")) as f:
                old = json.load(f)["meta"]
            for k in ("run_wall_seconds", "stopped_on_budget", "workers", "reps_requested"):
                if k in old["design"]:
                    design[k] = old["design"][k]
            computed = old.get("computed_by") or {k: old[k] for k in ("date", "host", "commit")}
        except Exception:
            pass
    res["meta"] = xc.meta(**design)
    if computed:
        res["meta"]["computed_by"] = computed
    path = xc.dump(f"{NAME}.json", res)

    # macros
    mac = {}
    prov = f"results/bias_law/two_batch/extra/{NAME}.json"
    word = {16: "Sixteen", 64: "SixtyFour"}
    for law, _ in LAWS:
        tag = LAW_TAG[law]
        L = res["laws"][law]
        for row in L["table"]:
            if row["b"] in word and row["enough_reps"]:
                mac[f"XheavyRatio{tag}{word[row['b']]}"] = (
                    xc.pm(row["corr_over_plain2"], row["corr_over_plain2_se"]),
                    f"{prov}: laws.{law}.table[b={row['b']}].corr_over_plain2 (jackknife s.e., {row['reps']} replications)")
                mac[f"XheavyCorr{tag}{word[row['b']]}"] = (
                    xc.pm(row["corr"], row["corr_se"]),
                    f"{prov}: laws.{law}.table[b={row['b']}].corr (signed nuclear norm of the corrected zero)")
        for key, kt in (("plain2", "Muon"), ("corr", "Corr")):
            f = L["wls_exponent_b8_64"][key]
            mac[f"XheavyExpo{kt}{tag}"] = (
                xc.pm(f["exponent"], f["se_scaled"]) if f["resolved"] else r"\text{not resolved}",
                f"{prov}: laws.{law}.wls_exponent_b8_64.{key} (weighted log-log fit, b = 8..64"
                + (f"; chi2 = {f['chi2']:.1f} on {f['dof']} d.o.f." + (": pure power law REJECTED, effective exponent; s.e. scaled by sqrt(chi2/dof)"
                                                                 if f["power_law_rejected_5pct"] else "") if f["resolved"] else "") + ")")
            le = [e for e in L["local_exponents"][key] if e["b1"] == 64]
            if le:
                mac[f"XheavyLastExpo{kt}{tag}"] = (
                    xc.pm(le[0]["exponent"], le[0]["se"]) if le[0]["resolved"] else r"\text{not resolved}",
                    f"{prov}: laws.{law}.local_exponents.{key}[b 32 -> 64]")
    for law, _ in LAWS:
        le = [e for e in res["laws"][law]["ratio_local_exponents"] if e["b1"] == 64]
        if le:
            mac[f"XheavyLastExpoRatio{LAW_TAG[law]}"] = (
                xc.pm(le[0]["exponent"], le[0]["se"]) if le[0]["resolved"] else r"\text{not resolved}",
                f"{prov}: laws.{law}.ratio_local_exponents[b 32 -> 64] (local exponent of corr/Muon(2b), jackknife s.e.)")
    mac["XheavyRatioLowPredicted"] = (f"{2.0 - 2.0 ** 0.75:.3f}", "heuristic 2 - 2^((alpha-1)/2) at alpha = 2.5 (jury read; not a theorem)")
    if "max_abs_z" in val:
        mac["XheavyValidMaxZ"] = (f"{val['max_abs_z']:.1f}", f"{prov}: validation_control.max_abs_z ({val['n_z']} z-scores)")
        v8 = [v for v in val["rows"] if v["b"] == 8]
        if v8:
            mac["XheavyValidNaiveEight"] = (xc.pm(v8[0]["naive_over_plain_here"], v8[0]["naive_over_plain_here_se"]),
                                            f"{prov}: validation_control.rows[b=8].naive_over_plain_here")
    xc.write_macros(NAME, mac)

    # console report
    for law, _ in LAWS:
        L = res["laws"][law]
        print(f"== {law}")
        for r in L["table"]:
            print(f" b={r['b']:3d} n={r['reps']:3d} plain={r['plain']:+.3e}+-{r['plain_se']:.1e} "
                  f"plain2={r['plain2']:+.3e}+-{r['plain2_se']:.1e} corr={r['corr']:+.3e}+-{r['corr_se']:.1e} "
                  f"naive={r['naive']:+.3e}+-{r['naive_se']:.1e} | corr/plain2={r['corr_over_plain2']:+.4f}+-"
                  f"{r['corr_over_plain2_se']:.4f} naive/plain={r['naive_over_plain']:.4f}+-{r['naive_over_plain_se']:.4f} "
                  f"b*plain={r['b_plain']:.4f}+-{r['b_plain_se']:.4f} res={r['max_abs_residual']:.0e}")
        for k in ("plain", "plain2", "corr"):
            print("  local", k, " ".join(f"{e['b0']}-{e['b1']}:" + (f"{e['exponent']:+.3f}+-{e['se']:.3f}" if e["resolved"] else "n.r.")
                                         for e in L["local_exponents"][k]))
            print("  wls  ", k, L["wls_exponent_b8_64"][k])
    print("validation:", {k: v for k, v in val.items() if k != "rows"})
    for v in val.get("rows", []):
        print("  b=%d z: plain %+.2f plain2 %+.2f corr %+.2f naive %+.2f | naive/plain %.4f+-%.4f (ref %.4f+-%.4f)" % (
            v["b"], v["plain_z"], v["plain2_z"], v["corr_z"], v["naive_z"], v["naive_over_plain_here"],
            v["naive_over_plain_here_se"], v["naive_over_plain_ref"], v["naive_over_plain_ref_se"]))
    print("written", path, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--S", type=int, default=2_000_000)
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--maxmin", type=float, default=17.0, help="stop computing after this wall time (minutes)")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--bs", type=str, default=None, help="tiny tests only")
    a = ap.parse_args()
    if a.finalize:
        finalize()
        return
    bs = BS if a.bs is None else [int(x) for x in a.bs.split(",")]
    done = {(r["li"], r["b"], r["rep"]) for r in xc.read_lines(LINES)}
    # complete replications first (all laws and batch sizes of replication 0, then of replication 1, ...); inside a
    # replication the long tasks (large b) first
    tasks = [(li, b, rep, a.S) for rep in range(a.reps) for b in sorted(bs, reverse=True) for li in range(len(LAWS))
             if (li, b, rep) not in done]
    t0 = time.time()
    print(f"{len(tasks)} tasks, S={a.S}, reps={a.reps}, workers={a.workers}", flush=True)
    stopped = False
    pool = Pool(a.workers)
    try:
        for i, r in enumerate(pool.imap_unordered(one_task, tasks, chunksize=1)):
            xc.append_line(LINES, r)
            print(f"[{time.time() - t0:6.0f} s] {i + 1}/{len(tasks)} {r['law']} b={r['b']} rep={r['rep']} "
                  f"corr={r['corr']:+.3e} plain2={r['plain2']:+.3e} ({r['sec']:.1f} s, draw {r['sec_draw']:.1f})", flush=True)
            if time.time() - t0 > a.maxmin * 60.0:
                stopped = True
                print("wall-time budget reached: stopping", flush=True)
                break
    finally:
        pool.terminate()
        pool.join()
    finalize({"run_wall_seconds": time.time() - t0, "stopped_on_budget": stopped, "workers": a.workers,
              "reps_requested": a.reps})


if __name__ == "__main__":
    main()
