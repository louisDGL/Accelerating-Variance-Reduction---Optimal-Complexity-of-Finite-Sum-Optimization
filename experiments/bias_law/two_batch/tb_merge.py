"""Two-batch study: merges the shards written on the cluster into the result files read by analyze.py.

    python3 tb_slurm.py merge all        (or one of: secant, direct, extra, bzeros, bruns, cool, mom)

Files written in results/bias_law/two_batch/ (all small enough to be committed):
    phaseA_2x3.json          zeros of the mean fields by secant (format of phaseA_mean_field.py)
    phaseA_direct.json       fields at G = 0, slopes, one-step zeros of the corrected field (1x3, 2x3, 3x3)
    phaseA_extra.json        noise of the step at G = 0; radial component of the fields
    phaseB_zeros.json        zeros of the mean fields on the finite sum (instance of Figure 3 and two others)
    phaseB_runs.json         statistics of the stochastic runs, per method, batch size and checkpoint
    phaseC_cooldown.json     geometric cooldown: grid, best cell per method and batch size
    phaseD_momentum.json     runs with momentum
The per-chain arrays of the runs are kept in shards/ (not committed); every statistic of the report is in the JSON.
A phase with missing shards is merged from what exists and the number of missing shards is recorded.
"""
import json
import os

import numpy as np

import tb_slurm as T

SQ2 = T.SQ2
RES = T.OUT if not T.SM else os.path.join(T.SH, "merged")


def dump(name, obj, compact=False):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, name)
    with open(path + ".tmp", "w") as fh:
        if compact:                                          # one line: for the files with thousands of rows
            json.dump(obj, fh, separators=(",", ":"))
        else:
            json.dump(obj, fh, indent=1)
    os.replace(path + ".tmp", path)
    print(f"written {name} ({os.path.getsize(path) / 1e3:.0f} kB)")


def se(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def nuc(M):
    return float(np.linalg.svd(M, compute_uv=False).sum())


def signed_along(Wm, Wref, W_ls, Sig, paired=False):
    """Signed fraction of the bias of a reference method that a method keeps: <G_m, G_ref>_F / |G_ref|_F^2, with
    G = (mean of W over the chains or replications - W_ls) Sig the gradient of F at the mean. Unlike a norm it has no
    positive floor when G_m is zero. Standard error: delete-one jackknife over the chains of the method and over those
    of the reference, added in quadrature (independent chains); `paired`: the two come from the same replications,
    deleted together."""
    Wm, Wref = np.asarray(Wm), np.asarray(Wref)
    f = lambda a, r: float(np.sum(((a - W_ls) @ Sig) * ((r - W_ls) @ Sig)) / np.sum(((r - W_ls) @ Sig) ** 2))
    Cm, Cr = len(Wm), len(Wref); sm, sr = Wm.sum(0), Wref.sum(0)
    est = f(sm / Cm, sr / Cr)
    if paired:
        assert Cm == Cr
        loo = np.array([f((sm - Wm[i]) / (Cm - 1), (sr - Wref[i]) / (Cr - 1)) for i in range(Cm)])
        return est, float(np.sqrt((Cm - 1) / Cm * ((loo - loo.mean()) ** 2).sum()))
    l1 = np.array([f((sm - Wm[i]) / (Cm - 1), sr / Cr) for i in range(Cm)])
    l2 = np.array([f(sm / Cm, (sr - Wref[i]) / (Cr - 1)) for i in range(Cr)])
    v = (Cm - 1) / Cm * ((l1 - l1.mean()) ** 2).sum() + (Cr - 1) / Cr * ((l2 - l2.mean()) ** 2).sum()
    return est, float(np.sqrt(v))


def kept_ratio(f, Wm, Wref, W_ls, paired=False):
    """What a method keeps of a reference method, f(mean W_m - W_ls) / f(mean W_ref - W_ls), for a positive function f
    of the deviation from the minimizer (a norm, the excess loss); means over the chains or replications. A ratio of
    positive quantities: positive floor when the numerator is zero. Standard error: the delete-one jackknife of
    signed_along."""
    Wm, Wref = np.asarray(Wm), np.asarray(Wref)
    g = lambda a, r: float(f(a - W_ls) / f(r - W_ls))
    Cm, Cr = len(Wm), len(Wref); sm, sr = Wm.sum(0), Wref.sum(0)
    est = g(sm / Cm, sr / Cr)
    if paired:
        assert Cm == Cr
        loo = np.array([g((sm - Wm[i]) / (Cm - 1), (sr - Wref[i]) / (Cr - 1)) for i in range(Cm)])
        return est, float(np.sqrt((Cm - 1) / Cm * ((loo - loo.mean()) ** 2).sum()))
    l1 = np.array([g((sm - Wm[i]) / (Cm - 1), sr / Cr) for i in range(Cm)])
    l2 = np.array([g(sm / Cm, (sr - Wref[i]) / (Cr - 1)) for i in range(Cr)])
    v = (Cm - 1) / Cm * ((l1 - l1.mean()) ** 2).sum() + (Cr - 1) / Cr * ((l2 - l2.mean()) ** 2).sum()
    return est, float(np.sqrt(v))


def dist_ratio(Wm, Wref, W_ls, paired=False):
    """Distance to the minimizer that a method keeps of a reference method: |mean W_m - W_ls|_F / |mean W_ref - W_ls|_F.
    grad F = (W - W_ls) Sig weighs the directions of W - W_ls by the eigenvalues of Sig, so this ratio and the ratio of
    the gradient norms differ when the two deviations do not have the same direction."""
    return kept_ratio(np.linalg.norm, Wm, Wref, W_ls, paired)


def gap(dev, Sig):
    """Excess loss F(W_ls + dev) - F(W_ls) = tr(dev Sig dev^T) / 2 of the least-squares objective."""
    return float(0.5 * np.sum((dev @ Sig) * dev))


def gap_ratio(Wm, Wref, W_ls, Sig, paired=False):
    """Excess loss that a method keeps of a reference method, at the means over the chains or replications. It is
    quadratic in the deviation: its square root is the quantity to compare with a ratio of norms."""
    return kept_ratio(lambda d: gap(d, Sig), Wm, Wref, W_ls, paired)


def flat_share(dev, Sig):
    """Share of the squared Frobenius norm of dev = W - W_ls carried by the eigenvector of Sig (the second-moment
    matrix X^T X / n of the inputs) with the smallest eigenvalue, the direction that grad F = (W - W_ls) Sig weighs
    least."""
    lam, V = np.linalg.eigh(Sig)
    return float(np.sum((dev @ V[:, 0]) ** 2) / np.sum(dev ** 2))


# ----------------------------------------------------------------------------------------------------------------------
def merge_secant():
    import phaseA_mean_field as PA
    rows, missing, n = T.load("A2x3_secant")
    if not rows:
        return
    K, d = 2, 3
    bmax = max(r["b"] for r in rows)
    fits = [PA.fit_slope(rows, "plain", 4, bmax), PA.fit_slope(rows, "corr", 2, 32), PA.fit_slope(rows, "corr", 4, 64),
            PA.fit_slope(rows, "corr", 1, 16), PA.fit_slope(rows, "naive", 4, bmax)]
    S = T.plan_A2x3_secant()[0][0][4]
    reps = min(sum(1 for r in rows if r["b"] == b) for b in {r["b"] for r in rows})
    dump("phaseA_2x3.json", {
        "size": "2x3", "K": K, "d": d, "S_pairs_per_replication": S, "reps": reps, "seed": T.SEED,
        "noise": "i.i.d. entries Exp(1) - 1; batch means exact Gamma(b,1)/b - 1; nested pair xi_2b = (xi_b + xi_b')/2",
        "method": "scalar equation along 11^T, common random numbers, secant; s.e. over replications",
        "naive_ratio_predicted": PA.NAIVE_RATIO, "summary": PA.summarize(rows, K, d), "fits": fits,
        "replications": rows, "missing_shards": len(missing), "shards": n})


def wls_slope(bs, vals, ses):
    """Weighted least squares of log|val| on log b (weights from the s.e. of the logarithm); slope and its s.e."""
    x = np.log(np.asarray(bs, float)); y = np.log(np.abs(vals)); w = (np.abs(vals) / np.asarray(ses)) ** 2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    coef = cov @ (A.T @ (w * y))
    chi2 = float((w * (y - A @ coef) ** 2).sum())
    return float(coef[0]), float(np.sqrt(cov[0, 0])), float(np.exp(coef[1])), chi2


def merge_direct():
    out = {"noise": "i.i.d. entries Exp(1) - 1, exact Gamma batch means, nested pairs", "sizes": {},
           "method": ("fields at G = 0 projected on 11^T / (K d): h_b, h_2b, corrected h_c = sqrt(2) h_2b - h_b; "
                      "s.e. over independent blocks; slopes by symmetric differences with common random numbers; "
                      "zero of the corrected field by one Newton step from 0: c = -h_c(0) / (sqrt(2) s_2b - s_b)")}
    for size, phase in (("1x3", "A1x3_direct"), ("2x3", "A2x3_direct"), ("3x3", "A3x3_direct")):
        res, missing, n = T.load(phase)
        if not res:
            continue
        K, d = res[0]["K"], res[0]["d"]
        scale = float(np.sqrt(K * d))
        rows = []
        for b in sorted({r["b"] for r in res}):
            rb = [r for r in res if r["b"] == b]
            blocks = np.concatenate([r["blocks"] for r in rb]); slopes = np.concatenate([r["slopes"] for r in rb])
            hb, h2 = blocks[:, 0], blocks[:, 1]
            hc, hn = SQ2 * h2 - hb, 2.0 * h2 - hb
            sb, s2 = float(slopes[:, 0].mean()), float(slopes[:, 1].mean())
            sc, sn = SQ2 * s2 - sb, 2.0 * s2 - sb
            row = {"b": b, "pairs": int(sum(r["pairs"] for r in rb)), "blocks": int(len(hb)), "nuc_scale": scale,
                   "hb0": float(hb.mean()), "hb0_se": se(hb), "h2b0": float(h2.mean()), "h2b0_se": se(h2),
                   "hc0": float(hc.mean()), "hc0_se": se(hc), "hn0": float(hn.mean()), "hn0_se": se(hn),
                   "slope_b": sb, "slope_b_se": se(slopes[:, 0]), "slope_2b": s2, "slope_2b_se": se(slopes[:, 1]),
                   "slope_corr": sc,
                   "corr_zero": float(-hc.mean() / sc), "corr_zero_se": se(hc) / abs(sc),
                   "plain_newton": float(-hb.mean() / sb), "plain_newton_se": se(hb) / abs(sb),
                   "plain2_newton": float(-h2.mean() / s2), "plain2_newton_se": se(h2) / abs(s2),
                   "naive_newton": float(-hn.mean() / sn), "naive_newton_se": se(hn) / abs(sn),
                   "seconds": float(sum(r["seconds"] for r in rb))}
            rows.append(row)
        entry = {"K": K, "d": d, "rows": rows, "missing_shards": len(missing), "shards": n}
        ok = [r for r in rows if abs(r["corr_zero"]) > 2.0 * r["corr_zero_se"]]
        entry["resolved_b"] = [r["b"] for r in ok]
        for key, sub in (("fit_corr_zero", ok), ("fit_corr_zero_b_ge_2", [r for r in ok if r["b"] >= 2]),
                         ("fit_corr_zero_b_ge_4", [r for r in ok if r["b"] >= 4])):
            if len(sub) >= 3:
                sl, sl_se, pref, chi2 = wls_slope([r["b"] for r in sub], [r["corr_zero"] for r in sub],
                                                  [r["corr_zero_se"] for r in sub])
                entry[key] = {"b": [r["b"] for r in sub], "slope": sl, "slope_se": sl_se, "prefactor": pref,
                              "chi2": chi2, "dof": len(sub) - 2, "same_sign": bool(len({np.sign(r["corr_zero"]) for r in sub}) == 1)}
        okh = [r for r in rows if abs(r["hc0"]) > 2.0 * r["hc0_se"] and r["b"] >= 2]
        if len(okh) >= 3:
            sl, sl_se, _, chi2 = wls_slope([r["b"] for r in okh], [r["hc0"] for r in okh], [r["hc0_se"] for r in okh])
            entry["fit_hc0_b_ge_2"] = {"b": [r["b"] for r in okh], "slope": sl, "slope_se": sl_se, "chi2": chi2,
                                       "dof": len(okh) - 2, "predicted": -1.5}
        okb = [r for r in rows if r["b"] >= 2]
        if len(okb) >= 3:
            sl, sl_se, _, chi2 = wls_slope([r["b"] for r in okb], [r["hb0"] for r in okb], [r["hb0_se"] for r in okb])
            entry["fit_hb0_b_ge_2"] = {"slope": sl, "slope_se": sl_se, "chi2": chi2, "dof": len(okb) - 2, "predicted": -0.5}
        out["sizes"][size] = entry
        for r in rows:
            print(f"  {size} b={r['b']:3d} pairs={r['pairs']:.1e}  h_b(0)={r['hb0']:+.3e}  h_c(0)={r['hc0']:+.3e}+-{r['hc0_se']:.1e}  "
                  f"corrected zero |G|*={scale * r['corr_zero']:+.3e}+-{scale * r['corr_zero_se']:.1e}  "
                  f"(b^2 x {r['b'] ** 2 * scale * r['corr_zero']:+.4f})  slope ratio {r['slope_2b'] / r['slope_b']:.4f}")
        for k in ("fit_corr_zero", "fit_corr_zero_b_ge_2", "fit_corr_zero_b_ge_4", "fit_hc0_b_ge_2", "fit_hb0_b_ge_2"):
            if k in entry:
                print("   ", k, entry[k])
    if out["sizes"]:
        dump("phaseA_direct.json", out)


def merge_extra():
    res, missing, n = T.load("Aextra")
    if not res:
        return
    out = {"size": "2x3", "noise": "i.i.d. entries Exp(1) - 1, exact batch means, nested pairs", "step_noise": [],
           "radial": [], "missing_shards": len(missing),
           "gaussian_1d": {"R1_second_moment": 3.0 - SQ2, "R2_second_moment": 2.5 - SQ2,
                           "note": "sign steps, Gaussian noise, G = 0: E[s_2b s_b] = 1/2"}}
    for r in sorted([x for x in res if x["kind"] == "noise"], key=lambda x: x["b"]):
        row = {"b": r["b"], "pairs": r["pairs"], "cross": r["cross"]}
        for k in ("muon_b", "muon_2b", "R1", "R2"):
            row[k] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in r[k].items()}
        # variance of the averaged iterate: cov / slope^2 with slopes sqrt(b) J (Muon(b), R1, R2) and sqrt(2b) J
        for k in ("muon_b", "R1", "R2"):
            row[k]["avg_variance_over_muon_2b"] = 2.0 * row[k]["cov_trace"] / row["muon_2b"]["cov_trace"]
            row[k]["cov_over_muon_b"] = row[k]["cov_trace"] / row["muon_b"]["cov_trace"]
        row["muon_2b"]["avg_variance_over_muon_2b"] = 1.0
        out["step_noise"].append(row)
        print(f"  noise b={r['b']:2d}: " + "  ".join(f"{k}: E|O|^2={row[k]['second_moment']:.3f} "
              f"var/var(Muon 2b)={row[k]['avg_variance_over_muon_2b']:.2f}" for k in ("muon_b", "muon_2b", "R1", "R2")))
    for r in sorted([x for x in res if x["kind"] == "radial"], key=lambda x: x["b"]):
        for ir, rad in enumerate(r["radii"]):
            row = {"b": r["b"], "r": rad, "pairs": r["pairs"], "directions": r["ndir"]}
            for k in ("corr", "m2b"):
                m, s = r[k]["mean"][ir], r[k]["se"][ir]
                j = int(np.argmin(m))
                row[k] = {"min": float(m[j]), "min_se": float(s[j]), "max": float(m.max()), "argmin": j,
                          "n_negative_3se": int((m + 3.0 * s < 0).sum())}
            out["radial"].append(row)
            print(f"  radial b={r['b']:2d} r={rad:5.2f}: corrected min {row['corr']['min']:+.4f}+-{row['corr']['min_se']:.4f} "
                  f"({row['corr']['n_negative_3se']} dir. negative)   Muon(2b) min {row['m2b']['min']:+.4f} "
                  f"({row['m2b']['n_negative_3se']} negative)")
    dump("phaseA_extra.json", out)


def merge_bzeros():
    import phaseB_dynamics as PB
    from tb_lib import weighted_lad
    res, missing, n = T.load("Bzeros")
    res2, missing2, n2 = T.load("Bzeros2")
    res, missing, n = res + res2, missing + missing2, n + n2
    if not res:
        return
    kinds = ("muon_b", "muon_2b", "corrected", "naive")
    S = T.plan_Bzeros()[0][0][3]
    out = {"S_pairs": S, "sampling": "with replacement", "seed": T.SEED, "missing_shards": len(missing), "instances": {}}
    for inst in sorted({r["inst"] for r in res}):
        PB.set_instance(inst)
        W_lad = weighted_lad(PB.X, PB.Y, PB.W_LS)
        ri = [r for r in res if r["inst"] == inst]
        summ = []
        for b in sorted({r["b"] for r in ri}):
            rb = [r for r in ri if r["b"] == b]
            row = {"b": b, "reps": len(rb)}
            for k in kinds:
                g = np.array([r[k]["gnorm"] for r in rb])
                Wmean = np.mean([r[k]["W"] for r in rb], axis=0)
                Ws = np.array([r[k]["W"] for r in rb]); R = len(rb)
                loo = np.array([PB.gnorm((Ws.sum(0) - Ws[i]) / (R - 1)) for i in range(R)]) if R > 1 else np.zeros(1)
                gbar = PB.gnorm(Wmean)
                # noise floor of the norm of the mean root: E|mean|^2 = |true|^2 + s^2 / R with s^2 the variance of one root
                s2 = max(float((g ** 2).mean()) - gbar ** 2, 0.0) * R / max(R - 1, 1)
                row[k] = {"gnorm_mean": float(g.mean()), "gnorm_se": se(g), "gnorm_of_mean_root": gbar,
                          "gnorm_of_mean_root_jk_se": float(np.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())),
                          "gnorm_debiased": float(np.sqrt(max(gbar ** 2 - s2 / R, 0.0))),
                          "all_success": bool(all(r[k]["success"] for r in rb)),
                          "max_residual": float(max(r[k]["residual"] for r in rb))}
                # the same zero in distance to the minimizer (added 10 December after the revision check, finding RC1)
                dev = Ws - PB.W_LS
                dloo = np.array([np.linalg.norm((dev.sum(0) - dev[i]) / (R - 1)) for i in range(R)]) if R > 1 else np.zeros(1)
                gloo = np.array([gap((dev.sum(0) - dev[i]) / (R - 1), PB.SIG) for i in range(R)]) if R > 1 else np.zeros(1)
                row[k].update({"dist_of_mean_root": float(np.linalg.norm(dev.mean(0))),
                               "dist_of_mean_root_jk_se": float(np.sqrt((R - 1) / R * ((dloo - dloo.mean()) ** 2).sum())),
                               "flat_share": flat_share(dev.mean(0), PB.SIG),
                               "gap_of_mean_root": gap(dev.mean(0), PB.SIG),
                               "gap_of_mean_root_jk_se": float(np.sqrt((R - 1) / R * ((gloo - gloo.mean()) ** 2).sum()))})
            for k in ("corrected", "naive", "muon_b"):       # signed fraction of the zero of Muon(2b), same replications
                fr, fse = signed_along([r[k]["W"] for r in rb], [r["muon_2b"]["W"] for r in rb], PB.W_LS, PB.SIG, paired=True)
                row[k]["signed_fraction_of_muon_2b"] = fr; row[k]["signed_fraction_of_muon_2b_se"] = fse
                dr, dse = dist_ratio([r[k]["W"] for r in rb], [r["muon_2b"]["W"] for r in rb], PB.W_LS, paired=True)
                row[k]["dist_ratio_to_muon_2b"] = dr; row[k]["dist_ratio_to_muon_2b_se"] = dse
                gr, gse = gap_ratio([r[k]["W"] for r in rb], [r["muon_2b"]["W"] for r in rb], PB.W_LS, PB.SIG, paired=True)
                row[k]["gap_ratio_to_muon_2b"] = gr; row[k]["gap_ratio_to_muon_2b_se"] = gse
            gain = np.array([r["muon_2b"]["gnorm"] / r["corrected"]["gnorm"] for r in rb])
            row["gain_over_muon_2b"] = {"ratio_of_means": row["muon_2b"]["gnorm_mean"] / row["corrected"]["gnorm_mean"],
                                        "ratio_of_mean_roots": row["muon_2b"]["gnorm_of_mean_root"] / row["corrected"]["gnorm_of_mean_root"],
                                        "mean_of_ratios": float(gain.mean()), "se_of_ratios": se(gain)}
            summ.append(row)
        ent = {"instance": f"ls_problem(n=2000, seed={inst}) of muon/theory_checks/make_paper_figures.py",
               "reps": min(row["reps"] for row in summ), "reps_per_b": {str(row["b"]): row["reps"] for row in summ},
               "exact_b1": {"gnorm_W_lad": PB.gnorm(W_lad), "dist_lad_ls": float(np.linalg.norm(W_lad - PB.W_LS))},
               "sigma_eigenvalues": [float(v) for v in np.linalg.eigvalsh(PB.SIG)],
               "summary": summ}
        out["instances"][str(inst)] = ent
        print(f"  instance {inst}: exact batch-one zero of Muon |grad F|_* = {ent['exact_b1']['gnorm_W_lad']:.5f}")
        for row in summ:
            print(f"   b={row['b']:2d} ({row['reps']} reps): " + "  ".join(
                f"{k} {row[k]['gnorm_of_mean_root']:.5f} ({row[k]['gnorm_mean']:.5f}+-{row[k]['gnorm_se']:.5f})" for k in kinds)
                + f"  gain {row['gain_over_muon_2b']['ratio_of_mean_roots']:.1f}")
    PB.set_instance(4)
    main = out["instances"].get("4")
    if main:                                             # top-level keys of the instance of Figure 3 (format of 9 December)
        out.update({"instance": main["instance"], "reps": main["reps"], "exact_b1": main["exact_b1"],
                    "sigma_eigenvalues": main["sigma_eigenvalues"], "summary": main["summary"]})
    dump("phaseB_zeros.json", out)


def pooled_bias(tail, W_ls, Sig):
    """Nuclear norm of grad F at the mean over the chains of the tail averages, with a delete-one jackknife s.e."""
    C = tail.shape[0]
    tot = tail.sum(0)
    est = nuc((tot / C - W_ls) @ Sig)
    loo = np.array([nuc(((tot - tail[i]) / (C - 1) - W_ls) @ Sig) for i in range(C)])
    return est, float(np.sqrt((C - 1) / C * ((loo - loo.mean()) ** 2).sum()))


# Sign flips for the noise floor of the pooled gradient norm. With 200 its Monte Carlo error was about 3 %, and one row
# (momentum 0.9, R2, b = 4) sat within that error of the three-floor threshold; with 4000 it is below 1 %.
FLIPS = 4000


def chain_stats(tail, last, W_ls, Sig):
    """Statistics of one (method, batch size, checkpoint): tail and last are (chains, K, d)."""
    C = tail.shape[0]
    bias, bias_se = pooled_bias(tail, W_ls, Sig)
    dt = np.linalg.norm(tail - W_ls, axis=(1, 2)); dl = np.linalg.norm(last - W_ls, axis=(1, 2))
    gt = np.array([nuc((tail[i] - W_ls) @ Sig) for i in range(C)])
    mean_dev = tail.mean(0) - W_ls
    lt = 0.5 * np.einsum("cij,jk,cik->c", tail - W_ls, Sig, tail - W_ls)      # excess loss F - F(W_ls) of each chain
    ll = 0.5 * np.einsum("cij,jk,cik->c", last - W_ls, Sig, last - W_ls)
    var = float(((tail - tail.mean(0)) ** 2).sum((1, 2)).mean() * C / max(C - 1, 1))
    # Noise floor of the pooled bias: the nuclear norm of a noisy mean is positive even when the bias is zero. Its
    # expectation under zero bias is estimated by flipping the signs of the centred chains at random.
    dev = tail - tail.mean(0)
    rs = np.random.default_rng(12345)
    flips = rs.choice([-1.0, 1.0], (FLIPS, C)) @ dev.reshape(C, -1) / C
    floor = float(np.linalg.svd(flips.reshape(FLIPS, *dev.shape[1:]) @ Sig, compute_uv=False).sum(1).mean())
    rb = np.random.default_rng(2026)                         # bootstrap over the chains: s.e. of the medians
    idx = rb.integers(0, C, (1000, C))
    mse = lambda v: float(np.median(v[idx], axis=1).std(ddof=1))
    # The excess loss at a noisy mean is positive too: its expectation under zero bias is tr(Sig Cov) / (2 C).
    gap_floor = float(0.5 * np.einsum("cij,jk,cik->", dev, Sig, dev) / max(C - 1, 1) / C)
    return {"chains": int(C), "bias": bias, "bias_se": bias_se, "bias_noise_floor": floor,
            "pooled_dist": float(np.linalg.norm(mean_dev)), "pooled_mean_minus_W_ls": mean_dev.tolist(),
            "flat_share": flat_share(mean_dev, Sig), "pooled_gap": gap(mean_dev, Sig), "pooled_gap_floor": gap_floor,
            "tail_gap_mean": float(lt.mean()), "tail_gap_se": se(lt), "last_gap_mean": float(ll.mean()),
            "last_gap_se": se(ll), "last_gap_median": float(np.median(ll)), "last_gap_median_se": mse(ll),
            "last_dist_median_se": mse(dl), "noise_floor_flips": FLIPS,
            "tail_dist_mean": float(dt.mean()), "tail_dist_se": se(dt), "tail_dist_median": float(np.median(dt)),
            "tail_rms": float(np.sqrt((dt ** 2).mean())), "tail_var_trace": var,
            "tail_gnorm_mean": float(gt.mean()), "tail_gnorm_se": se(gt),
            "last_dist_median": float(np.median(dl)), "last_dist_mean": float(dl.mean()), "last_dist_se": se(dl)}


def merge_bruns():
    import phaseB_dynamics as PB
    from tb_lib import COST, length
    PB.set_instance(4)
    res, missing, n = T.load("Bruns")
    if not res:
        return
    cps = res[0]["checkpoints"]
    out = {"instance": "ls_problem(n=2000, seed=4)", "T": res[0]["T"], "checkpoints": cps,
           "lengths": "eta_t = 0.3 (1 + t/200)^(-3/4)", "length_at_checkpoints": [float(length(c)) for c in cps],
           "tail": "average of the iterates over (t/2, t] at each checkpoint t", "cost": COST, "seed": T.SEED,
           "missing_shards": len(missing), "W_ls": PB.W_LS.tolist(), "sigma": PB.SIG.tolist(), "runs": []}
    arrays = {}
    for m in T.B_NTASK:
        for b in sorted({r["b"] for r in res if r["method"] == m}):
            rb = sorted([r for r in res if r["method"] == m and r["b"] == b], key=lambda r: r["seed"])
            assert len({r["seed"] for r in rb}) == len(rb), (m, b)
            tail = np.concatenate([r["tail"] for r in rb], axis=1); last = np.concatenate([r["last"] for r in rb], axis=1)
            for r in rb:      # every task must be on instance 4: the minimizers of the other instances are > 3 away
                dist = float(np.linalg.norm(r["last"][-1].mean(0) - PB.W_LS))
                assert dist < 1.0, f"{m} b={b} seed={r['seed']}: mean last iterate at {dist:.2f} of W_LS(4), wrong instance?"
            arrays[f"{m}__b{b}__tail"] = tail; arrays[f"{m}__b{b}__last"] = last
            rec = {"method": m, "b": b, "tasks": len(rb), "seconds": float(sum(r["seconds"] for r in rb)),
                   "checkpoints": [chain_stats(tail[j], last[j], PB.W_LS, PB.SIG) for j in range(len(cps))]}
            out["runs"].append(rec)
            e = rec["checkpoints"][-1]
            print(f"  {m:16s} b={b:2d} ({e['chains']:4d} chains): bias {e['bias']:.3e}+-{e['bias_se']:.1e}  "
                  f"one run averaged {e['tail_dist_mean']:.3e}  last {e['last_dist_median']:.3e}")
    for rec in out["runs"]:                                  # signed fraction of the bias of Muon(2b), same b and checkpoint
        m, b = rec["method"], rec["b"]
        if m == "muon_2b" or f"muon_2b__b{b}__tail" not in arrays:
            continue
        for j in range(len(cps)):
            fr, fse = signed_along(arrays[f"{m}__b{b}__tail"][j], arrays[f"muon_2b__b{b}__tail"][j], PB.W_LS, PB.SIG)
            rec["checkpoints"][j]["signed_fraction_of_muon_2b"] = fr; rec["checkpoints"][j]["signed_fraction_of_muon_2b_se"] = fse
            dr, dse = dist_ratio(arrays[f"{m}__b{b}__tail"][j], arrays[f"muon_2b__b{b}__tail"][j], PB.W_LS)
            rec["checkpoints"][j]["dist_ratio_to_muon_2b"] = dr; rec["checkpoints"][j]["dist_ratio_to_muon_2b_se"] = dse
            gr, gse = gap_ratio(arrays[f"{m}__b{b}__tail"][j], arrays[f"muon_2b__b{b}__tail"][j], PB.W_LS, PB.SIG)
            rec["checkpoints"][j]["gap_ratio_to_muon_2b"] = gr; rec["checkpoints"][j]["gap_ratio_to_muon_2b_se"] = gse
    np.savez_compressed(os.path.join(T.SH, "phaseB_runs_chains.npz"), W_LS=PB.W_LS, SIG=PB.SIG, **arrays)
    dump("phaseB_runs.json", out)


def merge_cool():
    res, missing, n = T.load("Ccool2")
    if not res:
        return
    import phaseC_cooldown as PC
    summ = []
    fin = lambda v: np.where(np.isfinite(v), v, np.inf)
    for b in sorted({r["b"] for r in res}):
        for m in T.C_COOL + ("saga_euclid",):
            rm = [r for r in res if r["method"] == m and r["b"] == b]
            if not rm:
                continue
            cells = []
            for (q, lr0) in sorted({(r["q"], r["lr0"]) for r in rm}):
                rc = [r for r in rm if (r["q"], r["lr0"]) == (q, lr0)]
                vs = fin(np.array([r["final"] for r in rc if r["seed"] in T.C_SELECT]))
                v = fin(np.array([r["final"] for r in rc if r["seed"] in T.C_EVAL]))
                if len(vs) == 0 or len(v) == 0:                       # smoke runs: a single set of seeds
                    vs = v = fin(np.array([r["final"] for r in rc]))
                # "median", "min", "max": the ten evaluation seeds; "select_median": the ten selection seeds
                cells.append({"q": q, "lr0": lr0, "median": float(np.median(v)), "min": float(v.min()),
                              "max": float(v.max()), "seeds": int(len(v)), "select_median": float(np.median(vs)),
                              "select_seeds": int(len(vs))})
            best = min(cells, key=lambda c: c["select_median"])
            qs = sorted({c["q"] for c in cells}); ls = sorted({c["lr0"] for c in cells})
            best = dict(best, on_edge_q=bool(len(qs) > 1 and best["q"] in (qs[0], qs[-1])),
                        on_edge_lr0=bool(best["lr0"] in (ls[0], ls[-1])))
            summ.append({"method": m, "b": b, "best": best, "grid": cells})
            print(f"  b={b:2d} {m:12s} best median {best['median']:.3e} [{best['min']:.1e}, {best['max']:.1e}] at q={best['q']}, "
                  f"lr0 (or c)={best['lr0']}  edge: q {best['on_edge_q']}, lr0 {best['on_edge_lr0']}")
    prob = PC.C.problem(PC.SPEC)
    g6 = lambda v: float(f"{v:.6g}") if np.isfinite(v) else None       # None: a run that overflowed
    runs = [[r["method"], r["b"], r["q"], r["lr0"], r["seed"], g6(r["final"]), g6(r["min"])] for r in res]
    for e in summ:
        for c in e["grid"] + [e["best"]]:
            for k in ("median", "min", "max", "select_median"):
                c[k] = c[k] if np.isfinite(c[k]) else None                  # JSON has no infinity
    dump("phaseC_cooldown.json", {
        "instance": "ls-cond: " + PC.C.spec_tag(PC.SPEC), "passes": res[0]["passes"], "seeds": list(T.C_SEEDS),
        "select_seeds": list(T.C_SELECT), "eval_seeds": list(T.C_EVAL),
        "rule": "best cell = smallest median of the final value over the selection seeds; reported: median, min, max over the evaluation seeds",
        "table_pass": "the initial full gradient of a table method is charged one pass (299 passes of steps)",
        "q_grid": list(T.C_QS), "lr0_grid": list(T.C_LR0S), "saga_c_grid": list(T.C_CS), "batches": list(T.C_BATCHES),
        "R2": prob.R2, "map": "exact polar factor (lab orth 'svd')", "momentum": "none",
        "sampling": "with replacement without a table; b distinct indices with a table", "summary": summ,
        "runs_columns": ["method", "b", "q", "lr0", "seed", "final", "min"], "runs": runs, "missing_shards": len(missing)},
        compact=True)


def merge_mom():
    import phaseD_momentum as PD
    res, missing, n = T.load("Dmom")
    if not res:
        return
    rows = []; tails = {}
    for beta in sorted({r["beta"] for r in res}):
        for b in sorted({r["b"] for r in res}):
            for m in T.D_NTASK:
                rb = sorted([r for r in res if (r["beta"], r["b"], r["method"]) == (beta, b, m)], key=lambda r: r["seed"])
                if not rb:
                    continue
                assert len({r["seed"] for r in rb}) == len(rb)
                tail = np.concatenate([r["tail"] for r in rb]); last = np.concatenate([r["last"] for r in rb])
                st = chain_stats(tail, last, PD.W_LS, PD.SIG)
                tails[(beta, b, m)] = tail
                st.update({"method": m, "b": b, "beta": beta, "T": rb[0]["T"],
                           "b_eff": b * (1 + beta + beta ** 2) / (1 - beta ** 2)})
                rows.append(st)
                print(f"  beta={beta} {m:12s} b={b}: bias {st['bias']:.3e}+-{st['bias_se']:.1e} ({st['chains']} chains)  "
                      f"last {st['last_dist_median']:.3e}")
    for st in rows:                                          # signed fraction of the bias of momentum Muon at batch 2b
        key = (st["beta"], st["b"], "mom_muon_2b")
        if st["method"] != "mom_muon_2b" and key in tails:
            fr, fse = signed_along(tails[(st["beta"], st["b"], st["method"])], tails[key], PD.W_LS, PD.SIG)
            st["signed_fraction_of_muon_2b"] = fr; st["signed_fraction_of_muon_2b_se"] = fse
            dr, dse = dist_ratio(tails[(st["beta"], st["b"], st["method"])], tails[key], PD.W_LS)
            st["dist_ratio_to_muon_2b"] = dr; st["dist_ratio_to_muon_2b_se"] = dse
            gr, gse = gap_ratio(tails[(st["beta"], st["b"], st["method"])], tails[key], PD.W_LS, PD.SIG)
            st["gap_ratio_to_muon_2b"] = gr; st["gap_ratio_to_muon_2b_se"] = gse
    dump("phaseD_momentum.json", {"instance": "ls_problem(n=2000, seed=4)", "lengths": "eta_t = 0.3 (1 + t/200)^(-3/4)",
                                  "tail": "average over (T/2, T]", "rows": rows, "missing_shards": len(missing)})


MERGES = {"secant": merge_secant, "direct": merge_direct, "extra": merge_extra, "bzeros": merge_bzeros,
          "bruns": merge_bruns, "cool": merge_cool, "mom": merge_mom}


def main(which):
    for name, fn in MERGES.items():
        if which in ("all", name):
            print(f"== {name}")
            fn()
