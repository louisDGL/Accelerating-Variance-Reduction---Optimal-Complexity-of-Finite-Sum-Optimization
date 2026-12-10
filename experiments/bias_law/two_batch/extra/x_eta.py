"""Complementary run "eta" of the two-batch study (10 December 2026): the offset of the stationary mean at step eta.

Question (process/reviews/math_review.md, section 6, "Missing in the formula"): at a constant step eta the stationary
mean of the iteration W <- W - eta * direction sits at the zero of the mean field plus an offset O(eta). Is the "bias
of the runs" of R1 and R2 in phase B this offset or the zero of the corrected field?

Design (fixed before any result).
  Instance: the finite sum of phase B, phaseB_dynamics.set_instance(4); gradients and step exactly as in the no-table
  branch of phaseB_dynamics.run_task (batches with replacement, G = R^T X / b, W <- W - eta * direction(method, G1, G2, b)),
  with a CONSTANT step eta and a start at W_LS.
  Steps: the grid (0.02, 0.01, 0.005, 0.0025) shifted by factors of 2 until it brackets the tail mean of the main
  schedule, mean of length(t) over (T/2, T], T = 240000.
  Per task: C chains in parallel, burn-in N0 = S0(b) / eta steps with S0(b) = S0 sqrt(8 / b) (the relaxation time of
  the slowest mode is about 1.8 sqrt(8 / b) in units of eta t, measured in a preliminary test on Muon(b)), then N steps
  averaged, in two halves. Stored: for each block of BLOCK chains, the mean over the block and over each half window of
  grad F(W_t) = (W_t - W_LS) Sigma (the objective is quadratic). The blocks are the independent replications of all
  the standard errors.
  Order: b = 8 (all replications), then b = 2 and b = 32.

Analysis (--finalize, or at the end of the run): per (method, b, eta) the mean gradient matrix M, its standard error,
its nuclear norm, its component along U_b (Frobenius-unit direction of the zero of Muon(b)'s mean field, taken from the
replications of phase B's zeros: eta_field_zeros.json, written by --prep from the shards of the main phase);
per (method, b) weighted least squares a + c eta (and a + c eta + d eta^2) of the component and of every entry.

Usage:  python3 extra/x_eta.py --prep                     (local, a few seconds: snapshot of the zeros of the fields)
        python3 extra/x_eta.py --workers 16               (the Slurm job)
        python3 extra/x_eta.py --finalize                 (aggregation of the finished tasks only)
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_common as XC  # noqa: E402
import phaseB_dynamics as PB  # noqa: E402
from tb_lib import direction, length  # noqa: E402

NAME = "eta"
SEED = 20261210
METHODS = ("R1", "R2", "muon_b", "muon_2b", "naive")          # order of priority
MID = {"muon_b": 0, "muon_2b": 1, "R1": 2, "R2": 3, "naive": 4}
FIELD = {"muon_b": "muon_b", "muon_2b": "muon_2b", "R1": "corrected", "R2": "corrected", "naive": "naive"}
B_T = 240_000                                                 # horizon of the main runs (tb_slurm.B_T)
BASE_GRID = (0.02, 0.01, 0.005, 0.0025)
BLOCK = 16                                                    # chains per stored block

PB.set_instance(4)
X, Y, W_LS, SIG = PB.X, PB.Y, PB.W_LS, PB.SIG
NS, D = X.shape
K = Y.shape[1]


def tail_step():
    t = np.arange(B_T // 2 + 1, B_T + 1)
    return float(length(t).mean())


def eta_grid():
    tail = tail_step()
    g = np.array(BASE_GRID)
    while tail < g.min():
        g = g / 2.0
    while tail > g.max():
        g = g * 2.0
    return [float(e) for e in g], tail


def burn_in(b, eta, S0):
    return int(round(S0 * np.sqrt(8.0 / b) / eta))


# ----------------------------------------------------------------------------------------------------------------------
# one task: C chains at one (method, b, eta)
# ----------------------------------------------------------------------------------------------------------------------
def chain_task(args):
    b, method, eta, rep, C, N0, N = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 7, b, MID[method], int(round(eta * 1e6)), rep]))
    t0 = time.time()
    W = np.broadcast_to(W_LS, (C, K, D)).copy()
    m = b if method == "muon_b" else 2 * b
    acc = np.zeros((2, C, K, D))
    half = N // 2
    for t in range(N0 + N):
        B = rng.integers(0, NS, (C, m))
        XB = X[B]
        R = XB @ W.transpose(0, 2, 1) - Y[B]                              # residuals, (C, m, K)
        G1 = R[:, :b].transpose(0, 2, 1) @ XB[:, :b] / b
        G2 = None if method == "muon_b" else R[:, b:].transpose(0, 2, 1) @ XB[:, b:] / b
        W = W - eta * direction(method, G1, G2, b)
        if t >= N0:
            acc[0 if t - N0 < half else 1] += W
    acc[0] /= half
    acc[1] /= (N - half)
    G = (acc - W_LS) @ SIG                                               # (2, C, K, D): gradient at the half-window means
    nb = C // BLOCK
    Gb = G[:, :nb * BLOCK].reshape(2, nb, BLOCK, K, D).mean(2)            # block means, (2, nb, K, D)
    sd_chain = G.mean(0).std(0, ddof=1)                                   # spread over chains of the full-window mean
    return {"b": b, "method": method, "eta": eta, "rep": rep, "C": C, "N0": N0, "N": N, "block": BLOCK,
            "seconds": time.time() - t0, "halves": Gb, "sd_chain": sd_chain}


def reference_step(method, b, eta, C, steps, seed):
    """The same recursion written with the einsum expressions of phaseB_dynamics.run_task (check of the fast kernel)."""
    rng = np.random.default_rng(seed)
    W = np.broadcast_to(W_LS, (C, K, D)).copy()
    for _ in range(steps):
        m = b if method == "muon_b" else 2 * b
        B = rng.integers(0, NS, (C, m))
        XB = X[B]
        R = np.einsum('ckd,cmd->cmk', W, XB) - Y[B]
        G1 = np.einsum('cmk,cmd->ckd', R[:, :b], XB[:, :b]) / b
        G2 = None if method == "muon_b" else np.einsum('cmk,cmd->ckd', R[:, b:], XB[:, b:]) / b
        W = W - eta * direction(method, G1, G2, b)
    return W


def plan(a):
    grid, _ = eta_grid()
    reps = {int(k): int(v) for k, v in (x.split(":") for x in a.reps.split(","))}
    order = []                                                           # (b, rep) in order of priority
    b8 = [(8, r) for r in range(reps.get(8, 0))]
    rest = []
    for r in range(max([v for k, v in reps.items() if k != 8] + [0])):
        for b in (2, 32):
            if r < reps.get(b, 0):
                rest.append((b, r))
    order = b8 + rest
    tasks = []
    for b, r in order:
        for method in METHODS:
            for eta in sorted(grid):                                     # the longest burn-in first
                tasks.append((b, method, eta, r, a.C, burn_in(b, eta, a.S0), a.N))
    return tasks


# ----------------------------------------------------------------------------------------------------------------------
# zeros of the mean fields of phase B, as matrices (snapshot of the shards of the main phase)
# ----------------------------------------------------------------------------------------------------------------------
def prep():
    rows = []
    for ph in ("Bzeros", "Bzeros2"):
        for p in sorted(glob.glob(os.path.join(XC.MAIN, "shards", ph, "*.pkl"))):
            with open(p, "rb") as fh:
                rows.extend(r for r in pickle.load(fh)["results"] if r.get("inst", 4) == 4)
    out = {"source": "results/bias_law/two_batch/shards/Bzeros and Bzeros2 (replications of phaseB_dynamics.zero_task, "
                     "instance 4): gradient at each zero, G = (W_zero - W_LS) Sigma", "b": {}}
    for b in sorted({r["b"] for r in rows}):
        rb = sorted([r for r in rows if r["b"] == b], key=lambda r: r["rep"])
        ent = {"reps": len(rb), "rep_ids": [r["rep"] for r in rb]}
        for k in ("muon_b", "muon_2b", "corrected", "naive"):
            G = np.array([(np.array(r[k]["W"]) - W_LS) @ SIG for r in rb])
            ent[k] = {"G_reps": G, "G_mean": G.mean(0), "nuc_of_mean": float(np.linalg.svd(G.mean(0), compute_uv=False).sum()),
                      "all_success": bool(all(r[k]["success"] for r in rb))}
        Gm = ent["muon_b"]["G_mean"]
        ent["U"] = Gm / np.linalg.norm(Gm)
        out["b"][str(b)] = ent
        print(f"b={b:2d}: {len(rb)} reps, |G_zero(muon_b)|_F = {np.linalg.norm(Gm):.5f}, nuc: " + "  ".join(
            f"{k} {ent[k]['nuc_of_mean']:.5f}" for k in ("muon_b", "muon_2b", "corrected", "naive")))
    print("written", XC.dump(f"{NAME}_field_zeros.json", out))


# ----------------------------------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------------------------------
def fmt(x, se):
    """LaTeX 'value +- standard error': scientific form, or plain decimals when the relative error is below 0.3 %
    (two decimals of the mantissa would print the error as 0.00)."""
    return XC.scipm(x, se) if se >= 3e-3 * abs(x) else XC.pm(x, se)


def nuc(M):
    return float(np.linalg.svd(np.asarray(M).reshape(K, D), compute_uv=False).sum())


def wls(x, y, s, deg):
    """Weighted least squares of y on 1, x, ..., x^deg. Returns coefficients, their standard errors, chi-square, degrees
    of freedom and the matrix L with coefficients = L y."""
    x, y, s = np.asarray(x, float), np.asarray(y, float), np.asarray(s, float)
    A = np.vander(x, deg + 1, increasing=True)
    w = 1.0 / s ** 2
    cov = np.linalg.inv(A.T @ (w[:, None] * A))
    L = cov @ (A.T * w)
    coef = L @ y
    return coef, np.sqrt(np.diag(cov)), float((w * (y - A @ coef) ** 2).sum()), len(x) - deg - 1, L


def jackknife(fun, samples):
    """Delete-one jackknife of fun(mean of the samples over the first axis)."""
    samples = np.asarray(samples, float)
    n = len(samples)
    tot = samples.sum(0)
    loo = np.array([fun((tot - samples[i]) / (n - 1)) for i in range(n)])
    return fun(tot / n), float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))


def finalize(a, wall=None):
    rows = XC.read_lines(a.lines)
    grid, tail = eta_grid()
    zpath = os.path.join(XC.OUT, f"{NAME}_field_zeros.json")
    zeros = json.load(open(zpath))["b"] if os.path.exists(zpath) else {}
    main_zeros = {}
    try:
        mz = json.load(open(os.path.join(XC.MAIN, "phaseB_zeros.json")))["instances"]["4"]["summary"]
        main_zeros = {row["b"]: row for row in mz}
    except Exception as e:                                               # the file is being rewritten by the main study
        print("phaseB_zeros.json not readable:", e)
    main_runs = {}                                                       # last checkpoint of the main runs (decaying step)
    try:
        for r in json.load(open(os.path.join(XC.MAIN, "phaseB_runs.json")))["runs"]:
            main_runs[(r["method"], r["b"])] = r["checkpoints"][-1]
    except Exception as e:
        print("phaseB_runs.json not readable:", e)
    cells = {}
    for r in rows:
        cells.setdefault((r["b"], r["method"], r["eta"]), []).append(r)
    res = {"cells": [], "fits": [], "half_check": {}}
    macros = {}
    by_fit = {}
    for b in sorted({k[0] for k in cells}, key=lambda v: (v != 8, v)):
        if str(b) not in zeros:
            print(f"b={b}: no zero of the mean field stored, skipped")
            continue
        U = np.array(zeros[str(b)]["U"])
        for method in METHODS:
            etas = sorted(e for (bb, mm, e) in cells if bb == b and mm == method)
            if not etas:
                continue
            per = {}
            for eta in etas:
                rs = sorted(cells[(b, method, eta)], key=lambda r: r["rep"])
                H = np.concatenate([np.array(r["halves"]) for r in rs], axis=1)      # (2, blocks, K, D)
                F = H.mean(0)                                                        # full window, (blocks, K, D)
                M, Mse = XC.mean_se(F)
                sg = (F * U).sum((1, 2))
                s, sse = XC.mean_se(sg)
                dh = ((H[1] - H[0]) * U).sum((1, 2))
                d, dse = XC.mean_se(dh)
                de, dese = XC.mean_se(H[1] - H[0])
                per[eta] = {"F": F, "sg": sg}
                cell = {"b": b, "method": method, "eta": eta, "tasks": len(rs), "blocks": int(F.shape[0]),
                        "chains": int(F.shape[0] * rs[0]["block"]), "N0": rs[0]["N0"], "N": rs[0]["N"],
                        "M": M, "M_se": Mse, "nuc_M": nuc(M), "nuc_M_jk_se": jackknife(nuc, F)[1],
                        "signed_U": float(s), "signed_U_se": float(sse),
                        "half2_minus_half1_signed_U": float(d), "half2_minus_half1_signed_U_se": float(dse),
                        "half_z_signed_U": float(d / dse), "half_z_entries": de / dese,
                        "sd_chain_signed_bound": float(np.sqrt((np.mean([np.array(r["sd_chain"]) ** 2 for r in rs], 0)).sum())),
                        "seconds": float(sum(r["seconds"] for r in rs))}
                res["cells"].append(cell)
            if len(etas) < 3:
                continue
            x = np.array(etas)
            y = np.array([per[e]["sg"].mean() for e in etas])
            s = np.array([XC.mean_se(per[e]["sg"])[1] for e in etas])
            c1, e1, chi1, dof1, L1 = wls(x, y, s, 1)
            fit = {"b": b, "method": method, "etas": etas, "signed_U": y, "signed_U_se": s,
                   "linear": {"a": c1[0], "a_se": e1[0], "c": c1[1], "c_se": e1[1], "chi2": chi1, "dof": dof1}}
            if len(etas) >= 4:
                c2, e2, chi2, dof2, _ = wls(x, y, s, 2)
                fit["quadratic"] = {"a": c2[0], "a_se": e2[0], "c": c2[1], "c_se": e2[1], "d": c2[2], "d_se": e2[2],
                                    "chi2": chi2, "dof": dof2}
            # entrywise linear fits
            Ms = np.array([per[e]["F"].mean(0) for e in etas]); Ss = np.array([XC.mean_se(per[e]["F"])[1] for e in etas])
            Aent = np.zeros((K, D)); Aent_se = np.zeros((K, D)); Cent = np.zeros((K, D)); Cent_se = np.zeros((K, D))
            chi_ent = np.zeros((K, D))
            for i in range(K):
                for j in range(D):
                    cc, ee, ch, _, _ = wls(x, Ms[:, i, j], Ss[:, i, j], 1)
                    Aent[i, j], Cent[i, j], Aent_se[i, j], Cent_se[i, j], chi_ent[i, j] = cc[0], cc[1], ee[0], ee[1], ch
            fit["entries"] = {"a": Aent, "a_se": Aent_se, "c": Cent, "c_se": Cent_se, "chi2": chi_ent, "dof": dof1,
                              "nuc_a": nuc(Aent), "nuc_c": nuc(Cent), "fro_c": float(np.linalg.norm(Cent))}
            # block pseudo-values of the fit with common scalar weights (for the jackknife of nonlinear functionals)
            nbm = min(per[e]["F"].shape[0] for e in etas)
            wsc = np.sqrt(np.array([(XC.mean_se(per[e]["F"])[1] ** 2).sum() for e in etas]))
            _, _, _, _, Lc = wls(x, np.zeros(len(x)), wsc, 1)
            Fst = np.array([per[e]["F"][:nbm] for e in etas])                         # (etas, blocks, K, D)
            pa = np.einsum('e,ebkd->bkd', Lc[0], Fst); pc = np.einsum('e,ebkd->bkd', Lc[1], Fst)
            pv = np.concatenate([pa.reshape(nbm, -1), pc.reshape(nbm, -1)], axis=1)   # (blocks, 12): intercept, slope
            kd = K * D
            f_tail = lambda v: nuc(v[:kd] + tail * v[kd:])                            # noqa: E731
            fit["common_weights"] = {
                "blocks": int(nbm),
                "a": pa.mean(0), "c": pc.mean(0),
                "nuc_a": jackknife(lambda v: nuc(v[:kd]), pv), "nuc_c": jackknife(lambda v: nuc(v[kd:]), pv),
                "fro_c": jackknife(lambda v: float(np.linalg.norm(v[kd:])), pv),
                "nuc_fit_at_tail": jackknife(f_tail, pv),
                "signed_U_c": XC.mean_se((pc * U).sum((1, 2))), "signed_U_a": XC.mean_se((pa * U).sum((1, 2)))}
            by_fit[(b, method)] = {"pc": pc, "pa": pa, "U": U}
            # comparison with the zero of the mean field
            zk = zeros[str(b)][FIELD[method]]
            Gz = np.array(zk["G_reps"])
            zs, zse = XC.mean_se((Gz * U).sum((1, 2)))
            lin = fit["linear"]
            comb = float(np.sqrt(lin["a_se"] ** 2 + zse ** 2))
            dvec = (pa.mean(0) - Gz.mean(0)).reshape(-1)
            cov = np.cov(pa.reshape(nbm, -1).T) / nbm + np.cov(Gz.reshape(len(Gz), -1).T) / len(Gz)
            fit["zero"] = {"field": FIELD[method], "reps": int(len(Gz)), "signed_U": float(zs), "signed_U_se": float(zse),
                           "G_mean": Gz.mean(0), "G_se": XC.mean_se(Gz)[1], "nuc_of_mean": zk["nuc_of_mean"],
                           "a_minus_zero": float(lin["a"] - zs), "combined_se": comb, "z": float((lin["a"] - zs) / comb),
                           "T2_entries": float(dvec @ np.linalg.solve(cov, dvec)), "T2_dof": kd}
            if b in main_zeros:
                fit["zero"]["phaseB_zeros_json"] = {k: main_zeros[b][FIELD[method]][k] for k in
                                                    ("gnorm_of_mean_root", "gnorm_of_mean_root_jk_se", "gnorm_mean", "gnorm_se")}
            fit["offset_at_tail"] = {"eta_tail": tail, "signed_U": float(lin["c"] * tail), "signed_U_se": float(lin["c_se"] * tail),
                                     "ratio_to_zero_signed_U": float(lin["c"] * tail / zs) if zs != 0 else None,
                                     "nuc_offset": [v * tail for v in fit["common_weights"]["nuc_c"]]}
            lt = L1[0] + tail * L1[1]                                    # the linear fit read at the tail step
            fit["fit_at_tail"] = {"signed_U": float(lt @ y), "signed_U_se": float(np.sqrt((lt ** 2 * s ** 2).sum())),
                                  "nuc": fit["common_weights"]["nuc_fit_at_tail"]}
            cp = main_runs.get((method, b))
            if cp is not None:
                try:
                    Gr = np.array(cp["pooled_mean_minus_W_ls"]) @ SIG
                    fit["main_run_last_checkpoint"] = {"T": B_T, "chains": cp["chains"], "bias_nuc": cp["bias"],
                                                       "bias_nuc_se": cp["bias_se"], "G": Gr, "signed_U": float((Gr * U).sum())}
                except Exception as e:
                    print("main run not usable:", e)
            # derived: slope times sqrt(b) (the offset is predicted O(eta / sqrt(b))); offset over the zero (delta method,
            # the chains and the replications of the zero are independent); fit at the tail step against the main run
            fit["c_sqrt_b"] = [float(lin["c"] * np.sqrt(b)), float(lin["c_se"] * np.sqrt(b))]
            fr = lin["c"] * tail / zs
            fit["offset_at_tail"]["ratio_to_zero_signed_U_se_delta"] = float(abs(fr) * np.sqrt((lin["c_se"] / lin["c"]) ** 2 + (zse / zs) ** 2))
            if "main_run_last_checkpoint" in fit:
                mr_ = fit["main_run_last_checkpoint"]; nf = fit["fit_at_tail"]["nuc"]
                mr_["z_fit_at_tail_minus_run_nuc"] = float((nf[0] - mr_["bias_nuc"]) / np.sqrt(nf[1] ** 2 + mr_["bias_nuc_se"] ** 2))
            res["fits"].append(fit)
            q = fit.get("quadratic")
            print(f"b={b:2d} {method:8s}: a = {lin['a']:+.3e} +- {lin['a_se']:.1e}   zero = {zs:+.3e} +- {zse:.1e} (z = {fit['zero']['z']:+.1f}, "
                  f"T2 = {fit['zero']['T2_entries']:.1f}/6)   c = {lin['c']:+.4f} +- {lin['c_se']:.4f}   chi2 = {chi1:.1f}/{dof1}"
                  + (f"   quad: a = {q['a']:+.3e} +- {q['a_se']:.1e}, d = {q['d']:+.2f} +- {q['d_se']:.2f}" if q else "")
                  + f"   c eta_tail = {lin['c'] * tail:+.2e} +- {lin['c_se'] * tail:.1e}")
    # ratio of the slopes of R1 and R2 (blocks paired by index: the chains are independent)
    res["slope_ratio"] = {}
    for b in sorted({k[0] for k in by_fit}):
        if (b, "R1") in by_fit and (b, "R2") in by_fit:
            p1, p2, U = by_fit[(b, "R1")]["pc"], by_fit[(b, "R2")]["pc"], by_fit[(b, "R1")]["U"]
            n = min(len(p1), len(p2))
            r, rse = XC.ratio_jackknife((p1[:n] * U).sum((1, 2)), (p2[:n] * U).sum((1, 2)))
            both = np.concatenate([p1[:n].reshape(n, -1), p2[:n].reshape(n, -1)], axis=1)
            kd = K * D
            rf = jackknife(lambda v: float(np.linalg.norm(v[:kd]) / np.linalg.norm(v[kd:])), both)
            res["slope_ratio"][str(b)] = {"along_U": r, "along_U_jk_se": rse, "frobenius": rf[0], "frobenius_jk_se": rf[1],
                                          "blocks": int(n), "prediction_dimension_one": 8.8 / 6.0}
            print(f"b={b:2d}: c(R1)/c(R2) along U = {r:.2f} +- {rse:.2f}; Frobenius norms {rf[0]:.2f} +- {rf[1]:.2f} (dimension one: 1.47)")
    if res["slope_ratio"]:
        rr = np.array([v["along_U"] for v in res["slope_ratio"].values()]); ss = np.array([v["along_U_jk_se"] for v in res["slope_ratio"].values()])
        ww = 1.0 / ss ** 2
        res["slope_ratio_pooled"] = {"along_U": float((ww * rr).sum() / ww.sum()), "se": float(1.0 / np.sqrt(ww.sum())),
                                     "batches": list(res["slope_ratio"].keys()), "chi2": float((ww * (rr - (ww * rr).sum() / ww.sum()) ** 2).sum()),
                                     "note": "inverse-variance mean of the jackknife ratios over the batch sizes (independent chains)"}
        print("pooled ratio", res["slope_ratio_pooled"])
    # stationarity check: second half minus first half of the averaging window
    zs_all = np.array([c["half_z_signed_U"] for c in res["cells"]])
    ze_all = np.array([np.array(c["half_z_entries"]).reshape(-1) for c in res["cells"]])
    if len(zs_all):
        res["half_check"] = {"cells": int(len(zs_all)), "max_abs_z_signed_U": float(np.abs(zs_all).max()),
                             "sum_z2_signed_U": float((zs_all ** 2).sum()), "max_abs_z_entries": float(np.abs(ze_all).max()),
                             "sum_z2_entries": float((ze_all ** 2).sum()), "n_entries": int(ze_all.size)}
        print(f"half windows: {len(zs_all)} cells, max |z| of the signed component {np.abs(zs_all).max():.2f}, sum z^2 = "
              f"{(zs_all ** 2).sum():.1f}; entries: max |z| {np.abs(ze_all).max():.2f}, sum z^2 = {(ze_all ** 2).sum():.1f} / {ze_all.size}")
    jobs = a.note
    if wall is None:                                                     # --finalize: keep the wall time of the run
        try:
            old = json.load(open(os.path.join(XC.OUT, f"{a.tag}.json")))["meta"]["design"]
            wall = old.get("wall_seconds"); jobs = jobs or old.get("jobs", "")
        except Exception:
            pass
    design = dict(instance="phaseB_dynamics.set_instance(4): ls_problem(n=2000, seed=4)", start="W_LS", constant_step=True,
                  eta_grid=grid, base_grid=list(BASE_GRID), tail_mean_step_main_runs=tail, main_T=B_T,
                  chains_per_task=a.C, block=BLOCK, N=a.N, S0_at_b8=a.S0, burn_in="N0 = S0 sqrt(8/b) / eta",
                  reps_planned=a.reps, seed="SeedSequence([20261210, 7, b, method id, round(1e6 eta), rep])",
                  method_ids=MID, tasks_done=len(rows), tasks_planned=len(plan(a)),
                  core_seconds=float(sum(r["seconds"] for r in rows)), wall_seconds=wall, jobs=jobs,
                  direction_U="Frobenius-unit direction of the mean over replications of the zero of Muon(b)'s mean field "
                              "(eta_field_zeros.json, from the shards of phase B's zeros)")
    out = {"meta": XC.meta(**design), "eta_tail": tail, **res}
    print("written", XC.dump(f"{a.tag}.json", out))
    # macros
    src = f"results/bias_law/two_batch/extra/{a.tag}.json"
    fits = {(f["b"], f["method"]): f for f in res["fits"]}
    macros["XetaTailStep"] = (XC.sci(tail, 2), f"{src}: eta_tail (mean of length(t) over (T/2, T], T = {B_T})")
    names = {"R1": "Rone", "R2": "Rtwo", "muon_b": "Muon", "muon_2b": "MuonTwob", "naive": "Naive"}
    bn = {8: "", 2: "Btwo", 32: "Bthirtytwo"}
    for (b, method), f in fits.items():
        t = names[method] + bn[b]
        key = f"fits[b={b}, method={method}]"
        lin, z, off = f["linear"], f["zero"], f["offset_at_tail"]
        macros[f"XetaIntercept{t}"] = (fmt(lin["a"], lin["a_se"]), f"{src}: {key}.linear.a, a_se")
        macros[f"XetaSlope{t}"] = (XC.pm(lin["c"], lin["c_se"]), f"{src}: {key}.linear.c, c_se")
        macros[f"XetaOffset{t}"] = (fmt(off["signed_U"], off["signed_U_se"]), f"{src}: {key}.offset_at_tail.signed_U, signed_U_se")
        macros[f"XetaChi{t}"] = (f"{lin['chi2']:.1f}", f"{src}: {key}.linear.chi2 ({lin['dof']} degrees of freedom)")
        macros[f"XetaZ{t}"] = (f"{z['z']:+.1f}", f"{src}: {key}.zero.z (intercept minus zero of the mean field, combined standard errors)")
        cw = f["common_weights"]
        macros[f"XetaNucIntercept{t}"] = (fmt(*cw["nuc_a"]), f"{src}: {key}.common_weights.nuc_a (nuclear norm of the intercept matrix, jackknife)")
        macros[f"XetaNucTail{t}"] = (fmt(*cw["nuc_fit_at_tail"]), f"{src}: {key}.common_weights.nuc_fit_at_tail (nuclear norm of the fit at the tail step)")
        macros[f"XetaNucSlope{t}"] = (XC.pm(*cw["nuc_c"]), f"{src}: {key}.common_weights.nuc_c (nuclear norm of the slope matrix, jackknife)")
        if "phaseB_zeros_json" in z:
            pz = z["phaseB_zeros_json"]
            macros[f"XetaNucZero{t}"] = (fmt(pz["gnorm_of_mean_root"], pz["gnorm_of_mean_root_jk_se"]),
                                         f"results/bias_law/two_batch/phaseB_zeros.json: instances.4.summary[b={b}].{z['field']}.gnorm_of_mean_root, _jk_se")
        if "main_run_last_checkpoint" in f:
            mr = f["main_run_last_checkpoint"]
            macros[f"XetaRunBias{t}"] = (fmt(mr["bias_nuc"], mr["bias_nuc_se"]),
                                         f"results/bias_law/two_batch/phaseB_runs.json: runs[{method}, b={b}].checkpoints[-1].bias, bias_se")
        macros[f"XetaSlopeSqrtb{t}"] = (XC.pm(*f["c_sqrt_b"]), f"{src}: {key}.c_sqrt_b (slope times sqrt(b))")
        if method in ("R1", "R2") and abs(z["signed_U"]) > 5.0 * z["signed_U_se"]:     # only where the zero is resolved
            macros[f"XetaOffsetFrac{t}"] = (XC.pm(off["ratio_to_zero_signed_U"], off["ratio_to_zero_signed_U_se_delta"]),
                                            f"{src}: {key}.offset_at_tail.ratio_to_zero_signed_U, _se_delta (offset over zero, delta method)")
        if method in ("muon_b", "muon_2b", "naive", "R2"):
            zn = {"muon_b": "Muon", "muon_2b": "MuonTwob", "naive": "Naive", "R2": "Corrected"}[method] + bn[b]
            macros[f"XetaZero{zn}"] = (fmt(z["signed_U"], z["signed_U_se"]), f"{src}: {key}.zero.signed_U, signed_U_se")
    for b, r in res["slope_ratio"].items():
        macros[f"XetaSlopeRatio{bn[int(b)]}"] = (XC.pm(r["along_U"], r["along_U_jk_se"]), f"{src}: slope_ratio[{b}].along_U, along_U_jk_se")
    if res.get("slope_ratio_pooled"):
        macros["XetaSlopeRatioPooled"] = (XC.pm(res["slope_ratio_pooled"]["along_U"], res["slope_ratio_pooled"]["se"]),
                                          f"{src}: slope_ratio_pooled.along_U, se (inverse-variance mean over b = 2, 8, 32)")
    print("written", XC.write_macros(a.tag, macros))


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--check", action="store_true", help="tiny checks of the kernel and unit cost")
    ap.add_argument("--C", type=int, default=512)
    ap.add_argument("--N", type=int, default=32000)
    ap.add_argument("--S0", type=float, default=16.0)
    ap.add_argument("--reps", default="8:8,2:4,32:4")
    ap.add_argument("--tag", default=NAME)
    ap.add_argument("--note", default="", help="free text stored in the meta block (jobs, wall times)")
    ap.add_argument("--max_seconds", type=float, default=1500.0, help="no new result is waited for after this wall time")
    a = ap.parse_args()
    a.lines = f"{a.tag}_tasks.jsonl"
    if a.prep:
        return prep()
    if a.check:
        for method in METHODS:
            for b in (2, 8):
                ss = np.random.SeedSequence([SEED, 7, b, MID[method], 5000, 99])
                r = chain_task((b, method, 0.005, 99, 32, 30, 20))
                Wref = reference_step(method, b, 0.005, 32, 50, ss)
                # the task averages the iterates; rerun the kernel to the last iterate for the comparison
                rng = np.random.default_rng(ss); W = np.broadcast_to(W_LS, (32, K, D)).copy()
                for _ in range(50):
                    m = b if method == "muon_b" else 2 * b
                    B = rng.integers(0, NS, (32, m)); XB = X[B]
                    R = XB @ W.transpose(0, 2, 1) - Y[B]
                    G1 = R[:, :b].transpose(0, 2, 1) @ XB[:, :b] / b
                    G2 = None if method == "muon_b" else R[:, b:].transpose(0, 2, 1) @ XB[:, b:] / b
                    W = W - 0.005 * direction(method, G1, G2, b)
                print(f"{method:8s} b={b}: max |fast kernel - einsum kernel of phase B| after 50 steps = {np.abs(W - Wref).max():.2e}; "
                      f"halves shape {np.array(r['halves']).shape}")
        for b in (8, 2, 32):
            for method in ("R2", "muon_b"):
                r = chain_task((b, method, 0.005, 98, a.C, 0, 400))
                print(f"cost b={b} {method} C={a.C}: {r['seconds'] / 400 / a.C * 1e6:.2f} us per chain-step", flush=True)
        return
    if a.finalize:
        return finalize(a)
    t0 = time.time()
    tasks = plan(a)
    done = {(r["b"], r["method"], r["eta"], r["rep"]) for r in XC.read_lines(a.lines)}
    todo = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in done]
    grid, tail = eta_grid()
    print(f"eta grid {grid}, tail mean step of the main runs {tail:.6f}; {len(todo)} tasks to run ({len(done)} already done), "
          f"{a.workers} workers, C = {a.C}, N = {a.N}", flush=True)
    pool = Pool(a.workers)
    try:
        it = pool.imap_unordered(chain_task, todo, chunksize=1)
        for i in range(len(todo)):
            left = a.max_seconds - (time.time() - t0)
            if left <= 0:
                print("time limit of the script reached: finalizing with the finished tasks", flush=True)
                break
            try:
                r = it.next(timeout=left)
            except Exception as e:                                       # multiprocessing.TimeoutError
                print(f"stopped waiting ({type(e).__name__}): finalizing with the finished tasks", flush=True)
                break
            XC.append_line(a.lines, r)
            G = np.array(r["halves"]).mean((0, 1))
            print(f"[{i + 1}/{len(todo)}] b={r['b']:2d} {r['method']:8s} eta={r['eta']:.5f} rep={r['rep']}: |M|_* = {nuc(G):.3e} "
                  f"({r['seconds']:.0f} s; wall {time.time() - t0:.0f} s)", flush=True)
    finally:
        pool.terminate()
    finalize(a, wall=time.time() - t0)


if __name__ == "__main__":
    main()
