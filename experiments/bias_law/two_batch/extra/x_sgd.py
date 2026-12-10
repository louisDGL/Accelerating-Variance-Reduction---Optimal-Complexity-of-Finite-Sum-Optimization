"""Complementary run "sgd" of the two-batch study (10 December 2026): the table-free unbiased reference.

Question of the jury: "why not plain averaged minibatch SGD, which is unbiased and needs no table?"

Part 1 (finite sum of phase B, ls_problem(n=2000, seed=4), W in R^{2x3}). Method "sgd": W <- W - gamma_t G1, G1 the
gradient of a with-replacement batch of b samples (computed as in the no-table branch of phaseB_dynamics.run_task),
gamma_t = c (1 + t/200)^(-3/4) / max_i |x_i|^2, c in {1/4, 1/16}, b in {1, 8, 64}; T = 240000, checkpoints T/8, T/4,
T/2, T, tail average over (t/2, t], 128 chains (2 tasks of 64), W_0 = 0: the sizes of tb_slurm.plan_Bruns. Metrics:
tb_merge.chain_stats (imported), plus
  * the noise floor of the pooled bias: expected nuclear norm of Z Sigma, Z centred Gaussian with the measured
    chain-to-chain covariance of the tail average divided by the number of chains (simulation);
  * the exact deterministic transient: for sgd E[W_t] - W_LS = (W_0 - W_LS) prod_s (I - gamma_s Sigma) exactly (the
    stochastic gradient is linear in W and unbiased), so the expected tail average is known in closed form;
  * Hotelling's T^2 test of "mean over chains of the tail average = W_LS + transient" (6 coordinates).
Validation: (a) "replay": muon_b at b = 8 with the random streams of the two main tasks (seeds 20261210, 20261211, 128
chains each) run through THIS loop must give the numbers of phaseB_runs.json; (b) "independent": muon_b at b = 8, 128
chains with this script's own seeds, each metric within 3 s.e. of the main value.

Part 2 (cooldown instance of phase C, "ls-cond" 8x40). Method "sgd": W <- W - (lr0 q^(passes) / R^2) G, G the gradient
(ridge included) of a with-replacement batch of b, R^2 = prob.R2 (the lab's per-sample smoothness constant,
max_i |x_i|^2 + lam, as the Euclidean SAGA of the main phase), grid q in C_QS, lr0 in half-decades 0.01..10 (extension
0.003, 30, 100 used only if the cell selected on the base grid is on an lr0 edge), b in C_BATCHES, C_PASSES passes,
selection on C_SELECT and report on C_EVAL with the rule of tb_merge.merge_cool; then 32 fresh seeds (100..131) at the
selected cell, for a mean with a standard error. Validation: muon_b through THIS loop with the main's random stream at
the main's selected cell must reproduce the "final" values stored in phaseC_cooldown.json.

Usage (from the study directory): python3 extra/x_sgd.py --workers 10        (the Slurm job)
                                  python3 extra/x_sgd.py --finalize           (aggregation of the existing lines only)
Output: results/bias_law/two_batch/extra/sgd_tasks.jsonl, sgd.json, sgd_macros.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_common as XC  # noqa: E402

import phaseB_dynamics as PB  # noqa: E402
import tb_slurm as TS  # noqa: E402
import tb_merge as TM  # noqa: E402
from tb_lib import length, direction  # noqa: E402

BASE = 20261210
LINES = "sgd_tasks.jsonl"
TAG = ""                                       # "--tag _test": tiny tests write sgd_test*.json
CVALS = (0.25, 0.0625)
B1_BATCHES = (8, 1, 64)                        # priority order
MIDX = {"sgd": 0, "muon_b": 1}
LR0_BASE = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
LR0_EXT = (0.003, 30.0, 100.0)
FRESH = tuple(range(100, 132))
PB.set_instance(4)
XMAX = float(np.max(np.sum(PB.X * PB.X, axis=1)))


# ----------------------------------------------------------------------------------------------------------------------
# Part 1: runs on the finite sum
# ----------------------------------------------------------------------------------------------------------------------
def b_task(task):
    """One block of chains. task = ("B", method, b, ci, j, C, T, stream); stream "own": this script's seeds;
    stream "main": the random stream of the main task of seed BASE + j (replay of phaseB_dynamics.run_task)."""
    _, method, b, ci, j, C, T, stream = task
    X, Y, N, K, D = PB.X, PB.Y, PB.N, PB.K, PB.D
    if stream == "main":
        rng = np.random.default_rng(np.random.SeedSequence([TS.SEED + j, 2, PB.MID[method], b]))
    else:
        rng = np.random.default_rng(np.random.SeedSequence([BASE, 1, MIDX[method], b, ci, j]))
    c = CVALS[ci] if method == "sgd" else None
    cps = [T // 8, T // 4, T // 2, T]
    halves = {x // 2 for x in cps}
    W = np.zeros((C, K, D)); acc = np.zeros((C, K, D)); saved = {}; tail = {}; last = {}
    t0 = time.time()
    for t in range(1, T + 1):
        m = b if method in ("sgd", "muon_b") else 2 * b
        B = rng.integers(0, N, (C, m))
        XB = X[B]
        R = np.einsum('ckd,cmd->cmk', W, XB) - Y[B]
        G1 = np.einsum('cmk,cmd->ckd', R[:, :b], XB[:, :b]) / b
        if method == "sgd":
            W = W - (length(t, eta0=c) / XMAX) * G1
        else:
            G2 = None if method == "muon_b" else np.einsum('cmk,cmd->ckd', R[:, b:], XB[:, b:]) / b
            W = W - length(t) * direction(method, G1, G2, b)
        acc += W
        if t in halves:
            saved[t] = acc.copy()
        if t in cps:
            tail[t] = (acc - saved[t // 2]) / (t - t // 2)
            last[t] = W.copy()
    return {"part": "B", "method": method, "b": b, "ci": ci, "c": c, "j": j, "chains": C, "T": T, "stream": stream,
            "checkpoints": cps, "seconds": time.time() - t0,
            "tail": np.stack([tail[x] for x in cps]), "last": np.stack([last[x] for x in cps])}


def transient(c, T, cps):
    """Exact E[W_t] - W_LS of sgd started at 0: (W_0 - W_LS) prod_{s<=t} (I - gamma_s Sigma); tail averages over
    (t/2, t] and values at the checkpoints."""
    lam, V = np.linalg.eigh(PB.SIG)
    t = np.arange(1, T + 1)
    gam = length(t, eta0=c) / XMAX
    P = np.cumprod(1.0 - gam[:, None] * lam[None, :], axis=0)                 # (T, 3)
    D0 = (0.0 - PB.W_LS) @ V
    out = []
    for x in cps:
        pt = P[x // 2:x].mean(0)                                             # iterates t = x/2 + 1 .. x
        out.append({"tail": (D0 * pt) @ V.T, "last": (D0 * P[x - 1]) @ V.T})
    return out, {"sigma_eigs": lam.tolist(), "sum_gamma_T": float(gam.sum()),
                 "max_gamma_lambda": float(gam[0] * lam[-1])}


def floor_and_test(tail, shift, key):
    """Gaussian noise floor of the pooled bias and Hotelling test of E[tail] = W_LS + shift."""
    from scipy import stats
    C = tail.shape[0]
    V = tail.reshape(C, -1)
    S = np.cov(V, rowvar=False)
    rs = np.random.default_rng(np.random.SeedSequence([BASE, 9] + list(key)))
    w, U = np.linalg.eigh(S / C)
    Z = (rs.standard_normal((20000, V.shape[1])) * np.sqrt(np.maximum(w, 0.0))) @ U.T
    nz = np.linalg.svd(Z.reshape(-1, PB.K, PB.D) @ PB.SIG, compute_uv=False).sum(-1)
    d = V.mean(0) - (PB.W_LS + shift).reshape(-1)
    p = V.shape[1]
    T2 = float(C * d @ np.linalg.solve(S, d))
    F = (C - p) / (p * (C - 1.0)) * T2
    resid = TM.nuc(d.reshape(PB.K, PB.D) @ PB.SIG)
    return {"gauss_floor_mean": float(nz.mean()), "gauss_floor_sd": float(nz.std()),
            "gauss_floor_q50": float(np.quantile(nz, 0.5)), "gauss_floor_q95": float(np.quantile(nz, 0.95)),
            "gauss_floor_q99": float(np.quantile(nz, 0.99)),
            "bias_minus_transient": resid, "frac_floor_draws_above_bias_minus_transient": float((nz >= resid).mean()),
            "hotelling_T2": T2, "hotelling_F": float(F), "hotelling_p": float(stats.f.sf(F, p, C - p))}


def stats_config(rows, method, b, ci, stream):
    rb = sorted([r for r in rows if r["part"] == "B" and (r["method"], r["b"], r["ci"], r["stream"]) == (method, b, ci, stream)],
                key=lambda r: r["j"])
    seen = set(); rb = [r for r in rb if not (r["j"] in seen or seen.add(r["j"]))]        # a resubmission repeats tasks
    if not rb:
        return None
    tail = np.concatenate([np.asarray(r["tail"]) for r in rb], axis=1)
    last = np.concatenate([np.asarray(r["last"]) for r in rb], axis=1)
    cps = rb[0]["checkpoints"]; T = rb[0]["T"]
    rec = {"method": method, "b": b, "c": rb[0]["c"], "stream": stream, "tasks": len(rb), "chains": int(tail.shape[1]),
           "T": T, "seconds": float(sum(r["seconds"] for r in rb)), "checkpoints": []}
    tr, trinfo = (transient(rb[0]["c"], T, cps) if method == "sgd" else (None, None))
    if trinfo:
        rec["transient_info"] = trinfo
    rs = np.random.default_rng(np.random.SeedSequence([BASE, 8, MIDX[method], b, ci]))
    for k, x in enumerate(cps):
        st = TM.chain_stats(tail[k], last[k], PB.W_LS, PB.SIG)
        dl = np.linalg.norm(last[k] - PB.W_LS, axis=(1, 2))
        C = len(dl)
        st["last_dist_median_se_boot"] = float(np.std(np.median(dl[rs.integers(0, C, (2000, C))], axis=1), ddof=1))
        st["checkpoint"] = x
        if method == "sgd":
            st["transient_bias"] = TM.nuc(tr[k]["tail"] @ PB.SIG)
            st["transient_tail_dist"] = float(np.linalg.norm(tr[k]["tail"]))
            st["transient_last_dist"] = float(np.linalg.norm(tr[k]["last"]))
            st.update(floor_and_test(tail[k], tr[k]["tail"], (MIDX[method], b, ci, k)))
            h0 = floor_and_test(tail[k], 0.0 * tr[k]["tail"], (MIDX[method], b, ci, k))
            st["hotelling_p_no_transient"] = h0["hotelling_p"]
        rec["checkpoints"].append(st)
    return rec


# ----------------------------------------------------------------------------------------------------------------------
# Part 2: cooldown instance
# ----------------------------------------------------------------------------------------------------------------------
_PROB = None


def c_setup():
    global _PROB
    if _PROB is None:
        import phaseC_cooldown as PC
        prob = PC.C.problem(PC.SPEC)
        _PROB = (PC, prob, prob.X, prob._targets(None), prob.W_star, float(prob.lam), int(prob.n), float(prob.R2))
    return _PROB


def c_run(method, b, q, lr0, seed, passes):
    """One run. "sgd": plain minibatch SGD, own stream (the same batches for every cell at a given (b, seed), as in
    the main phase). "muon_b": the loop of phaseC_cooldown.run with the main's stream (replay, validation)."""
    PC, prob, X, Yt, Ws, lam, n, R2 = c_setup()
    W = np.zeros((prob.K, prob.d))
    D0 = float(np.sum((W - Ws) ** 2))
    if method == "muon_b":
        rng = np.random.default_rng(np.random.SeedSequence([seed, PC.MID["muon_b"], b]))
    else:
        rng = np.random.default_rng(np.random.SeedSequence([BASE, 2, b, seed]))
    steps = int(round(passes * n / b))
    trace = []
    with np.errstate(all="ignore"):
        for t in range(steps):
            idx = rng.integers(0, n, b)
            Xb = X[idx]
            G = (Xb @ W.T - Yt[idx]).T @ Xb / len(idx) + lam * W
            if method == "sgd":
                W = W - (lr0 * q ** (t * b / n) / R2) * G
            else:
                W = W - lr0 * q ** (t * b / n) * PC.polar(G)
            if ((t + 1) * b) // n > (t * b) // n or t == steps - 1:
                trace.append(float(np.sum((W - Ws) ** 2)) / D0)
                if not np.isfinite(trace[-1]) or trace[-1] > 1e12:
                    break
        tr = np.array(trace)
        fin = float(tr[-1]); mn = float(np.nanmin(tr)) if np.isfinite(tr).any() else float("nan")
    return (fin if np.isfinite(fin) else None), (mn if np.isfinite(mn) else None)


def c_task(task):
    """One cell: task = ("C", kind, method, b, q, lr0, seeds, passes); kind in grid / ext / fresh / replay."""
    _, kind, method, b, q, lr0, seeds, passes = task
    t0 = time.time()
    res = [c_run(method, b, q, lr0, s, passes) for s in seeds]
    return {"part": "C", "kind": kind, "method": method, "b": b, "q": q, "lr0": lr0, "seeds": list(seeds),
            "passes": passes, "final": [r[0] for r in res], "min": [r[1] for r in res], "seconds": time.time() - t0}


def run_any(task):
    return b_task(task) if task[0] == "B" else c_task(task)


def _fin(v):
    return np.array([np.inf if (x is None or not np.isfinite(x)) else x for x in v], dtype=float)


def cells_of(rows, b, kinds):
    """Cells of the grid for a batch size, with the statistics of tb_merge.merge_cool."""
    cells = []; seen = set()
    for r in rows:
        if r["part"] != "C" or r["method"] != "sgd" or r["b"] != b or r["kind"] not in kinds or (r["q"], r["lr0"]) in seen:
            continue
        seen.add((r["q"], r["lr0"]))
        f = dict(zip(r["seeds"], _fin(r["final"])))
        vs = np.array([f[s] for s in TS.C_SELECT if s in f]); v = np.array([f[s] for s in TS.C_EVAL if s in f])
        if len(vs) == 0 or len(v) == 0:
            continue
        cells.append({"q": r["q"], "lr0": r["lr0"], "median": float(np.median(v)), "min": float(v.min()),
                      "max": float(v.max()), "seeds": int(len(v)), "select_median": float(np.median(vs)),
                      "select_seeds": int(len(vs)), "kind": r["kind"]})
    return sorted(cells, key=lambda c: (c["q"], c["lr0"]))


def select(cells):
    """The rule of tb_merge.merge_cool: smallest median of the final value over the selection seeds."""
    if not cells:
        return None
    best = min(cells, key=lambda c: c["select_median"])
    qs = sorted({c["q"] for c in cells}); ls = sorted({c["lr0"] for c in cells})
    return dict(best, on_edge_q=bool(len(qs) > 1 and best["q"] in (qs[0], qs[-1])),
                on_edge_lr0=bool(best["lr0"] in (ls[0], ls[-1])))


def selected_cell(rows, b):
    """Pre-registered rule: selection on the base grid; if that cell is on an lr0 edge, on base + extension."""
    base = select(cells_of(rows, b, ("grid",)))
    if base is None:
        return None, None, None
    ext = select(cells_of(rows, b, ("grid", "ext")))
    use = ext if (base["on_edge_lr0"] and ext is not None) else base
    return use, base, ext


# ----------------------------------------------------------------------------------------------------------------------
def main_reference():
    """Values of the main runs read in phaseB_runs.json (last checkpoint) and phaseC_cooldown.json."""
    out = {"B": {}, "C": {}}
    pB = os.path.join(XC.MAIN, "phaseB_runs.json")
    if os.path.exists(pB):
        d = json.load(open(pB))
        out["B_checkpoints"] = d["checkpoints"]; out["B_T"] = d["T"]
        keys = ("chains", "bias", "bias_se", "bias_noise_floor", "tail_dist_mean", "tail_dist_se", "last_dist_median",
                "last_dist_mean", "last_dist_se", "tail_gnorm_mean", "tail_gnorm_se", "pooled_dist", "tail_rms")
        for r in d["runs"]:
            if r["method"] in ("muon_b", "muon_2b", "R1", "R2", "saga_euclid"):
                out["B"][f"{r['method']}__b{r['b']}"] = [{k: e[k] for k in keys} for e in r["checkpoints"]]
    pC = os.path.join(XC.MAIN, "phaseC_cooldown.json")
    if os.path.exists(pC):
        d = json.load(open(pC))
        for e in d["summary"]:
            out["C"][f"{e['method']}__b{e['b']}"] = e["best"]
        out["C_runs_muon_b"] = [r for r in d["runs"] if r[0] == "muon_b"]
        out["C_R2"] = d["R2"]
    return out


def finalize(t_wall=None, argv=None):
    rows = XC.read_lines(LINES)
    ref = main_reference()
    # ---- Part 1
    part1 = {"instance": "ls_problem(n=2000, seed=4)", "xmax": XMAX, "step": "gamma_t = c (1 + t/200)^(-3/4) / xmax",
             "rows": [], "validation": {}}
    for b in sorted(B1_BATCHES):
        for ci in range(len(CVALS)):
            rec = stats_config(rows, "sgd", b, ci, "own")
            if rec:
                part1["rows"].append(rec)
    val = {}
    rep = stats_config(rows, "muon_b", 8, 0, "main")
    mref = ref["B"].get("muon_b__b8")
    cmp_keys = ("bias", "tail_dist_mean", "last_dist_mean", "last_dist_median", "bias_noise_floor", "tail_gnorm_mean")
    if rep and mref:
        ok = rep["chains"] == mref[-1]["chains"]
        diffs = {k: max(abs(rep["checkpoints"][j][k] - mref[j][k]) / abs(mref[j][k]) for j in range(len(mref)))
                 for k in cmp_keys + ("bias_se", "tail_dist_se", "last_dist_se")}
        val["replay"] = {"what": "muon_b, b = 8, streams of the main tasks (seeds 20261210, 20261211) through this loop",
                         "chains": rep["chains"], "main_chains": mref[-1]["chains"], "complete": bool(ok),
                         "max_relative_difference_per_metric_over_checkpoints": diffs,
                         "max_relative_difference": float(max(diffs.values())),
                         "last_checkpoint": {k: [rep["checkpoints"][-1][k], mref[-1][k]] for k in cmp_keys}}
    ind = stats_config(rows, "muon_b", 8, 0, "own")
    if ind and mref:
        e, m = ind["checkpoints"][-1], mref[-1]
        z = {"bias": (e["bias"] - m["bias"]) / np.hypot(e["bias_se"], m["bias_se"]),
             "tail_dist_mean": (e["tail_dist_mean"] - m["tail_dist_mean"]) / np.hypot(e["tail_dist_se"], m["tail_dist_se"]),
             "last_dist_mean": (e["last_dist_mean"] - m["last_dist_mean"]) / np.hypot(e["last_dist_se"], m["last_dist_se"]),
             "tail_gnorm_mean": (e["tail_gnorm_mean"] - m["tail_gnorm_mean"]) / np.hypot(e["tail_gnorm_se"], m["tail_gnorm_se"])}
        val["independent"] = {"what": "muon_b, b = 8, own seeds, compared with phaseB_runs.json at the last checkpoint",
                              "chains": ind["chains"], "main_chains": m["chains"],
                              "values": {k: [e[k], e[s], m[k], m[s]] for k, s in (("bias", "bias_se"), ("tail_dist_mean", "tail_dist_se"),
                                                                                    ("last_dist_mean", "last_dist_se"), ("tail_gnorm_mean", "tail_gnorm_se"))},
                              "values_columns": ["this run", "s.e.", "main", "s.e."], "z": {k: float(v) for k, v in z.items()},
                              "last_dist_median": [e["last_dist_median"], e["last_dist_median_se_boot"], m["last_dist_median"]],
                              "all_within_3se": bool(all(abs(v) < 3 for v in z.values())), "record": ind}
    part1["validation"] = val
    part1["main_reference_last_checkpoint"] = {k: v[-1] for k, v in ref["B"].items()}
    ratios = []
    for rec in part1["rows"]:
        e = rec["checkpoints"][-1]
        for m in ("muon_b", "muon_2b", "R2"):
            for bb, why in ((rec["b"], "same b"), (rec["b"] // 2, "same gradients per step (2b methods at b/2)")):
                mr = ref["B"].get(f"{m}__b{bb}")
                if not mr or bb < 1 or (m == "muon_b" and bb != rec["b"]):
                    continue
                for k, sk in (("tail_dist_mean", "tail_dist_se"), ("last_dist_mean", "last_dist_se")):
                    r = mr[-1][k] / e[k]
                    ratios.append({"sgd_c": rec["c"], "sgd_b": rec["b"], "method": m, "method_b": bb, "pairing": why,
                                   "metric": k, "ratio_method_over_sgd": float(r),
                                   "se": float(r * np.hypot(mr[-1][sk] / mr[-1][k], e[sk] / e[k]))})
    part1["ratios"] = ratios
    part1["ratios_note"] = "ratio of two independent means, s.e. by the delta method (relative s.e. added in quadrature)"
    part1["main_reference_keys"] = "phaseB_runs.json: runs[method, b].checkpoints[-1].{bias, bias_se, bias_noise_floor, tail_dist_mean, tail_dist_se, last_dist_mean, last_dist_se, last_dist_median}"
    # ---- Part 2
    part2 = {"instance": "ls-cond (phaseC_cooldown.SPEC)", "passes": TS.C_PASSES, "q_grid": list(TS.C_QS),
             "lr0_grid": list(LR0_BASE), "lr0_extension": list(LR0_EXT), "select_seeds": list(TS.C_SELECT),
             "eval_seeds": list(TS.C_EVAL), "fresh_seeds": list(FRESH),
             "step": "lr0 q^(passes) / R2, R2 = prob.R2 = max_i |x_i|^2 + lam", "R2": ref.get("C_R2"),
             "rule": "tb_merge.merge_cool: smallest median over the selection seeds, reported on the evaluation seeds; "
                     "base grid, and base + extension if the base selection is on an lr0 edge",
             "batches": [], "validation": {}}
    for b in TS.C_BATCHES:
        use, base, ext = selected_cell(rows, b)
        if use is None:
            continue
        nb = len(cells_of(rows, b, ("grid",))); ne = len(cells_of(rows, b, ("grid", "ext"))) - nb
        ent = {"b": b, "selected": use, "selected_base_grid": base, "selected_base_plus_extension": ext,
               "cells_base": nb, "cells_base_expected": len(TS.C_QS) * len(LR0_BASE), "cells_extension": ne,
               "grid": cells_of(rows, b, ("grid", "ext")),
               "main": {m: ref["C"].get(f"{m}__b{b}") for m in ("muon_b", "muon_2b", "R1", "R2", "saga_muon", "saga_euclid")}}
        fr = [r for r in rows if r["part"] == "C" and r["kind"] == "fresh" and r["method"] == "sgd" and r["b"] == b
              and (r["q"], r["lr0"]) == (use["q"], use["lr0"])]
        if fr:
            v = _fin(fr[0]["final"])
            m_, s_ = XC.mean_se(v)
            lm, ls = XC.mean_se(np.log10(v))
            ent["fresh"] = {"seeds": len(v), "mean": float(m_), "se": float(s_), "median": float(np.median(v)),
                            "min": float(v.min()), "max": float(v.max()), "log10_mean": float(lm), "log10_se": float(ls)}
        for c in ent["grid"] + [ent["selected"], ent["selected_base_grid"], ent["selected_base_plus_extension"]]:
            for k in ("median", "min", "max", "select_median"):
                if c is not None and c[k] is not None and not np.isfinite(c[k]):
                    c[k] = None
        part2["batches"].append(ent)
    reps = [r for r in rows if r["part"] == "C" and r["kind"] == "replay"]
    if reps and ref.get("C_runs_muon_b"):
        mainv = {(r[1], r[2], r[3], r[4]): r[5] for r in ref["C_runs_muon_b"]}
        worst = 0.0; n = 0
        for r in reps:
            for s, f in zip(r["seeds"], r["final"]):
                mv = mainv.get((r["b"], r["q"], r["lr0"], s))
                if mv is not None and f is not None:
                    worst = max(worst, abs(f - mv) / abs(mv)); n += 1
        part2["validation"] = {"what": "muon_b through this loop with the main's stream, at the main's selected cells, "
                               "against the 'final' values of phaseC_cooldown.json (stored with 6 significant digits)",
                               "runs_compared": n, "max_relative_difference": worst,
                               "cells": [[r["b"], r["q"], r["lr0"]] for r in reps]}
    done = {"B_tasks": sum(1 for r in rows if r["part"] == "B"), "C_cells": sum(1 for r in rows if r["part"] == "C")}
    computed_on = None
    old = os.path.join(XC.OUT, f"sgd{TAG}.json")
    if t_wall is None and os.path.exists(old):                     # --finalize: keep the record of the computation
        om = json.load(open(old))["meta"]
        t_wall = om["design"].get("wall_seconds"); computed_on = om["design"].get("computed_on") or om.get("host")
    secs = float(sum(r["seconds"] for r in rows))
    res = {"meta": XC.meta(name="sgd", part1="sgd c in {1/4, 1/16}, b in {1, 8, 64}, T = 240000, 128 chains (2 tasks of 64), "
                           "seeds SeedSequence([20261210, 1, method, b, c index, task]); muon_b b = 8: replay of the main "
                           "streams (2 x 128 chains) and 128 chains with own seeds",
                           part2="sgd on ls-cond, 9 q x 7 lr0 (+3 lr0 in extension) x 3 b x 20 seeds, 300 passes, streams "
                           "SeedSequence([20261210, 2, b, seed]) (common to the cells); 32 fresh seeds at the selected cell",
                           tasks_done=done, core_seconds=secs, wall_seconds=t_wall, computed_on=computed_on, argv=argv),
           "part1": part1, "part2": part2}
    XC.dump(f"sgd{TAG}.json", res)
    macros(res)
    return res


def spm(x, se):
    """scipm, or pm (plain decimals, two digits of the s.e.) when the s.e. is too small for the two decimals of scipm."""
    return XC.scipm(x, se) if se >= 0.005 * abs(x) else XC.pm(x, se)


def macros(res):
    M = {}
    src = "extra/sgd.json: "
    names = {1: "One", 8: "Eight", 64: "SixtyFour"}
    cn = {0.25: "Quarter", 0.0625: "Sixteenth"}
    for rec in res["part1"]["rows"]:
        e = rec["checkpoints"][-1]
        tag = cn[rec["c"]] + names[rec["b"]]
        key = f"part1.rows[sgd, c={rec['c']}, b={rec['b']}].checkpoints[-1]."
        M[f"XsgdBias{tag}"] = (spm(e["bias"], e["bias_se"]), src + key + "bias, bias_se")
        M[f"XsgdFloor{tag}"] = (XC.sci(e["gauss_floor_mean"]), src + key + "gauss_floor_mean")
        M[f"XsgdTransient{tag}"] = (XC.sci(e["transient_bias"]), src + key + "transient_bias")
        M[f"XsgdAvg{tag}"] = (spm(e["tail_dist_mean"], e["tail_dist_se"]), src + key + "tail_dist_mean, tail_dist_se")
        M[f"XsgdLast{tag}"] = (spm(e["last_dist_mean"], e["last_dist_se"]), src + key + "last_dist_mean, last_dist_se")
        M[f"XsgdHotellingP{tag}"] = (f"{e['hotelling_p']:.2f}", src + key + "hotelling_p")
    for ent in res["part2"]["batches"]:
        tag = {8: "Eight", 16: "Sixteen", 32: "ThirtyTwo"}[ent["b"]]
        key = f"part2.batches[b={ent['b']}]."
        s = ent["selected"]
        if s["median"] is not None:
            M[f"XsgdCool{tag}"] = (XC.sci(s["median"]), src + key + "selected.median (10 evaluation seeds)")
            M[f"XsgdCoolRange{tag}"] = (f"[{XC.sci(s['min'])},\\,{XC.sci(s['max'])}]", src + key + "selected.min, max")
        M[f"XsgdCoolCell{tag}"] = (f"q={s['q']:g},\\ \\eta_0={s['lr0']:g}", src + key + "selected.q, lr0")
        if "fresh" in ent and np.isfinite(ent["fresh"]["mean"]):
            M[f"XsgdCoolFresh{tag}"] = (spm(ent["fresh"]["mean"], ent["fresh"]["se"]), src + key + "fresh.mean, se (32 seeds)")
    if M:
        XC.write_macros(f"sgd{TAG}", M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--T", type=int, default=TS.B_T)
    ap.add_argument("--passes", type=int, default=TS.C_PASSES)
    ap.add_argument("--skip_part2", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global TAG, LINES
    TAG = a.tag
    LINES = f"sgd{TAG}_tasks.jsonl"
    if a.finalize:
        finalize(argv=sys.argv[1:])
        print("finalized from the existing lines")
        return
    t0 = time.time()
    done = XC.read_lines(LINES)
    doneB = {(r["method"], r["b"], r["ci"], r["j"], r["stream"]) for r in done if r["part"] == "B"}
    doneC = {(r["kind"], r["method"], r["b"], r["q"], r["lr0"]) for r in done if r["part"] == "C"}
    T = a.T
    tasks = [("B", "sgd", 8, ci, j, 64, T, "own") for ci in (0, 1) for j in (0, 1)]
    tasks += [("B", "muon_b", 8, 0, j, 128, T, "main") for j in (0, 1)]
    tasks += [("B", "muon_b", 8, 0, j, 64, T, "own") for j in (0, 1)]
    tasks += [("B", "sgd", b, ci, j, 64, T, "own") for b in (1, 64) for ci in (0, 1) for j in (0, 1)]
    tasks = [t for t in tasks if (t[1], t[2], t[3], t[4], t[7]) not in doneB]
    seeds = tuple(TS.C_SELECT) + tuple(TS.C_EVAL)
    ctasks = []
    if not a.skip_part2:
        ref = main_reference()
        for b in TS.C_BATCHES:                                              # validation cells first (cheap)
            best = ref["C"].get(f"muon_b__b{b}")
            if best:
                ctasks.append(("C", "replay", "muon_b", b, best["q"], best["lr0"], seeds, a.passes))
        order = (16, 8, 32)
        ctasks += [("C", "grid", "sgd", b, q, lr0, seeds, a.passes) for b in order for q in TS.C_QS for lr0 in LR0_BASE]
        ctasks += [("C", "ext", "sgd", b, q, lr0, seeds, a.passes) for b in order for q in TS.C_QS for lr0 in LR0_EXT]
        ctasks = [t for t in ctasks if (t[1], t[2], t[3], t[4], t[5]) not in doneC]
    n = len(tasks) + len(ctasks)
    print(f"{len(tasks)} tasks of part 1, {len(ctasks)} cells of part 2, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_any, tasks + ctasks, chunksize=1)):
            XC.append_line(LINES, r)
            if r["part"] == "B":
                end = np.asarray(r["tail"])[-1].mean(0)
                print(f"[{i + 1}/{n}] B {r['method']} b={r['b']} c={r['c']} j={r['j']} {r['stream']}: |grad F(pooled tail)|_* = "
                      f"{PB.gnorm(end):.3e} ({r['seconds']:.0f} s; total {time.time() - t0:.0f} s)", flush=True)
            else:
                f = _fin(r["final"])
                print(f"[{i + 1}/{n}] C {r['kind']} {r['method']} b={r['b']} q={r['q']} lr0={r['lr0']}: median final "
                      f"{np.median(f):.3e} ({r['seconds']:.0f} s; total {time.time() - t0:.0f} s)", flush=True)
        if not a.skip_part2:                                               # fresh seeds at the selected cells
            rows = XC.read_lines(LINES)
            ftasks = []
            for b in TS.C_BATCHES:
                use, _, _ = selected_cell(rows, b)
                if use is not None and ("fresh", "sgd", b, use["q"], use["lr0"]) not in doneC:
                    ftasks.append(("C", "fresh", "sgd", b, use["q"], use["lr0"], FRESH, a.passes))
            for r in pool.imap_unordered(run_any, ftasks, chunksize=1):
                XC.append_line(LINES, r)
                print(f"[fresh] C b={r['b']} q={r['q']} lr0={r['lr0']}: mean final {np.mean(_fin(r['final'])):.3e} "
                      f"({r['seconds']:.0f} s; total {time.time() - t0:.0f} s)", flush=True)
    finalize(t_wall=time.time() - t0, argv=sys.argv[1:])
    print(f"written sgd.json and sgd_macros.json ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
