"""Complementary run "cdiag" of the two-batch study (jury run 1): is the cooldown floor of Muon on the phase-C
instance its asymptotic bias?

Instance: "ls-cond" of phaseC_cooldown.py (ridge least squares, W in R^{8 x 40}, n = 200, kappa = 1e4), imported.
Same gradients, ridge term, polar factor and directions as phaseC_cooldown.run; different schedule and start:
    W_0 = W_*  (the optimum of the objective that phase C minimizes),
    W_{t+1} = W_t - eta_t O_t,   eta_t = lr0 (1 + t/t0)^(-3/4),  t0 = 1000,  t = 0..T-1,
    tail average of the iterates W_s over s in (c/2, c] at the checkpoints c = T/8, T/4, T/2, T.
b = 16. Methods: muon_b, muon_2b, R1, R2 (batches with replacement), saga_muon (table exact at W_*, b distinct indices).

Stage "pilot": 2 chains of muon_2b only, for each lr0 in {0.03, 0.1, 0.3, 1}, run to T/4. Rule fixed in advance:
    d(c) = mean over the 2 chains of the one-run relative squared distance of the tail average at checkpoint c;
    lr0 = the largest value of the grid with |d(T/4) - d(T/8)| / d(T/8) < 0.30;
    if no value qualifies: the value with the smallest relative difference (and this is reported).
Stage "main": all methods at that lr0. Seeds: SeedSequence([20261210, stage, method, index of lr0, chain]).

Metrics per method and checkpoint (D_i = tail average of chain i minus W_*, N chains, Dbar their mean):
  sqbias_raw   |Dbar|^2 / |W_*|^2                         (delete-one jackknife over chains)
  sqbias_floor tr(Cov_chains(D)) / N / |W_*|^2            (expectation of sqbias_raw when there is no bias)
  sqbias_deb   sqbias_raw - sqbias_floor                  (unbiased for the squared bias; jackknife)
  grad_nuc     nuclear norm of grad F(W_* + Dbar)         (jackknife; null floor by 200 random-sign means)
  signed       <grad F(W_* + Dbar), u>, u the unit (Frobenius) direction of the pooled gradient of the EVEN muon_2b
               chains at the same checkpoint; for muon_2b itself the ODD chains only (plain mean and s.e.: grad F is
               affine in W)
  one_run      mean over chains of |D_i|^2 / |W_*|^2      (squared bias + variance of one run)
  inst_last    mean over chains of |W_c - W_*|^2 / |W_*|^2 at the last iterate of the checkpoint
  inst_tail    mean over chains of the average over (c/2, c] of |W_s - W_*|^2 / |W_*|^2
  drift        sqbias(T/2) / sqbias(T)                    (paired jackknife over chains)
"Resolved" (fixed in advance): |estimate| > 3 standard errors.

Usage: python3 extra/x_cdiag.py --workers 20 [--T 400000] [--chains muon_2b:32,R2:32,...] | --finalize [--job LABEL] | --posthoc | --selftest
"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

import x_common as XC
import phaseC_cooldown as PC

NAME = "cdiag"
LINES = NAME + "_lines.jsonl"
B = 16
T0 = 1000.0
LR0S = (0.03, 0.1, 0.3, 1.0)
PILOT_CHAINS = 2
PILOT_TOL = 0.30
METHODS = ("muon_2b", "R2", "muon_b", "R1", "saga_muon")       # order of importance
MID = {"muon_b": 0, "muon_2b": 1, "R1": 2, "R2": 3, "saga_muon": 4}
STAGE = {"pilot": 0, "main": 1}
DEF_T = 400000
DEF_CHAINS = "muon_2b:32,R2:32,muon_b:16,R1:24,saga_muon:16"
BLK = 4096
SEED = 20261210


def run_chain(task):
    stage, method, li, T, cid = task
    lr0 = LR0S[li]
    prob = PC.C.problem(PC.SPEC)
    X, n, lam, Ws = prob.X, prob.n, prob.lam, prob.W_star
    Yt = prob._targets(None)
    polar, SQ2, b = PC.polar, PC.SQ2, B
    nW = float(np.sum(Ws ** 2))
    saga = method == "saga_muon"
    g = b if method in ("muon_b", "saga_muon") else 2 * b
    rng = np.random.default_rng(np.random.SeedSequence([SEED, STAGE[stage], MID[method], li, cid]))
    steps = T // 4 if stage == "pilot" else T
    marks = [m for m in (T // 16, T // 8, T // 4, T // 2, T) if m <= steps]
    etas = (lr0 * (1.0 + np.arange(steps) / T0) ** (-0.75)).tolist()
    W = Ws.copy()
    S = np.zeros_like(W)
    acc = 0.0
    snapS, snapA, last = {}, {}, {}
    if saga:
        rtab = np.array(prob.loss_residuals(W), dtype=float, copy=True)        # exact table at the optimum
        zbar = rtab.T @ X / n
    t0 = time.time()
    nxt = 0
    for t in range(steps):
        if saga:
            idx = rng.choice(n, b, replace=False)
            Xb = X[idx]
            Rnew = Xb @ W.T - Yt[idx]
            diff = (Rnew - rtab[idx]).T @ Xb
            O = polar(diff / b + zbar + lam * W)
            zbar = zbar + diff / n
            rtab[idx] = Rnew
        else:
            j = t % BLK
            if j == 0:
                IDX = rng.integers(0, n, (BLK, g))
            idx = IDX[j]
            i1 = idx[:b]
            Xb = X[i1]
            G1 = (Xb @ W.T - Yt[i1]).T @ Xb / b + lam * W
            if method == "muon_b":
                O = polar(G1)
            else:
                i2 = idx[b:]
                Xb = X[i2]
                G2 = (Xb @ W.T - Yt[i2]).T @ Xb / b + lam * W
                Pm = polar(0.5 * (G1 + G2))
                if method == "muon_2b":
                    O = Pm
                elif method == "R1":
                    O = SQ2 * Pm - polar(G1)
                else:
                    O = SQ2 * Pm - 0.5 * (polar(G1) + polar(G2))
        W = W - etas[t] * O
        S += W
        Dv = W - Ws
        acc += float(np.vdot(Dv, Dv))
        if t + 1 == marks[nxt]:
            snapS[marks[nxt]] = S.copy()
            snapA[marks[nxt]] = acc
            last[marks[nxt]] = float(np.vdot(Dv, Dv)) / nW
            nxt += 1
            if nxt == len(marks):
                break
    tails, inst = {}, {}
    for c in marks[1:]:
        h = c // 2
        tails[str(c)] = ((snapS[c] - snapS[h]) / (c - h) - Ws).ravel().tolist()
        inst[str(c)] = (snapA[c] - snapA[h]) / (c - h) / nW
    return {"stage": stage, "method": method, "li": li, "lr0": lr0, "T": T, "chain": cid, "steps": steps,
            "tails": tails, "inst": inst, "last": {str(c): last[c] for c in marks[1:]}, "seconds": time.time() - t0}


def key(r):
    return (r["stage"], r["method"], r["li"], r["T"], r["chain"])


# ------------------------------------------------------------------------------------------------ pilot rule
def pilot_choice(rows, T):
    """Apply the rule of the docstring to the pilot lines. Returns (index of lr0 or None, table)."""
    nW = float(np.sum(PC.C.problem(PC.SPEC).W_star ** 2))
    tab = []
    for li, lr0 in enumerate(LR0S):
        rr = [r for r in rows if r["stage"] == "pilot" and r["li"] == li and r["T"] == T and r["method"] == "muon_2b"]
        if len(rr) < PILOT_CHAINS:
            tab.append({"lr0": lr0, "chains": len(rr), "complete": False})
            continue
        d8 = float(np.mean([np.sum(np.array(r["tails"][str(T // 8)]) ** 2) / nW for r in rr]))
        d4 = float(np.mean([np.sum(np.array(r["tails"][str(T // 4)]) ** 2) / nW for r in rr]))
        rel = abs(d4 - d8) / d8 if np.isfinite(d8) and d8 > 0 else float("inf")
        tab.append({"lr0": lr0, "chains": len(rr), "complete": True, "d_T8": d8, "d_T4": d4, "rel_diff": rel,
                    "per_chain_T8": [float(np.sum(np.array(r["tails"][str(T // 8)]) ** 2) / nW) for r in rr],
                    "per_chain_T4": [float(np.sum(np.array(r["tails"][str(T // 4)]) ** 2) / nW) for r in rr],
                    "qualifies": bool(np.isfinite(rel) and rel < PILOT_TOL)})
    if not all(x["complete"] for x in tab):
        return None, tab, "pilot incomplete"
    ok = [i for i, x in enumerate(tab) if x["qualifies"]]
    if ok:
        return max(ok), tab, "rule satisfied"
    fin = [i for i, x in enumerate(tab) if np.isfinite(x["rel_diff"])]
    return min(fin, key=lambda i: tab[i]["rel_diff"]), tab, "no lr0 qualifies: fallback to the smallest relative difference"


# ------------------------------------------------------------------------------------------------ statistics
def jack1(stat, D):
    """Estimate and delete-one jackknife standard error of stat(D) over the first axis of D."""
    N = len(D)
    est = stat(D)
    tot = D.sum(0)
    loo = np.array([stat_mean(stat, (tot - D[i]) / (N - 1), np.delete(D, i, 0)) for i in range(N)])
    return float(est), float(np.sqrt((N - 1) / N * np.sum((loo - loo.mean()) ** 2)))


def stat_mean(stat, _mean, Dsub):
    return stat(Dsub)


def jack2(stat, DA, DB):
    """Two-sample jackknife of stat(DA, DB) for two INDEPENDENT groups of chains: sum of the two delete-one variances."""
    est = stat(DA, DB)
    var = 0.0
    for which, D in ((0, DA), (1, DB)):
        N = len(D)
        loo = np.array([stat(np.delete(DA, i, 0), DB) if which == 0 else stat(DA, np.delete(DB, i, 0))
                        for i in range(N)])
        var += (N - 1) / N * np.sum((loo - loo.mean()) ** 2)
    return float(est), float(np.sqrt(var))


def finalize(T, wall=None, workers=None, chains_plan=None, job_arg=None):
    prob = PC.C.problem(PC.SPEC)
    Ws = prob.W_star
    nW = float(np.sum(Ws ** 2))
    g0 = prob.grad(Ws)
    shape = Ws.shape

    def gradlin(Dm):                                  # grad F(W_* + Dm) - grad F(W_*): the affine part (grad F(W_*) ~ 0)
        return prob.grad(Ws + Dm.reshape(shape)) - g0

    def nuc(M):
        return float(np.linalg.svd(M, compute_uv=False).sum())

    rows = XC.read_lines(LINES)
    seen, uniq = set(), []
    for r in rows:
        if r.get("T") == T and key(r) not in seen:
            seen.add(key(r)); uniq.append(r)
    rows = uniq
    li, ptab, pmsg = pilot_choice(rows, T)
    cps = [T // 8, T // 4, T // 2, T]
    res = {"pilot": {"table": ptab, "status": pmsg, "chosen_lr0": None if li is None else LR0S[li],
                     "rule": f"largest lr0 in {list(LR0S)} with |d(T/4)-d(T/8)|/d(T/8) < {PILOT_TOL}, d = mean over "
                             f"{PILOT_CHAINS} muon_2b chains of the one-run tail-averaged relative squared distance"},
           "norm_W_star_sq": nW, "grad_at_W_star_nuc": nuc(g0), "lam": prob.lam, "R2": prob.R2,
           "methods": {}, "ratios": {}, "checkpoints": cps}
    core_s = float(sum(r["seconds"] for r in rows))
    main = [r for r in rows if r["stage"] == "main" and li is not None and r["li"] == li]
    dev = {}
    for m in METHODS:
        rr = sorted([r for r in main if r["method"] == m], key=lambda r: r["chain"])
        if rr:
            dev[m] = {"chains": [r["chain"] for r in rr],
                      "D": {c: np.array([r["tails"][str(c)] for r in rr]) for c in cps},
                      "last": {c: np.array([r["last"][str(c)] for r in rr]) for c in cps},
                      "inst": {c: np.array([r["inst"][str(c)] for r in rr]) for c in cps},
                      "sec": float(np.mean([r["seconds"] for r in rr]))}
    rs = np.random.default_rng(np.random.SeedSequence([SEED, 99]))

    def sq_raw(D):
        return float(np.sum(D.mean(0) ** 2)) / nW

    def sq_floor(D):
        return float(np.sum(D.var(0, ddof=1))) / len(D) / nW

    def sq_deb(D):
        return sq_raw(D) - sq_floor(D)

    def gnuc(D):
        return nuc(gradlin(D.mean(0)))

    def gfro(D):
        return float(np.linalg.norm(gradlin(D.mean(0))))

    udir = {}
    if "muon_2b" in dev:
        ch = np.array(dev["muon_2b"]["chains"])
        for c in cps:
            DA = dev["muon_2b"]["D"][c][ch % 2 == 0]
            if len(DA) >= 2:
                gA = gradlin(DA.mean(0))
                udir[c] = gA / np.linalg.norm(gA)
    for m, dv in dev.items():
        N = len(dv["chains"])
        out = {"chains": N, "seconds_per_chain": dv["sec"], "by_checkpoint": {}}
        for c in cps:
            D = dv["D"][c]
            e = {}
            if N >= 3:
                e["sqbias_raw"], e["sqbias_raw_se"] = jack1(sq_raw, D)
                e["sqbias_floor"] = sq_floor(D)
                e["sqbias_deb"], e["sqbias_deb_se"] = jack1(sq_deb, D)
                e["sqbias_resolved"] = bool(e["sqbias_deb"] > 3 * e["sqbias_deb_se"])
                e["grad_nuc"], e["grad_nuc_se"] = jack1(gnuc, D)
                e["grad_fro"], e["grad_fro_se"] = jack1(gfro, D)
                Dc = D - D.mean(0)
                null = [nuc(gradlin((rs.choice([-1.0, 1.0], N)[:, None] * Dc).mean(0))) for _ in range(200)]
                e["grad_nuc_null_floor"] = float(np.mean(null))
                e["grad_nuc_null_q95"] = float(np.quantile(null, 0.95))
                if c in udir:
                    Dm = D
                    if m == "muon_2b":
                        Dm = D[np.array(dv["chains"]) % 2 == 1]
                    comp = np.array([float(np.vdot(gradlin(d), udir[c])) for d in Dm])
                    if len(comp) >= 2:
                        mu, se = XC.mean_se(comp)
                        e["signed"], e["signed_se"], e["signed_chains"] = float(mu), float(se), int(len(comp))
            for nm, v in (("one_run", np.sum(D ** 2, axis=1) / nW), ("inst_last", dv["last"][c]),
                          ("inst_tail", dv["inst"][c])):
                mu, se = XC.mean_se(v)
                e[nm], e[nm + "_se"] = float(mu), float(se)
            out["by_checkpoint"][str(c)] = e
        if N >= 3:                                              # drift between T/2 and T (same chains: paired)
            D2 = np.concatenate([dv["D"][T // 2], dv["D"][T]], axis=1)
            k = dv["D"][T].shape[1]
            for nm, f in (("raw", sq_raw), ("deb", sq_deb)):
                out["drift_" + nm], out["drift_" + nm + "_se"] = jack1(
                    lambda Z, f=f: f(Z[:, :k]) / f(Z[:, k:]), D2)
            out["drift_grad_nuc"], out["drift_grad_nuc_se"] = jack1(lambda Z: gnuc(Z[:, :k]) / gnuc(Z[:, k:]), D2)
            out["drift_note"] = "value at T/2 divided by value at T"
        res["methods"][m] = out
    # ratios between methods (independent groups of chains: two-sample jackknife)
    if "muon_2b" in dev:
        ch2 = np.array(dev["muon_2b"]["chains"])
        for m in ("muon_b", "R2", "R1", "saga_muon"):
            if m not in dev or len(dev[m]["chains"]) < 3 or len(ch2) < 6:
                continue
            rr = {}
            for c in cps:
                DA, DB = dev[m]["D"][c], dev["muon_2b"]["D"][c]
                e = {}
                for nm, f in (("sqbias_raw", sq_raw), ("sqbias_deb", sq_deb), ("grad_nuc", gnuc), ("grad_fro", gfro)):
                    e[nm], e[nm + "_se"] = jack2(lambda a, b_, f=f: f(a) / f(b_), DA, DB)
                if c in udir:
                    u = udir[c]
                    DBo = DB[ch2 % 2 == 1]
                    sg = lambda a, b_: float(np.vdot(gradlin(a.mean(0)), u)) / float(np.vdot(gradlin(b_.mean(0)), u))
                    e["signed"], e["signed_se"] = jack2(sg, DA, DBo)
                rr[str(c)] = e
            res["ratios"][m + "_over_muon_2b"] = rr
    # phase C cooldown floors (main study), for comparison
    try:
        import json, os
        pc = json.load(open(os.path.join(XC.MAIN, "phaseC_cooldown.json")))
        res["phaseC_floors_b16"] = {s["method"]: s["best"] for s in pc["summary"] if s["b"] == B}
        res["phaseC_floors_b32"] = {s["method"]: s["best"] for s in pc["summary"] if s["b"] == 2 * B}
        res["phaseC_rule"] = pc.get("rule")
    except Exception as ex:                                       # the file belongs to the detached session
        res["phaseC_floors_b16"] = {"error": repr(ex)}
    import json as _json, os as _os
    job = _os.environ.get("SLURM_JOB_ID")
    if wall is None:                                              # --finalize: keep the run's wall time, workers and job id
        try:
            old = _json.load(open(_os.path.join(XC.OUT, NAME + ".json")))["meta"]["design"]
            wall, workers, job = old.get("wall_seconds"), old.get("workers"), old.get("slurm_job")
        except Exception:
            pass
    res["meta"] = XC.meta(slurm_job=job_arg or job, 
        instance="ls-cond: " + PC.C.spec_tag(PC.SPEC), b=B, T=T, t0=T0, schedule="eta_t = lr0 (1 + t/t0)^(-3/4)",
        start="W_0 = W_* (optimum of the ridge objective of phase C)", tail="average over (c/2, c]",
        checkpoints=cps, lr0_grid=list(LR0S), pilot_chains=PILOT_CHAINS, pilot_tol=PILOT_TOL, chains_plan=chains_plan,
        chains_done={m: len(dv["chains"]) for m, dv in dev.items()},
        seeds="SeedSequence([20261210, stage (pilot 0, main 1), method id, index of lr0, chain])", method_ids=MID,
        sampling="with replacement (index blocks of 4096 steps); saga_muon: b distinct indices, table exact at W_*",
        resolved_rule="|estimate| > 3 standard errors", workers=workers, wall_seconds=wall,
        core_seconds_chains=core_s, lines_file=LINES, tasks_in_lines=len(rows))
    XC.dump(NAME + ".json", res)
    macros(res, T)
    report(res, T)
    return res


def macros(res, T):
    src = f"extra/{NAME}.json"
    M = {}
    c = str(T)
    me = res["methods"]

    def put(k, val, where):
        M["X" + NAME + k] = (val, f"{src}: {where}")

    def spm(x, se):                                   # XC.scipm, with a third decimal when the s.e. would print as 0.00
        e10 = int(np.floor(np.log10(abs(x)))) if x != 0 and np.isfinite(x) else 0
        if x == 0 or not np.isfinite(x) or se / 10.0 ** e10 >= 0.005:
            return XC.scipm(x, se)
        return f"({x / 10.0 ** e10:.3f}\\pm{se / 10.0 ** e10:.3f})\\cdot10^{{{e10}}}"

    put("Steps", XC.sci(float(T), 0) if T >= 10000 else str(T), "meta.design.T")
    if res["pilot"]["chosen_lr0"] is not None:
        put("Lr", f"{res['pilot']['chosen_lr0']:g}", "pilot.chosen_lr0")
    names = {"muon_2b": "MuonTwoB", "R2": "Rtwo", "muon_b": "MuonB", "R1": "Rone", "saga_muon": "Saga"}
    for m, nm in names.items():
        if m not in me or "sqbias_deb" not in me[m]["by_checkpoint"][c]:
            continue
        e = me[m]["by_checkpoint"][c]
        w = f"methods.{m}.by_checkpoint.{c}"
        put("Chains" + nm, str(me[m]["chains"]), f"methods.{m}.chains")
        put("Bias" + nm, spm(e["sqbias_deb"], e["sqbias_deb_se"]), w + ".sqbias_deb (noise floor subtracted)")
        put("BiasRaw" + nm, spm(e["sqbias_raw"], e["sqbias_raw_se"]), w + ".sqbias_raw")
        put("Floor" + nm, XC.sci(e["sqbias_floor"]), w + ".sqbias_floor")
        put("OneRun" + nm, spm(e["one_run"], e["one_run_se"]), w + ".one_run")
        put("Last" + nm, spm(e["inst_last"], e["inst_last_se"]), w + ".inst_last")
        put("GradNuc" + nm, spm(e["grad_nuc"], e["grad_nuc_se"]), w + ".grad_nuc")
        if "drift_raw" in me[m]:
            put("Drift" + nm, XC.pm(me[m]["drift_raw"], me[m]["drift_raw_se"]), f"methods.{m}.drift_raw (T/2 over T)")
    for m, nm in (("R2", "Rtwo"), ("R1", "Rone"), ("muon_b", "MuonB")):
        k = m + "_over_muon_2b"
        if k not in res["ratios"]:
            continue
        e = res["ratios"][k][c]
        w = f"ratios.{k}.{c}"
        for q, qn in (("sqbias_deb", "Ratio"), ("grad_nuc", "GradRatio"), ("signed", "SignedRatio")):
            if q not in e:
                continue
            if np.isfinite(e[q]) and np.isfinite(e[q + "_se"]) and e[q + "_se"] > 0:
                put(qn + nm, XC.pm(e[q], e[q + "_se"]), w + "." + q)
                if q == "sqbias_deb" and m != "muon_b" and abs(e[q]) > 3 * e[q + "_se"]:      # reduction factor 1/ratio (delta method)
                    put("Gain" + nm, XC.pm(1.0 / e[q], e[q + "_se"] / e[q] ** 2), w + "." + q + " inverted, s.e. by the delta method")
                if abs(e[q]) <= 3 * e[q + "_se"]:
                    put(qn + "Bound" + nm, f"<{e[q] + 2 * e[q + '_se']:.2g}", w + "." + q + " + 2 s.e. (ratio not resolved)")
    XC.write_macros(NAME, M)


def report(res, T):
    print("pilot:", res["pilot"]["status"], "chosen lr0 =", res["pilot"]["chosen_lr0"])
    for x in res["pilot"]["table"]:
        print("   ", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in x.items() if not k.startswith("per_")})
    print("|W_*|^2 =", res["norm_W_star_sq"], " nuc(grad F(W_*)) =", res["grad_at_W_star_nuc"])
    for c in res["checkpoints"]:
        print(f"checkpoint {c}")
        for m, o in res["methods"].items():
            e = o["by_checkpoint"][str(c)]
            if "sqbias_raw" not in e:
                continue
            print(f"  {m:9s} N={o['chains']:3d} sqbias raw {e['sqbias_raw']:.3e}+-{e['sqbias_raw_se']:.1e} floor "
                  f"{e['sqbias_floor']:.2e} deb {e['sqbias_deb']:.3e}+-{e['sqbias_deb_se']:.1e} | nuc {e['grad_nuc']:.3e}"
                  f"+-{e['grad_nuc_se']:.1e} (null {e['grad_nuc_null_floor']:.2e}) | signed {e.get('signed', float('nan')):.3e}"
                  f"+-{e.get('signed_se', float('nan')):.1e} | one-run {e['one_run']:.3e}+-{e['one_run_se']:.1e} "
                  f"last {e['inst_last']:.3e}+-{e['inst_last_se']:.1e} tailinst {e['inst_tail']:.3e}")
    for m, o in res["methods"].items():
        if "drift_raw" in o:
            print(f"drift {m:9s} raw {o['drift_raw']:.3f}+-{o['drift_raw_se']:.3f} deb {o['drift_deb']:.3f}+-"
                  f"{o['drift_deb_se']:.3f} gradnuc {o['drift_grad_nuc']:.3f}+-{o['drift_grad_nuc_se']:.3f}")
    for k, rr in res["ratios"].items():
        for c, e in rr.items():
            print(f"ratio {k:22s} @{c}: " + "  ".join(f"{q} {e[q]:.3f}+-{e[q + '_se']:.3f}" for q in
                                                    ("sqbias_raw", "sqbias_deb", "grad_nuc", "grad_fro", "signed") if q in e))
    print("phase C floors b=16:", {m: (v.get("median") if isinstance(v, dict) else v)
                                  for m, v in res.get("phaseC_floors_b16", {}).items()})


def selftest():
    prob = PC.C.problem(PC.SPEC)
    Ws = prob.W_star
    rng = np.random.default_rng(0)
    W = Ws + 0.1 * rng.standard_normal(Ws.shape)
    idx = rng.integers(0, prob.n, 16)
    Xb = prob.X[idx]
    Yt = prob._targets(None)
    G = (Xb @ W.T - Yt[idx]).T @ Xb / 16 + prob.lam * W
    print("grad vs prob.grad_batch:", float(np.abs(G - prob.grad_batch(W, idx)).max()))
    print("polar vs lab orth svd:", float(np.abs(PC.polar(G) - PC.LP.orth(G, method="svd")).max()))
    print("|W_*|_F^2 =", float(np.sum(Ws ** 2)), " |grad F(W_*)|_F =", float(np.linalg.norm(prob.grad(Ws))),
          " lam =", prob.lam, " R2 =", prob.R2)
    print("table at W_*: |zbar + lam W_*|_F =",
          float(np.linalg.norm(np.asarray(prob.loss_residuals(Ws)).T @ prob.X / prob.n + prob.lam * Ws)))
    T = 3200
    for m in METHODS:
        r = run_chain(("main", m, 2, T, 0))
        print(f"{m:9s} {1e6 * r['seconds'] / T:7.1f} us/step  one-run rel dist^2 at T: "
              f"{float(np.sum(np.array(r['tails'][str(T)]) ** 2)) / float(np.sum(Ws ** 2)):.3e}  last {r['last'][str(T)]:.3e}"
              f"  inst {r['inst'][str(T)]:.3e}")


def posthoc(T):
    """Post-hoc check, written AFTER the main results were seen: where the bias sits in the Hessian spectrum of F
    (Hessian = I_K (x) H, H = X^T X / n + lam I) and whether each group of eigen-directions is stationary between T/2
    and T. Energies are |Dbar V_S|_F^2 / |W_*|^2, Dbar the pooled tail average minus W_*; jackknife over chains.
    Added on 10 December (third metric of the note): the excess loss F - F(W_*) = tr(Dbar H Dbar^T) / 2 of the pooled tail
    average (the objective is quadratic: exact), debiased like the squared bias, its ratio to Muon(2b) (two-sample
    jackknife), and the mean over chains of the excess loss of the tail average of one chain."""
    prob = PC.C.problem(PC.SPEC)
    nW = float(np.sum(prob.W_star ** 2))
    K, d = prob.W_star.shape
    ev, V = np.linalg.eigh(prob.X.T @ prob.X / prob.n + prob.lam * np.eye(d))      # ascending
    li, _, _ = pilot_choice(XC.read_lines(LINES), T)
    rows = [r for r in XC.read_lines(LINES) if r["stage"] == "main" and r["T"] == T and r["li"] == li]
    assert li is not None and rows, f"no main rows at T={T}: pass the horizon of the main stage (--T 200000)"
    Hs = prob.X.T @ prob.X / prob.n + prob.lam * np.eye(d)

    def gap(Dm):                                      # F(W_* + Dm) - F(W_*), Dm of shape (K, d) or (chains, K, d)
        return 0.5 * np.sum((Dm @ Hs) * Dm, axis=(-2, -1))

    def gap_deb(Dc):                                  # excess loss at the mean over chains, minus its positive floor
        return float(gap(Dc.mean(0)) - gap(Dc - Dc.mean(0)).sum() / (len(Dc) - 1) / len(Dc))

    tails = {}
    out = {"T": T, "li": li, "lr0": LR0S[li],
           "hessian_eigs_min_max": [float(ev[0]), float(ev[-1])], "hessian_eigs": ev.tolist(), "lam": prob.lam,
           "note": "post hoc; flat10 = the 10 smallest Hessian eigen-directions (of 40), stiff10 = the 10 largest; "
                   "drift = energy at T/2 over energy at T (paired jackknife over chains)", "methods": {}}
    for m in ("muon_2b", "muon_b", "R2", "R1"):
        rr = sorted([r for r in rows if r["method"] == m], key=lambda r: r["chain"])
        N = len(rr)
        if N < 3:
            continue
        D = {c: np.array([r["tails"][str(c)] for r in rr]).reshape(N, K, d) for c in (T // 2, T)}
        Z = np.concatenate([D[T // 2].reshape(N, -1), D[T].reshape(N, -1)], axis=1)
        o = {"chains": N}
        for nm, sl in (("flat10", slice(0, 10)), ("mid20", slice(10, 30)), ("stiff10", slice(30, 40))):
            P = V[:, sl]
            en = lambda Dc, P=P: float(np.sum((Dc.mean(0) @ P) ** 2)) / nW
            o[nm + "_T"], o[nm + "_T_se"] = jack1(en, D[T])
            o[nm + "_drift"], o[nm + "_drift_se"] = jack1(
                lambda Zc, en=en: en(Zc[:, :K * d].reshape(-1, K, d)) / en(Zc[:, K * d:].reshape(-1, K, d)), Z)
        tails[m] = D[T]
        o["gap_T"], o["gap_T_se"] = jack1(lambda Dc: float(gap(Dc.mean(0))), D[T])
        o["gap_floor_T"] = o["gap_T"] - gap_deb(D[T])
        o["gap_deb_T"], o["gap_deb_T_se"] = jack1(gap_deb, D[T])
        one = gap(D[T])
        o["gap_one_run_T"], o["gap_one_run_T_se"] = float(one.mean()), float(one.std(ddof=1) / np.sqrt(N))
        out["methods"][m] = o
        print(m, {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in o.items()})
    out["gap_check"] = {"what": "F(W) - F(W_*) from prob.F against tr(D H D^T) / 2 at W = W_* + 0.01 Z, Z fixed Gaussian",
                        "direct": float(prob.F(prob.W_star + 0.01 * np.random.default_rng(7).standard_normal((K, d)))
                                        - prob.F(prob.W_star)),
                        "quadratic": float(gap(0.01 * np.random.default_rng(7).standard_normal((K, d))))}
    out["gap_ratios"] = {}
    for m in ("R2", "R1", "muon_b"):
        if m in tails and "muon_2b" in tails:
            r = {}
            r["gap_deb"], r["gap_deb_se"] = jack2(lambda A, B: gap_deb(A) / gap_deb(B), tails[m], tails["muon_2b"])
            r["gap_one_run"], r["gap_one_run_se"] = jack2(lambda A, B: float(gap(A).mean() / gap(B).mean()),
                                                          tails[m], tails["muon_2b"])
            out["gap_ratios"][m + "_over_muon_2b"] = r
            print(m, "excess loss / Muon(2b):", {k: f"{v:.4g}" for k, v in r.items()})
    XC.dump(NAME + "_posthoc.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--T", type=int, default=DEF_T)
    ap.add_argument("--chains", type=str, default=DEF_CHAINS)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--posthoc", action="store_true")
    ap.add_argument("--job", type=str, default=None, help="with --finalize: label of the Slurm job that produced the lines")
    a = ap.parse_args()
    assert a.T % 16 == 0
    if a.selftest:
        return selftest()
    plan = {kv.split(":")[0]: int(kv.split(":")[1]) for kv in a.chains.split(",")}
    if a.posthoc:
        return posthoc(a.T)
    if a.finalize:
        return finalize(a.T, chains_plan=plan, job_arg=a.job)
    t0 = time.time()
    PC.C.problem(PC.SPEC)                                         # built once, inherited by the forked workers
    done = {key(r) for r in XC.read_lines(LINES)}
    with Pool(a.workers) as pool:
        tasks = [("pilot", "muon_2b", li, a.T, c) for c in range(PILOT_CHAINS) for li in range(len(LR0S))]
        tasks = [t for t in tasks if t not in done]
        for i, r in enumerate(pool.imap_unordered(run_chain, tasks, chunksize=1)):
            XC.append_line(LINES, r)
            print(f"pilot {i + 1}/{len(tasks)} lr0={r['lr0']} chain={r['chain']} {r['seconds']:.0f} s "
                  f"(wall {time.time() - t0:.0f} s)", flush=True)
        li, ptab, pmsg = pilot_choice(XC.read_lines(LINES), a.T)
        print("pilot:", pmsg, "-> lr0 =", LR0S[li], flush=True)
        for x in ptab:
            print("   ", {k: v for k, v in x.items() if not k.startswith("per_")}, flush=True)
        tasks = []
        for c in range(max(plan.values())):                       # 16 chains of every method first, then the extra ones
            for m in METHODS:
                if c < min(plan.get(m, 0), 16):
                    tasks.append(("main", m, li, a.T, c))
        for c in range(16, max(plan.values())):
            for m in METHODS:
                if c < plan.get(m, 0):
                    tasks.append(("main", m, li, a.T, c))
        tasks = [t for t in tasks if t not in done]
        for i, r in enumerate(pool.imap_unordered(run_chain, tasks, chunksize=1)):
            XC.append_line(LINES, r)
            print(f"main {i + 1}/{len(tasks)} {r['method']} chain={r['chain']} {r['seconds']:.0f} s "
                  f"(wall {time.time() - t0:.0f} s)", flush=True)
    finalize(a.T, wall=time.time() - t0, workers=a.workers, chains_plan=plan)
    print(f"done, wall {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
