"""Step-form ablation of the lineage "polar" (development runs, tuning seeds only).

  python3 work/abl.py <dataset> [--groups g1,g2] [--budget 40] [--seeds 0,1] [--tag T]

For one dataset: every configuration of every group (a step form of the engine _pol_curv.py on the fixed options of
adam_curv_psi, lineage design_adam_curv) on the given seeds, stopped at a relative gap of 1e-6 (stall rule on), with
the given budget of passes. One JSON line per run in work/abl/<dataset><tag>.jsonl; the summary is printed by
work/abl_table.py. Pool sized by the affinity of the job."""
import argparse
import json
import multiprocessing as mp
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core  # noqa: E402
import run as runmod  # noqa: E402
import _pol_curv  # noqa: E402

BASE = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": 1.0,
        "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
        "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
        "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
        "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
        "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
        "imp_share": 0.5}
LR_LIN = [0.03, 0.06, 0.125, 0.25, 0.5, 1.0]
RAD = [0.01, 0.04, 0.16, 0.64]
QS = [0.5, 0.7, 0.85]


def groups(K):
    g = {}

    def add(name, over, cfgs):
        g[name] = [dict(c, **over) for c in cfgs]

    lin = [{"lr": x} for x in LR_LIN]
    radq = [{"lr": x, "q": y} for x in RAD for y in QS]
    hyp = [{"lr": x, "_hyper_a": a} for x in (0.01, 0.1, 1.0) for a in (0.01, 0.03, 0.1)]
    add("lin", {"_clip": None}, lin)
    add("clip", {}, lin)
    add("clip_b0", {"_beta1": 0.0}, lin)
    add("norm_sig", {"_form": "norm"}, radq)
    add("norm_nu", {"_form": "norm", "_clip_norm": "nu"}, radq)
    add("norm_sig_b0", {"_form": "norm", "_beta1": 0.0}, radq)
    add("ratio", {"_form": "ratio"}, radq)
    add("trust", {"_form": "trust"}, [{"lr": x, "rho": r} for x in (0.125, 0.5) for r in (0.1, 0.3, 3.0)])
    add("hyper", {"_form": "hyper"}, hyp)
    add("hyperlin", {"_form": "hyperlin"},
        [{"lr": x, "_hyper_a": a} for x in (0.03, 0.3) for a in (0.01, 0.03, 0.1)])
    add("psi_clip", {"_exponent": "psi"}, lin)
    add("psi_norm_sig", {"_exponent": "psi", "_form": "norm"}, radq)
    add("psi_hyper", {"_exponent": "psi", "_form": "hyper"}, hyp)
    if K > 2:
        add("polar", {"_form": "polar"}, radq)
        add("kron_clip", {"_shape": "kron"}, lin)
        add("kron_norm_sig", {"_shape": "kron", "_form": "norm"}, radq)
        add("kron_polar", {"_shape": "kron", "_form": "polar"}, radq)
        add("kron_half_clip", {"_shape": "kron", "_exponent": 0.5}, lin)
        add("kron_half_polar", {"_shape": "kron", "_exponent": 0.5, "_form": "polar"}, radq)
    # ---- supplementary groups (second batch: lower linear gains, edges of the radius grid, more Kronecker forms)
    lo = [{"lr": x} for x in (0.002, 0.004, 0.0075, 0.015)]
    edge = [{"lr": x, "q": 0.3} for x in RAD] + [{"lr": 2.56, "q": y} for y in QS]
    add("lin_lo", {"_clip": None}, lo)
    add("clip_lo", {}, lo)
    add("psi_clip_lo", {"_exponent": "psi"}, lo)
    add("psi_norm_b0", {"_exponent": "psi", "_form": "norm", "_beta1": 0.0}, radq)
    add("norm_sig_x", {"_form": "norm"}, edge)
    add("norm_sig_b0_x", {"_form": "norm", "_beta1": 0.0}, edge)
    add("psi_ratio", {"_exponent": "psi", "_form": "ratio"}, radq)
    if K > 2:
        add("kron_half_norm", {"_shape": "kron", "_exponent": 0.5, "_form": "norm"}, radq)
        add("kron_half_polar_b0", {"_shape": "kron", "_exponent": 0.5, "_form": "polar", "_beta1": 0.0}, radq)
        add("kron_half_ratio", {"_shape": "kron", "_exponent": 0.5, "_form": "ratio"}, radq)
        add("kron_half_clip_lo", {"_shape": "kron", "_exponent": 0.5}, lo)
        add("kron_psi_clip", {"_shape": "kron", "_exponent": "psi"}, lin + lo)
        add("kron_psi_polar", {"_shape": "kron", "_exponent": "psi", "_form": "polar"}, radq)
        add("kron_psi_norm", {"_shape": "kron", "_exponent": "psi", "_form": "norm"}, radq)
    # ---- third batch: lower radii for the forms measured in the norm of the metric (their best was at the low edge)
    radlo = [{"lr": x, "q": y} for x in (0.0006, 0.0025) for y in QS]
    add("norm_nu_lo", {"_form": "norm", "_clip_norm": "nu"}, radlo)
    add("psi_polar", {"_exponent": "psi", "_form": "polar"}, radlo + radq)
    add("half_polar", {"_exponent": 0.5, "_form": "polar"}, radlo + radq)
    if K > 2:
        add("polar_lo", {"_form": "polar"}, radlo)
        add("kron_polar_lo", {"_shape": "kron", "_form": "polar"}, radlo)
        add("kron_half_polar_lo", {"_shape": "kron", "_exponent": 0.5, "_form": "polar"}, radlo)
        add("kron_psi_polar_lo", {"_shape": "kron", "_exponent": "psi", "_form": "polar"}, radlo)
        add("kron_half_polar_b0_lo", {"_shape": "kron", "_exponent": 0.5, "_form": "polar", "_beta1": 0.0}, radlo)
    # ---- fourth batch: the polar direction with the length in the norm of the logits (form "polar_sig")
    radw = [{"lr": x, "q": y} for x in (0.0025, 0.01, 0.04, 0.16, 0.64) for y in (0.3, 0.5, 0.7, 0.85)]
    if K > 2:
        add("kh_psig", {"_shape": "kron", "_exponent": 0.5, "_form": "polar_sig"}, radw)
        add("kh_psig_b0", {"_shape": "kron", "_exponent": 0.5, "_form": "polar_sig", "_beta1": 0.0}, radw)
        add("kp_psig", {"_shape": "kron", "_exponent": "psi", "_form": "polar_sig"}, radw)
        add("kp_psig_b0", {"_shape": "kron", "_exponent": "psi", "_form": "polar_sig", "_beta1": 0.0}, radw)
        add("k1_psig_b0", {"_shape": "kron", "_exponent": 1.0, "_form": "polar_sig", "_beta1": 0.0}, radw)
        add("kp_norm_b0", {"_shape": "kron", "_exponent": "psi", "_form": "norm", "_beta1": 0.0}, radw)
    else:
        add("p_norm_b0_w", {"_exponent": "psi", "_form": "norm", "_beta1": 0.0}, radw)
        add("h_norm_b0_w", {"_exponent": 0.5, "_form": "norm", "_beta1": 0.0}, radw)
        add("1_norm_b0_w", {"_exponent": 1.0, "_form": "norm", "_beta1": 0.0}, radw)
        add("p_norm_w", {"_exponent": "psi", "_form": "norm"}, radw)
    # ---- fifth batch: the candidate form (shape kron2, exponent psi, form polar_sig) for four values of beta1
    # ---- sixth batch (with --method pol_mf3_psig): the merged engine of merge_free with the step forms
    add("m3k", {}, radw)
    add("m3b9", {"_beta1": 0.9}, radw)
    add("m3norm", {"_form": "norm"}, radw)
    add("m3clip", {"_form": "clip", "_beta1": 0.9}, lin + lo)       # = mf_merge3 on the same seeds
    add("m3fl2", {"_floor_gain": 0.02}, radw)                       # seventh batch: the linear floor of the length
    add("m3fl5", {"_floor_gain": 0.05}, radw)
    add("m3fl2b9", {"_floor_gain": 0.02, "_beta1": 0.9}, radw)
    mn = [{"lr": x, "q": y} for x in (0.04, 0.16, 0.64) for y in (0.5, 0.7, 0.85)]
    add("mn_h", {"_shape": "kron2", "_exponent": 0.5, "_form": "polar_sig", "_beta1": 0.9}, mn)
    add("mn_p", {"_shape": "kron2", "_exponent": "psi", "_form": "polar_sig", "_beta1": 0.9}, mn)
    add("mn_hc", {"_shape": "kron2", "_exponent": 0.5}, [{"lr": x} for x in (0.03, 0.125, 0.5)])
    for name, b1v in (("f_b0", 0.0), ("f_b5", 0.5), ("f_b7", 0.7), ("f_b9", 0.9)):
        add(name, {"_shape": "kron2", "_exponent": "psi", "_form": "polar_sig", "_beta1": b1v}, radw)
    return g


SUP2 = "lin_lo,clip_lo,psi_clip_lo,psi_norm_b0,norm_sig_x,norm_sig_b0_x,psi_ratio"
SUPK = SUP2 + ",kron_half_norm,kron_half_polar_b0,kron_half_ratio,kron_half_clip_lo,kron_psi_clip,kron_psi_polar,kron_psi_norm"
LO2 = "norm_nu_lo,psi_polar,half_polar"
LOK = LO2 + ",polar_lo,kron_polar_lo,kron_half_polar_lo,kron_psi_polar_lo,kron_half_polar_b0_lo"
MAIN2 = "lin,clip,clip_b0,norm_sig,norm_nu,norm_sig_b0,ratio,trust,hyper,hyperlin,psi_clip,psi_norm_sig,psi_hyper"
MAINK = MAIN2 + ",polar,kron_clip,kron_norm_sig,kron_polar,kron_half_clip,kron_half_polar"
G = {}


def work(task):
    name, cfg, seed = task
    prob = G["prob"]
    if G.get("method"):                               # a method file of the copy, with cfg overrides ("_key")
        mod = runmod.load_method(G["method"])
    else:
        mod = types.SimpleNamespace(SPEC={"name": "abl"}, run=lambda pr, c, s, rec: _pol_curv.run_curv(pr, c, s, rec, BASE))
    r = runmod.execute(prob, mod, cfg, seed, budget=G["budget"], stop_gap=G["stop"], stall=True)
    hit = None
    for p in r["points"]:
        if p[2] is not None and isinstance(p[2], (int, float)) and p[2] <= G["stop"]:
            hit = [p[0], p[3], p[1]]
            break
    fg = r["final_gap_full"]
    return {"group": name, "cfg": {k: v for k, v in cfg.items()}, "seed": seed, "hit": hit,
            "total": None if hit is None else hit[0] + hit[1], "final_gap": fg, "status": r["status"],
            "passes": r["passes"], "matrix": r["matrix_passes"], "seconds": r["seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--groups", default="")
    ap.add_argument("--budget", type=float, default=40.0)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--method", default="")                  # run this method file instead of the engine with BASE
    ap.add_argument("--stop", type=float, default=1e-6)      # the target gap (the runs stop there; "hit" is at it)
    a = ap.parse_args()
    prob = core.load_problem(a.dataset, "main", "scaled")
    prob.b = 128
    G["prob"], G["budget"], G["stop"], G["method"] = prob, a.budget, a.stop, a.method
    gr = groups(prob.K)
    table = {"main": MAIN2 if prob.K == 2 else MAINK, "sup": SUP2 if prob.K == 2 else SUPK,
             "lo": LO2 if prob.K == 2 else LOK, "b5": "f_b0,f_b5,f_b7,f_b9",
             "b4": "p_norm_b0_w,h_norm_b0_w,1_norm_b0_w,p_norm_w" if prob.K == 2 else "kh_psig,kh_psig_b0,kp_psig,kp_psig_b0,k1_psig_b0,kp_norm_b0", "suplo": (SUP2 + "," + LO2) if prob.K == 2 else (SUPK + "," + LOK)}
    names = ",".join(table.get(x, x) for x in (a.groups or "main").split("+"))
    gr = {k: gr[k] for k in names.split(",")}
    seeds = [int(s) for s in a.seeds.split(",")]
    tasks = [(name, cfg, s) for name, cfgs in gr.items() for cfg in cfgs for s in seeds]
    os.makedirs(os.path.join(ROOT, "work", "abl"), exist_ok=True)
    out = os.path.join(ROOT, "work", "abl", a.dataset + a.tag + ".jsonl")
    nw = len(os.sched_getaffinity(0))
    print(f"{a.dataset}: n={prob.n} d={prob.d} K={prob.K}; {len(tasks)} runs on {nw} workers", flush=True)
    with mp.get_context("fork").Pool(nw) as pool, open(out, "a") as f:
        for i, r in enumerate(pool.imap_unordered(work, tasks, chunksize=1)):
            r["dataset"] = a.dataset
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
