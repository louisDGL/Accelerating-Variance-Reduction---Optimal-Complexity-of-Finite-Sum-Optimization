#!/usr/bin/env python3
"""Critic of design "coord" (Adam study): reproduction, finer tuning of the strongest baselines, failure cases.

Uses the designer's harness adam/experiments/proto_coord.py read-only (imported, never modified): same model, same
loop `run`, same estimator, same families and tuning protocol `tune`. What is added here:

  repro     MNIST (b = 128): B default (`SAGA-Rprop-pass-u [default]`) and the designer's selected configurations of
            Adam(0.7,0.7)-cool, cov-SAGA, SAGA-Muon, rerun on the report seeds 10-14 (independent batches and
            permutation), 40 passes.
  finer     MNIST (b = 128): one step further on the tuning of the strongest baselines. Grid of 5 x 5 around the
            designer's selection (step x {2^-1/2, 2^-1/4, 1, 2^1/4, 2^1/2}; q or delta on a finer axis that extends
            past the designer's grid edge), tuning seeds 0, 1 only, 40 passes; two selection rules: the designer's
            (median gap after 16 passes) and passes to 1e-6 (median over the tuning seeds, ties broken by the gap at
            40 passes; this is the information that was available when B's defaults were screened). Every
            selected configuration is then confirmed on the report seeds 10-14.
  rotmnist  MNIST with rotated features (X -> X Q^T, Q Haar orthogonal, seed 0; F and F* are unchanged because
            W -> W Q^T is an isometry): B default against Adam(0.7,0.7)-cool and cov-SAGA tuned by the designer's
            own protocol (`tune`, selection after 16 passes), report seeds, 65 passes.
  batch     MNIST with b = 32 and b = 512 (F unchanged): same comparison, designer's protocol.
  lam       MNIST with lam = 1e-3 and 1e-5 (reference: best of L-BFGS and 150 passes of cov-SAGA): same comparison,
            designer's protocol, 80 passes.
  digits    sklearn digits, 200 passes: Adam(0.7,0.7)-cool, SAGA-Muon and cov-SAGA retuned by the designer's protocol
            with the secondary axis extended past the designer's grid edge (q up to 0.95, delta down to 0.0026).
  trace     B default on MNIST and rotated MNIST (seed 10, iid, 20 passes): agreement rate and eta along the run.
  lam5x     MNIST, lam = 1e-5: baselines retuned with the secondary axis extended (selection after 40 passes).
  softseed  the paper's softmax instance (rotated and axis-aligned) with other instance draws (seeds 1, 2):
            B default against Adam(0.7,0.7)-cool, cov-SAGA, SAGA-Muon tuned by `tune` (selection after 60 passes),
            300 passes.

Usage (repository root; heavy parts through adam/tools/cluster.py):
  python3 adam/experiments/critic_coord.py repro|finer|rotmnist|batch|softseed --out /tmp/.../part.json
  python3 adam/experiments/critic_coord.py report PART.json ...        # prints the numbers
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proto_coord as P  # noqa: E402  (designer's harness, read-only)

SEEDS, TUNE_SEEDS = P.SEEDS, P.TUNE_SEEDS
B_DEFAULT = dict(P.PPROPU_DEFAULT)
SEL_MNIST = {   # designer's selections on MNIST, read from adam/results/proto_coord.json (bench/mnist/confirm)
    ("Adam(0.7,0.7)-cool", "iid"): dict(kind="adam", b1=0.7, b2=0.7, lr=0.012806532817122863, q=0.75),
    ("Adam(0.7,0.7)-cool", "perm"): dict(kind="adam", b1=0.7, b2=0.7, lr=0.05122613126849145, q=0.65),
    ("cov-SAGA", "iid"): dict(kind="cov", lr=8.0, delta=0.042),
    ("cov-SAGA", "perm"): dict(kind="cov", lr=11.313708498984761, delta=0.042),
    ("SAGA-Muon", "iid"): dict(kind="polar", lr=0.04527793099237818, q=0.85),
    ("SAGA-Muon", "perm"): dict(kind="polar", lr=0.5122613126849145, q=0.65),
}


def fill(X, y, K, lam, b, metric, fref, Wstar=None, name="custom"):
    """Same fields as proto_coord.setup."""
    n, d = X.shape
    G = P.G
    G.clear()
    G.update(X=X, y=y, K=K, lam=lam, b=b, metric=metric, name=name, n=n, d=d, fref=fref, Wstar=Wstar,
             ref_grad=float("nan"))
    if Wstar is not None:
        G["dist0"] = float(np.vdot(Wstar, Wstar))
    G["X2"] = X * X
    G["s2"] = G["X2"].mean(axis=0)
    C = np.eye(K) - np.full((K, K), 1.0 / K)
    G["Q"] = np.linalg.qr(C[:, :K - 1])[0]
    h, V = np.linalg.eigh((X.T @ X) / n)
    G["cov_eig"] = (np.maximum(h, 0.0), V)
    G["lmax"] = float(h.max())
    pos = G["s2"] > 0
    G["smed"] = float(np.sqrt(np.median(G["s2"][pos])))
    G["setup"] = dict(n=n, d=d, K=K, lam=lam, b=b, metric=metric, fref=fref, reference_gradient_norm=float("nan"),
                      covariance_seconds=0.0, eigh_seconds=0.0, second_moment_seconds=0.0, lmax=G["lmax"])


def mnist(rotate=False, b=128):
    P.setup("mnist")
    if not rotate and b == 128:
        return
    X, y = P.G["X"], P.G["y"]
    if rotate:
        Q, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((X.shape[1], X.shape[1])))
        X = X @ Q.T
    fill(X, y, 10, 1e-4, b, "gap", P.MNIST_FREF, name=f"mnist{'-rot' if rotate else ''}-b{b}")


def soft(seed, rotate):
    X, y, lam = P.make_softmax(200, 40, 8, 1e4, 2.0, seed, rotate=rotate)
    Ws, fs, gn = P.newton_reference(X, y, 8, lam)
    fill(X, y, 8, lam, 16, "dist", fs, Wstar=Ws, name=f"soft-{'cond' if rotate else 'axis'}-s{seed}")
    P.G["ref_grad"] = gn


def summ(runs):
    out = {}
    for t in (1e-3, 1e-6):
        hits = [P.pass_to(r["points"], t) for r in runs]
        ok = [h for h in hits if h is not None]
        out[f"{t:g}"] = dict(median=float(np.median(ok)) if len(ok) == len(runs) else None, reached=len(ok),
                             per_seed=[None if h is None else round(h, 2) for h in hits])
    out["final_median"] = float(np.median([r["final"] for r in runs]))
    return out


def confirm(pool, rows, passes):
    """rows: list of (label, sampling, cfg). Runs the report seeds; returns {label|sampling: summary}."""
    tasks = [(c, s, passes, sp, True) for _, sp, c in rows for s in SEEDS]
    out = pool.map(P.run, tasks, chunksize=1)
    res = {}
    for i, (lab, sp, c) in enumerate(rows):
        sm = summ(out[i * len(SEEDS):(i + 1) * len(SEEDS)])
        sm["cfg"] = c
        res[f"{lab}|{sp}"] = sm
        print(f"[confirm] {P.G['name']} {sp:4s} {lab:34s} 1e-6: {sm['1e-06']['median']} ({sm['1e-06']['reached']}/5) "
              f"{sm['1e-06']['per_seed']}  1e-3: {sm['0.001']['median']}  final {sm['final_median']:.2g}", flush=True)
    return res


def gap_at(r, p):
    return next((q[1] for q in r["points"] if q[0] >= p), r["final"])


def finer_grid(base, axis2, vals2):
    return [dict(base, lr=float(base["lr"] * 2.0 ** (k / 4)), **{axis2: v}) for k in (-2, -1, 0, 1, 2) for v in vals2]


def exp_repro(args):
    mnist()
    rows = [("B default", sp, B_DEFAULT) for sp in ("iid", "perm")]
    rows += [(f"{nm} (designer's selection)", sp, c) for (nm, sp), c in SEL_MNIST.items()]
    with P.make_pool(args.workers) as pool:
        res = confirm(pool, rows, 40)
    P.save(args.out, {"exp": "repro", "confirm": res})


def exp_finer(args):
    mnist()
    grids = {
        ("Adam(0.7,0.7)-cool", "iid"): finer_grid(SEL_MNIST[("Adam(0.7,0.7)-cool", "iid")], "q", (0.65, 0.7, 0.75, 0.8, 0.85)),
        ("Adam(0.7,0.7)-cool", "perm"): finer_grid(SEL_MNIST[("Adam(0.7,0.7)-cool", "perm")], "q", (0.5, 0.55, 0.6, 0.65, 0.7)),
        ("SAGA-Muon", "iid"): finer_grid(SEL_MNIST[("SAGA-Muon", "iid")], "q", (0.75, 0.8, 0.85, 0.88, 0.91)),
        ("SAGA-Muon", "perm"): finer_grid(SEL_MNIST[("SAGA-Muon", "perm")], "q", (0.5, 0.55, 0.6, 0.65, 0.7)),
        ("cov-SAGA", "iid"): finer_grid(SEL_MNIST[("cov-SAGA", "iid")], "delta", (0.015, 0.021, 0.03, 0.042, 0.06)),
        ("cov-SAGA", "perm"): finer_grid(SEL_MNIST[("cov-SAGA", "perm")], "delta", (0.015, 0.021, 0.03, 0.042, 0.06)),
    }
    # B's own variants around its default, scored the same way (for the record of the forking paths)
    grids[("B (grid around default)", "iid")] = [dict(B_DEFAULT, T=T, down=dn) for T in (0.125, 0.25, 0.5)
                                                 for dn in (0.4, 0.45, 0.5, 0.55, 0.6)]
    grids[("B (grid around default)", "perm")] = grids[("B (grid around default)", "iid")]
    tasks, index = [], []
    for (nm, sp), cfgs in grids.items():
        for c in cfgs:
            for s in TUNE_SEEDS:
                tasks.append((c, s, 40, sp, True))
                index.append((nm, sp, P.key(c)))
    with P.make_pool(args.workers) as pool:
        out = pool.map(P.run, tasks, chunksize=1)
        score = {}
        for (nm, sp, k), r in zip(index, out):
            score.setdefault((nm, sp), {}).setdefault(k, []).append(r)
        sel_rows, tune_rec = [("B default", sp, B_DEFAULT) for sp in ("iid", "perm")], {}
        sel_rows += [(f"{nm} (designer's selection)", sp, c) for (nm, sp), c in SEL_MNIST.items()]
        for (nm, sp), d in score.items():
            recs = []
            for k, rr in d.items():
                hits = [P.pass_to(r["points"], 1e-6) for r in rr]
                p6 = float(np.median([np.inf if h is None else h for h in hits]))
                recs.append(dict(cfg=json.loads(k), gap16=float(np.median([gap_at(r, 16) for r in rr])), p6=p6,
                                 final=float(np.median([r["final"] for r in rr]))))
            by16 = min(recs, key=lambda z: z["gap16"])
            byp6 = min(recs, key=lambda z: (z["p6"], z["final"]))
            tune_rec[f"{nm}|{sp}"] = dict(n=len(recs), by16=by16, byp6=byp6,
                                          grid=[[r["cfg"].get("lr", 0), r["cfg"].get("q", r["cfg"].get("delta",
                                                 r["cfg"].get("down"))), r["cfg"].get("T"), r["gap16"], r["p6"],
                                                 r["final"]] for r in recs])
            print(f"[finer] {sp:4s} {nm:26s} {len(recs)} cfgs; by 16-pass gap: {json.dumps(by16['cfg'])} "
                  f"gap16 {by16['gap16']:.3g} p6 {by16['p6']}; by passes to 1e-6: {json.dumps(byp6['cfg'])} "
                  f"p6 {byp6['p6']} final {byp6['final']:.3g}", flush=True)
            sel_rows.append((f"{nm} finer, 16-pass rule", sp, by16["cfg"]))
            if P.key(byp6["cfg"]) != P.key(by16["cfg"]):
                sel_rows.append((f"{nm} finer, 1e-6 rule", sp, byp6["cfg"]))
        res = confirm(pool, sel_rows, 40)
    P.save(args.out, {"exp": "finer", "tuning": tune_rec, "confirm": res})


def tuned_vs_default(pool, names, samplings, tp, passes):
    F = P.families()
    rows, rec = [], {}
    for sp in samplings:
        rows.append(("B default", sp, dict(B_DEFAULT)))
        for nm in names:
            best, r = P.tune(pool, nm, F[nm], sp, tp)
            rec[f"{nm}|{sp}"] = dict(selected=best, configurations=r["configurations"], edge=r["edge"],
                                     score=r["selected_score"])
            print(f"[tune] {P.G['name']} {sp:4s} {nm:22s} {r['configurations']} cfgs {json.dumps(best)} "
                  f"score {r['selected_score']:.3g}{' EDGE' if r['edge'] else ''}", flush=True)
            rows.append((nm + " (tuned)", sp, best))
    return confirm(pool, rows, passes), rec


def exp_rotmnist(args):
    mnist(rotate=True)
    with P.make_pool(args.workers) as pool:
        res, rec = tuned_vs_default(pool, ["Adam(0.7,0.7)-cool", "cov-SAGA"], ("iid", "perm"), 16, 65)
    P.save(args.out, {"exp": "rotmnist", "confirm": res, "tuning": rec})


def exp_batch(args):
    out = {}
    for b in [int(v) for v in args.bs.split(",")]:
        mnist(b=b)
        with P.make_pool(args.workers) as pool:
            res, rec = tuned_vs_default(pool, ["Adam(0.7,0.7)-cool", "cov-SAGA"], ("iid",), 16, 65)
        out[f"b{b}"] = dict(confirm=res, tuning=rec)
    P.save(args.out, {"exp": "batch", "runs": out})


def mnist_lam(lam):
    """MNIST with another ridge weight; reference = best of L-BFGS (scipy, 2000 iterations) and 150 passes of the
    designer's cov-SAGA selection, both from W_0 = 0."""
    from scipy.optimize import minimize
    P.setup("mnist")
    X, y = P.G["X"], P.G["y"]
    K, d = 10, X.shape[1]
    fun = lambda w: (lambda f_g: (f_g[0], f_g[1].ravel()))(P.value_grad(w.reshape(K, d), X, y, lam)[:2])
    r = minimize(fun, np.zeros(K * d), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=2000, maxcor=50, gtol=1e-13, ftol=1e-16))
    f_lbfgs, g_lbfgs = float(r.fun), float(np.linalg.norm(r.jac))
    fill(X, y, K, lam, 128, "gap", 0.0, name=f"mnist-lam{lam:g}")
    rr = P.run((dict(SEL_MNIST[("cov-SAGA", "iid")]), 0, 150, "iid", False))
    W = np.zeros((K, d))
    f_cov = rr["final"]                          # metric = objective - 0 = objective
    P.G["fref"] = min(f_lbfgs, f_cov)
    P.G["setup"]["fref"] = P.G["fref"]
    print(f"[ref] lam {lam:g}: L-BFGS F {f_lbfgs:.15g} |grad| {g_lbfgs:.2e} ({r.nit} it); cov-SAGA 150 passes "
          f"F {f_cov:.15g}; F_ref {P.G['fref']:.15g}", flush=True)
    return dict(f_lbfgs=f_lbfgs, g_lbfgs=g_lbfgs, nit=int(r.nit), f_cov=f_cov)


def exp_lam(args):
    out = {}
    for lam in [float(v) for v in args.lams.split(",")]:
        ref = mnist_lam(lam)
        with P.make_pool(args.workers) as pool:
            res, rec = tuned_vs_default(pool, ["Adam(0.7,0.7)-cool", "cov-SAGA"], ("iid",), 16, 80)
        out[f"lam{lam:g}"] = dict(confirm=res, tuning=rec, reference=ref)
    P.save(args.out, {"exp": "lam", "runs": out})


def exp_digits(args):
    """digits (200 passes): the designer's selections of Adam(0.7,0.7)-cool (q = 0.85 = top of its q grid) and
    cov-SAGA (delta = 0.0105 = bottom of its grid) sit at grid edges; tune them again with the designer's protocol
    (`tune`, selection after 60 passes) on the secondary axis extended one step past the edge."""
    P.setup("digits")
    F = P.families()
    F["Adam(0.7,0.7)-cool"]["sec"] = ("q", (0.85, 0.9, 0.95))
    F["SAGA-Muon"]["sec"] = ("q", (0.85, 0.9, 0.95))
    F["cov-SAGA"]["sec"] = ("delta", (0.0026, 0.0053, 0.0105))
    rows, rec = [], {}
    with P.make_pool(args.workers) as pool:
        for sp in ("iid", "perm"):
            rows.append(("B default", sp, dict(B_DEFAULT)))
            for nm in ("Adam(0.7,0.7)-cool", "SAGA-Muon", "cov-SAGA"):
                best, r = P.tune(pool, nm, F[nm], sp, 60)
                rec[f"{nm}|{sp}"] = dict(selected=best, configurations=r["configurations"], edge=r["edge"],
                                         score=r["selected_score"])
                print(f"[tune] digits {sp:4s} {nm:22s} {r['configurations']} cfgs {json.dumps(best)} "
                      f"score {r['selected_score']:.3g}{' EDGE' if r['edge'] else ''}", flush=True)
                rows.append((nm + " (extended grid)", sp, best))
        res = confirm(pool, rows, 200)
    P.save(args.out, {"exp": "digits", "confirm": res, "tuning": rec})


def exp_trace(args):
    """Why B fails on rotated MNIST: agreement rate f at the checks and the scalar eta along the run (seed 10, iid),
    next to the same trace on the original MNIST."""
    out = {}
    for rot in (False, True):
        mnist(rotate=rot)
        r = P.run((dict(B_DEFAULT, trace=1), 10, 20, "iid", True))
        rows = [[round(t[0], 1)] + [float(f"{v:.3g}") for v in t[1:]] for t in r["trace"]]
        out["rotated" if rot else "original"] = rows
        print(f"== {'rotated' if rot else 'original'} MNIST, B default, seed 10, iid: passes, gap, agreement, eta")
        for t in rows:
            print("   " + "  ".join(f"{v:9.3g}" for v in t), flush=True)
    P.save(args.out, {"exp": "trace", "traces": out})


def exp_lam5x(args):
    """MNIST, lam = 1e-5 (F_ref = 0.234081502485926: L-BFGS of `lam`, |grad| 1.3e-8): the `lam` run selected
    Adam(0.7,0.7)-cool at q = 0.85 (top of its grid) and cov-SAGA at delta = 0.0105 (bottom); retune with the
    secondary axis extended past the edge, selection after 40 passes (the target needs more than 65), 80 passes."""
    P.setup("mnist")
    fill(P.G["X"], P.G["y"], 10, 1e-5, 128, "gap", 0.234081502485926, name="mnist-lam1e-05-ext")
    F = P.families()
    F["Adam(0.7,0.7)-cool"]["sec"] = ("q", (0.85, 0.9, 0.95))
    F["SAGA-Muon"]["sec"] = ("q", (0.85, 0.9, 0.95))
    F["cov-SAGA"]["sec"] = ("delta", (0.0026, 0.0053, 0.0105))
    rows, rec = [("B default", "iid", dict(B_DEFAULT))], {}
    with P.make_pool(args.workers) as pool:
        for nm in ("Adam(0.7,0.7)-cool", "SAGA-Muon", "cov-SAGA"):
            best, r = P.tune(pool, nm, F[nm], "iid", 40)
            rec[nm] = dict(selected=best, configurations=r["configurations"], edge=r["edge"], score=r["selected_score"])
            print(f"[tune] lam1e-5 iid {nm:22s} {r['configurations']} cfgs {json.dumps(best)} "
                  f"score {r['selected_score']:.3g}{' EDGE' if r['edge'] else ''}", flush=True)
            rows.append((nm + " (extended grid)", "iid", best))
        res = confirm(pool, rows, 80)
    P.save(args.out, {"exp": "lam5x", "confirm": res, "tuning": rec})


def exp_softseed(args):
    out = {}
    for seed in (1, 2):
        for rot in (True, False):
            soft(seed, rot)
            with P.make_pool(args.workers) as pool:
                res, rec = tuned_vs_default(pool, ["Adam(0.7,0.7)-cool", "cov-SAGA", "SAGA-Muon"], ("iid",), 60, 300)
            out[P.G["name"]] = dict(confirm=res, tuning=rec)
    P.save(args.out, {"exp": "softseed", "runs": out})


def report(args):
    for p in args.parts:
        d = json.loads(Path(p).read_text())
        blocks = [(d["exp"], d)] if "confirm" in d else [(f"{d['exp']} {k}", v) for k, v in d["runs"].items()]
        for name, blk in blocks:
            print(f"\n== {name}")
            for lab, sm in blk["confirm"].items():
                print(f"  {lab:50s} 1e-6: {sm['1e-06']['median']} ({sm['1e-06']['reached']}/5) "
                      f"{sm['1e-06']['per_seed']}  1e-3: {sm['0.001']['median']}  final {sm['final_median']:.2g}  "
                      f"{json.dumps({k: v for k, v in sm['cfg'].items() if k not in ('kind', 'scope', 'dir')})}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("repro", "finer", "rotmnist", "batch", "softseed", "lam", "digits", "trace", "lam5x", "report"))
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", default="/tmp/adam-study/critic-coord/part.json")
    ap.add_argument("--bs", default="32,512")
    ap.add_argument("--lams", default="1e-3,1e-5")
    args = ap.parse_args()
    t0 = time.perf_counter()
    {"repro": exp_repro, "finer": exp_finer, "rotmnist": exp_rotmnist, "batch": exp_batch,
     "softseed": exp_softseed, "lam": exp_lam, "digits": exp_digits, "trace": exp_trace, "lam5x": exp_lam5x, "report": report}[args.cmd](args)
    print(f"seconds {time.perf_counter() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
