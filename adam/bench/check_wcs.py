#!/usr/bin/env python3
"""Checks of the engine of the study's candidates (adam/bench/methods/_wcs.py) and of its ten method files.

Development data only (MNIST in the paper's setting, scikit-learn digits). One line PASS or FAIL per test; the exit
status is non-zero if a test fails. From the repository root, on one core:

    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/check_wcs.py [--tests T1,T2,T3,T4,T5,T6]

T1  saga_muon_rr against adam/bench/methods/saga_muon.py run with order "rr" (MNIST, seed 10, 6 passes).
T2  the engine (linear, iid, rank "full") against adam/bench/methods/cov_saga.py (digits, b = 16, seed 10, 6 passes);
    T2-rsi: the randomized subspace iteration of the sketch against numpy eigh (added to the specification).
T3  unbiasedness of the weighted estimators at a frozen table and iterate (digits, b = 16); T3-control: the same
    test rejects a biased estimator; T3-sys: the systematic counts of sys_q, deterministic (both added).
T4  accounting of the gradients and of the matrix passes (digits, b = 16).
T5  loop seconds per pass on MNIST (seed 10, 4 passes): indicative, not the timings of the protocol.
T6  every method file runs under `run.py one` on MNIST (3 passes) and decreases the gap.
All the numbers printed are numerical checks on development data.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BENCH)
sys.path.append(os.path.join(BENCH, "methods"))
import core  # noqa: E402
import run as harness  # noqa: E402
import _wcs  # noqa: E402

NEW = ("wp_saga_muon", "cs_saga", "wcs_polar_sysq", "wcs_polar_strat", "wcs_linear_strat", "cov32_saga",
       "cov32_saga_rr", "saga_muon_rr", "cov32_nus", "cov32_srg")
POLAR, LINEAR, RECIPE = {"lr": 0.08, "q": 0.75}, {"lr": 8.0, "delta": 1.0}, {"lr": 0.04, "q": 0.85}
# "reasonable" configurations on MNIST: the selections quoted in the design notes and in the harness README
CFG = {"saga": {"lr": 1.25}, "cov_saga": {"lr": 8.0, "delta": 1.6}, "saga_muon": RECIPE, "saga_muon_rr": RECIPE,
       "wp_saga_muon": POLAR, "wcs_polar_sysq": POLAR, "wcs_polar_strat": POLAR,
       "cs_saga": LINEAR, "wcs_linear_strat": LINEAR, "cov32_saga": LINEAR, "cov32_saga_rr": LINEAR,
       "cov32_nus": LINEAR, "cov32_srg": LINEAR}
FAILED = []
_PROB = {}


def verdict(name, ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {text}", flush=True)
    if not ok:
        FAILED.append(name)


def problem(dataset, b):
    if dataset not in _PROB:
        _PROB[dataset] = core.load_problem(dataset)
    _PROB[dataset].b = b
    return _PROB[dataset]


def go(prob, mod, cfg, passes, seed=10):
    """One run without early stop; returns the record of harness.execute (full precision under "_rec")."""
    return harness.execute(prob, mod, dict(cfg), seed, budget=passes, stop_gap=0.0)


def compare(ra, rb):
    """(same checkpoints, largest relative difference of the gaps) of two runs."""
    pa, pb = ra["_rec"].points, rb["_rec"].points
    same = len(pa) == len(pb) and all(x[0] == y[0] and x[4] == y[4] for x, y in zip(pa, pb))
    rel = max((abs(x[2] - y[2]) / abs(y[2]) for x, y in zip(pa, pb)), default=float("inf")) if same else float("inf")
    return same, rel


# ------------------------------------------------------------------ T1, T2: reproductions
def t1():
    prob = problem("mnist", 128)
    muon = harness.load_method("saga_muon")
    ref_mod = types.SimpleNamespace(SPEC=muon.SPEC, run=lambda p, cfg, seed, rec: core.saga_run(
        p, cfg, seed, rec, muon.step, b=p.b, order="rr", remean=cfg.get("remean", True)))
    new = harness.load_method("saga_muon_rr")
    ref = go(prob, ref_mod, RECIPE, 6)
    svd = go(prob, new, dict(RECIPE, _polar="svd"), 6)
    gram = go(prob, new, RECIPE, 6)
    s1, r1 = compare(svd, ref)
    s2, r2 = compare(gram, ref)
    k = len(ref["_rec"].points)
    last = ref["_rec"].points[-1]
    verdict("T1", s1 and s2 and r1 <= 1e-12 and r2 <= 1e-8,
            f"saga_muon_rr against saga_muon.step with order 'rr' (mnist, b = 128, cfg {RECIPE}, seed 10, 6 passes, "
            f"{k} checkpoints, {last[4]} updates, final gap {last[2]:.6e}): same passes and updates at every "
            f"checkpoint: {s1 and s2}; largest relative difference of the gaps {r1:.2e} with the SVD polar factor "
            f"(_polar = svd, required <= 1e-12) and {r2:.2e} with the Gram form (the method as declared, "
            f"required <= 1e-8)")


def t2():
    prob = problem("digits", 16)
    cfg = {"lr": 1.0, "delta": _wcs.delta_center(prob)}
    ref = go(prob, harness.load_method("cov_saga"), cfg, 6)
    new = go(prob, harness.load_method("cov32_saga"), dict(cfg, _rank="full"), 6)
    same, rel = compare(new, ref)
    last = ref["_rec"].points[-1]
    verdict("T2", same and rel < 1e-6 and last[2] < 1.0,
            f"engine (linear, iid, rank 'full') against cov_saga (digits, b = 16, lr = 1, delta = {cfg['delta']:.4g} "
            f"= 10 x mean eigenvalue, seed 10, 6 passes, {len(ref['_rec'].points)} checkpoints, final gap "
            f"{last[2]:.4e}): same passes and updates: {same}; largest relative difference of the gaps {rel:.2e} "
            f"(required < 1e-6); matrix passes {new['_rec'].points[-1][3]:g} both")
    # the randomized subspace iteration (used when d > 1024 only), forced on digits and compared with numpy eigh
    mets = []
    for limit in (_wcs.EIGH_MAX_D, 0):
        keep, _wcs.EIGH_MAX_D = _wcs.EIGH_MAX_D, limit
        try:
            mets.append(_wcs.Metric(prob, 8, 4000, np.random.default_rng(np.random.SeedSequence(10).spawn(2)[1])))
        finally:
            _wcs.EIGH_MAX_D = keep
    exact, ritz = mets[0].h, mets[1].h
    rel = np.abs(ritz - exact) / exact
    cos = float(np.linalg.svd(mets[0].V.T @ mets[1].V, compute_uv=False).min())
    verdict("T2-rsi", bool(np.all(ritz <= exact * (1 + 1e-12))) and rel[0] <= 1e-6 and rel.max() <= 0.1,
            f"randomized subspace iteration (oversampling 8, one power step; the path of d > 1024, forced here) "
            f"against numpy eigh on the digits sketch (rank 8, {mets[0].rows} rows): every Ritz value at or below the "
            f"exact eigenvalue; relative error {rel[0]:.1e} on the largest (required <= 1e-6), at most {rel.max():.1e} "
            f"on the eight (required <= 0.1); smallest cosine between the two subspaces {cos:.3f} (not a criterion)")


# ------------------------------------------------------------------ T3: unbiasedness at a frozen table and iterate
def t3_case(prob, D, exact, Qd, order, law_name, R, batches, seed, biased=False, moving=False):
    """Average of the data part of omega over `batches` batches (sys_q: over whole passes of the per-pass mean,
    weighted by the batch sizes). The K x d entries are tested as they are ("raw") and after a fixed rotation Qd of
    the feature side ("rotated": every entry then mixes all the features). Returns the fractions of raw and of
    rotated entries within 4 standard errors, the Frobenius ratio ||avg - exact||_F / sqrt(sum of the squared
    standard errors), the largest |z| of the rotated entries, the number of terms averaged and of batches.
    biased=True replaces the weights by 1 (negative control). moving=True multiplies, after every batch, the law's
    weights of the rows drawn by random factors in [1/4, 4] (the table moves, the estimator's target does not)."""
    n, b = prob.n, prob.b
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    law = _wcs.Law(prob, law_name, _wcs.Metric(prob, 0, 0, rng), R)
    smp = _wcs.Sampler(prob, seed, b, order, 0.5, rng, a=law.a)
    mover = np.random.default_rng(seed + 1000)
    s1, s2, r2, terms = np.zeros_like(exact), np.zeros_like(exact), np.zeros_like(exact), 0
    acc, done = np.zeros_like(exact), 0
    while done < batches or (order == "sys_q" and smp.ptr < n):
        idx, coef, nb = smp.next()
        if biased:
            coef = coef * (n * smp.q[idx])               # = the multiplicities: weights 1
        est = prob.backproject(D[idx] * coef[:, None], idx) / nb
        done += 1
        if moving:
            law.a[idx] *= np.exp(mover.uniform(-np.log(4.0), np.log(4.0), len(idx)))
        if order == "sys_q":
            acc += est * (nb / n)
            if smp.ptr < n:
                continue
            est, acc = acc, np.zeros_like(exact)
        s1 += est
        s2 += est * est
        r2 += (est @ Qd) ** 2
        terms += 1
    avg = s1 / terms
    out = []
    for mean, sq, target in ((avg, s2, exact), (avg @ Qd, r2, exact @ Qd)):
        se = np.sqrt(np.maximum(sq / terms - mean * mean, 0.0) / (terms - 1))
        err = np.abs(mean - target)
        pos = se > 0
        out.append((float(np.mean(err <= 4.0 * se)), float(np.linalg.norm(err) / np.linalg.norm(se)),
                    float(np.max(err[pos] / se[pos]))))
    return out[0][0], out[1][0], out[0][1], out[1][2], terms, done


def t3():
    prob = problem("digits", 16)
    n, K, d = prob.n, prob.K, prob.d
    g = np.random.default_rng(2026)
    W_table = 0.3 * g.standard_normal((K, d))
    W_now = W_table + 0.2 * g.standard_normal((K, d))
    Qd = np.linalg.qr(g.standard_normal((d, d)))[0]      # fixed rotation of the feature side
    R = prob.full_residuals(W_table)                     # the table, filled at one point
    D = prob.full_residuals(W_now) - R                   # cur_i - R_i at another point
    exact = prob.full_backproject(D) / n
    print(f"  T3 setting: digits (n = {n}, d = {d}, K = {K}), b = {prob.b}, alpha = 1/2, table at a random point, "
          f"iterate at another; exact value of norm {np.linalg.norm(exact):.4e}; {K * d} entries tested, raw and "
          "after a fixed random rotation of the feature side; standard errors from the spread of the terms "
          "averaged (independent terms assumed: conservative for the permutation half of 'strat')")
    N = 20000
    cases = [(o, lw, False) for o in ("iid_q", "strat", "sys_q") for lw in ("curv", "gradnorm")]
    cases += [("iid_q", "curv", True), ("sys_q", "curv", True)]
    ok_all, parts = True, []
    for k, (order, lw, moving) in enumerate(cases):
        raw, rot, frob, zmax, terms, done = t3_case(prob, D, exact, Qd, order, lw, R, N, seed=50 + k, moving=moving)
        # sys_q: the raw entries of a feature carried by a few rows are ill-posed (see the README): rotated decide
        ok = rot >= 0.99 and frob <= 4.0 and (raw >= 0.99 or order == "sys_q")
        ok_all &= ok
        unit = "passes" if order == "sys_q" else "batches"
        parts.append(f"{order}/{lw}{' (law moving)' if moving else ''}: {terms} {unit} ({done} batches), within 4 SE: "
                     f"{100 * raw:.1f} % of the raw entries and {100 * rot:.1f} % of the rotated ones (largest |z| "
                     f"{zmax:.2f}), Frobenius error / SE {frob:.2f}{'' if ok else ' <-- FAIL'}")
    verdict("T3", ok_all, "frozen table and iterate; required: >= 99 % of the entries within 4 standard errors "
            "(raw and rotated entries for iid_q and strat; rotated entries for sys_q, whose raw figure is printed "
            "only) and Frobenius error <= 4 x Frobenius norm of the standard errors (expected ratio about 1, below "
            "1 with permutations). " + "; ".join(parts))
    raw, rot, frob, zmax, terms, done = t3_case(prob, D, exact, Qd, "iid_q", "curv", R, N, seed=70, biased=True)
    verdict("T3-control", rot < 0.99 and frob > 4.0,
            f"negative control, iid_q/curv with the weights replaced by 1 ({terms} batches): the same test must "
            f"reject it: {100 * raw:.1f} % of the raw and {100 * rot:.1f} % of the rotated entries within 4 SE, "
            f"largest |z| {zmax:.1f}, Frobenius error / SE {frob:.1f}")
    # sys_q, deterministic: over a grid of the offset u, every row is drawn floor(n q_i) or ceil(n q_i) times and
    # n q_i times on average (a count is a step function of u with at most two jumps: midpoint rule exact to 1/M)
    rng = np.random.default_rng(3)
    law = _wcs.Law(prob, "curv", _wcs.Metric(prob, 0, 0, rng), R)
    smp = _wcs.Sampler(prob, 0, prob.b, "sys_q", 0.5, rng, a=law.a)
    smp._law(0.5)
    nq, M = n * smp.q, 2000
    total, in_range, all_n = np.zeros(n), True, True
    for m in range(M):
        c = np.bincount(smp._inverse((np.arange(n) + (m + 0.5) / M) / n), minlength=n)
        in_range &= bool(np.all((c >= np.floor(nq - 1e-9)) & (c <= np.ceil(nq + 1e-9))))
        all_n &= int(c.sum()) == n
        total += c
    dev = float(np.max(np.abs(total / M - nq)))
    verdict("T3-sys", in_range and all_n and dev <= 1.0 / M + 1e-9,
            f"systematic counts of sys_q/curv at the same table, {M} offsets u on a regular grid (deterministic): n "
            f"draws per pass: {all_n}; every count in {{floor(n q_i), ceil(n q_i)}}: {in_range}; largest |mean count "
            f"- n q_i| = {dev:.2e} (required <= 1/{M}); n q_i in [{nq.min():.3f}, {nq.max():.3f}]")


# ------------------------------------------------------------------ T4: accounting
def t4():
    prob = problem("digits", 16)
    n, K = prob.n, prob.K
    cases = [("cs_saga", dict(lr=1.0, delta=_wcs.delta_center(prob)), 0, n),
             ("cs_saga", dict(lr=1.0, delta=_wcs.delta_center(prob), _sketch_rows=500), 0, 500),
             ("cs_saga", dict(lr=1.0, delta=_wcs.delta_center(prob), _law="curv_xm", _sketch_rows=500), 32, 500),
             ("cov32_nus", dict(lr=1.0, delta=_wcs.delta_center(prob), _law="lip_m2", _rank=8), 8, n),
             ("wcs_polar_sysq", dict(lr=0.02, q=0.85, _sketch_rows=500), 0, 500),
             ("wcs_polar_strat", dict(lr=0.02, q=0.85), 0, n),
             ("wcs_linear_strat", dict(lr=1.0, delta=_wcs.delta_center(prob)), 0, n),
             ("wp_saga_muon", dict(lr=0.02, q=0.85, _sketch_rows=500), 0, 500),
             ("saga_muon_rr", dict(lr=0.02, q=0.85), 0, 0)]
    ok_all, parts = True, []
    for name, cfg, r_proj, rows in cases:
        log = {"calls": 0, "rows": 0, "distinct": True, "proj": 0.0}
        res0, proj0 = prob.residuals, prob.project

        def residuals(W, idx, log=log, res0=res0):
            log["calls"] += 1
            log["rows"] += len(idx)
            log["distinct"] &= len(np.unique(idx)) == len(idx)
            return res0(W, idx)

        def project(V, idx=None, log=log, proj0=proj0):
            log["proj"] += (n if idx is None else len(idx)) * V.shape[1] / (2.0 * K)
            return proj0(V, idx)

        prob.residuals, prob.project = residuals, project
        try:
            r = go(prob, harness.load_method(name), cfg, 3)
        finally:
            del prob.residuals, prob.project
        expect = n + log["rows"] + log["proj"]
        ok = (abs(prob.grads - expect) <= 1e-9 * expect and log["distinct"] and log["calls"] == r["updates"]
              and abs(prob.matrix - rows / n) <= 1e-12 and abs(log["proj"] - n * r_proj / (2.0 * K)) <= 1e-9
              and abs(_wcs.LAST["projection_gradients"] - log["proj"]) <= 1e-9)
        ok_all &= ok
        over = {k: v for k, v in cfg.items() if k.startswith("_")}
        parts.append(f"{name}{' ' + json.dumps(over) if over else ''}: {r['updates']} updates, grads {prob.grads:.1f} "
                     f"= {n} + {log['rows']} distinct + {log['proj']:.1f} projection (expected {expect:.1f}), "
                     f"matrix {prob.matrix:.6f} (expected {rows}/{n} = {rows / n:.6f}), "
                     f"mean batch charge {log['rows'] / max(r['updates'], 1):.2f}{'' if ok else ' <-- FAIL'}")
    verdict("T4", ok_all, f"accounting on digits (n = {n}, b = 16, 3 passes, seed 10): prob.grads = n + sum of "
            "the distinct indices requested + n r / (2 K) for a law that needs the projections, every residual "
            "call on distinct indices, prob.matrix = sketch rows / n. " + "; ".join(parts))


# ------------------------------------------------------------------ T5: seconds per pass
def t5():
    sys.path.insert(0, os.path.join(os.path.dirname(BENCH), "tools"))
    import hostlabel
    prob = problem("mnist", 128)
    rows, ok_all = [], True
    for name in ("saga", "cov_saga", "saga_muon") + NEW:
        r = go(prob, harness.load_method(name), CFG[name], 4)
        pts = r["_rec"].points
        i2 = next(i for i, p in enumerate(pts) if p[0] >= 2.0)
        spp = (pts[-1][1] - pts[i2][1]) / (pts[-1][0] - pts[i2][0])
        us = 1e6 * (pts[-1][1] - pts[i2][1]) / (pts[-1][4] - pts[i2][4])
        ok = r["status"] == "complete" and pts[-1][2] < 1.0
        ok_all &= ok
        rows.append(f"{name} {json.dumps(CFG[name])}: {spp:.3f} s/pass between passes 2 and 4 ({us:.0f} us/update), "
                    f"{pts[-1][1]:.2f} s for {pts[-1][0]:.2f} passes with the set-up, matrix passes {pts[-1][3]:.3g}, "
                    f"gap {pts[-1][2]:.3e}{'' if ok else ' <-- ' + r['status']}")
        print("  T5 " + rows[-1], flush=True)
    verdict("T5", ok_all, f"loop seconds on mnist (b = 128, seed 10, 4 passes, one run each, one BLAS thread, node "
            f"{hostlabel.label()}, {hostlabel.cpu()}, 1-minute load {os.getloadavg()[0]:.1f}; table mean recomputed "
            f"every {core.REMEAN_PASSES} passes): indicative only, not the protocol's timings; {len(rows)} methods "
            "ran and decreased the gap (lines above)")


# ------------------------------------------------------------------ T6: the command line
def t6():
    root = os.path.dirname(os.path.dirname(BENCH))
    ok_all, parts = True, []
    for name in NEW:
        cmd = [sys.executable, os.path.join("adam", "bench", "run.py"), "one", "--dataset", "mnist", "--method", name,
               "--cfg", json.dumps(CFG[name]), "--seed", "10", "--passes", "3"]
        p = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        gaps = []
        for line in p.stdout.splitlines():
            f = line.split()
            if len(f) == 5 and f[4].isdigit():
                gaps.append(float(f[2]))
        ok = p.returncode == 0 and len(gaps) >= 2 and np.isfinite(gaps[-1]) and gaps[-1] < gaps[0]
        ok_all &= ok
        parts.append(f"{name} {json.dumps(CFG[name])}: exit {p.returncode}, gap {gaps[0] if gaps else '?'} -> "
                     f"{gaps[-1] if gaps else '?'}{'' if ok else ' <-- FAIL ' + p.stderr.strip()[-300:]}")
    verdict("T6", ok_all, "python3 adam/bench/run.py one --dataset mnist --method NAME --cfg CFG --seed 10 --passes 3 "
            "(b = 128) exits with status 0 and ends below the initial gap: " + "; ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tests", default="T1,T2,T3,T4,T5,T6")
    args = ap.parse_args()
    todo = [t.strip().upper() for t in args.tests.split(",") if t.strip()]
    table = {"T1": t1, "T2": t2, "T3": t3, "T4": t4, "T5": t5, "T6": t6}
    for t in todo:
        table[t]()
    print(f"{len(FAILED)} failure(s)" + (": " + ", ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
