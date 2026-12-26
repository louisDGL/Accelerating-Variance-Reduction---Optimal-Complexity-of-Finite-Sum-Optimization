"""Numbers of the figure "why the step may grow" (make_fig_growing.py), kept in fig_growing.json next to it.

Problem: an opened subsample of adam/recognized (function `subsample` of adam_star.py, prepared as the tasks of the final test), ridge 1/n. Rule of the choice: among the
opened subsamples of 4,000 rows with more than two classes, those on which tuned Adam reaches 1e-6 within 100 passes (letter, 90 passes; optdigits, 96); of these two, the less favourable to RampSAGA at both gaps: letter (cc18_6). Seeds 10 to 19, the reporting seeds of the study.
  ramp      RampSAGA, the reference program adam/recognized/grit_ref.py, unchanged; its state is read at the end of every pass (local variables of the generator)
  const     the same program with ONE line replaced: from pass 2 on the step is constant, eta = c / (mean curvature at the end of the first pass); own step of a row = its drift step (Point-SAGA with
            the visits, the metric, the first pass and the average of RampSAGA) ["saga"], or cut as in RampSAGA ["cut"]; c on a grid of ratio sqrt(2); the best c is chosen on the same ten seeds
            (this favours the constant step)
  adam      tuned Adam: the configurations chosen by adam_star.py for this problem at the gaps 1e-3 and 1e-6 (thousands of configurations, seeds 0 to 6), run again here on the reporting seeds
Table error of a pass: root mean square over the rows of |r_i - r_i*| |x_i|_P, r_i the stored residual and r_i* the residual at the minimizer (computed by Newton's method).

Two ridges: 1/n (the main one of the study) and 1e-2/n (no Adam there). Every curve: median, least and largest value over the ten seeds.

  python3 data_growing.py --repo REPOSITORY --adam FILE [--problem cc18_6@4000] [--procs 8]        FILE: json {"0.001": configuration, "1e-06": configuration}, or fig_growing.json itself, which keeps them
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import argparse, importlib.util, json, sys, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); G = {}
LINE = 'eta = min(o["growth"] * (c + T - 1) / Lbar, lim(Lbar)) if Lbar > 0 else 0.0'
SEEDS = list(range(10, 20))


def setup(repo):
    sys.path[:0] = [os.path.join(repo, "adam", x) for x in ("recognized", "tools", "bench")]
    src = open(os.path.join(repo, "adam", "recognized", "grit_ref.py")).read(); assert src.count(LINE) == 1
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("grit_const", None))
    exec(compile(src.replace(LINE, 'eta = o["step"](T, Lbar)'), "grit_const", "exec"), m.__dict__)
    import grit_ref
    return grit_ref, m


def softmax(Z):
    Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)


def newton(p):
    """The minimizer, by Newton's method with the full Hessian and halved steps."""
    X, y, n, d, K = p._X, np.asarray(p._y), p.n, p.d, p.K; W = np.zeros((K, d)); E = np.eye(K)[y]
    for _ in range(60):
        P = softmax(X @ W.T); g = (P - E).T @ X / n + p.lam * W; H = np.zeros((K * d, K * d))
        for a in range(K):
            for b in range(a, K):
                B = (X * (P[:, a] * ((a == b) - P[:, b]))[:, None]).T @ X / n; H[a * d:a * d + d, b * d:b * d + d] = B; H[b * d:b * d + d, a * d:a * d + d] = B
        S = np.linalg.solve(H + p.lam * np.eye(K * d), g.ravel()).reshape(K, d); t, f = 1.0, p.objective(W)
        while p.objective(W - t * S) > f + 1e-14 * abs(f) and t > 1e-4: t /= 2
        W = W - t * S
        if np.linalg.norm(g) < 1e-13: break
    return W, float(np.linalg.norm(g))


def gap(W): p = G["p"]; return float((p.objective(W) - p.fref) / (p.f0 - p.fref))


def one(job):
    kind, seed, c, budget, stop = job; p = G["p"]; X, y, n = p._X, np.asarray(p._y), p.n; ref, const = G["mods"]; t0 = time.time(); info = {}; box = {}
    if kind == "ramp": gen = ref.steps(X, y, p.K, p.lam, ref.stream(seed), None, info)
    else:
        def step(T, Lbar): box.setdefault("unit", Lbar); return c / box["unit"]
        cfg = {"step": step}
        if kind == "saga": cfg["cut"] = 0.0
        gen = const.steps(X, y, p.K, p.lam, const.stream(seed), cfg, info)
    grid = G["grid"]; i = 0; curve, ends, units = [], [], []; last = 1; Rs, ahead = G["R"], min(64, n)
    def end(f, T):                                                              # state at the end of pass T, before the next one begins
        P = info["metrics"][-1]; x2 = (P.times(X) * X).sum(1); e = ((f["r"] - Rs) ** 2).sum(1) @ x2 / n; D = f["W"] - G["W"]
        ends.append([T, box["t"], float(np.sqrt(e)), float(P.distance(D)), float((P.distance(f["A"] - G["W"]))), gap(f["A"]), float((f["L"]).mean())])
    with np.errstate(all="ignore"):
        for t, A in gen:
            f = gen.gi_frame.f_locals; T = f["T"] if "T" in f else 1; q = (t + ahead) / n
            if T == 1 and f["m"] + f["size"] == n and t == n: box["t"] = t; box["first"] = (f["r"].copy(), f["W"].copy(), f["A"].copy(), t)
            if T > last:
                b = box["prev"]                                                 # first block of a new pass: the state kept at the end of the last one
                x = dict(zip(("r", "W", "A", "L"), b)); end(x, last); last = T; units.append(float(f["eta"] * f["Lbar"]))
            if T >= 1 and G["pass_end"](f, T, t, box): box["prev"] = tuple(f[k].copy() for k in ("r", "W", "A", "L")); box["t"] = t
            if i < len(grid) and q >= grid[i] - 1e-12:
                v = gap(A); curve.append([q, v])
                while i < len(grid) and grid[i] <= q + 1e-12: i += 1
                if not np.isfinite(v) or v <= stop or q >= budget: break
    return {"kind": kind, "seed": seed, "c": c, "curve": curve, "ends": ends, "units": units, "steps": [[int(a), float(b)] for a, b in info["steps"] if a >= n], "first": [[int(a), float(b)] for a, b in info["steps"] if a < n],
            "unit": box.get("unit"), "seconds": time.time() - t0}


def pass_end(f, T, t, box):
    """True at the last block of a pass: the number of visits made since its start is N."""
    if T == 1: return t == G["p"].n
    if box.get("T") != T: box["T"], box["start"] = T, box["t"]
    return t - box["start"] == f["N"]


def adam_run(job):
    target, cfg, seed, budget, stop = job; import adam_star; p = G["p"]; out = []
    class Rec:
        _grid, _limit, status, stop, updates, points = [int(np.ceil(g * p.n)) for g in G["grid"] if g <= budget], int(budget * p.n), "complete", False, 0, [[0, 0, np.inf]]
        def note_memory(s, m): pass
        def after_update(s, w):
            v = gap(w); out.append([p.grads / p.n, v]); s.points.append([0, 0, v]); s.stop = v <= stop
    t0 = time.time(); adam_star.run(p, cfg, seed, Rec()); return {"kind": "adam", "target": target, "seed": seed, "curve": out, "seconds": time.time() - t0}


def chosen(f):
    """The configurations of Adam: a file of its own, or fig_growing.json, which keeps them."""
    d = json.load(open(f)); return {k[5:]: v["cfg"] for k, v in d["ridges"]["1"].items() if k.startswith("adam_")} if "ridges" in d else d


def setup_problem(name, ridge):
    import adam_star; p = G["p"] = adam_star.get_problem(name, "main"); p.lam *= ridge; G["W"], g = newton(p); G["pass_end"] = pass_end
    if ridge != 1: p.set_reference(p.objective(G["W"]), g * g / (2 * p.lam))
    G["R"] = softmax(p._X @ G["W"].T) - np.eye(p.K)[np.asarray(p._y)]
    print(name, "ridge", ridge, "/ n; n", p.n, "d", p.d, "K", p.K, "| gradient at the minimizer %.1e, gap there %.1e" % (g, gap(G["W"])), flush=True); return p


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--repo", required=True); a.add_argument("--problem", default="cc18_6@4000"); a.add_argument("--adam", required=True); a.add_argument("--procs", type=int, default=8)
    a.add_argument("--budget", type=float, default=16); a.add_argument("--out", default=os.path.join(HERE, "fig_growing.json")); a = a.parse_args(); G["mods"] = setup(a.repo)
    hit = lambda r, t: next((q for q, v in r["curve"] if v <= t), np.inf); med = lambda R, t: float(np.median([hit(r, t) for r in R])); num = lambda x: x if np.isfinite(x) else None
    G["grid"] = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, 101)); T3 = (1e-2, 1e-3, 1e-6); out = {"problem": a.problem, "seeds": SEEDS, "ridges": {}}
    def curves(R):                                                              # median, least and largest gap over the seeds at the checkpoints that all of them passed
        m = min(len(r["curve"]) for r in R); C = np.array([r["curve"][:m] for r in R]); return {"reads": np.median(C[:, :, 0], 0).tolist(), "median": np.median(C[:, :, 1], 0).tolist(), "low": C[:, :, 1].min(0).tolist(), "high": C[:, :, 1].max(0).tolist()}
    def states(R):                                                              # per pass T = 1, 2, ...: step of the pass (alone and times the mean curvature at its start; from pass 2 on), table error at its end, distances of the last point and of the average
        m = min(len(r["ends"]) for r in R); E = np.array([r["ends"][:m] for r in R]); S = np.array([[r["steps"][T][1] if T else r["first"][-1][1] for T in range(m)] for r in R]); U = np.array([r["units"][:m - 1] for r in R])
        S[:, 1:] = np.array([[r["steps"][T][1] for T in range(1, m)] for r in R]); q = lambda x: {"median": np.nanmedian(x, 0).tolist(), "low": np.nanmin(x, 0).tolist(), "high": np.nanmax(x, 0).tolist()}
        with np.errstate(all="ignore"): return {"pass": E[0, :, 0].tolist(), "visits": np.median(E[:, :, 1], 0).tolist(), "unit_step": q(U), "error": q(E[:, :, 2]), "enters": q(S[:, 1:] * E[:, :-1, 2]), "distance": q(E[:, :, 3])}
    for ridge, grid in ((1.0, [2 ** (k / 2) for k in range(-4, 4)]), (0.01, [2 ** (k / 2) for k in range(-2, 6)])):
        p = setup_problem(a.problem, ridge); o = out["ridges"]["%g" % ridge] = {"n": p.n, "d": p.d, "K": p.K, "lam": p.lam, "sweep": {}}
        with get_context("fork").Pool(a.procs) as pool:
            res = pool.map(one, [("ramp", s, None, a.budget if ridge == 1 else 20, 0.0) for s in SEEDS] + [(k, s, c, 40, 9e-7) for c in grid[::-1] for k in ("cut", "saga") for s in SEEDS], chunksize=1)
            R = [r for r in res if r["kind"] == "ramp"]; o["ramp"] = {**curves(R), **states(R), "hits": {"%g" % t: [num(hit(r, t)) for r in R] for t in T3}}; print("ramp", [med(R, t) for t in T3], flush=True)
            for k in ("cut", "saga"):
                S = {c: [med([r for r in res if r["kind"] == k and r["c"] == c], t) for t in T3] for c in grid}; o["sweep"][k] = {"%.4g" % c: [num(x) for x in v] for c, v in S.items()}
                best = min(grid, key=lambda c: (S[c][2], S[c][1], c)); o["best_" + k] = best; print(k, "best", best, {round(c, 3): v for c, v in S.items()}, flush=True)
                R = pool.map(one, [(k, s, best, a.budget if ridge == 1 else 20, 0.0) for s in SEEDS], chunksize=1); o["const_" + k] = {"c": best, **curves(R), **states(R), "hits": {"%g" % t: [num(hit(r, t)) for r in R] for t in T3}}
            if ridge == 1:
                for t, cfg in chosen(a.adam).items():
                    R = pool.map(adam_run, [(t, cfg, s, 100, 0.0) for s in SEEDS], chunksize=1); o["adam_" + t] = {"cfg": cfg, **curves(R), "hits": {"%g" % x: [num(hit(r, x)) for r in R] for x in T3}}; print("adam", t, [med(R, x) for x in T3], flush=True)
    json.dump(out, open(a.out, "w")); print("file", os.path.getsize(a.out), "bytes")
