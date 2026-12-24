"""Quick runs of the lineage thinned: python3 work/thexp.py <spec.json> [budget]
spec: {"runs": [[dataset, seed, lr, label, {options}, engine], ...]}; one run each, seeds below 10.
Cost = passes + matrix passes at the crossing of 1e-6 and 1e-9, interpolated log-linearly between checkpoints 0.25
pass apart (finer than the registered grid; not a registered figure)."""
import os, sys, json, time, math, importlib
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import multiprocessing as mp
import numpy as np
import core
core.checkpoint_grid = lambda budget: [0.5 + 0.25 * i for i in range(int(4 * budget) - 1)]
spec = json.load(open(sys.argv[1]))
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
PROBS = {}
ORA = {}


def oracle(prob):
    f = core.ref_path(prob.name, "main", "scaled").with_suffix(".npz")
    with np.load(f) as z:
        k = [k for k in z.files if z[k].shape == (prob.K, prob.d)][0]
        W = z[k]
    P = core.softmax_rows(prob._X @ W.T)
    return (1.0 - (P * P).sum(1)) * prob.feature_stats()[0]


def oracle_lev(prob, diag=False):
    """tr(H_i (H + lam I)^-1) at the solution, H_i = (diag p - p p^T) (x) x x^T; diag: with the diagonal of H."""
    f = core.ref_path(prob.name, "main", "scaled").with_suffix(".npz")
    with np.load(f) as z:
        W = z[[k for k in z.files if z[k].shape == (prob.K, prob.d)][0]]
    X, K, n, d = prob._X, prob.K, prob.n, prob.d
    P = core.softmax_rows(X @ W.T)
    if diag:
        X2 = X.multiply(X).tocsr() if prob.sparse else X * X
        C = P * (1 - P)
        h = np.asarray(X2.T @ C) / n + prob.lam
        return np.asarray((X2 @ (1.0 / h)) * C).sum(1)
    Q = core.gauge_basis(K); m = K - 1
    H = np.zeros((m * d, m * d))
    C = np.einsum("ik,ka,kb->iab", P, Q, Q) - np.einsum("ia,ib->iab", P @ Q, P @ Q)
    for a in range(m):
        for b in range(a, m):
            G = (X * C[:, a, b][:, None]).T @ X / n
            H[a*d:(a+1)*d, b*d:(b+1)*d] = G
            H[b*d:(b+1)*d, a*d:(a+1)*d] = G.T
    I = np.linalg.inv(H + prob.lam * np.eye(m * d))
    out = np.zeros(n)
    for a in range(m):
        for b in range(m):
            out += C[:, a, b] * np.einsum("ij,ij->i", X @ I[a*d:(a+1)*d, b*d:(b+1)*d], X)
    return np.maximum(out, 0)


def cross(pts, tg):
    for a, b in zip(pts, pts[1:]):
        if b[2] <= tg:
            ca, cb = a[0] + a[3], b[0] + b[3]
            f = (math.log(a[2]) - math.log(tg)) / (math.log(a[2]) - math.log(max(b[2], 1e-16)))
            return ca + f * (cb - ca)
    return None


def work(task):
    ds, seed, lr, label, opt, eng = task
    if ds not in PROBS:
        PROBS.clear()
        PROBS[ds] = core.load_problem(ds)
    prob = PROBS[ds]
    E = importlib.import_module(eng)
    opt = dict(opt)
    src = opt.pop("oracle", "a")
    if opt.get("thin_src") == "oracle":
        if (ds, src) not in ORA:
            ORA[ds, src] = oracle(prob) if src == "a" else oracle_lev(prob, src == "dlev")
        E.ORACLE[ds] = ORA[ds, src]
    base = importlib.import_module(opt.pop("base", "msi_half_v2")).FIXED
    t0 = time.time()
    try:
        rec = core.Recorder(prob, budget=budget, stop_gap=1e-9)
        run = getattr(E, "run_msi", None) or E.run_th
        run(prob, {"lr": lr}, seed, rec, dict(base, **opt) if hasattr(E, "run_msi") else opt)
        rec.finish()
        d = dict(E.LAST)
        s = d.get("share", [])
        return (ds, label, lr, seed, cross(rec.points, 1e-6), cross(rec.points, 1e-9), rec.points[-1][2],
                d.get("rounds"), float(np.mean(s[1:])) if len(s) > 1 else 1.0, time.time() - t0)
    except Exception as e:
        return (ds, label, lr, seed, None, None, f"ERROR {type(e).__name__}: {e}", None, None, time.time() - t0)


def f(x):
    return "   -  " if x is None else f"{x:6.2f}"


if __name__ == "__main__":
    runs = sorted(spec["runs"], key=lambda t: t[0])
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = sorted(pool.imap_unordered(work, runs, chunksize=1), key=lambda o: (o[0], o[1], o[2], o[3]))
    err = [r for r in res if isinstance(r[6], str)]
    if err:
        print("ERRORS", len(err), err[:3])
    by = {}
    for r in res:
        by.setdefault((r[0], r[1]), {}).setdefault(r[2], []).append(r)
    for (ds, lab), g in by.items():
        out = []
        for tg in (4, 5):
            ok = {lr: float(np.median([x[tg] for x in v])) for lr, v in g.items() if all(x[tg] is not None for x in v)}
            if ok:
                lr = min(ok, key=ok.get)
                out.append((f"{ok[lr]:6.2f} @{lr:<7.3g}" + ("*" if lr in (min(g), max(g)) and len(g) > 1 else " ")))
            else:
                out.append("   -            ")
        sh = np.mean([x[8] for v in g.values() for x in v if x[8] is not None] or [1])
        det = "; ".join(f"{lr:.3g}: " + "/".join(f(x[4]).strip() for x in v) + " | " + "/".join(f(x[5]).strip() for x in v)
                        for lr, v in sorted(g.items()))
        print(f"{ds:<10} {lab:<22} 1e-6 {out[0]} 1e-9 {out[1]} share {sh:.2f}  [{det}]")
    if len(sys.argv) > 3:                              # reaching counts and medians per lr
        for (ds, lab), g in by.items():
            for lr, v in sorted(g.items()):
                a = sorted(x[4] if x[4] is not None else 1e9 for x in v)
                print(f"{ds:<10} {lab:<14} lr {lr:<7.3g} reach {sum(x < 1e8 for x in a)}/{len(a)} median {np.median(a):8.2f} max {a[-1]:8.2f}")
    print("seconds of all the runs", round(sum(r[9] for r in res)))
