"""python3 work/ex.py <jobs.json> : list of [dataset, method module, cfg]; seeds in 's'. Prints median log10 gap at checkpoints and passes to 1e-6."""
import sys, os, json, time, math
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/bench/methods")
import numpy as np, multiprocessing as mp, importlib, core
spec = json.load(open(sys.argv[1]))
probs = {}
def load(d):
    """name, name@ill, or "g49x<q>-<n>": MNIST digits 4 and 9, n rows, pixels plus q products of random pixel pairs, features
    divided by their rms, lam = 1/n (a proxy of a dense dataset with d of the order of n; reference by core.reference)."""
    if d.endswith("@ill"): return core.load_problem(d[:-4], "ill")
    if not d.startswith("g49x"): return core.load_problem(d)
    q, n = (int(x) for x in d[4:].split("-"))
    m = core.load_problem("mnist"); X, y = m._X, m._y
    k = np.flatnonzero((y == 4) | (y == 9)); rg = np.random.default_rng(0); k = rg.permutation(k)[:n]
    X, y = X[k], (y[k] == 9).astype(int); X = X[:, X.any(0)]
    if q: a = rg.integers(0, X.shape[1], (2, q)); X = np.hstack([X, X[:, a[0]] * X[:, a[1]]])
    r = np.sqrt((X * X).mean(0)); X = np.ascontiguousarray(X[:, r > 0] / r[r > 0])
    p = core.Problem(d, X, y, 1.0 / n); f = core.reference(p, 300, log=lambda *a: None); p.set_reference(f["fref"], f["cert"])
    print(d, "n d K", p.n, p.d, p.K, "fref", f["fref"], "cert", f["cert"], flush=True); return p
def job(a):
    d, mod, cfg, s, bud = a
    M = importlib.import_module(mod); pr = probs[d]
    rec = core.Recorder(pr, budget=bud, stop_gap=spec.get("stop", 1e-7))
    if spec.get("trace"): importlib.import_module("_sd_two").TRACE = []
    t0 = time.time()
    try:
        with np.errstate(all="ignore"): M.run(pr, cfg, s, rec)
        rec.finish()
    except Exception as e:
        return a, None, repr(e), 0, None
    L = getattr(M, "LAST", {}); E=sys.modules.get("_sd_two"); L = {"trace": list(E.TRACE)} if E and E.TRACE else L
    return a, rec.points, rec.status, time.time() - t0, L.get("trace")
if __name__ == "__main__":
    J = [(d, mod, cfg, s, spec.get("budget", 8)) for d, mod, cfg in spec["jobs"] for s in spec.get("seeds", [0, 1])]
    for d in sorted({j[0] for j in J}): probs[d] = load(d)
    n = len(os.sched_getaffinity(0)); out = {}
    with mp.Pool(n) as pool:
        for a, pts, st, sec, tr in pool.imap(job, J, chunksize=1):
            out.setdefault((a[0], a[1], json.dumps(a[2])), []).append((pts, st, sec, tr))
    ck = spec.get("ck", [1.5, 2.5, 3.5, 4.5, 5, 5.5, 6, 6.5])
    print("dataset module cfg | log10 gap at", ck, "| passes+matrix to 1e-6 per seed | s")
    for k, v in out.items():
        if any(x[0] is None for x in v): print(*k, "ERR", v[0][1]); continue
        row = []
        for c in ck:
            q = []
            for pts, *_ in v:
                z = [p for p in pts if p[0] >= c]
                q.append(math.log10(max(z[0][2], 1e-20)) if z and np.isfinite(z[0][2]) else np.nan)
            row.append(f"{np.median(q):6.2f}")
        to = []
        for pts, *_ in v:
            z = [p for p in pts if p[2] <= 1e-6]
            to.append(f"{z[0][0]+z[0][3]:.2f}" if z else "no")
        print(k[0], k[1], k[2], "|", " ".join(row), "|", "/".join(to), f"| {v[0][2]:.0f}", flush=True)
        if spec.get("trace") and v[0][3]:
            for r in v[0][3]: print("    ", " ".join(f"{x:.3g}" for x in r))
