"""Point 5: python3 rob.py OUT.json JOBS.json; JOBS = list of [dataset, lam, kappa, b, [seeds], budget, transform]. Cost = passes + matrix passes at
the first checkpoint with gap <= 1e-6, on a grid of 1/8 pass (no interpolation), and on the registered grid."""
from common import *
import json, time, math, collections, multiprocessing as mp
import importlib
EN = {k: importlib.import_module("_ct_adam" + k) for k in ("6", "7", "7z", "8")}; eng = EN["8"]
core.checkpoint_grid = fine
REG = [1.5 + 0.5 * i for i in range(14)] + list(range(9, 101))
CACHE = {}


def syn(ds, lam):
    import edge2; K = int(ds[3:]); rng = np.random.default_rng([5, K]); X = rng.standard_normal((20000, 6)) * np.exp(1.5 * rng.standard_normal((20000, 1))); X /= np.sqrt((X * X).mean(0))
    y = np.unique((X @ (rng.standard_normal((K, 6)) * 5).T + rng.gumbel(size=(20000, K))).argmax(1), return_inverse=True)[1]
    p = core.Problem(ds, X, y, (1.0 if lam == "main" else 0.01) / 20000); r = edge2.newton(p); p.set_reference(r["fref"], r["cert"]); return p


def problem(ds, lam, tr):
    if (ds, lam) not in CACHE:  # one problem kept per process
        CACHE.clear(); CACHE[ds, lam] = syn(ds, lam) if ds.startswith("syn") else core.load_problem(ds, lam)
    p = CACHE[ds, lam]
    if tr.startswith("{"): return p
    if not tr: return p
    X, y, l = p._X, p._y, p.lam
    if tr.startswith("perm"):
        o = np.random.default_rng(int(tr[4:])).permutation(p.n); X, y = X[o], y[o]
    if tr.startswith("scale"):
        c = float(tr[5:]); X, l = X * c, l * c * c
    q = core.Problem(p.name, X, y, l, p.track, p.lam_name); q.set_reference(p.fref, p.cert); return q


def work(t):
    ds, lam, kappa, b, seed, budget, tr = t; t0 = time.time()
    try:
        p = problem(ds, lam, tr); p.b = b; rec = core.Recorder(p, budget=budget, stop_gap=1e-9)
        with np.errstate(all="ignore"): EN["8"].run(p, seed, rec, dict(json.loads(tr), kappa=kappa))
        rec.finish(); pts = rec.points
        c = next((q[0] + q[3] for q in pts if q[2] <= 1e-6), None)
        c9 = next((q[0] + q[3] for q in pts if q[2] <= 1e-9), None)
        reg = None
        for g in REG:
            q = next((q for q in pts if q[0] >= g), None)
            if q is not None and q[2] <= 1e-6: reg = q[0] + q[3]; break
        return dict(key=[ds, lam, kappa, b, budget, tr], seed=seed, cost=c, c9=c9, best=min(q[2] for q in pts), reg=reg, status=rec.status, elapsed=rec.elapsed, wall=time.time() - t0, last=dict(eng.LAST), pts=[[round(q[0], 3), q[2], round(q[3], 3), q[4]] for q in pts])
    except Exception:
        import traceback
        return dict(key=[ds, lam, kappa, b, budget, tr], seed=seed, cost=None, c9=None, best=9.0, reg=None, status="ERROR " + traceback.format_exc()[-600:], elapsed=0, wall=0, last={}, pts=[])


def line(k, rs):
    v = lambda f: sorted((r[f] if r[f] is not None else math.inf) for r in rs); med = lambda s: (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2
    c, n = v("cost"), v("c9"); b6 = sorted(r["seed"] for r in rs if r["cost"] is None); b9 = sorted((r["seed"], "%.0e" % r["best"]) for r in rs if r["c9"] is None and r["cost"] is not None)
    return f"{k[0]:<16}{k[1]:<5} kappa {k[2]:<5} b {k[3]:<4} {k[5]:<20} {len(rs):3d} seeds: 1e-6 median {med(c):6.2f} worst {c[-1]:6.2f} missed {b6} {dict(collections.Counter(r['status'][:40] for r in rs if r['cost'] is None)) if b6 else ''} | 1e-9 median {med(n):6.2f} worst {n[-1]:6.2f} missed (seed, best gap) {b9}"


if __name__ == "__main__":
    out, jobs = sys.argv[1], json.load(open(sys.argv[2])); tasks = [(j[0], j[1], j[2], j[3], s, j[5], j[6]) for j in jobs for s in j[4]]
    need = collections.Counter(tuple([t[0], t[1], t[2], t[3], t[5], t[6]]) for t in tasks); done = collections.defaultdict(list); res = []
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(work, tasks, chunksize=1):
            res.append(r); k = tuple(r["key"]); k = (k[0], k[1], k[2], k[3], k[4], k[5]); done[k].append(r)
            if len(done[k]) == need[k]:
                print(line(k, done[k]), flush=True)
                for q in done[k]:
                    if q["status"].startswith("ERROR"): print(q["status"]); break
                json.dump(res, open(out, "w"))
