"""Stress runs (auditor audit_integ).  python3 work/brk.py OUT.jsonl BUDGET SEEDS(a-b) LAMS LABEL=ENGINE:JSON... -- dataset...
ENGINE: f (_ig4.run_few), fmod:NAME (another module with run_few), m:NAME (method file with its default), nim (nim_var.run). One JSON line per run: fine = first
crossing of 1e-6 interpolated on the 1/8 grid (as many.py), reg = passes + matrix passes at the first checkpoint of the REGISTERED grid with
gap <= 1e-6, and the largest gap recorded afterwards."""
import os, sys, json, time, math
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing as mp
import importlib
import numpy as np
import core
REG = [1.5 + 0.5 * i for i in range(14)] + list(range(9, 101))
core.checkpoint_grid = lambda budget: sorted(set([0.25 + 0.125 * i for i in range(int(8 * budget) - 1)] + [x for x in REG if x <= budget]))

def load(ds, lam):
    """A name of the harness, or sub:DATASET:ROWS:PERMUTATION = a random subset of a development dataset (features divided again by their rms, lam = 1/rows,
    reference value computed by core.reference and kept in work/sub/)."""
    if not ds.startswith("sub:"): return core.load_problem(ds, lam)
    _, nm, m, ps = ds.split(":"); assert nm in ("mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless")
    p = core.load_problem(nm, "main"); r = np.sort(np.random.default_rng(int(ps)).choice(p.n, size=min(int(m), p.n), replace=False)); X, y = p._X[r], p._y[r]
    y = np.unique(y, return_inverse=True)[1]; rms = np.sqrt((X * X).mean(axis=0)); X = np.ascontiguousarray(X[:, rms > 0] / rms[rms > 0])
    q = core.Problem(ds, X, y, (1.0 if lam == "main" else 1e-2) / len(y), lam_name=lam); f = os.path.join("work", "sub", ds.replace(":", "_") + "_" + lam + ".json")
    if not os.path.exists(f):
        a = core.reference(q, max_seconds=200.0, log=lambda *a: None); os.makedirs("work/sub", exist_ok=True)
        with open(f + str(os.getpid()), "w") as g: json.dump([a["fref"], a["cert"], a["seconds"]], g)
        os.replace(f + str(os.getpid()), f)
    a = json.load(open(f)); q.set_reference(a[0], a[1]); return q

def prep(t):
    q = load(*t); return t, q.n, q.d, q.K, q.targets

def cross(P, tg):
    for a, b in zip(P, P[1:]):
        if b[2] <= tg:
            f = (math.log(a[2]) - math.log(tg)) / max(math.log(a[2]) - math.log(max(b[2], 1e-16)), 1e-12)
            return a[0] + a[3] + f * (b[0] + b[3] - a[0] - a[3])
    return None

def reg(P, tg):
    for c in REG:
        for p in P[1:]:
            if p[0] >= c - 1e-9:
                if p[2] <= tg: return p[0] + p[3]
                break
    return None

def work(task):
    ds, lam, lab, eng, opt, seed, budget = task; t0 = time.time(); out = {"ds": ds, "lam": lam, "arm": lab, "seed": seed}
    try:
        prob = load(ds, lam); opt = dict(opt); lr = opt.pop("lr", None)
        if isinstance(lr, str): lr = min(0.5, float(lr[4:]) * prob.b / prob.n)
        with np.errstate(all="ignore"):
            if eng == "f" or eng.startswith("fmod:"):
                m = importlib.import_module("_ig4" if eng == "f" else eng[5:]); rec = core.Recorder(prob, budget=budget, stop_gap=1e-9)
                m.run_few(prob, {} if lr is None else {"lr": lr}, seed, rec, opt); last = dict(m.LAST)
            elif eng == "nim":
                import nim_var; rec = core.Recorder(prob, budget=budget, stop_gap=1e-9); nim_var.run(prob, opt, seed, rec); last = {}
            else:
                m = importlib.import_module(eng[2:]); cfg = m.SPEC["default"](prob); mul = opt.pop("mul", 1.0)
                k = list(m.SPEC["hypers"]); cfg = {a: (b * mul if a in k else b) for a, b in cfg.items()}; cfg.update(opt)
                rec = core.Recorder(prob, budget=budget, stop_gap=1e-9); m.run(prob, cfg, seed, rec); last = {}
        rec.finish(); P = rec.points; hit = [i for i, p in enumerate(P) if p[2] <= 1e-6]
        out.update(fine=cross(P, 1e-6), reg=reg(P, 1e-6), e3=cross(P, 1e-3), e9=cross(P, 1e-9), end=P[-1][2], endp=P[-1][0], mat=P[-1][3], status=rec.status,
                   after=max([p[2] for p in P[hit[0]:]]) if hit else None, last=last, sec=round(time.time() - t0, 1))
    except Exception:
        import traceback
        out.update(error=traceback.format_exc()[-400:], fine=None, reg=None)
    return out

if __name__ == "__main__":
    of, budget, sd, lams = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4].split(","); a, b = (int(x) for x in sd.split("-"))
    k = sys.argv.index("--"); arms = []
    for s in sys.argv[5:k]:
        lab, r = s, None; q = s.index("{"); h = s[:q]; e = h.rindex("="); arms.append((h[:e], h[e + 1:].rstrip(":"), json.loads(s[q:])))
    tasks = [(d, l, x[0], x[1], x[2], s, budget) for d in sys.argv[k + 1:] for l in lams for x in arms for s in range(a, b + 1)]
    with mp.Pool(min(int(os.environ.get("NPROC", 99)), len(os.sched_getaffinity(0)))) as pool, open(of, "a") as f:
        for r in pool.imap_unordered(prep, [(d, l) for d in sys.argv[k + 1:] for l in lams if d.startswith("sub:")], chunksize=1): print(r, flush=True)
        for r in pool.imap_unordered(work, tasks, chunksize=1): f.write(json.dumps(r) + "\n"); f.flush()
