"""Small instances from the development data: first m rows of a fixed random permutation (rng 12345), features
rescaled to unit root mean square on the subsample, lam = 1/m. One npz with data and reference values."""
import os, sys, numpy as np
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core
PLAN = {"phishing": [2000, 6000], "codrna": [2000, 6000], "ijcnn1": [3000], "connect4": [3000], "protein": [2000, 6000],
        "seismic": [3000], "w8a": [2000, 6000], "sensorless": [3000], "shuttle": [3000], "mnist": [2000, 6000]}
FILE = os.path.join(ROOT, "work", "inst.npz")
def make(name):
    X, y = (lambda p: (p._X, p._y))(core.load_problem(name, need_ref=False))
    out = {}
    perm = np.random.default_rng(12345).permutation(len(y))
    for m in PLAN[name]:
        idx = perm[:m]
        A = np.array(X[idx]); rms = np.sqrt((A * A).mean(axis=0)); keep = rms > 0
        A = np.ascontiguousarray(A[:, keep] / rms[keep])
        yy = np.unique(y[idx], return_inverse=True)[1]
        pr = core.Problem(f"{name}{m}", A, yy, 1.0 / m)
        r = core.reference(pr, max_seconds=400, log=lambda *a: None)
        pr.set_reference(r["fref"], r["cert"])
        k = f"{name}{m}"
        out[k + "/X"], out[k + "/y"], out[k + "/ref"] = A, yy, np.array([r["fref"], r["cert"]])
        r2 = (A * A).sum(1); psi = 1 - r2.mean() ** 2 / (r2 * r2).mean()
        print(f"{k:16s} n={m} d={A.shape[1]} K={pr.K} D={(pr.K-1)*A.shape[1]} f0={pr.f0:.4f} fref={r['fref']:.4f} cert={r['cert']:.1e} psi={psi:.3f} targets={pr.targets}", flush=True)
    return out
def names():
    return [f"{k}{m}" for k in PLAN for m in PLAN[k]] + ["mushrooms"]
def load(k):
    if k == "mushrooms":
        return core.load_problem(k)
    with np.load(FILE) as z:
        p = core.Problem(k, z[k + "/X"], z[k + "/y"], 1.0 / len(z[k + "/y"]))
        p.set_reference(*z[k + "/ref"])
    return p
if __name__ == "__main__":
    o = {}
    with Pool(len(os.sched_getaffinity(0))) as p:
        for r in p.imap_unordered(make, list(PLAN), chunksize=1):
            o.update(r)
    np.savez(FILE, **o); print(os.path.getsize(FILE) / 1e6, "MB")
