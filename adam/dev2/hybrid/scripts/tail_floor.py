"""Diagnostic of the lineage hybrid (not a method): what a second-order tail with FULL gradients costs from a
relative gap of exactly 1e-3 down to 1e-6 (and 1e-9).

Start points (two kinds, both at gap 1e-3 up to 1e-9 relative, found by bisection with uncounted objective values):
  path : on the segment between the last iterate above 1e-3 and the first iterate below 1e-3 of exact Newton with
         backtracking from W = 0 (engine _hyb_grow_v3, stages 0, exact Hessian, no memory);
  rand : W* + t H*^{-1/2} xi, xi standard normal (seed), H* the exact Hessian at the reference solution W* (an
         error that is isotropic in the Newton metric), t set by bisection; W* = the stored reference iterate.
Tail: W <- W - (H + lam I)^{-1} grad F(W), unit steps, no safeguard; each iteration charges one pass (the full
gradient) and the matrix passes of its Hessian. Hessian modes: exact (K(K-1)/2 matrix passes each), sampled
(Poisson importance sample of _hyb_grow_v3, phi draws per row), frozen (the Hessian of the first iteration is kept:
its matrix passes are paid once). The cost printed is the one at the first iterate whose gap is below the target,
counted from the start point (the gradient at that last iterate is not needed, so it is not charged).
--safe: the tail is instead the safeguarded engine of hyb_grow2 (version 5: Armijo test, Hessian memory) started
at the same points; cost counted from the start point (the engine pays one pass for the gradient at the start).
Usage: python3 work/tail_floor.py --datasets codrna,ijcnn1 [--safe]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, json
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core
import _hyb_grow_v3 as E
import _hyb_grow_v5 as E5
sys.path.insert(0, os.path.join(ROOT, "work"))
from grow_diag import FullRecorder


SAFE = False


def gap(prob, W):
    return (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)


def bisect(prob, f, lo, hi, target=1e-3):
    """f(t) -> W; gap(f(lo)) > target >= gap(f(hi)) or the reverse; returns W with gap within 1e-6 relative of target."""
    glo = gap(prob, f(lo)) - target
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gm = gap(prob, f(mid)) - target
        if abs(gm) <= 1e-6 * target:
            break
        if (gm > 0) == (glo > 0):
            lo, glo = mid, gm
        else:
            hi = mid
    return f(mid)


def exact_H(prob, W):
    R = prob.full_residuals(W)
    P = prob.probabilities(R)
    rng = np.random.default_rng(0)
    st = {"rows": 0, "exact_blocks": 0}
    return E.sampled_hessian(prob, P, None, np.ones(prob.n), 1e9, 0.5, rng, st)


def tail(prob, W0, mode, phi, seed, iters=30):
    rng = np.random.default_rng(seed)
    nu = prob.feature_stats()[0]
    nu = nu + nu.mean()
    prob.grads, prob.matrix = 0, 0.0
    W = W0.copy()
    H = None
    out = {}
    st = {"rows": 0, "exact_blocks": 0}
    for it in range(iters):
        lo, R = E.value_residuals(prob, W, None)
        G = prob.full_backproject(R) / prob.n + prob.lam * W
        if H is None or mode != "frozen":
            P = prob.probabilities(R)
            H = E.sampled_hessian(prob, P, None, nu, phi, 0.5, rng, st)
        p = E.solve(H, G, prob.lam)
        if p is None:
            break
        W = W + p
        g = gap(prob, W)
        for t in (1e-6, 1e-9):
            if g <= t and t not in out:
                out[t] = (prob.grads / prob.n, prob.matrix)
        if 1e-9 in out or not np.isfinite(g) or g > 1.0:
            break
    return out


def tail_safe(prob, W0, cfg, seed):
    """Safeguarded tail: the engine of hyb_grow2 (version 5) started at W0 on all the rows (no growth)."""
    rec = FullRecorder(prob, stop_at=1e-9, budget=100)
    c = dict(cfg, stages=0, W0=W0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        E5.run_grow(prob, c, seed, rec, None, None)
    out = {}
    for t in (1e-6, 1e-9):
        hit = next(((p, m) for (p, m, g, s_) in rec.log if g <= t), None)
        if hit is not None:
            out[t] = hit
    return out


def work(ds):
    prob = core.load_problem(ds, "main", "scaled")
    n, K, d = prob.n, prob.K, prob.d
    lines = []
    # --- path start
    class Keep(FullRecorder):
        def after_update(self, W):
            super().after_update(W)
            self.Ws.append(W.copy())
    rec = Keep(prob, stop_at=1e-4, budget=100)
    rec.Ws = []
    E.run_grow(prob, {"stages": 0, "phi": 1e9, "adapt": 0, "blind": 0}, 0, rec, None, None)
    gaps = [g for (_, _, g, _) in rec.log]
    ib = next((i for i, g in enumerate(gaps) if g <= 1e-3), None)
    starts = []
    if ib is not None and ib > 0:
        Wa, Wb = rec.Ws[ib - 1], rec.Ws[ib]
        starts.append(("path", bisect(prob, lambda t: Wa + t * (Wb - Wa), 0.0, 1.0)))
        lines.append("%s exact Newton from 0: gaps %s" % (ds, " ".join("%.1e" % g for g in gaps)))
    # --- random starts around the reference solution
    ref = core.ref_path(ds, "main", "scaled")
    npz = str(ref)[:-5] + ".npz" if str(ref).endswith(".json") else str(ref) + ".npz"
    if os.path.exists(npz):
        z = np.load(npz)
        Wstar = z[z.files[0]].reshape(K, d)
        Hs = exact_H(prob, Wstar)
        Hs[np.diag_indices_from(Hs)] += prob.lam
        ev, U = np.linalg.eigh(Hs)
        for sd in (0, 1):
            xi = np.random.default_rng(100 + sd).standard_normal(K * d)
            dirn = (U @ (U.T @ xi / np.sqrt(ev))).reshape(K, d)
            hi = 1.0
            while gap(prob, Wstar + hi * dirn) < 1e-3:
                hi *= 2.0
            starts.append(("rand%d" % sd, bisect(prob, lambda t: Wstar + t * dirn, 0.0, hi)))
    else:
        lines.append("%s: no stored reference iterate (%s)" % (ds, os.path.basename(npz)))
    nb = K * (K - 1) // 2
    for name, W0 in starts:
        for mode, phi in (("exact", 1e9), ("frozen", 1e9), ("sampled", 1.0), ("sampled", 0.25), ("sampled", 0.0625),
                          ("frozen", 0.25)):
            res = [tail(prob, W0, mode, phi, sd) for sd in ((0,) if phi > 1e8 else (0, 1, 2))]
            def f(t):
                v = [r.get(t) for r in res]
                return " ; ".join("-" if x is None else "%.0f+%.2f=%.2f" % (x[0], x[1], x[0] + x[1]) for x in v)
            lines.append("%-10s K=%d d=%d blocks=%d start %-5s gap0 %.3e | %-7s phi %-6s | to 1e-6: %s | to 1e-9: %s" % (
                ds, K, d, nb, name, gap(prob, W0), mode, "exact" if phi > 1e8 else phi, f(1e-6), f(1e-9)))
    if SAFE:
        lines = [l for l in lines if "exact Newton from 0" in l]
        for name, W0 in starts:
            for label, cfg in (("phi 0.25 hmem 0", {"phi": 0.25, "hmem": 0.0}), ("phi 0.25 hmem 0.5", {"phi": 0.25, "hmem": 0.5}),
                               ("phi 1 hmem 0", {"phi": 1.0, "hmem": 0.0}), ("phi 1 hmem 0.5", {"phi": 1.0, "hmem": 0.5}),
                               ("exact hmem 0", {"phi": 1e9, "hmem": 0.0}), ("exact hmem 0.5", {"phi": 1e9, "hmem": 0.5})):
                res = [tail_safe(prob, W0, cfg, sd) for sd in ((0,) if cfg["phi"] > 1e8 else (0, 1, 2))]
                def f(t):
                    v = [r.get(t) for r in res]
                    return " ; ".join("-" if x is None else "%.0f+%.2f=%.2f" % (x[0], x[1], x[0] + x[1]) for x in v)
                lines.append("%-10s K=%d d=%d blocks=%d start %-5s gap0 %.3e | SAFE %-18s | to 1e-6: %s | to 1e-9: %s" % (
                    ds, K, d, nb, name, gap(prob, W0), label, f(1e-6), f(1e-9)))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--safe", action="store_true")
    a = ap.parse_args()
    SAFE = a.safe
    dss = a.datasets.split(",")
    with Pool(min(len(dss), len(os.sched_getaffinity(0)))) as pool:
        for txt in pool.imap(work, dss):
            print(txt, flush=True)
