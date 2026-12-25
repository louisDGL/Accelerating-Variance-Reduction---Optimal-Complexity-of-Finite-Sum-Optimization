#!/usr/bin/env python3
"""Registry of the problems of the test on recognized benchmarks (design: paper/adam/notes/v3_recognized_benchmarks.md;
interface: adam/recognized/README.md, sections 2 and 3). Every problem is a ridge softmax regression, `core.Problem`.

  python3 adam/recognized/problems.py list     [--suite S] [--status fresh|opened]
  python3 adam/recognized/problems.py fetch    NAMES                 # build and store the data (one file per problem)
  python3 adam/recognized/problems.py ref      NAMES [--lam main|..|all] [--force] [--fresh-solve] [--workers N] [--part k/m]
  python3 adam/recognized/problems.py describe NAMES                 # sizes, scales, reference values
NAMES: names of problems, or `suite:S` for a whole suite.

The suites are modules of this folder with TASKS and build(name) (SUITE_MODULES below; a missing one is skipped).

Rules fixed here, with their source:
  * lock: a problem with status "fresh" is refused by fetch, load, heldout, describe and ref until the method is frozen
    (adam/tools/get_data.py, function frozen_problem; BENCH_PROTOCOL.md, A4.5 and Amendment 8);
  * reference value: core.reference (L-BFGS, then Newton with conjugate gradients); when its certificate
    ||grad F||^2 / (2 lam) does not allow the target 1e-9 by the rule of core.Problem.set_reference (certificate at most a
    hundredth of the target times F(0) - F_ref), `full_newton` in equilibrated variables (dev2/recognized/stress.md,
    section "Harness": core.reference had stopped 1.3 % too high on badly scaled features). The point of smallest
    certificate is kept;
  * relative targets 1e-2, 1e-3, 1e-6, 1e-9 (design, Section 5): the harness has the last three; here core.TARGETS is
    replaced in the running process, never in the file.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per process, set before numpy is imported

import argparse          # noqa: E402
import hashlib           # noqa: E402
import importlib         # noqa: E402
import json              # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "adam" / "tools", ROOT / "adam" / "bench", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if __name__ == "__main__":
    sys.modules.setdefault("problems", sys.modules["__main__"])      # the suite modules import `problems`

import core              # noqa: E402
import get_data          # noqa: E402
import hostlabel         # noqa: E402

SUITE_MODULES = ("libsvm", "cc18", "promise", "text", "optsuites")
TARGETS = (1e-2, 1e-3, 1e-6, 1e-9)
DATA = ROOT / "adam" / "data" / "recognized"
REFDIR = ROOT / "adam" / "results" / "recognized" / "ref"
DENSE_NEWTON_MAX = 5000                    # (K-1) d up to which full_newton factorizes the Hessian (200 MB)
core.TARGETS = TARGETS


# ------------------------------------------------------------------ lock and registry
def lock(name=""):
    """Raises RuntimeError until the method is frozen (first line of `build` for a fresh problem)."""
    why = get_data.frozen_problem()
    if why:
        raise RuntimeError(f"fresh problem {name}: refused, {why}".replace("  ", " "))


_REG = {}                                  # name -> (module, task)


def registry():
    if not _REG:
        for m in SUITE_MODULES:
            if not (HERE / f"{m}.py").exists():
                continue
            try:
                mod = importlib.import_module(m)
                tasks = mod.TASKS
            except Exception as e:                  # a broken module must not stop the other suites
                print(f"problems.py: WARNING, suite module {m} left out: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            for name, task in tasks.items():
                assert name not in _REG, f"two problems are called {name}"
                assert task["status"] in ("fresh", "opened"), f"{name}: status {task['status']}"
                _REG[name] = (mod, task)
    return _REG


def names(suite=None, status=None):
    return [k for k, (_, t) in registry().items() if suite in (None, t["suite"]) and status in (None, t["status"])]


def meta(name):
    if name not in registry():
        raise KeyError(f"unknown problem {name} (python3 adam/recognized/problems.py list)")
    return dict(registry()[name][1], name=name)


def _guard(name):
    if meta(name)["status"] != "opened":
        lock(name)


# ------------------------------------------------------------------ storage: lossless and small
def _pack(prefix, X):
    """Arrays that hold X exactly: CSR parts, or float32 when it is exact, else column dictionaries (a column with at most
    65,536 different values is stored as codes), else float64."""
    if X is None:
        return {}
    if not isinstance(X, np.ndarray):
        X = X.tocsr()
        X.sort_indices()
        v = X.data.astype(np.float32)
        return {prefix + "_data": v if np.array_equal(v, X.data) else X.data, prefix + "_indices": X.indices,
                prefix + "_indptr": X.indptr, prefix + "_shape": np.array(X.shape)}
    assert np.isfinite(X).all(), "the features hold a value that is not finite"
    v = X.astype(np.float32)
    if np.array_equal(v, X):
        return {prefix: v}
    kinds, parts = np.zeros(X.shape[1], dtype=np.int64), {1: [], 2: [], 8: []}      # bytes per entry of each column
    values, sizes = [], []
    for j in range(X.shape[1]):
        u, c = np.unique(X[:, j], return_inverse=True)
        k = 1 if len(u) <= 256 else 2 if len(u) <= min(65536, X.shape[0] // 2) else 8
        kinds[j] = k
        parts[k].append(c if k < 8 else X[:, j])
        if k < 8:
            values.append(u)
            sizes.append(len(u))
    out = {prefix + "_kinds": kinds, prefix + "_values": np.concatenate(values) if values else np.zeros(0),
           prefix + "_sizes": np.array(sizes, dtype=np.int64)}
    for k, t in ((1, np.uint8), (2, np.uint16), (8, np.float64)):
        if parts[k]:
            out[f"{prefix}_col{k}"] = np.array(parts[k], dtype=t)                   # one row per column of X
    return out


def _unpack(z, prefix):
    if prefix in z.files:
        return np.ascontiguousarray(z[prefix], dtype=np.float64)
    if prefix + "_indptr" in z.files:
        import scipy.sparse as sp
        return sp.csr_matrix((z[prefix + "_data"].astype(np.float64), z[prefix + "_indices"], z[prefix + "_indptr"]),
                             shape=tuple(z[prefix + "_shape"]))
    if prefix + "_kinds" not in z.files:
        return None
    kinds, values, sizes = z[prefix + "_kinds"], z[prefix + "_values"], z[prefix + "_sizes"]
    cols = {k: z[f"{prefix}_col{k}"] for k in (1, 2, 8) if f"{prefix}_col{k}" in z.files}
    X = np.empty((next(iter(cols.values())).shape[1], len(kinds)))
    ends, at, used = np.cumsum(sizes), 0, {1: 0, 2: 0, 8: 0}
    for j, k in enumerate(kinds):
        c = cols[k][used[k]]
        used[k] += 1
        if k < 8:
            X[:, j] = values[ends[at] - sizes[at]:ends[at]][c]
            at += 1
        else:
            X[:, j] = c
    return X


def _checked(name, d):
    """Conversion and checks of what `build` returned."""
    def conv(X):
        if X is None:
            return None
        return np.ascontiguousarray(X, dtype=np.float64) if isinstance(X, np.ndarray) else X.tocsr().astype(np.float64)
    d = {"X": conv(d["X"]), "y": np.asarray(d["y"], dtype=np.int64), "X_test": conv(d.get("X_test")),
         "y_test": None if d.get("y_test") is None else np.asarray(d["y_test"], dtype=np.int64), "info": d.get("info") or {}}
    if d["info"].get("float32"):                    # the source is in single precision: stored as such, used as stored
        for k in ("X", "X_test"):
            if d[k] is not None:
                d[k] = d[k].astype(np.float32).astype(np.float64)
    K = int(d["y"].max()) + 1
    assert d["X"].shape[0] == len(d["y"]) and d["y"].min() == 0, f"{name}: rows or labels"
    assert np.bincount(d["y"], minlength=K).min() > 0, f"{name}: a class has no training row"
    if d["X_test"] is not None:
        assert d["X_test"].shape == (len(d["y_test"]), d["X"].shape[1]), f"{name}: held-out rows"
        assert d["y_test"].max() < K, f"{name}: a held-out class is absent from the training rows"
    return d


def fetch(name, force=False):
    """Builds and stores the data of a problem; returns the path (None for the suites that keep no second copy)."""
    _guard(name)
    mod = registry()[name][0]
    if getattr(mod, "DIRECT", False):               # the module reads files that are already on the disk
        mod.build(name)
        return None
    f = DATA / f"{name}.npz"
    if f.exists() and not force:
        return f
    d = _checked(name, mod.build(name))
    out = dict(_pack("X", d["X"]), y=d["y"], info=np.array(json.dumps(d["info"])))
    if d["X_test"] is not None:
        out.update(_pack("Xtest", d["X_test"]), y_test=d["y_test"])
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".{name}.{os.getpid()}.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, f)
    return f


def data(name):
    """{"X", "y", "X_test", "y_test", "info"} as stored (or as built, for a DIRECT module)."""
    _guard(name)
    mod = registry()[name][0]
    if getattr(mod, "DIRECT", False):
        return _checked(name, mod.build(name))
    f = DATA / f"{name}.npz"
    if not f.exists():
        raise FileNotFoundError(f"no data for {name}: python3 adam/recognized/problems.py fetch {name}")
    with np.load(f) as z:
        return {"X": _unpack(z, "X"), "y": z["y"], "X_test": _unpack(z, "Xtest"),
                "y_test": z["y_test"] if "y_test" in z.files else None, "info": json.loads(str(z["info"]))}


def data_sha(X, y):
    """First 16 digits of the SHA-256 of the training rows in memory (shape, numbers, labels)."""
    h = hashlib.sha256(repr(X.shape).encode())
    for a in ((X,) if isinstance(X, np.ndarray) else (X.data, X.indices.astype(np.int64), X.indptr.astype(np.int64))) + (y,):
        h.update(np.ascontiguousarray(a).data)
    return h.hexdigest()[:16]


def heldout(name):
    d = data(name)
    return d["X_test"], d["y_test"]


# ------------------------------------------------------------------ problems and reference values
def ref_file(name, lam):
    return REFDIR / f"{name}__{lam}.json"


def load(name, lam="main", need_ref=True):
    """core.Problem ready to run: b, lam, name, lam_name, abs_target (absolute gap or None), X_test, y_test; with its
    reference value and reportable targets when the file of `ref` exists (error if it does not and need_ref)."""
    m, d = meta(name), data(name)
    if lam not in m["lams"]:
        raise ValueError(f"{name}: lam must be one of {list(m['lams'])}")
    prob = core.Problem(name, d["X"], d["y"], m["lams"][lam](d["X"].shape[0]), track="scaled", lam_name=lam)
    prob.b = min(int(m["b"]), prob.n)
    prob.abs_target, prob.suite, prob.family = m.get("abs_target"), m["suite"], m["family"]
    prob.X_test, prob.y_test, prob.data_sha = d["X_test"], d["y_test"], data_sha(d["X"], d["y"])
    f = ref_file(name, lam)
    if f.exists():
        r = json.loads(f.read_text())
        same = (r["n"], r["d"], r["K"]) == (prob.n, prob.d, prob.K) and abs(r["lam"] / prob.lam - 1) < 1e-12
        if not same or r.get("data_sha", prob.data_sha) != prob.data_sha or abs(r["f0"] - prob.f0) > 1e-12 * max(1.0, abs(prob.f0)):
            raise RuntimeError(f"{f.name} was made for other data or another ridge: make it again (ref --force)")
        prob.set_reference(r["fref"], r["cert"])
    elif need_ref:
        raise FileNotFoundError(f"no reference value: python3 adam/recognized/problems.py ref {name} --lam {lam}")
    return prob


def full_newton(prob, W, max_seconds=1500.0, max_steps=300, log=print):
    """Damped Newton method from W in the variables W_kj s_j, s_j = sqrt(mean of x_j^2 + 4 lam) (a bound of the scale of
    the curvature), on the K-1 dimensional space of the columns with zero sum. The system is solved by Cholesky when
    (K-1) d <= DENSE_NEWTON_MAX, else by conjugate gradients with a Jacobi preconditioner, to a relative residual of 1e-3
    or better. Sparse and dense data. Stops when the certificate is below 1e-13 (F(0) - F) or no longer improves.
    Returns the point of smallest certificate."""
    import scipy.linalg as sl
    import scipy.sparse as sp
    X, n, d, K, lam = prob._X, prob.n, prob.d, prob.K, prob.lam
    Q = core.gauge_basis(K)
    sq = np.asarray((X.multiply(X) if prob.sparse else X * X).mean(axis=0)).ravel()
    s = np.sqrt(sq + 4 * lam)
    Y = (X @ sp.diags(1 / s)).tocsr() if prob.sparse else X / s
    Ysq = Y.multiply(Y).tocsr() if prob.sparse else None
    D, t0 = (K - 1) * d, time.perf_counter()
    F, g = prob.value_and_grad(W)
    best, idle, step_no, products = None, 0, 0, 0

    def solve_dense(P, rhs):
        H = np.zeros((K - 1, d, K - 1, d))
        for a in range(K):
            for c in range(a, K):
                w = (P[:, a] * (a == c) - P[:, a] * P[:, c]) / n
                Gm = (Y.multiply(w[:, None]).T @ Y).toarray() if prob.sparse else (Y * w[:, None]).T @ Y
                C = np.outer(Q[a], Q[c])
                C = C if a == c else C + C.T
                H += C[:, None, :, None] * Gm[None, :, None, :]
        H = H.reshape(D, D)
        H[np.diag_indices(D)] += np.tile(lam / s ** 2, K - 1)
        return Q @ sl.solve(H, (Q.T @ rhs).ravel(), assume_a="pos", overwrite_a=True).reshape(K - 1, d)

    def solve_cg(P, rhs, tol):
        nonlocal products
        ridge = lam / s ** 2
        V = P * (1 - P)
        diag = np.asarray(V.T @ Ysq if prob.sparse else V.T @ (Y * Y)) / n + ridge
        x, r = np.zeros_like(rhs), rhs.copy()
        z = core.gauge(r / diag)
        q, rz, r0 = z.copy(), float(np.vdot(r, z)), float(np.linalg.norm(rhs))
        for _ in range(5000):
            if np.linalg.norm(r) <= tol * r0 or time.perf_counter() - t0 > max_seconds:
                break
            A = np.asarray(Y @ q.T)
            B = P * A
            B -= P * B.sum(axis=1, keepdims=True)
            Hq = np.asarray(B.T @ Y) / n + ridge * q
            a = rz / float(np.vdot(q, Hq))
            x += a * q
            r -= a * Hq
            z = core.gauge(r / diag)
            rz, old = float(np.vdot(r, z)), rz
            q = z + (rz / old) * q
            products += 1
        return x

    while True:
        gn = float(np.linalg.norm(g))
        cert = gn ** 2 / (2 * lam)
        idle = 0 if best is None or cert < 0.5 * best["cert"] else idle + 1
        if best is None or cert < best["cert"]:
            best = {"W": W.copy(), "fref": F, "cert": cert, "grad_norm": gn}
        small = cert < 1e-13 * (prob.f0 - F)
        settled = idle >= 6 and best["cert"] < 1e-9 * (prob.f0 - F)      # rounding floor
        if small or settled or idle >= 40 or step_no >= max_steps or time.perf_counter() - t0 > max_seconds:
            break
        P, rhs = core.softmax_rows(np.asarray(X @ W.T)), -g / s
        try:
            S = solve_dense(P, rhs) if D <= DENSE_NEWTON_MAX else solve_cg(P, rhs, min(1e-3, np.sqrt(gn)))
        except np.linalg.LinAlgError as e:
            log(f"  full Newton: stopped, {e}")
            break
        S = S / s
        slope, t = float(np.vdot(g, S)), 1.0
        while True:
            Fn, gnew = prob.value_and_grad(W + t * S)
            flat = abs(slope) < 1e-9 * max(1.0, abs(F)) and np.linalg.norm(gnew) < gn      # rounding level of F
            if Fn <= F + 1e-4 * t * slope or flat or t < 1e-8:
                break
            t /= 2
        if t < 1e-8:
            break
        W, F, g, step_no = W + t * S, Fn, gnew, step_no + 1
    best.update(newton_steps=step_no, cg_products=products, seconds=time.perf_counter() - t0)
    log(f"  full Newton ({'Cholesky' if D <= DENSE_NEWTON_MAX else 'conjugate gradients'}): {step_no} steps, F = "
        f"{best['fref']:.16g}, |grad| = {best['grad_norm']:.3e}, certificate {best['cert']:.3e}, {best['seconds']:.1f} s")
    return best


def make_ref(name, lam="main", max_seconds=1500.0, fresh_solve=False, log=print):
    """Computes and stores the reference value; returns the stored record. A module may give a stored value of the same
    problem (function stored_ref(name, lam) -> path of a file of the harness), used unless fresh_solve."""
    if meta(name)["lams"].get(lam, lambda n: 1.0)(1.0) == 0:
        raise ValueError("without a ridge there is no certificate, hence no reference value")
    prob = load(name, lam, need_ref=False)
    mod = registry()[name][0]
    f = ref_file(name, lam)
    f.parent.mkdir(parents=True, exist_ok=True)
    out = {"dataset": name, "suite": prob.suite, "track": prob.track, "lam_name": lam, "lam": prob.lam, "n": prob.n,
           "d": prob.d, "K": prob.K, "data_sha": prob.data_sha, "f0": prob.f0}
    old = mod.stored_ref(name, lam) if hasattr(mod, "stored_ref") and not fresh_solve else None
    if old is not None and Path(old).exists():
        r = json.loads(Path(old).read_text())
        assert (r["n"], r["d"], r["K"], r["f0"]) == (prob.n, prob.d, prob.K, prob.f0), f"{name}: {old} is another problem"
        r["method"] = "copied from the harness: " + str(Path(old).relative_to(ROOT))
        W = None
    else:
        log(f"reference of {name}, lam {lam} = {prob.lam:.6g}: n = {prob.n}, d = {prob.d}, K = {prob.K}")
        r = core.reference(prob, max_seconds=max_seconds / 2, log=log)
        r["method"] = "core.reference"
        prob.set_reference(r["fref"], r["cert"])
        if TARGETS[-1] not in prob.targets:
            log(f"  certificate {r['cert']:.3e}: the target {TARGETS[-1]:g} is not reportable, full Newton method")
            r["core_reference"] = {k: r[k] for k in ("fref", "cert", "seconds")}
            N = full_newton(prob, r["W"], max_seconds=max_seconds / 2, log=log)
            if N["cert"] < r["cert"]:
                r.update({k: N[k] for k in ("W", "fref", "cert", "grad_norm")}, method="core.reference, then full Newton",
                         full_newton_steps=N["newton_steps"], full_newton_seconds=round(N["seconds"], 2))
        W = r.pop("W")
    prob.set_reference(r["fref"], r["cert"])
    keep = ("method", "fref", "cert", "grad_norm", "seconds", "lbfgs_iterations", "newton_steps", "cg_products",
            "core_reference", "full_newton_steps", "full_newton_seconds")
    out.update({k: r[k] for k in keep if k in r})
    out.update(cert_relative=r["cert"] / (prob.f0 - r["fref"]), reportable_targets=list(prob.targets),
               node=hostlabel.label(), command=f"python3 adam/recognized/problems.py ref {name} --lam {lam}")
    if W is not None:
        np.savez_compressed(f.with_suffix(".npz"), W=W)            # not versioned; for the accuracy at the minimizer
        out["iterate"] = f.with_suffix(".npz").name + " (not versioned)"
    tmp = f.with_name(f".{f.name}.{os.getpid()}")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    os.replace(tmp, f)
    log(f"{name} {lam}: F_ref = {out['fref']:.16g}, relative certificate {out['cert_relative']:.2e}, reportable "
        f"targets {out['reportable_targets']}")
    return out


# ------------------------------------------------------------------ command line
def expand(items):
    out = []
    for a in items:
        out += names(suite=a[6:]) if a.startswith("suite:") else [a]
    return out


def describe(name):
    d = data(name)
    X, y = d["X"], d["y"]
    sparse = not isinstance(X, np.ndarray)
    sq = X.multiply(X) if sparse else X * X
    rms, rows = np.sqrt(np.asarray(sq.mean(axis=0)).ravel()), np.asarray(sq.sum(axis=1)).ravel()
    live, e = rms[rms > 0], meta(name)["expected"]
    s = (f"{name}: n = {X.shape[0]}, d = {X.shape[1]}, K = {y.max() + 1} (expected {e}), column RMS {live.min():.3g} to "
         f"{live.max():.3g}, {(rms == 0).sum()} empty columns, squared row norm mean {rows.mean():.4g} max {rows.max():.4g}, "
         f"rarest class {np.bincount(y).min()} rows, held-out rows {0 if d['y_test'] is None else len(d['y_test'])}"
         + (f", sparse, density {X.nnz / X.shape[0] / X.shape[1]:.2g}" if sparse else ""))
    for lam in meta(name)["lams"]:
        f = ref_file(name, lam)
        if f.exists():
            r = json.loads(f.read_text())
            s += (f"\n  lam {lam} = {r['lam']:.4g}: F_ref = {r['fref']:.12g}, relative certificate "
                  f"{r['cert_relative']:.2e}, targets {r['reportable_targets']}")
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("list", "fetch", "ref", "describe"))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--suite")
    ap.add_argument("--status")
    ap.add_argument("--lam", default="main")
    ap.add_argument("--force", action="store_true", help="make the file again")
    ap.add_argument("--fresh-solve", action="store_true", help="ref: do not copy a value of the harness")
    ap.add_argument("--workers", type=int, default=1, help="ref: processes")
    ap.add_argument("--part", help="k/m: one part of the names, dealt out by decreasing size")
    ap.add_argument("--max-seconds", type=float, default=1500.0)
    a = ap.parse_args()
    if a.what == "list":
        for n in names(a.suite, a.status):
            m = meta(n)
            print(f"{n:24s} {m['suite']:10s} {m['status']:7s} {str(m['expected']):48s} b {m['b']:4d}  lam "
                  f"{','.join(m['lams'])}  family {m['family']}  {m['title']}")
        return
    todo = expand(a.names)
    if a.part:
        k, m = map(int, a.part.split("/"))
        assert 1 <= k <= m
        size = {n: np.prod([v for v in (meta(n)["expected"].get(q) for q in "ndK") if v] or [1.0], dtype=float) for n in todo}
        todo = sorted(todo, key=lambda n: (-size[n], n))[k - 1::m]
    jobs = [(a, n) for n in todo]
    if a.what == "ref" and a.workers > 1:
        import multiprocessing as mp
        with mp.Pool(a.workers) as pool:
            ok = pool.starmap(_command, jobs, chunksize=1)
    else:
        ok = [_command(*j) for j in jobs]
    sys.exit(0 if all(ok) else 1)


def _command(a, n):
    """fetch, describe or ref of one problem; False after an error (one problem must not stop the others)."""
    try:
        if a.what == "fetch":
            f = fetch(n, a.force)
            print(f"{n}: " + ("read from adam/data" if f is None else f"{f.name}, {f.stat().st_size / 1e6:.2f} MB"), flush=True)
        elif a.what == "describe":
            print(describe(n), flush=True)
        else:
            for lam in (meta(n)["lams"] if a.lam == "all" else [a.lam]):
                if ref_file(n, lam).exists() and not a.force:
                    print(f"{n} {lam}: present")
                else:
                    make_ref(n, lam, a.max_seconds, a.fresh_solve, log=lambda s: print(f"{n}: {s}", flush=True))
        return True
    except Exception as e:
        print(f"{n}: FAILED, {type(e).__name__}: {e}", flush=True)
        return False


if __name__ == "__main__":
    main()
