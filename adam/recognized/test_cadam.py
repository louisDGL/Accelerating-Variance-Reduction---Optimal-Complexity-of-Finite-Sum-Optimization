#!/usr/bin/env python3
"""Checks and timings of the compiled Adam (cadam.c, cadam.py), on synthetic data and on opened datasets only.

  python3 adam/recognized/test_cadam.py check                      against a plain numpy Adam: same iterates; every schedule, growing batches, both forms (Adam, Nesterov), the metric;
                                                                   dense, sparse, repeated values, lazy; both precisions
  python3 adam/recognized/test_cadam.py permutations               the generator of permutations in C against the uniform law and against numpy's
  python3 adam/recognized/test_cadam.py study NAMES                against the numpy engine of the study: median passes to 1e-3
  python3 adam/recognized/test_cadam.py single NAMES               float32 against float64: passes to 1e-3, 1e-6, 1e-9
  python3 adam/recognized/test_cadam.py plans NAMES [BATCHES]      seconds per pass of every version of the loops
  python3 adam/recognized/test_cadam.py speed NAMES [BATCHES]      seconds per pass against numpy, share of the peak speed (alone on a machine)
  python3 adam/recognized/test_cadam.py tune NAMES                 the whole of stage 1 of the design, its cost, the 20 best with and without shortening
NAMES: opened datasets of the harness, or syn:n:d:K (Gaussian rows of these sizes).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("adam/recognized", "adam/bench", "adam/tools"):
    sys.path.insert(0, str(ROOT / _p))
import cadam                 # noqa: E402  (first: it sets the number of threads)
import ctypes                # noqa: E402
import json                  # noqa: E402
import multiprocessing       # noqa: E402
import subprocess            # noqa: E402
import tempfile              # noqa: E402
import time                  # noqa: E402

import numpy as np           # noqa: E402
import scipy.sparse as sp    # noqa: E402

import core                  # noqa: E402

SMALL = "mushrooms,phishing,codrna,shuttle,ijcnn1,w8a,connect4,sensorless,mnist,rcv1"


def plain_metric(prob):
    """S, d x d, of the fixed metric P = S S' (written from the rules of the row method, with full matrices)."""
    X, lam, n = np.asarray(prob._X.todense()) if prob.sparse else prob._X, prob.lam, prob.n
    D = np.diag(1 / np.sqrt((X ** 2).mean(0) + 4 * lam))
    Z = X @ D
    u = Z.mean(0) / np.linalg.norm(Z.mean(0))
    e = np.sum(Z.mean(0) ** 2)
    rest = np.mean((Z ** 2).sum(1)) - e + n * lam / np.mean(1 / np.diag(D) ** 2)
    a = 1 - min(1, rest / (15 * e))
    S = D @ (np.eye(prob.d) - (1 - np.sqrt(1 - a)) * np.outer(u, u))
    P = D @ (np.eye(prob.d) - a * np.outer(u, u)) @ D
    assert np.abs(S @ S.T - P).max() < 1e-12 * np.abs(P).max()
    return S


def plain(prob, cfg, seed, passes):
    """Adam as written in Algorithm 1, no trick, on the permutations of core.batches. Returns W, the corrected average, the updates made."""
    c = dict(cadam.DEFAULT, **cfg)
    X, y, n, lam = prob._X, prob._y, prob.n, prob.lam
    b, k, a, b1, b2 = min(c["b"], n), c["sched"], c["a"], c["beta1"], c["beta2"]
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])                      # the stream of core.batches
    W = np.zeros((prob.K, prob.d))
    m, v, A, S, R = W.copy(), W.copy(), W.copy(), None, None
    if c["metric"]:                                                                             # W stands for V below
        S = plain_metric(prob)
        X, R = np.asarray(X @ S), S.T @ S
    reach = (1 - (1 - np.bincount(X.indices, minlength=prob.d) / n) ** b) if c["lazy"] else None
    t, kept, over = 0, 1.0, False
    for q in range(passes):
        if c["grow"]:
            b = min(n, c["b"] * 2 ** int(q / c["grow"] + 1e-9))
        U, rows = -(-n // b), draw.permutation(n)
        for i in range(U):
            p = q + i / U
            over = k in ("cos", "lin") and p >= a * (1 - 1e-14)
            if over:
                break
            lr = c["lr"] * {"const": lambda: 1.0, "sqrt": lambda: (t + 1) ** -0.5, "exp": lambda: a ** p, "inv": lambda: 1 / (1 + p / a),
                            "cos": lambda: 0.5 * (1 + np.cos(np.pi * p / a)), "lin": lambda: 1 - p / a}[k]()
            if c["warm"]:
                lr *= min(1.0, (p + 1 / U) / c["warm"])
            idx = rows[i * b:(i + 1) * b]
            g = np.asarray(core.residual_rows(X[idx] @ W.T, y[idx]).T @ X[idx]) / len(idx)
            on = slice(None)
            if c["lazy"]:
                on = np.unique(X[idx].indices)
                g = g[:, on] + lam * W[:, on] / reach[on]
            else:
                g = g + lam * (W if R is None else W @ R)
            t += 1
            m[:, on] = b1 * m[:, on] + (1 - b1) * g
            v[:, on] = b2 * v[:, on] + (1 - b2) * g * g
            num = m[:, on] / (1 - b1 ** t)
            if c["nest"]:                                                                       # Dozat 2016, beta1 constant
                num = b1 * m[:, on] / (1 - b1 ** (t + 1)) + (1 - b1) * g / (1 - b1 ** t)
            W[:, on] -= lr * num / (np.sqrt(v[:, on] / (1 - b2 ** t)) + c["eps"])
            w = min(1.0, 1 / (c["tau"] * U))
            A += w * (W - A)
            kept *= 1 - w
        if over:
            break
    A = A / (1 - kept)
    return (W, A, t) if S is None else (W @ S.T, A @ S.T, t)


def shapes_of_check():
    """(K, d, configurations). No batch size is a multiple of an odd K: a first batch with as many rows of every class has gradients that are zero up to rounding."""
    H = [("const", 0), ("sqrt", 0)] + [("exp", q) for q in (0.5, 0.75, 0.9, 0.95, 0.98)] + [(k, T) for k in ("cos", "lin") for T in (3, 10, 30, 60, 100)]
    base = [dict(lr=0.05, b=32, sched=k, a=a, avg="ema1", nest=i % 2) for i, (k, a) in enumerate(H)]
    base += [dict(lr=0.05, b=8, avg="ema1"), dict(lr=0.05, b=128, avg="ema1", warm=1.0, nest=1), dict(lr=0.1, b=2048, avg="ema1"),
             dict(lr=0.02, b=16, avg="ema1", warm=1.0, sched="cos", a=7), dict(lr=0.02, b=32, beta1=0.5, beta2=0.99, eps=1e-3, avg="ema1", nest=1),
             dict(lr=0.02, b=32, beta1=0.95, beta2=0.9, eps=1e-10, avg="ema1", sched="lin", a=10), dict(lr=0.02, b=5, avg="ema1", tau=0.25, nest=1),
             dict(lr=0.02, b=1, avg="ema1", tau=2.0), dict(lr=0.05, b=11, sched="inv", a=2, avg="ema1", nest=1), dict(lr=0.05, b=19, sched="inv", a=5, avg="ema1", grow=3.0, tau=0.5),
             dict(lr=0.05, b=32, sched="exp", a=0.8, avg="ema1", grow=0.5, nest=1), dict(lr=0.02, b=32, beta1=0.0, beta2=0.99, avg="ema1", nest=1)]
    return [(K, d, base if d < 1000 else base[2::9]) for K, d in ((2, 3), (2, 30), (3, 13), (6, 2), (7, 21), (10, 30), (26, 17), (2, 1700), (3, 1700))]


def check_one(job):
    K, d, cfgs = job
    rng, n = np.random.default_rng(0), 503
    worst, bad, text = {}, 0, []
    X = rng.standard_normal((n, d))
    S = sp.csr_matrix(X * (rng.random((n, d)) < 0.2))
    X[:, -1] = 1.0
    y = np.argmax(X @ rng.standard_normal((d, K)) + rng.gumbel(size=(n, K)), 1)
    y[:K] = range(K)
    Z = (rng.random((n, d)) < 0.15) * 1.0                                                       # 0/1 columns and counts, scaled
    Z[:, ::3] = np.maximum(0, rng.poisson(0.2, (n, len(range(0, d, 3)))))
    Z /= Z.std(0)
    raw = Z + 0.3 * rng.random(d)                                                               # for the metric: rows with a common direction
    Z -= Z.mean(0)
    Z[:, -1] = raw[:, -1] = 1.0
    dense, sparse, onehot, dense1, sparse1, onehot1 = (core.Problem(a, b, y, 1 / n) for a, b in (
        ("dense", X), ("sparse", S), ("repeated", Z), ("dense", X + 0.7), ("sparse", abs(S) + sp.csr_matrix(S != 0) * 1.0), ("repeated", raw)))
    cases = [(dense, 0, dict(form="dense", blas=0)), (dense, 0, dict(form="dense", blas=1)), (dense, 0, dict(form="csr", wait=0)),
             (sparse, 0, dict(wait=0)), (sparse, 0, dict(wait=1)), (sparse, 0, dict(wait=1, unit=8)), (sparse, 0, None), (onehot, 0, dict(form="dense", blas=0)), (onehot, 0, dict(form="csr"))]
    cases += [(p, 1, dict(form=f, blas=bl)) for p, f, bl in ((dense1, "dense", 0), (dense1, "dense", 1), (dense1, "csr", 0), (sparse1, "csr", 0), (onehot1, "dense", 0), (onehot1, "csr", 0))]
    share = [1 - (1 - cadam.metric(p)[2]) ** 2 for p in (dense1, sparse1, onehot1)]
    if min(share) < 0.2:
        text.append(f"K {K} d {d}: the metric has no common direction {share}")
        bad += 1
    for cfg in cfgs:
        ref = {}
        for prob, met, force in cases:
            c = dict(cfg, lazy=int(force is None), metric=met)
            if c["lazy"] and (c["grow"] if "grow" in c else 0):
                continue
            key = (prob.name, c["lazy"], met)
            if key not in ref:
                ref[key] = plain(prob, c, 1, 10)
            W, A, t = ref[key]
            for dtype in ("float64", "float32"):
                r = cadam.run_full(prob, c, 1, 10, (), perm="numpy", dtype=dtype, trace=True, **(force or {}))
                e = [np.linalg.norm(r["W"] - W) / np.linalg.norm(W), np.linalg.norm(r["A"] - A) / np.linalg.norm(A)]
                if dtype == "float64":
                    F = prob.objective(r["W"])
                    e.append(max(abs(cadam.objective(prob, r["W"], f, bl) - F) / F for f, bl in ((("dense", 0), ("dense", 1), ("csr", 0)) if not prob.sparse else (("csr", 0),))))
                    e[2] = max(e[2], abs(r["points"][-1][2] - F) / F)
                    k = len(r["points"]) // 2                                                   # the iterates of the checkpoints: the last one, and one on the way
                    e[2] = max(e[2], abs(prob.objective(r["trace"][k]) / r["points"][k][3] - 1), np.abs(r["trace"][-1] - r["A"]).max() / np.abs(r["A"]).max())
                ok = max(e) < (1e-9 if dtype == "float64" else 1e-3) and r["points"][-1][4] == t
                bad += not ok
                if not ok:
                    text.append(f"DIFFERENT K {K} d {d} {prob.name} {c} {force} {dtype} {e} updates {r['points'][-1][4]} {t}")
                q = (prob.name + " metric" * met, "lazy" if force is None else str(force), dtype)
                worst[q] = np.maximum(worst.get(q, 0), (e + [0])[:3])
    return worst, bad, text


def check():
    """Largest relative distances after 10 passes, per family of cases; fails above 1e-9 (double) or 1e-3 (float32). (No case where a gradient is
    zero up to rounding: Adam then follows the sign of the rounding error, in numpy too.)"""
    worst, bad = {}, 0
    jobs = sorted(shapes_of_check(), key=lambda j: -j[0] * j[1])
    with multiprocessing.get_context("fork").Pool(min(8, len(os.sched_getaffinity(0)))) as pool:
        for w, k, text in pool.imap(check_one, jobs, chunksize=1):
            bad += k
            print(*text[:6], *(["... %d more" % (len(text) - 6)] if len(text) > 6 else []), sep="\n" if text else "", end="\n" if text else "", flush=True)
            for q, e in w.items():
                worst[q] = np.maximum(worst.get(q, 0), e)
    for q, e in worst.items():
        print(f"{q[0]:16s}{q[1]:32s}{q[2]:9s} iterate {e[0]:.1e}  average {e[1]:.1e}  objective {e[2]:.1e}")
    print("check:", "FAILED, %d cases" % bad if bad else "passed")
    return bad


def permutations():
    """The generator in C: place of every row over many seeds and passes against the uniform law (chi-square, and pairs of neighbours), and the passes
    to 1e-3 on phishing with 200 seeds of each generator (Kolmogorov-Smirnov)."""
    from scipy import stats
    so, n = cadam.lib(), 24
    for m in (1, 2, 5):
        P = np.zeros((40000, n), dtype=np.int32)
        for s in range(len(P)):
            so.permutation(ctypes.c_int64(s), ctypes.c_void_p(P[s].ctypes.data), ctypes.c_int64(n), ctypes.c_int64(m))
        assert (np.sort(P, 1) == np.arange(n)).all()
        c = np.array([np.bincount(P[:, j], minlength=n) for j in range(n)])
        q = np.bincount(P[:, 3] * n + P[:, 4], minlength=n * n).reshape(n, n)[~np.eye(n, dtype=bool)]
        e = len(P) / n
        print(f"permutation {m}: places p = {stats.chi2.sf(((c - e) ** 2 / e).sum(), (n - 1) ** 2):.3f}, neighbours p = {stats.chisquare(q).pvalue:.3f}")
    p = core.load_problem("phishing")
    a, b = ([passes_to(cadam.run(p, dict(lr=0.02, sched="exp", a=0.85), s, 40, (1e-3,), perm=k), 1e-3) for s in range(200)] for k in ("numpy", "c"))
    print(f"phishing, passes to 1e-3, 200 seeds: numpy quartiles {np.percentile(a, [25, 50, 75])}, C {np.percentile(b, [25, 50, 75])}, "
          f"KS p = {stats.ks_2samp(a, b).pvalue:.3f}")


def passes_to(pts, t, col=2):
    return next((p[0] for p in pts if p[col] <= t), float("inf"))


def study(names):
    """The runs of _adam_fair.py (order rr) in a private copy: the same permutations, then those of the generator in C, seeds 10 to 14."""
    d = Path.home() / "adam-study-v2" / "adam_fair" / "adam" / "bench" / "methods"
    sys.path.insert(0, str(d))
    import _adam_fair as fair
    for nm in names:
        p = core.load_problem(nm)
        for lr, q in ((0.02, 0.85), (0.005, 0.95)):
            res = {"numpy engine": [], "C, same permutations": [], "C, own permutations": []}
            grid = [x for x in core.checkpoint_grid(40)]
            dist = 0.0
            for s in range(10, 15):
                rec = core.Recorder(p, 40, stop_gap=1e-3)
                W = fair.run(p, {"lr": lr, "q": q}, s, rec, "exp", "rr")
                rec.finish()
                res["numpy engine"].append(passes_to(rec.points, 1e-3))
                c = dict(lr=lr, sched="exp", a=q, b=p.b)
                for lab, perm in (("C, same permutations", "numpy"), ("C, own permutations", "c")):
                    r = cadam.run_full(p, c, s, 40, (1e-3,), perm=perm, grid=grid, upp=p.n / p.b)
                    res[lab].append(passes_to(r["points"], 1e-3))
                    if perm == "numpy" and rec.updates == r["points"][-1][4]:
                        dist = max(dist, np.linalg.norm(W - r["W"]) / np.linalg.norm(W))
            print(f"{nm:11s} lr {lr:g} q {q:g}  median passes to 1e-3: " + "  ".join(f"{k} {np.median(v):.4g}" for k, v in res.items())
                  + f"  | largest distance of the last iterates {dist:.1e}", flush=True)


def single(names):
    """float32 against float64 on the same permutations: first checkpoint at each gap, three seeds."""
    for nm in names:
        p = core.load_problem(nm)
        for cfg in (dict(lr=0.03, sched="cos", a=60), dict(lr=0.01, sched="exp", a=0.9), dict(lr=0.1, sched="lin", a=100), dict(lr=0.01, sched="cos", a=100, b=32),
                    dict(lr=0.01, sched="cos", a=1500), dict(lr=0.003, sched="lin", a=1500, b=32)):
            T = max(100, cfg["a"])
            out = []
            for s in range(3):
                a, b = (cadam.run_full(p, cfg, s, T, (1e-9,), dtype=t) for t in ("float64", "float32"))
                out.append([(passes_to(a["points"], g), passes_to(b["points"], g)) for g in (1e-3, 1e-6, 1e-9)] + [(a["points"][-1][2], b["points"][-1][2])])
            print(f"{nm:11s} {json.dumps(cfg):58s}" + " | ".join(" ".join(f"{x:.4g}/{z:.4g}" for x, z in o) for o in out), flush=True)


PEAK = """#include <immintrin.h>
#include <time.h>
double peak(void) { __m256d a[10], c = _mm256_set1_pd(0.999999); double best = 0; struct timespec s, e;
 for (int k = 0; k < 5; k++) { for (int i = 0; i < 10; i++) a[i] = _mm256_set1_pd(i); clock_gettime(CLOCK_MONOTONIC, &s);
  __m256d a0=a[0],a1=a[1],a2=a[2],a3=a[3],a4=a[4],a5=a[5],a6=a[6],a7=a[7],a8=a[8],a9=a[9];
  for (long j = 0; j < 40000000; j++) { a0=_mm256_fmadd_pd(a0,c,c);a1=_mm256_fmadd_pd(a1,c,c);a2=_mm256_fmadd_pd(a2,c,c);a3=_mm256_fmadd_pd(a3,c,c);a4=_mm256_fmadd_pd(a4,c,c);
   a5=_mm256_fmadd_pd(a5,c,c);a6=_mm256_fmadd_pd(a6,c,c);a7=_mm256_fmadd_pd(a7,c,c);a8=_mm256_fmadd_pd(a8,c,c);a9=_mm256_fmadd_pd(a9,c,c); }
  clock_gettime(CLOCK_MONOTONIC, &e); volatile __m256d z = a0+a1+a2+a3+a4+a5+a6+a7+a8+a9; (void)z;
  double g = 1.6 / (e.tv_sec - s.tv_sec + 1e-9 * (e.tv_nsec - s.tv_nsec)); if (g > best) best = g; } return best; }"""


def peak():
    """Multiply-adds of doubles per nanosecond of one core (vectors of four), measured."""
    with tempfile.TemporaryDirectory() as t:
        Path(t, "p.c").write_text(PEAK)
        subprocess.run(["gcc", "-O2", "-march=native", "-shared", "-fPIC", "-o", t + "/p.so", t + "/p.c"], check=True)
        so = ctypes.CDLL(t + "/p.so")
        so.peak.restype = ctypes.c_double
        return so.peak()


def pass_seconds(p, b, passes=None, seconds=0.15, avg="none", **kw):
    """Seconds of one pass after the first one, preparation excluded: best of three runs."""
    if passes is None:
        q = cadam.run_full(p, dict(b=b, lr=1e-3, avg=avg), 0, 1, (), grid=[1], **kw)
        passes = int(min(200, max(3, seconds / (q["points"][0][1] - q["setup"]))))
    best = float("inf")
    for s in range(3):
        q = cadam.run_full(p, dict(b=b, lr=1e-3, avg=avg), s, passes, (), grid=[1, passes], timed=True, **kw)["points"]
        best = min(best, (q[1][1] - q[0][1]) / (passes - 1))
    return best


def forms(p):
    f = [] if p.sparse else [("rows", dict(form="dense", blas=0)), ("blas", dict(form="dense", blas=1))]
    if cadam.density(p) < 0.6:
        f += [("csr", dict(form="csr", blas=0, wait=0))] + ([("wait", dict(form="csr", blas=0, wait=1))] if p.sparse else [])
    return f


def plans(names, bs):
    pk = peak()
    print(f"peak: {pk:.1f} multiply-adds of doubles per ns; below: ms per pass (first line: preparation in ms)")
    for nm in names:
        p = problem(nm)
        print(f"{nm} n {p.n} d {p.d} K {p.K} density {cadam.density(p):.3f}")
        for dt in ("float64", "float32"):
            print("   ", dt, "prepare", {f: round(1e3 * cadam.prepare(p, f, dt)["seconds"], 2) for f in ({x[1].get("form", "csr") for x in forms(p)})})
            for b in bs:
                r = {k: 1e3 * pass_seconds(p, b, dtype=dt, seconds=0.05, **f) for k, f in forms(p)}
                print(f"      b {b:5d}  " + "  ".join(f"{k} {v:8.3f}" for k, v in r.items()) + f"   plan {cadam.plan(p, b, dt)}", flush=True)


def synthetic(name):
    """syn:n:d:K, Gaussian rows: sizes met in the suites, no real data."""
    n, d, K = (int(x) for x in name.split(":")[1:])
    rng = np.random.default_rng(0)
    return core.Problem(name, rng.standard_normal((n, d)), np.r_[np.arange(K), rng.integers(0, K, n - K)], 1 / n)


def problem(name):
    return synthetic(name) if name.startswith("syn:") else core.load_problem(name)


def numpy_seconds(p, b, seconds=0.3):
    """The loop of _adam_fair.py (expressions of adam/bench/methods/adam.py), one pass, no evaluation: best of up to three passes."""
    W = np.zeros((p.K, p.d))
    m, v, n, lam = W.copy(), W.copy(), p.n, p.lam
    stream, best, t, used = core.batches(p, 0, b, "rr"), float("inf"), 0, 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(-(-n // b)):
            lr = 1e-3 * 0.9 ** (t * b / n)
            idx = next(stream)
            g = p.backproject(p.residuals(W, idx), idx) / len(idx) + lam * W
            t += 1
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        e = time.perf_counter() - t0
        best, used = min(best, e), used + e
        if used > seconds:
            break
    return best


def pin():
    """One fixed core for the timings: the fastest kind of the allowed ones (hybrid processors have two kinds, 2.5 times apart in peak speed)."""
    def khz(c):
        try:
            return int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq").read())
        except OSError:
            return 0
    cpus = sorted(os.sched_getaffinity(0), key=lambda c: (-khz(c), c))
    for c in cpus[:1]:
        os.sched_setaffinity(0, {c})
        return f"core at {khz(c) / 1e6:.1f} GHz at most, slowest allowed core {khz(cpus[-1]) / 1e6:.1f} GHz, load {os.getloadavg()[0]:.1f}"


def speed(names, bs):
    """Table of seconds per pass, and the fit  ms = 1e-6 (n (a0 + a1 Ke) + a2 Ke n d + U (a3 + a4 Ke d))  over the dense problems, U = ceil(n/b)."""
    where = pin()
    pk, rows = peak(), []
    cpu = open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip("\t: ")
    print(f"{cpu}, {where}; peak {pk:.1f} multiply-adds of doubles per ns; ms per pass; share: (2 Ke nonzeros) / (time x peak), peak doubled for float32")
    for nm in names:
        p = problem(nm)
        Ke, nnz = (1 if p.K == 2 else p.K), (p._X.nnz if p.sparse else p.n * p.d)
        pl = cadam.plan(p, 128)
        if pl["form"] == "csr" and not p.sparse:
            nnz = int((p._X != 0).sum())
        prep = [1e3 * cadam.prepare(p, cadam.plan(p, 128, t)["form"], t)["seconds"] for t in ("float64", "float32")]
        print(f"{nm}: n {p.n} d {p.d} K {p.K} density {cadam.density(p):.3f} {pl} preparation {prep[0]:.2f} / {prep[1]:.2f} ms")
        for b in bs:
            if b > p.n:
                continue
            t = [1e3 * pass_seconds(p, b, dtype=x) for x in ("float64", "float32")]
            ta = 1e3 * pass_seconds(p, b, avg="ema1")
            tn = 1e3 * numpy_seconds(p, b)
            sh = [2 * Ke * nnz / (t[k] * 1e6 * pk * (k + 1)) for k in (0, 1)]
            print(f"   b {b:5d}  double {t[0]:9.3f} ({100 * sh[0]:3.0f} %)  with average {ta:9.3f}  float32 {t[1]:9.3f} ({100 * sh[1]:3.0f} %)  "
                  f"numpy {tn:9.3f}  numpy/double {tn / t[0]:6.1f}", flush=True)
            if pl["form"] == "dense":
                rows.append((nm, b, p.n, p.d, Ke, t[0], t[1]))
    for k, dt in ((5, "float64"), (6, "float32")):
        A = np.array([[r[2], r[2] * r[4], r[4] * r[2] * r[3], -(-r[2] // r[1]), -(-r[2] // r[1]) * r[4] * r[3]] for r in rows], dtype=float)
        y = np.array([r[k] * 1e6 for r in rows])
        from scipy.optimize import nnls
        c = nnls(A / y[:, None], np.ones(len(y)))[0]
        e = A @ c / y
        print(f"fit {dt}: ns per pass = n ({c[0]:.2f} + {c[1]:.2f} Ke + {c[2]:.4f} Ke d) + ceil(n/b) ({c[3]:.1f} + {c[4]:.3f} Ke d); "
              f"fitted / measured from {e.min():.2f} to {e.max():.2f}, median {np.median(e):.2f}")


def tune(names, _=None):
    """The whole of stage 1 on each problem, with and without the shortening of hopeless runs: time, and the 20 best of both."""
    w = min(8, len(os.sched_getaffinity(0)))
    for nm in names:
        p = problem(nm)
        cfgs = cadam.stage1(p.n)
        sec = {b: pass_seconds(p, b, dtype="float32", seconds=0.02) for b in sorted({c["b"] for c in cfgs})}
        res = {}
        for keep in (20, 0):
            t0 = time.perf_counter()
            res[keep] = cadam.grid(p, cfgs, (0, 1), 100, w, keep=keep, pass_seconds=sec)
            wall = time.perf_counter() - t0
            r = [x for x in res[keep] if "cpu" in x]
            print(f"{nm}: {len(cfgs)} configurations, keep {keep}: {wall:.1f} s on {w} processes, {sum(x['cpu'] for x in r):.0f} s of processor, "
                  f"{sum(x['passes'] for x in r) / len(res[keep]):.1f} passes per run", flush=True)
        for g, x in enumerate(cadam.TARGETS):
            for lab, u in (("passes", None), ("seconds", sec)):
                a, b = (cadam.best(cfgs, res[k], g, 20, u) for k in (20, 0))
                same = np.allclose([q[0] for q in a], [q[0] for q in b]) if len(a) == len(b) else False
                top = b[0] if b else None
                print(f"   gap {x:g} in {lab}: same 20 best scores: {same}; best "
                      + (f"{top[0]:.4g} ({top[2]}) {json.dumps({k: cfgs[top[1]][k] for k in ('lr', 'sched', 'a', 'b')})}" if top else "none arrives"), flush=True)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    names = (rest[0] if rest else SMALL).split(",")
    bs = [int(x) for x in rest[1].split(",")] if len(rest) > 1 else [8, 32, 128, 512, 2048]
    if cmd == "check":
        sys.exit(1 if check() else 0)
    if cmd == "permutations":
        sys.exit(permutations())
    {"study": study, "single": single}[cmd](names) if cmd in ("study", "single") else {"plans": plans, "speed": speed, "tune": tune}[cmd](names, bs)
