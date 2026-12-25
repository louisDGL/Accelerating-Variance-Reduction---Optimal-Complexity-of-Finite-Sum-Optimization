#!/usr/bin/env python3
"""Suites F and G: two published benchmarks made to compare OPTIMIZERS on the loss of this study
(design: paper/adam/notes/v3_recognized_benchmarks.md, Sections 1 and 3; interface: README.md, Section 2).

SUITE F, "bopt": Benchopt, L2-regularized logistic regression (Moreau et al., arXiv:2206.13424; code
github.com/benchopt/benchmark_logreg_l2, files read at the commits 92b6fec2 and c96744d). Names bopt_<name> (raw columns) and
bopts_<name> (scaled columns).
  problem        sum of log(1 + exp(-y x.w)) + (lambda/2) |w|^2, eq. (2), PDF p. 4. Divided by n, and written as a two-class
                 softmax with W = (-w/2, w/2) (`binary_to_softmax`), it is our problem with lam = 2 lambda / n
  lambda         0.1, 1, 10: Figure D.1, PDF p. 27; Figure 3 uses 1, hence "main". (The code of today multiplies these by a
                 constant of the data; the paper does not, and we follow the paper)
  files          datasets/*.py, with the names of the package libsvmdata: `ijcnn1` (49,990 rows, not the .tr part), `madelon`,
                 `news20.binary` (all its rows), `rcv1.binary` = rcv1_train.binary (20,242 rows; min_nnz=0: no column removed)
  adult          datasets/adult.py: OpenML 1590, all the 48,842 rows, pandas.get_dummies: the numeric columns first, then one
                 0/1 column per declared category; a missing entry gives zeros
  scaled         StandardScaler(with_mean=False): columns divided by their standard deviation (divisor n), never centred,
                 for dense and sparse data; a constant column is left as it is
  intercept      none here (their variant with a free intercept is outside our problem class); start at 0
  time limits, seconds, solvers: not here (timing.py)

SUITE G, "dad": the LIBSVM softmax problems of D-Adaptation (Defazio and Mishchenko, arXiv:2301.07733, Section 7.1, PDF p. 11;
Figure 2, p. 12; Table 3, p. 40), used again by Schedule-Free (Defazio et al., arXiv:2405.15682, Section 4.3 and Figure 8,
p. 12; Appendix G.1, p. 30). Names dad_<name>; 11 of the 12, without aloi (1,000 classes).
  stated         batch 16, 100 epochs, no decay, 10 seeds; Adam's step chosen by a grid search on the final accuracy; step
                 divided by 10 at epochs 60, 80 and 95 (D-Adaptation), or linear decay to 0 with beta2 = 0.95 (Schedule-Free);
                 grid of powers of two (Schedule-Free); training accuracy ("no standard train/test splits"); files "used
                 without modifications" (Schedule-Free, G.1)
  not stated     which file when LIBSVM has several, bias, start, order of the rows, limits of the grid, which iterate, and
                 beta1 (Table 3 prints "Momentum 0.0", the text says "defaults", 0.9 for Adam). The code of these experiments is
                 in neither repository
  our choices    fixed on the four opened problems by comparison with the published accuracies and curves (test_optsuites.py):
                 - a column of ones: letter reaches 77.7 with it and 76.1 without (published 77.8);
                 - the complete training file, not its part `.tr`: letter reaches 78.2 on letter.scale.tr;
                 - the `.scale` file when there are two: on sensorless the published curve jumps by several points at epoch 60, as
                   ours on Sensorless.scale and not on the raw file. Hence vehicle.scale and vowel.scale;
                   NOT REPRODUCED: with the grid 2^-14 to 2^2 our tuned Adam reaches 90.4 there, not 89.5. The step 2^-4 gives 89.7
                   (89.5 on the `.tr` part): their grid may have ended near it (a guess). The three other
                   problems agree within 0.1 point (linear decay: within 0.35);
                 - smallNORB: the version of 2,048 columns (cost; the same file as suite E). The papers do not say which;
                 - beta1 = 0.9, start at 0, a new permutation per epoch, last iterate: a random start or beta1 = 0 changes the best
                   accuracy by less than 0.15 point, except beta1 = 0 on sensorless (0.45 lower); one seed
  ridge          "none": 0, the original (accuracy only: no reference value exists, the minimum may not be attained);
                 "main": 1/n, our variant, the column of ones being penalized like the others

A fresh problem is refused by `build` until the method is frozen. Raw files that adam/tools/get_data.py knows stay where it puts
them; the others are kept once in adam/data/recognized/raw_<file>.npz; the columns are scaled at each reading.

  python3 adam/recognized/optsuites.py table               # both suites, from public sizes only
  python3 adam/recognized/optsuites.py checksum NAMES      # download again (in memory), compare with the disk, print SHA-256
  python3 adam/recognized/optsuites.py rows NAME LAM       # reference value of a two-class problem with d far above n (n = 20,000: 7 GB)
"""
import bz2
import hashlib
import io
import lzma
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (ROOT / "adam" / "tools", ROOT / "adam" / "bench", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import get_data  # noqa: E402

DIRECT = True                            # for problems.py: no second copy, `build` reads the raw files
RAW = ROOT / "adam" / "data" / "recognized"
LIBSVM = get_data.BASE
OPENML_ADULT = 1590

# raw file -> (path in the LIBSVM collection, rows, columns, classes, name in get_data.py or None). Sizes: index pages binary.html
# and multiclass.html of the collection, read on 25 December 2026 (public metadata; no fresh file was opened).
FILES = {
    "ijcnn1": ("binary/ijcnn1.bz2", 49990, 22, 2, "ijcnn1"),
    "madelon": ("binary/madelon", 2000, 500, 2, "madelon"),
    "news20.binary": ("binary/news20.binary.bz2", 19996, 1355191, 2, None),
    "rcv1": ("binary/rcv1_train.binary.bz2", 20242, 47236, 2, "rcv1"),
    "adult": ("OpenML %d" % OPENML_ADULT, 48842, 105, 2, None),
    "dna": ("multiclass/dna.scale", 2000, 180, 3, "dna"),
    "glass": ("multiclass/glass.scale", 214, 9, 6, None),
    "iris": ("multiclass/iris.scale", 150, 4, 3, None),
    "letter": ("multiclass/letter.scale", 15000, 16, 26, "letter"),
    "pendigits": ("multiclass/pendigits", 7494, 16, 10, "pendigits"),
    "sensorless": ("multiclass/Sensorless.scale", 58509, 48, 11, None),
    "smallnorb": ("multiclass/smallNORB-32x32.xz", 24300, 2048, 5, "smallnorb"),
    "usps": ("multiclass/usps.bz2", 7291, 256, 10, "usps"),
    "vehicle": ("multiclass/vehicle.scale", 846, 18, 4, None),
    "vowel": ("multiclass/vowel.scale", 528, 10, 11, None),
    "wine": ("multiclass/wine.scale", 178, 13, 3, None),
}
# SHA-256 of the raw file as distributed (compressed when it is). None: to fill at the download (command `checksum`)
SHA256 = dict({k: None for k in FILES}, **{
    "ijcnn1": "450dee8470b168e47b9fae1fc160396b8a809c675737837fce3acd51dcdc0481",
    "news20.binary": "2659afadb07f109afb57a7fc1ebc13b12581284fadab05b986a25c7d00690b69",
    "rcv1": "dda0c6381811484e284e70dd0641335917debce50948346416fde7fb32fad2e2",
    "letter": "ce2c7df15cc5742dc4382d59079181c97c21e0beaa0af53c84cc5745c69f1020",
    "pendigits": "6e8a2f318a24d97d26a9c381642621dc955fed73ec44c4d417bd7afbb47ed67c",
    "sensorless": "52581a6b9cadba25a6727a0429d82b0b4d3abdad62ebefc8efb2734d1caa1296",
    "usps": "3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f"})
MD5_ADULT = "bb6510925e5d4b23d136715febb2cdf5"       # of OpenML, compared by scikit-learn at the download

FRESH = {"madelon", "dna", "glass", "iris", "smallnorb", "vehicle", "vowel", "wine"}
FAMILY = {"dna": "splice/dna", "news20.binary": "news20"}          # names used by cc18.py and promise.py
BOPT = ("adult", "ijcnn1", "madelon", "news20.binary", "rcv1")
DAD = ("dna", "glass", "iris", "letter", "pendigits", "sensorless", "smallnorb", "usps", "vehicle", "vowel", "wine")
BIAS = True                                                         # suite G: a last column of ones
# final training accuracy (per cent) of tuned Adam, D-Adaptation, Figure 2; the opened problems only
PUBLISHED = {"dad_letter": 77.8, "dad_pendigits": 96.2, "dad_usps": 98.6, "dad_sensorless": 89.5}
# the same for the linear decay ("LD Schedule") of Schedule-Free, Figure 8
PUBLISHED_LINEAR = {"dad_letter": 77.8, "dad_pendigits": 96.0, "dad_usps": 98.9, "dad_sensorless": 89.2}


def _tasks():
    T = {}
    for k in BOPT:
        for pre, what in (("bopt_", "raw columns"), ("bopts_", "columns divided by their standard deviation")):
            path, n, d, K, _ = FILES[k]
            T[pre + k] = {"suite": "bopt", "title": k + ", " + what, "b": 128, "expected": {"n": n, "d": d, "K": K},
                          "lams": {"main": lambda n: 2.0 / n, "l01": lambda n: 0.2 / n, "l10": lambda n: 20.0 / n},
                          "note": "lambda = 1 (main), 0.1 (l01), 10 (l10) on the sum of the losses; batch: ours", "file": k}
    for k in DAD:
        path, n, d, K, _ = FILES[k]
        T["dad_" + k] = {"suite": "dad", "title": k, "b": 16, "expected": {"n": n, "d": d + BIAS, "K": K},
                         "lams": {"main": lambda n: 1.0 / n, "none": lambda n: 0.0},
                         "note": "`none`: training accuracy only, no reference value", "file": k}
    for t in T.values():
        k = t["file"]
        t.update(status="fresh" if k in FRESH else "opened", family=FAMILY.get(k, k), abs_target=None,
                 source=(LIBSVM if k != "adult" else "") + FILES[k][0], sha256=SHA256[k])
    return T


TASKS = _tasks()


# ------------------------------------------------------------------ raw files
def _unlock(k):
    if k in FRESH:
        from problems import lock                    # here and not above: problems.py imports this module
        lock(k)


def _download(k):
    """Bytes of the raw file, as distributed. Nothing is written."""
    _unlock(k)
    req = urllib.request.Request(LIBSVM + FILES[k][0], headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def _parse(k, raw):
    """(X CSR, labels 0..K-1 in the sorted order of the original ones) of a file of the collection."""
    from sklearn.datasets import load_svmlight_file
    path, _, d, _, _ = FILES[k]
    raw = bz2.decompress(raw) if path.endswith(".bz2") else lzma.decompress(raw) if path.endswith(".xz") else raw
    X, y = load_svmlight_file(io.BytesIO(raw), n_features=d, zero_based=False)
    X.sort_indices()
    return X, np.unique(y, return_inverse=True)[1].astype(np.int64)


def _adult():
    """Their datasets/adult.py, line by line; the file of OpenML goes to a temporary folder. scikit-learn checks its MD5."""
    import pandas as pd
    from sklearn.datasets import fetch_openml
    with tempfile.TemporaryDirectory() as tmp:
        a = fetch_openml(data_id=OPENML_ADULT, as_frame=True, data_home=tmp, parser="liac-arff")
    X = pd.get_dummies(a.data).values.astype("float")
    if a.details["md5_checksum"] != MD5_ADULT:
        raise RuntimeError("adult: the file is not the recorded one")
    return X, np.unique(np.asarray(a.target, dtype=str), return_inverse=True)[1].astype(np.int64), MD5_ADULT


def _write(f, **arrays):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(".%s.%d.npz" % (f.stem, os.getpid()))
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, f)


def raw(k):
    """(X, y) of the raw file k, dense or CSR, downloaded if it is not on the disk; sizes checked against the index."""
    _unlock(k)
    known = FILES[k][4]
    f = RAW / ("raw_%s.npz" % k)
    if known:
        if not os.path.exists(os.path.join(get_data.DATA, known + ".npz")):
            get_data.fetch(known)
        X, y = get_data.load(known)
    else:
        import scipy.sparse as sp
        if not f.exists():
            if k == "adult":
                X, y, md5 = _adult()
                X, extra = sp.csr_matrix(X), {"md5": np.array(md5)}
            else:
                b = _download(k)
                h = hashlib.sha256(b).hexdigest()
                if SHA256[k] not in (None, h):
                    raise RuntimeError("%s: the file is not the recorded one (SHA-256 %s)" % (k, h))
                (X, y), extra = _parse(k, b), {"sha256": np.array(h)}
            _write(f, data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape), y=y,
                   source=np.array(source_url(k)), **extra)
        with np.load(f) as z:
            X, y = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])), z["y"]
        X = X if k == "news20.binary" else X.toarray()
    got, want = (X.shape[0], X.shape[1], int(y.max()) + 1), FILES[k][1:4]
    if got != want:
        raise RuntimeError("%s: sizes %s, the index says %s" % (k, got, want))
    return X, y


def source_url(k):
    return FILES[k][0] if k == "adult" else LIBSVM + FILES[k][0]


def build(name):
    """Interface of the README: training rows, labels; no held-out rows (neither suite is judged on them here)."""
    k = TASKS[name]["file"]
    X, y = raw(k)
    if name.startswith("bopts_"):
        from sklearn.preprocessing import StandardScaler
        X = StandardScaler(with_mean=False).fit_transform(X)
    elif name.startswith("dad_") and BIAS:
        X = np.column_stack([X, np.ones(len(y))])
    return {"X": X, "y": y, "X_test": None, "y_test": None, "info": {"source": source_url(k)}}


# ------------------------------------------------------------------ the metric of suite G and the published Adam
def accuracy(problem, W):
    """Share of the training rows whose largest score is the one of their class (between 0 and 1)."""
    return float(np.mean(np.asarray(problem._X @ W.T).argmax(axis=1) == problem._y))


def binary_to_softmax(w):
    """2 x d matrix of the two-class softmax that has the same loss as the binary vector w (label 1 is the class +1)."""
    w = np.asarray(w, dtype=np.float64).ravel()
    return np.stack([-w / 2, w / 2])


def step_factor(epoch, epochs=100, schedule="cuts"):
    """"cuts": divided by 10 at 60, 80 and 95 % of the epochs (D-Adaptation, Table 3)."""
    if schedule != "cuts":
        raise ValueError(schedule)
    return 0.1 ** sum(epoch >= round(c * epochs) for c in (0.60, 0.80, 0.95))


def train_adam(problem, lr, seed, epochs=100, b=16, beta1=0.9, beta2=0.999, eps=1e-8, schedule="cuts", curve=False):
    """Adam as D-Adaptation describes it, on the problem with its own lam (0 for the original): start at 0, a new
    permutation at every epoch, last batch shorter, last iterate. schedule "linear": to zero at the last update
    (Schedule-Free; then beta2 = 0.95). Returns W, or (W, [accuracy after each epoch])."""
    X, y, n, lam = problem._X, problem._y, problem.n, problem.lam
    rng, rows = np.random.default_rng(seed), np.arange(b)
    W = np.zeros((problem.K, problem.d))
    m, v, t, acc = np.zeros_like(W), np.zeros_like(W), 0, []
    T = epochs * -(-n // b)
    for e in range(epochs):
        p = rng.permutation(n)
        for s in range(0, n, b):
            i = p[s:s + b]
            A = X[i]
            Z = A @ W.T
            Z -= Z.max(axis=1, keepdims=True)
            np.exp(Z, out=Z)
            Z /= Z.sum(axis=1, keepdims=True)
            Z[rows[:len(i)], y[i]] -= 1.0
            g = Z.T @ A
            g /= len(i)
            if lam:
                g += lam * W
            a = lr * (1.0 - t / T if schedule == "linear" else step_factor(e, epochs, schedule))
            t += 1
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
            W -= a * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
        if curve:
            acc.append(accuracy(problem, W))
    return (W, acc) if curve else W


# ------------------------------------------------------------------ reference values when d is far above n (scaled news20.binary)
def rows_file(name, lam):
    return ROOT / "adam" / "results" / "recognized" / "ref" / ("rows_%s__%s.json" % (name, lam))


def stored_ref(name, lam):
    """Hook of problems.make_ref: the value made by `row_newton`, if there is one."""
    return rows_file(name, lam)


def row_newton(problem, W, steps=12, log=print):
    """Exact Newton steps for a two-class problem with n far below d, from W. In the binary form (vector w, nu = lam/2, scores
    z = X w, y = 0 or 1, p = sigmoid(z), D = p (1 - p)) the Newton point is w+ = X^T a with
        (n nu I + s G s) b = s z - (p - y) / s,   a = s b,   s = sqrt(D),   G = X X^T   (n x n, factorized by Cholesky).
    No system in the d columns is solved. The step is halved until F decreases, or, at the rounding level of F, the gradient. Returns
    {"W", "fref", "cert", "grad_norm", "steps"} at the point of smallest certificate |grad F|^2 / (2 lam)."""
    import scipy.linalg as sl
    X, y, n = problem._X, problem._y, problem.n
    G = X @ X.T
    G = np.asarray(G.todense() if hasattr(G, "todense") else G)
    w, best = np.asarray(W[1] - W[0], dtype=np.float64), None
    F, g = problem.value_and_grad(binary_to_softmax(w))
    for k in range(steps + 1):
        gn = float(np.linalg.norm(g))
        cert = gn ** 2 / (2 * problem.lam)
        log("  row Newton %d: F = %.16g, |grad| = %.3e, certificate %.3e" % (k, F, gn, cert))
        done = best is not None and cert > 0.25 * best["cert"]
        if best is None or cert < best["cert"]:
            best = {"W": binary_to_softmax(w), "fref": F, "cert": cert, "grad_norm": gn, "steps": k}
        if k == steps or (done and cert < 1e-12 * (problem.f0 - F)):
            break
        z = X @ w
        p, q = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(z))                 # q = 1 - p without cancellation
        s = np.sqrt(np.maximum(p * q, 1e-300))
        A = G * s[:, None]
        A *= s
        A[np.diag_indices(n)] += n * problem.lam / 2
        rhs = s * z - np.where(y == 1, -q, p) / s
        a = s * sl.cho_solve(sl.cho_factor(A, lower=True, overwrite_a=True, check_finite=False), rhs)
        step, t = np.asarray(X.T @ a).ravel() - w, 1.0
        while True:
            Fn, gnew = problem.value_and_grad(binary_to_softmax(w + t * step))
            if Fn < F or (Fn - F < 1e-13 and np.linalg.norm(gnew) < gn) or t < 1e-6:
                break
            t /= 2
        if t < 1e-6:
            break
        w, F, g = w + t * step, Fn, gnew
    return best


def rows_reference(name, lam):
    """Writes the file of `stored_ref`, from the iterate that problems.py left (else from 0). Then: problems.py ref NAME --lam LAM --force."""
    import json
    import time
    import problems
    prob, t0 = problems.load(name, lam, need_ref=False), time.time()
    old = problems.ref_file(name, lam).with_suffix(".npz")
    W = np.load(old)["W"] if old.exists() else np.zeros((prob.K, prob.d))
    r = row_newton(prob, W, log=lambda s: print(name, lam, s, flush=True))
    out = {"dataset": name, "lam_name": lam, "lam": prob.lam, "n": prob.n, "d": prob.d, "K": prob.K, "f0": prob.f0, "fref": r["fref"],
           "cert": r["cert"], "grad_norm": r["grad_norm"], "newton_steps": r["steps"], "seconds": time.time() - t0,
           "how": "optsuites.row_newton: exact Newton steps in the space of the rows"}
    rows_file(name, lam).write_text(json.dumps(out, indent=1) + "\n")
    return out


# ------------------------------------------------------------------ command line
def table():
    out = ["| name | rows | columns | classes | D = (K-1) d | file | status |", "|---|---|---|---|---|---|---|"]
    for name, t in TASKS.items():
        e = t["expected"]
        out.append("| %s | %d | %d | %d | %d | %s | %s |" % (name, e["n"], e["d"], e["K"], (e["K"] - 1) * e["d"],
                                                              FILES[t["file"]][0], t["status"]))
    return "\n".join(out)


def checksum(name):
    """SHA-256 of the distributed file; the arrays on the disk must be those of that file."""
    k = TASKS[name]["file"] if name in TASKS else name
    if k == "adult":
        raise ValueError("adult: scikit-learn compares the file with the MD5 given by OpenML")
    b = _download(k)
    X, y = _parse(k, b)
    Xd, yd = raw(k)
    D = X - Xd if not isinstance(Xd, np.ndarray) else X.toarray() - Xd
    same = np.array_equal(y, yd) and abs(D).max() == 0
    return k, hashlib.sha256(b).hexdigest(), "same data on the disk" if same else "THE DISK HOLDS OTHER DATA"


if __name__ == "__main__":
    if sys.argv[1:2] == ["checksum"]:
        for _n in sys.argv[2:]:
            print(*checksum(_n), flush=True)
    elif sys.argv[1:2] == ["rows"]:
        rows_reference(sys.argv[2], sys.argv[3])
    else:
        print(table())
