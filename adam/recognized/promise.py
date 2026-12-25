#!/usr/bin/env python3
"""Suite B: the logistic problems of the PROMISE testbed (Frangella, Rathore, Zhao, Udell, arXiv:2309.02014 version 2,
Table 20 on page 113 and Appendix D), rebuilt from the public files with the rules of the authors' own code.

The loss of the source is the binary logistic loss with labels -1, +1 and the ridge (nu/2) ||w||^2. In our two-class
softmax this is the same problem with lam = 2 nu (take W = (-w/2, w/2); at the minimum the two rows are opposite), and
the same value of the objective: the absolute gaps can be compared directly.

RULES AND WHERE THEY COME FROM (github.com/udellgroup/PROMISE at the commit CODE below; file, lines)
  files          constants.py, LOGISTIC_DATA_FILES; for ijcnn1 the training file is `ijcnn1.tr` (35,000 rows), although
                 Table 20 prints the 49,990 rows of `ijcnn1`; covtype and german.numer are the `scale` files
  split          utils.py 109-121: the official test file if the list names one; otherwise utils.py 160-174: a random
                 permutation, the first floor(0.8 n) rows are the training rows
  seed           constants.py, SEEDS: np.random.seed(2468), set once just before the data are loaded
                 (performance_experiments.py and sklearn_opt.py, main)
  row scaling    utils.py 123-125 and 201-206: every row divided by its Euclidean norm, before the random features
  features       utils.py 131-135 and 222-228: W = randn(m, p)/sqrt(m), b = uniform(0, 2 pi, m), drawn after the
                 permutation from the same generator; Z = sqrt(2/m) cos(X W^T + b); bandwidth 1; m in constants.py,
                 LOGISTIC_RAND_FEAT_PARAMS. The division of W by sqrt(m) is in the code, and we keep it: the arguments
                 of the cosine are then small, and the features are not those of the usual Gaussian kernel
  intercept      none (models/logistic.py: fit_intercept = False)
  ridge          nu = mu/n with mu = 1e-2 (config/performance_exp_logistic.sh) and 1e-1 (.._mu_1e-1.sh), n = training rows
  batch          256, a new permutation at every pass, the last batch is shorter (performance_experiments.py,
                 BATCH_SIZE; utils.py 217-220); start at 0 (models/glm.py)
  target         training loss minus the minimum below 1e-4, absolute (TOLERANCE; experiment.py, `check_tol`)
  limit          200 passes: 200 epochs for SAGA and SketchySAGA, 100 for the methods that are counted two passes per
                 epoch (performance_exp_logistic.sh; notebook performance_results_plots, `solve_time`)
  webspam        data_fixes.sh replaces two rows of the distributed file; we read these rows from the script

OURS, and not in the source: columns that are empty in the training rows are kept, like theirs; matrices with at most
5,000 columns are stored dense, the others (rcv1, real-sim, news20) in CSR form (the source keeps CSR except after the
random features: same numbers up to rounding); the test file of rcv1 (677,399 rows, 453 MB) is not downloaded.

epsilon, HIGGS and SUSY, the three other problems of the source, are left out: 3.9 GB to download for the first, 42 GB
and 36 GB of random features for the others.

  python3 adam/recognized/promise.py table                      # the 31 problems (public sizes only)
  python3 adam/recognized/promise.py published [NAMES]          # rebuild promise_published.json (opened problems only
                                                                # until the method is frozen)
"""
import bz2
import hashlib
import io
import json
import lzma
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

CODE = "a1cfef7ab940224443a2deb5f75399f7605e29b1"            # commit of the authors' repository that was read
REPO = "https://github.com/udellgroup/PROMISE"
FIXES = "https://raw.githubusercontent.com/udellgroup/PROMISE/%s/data_fixes.sh" % CODE
LIBSVM = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"
PUBLISHED = os.path.join(HERE, "promise_published.json")
NP_SEED, BANDWIDTH, TRAIN_SHARE = 2468, 1.0, 0.8
BATCH, ABS_TARGET, PASS_LIMIT = 256, 1e-4, 200
MU = {"r2": 1e-2, "r1": 1e-1}                                 # nu = MU/n, and lam = 2 nu
DENSE_MAX = 5000                                              # columns
HELD_OUT_MAX = 5e7                                            # numbers in the held-out matrix after random features
DATA = os.path.join(ROOT, "adam", "data", "recognized")
DIRECT = True                                                 # for problems.py: `build` keeps its own small file

# name: (title in the source, raw-data family, opened by the study before?, training file, test file or None (random
#        split), rows of the training file, rows of the test file, columns, random features m or 0). Public sizes: page of
#        the LIBSVM collection, checked on 25 December 2026.
_ROWS_A = (1605, 2265, 3185, 4781, 6414, 11220, 16100, 22696, 32561)
_ROWS_W = (2477, 3470, 4912, 7366, 9888, 17188, 24692, 49749)
SPEC = {}
for _k, _n in enumerate(_ROWS_A, 1):
    SPEC["a%da" % _k] = ("a%da" % _k, "adult", True, "a%da" % _k, "a%da.t" % _k, _n, 16281 if _k == 9 else 32561 - _n, 123, 0)
for _k, _n in enumerate(_ROWS_W, 1):
    SPEC["w%da" % _k] = ("w%da" % _k, "web", True, "w%da" % _k, "w%da.t" % _k, _n, 14951 if _k == 8 else 49749 - _n, 300, 0)
SPEC.update({
    "covtype": ("covtype.binary", "covtype", True, "covtype.libsvm.binary.scale.bz2", None, 581012, 0, 54, 100),
    "german_numer": ("german.numer", "german credit", False, "german.numer_scale", None, 1000, 0, 24, 100),
    "gisette": ("gisette", "mnist", False, "gisette_scale.bz2", "gisette_scale.t.bz2", 6000, 1000, 5000, 0),
    "ijcnn1": ("ijcnn1", "ijcnn1", True, "ijcnn1.tr.bz2", "ijcnn1.t.bz2", 35000, 91701, 22, 2500),
    "madelon": ("madelon", "madelon", False, "madelon", "madelon.t", 2000, 600, 500, 0),
    "mushrooms": ("mushrooms", "mushrooms", True, "mushrooms", None, 8124, 0, 112, 0),
    "news20": ("news20.binary", "news20", True, "news20.binary.bz2", None, 19996, 0, 1355191, 0),
    "phishing": ("phishing", "phishing", True, "phishing", None, 11055, 0, 68, 100),
    "rcv1": ("rcv1.binary", "rcv1", True, "rcv1_train.binary.bz2", "rcv1_test.binary.bz2", 20242, 677399, 47236, 0),
    "real-sim": ("real-sim", "realsim", True, "real-sim.bz2", None, 72309, 0, 20958, 0),
    "splice": ("splice", "splice/dna", False, "splice", "splice.t", 1000, 2175, 60, 100),
    "sonar": ("sonar", "sonar", False, "sonar_scale", None, 208, 0, 60, 100),
    "svmguide3": ("svmguide3", "svmguide3", False, "svmguide3", "svmguide3.t", 1243, 41, 21, 100),
    "webspam": ("webspam (unigram)", "webspam", False, "webspam_wc_normalized_unigram.svm.xz", None, 350000, 0, 254, 0),
})
PUBLISHED_NAME = {"german_numer": "german.numer"}             # name of the folder of the published results, if different
NO_TEST = {"rcv1"}                                            # test file not downloaded
NOTES = {"gisette": "digits 4 and 9 of MNIST with added columns: new file, raw data already opened",
         "ijcnn1": "Table 20 prints 49,990 rows; the code reads the training part, 35,000 rows",
         "rcv1": "test file (677,399 rows) not used",
         "news20": "20 newsgroups in two classes; the study opened the version in 20 classes",
         "webspam": "two rows replaced as in the authors' data_fixes.sh"}


def _task(short):
    title, family, opened, _, test, n, _, d, m = SPEC[short]
    n = n if test else int(np.floor(TRAIN_SHARE * n))
    lams = {key: (lambda n, mu=mu: 2 * mu / n) for key, mu in MU.items()}
    return {"suite": "promise", "status": "opened" if opened else "fresh", "family": family, "title": title, "b": BATCH,
            "lams": dict(lams, main=lams["r2"]), "expected": {"n": n, "d": m or d, "K": 2}, "abs_target": ABS_TARGET,
            "pass_limit": PASS_LIMIT, "note": NOTES.get(short, "")}


TASKS = {"promise_" + _s: _task(_s) for _s in SPEC}


# ------------------------------------------------------------------ download and preprocessing
def _check_open(name):
    """Refuse a fresh problem until the method is frozen."""
    if TASKS[name]["status"] == "fresh":
        from problems import lock                             # here and not above: problems.py imports this module
        lock(name)


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def _decompress(raw, file):
    return bz2.decompress(raw) if file.endswith(".bz2") else lzma.decompress(raw) if file.endswith(".xz") else raw


def _fix_rows(text, script, file):
    """Apply the lines  sed -i 'Ns/.*/ROW/' $1/FILE  of data_fixes.sh that concern `file` (row N replaced by ROW)."""
    rows = re.findall(r"sed -i '(\d+)s/\.\*/([^/]*)/' \$1/%s\s*$" % re.escape(file), script, flags=re.M)
    if not rows:
        raise RuntimeError("no correction found for " + file)
    lines = text.split(b"\n")
    for number, row in rows:
        lines[int(number) - 1] = row.encode()
    return b"\n".join(lines)


def raw(name):
    """Files as distributed: {"train": (CSR, labels), "test": (CSR, labels) or None, "sha256": {file: hash}}."""
    _check_open(name)
    from sklearn.datasets import load_svmlight_files
    short = name[len("promise_"):]
    train, test, d = SPEC[short][3], SPEC[short][4], SPEC[short][7]
    parts, sha = [], {}
    for file in [train] + ([test] if test and short not in NO_TEST else []):
        data = _get(LIBSVM + file)
        sha[file] = hashlib.sha256(data).hexdigest()
        data = _decompress(data, file)
        if short == "webspam":
            data = _fix_rows(data, _get(FIXES).decode(), "webspam_wc_normalized_unigram.svm")
        parts.append(re.sub(rb":[ \t]+", b":", data))         # some files put spaces between "index:" and the value
    out = load_svmlight_files([io.BytesIO(x) for x in parts], n_features=d)
    return {"train": (out[0], out[1]), "test": (out[2], out[3]) if len(parts) == 2 else None, "sha256": sha}


def split(name, data, rs):
    """(X, labels, X_test, labels_test), CSR and unscaled. rs: RandomState(NP_SEED), advanced exactly as in the source."""
    X, y = data["train"]
    if SPEC[name[len("promise_"):]][4]:                        # official split
        return (X, y) + (data["test"] or (None, None))
    n = X.shape[0]
    idx, ntr = rs.permutation(n), int(np.floor(TRAIN_SHARE * n))
    return X[idx[:ntr]], y[idx[:ntr]], X[idx[ntr:]], y[idx[ntr:]]


def finish(name, X, Xt, rs, test=True):
    """Unit rows, then the random features: (X, X_test) as float64, dense if the source has at most DENSE_MAX columns.
    test=False skips X_test. The caller has reduced the held-out rows with `held_out_rows` if there are too many."""
    from sklearn.preprocessing import normalize
    d, m = SPEC[name[len("promise_"):]][7:9]
    X, Xt = normalize(X), normalize(Xt) if test and Xt is not None else None
    if m:
        W = 1 / BANDWIDTH * rs.randn(m, d) / np.sqrt(m)
        shift = rs.uniform(0, 2 * np.pi, m)

        def features(A):
            Z = np.empty((A.shape[0], m))
            for s in range(0, len(Z), 8192):
                Z[s:s + 8192] = np.sqrt(2 / m) * np.cos(A[s:s + 8192] @ W.T + shift)
            return Z
        return features(X), None if Xt is None else features(Xt)
    if d <= DENSE_MAX:
        return X.toarray(), None if Xt is None else Xt.toarray()
    return X, Xt


def held_out_rows(name, n):
    """Held-out rows that are kept, n in all: every row, except for ijcnn1 (91,701 x 2,500 numbers, 1.8 GB, for one curve
    of accuracy): there 20,000 rows, evenly spaced because the file is a time series."""
    m = SPEC[name[len("promise_"):]][8]
    keep = int(HELD_OUT_MAX // m) if m else n
    return np.arange(n) if keep >= n else np.arange(keep) * n // keep


def _labels(name, y, yt):
    values = np.unique(y if yt is None else np.concatenate((y, yt)))
    if len(values) != 2:
        raise ValueError("%s: %d labels" % (name, len(values)))
    return [None if v is None else np.searchsorted(values, v).astype(np.int64) for v in (y, yt)]


def pack(name):
    """Small arrays for the disk: rows split but neither scaled nor transformed (binary or short decimals: they compress
    well, while unit rows and random features do not: 700 MB for ijcnn1). `unpack` finishes the work in memory."""
    data = raw(name)
    X, y, Xt, yt = split(name, data, np.random.RandomState(NP_SEED))
    y, yt = _labels(name, y, yt)
    out = {"y": y.astype(np.int8), "info": np.array(json.dumps({"sha256": data["sha256"], "source": LIBSVM}))}
    if yt is not None:
        out["y_test"] = yt.astype(np.int8)
    for key, A in (("X", X), ("X_test", Xt)):
        if A is not None:
            A = A.tocsr()
            A.sort_indices()
            small = A.data.astype(np.float32)
            out.update({key + "_data": small if np.array_equal(small, A.data) else A.data, key + "_indices": A.indices,
                        key + "_indptr": A.indptr, key + "_shape": np.array(A.shape)})
    return out


def unpack(name, z, test=True):
    """The result of `build` from the arrays of `pack` (a dictionary or an open npz file)."""
    _check_open(name)

    def csr(key):
        if key + "_data" not in z:
            return None
        parts = (z[key + "_data"].astype(np.float64), z[key + "_indices"], z[key + "_indptr"])
        return sp.csr_matrix(parts, shape=tuple(z[key + "_shape"]))
    rs = np.random.RandomState(NP_SEED)
    X, Xt, yt = csr("X"), csr("X_test"), z["y_test"].astype(np.int64) if "y_test" in z else None
    if not SPEC[name[len("promise_"):]][4]:
        rs.permutation(X.shape[0] + Xt.shape[0])               # same position in the stream of random numbers
    n_test = 0 if Xt is None else Xt.shape[0]
    if Xt is not None:
        kept = held_out_rows(name, n_test)
        Xt, yt = Xt[kept], yt[kept]
    X, Xt = finish(name, X, Xt, rs, test)
    stats = X.multiply(X).sum(axis=0) if sp.issparse(X) else (X * X).sum(axis=0)
    info = dict(json.loads(str(z["info"])), n=X.shape[0], d=X.shape[1], n_test_source=n_test, np_seed=NP_SEED,
                random_features=SPEC[name[len("promise_"):]][8],
                split="official" if SPEC[name[len("promise_"):]][4] else "random 80/20",
                empty_columns=int((np.asarray(stats).ravel() == 0).sum()))
    return {"X": X, "y": z["y"].astype(np.int64), "X_test": Xt,
            "y_test": None if Xt is None else yt, "info": info}


def build(name, test=True):
    """Interface of adam/recognized/README.md, Section 2. The first call downloads the files to memory and keeps the arrays
    of `pack` in adam/data/recognized/<name>.npz; the next ones read this file."""
    _check_open(name)
    f = os.path.join(DATA, name + ".npz")
    if not os.path.exists(f):
        os.makedirs(DATA, exist_ok=True)
        tmp = os.path.join(DATA, ".%s.%d.npz" % (name, os.getpid()))
        np.savez_compressed(tmp, **pack(name))
        os.replace(tmp, f)
    with np.load(f) as z:
        return unpack(name, z, test)


# ------------------------------------------------------------------ published results
METHODS = {"svrg": 2, "saga": 1, "lkatyusha": 2, "slbfgs": 2, "sketchysvrg": 2, "sketchysaga": 1, "sketchykatyusha": 2}
FOLDERS = {"r2": "performance_results", "r1": "performance_results_mu_1e-1"}


def published(names=None):
    """Results published by the authors, read from a temporary partial copy of their repository that holds only the
    folders of the problems asked for (default: the opened ones). For each problem, ridge and method (or method/
    preconditioner): full passes to the absolute gap 1e-4 for every tuned value ("passes"; null: not reached; passes as
    in their notebook, SVRG-type epochs count two), seconds at the best value (best passes, then smallest seconds), and
    the curve at that value: absolute gap after each epoch, three digits. "minimum" is their reference value, a run of
    L-BFGS stopped at the tolerance 1e-4 of scikit-learn: it is slightly above the true minimum."""
    names = names or [k for k in TASKS if TASKS[k]["status"] == "opened"]
    for name in names:
        _check_open(name)
    out = {"source": "%s, commit %s, folders %s" % (REPO, CODE, " and ".join(FOLDERS.values())),
           "paper": "arXiv:2309.02014", "epoch_passes": METHODS, "problems": {}}
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args, **kw):
            subprocess.run(("git", "-C", tmp) + args, check=True, stdout=subprocess.DEVNULL, **kw)
        dirs = {name: PUBLISHED_NAME.get(name[8:], name[8:]) for name in names}
        git("init", "-q")
        git("remote", "add", "origin", REPO + ".git")
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", CODE)
        git("sparse-checkout", "set", "--no-cone", *["/%s/%s/" % (f, d) for f in FOLDERS.values() for d in dirs.values()])
        git("-c", "advice.detachedHead=false", "checkout", "-q", CODE)
        for name in names:
            out["problems"][name] = {key: _read(os.path.join(tmp, f, dirs[name])) for key, f in FOLDERS.items()}
    return out


def _csv(file):
    import pandas as pd
    return pd.read_csv(file)


def _read(folder):
    ref = os.path.join(folder, "lbfgs", "seed_1234_2468.csv")
    minimum = float(_csv(ref)["train_loss"][0])
    res = {"minimum": minimum, "methods": {}}
    for method, per_epoch in METHODS.items():
        top = os.path.join(folder, method)
        kinds = sorted(os.listdir(top)) if method.startswith("sketchy") else [None]
        for kind in kinds:
            passes, best = {}, None
            where = os.path.join(top, kind) if kind else top
            for file in sorted(f for f in os.listdir(where) if f.endswith(".csv")):
                value = file.split("_seed_")[0].split("_")[-1]                 # step, smoothness constant, or "auto"
                t = _csv(os.path.join(where, file))
                gap = t["train_loss"].values - minimum
                hit = np.flatnonzero(gap < ABS_TARGET)
                count = int(hit[0] + 1) * per_epoch if len(hit) else None
                seconds = float(t["times"].values[:hit[0] + 1].sum()) if len(hit) else None
                passes[value] = count
                finite = gap[np.isfinite(gap)]
                rank = (count or np.inf, seconds or np.inf, finite.min() if len(finite) else np.inf)
                if best is None or rank < best[0]:
                    best = (rank, value, seconds, gap)
            if best:
                res["methods"][method + ("/" + kind if kind else "")] = {
                    "passes": dict(sorted(passes.items(), key=lambda kv: (kv[0] == "auto") or float(kv[0]))),
                    "best": best[1], "best_passes": passes[best[1]],
                    "seconds": best[2] and round(best[2], 4),
                    "curve": [float("%.2e" % g) if np.isfinite(g) else None for g in best[3]]}
    return res


# ------------------------------------------------------------------ table of the report
def promise_table():
    """Markdown table of the 31 problems from the public sizes only (no file is opened)."""
    rows = ["| Problem | Name in LIBSVM | Raw data | Status | n (training) | n (test) | d | Random features of | Split | Batches per pass | Remark |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in TASKS.items():
        _, family, _, _, test, n, nt, d, m = SPEC[name[len("promise_"):]]
        e = t["expected"]
        nt = "not used" if name[8:] in NO_TEST else "{:,}".format(nt if test else n - e["n"])
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %d | %s |" % (
            name, t["title"], family, t["status"], "{:,}".format(e["n"]), nt, "{:,}".format(e["d"]),
            "%d columns" % d if m else "", "official" if test else "random 80/20, seed %d" % NP_SEED,
            int(np.ceil(e["n"] / BATCH)), t["note"]))
    fresh = [t for t in TASKS.values() if t["status"] == "fresh"]
    rows += ["", "%d problems from %d raw sources; %d problems (%d sources) are fresh. All have two classes, batch %d, "
             "ridge nu = 0.01/n and 0.1/n (lam = 2 nu). Source of the list: arXiv:2309.02014 version 2, Table 20; files: "
             "LIBSVM collection." % (len(TASKS), len({t["family"] for t in TASKS.values()}), len(fresh),
                                     len({t["family"] for t in fresh}), BATCH)]
    return "\n".join(rows)


def main():
    if sys.argv[1:2] == ["table"]:
        print(promise_table())
    elif sys.argv[1:2] == ["published"]:
        res = published(sys.argv[2:])
        with open(PUBLISHED, "w") as f:                        # one line per method: readable, and small
            text = json.dumps(res, indent=1)
            f.write(re.sub(r"\[[^\[\]{}]*\]|\{[^{}\[\]]*\}", lambda m: re.sub(r"\s+", " ", m.group(0)), text) + "\n")
        print(PUBLISHED.replace(ROOT + os.sep, ""), os.path.getsize(PUBLISHED), "bytes,", len(res["problems"]), "problems")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
