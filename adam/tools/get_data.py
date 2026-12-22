#!/usr/bin/env python3
"""Download the public datasets of the Adam study's benchmark and convert them to NPZ.

Usage (from the repository root):
    python3 adam/tools/get_data.py            # fetch every dataset that is missing
    python3 adam/tools/get_data.py list       # print what is present (n, d, K, feature scales)
    python3 adam/tools/get_data.py a9a w8a    # fetch the named datasets only

Source: the LIBSVM dataset collection (Chang and Lin),
https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/ . The files are text in the svmlight format; they are
parsed as data (sklearn.datasets.load_svmlight_file), never executed. Output: adam/data/<name>.npz with arrays
`X` (float64, dense, n x d, features exactly as distributed: NOT rescaled, no intercept column added), `y`
(int64 labels 0..K-1 in the sorted order of the original labels) and `source` (the URL). The three text datasets
(rcv1, realsim, news20: 20,000 to 62,000 features) are kept sparse: arrays `X_data`, `X_indices`, `X_indptr`,
`X_shape` of a scipy CSR matrix instead of `X`. `load(name)` returns (X, y) for both kinds. The folder adam/data/ is
not versioned (see adam/.gitignore); rerun this script to rebuild it. MNIST is not fetched here: the study uses the
copy of the SAGA-to-Muon paper (_scratch/neurips_review/repro/data/mnist.npz).
"""
import bz2
import io
import os
import sys
import urllib.request

import numpy as np

BASE = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/"
# name -> (relative URL, comment)
SETS = {
    # binary classification
    "a9a": ("binary/a9a", "adult census, binary features"),
    "w8a": ("binary/w8a", "web pages, binary features"),
    "ijcnn1": ("binary/ijcnn1.bz2", "time series, 22 features"),
    "phishing": ("binary/phishing", "phishing websites"),
    "mushrooms": ("binary/mushrooms", "mushrooms, binary features"),
    "covtype_bin": ("binary/covtype.libsvm.binary.bz2", "forest cover type, binary version, RAW feature scales"),
    # multiclass classification
    "covtype": ("multiclass/covtype.bz2", "forest cover type, 7 classes, RAW feature scales"),
    "sensorless": ("multiclass/Sensorless", "sensorless drive diagnosis, 11 classes, RAW feature scales"),
    "shuttle": ("multiclass/shuttle.scale", "statlog shuttle, 7 classes, strongly imbalanced"),
    "letter": ("multiclass/letter.scale", "letter recognition, 26 classes"),
    "pendigits": ("multiclass/pendigits", "pen digits, 10 classes"),
    "satimage": ("multiclass/satimage.scale", "satellite image, 6 classes"),
    "usps": ("multiclass/usps.bz2", "USPS digits, 10 classes"),
    # added on 2026-12-22 as replacements for datasets that designers had used (see BENCH_PROTOCOL.md, Amendments)
    "connect4": ("multiclass/connect-4", "connect-4 positions, 3 classes, 126 binary features"),
    "protein": ("multiclass/protein.bz2", "protein secondary structure, 3 classes, 357 features"),
    "seismic": ("multiclass/vehicle/seismic.bz2", "SensIT vehicle, seismic part, 3 classes, 50 features"),
    "codrna": ("binary/cod-rna", "non-coding RNA detection, binary, 8 features, RAW feature scales"),
    # sparse text data (rows of unit norm as distributed), kept sparse
    "rcv1": ("binary/rcv1_train.binary.bz2", "Reuters RCV1, binary, 47,236 features, sparse"),
    "realsim": ("binary/real-sim.bz2", "real-sim, binary, 20,958 features, sparse"),
    "news20": ("multiclass/news20.bz2", "20 newsgroups, 20 classes, 62,061 features, sparse"),
}
SPARSE = {"rcv1", "realsim", "news20"}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


def fetch(name):
    from sklearn.datasets import load_svmlight_file
    rel, _ = SETS[name]
    url = BASE + rel
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=180) as r:
        raw = r.read()
    if rel.endswith(".bz2"):
        raw = bz2.decompress(raw)
    try:
        X, y = load_svmlight_file(io.BytesIO(raw))
    except ValueError:                       # some files put spaces between "index:" and the value
        import re
        X, y = load_svmlight_file(io.BytesIO(re.sub(rb":[ \t]+", b":", raw)))
    labels = np.unique(y)
    yi = np.searchsorted(labels, y).astype(np.int64)
    os.makedirs(DATA, exist_ok=True)
    out = os.path.join(DATA, name + ".npz")
    if name in SPARSE:
        X = X.tocsr().astype(np.float64)
        X.sort_indices()
        np.savez_compressed(out, X_data=X.data, X_indices=X.indices, X_indptr=X.indptr,
                            X_shape=np.array(X.shape), y=yi, source=np.array(url))
    else:
        np.savez_compressed(out, X=np.asarray(X.todense(), dtype=np.float64), y=yi, source=np.array(url))
    return describe(name)


def load(name):
    """(X, y): X a dense float64 array, or a scipy.sparse CSR matrix for the datasets of SPARSE."""
    z = np.load(os.path.join(DATA, name + ".npz"))
    if "X" in z.files:
        return z["X"], z["y"]
    import scipy.sparse as sp
    X = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(z["X_shape"]))
    return X, z["y"]


def describe(name):
    f = os.path.join(DATA, name + ".npz")
    if not os.path.exists(f):
        return "%-12s missing" % name
    X, y = load(name)
    n, d = X.shape
    K = int(y.max()) + 1
    sq = X.multiply(X) if name in SPARSE else X ** 2
    rms = np.sqrt(np.asarray(sq.mean(axis=0)).ravel())
    live = rms[rms > 0]
    counts = np.bincount(y, minlength=K)
    return ("%-12s n = %7d  d = %5d  K = %2d  column RMS max/min = %9.3g (%d empty columns)  "
            "rarest class = %.4f of the data  mean ||x||^2 = %.4g%s" % (
                name, n, d, K, live.max() / live.min(), int((rms == 0).sum()), counts.min() / n,
                float(sq.sum()) / n, "  sparse, density %.2g" % (X.nnz / (n * d)) if name in SPARSE else ""))


def main():
    args = sys.argv[1:]
    if args[:1] == ["list"]:
        for name in SETS:
            print(describe(name))
        return
    names = args or list(SETS)
    for name in names:
        if name not in SETS:
            print("%-12s unknown dataset" % name)
            continue
        if os.path.exists(os.path.join(DATA, name + ".npz")):
            print(describe(name) + "  (present)")
            continue
        try:
            print(fetch(name))
        except Exception as e:  # a missing file on the server must not stop the others
            print("%-12s FAILED: %s: %s" % (name, type(e).__name__, e))


if __name__ == "__main__":
    main()
