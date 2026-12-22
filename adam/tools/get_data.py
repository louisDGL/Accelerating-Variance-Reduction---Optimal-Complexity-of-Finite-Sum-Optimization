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
(int64 labels 0..K-1 in the sorted order of the original labels) and `source` (the URL). The folder adam/data/ is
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
}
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
    X, y = load_svmlight_file(io.BytesIO(raw))
    X = np.asarray(X.todense(), dtype=np.float64)
    labels = np.unique(y)
    yi = np.searchsorted(labels, y).astype(np.int64)
    os.makedirs(DATA, exist_ok=True)
    np.savez_compressed(os.path.join(DATA, name + ".npz"), X=X, y=yi, source=np.array(url))
    return describe(name)


def describe(name):
    f = os.path.join(DATA, name + ".npz")
    if not os.path.exists(f):
        return "%-12s missing" % name
    z = np.load(f)
    X, y = z["X"], z["y"]
    n, d = X.shape
    K = int(y.max()) + 1
    rms = np.sqrt((X ** 2).mean(axis=0))
    live = rms[rms > 0]
    counts = np.bincount(y, minlength=K)
    return ("%-12s n = %7d  d = %4d  K = %2d  column RMS max/min = %9.3g (%d empty columns)  "
            "rarest class = %.4f of the data  mean ||x||^2 = %.4g" % (
                name, n, d, K, live.max() / live.min(), int((rms == 0).sum()), counts.min() / n,
                float((X ** 2).sum(axis=1).mean())))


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
