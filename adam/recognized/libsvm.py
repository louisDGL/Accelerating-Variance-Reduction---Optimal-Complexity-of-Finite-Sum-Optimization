"""Suite "libsvm": the datasets of adam/tools/get_data.py (LIBSVM collection) as problems lib_<name>, with the settings of
the registered protocol, unchanged: dense features divided by their root mean square, all-zero columns dropped, no centring,
no column of ones; sparse features as distributed; ridge 1/n (main) and 1e-2/n (ill); batch 128 (BENCH_PROTOCOL.md, Sections
2 to 4; the arithmetic is the one of core.load_problem, "scaled"). No held-out rows.

Status "opened" for the twenty datasets of the earlier stages, "fresh" for the nine of Amendment 8 (suite E of
paper/adam/notes/v3_recognized_benchmarks.md): these are refused until the method is frozen. Their sizes below are the ones
printed by the index of the collection (public metadata, no file opened).
The files stay in adam/data/<name>.npz: no second copy is stored (DIRECT)."""
import os

import numpy as np

import core
import get_data
from problems import lock

DIRECT = True
SIZES = {  # name: (n, d, K); d before the all-zero columns are dropped
    "a9a": (32561, 123, 2), "w8a": (49749, 300, 2), "ijcnn1": (49990, 22, 2), "phishing": (11055, 68, 2),
    "mushrooms": (8124, 112, 2), "covtype_bin": (581012, 54, 2), "covtype": (581012, 54, 7),
    "sensorless": (58509, 48, 11), "shuttle": (43500, 9, 7), "letter": (15000, 16, 26), "pendigits": (7494, 16, 10),
    "satimage": (4435, 36, 6), "usps": (7291, 256, 10), "connect4": (67557, 126, 3), "protein": (17766, 357, 3),
    "seismic": (78823, 50, 3), "codrna": (59535, 8, 2), "rcv1": (20242, 47236, 2), "realsim": (72309, 20958, 2),
    "news20": (15935, 62061, 20),
    # fresh
    "skin_nonskin": (245057, 3, 2), "svmguide1": (3089, 4, 2), "madelon": (2000, 500, 2), "gisette": (6000, 5000, 2),
    "webspam": (350000, 254, 2), "poker": (25010, 10, 10), "dna": (2000, 180, 3), "segment": (2310, 19, 7),
    "smallnorb": (24300, 2048, 5)}
# raw data that also appear under another name: the names of cc18.py and promise.py
FAMILY = {"covtype_bin": "covtype", "usps": "usps", "satimage": "satimage", "dna": "splice/dna", "gisette": "mnist",
          "a9a": "adult", "w8a": "web"}

TASKS = {"lib_" + k: {
    "suite": "libsvm", "status": "fresh" if k in get_data.FRESH else "opened", "family": FAMILY.get(k, k), "title": k, "b": 128,
    "lams": {"main": lambda n: 1.0 / n, "ill": lambda n: 1e-2 / n}, "expected": dict(zip(("n", "d", "K"), SIZES[k])),
    "abs_target": None, "note": get_data.SETS[k][1]} for k in get_data.SETS}


def _webspam():
    """The file of the collection has two damaged rows: read with the corrections of the authors of PROMISE, as in suite B (promise.raw), and stored as
    get_data.fetch would store it."""
    import promise
    X, y = promise.raw("promise_webspam")["train"]
    os.makedirs(get_data.DATA, exist_ok=True)
    np.savez_compressed(os.path.join(get_data.DATA, "webspam.npz"), X=X.toarray(), y=np.unique(y, return_inverse=True)[1].astype(np.int64),
                        source=np.array(get_data.BASE + get_data.SETS["webspam"][0] + ", two rows corrected"))


def build(name):
    k = name[4:]
    if TASKS[name]["status"] == "fresh":
        lock(name)
    if not os.path.exists(os.path.join(get_data.DATA, k + ".npz")):
        if k == "webspam":
            _webspam()
        else:
            get_data.fetch(k)
    X, y = get_data.load(k)
    if isinstance(X, np.ndarray):
        rms = np.sqrt((X * X).mean(axis=0))
        keep = rms > 0
        X = X[:, keep] / rms[keep]
    return {"X": X, "y": y, "X_test": None, "y_test": None, "info": {"source": get_data.BASE + get_data.SETS[k][0]}}


def stored_ref(name, lam):
    """The reference value of the harness for the same problem (dense: same scaling; sparse: unchanged data)."""
    return core.ref_path(name[4:], lam, "scaled")
