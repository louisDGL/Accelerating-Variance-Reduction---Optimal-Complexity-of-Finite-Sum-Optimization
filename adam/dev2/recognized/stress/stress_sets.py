#!/usr/bin/env python3
"""Stress problems for ct_adam10: small problems that span the regimes of the recognized classification suites (few rows, one-hot
blocks, rare categories, heavy tails, imbalance, separable data, duplicated or collinear features, more parameters than rows).
Two sources only: generators written here or scikit-learn's make_classification, and modified versions of datasets that the study
had already opened. No named fresh dataset is imitated: sizes and laws are round numbers chosen here. Every generator has a fixed seed.

load(name) -> (X, y) dense float64, labels 0..K-1.  SETS[name] = (function, track, regime in a few words).
track "scaled": the harness divides each feature by its root mean square (no centring); "raw": features as given here."""
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def rng_of(name):
    return np.random.default_rng([20261225, sum((i + 1) * ord(c) for i, c in enumerate(name))])


def relabel(y):
    return np.unique(y, return_inverse=True)[1].astype(np.int64)


def draw(Z, rng):
    """labels drawn from the softmax model with logits Z"""
    P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return relabel((rng.random((len(Z), 1)) > np.cumsum(P, 1)).sum(1).clip(0, Z.shape[1] - 1))


def linear(X, K, rng, std=2.0):
    Z = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12) @ rng.standard_normal((X.shape[1], K))
    return draw(Z * (std / Z.std()), rng)


def one(X):
    return np.hstack([np.ones((len(X), 1)), X])


def mc(n, d, K, inf, seed, red=0, rep=0, **kw):
    """scikit-learn's make_classification plus a constant column (the intercept)"""
    def f(name):
        from sklearn.datasets import make_classification
        X, y = make_classification(n, d, n_informative=inf, n_redundant=red, n_repeated=rep, n_classes=K,
                                   n_clusters_per_class=1, random_state=seed, **kw)
        return one(X), relabel(y)
    return f


def onehot(n, levels, K, zipf=1.0, numeric=0):
    """one-hot blocks, one per categorical variable with Zipf frequencies (rare categories), every block kept whole (blocks sum
    to one: exactly collinear with the intercept), plus `numeric` Gaussian columns and the intercept"""
    def f(name):
        r, B = rng_of(name), []
        for L in levels:
            p = np.arange(1, L + 1) ** -float(zipf); p /= p.sum()
            c = r.choice(L, n, p=p); M = np.zeros((n, L)); M[np.arange(n), c] = 1.0
            B.append(M[:, M.any(0)])
        if numeric:
            B.append(r.standard_normal((n, numeric)))
        X = np.hstack(B)
        W = r.standard_normal((X.shape[1], K))
        return one(X), draw(1.0 * (X @ W), r)
    return f


def lognormal(n, d, K, sigma):
    def f(name):
        r = rng_of(name); G = r.standard_normal((n, d))
        return one(np.exp(sigma * G)), linear(G, K, r)
    return f


def student(n, d, K, df):
    def f(name):
        r = rng_of(name); X = r.standard_t(df, (n, d))
        return one(X), linear(np.clip(X, -5, 5), K, r)
    return f


def duprows(name):
    """300 distinct rows, each repeated 10 times, labels drawn independently for every copy"""
    r = rng_of(name); X = np.repeat(r.standard_normal((300, 40)), 10, 0); X = X[r.permutation(3000)]
    return one(X), linear(X, 3, r)


def dupcols(name):
    """20 features, each present 5 times (exact copies)"""
    r = rng_of(name); X = r.standard_normal((2000, 20))
    return one(np.tile(X, 5)), linear(X, 3, r)


def lowrank(name):
    """100 features of rank 10 plus noise 1e-3"""
    r = rng_of(name); X = r.standard_normal((4000, 10)) @ r.standard_normal((10, 100)) + 1e-3 * r.standard_normal((4000, 100))
    return one(X), linear(X, 2, r)


def zipfclass(name):
    """10 classes, sizes from 2,000 rows down to 5"""
    r = rng_of(name); s = np.maximum((2000 * 0.5 ** np.arange(10)).astype(int), 5); y = np.repeat(np.arange(10), s)
    X = r.standard_normal((len(y), 30)) + 1.2 * r.standard_normal((10, 30))[y]; q = r.permutation(len(y))
    return one(X[q]), y[q].astype(np.int64)


def rare2(name):
    """two classes, 0.3 % of positives"""
    r = rng_of(name); y = (np.arange(10000) < 30).astype(np.int64); X = r.standard_normal((10000, 25)); X[y == 1, :5] += 1.0
    q = r.permutation(10000)
    return one(X[q]), y[q]


def separable(name):
    """5 Gaussian classes far apart: linearly separable"""
    r = rng_of(name); y = r.integers(0, 5, 1000); X = r.standard_normal((1000, 50)) + 4.0 * r.standard_normal((5, 50))[y]
    return one(X), y.astype(np.int64)


def offset(name):
    """features with mean 100 and deviation 1, not centred: after division by the root mean square all columns are nearly 1"""
    r = rng_of(name); G = r.standard_normal((2000, 20))
    return one(100.0 + G), linear(G, 2, r)


def scales(name):
    """feature scales spread over six orders of magnitude, not rescaled"""
    r = rng_of(name); G = r.standard_normal((3000, 20))
    return one(G * 10.0 ** r.uniform(-3, 3, 20)), linear(G, 3, r)


def tiny(name):
    r = rng_of(name); G = r.standard_normal((1200, 5))
    return one(G), linear(G, 3, r, 1.0)


def bigsmall(name):
    r = rng_of(name); G = r.standard_normal((60000, 10)) @ np.diag(np.arange(1, 11) ** -0.5)
    return one(G), linear(G, 2, r)


def counts(name):
    """sparse counts stored densely: 1,000 words with Zipf frequencies"""
    r = rng_of(name); y = r.integers(0, 2, 2000); f = 40.0 / np.arange(1, 1001) ** 1.0
    T = np.exp(0.6 * r.standard_normal((2, 1000))); X = r.poisson(f * T[y] * 0.5).astype(float)
    return one(X[:, X.any(0)]), y.astype(np.int64)


def src(name, n, post=None):
    """n rows of an opened dataset, uniform without replacement, empty columns dropped, labels renumbered, constant column added"""
    def f(me):
        r = rng_of(me)
        if name == "digits":
            from sklearn.datasets import load_digits
            q = load_digits(); X, y = q.data.astype(float), q.target
        elif name == "mnist":
            p = os.path.join(os.path.dirname(os.path.dirname(DATA)), "_scratch", "neurips_review", "repro", "data", "mnist.npz")
            with np.load(p) as z:
                y = z["y_train"].astype(np.int64); X = z["x_train"].reshape(len(y), -1).astype(float)
        else:
            z = np.load(os.path.join(DATA, name + ".npz")); X, y = z["X"], z["y"]
        i = np.sort(r.choice(len(y), min(n, len(y)), replace=False)); X, y = X[i], y[i]
        if post:
            X, y = post(X, y, r)
        return one(X[:, X.any(0)]), relabel(y)
    return f


def bins(X, y, r):
    """every feature cut at its quintiles and one-hot encoded"""
    B = []
    for j in range(X.shape[1]):
        c = np.searchsorted(np.unique(np.quantile(X[:, j], [.2, .4, .6, .8])), X[:, j]); M = np.eye(5)[c]
        B.append(M[:, M.any(0)])
    return np.hstack(B), y


def noise2(X, y, r):
    return X, r.integers(0, 2, len(y))


SETS = {
    "st_mc500x20": (mc(500, 20, 2, 5, 1, red=5), "scaled", "make_classification, 4 updates per pass"),
    "st_mc500x100": (mc(500, 100, 2, 10, 2, red=20), "scaled", "make_classification, few rows, d = 100"),
    "st_mc1000k5": (mc(1000, 20, 5, 10, 3), "scaled", "make_classification, 5 classes"),
    "st_mc2000x500": (mc(2000, 500, 2, 20, 4, red=100), "scaled", "make_classification, 2,000 rows, d = 500"),
    "st_mc_rep": (mc(2000, 60, 10, 12, 5, red=20, rep=20), "scaled", "make_classification, redundant and repeated features, 10 classes"),
    "st_mc_imb": (mc(10000, 30, 2, 8, 6, weights=[0.98], flip_y=0.0), "scaled", "make_classification, 2 % of positives"),
    "st_mc_k26": (mc(5000, 100, 26, 30, 7), "scaled", "make_classification, 26 classes, D > 1024"),
    "st_mc_k46": (mc(3000, 50, 46, 25, 8), "scaled", "make_classification, 46 classes, D > 1024"),
    "st_mc_wide": (mc(800, 2000, 2, 30, 9), "scaled", "make_classification, d = 2,000 > n = 800"),
    "st_mc_k20": (mc(2000, 300, 20, 40, 10), "scaled", "make_classification, D = 5,700 > n"),
    "st_mc_sep": (mc(5000, 40, 2, 10, 11, class_sep=5.0, flip_y=0.0), "scaled", "make_classification, well separated classes"),
    "st_mc_20k": (mc(20000, 60, 3, 15, 12, red=15), "scaled", "make_classification, 20,000 rows"),
    "st_oh_1k": (onehot(1000, [3, 5, 8, 12, 20, 30], 2, numeric=4), "scaled", "one-hot blocks, rare categories, 1,000 rows"),
    "st_oh_5k": (onehot(5000, [4, 10, 25, 60, 60], 4), "scaled", "one-hot blocks, rare categories, 4 classes"),
    "st_oh_20k": (onehot(20000, [2, 2, 5, 9, 16, 40, 80], 2, zipf=1.5, numeric=6), "scaled", "one-hot blocks, very rare categories, 20,000 rows"),
    "st_oh_raw": (onehot(3000, [3, 6, 15, 40], 3, zipf=1.5, numeric=5), "raw", "one-hot blocks 0/1, not rescaled"),
    "st_logn": (lognormal(3000, 30, 3, 2.0), "scaled", "heavy tails: log-normal features, sigma = 2"),
    "st_student": (student(5000, 20, 2, 1.5), "scaled", "heavy tails: Student features, 1.5 degrees of freedom"),
    "st_logn1k": (lognormal(1000, 60, 2, 1.5), "scaled", "heavy tails and few rows: log-normal, sigma = 1.5"),
    "st_duprows": (duprows, "scaled", "300 distinct rows, 10 copies each"),
    "st_dupcols": (dupcols, "scaled", "20 features, 5 exact copies each"),
    "st_lowrank": (lowrank, "scaled", "rank 10 plus noise 1e-3, d = 100"),
    "st_zipf10": (zipfclass, "scaled", "10 classes, from 2,000 rows to 5"),
    "st_rare2": (rare2, "scaled", "0.3 % of positives, 10,000 rows"),
    "st_sep5": (separable, "scaled", "linearly separable, 5 classes, 1,000 rows"),
    "st_offset": (offset, "scaled", "features of mean 100 and deviation 1, not centred"),
    "st_scales": (scales, "raw", "feature scales over six orders of magnitude"),
    "st_tiny": (tiny, "scaled", "d = 5, three classes"),
    "st_60k": (bigsmall, "scaled", "60,000 rows, d = 10"),
    "st_counts": (counts, "scaled", "word counts stored densely, D = d about 1,000"),
    "st_digits": (src("digits", 1797), "scaled", "digits plus intercept"),
    "st_mnist3k": (src("mnist", 3000), "scaled", "3,000 rows of MNIST, D > n"),
    "st_codrna1k": (src("codrna", 1000), "raw", "1,000 rows of codrna, raw features"),
    "st_shuttle5k": (src("shuttle", 5000), "raw", "5,000 rows of shuttle, raw features, tiny classes"),
    "st_sens1k": (src("sensorless", 1500), "raw", "1,500 rows of sensorless, raw features, 11 classes"),
    "st_connect3k": (src("connect4", 3000), "scaled", "3,000 rows of connect4 (one-hot blocks)"),
    "st_mush2k": (src("mushrooms", 2000), "scaled", "2,000 rows of mushrooms (one-hot blocks, separable)"),
    "st_w8a1k": (src("w8a", 1000), "scaled", "1,000 rows of w8a (binary features, few positives)"),
    "st_seisbin": (src("seismic", 5000, bins), "scaled", "5,000 rows of seismic, quintile bins one-hot"),
    "st_protnoise": (src("protein", 2000, noise2), "scaled", "2,000 rows of protein, random labels"),
}


def load(name):
    X, y = SETS[name][0](name)
    return np.ascontiguousarray(X, dtype=np.float64), y


if __name__ == "__main__":
    for s in SETS:
        X, y = load(s); K = y.max() + 1
        print(f"{s:14s} n={len(y):6d} d={X.shape[1]:5d} K={K:3d} D={(K-1)*X.shape[1]:6d} rarest={np.bincount(y).min():5d}  {SETS[s][2]}", flush=True)
