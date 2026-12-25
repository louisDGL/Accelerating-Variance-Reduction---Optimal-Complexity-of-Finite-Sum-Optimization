#!/usr/bin/env python3
"""Second, harsher set of stress problems, written after the first set had shown no failure of ct_adam10 (so it is NOT a neutral
sample: it was built to break the method). Same conventions as stress_sets.py. The wide shape (D > 1024) is attacked on purpose."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "tools"))
import stress_sets as A
from stress_sets import one, relabel, linear, rng_of


def gauss(n, d, K, f=lambda G, r: G, std=2.0):
    def g(name):
        r = rng_of(name); G = r.standard_normal((n, d)); return one(f(G, r)), linear(G, K, r, std)
    return g


def outlier(G, r):
    X = G.copy(); X[:3] *= 1000.0; return X


def table(name):
    """raw columns of very different units: a year, an amount, an age, counts and 0/1 indicators"""
    r = rng_of(name); n = 2000; G = r.standard_normal((n, 9))
    X = np.c_[2000 + np.round(5 * G[:, 0]), np.exp(9 + 1.5 * G[:, 1]), 40 + 12 * G[:, 2], r.poisson(3, n), r.poisson(0.2, n), G[:, 3:6] > 1.5, 1e-3 * G[:, 6:]]
    return one(X), linear(G, 2, r)


def zipfwide(name):
    """26 classes, sizes from 1,300 rows to 7, D = 2,025"""
    r = rng_of(name); s = np.maximum((1300 / np.arange(1, 27) ** 1.6).astype(int), 3); y = np.repeat(np.arange(26), s)
    X = r.standard_normal((len(y), 80)) + 0.8 * r.standard_normal((26, 80))[y]; q = r.permutation(len(y))
    return one(X[q]), y[q].astype(np.int64)


def sepwide(name):
    r = rng_of(name); y = r.integers(0, 12, 1500); return one(r.standard_normal((1500, 150)) + 3.0 * r.standard_normal((12, 150))[y]), y.astype(np.int64)


def rank(G, r):
    return G[:, :10] @ r.standard_normal((10, G.shape[1])) + 1e-2 * G


SETS2 = {
    "sx_w_zipf": (zipfwide, "scaled", "wide: 26 classes of very unequal sizes"),
    "sx_w_logn": (gauss(4000, 150, 12, lambda G, r: np.exp(2 * G)), "scaled", "wide: log-normal features, sigma = 2, 12 classes"),
    "sx_w_onehot": (A.onehot(6000, [3, 7, 20, 50, 70], 15, zipf=1.3), "scaled", "wide: one-hot blocks, rare categories, 15 classes"),
    "sx_w_offset": (gauss(3000, 120, 12, lambda G, r: 100 + G), "scaled", "wide: features of mean 100, 12 classes"),
    "sx_w_scales": (gauss(3000, 120, 12, lambda G, r: G * 10.0 ** r.uniform(-3, 3, G.shape[1])), "raw", "wide: scales over six orders of magnitude, raw"),
    "sx_w_sep": (sepwide, "scaled", "wide: separable, 12 classes, D = 1,661 > n"),
    "sx_w_rank": (gauss(3000, 120, 12, rank), "scaled", "wide: rank 10 plus noise 1e-2"),
    "sx_w_few": (gauss(600, 1500, 2, lambda G, r: np.exp(1.5 * G)), "scaled", "wide: d = 1,500 > n = 600, log-normal"),
    "sx_outlier": (gauss(3000, 20, 2, outlier), "scaled", "3 rows 1,000 times longer than the others"),
    "sx_cauchy": (gauss(5000, 30, 3, lambda G, r: r.standard_cauchy(G.shape)), "scaled", "Cauchy features, labels independent of them"),
    "sx_logn3": (gauss(3000, 30, 2, lambda G, r: np.exp(3 * G)), "scaled", "log-normal features, sigma = 3"),
    "sx_off1e4": (gauss(3000, 20, 2, lambda G, r: 1e4 + G), "scaled", "features of mean 10,000 and deviation 1"),
    "sx_table": (table, "raw", "raw columns of different units (year, amount, age, counts)"),
    "sx_n300": (gauss(300, 30, 2), "scaled", "300 rows: 2 or 3 updates per pass"),
    "sx_k46d20": (gauss(2000, 19, 46), "scaled", "46 classes, D = 900, 1,035 pairs of classes"),
    "sx_sharp": (gauss(5000, 30, 4, std=12.0), "scaled", "nearly separable: logits of deviation 12"),
}
SETS = {**A.SETS, **SETS2}


def load(name):
    X, y = SETS[name][0](name)
    return np.ascontiguousarray(X, dtype=np.float64), y


if __name__ == "__main__":
    for s in SETS2:
        X, y = load(s); print(f"{s:12s} n={len(y):6d} d={X.shape[1]:5d} K={y.max()+1:3d} D={y.max()*X.shape[1]:6d} rarest={np.bincount(y).min():5d}  {SETS2[s][2]}", flush=True)
