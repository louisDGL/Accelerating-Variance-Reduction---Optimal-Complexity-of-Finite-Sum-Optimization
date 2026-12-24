#!/usr/bin/env python3
"""Proxy problems of the second round: a validation set made from development data, to see where a method designed on
the thirteen stage A datasets breaks, before the freeze. No fresh dataset is read (BENCH_PROTOCOL.md, A4.7, A8.1).

Usage, from the root of the repository, inside a cluster job:
    python3 adam/tools/make_proxies.py [name ...]        # writes adam/data/<name>.npz for the missing ones
    python3 adam/tools/make_proxies.py list

Two regimes that the thirteen datasets hardly contain:
  few updates per pass   uniform subsamples of 2,000 to 3,000 rows (16 to 24 updates per pass at b = 128) of six dense
                         stage A datasets; classes that disappear are dropped and the labels renumbered
  many dense features    px_highd: 20,000 rows, 2,000 correlated positive features (a constant plus a Gaussian vector
                         whose covariance has the eigenvalues j^-1.5 in a random orthogonal basis), 5 classes drawn
                         from a softmax model with random weights
The files have the format of get_data.py (dense), so that the harness loads them by name. They are development data:
figures on them support no claim.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import get_data  # noqa: E402

SUB = {"px_codrna3k": ("codrna", 3000), "px_shuttle2k": ("shuttle", 2300), "px_sensorless2k": ("sensorless", 2300),
       "px_connect2k": ("connect4", 2000), "px_protein2k": ("protein", 2000), "px_w8a2k": ("w8a", 2500)}
NAMES = list(SUB) + ["px_highd"]


def subsample(name):
    src, n = SUB[name]
    X, y = get_data.load(src)
    rng = np.random.default_rng([20261224, sum(map(ord, name))])
    idx = np.sort(rng.choice(len(y), n, replace=False))
    return X[idx], np.unique(y[idx], return_inverse=True)[1].astype(np.int64), f"{n} rows of {src}, uniform, without replacement"


def highd(n=20000, d=2000, K=5):
    rng = np.random.default_rng([20261224, 1])
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    s = np.arange(1, d + 1) ** -0.75                        # square roots of the eigenvalues j^-1.5
    s *= np.sqrt(d / np.sum(s ** 2)) * 0.3                  # mean variance of a feature: 0.09, mean of a feature: 1
    X = np.maximum(1.0 + (rng.standard_normal((n, d)) * s) @ Q.T, 0.0)
    Z = (X - X.mean(axis=0)) @ rng.standard_normal((d, K))
    Z *= 3.0 / Z.std()
    P = np.exp(Z - Z.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    y = (rng.random((n, 1)) > np.cumsum(P, axis=1)).sum(axis=1).clip(0, K - 1).astype(np.int64)
    return X, y, "synthetic (make_proxies.py, highd)"


def main():
    args = sys.argv[1:]
    names = NAMES if not args or args == ["list"] else args
    for name in names:
        out = os.path.join(get_data.DATA, name + ".npz")
        if name not in NAMES:
            print(f"{name}: unknown proxy"); continue
        if not os.path.exists(out) and args != ["list"]:
            X, y, src = highd() if name == "px_highd" else subsample(name)
            tmp = out[:-4] + f".tmp{os.getpid()}.npz"
            np.savez(tmp, X=np.ascontiguousarray(X, dtype=np.float64), y=y, source=np.array(src))
            os.replace(tmp, out)
        print(get_data.describe(name))


if __name__ == "__main__":
    main()
