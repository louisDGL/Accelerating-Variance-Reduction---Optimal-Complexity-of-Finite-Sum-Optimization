#!/usr/bin/env python3
"""Checks of the compiled standard solvers (solvers.c, solvers.py) on synthetic problems. About ten seconds, one process.   python3 test_solvers.py
right:   each of the six methods reaches a relative gap of 1e-9 against a Newton method written here in numpy (double), on six problems
         (K = 2, 3, 5; d from 3 to 37; both ridges; one with a column of zeros and a repeated row); Newton makes the same number of iterations as the numpy one (at most one more)
entry:   timing_entry gives [reads, seconds, gap] lines whose reads and seconds increase, whose last gap is the first one at or below the smallest target, the same
         reads and gaps when it is called again, nothing for data that are not a dense array or for too many unknowns; `seconds` cuts the run
same:    the iterates do not depend on snap, and the problem's own data and counters are not changed"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE, HERE.parent / "bench", Path.home() / "projetSTATS" / "adam" / "bench"):
    if q.exists():
        sys.path.append(str(q))
import solvers             # noqa: E402  (first: BLAS settings)
import numpy as np         # noqa: E402
import core                # noqa: E402
T = (1e-2, 1e-3, 1e-6)


def newton(p, stop=1e-28):
    """(value of the minimum, relative gaps are computed by the caller: list of the iterates)"""
    W, n, d, K, out = np.zeros((p.K, p.d)), p.n, p.d, p.K, []
    for _ in range(100):
        f, g = p.value_and_grad(W)
        Z = p._X @ W.T
        P = np.exp(Z - Z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        H = p.lam * np.eye(K * d)
        for a in range(K):
            for b in range(K):
                H[a * d:(a + 1) * d, b * d:(b + 1) * d] += (p._X * (P[:, a] * ((a == b) - P[:, b]))[:, None]).T @ p._X / n
        s = -np.linalg.solve(H, g.ravel()).reshape(W.shape)
        t = 1.0
        while p.objective(W + t * s) > f + 1e-4 * t * np.vdot(g, s) and t > 1e-12:
            t /= 2
        W = W + t * s
        out.append(W)
        if -np.vdot(g, s) < stop:
            break
    return out


def problems():
    for i, (n, d, K, ridge, sep) in enumerate(((600, 10, 2, 1.0, 1.0), (500, 37, 2, 1e-2, 3.0), (700, 9, 3, 1.0, 1.0), (640, 21, 5, 1e-2, 2.0), (1003, 5, 2, 1.0, 0.3), (130, 3, 3, 1.0, 1.0))):
        rng = np.random.default_rng(n + d)
        X = rng.normal(size=(n, d)) * rng.uniform(0.3, 3, d) + rng.normal(size=d) * 0.5
        if i == 5:
            X[:, 1] = 0.0
            X[1] = X[0]
        Z = X @ (rng.normal(size=(K, d)) * sep).T
        P = np.exp(Z - Z.max(1, keepdims=True))
        y = np.array([rng.choice(K, p=q) for q in P / P.sum(1, keepdims=True)])
        y[:K] = np.arange(K)
        p = core.Problem(f"synthetic {i}", np.ascontiguousarray(X), y, ridge / n)
        its = newton(p)
        p.set_reference(p.objective(its[-1]), 1e-14)
        g = [(p.objective(W) - p.fref) / (p.f0 - p.fref) for W in its]
        p.newton = [next(k for k, v in enumerate(g) if v <= t) + 1 for t in T]
        yield p


def check(ok, text):
    print(("ok      " if ok else "FAILED  ") + text)
    return int(not ok)


def main():
    bad, t0 = 0, time.time()
    P = list(problems())
    for p in P:
        for m in solvers.METHODS:
            r = solvers.measure(p, {"method": m}, 0, T + (1e-9,), repeats=1)
            bad += check(r["first"][3] is not None, f"right  {p.name}: n {p.n} d {p.d} K {p.K} {m}: iterations {[None if i is None else i + 1 for i in r['first']]}, last gap {r['gap'][-1]:.1e}")
            if m == "newton":
                bad += check(all(abs(r["first"][j] + 1 - p.newton[j]) <= 1 for j in range(3)), f"right  {p.name}: numpy Newton {p.newton}")
    p = P[3]
    X, y, counts = p._X.copy(), p._y.copy(), (p.grads, p.matrix)
    for m in solvers.METHODS:
        a, b = (solvers.timing_entry(p, {"method": m}, 3, T, 100, 5.0) for _ in range(2))
        A = np.array(a)
        ok = A.shape[1] == 3 and (np.diff(A[:, 0]) > 0).all() and (np.diff(A[:, 1]) >= 0).all() and A[-1, 2] <= 1e-6 and (A[:-1, 2] > 1e-6).all()
        bad += check(ok and [q[0] for q in a] == [q[0] for q in b] and [q[2] for q in a] == [q[2] for q in b], f"entry  {m}: {len(a)} lines, last {a[-1]}")
        S, _, i1 = solvers.call(p, {"method": m}, 3, maxit=5)
        _, _, i2 = solvers.call(p, {"method": m}, 3, snap=False, maxit=5)
        bad += check((i1["fval"] == i2["fval"]).all() and (i1["reads"] == i2["reads"]).all(), f"same   {m}: with and without the iterates")
    bad += check((X == p._X).all() and (y == p._y).all() and counts == (p.grads, p.matrix), "same   data and counters")
    cut = solvers.timing_entry(p, {"method": "lbfgs"}, 0, T, 100, 1e-9)
    bad += check(len(cut) == 1, f"entry  `seconds` = 1e-9: {len(cut)} line")
    from scipy import sparse
    q = core.Problem("sparse", sparse.csr_matrix(p._X), p._y, p.lam)
    bad += check(solvers.timing_entry(q, {"method": "lbfgs"}, 0, T) == [], "entry  sparse data: no line")
    q = core.Problem("wide", np.zeros((4, 800)), np.array([0, 1, 2, 0]), 0.25)
    bad += check(solvers.timing_entry(q, {"method": "newton"}, 0, T) == [], "entry  more than 1,500 unknowns: Newton gives no line")
    print(f"failures: {bad}   ({time.time() - t0:.1f} s)")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
