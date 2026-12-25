#!/usr/bin/env python3
"""ct12_torch.py against the numpy engine adam/bench/methods/_ct_adam12.py, on made-up data (no file is read; a few minutes on one core).
    python adam/recognized/test_ct12_torch.py            on the CPU, in double and single precision
    python adam/recognized/test_ct12_torch.py cuda       on the card
Checks: (1) both reach a relative gap of 1e-3 and 1e-6, and their mean reads over the seeds differ by less than 4 standard errors and one update
(the random numbers are not the same, and single runs vary by up to 40 % at 1e-3);
(2) the means kept by the table are the means of its lines; (3) ask/tell gives the same iterates as fit; (4) features computed by a function give the same iterates as stored ones."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "bench"), os.path.join(HERE, "..", "bench", "methods")]
import torch  # noqa: E402
import _ct_adam12 as numpy_engine  # noqa: E402
import core  # noqa: E402
import ct12_torch  # noqa: E402

F64 = torch.float64


def made_up(n, d, K, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) * np.logspace(0, -1.5, d) @ np.linalg.qr(rng.standard_normal((d, d)))[0]
    X /= np.sqrt((X * X).mean(0))
    Z = X @ rng.standard_normal((d, K)) * 1.5 / np.sqrt(d) + rng.gumbel(size=(n, K))
    return X, Z.argmax(1)


def minimum(p):
    """Newton's method in double precision."""
    W, Q = np.zeros((p.K, p.d)), core.gauge_basis(p.K)
    for _ in range(12):
        P = core.softmax_rows(p._X @ W.T)
        R = P.copy()
        R[np.arange(p.n), p._y] -= 1.0
        g = R.T @ p._X / p.n + p.lam * W
        C = np.einsum("ia,ab,ac->ibc", P, Q, Q) - np.einsum("ib,ic->ibc", P @ Q, P @ Q)
        H = np.einsum("ibc,ij,ik->bjck", C, p._X, p._X, optimize=True).reshape((p.K - 1) * p.d, -1) / p.n
        W = W - Q @ np.linalg.solve(H + p.lam * np.eye(len(H)), (Q.T @ g).ravel()).reshape(p.K - 1, p.d)
    return p.objective(W)


class Record:
    """What the numpy engine needs of the harness."""
    stop = False

    def __init__(self, p, passes):
        self.p, self.passes, self.hits, self.best = p, passes, {}, np.inf
        p.grads, p.matrix = 0, 0.0

    def room(self, b):
        return self.p.grads < self.passes * self.p.n

    def note_memory(self, floats):
        pass

    def look(self, W, reads):
        gap = (self.p.objective(W) - self.p.fref) / (self.p.f0 - self.p.fref)
        self.best = min(self.best, gap)
        for T in (1e-3, 1e-6):
            if gap <= T and T not in self.hits:
                self.hits[T] = reads

    def after_update(self, W):
        self.look(W, self.p.grads / self.p.n)


def compare(n, d, K, b, device, dtype, passes=9, seeds=8):
    X, y = made_up(n, d, K)
    p = core.Problem("made up", X, y, 1.0 / n)
    p.fref = minimum(p)
    Xt, yt = torch.as_tensor(X, dtype=dtype, device=device), torch.as_tensor(y, device=device)
    options = {k: ct12_torch.OPTIONS[k] for k in ct12_torch.CARD}       # the constants of the numpy engine, also on the card
    a, c = [], []
    for s in range(seeds):
        r = Record(p, passes)
        numpy_engine.adam(p, r, numpy_engine.shape(p)(p, s, r, {"b": b}))
        a.append([r.hits.get(T, np.inf) for T in (1e-3, 1e-6)])
        r = Record(p, passes)
        ct12_torch.CTAdamHead(p.lam, b, s, **options).fit(Xt, yt, passes, lambda h: r.look(h.W.cpu().numpy(), h.passes))
        c.append([r.hits.get(T, np.inf) for T in (1e-3, 1e-6)])
    a, c = np.array(a), np.array(c)
    assert np.isfinite(a).all() and np.isfinite(c).all()
    error = np.sqrt((a.var(0, ddof=1) + c.var(0, ddof=1)) / seeds)
    print(f"n {n} D {(K - 1) * d} batch {b} {str(dtype)[6:]}: mean reads to 1e-3 and 1e-6: numpy {a.mean(0).round(2)}, PyTorch {c.mean(0).round(2)}, standard error of the difference {error.round(2)}")
    assert (abs(c.mean(0) - a.mean(0)) <= 4.0 * error + 1.01 * b / n).all()


def table(device):
    X, y = (torch.as_tensor(v, device=device) for v in made_up(3000, 12, 4))
    h = ct12_torch.CTAdamHead(1e-3, 100).fit(X, y, 3)
    J, U = h.table[:, :4], h.table[:, h.iU:]
    H = torch.einsum("iq,ij,ik->qjk", U, X, X) / 3000
    assert torch.allclose(h.Jbar, J.T @ X / 3000, atol=1e-12) and torch.allclose(h.H, H, atol=1e-10)
    s = ct12_torch.CTAdamHead(1e-3, 100).start(3000, 12, 4, device, F64)
    while s.passes < 3:
        rows = s.ask()
        s.tell(X[rows], y[rows])
    f = ct12_torch.CTAdamHead(1e-3, 100, solve=F64)
    calls = []

    def features(rows):
        calls.append(len(rows))
        return X[rows].to(torch.float32)
    f = f.fit(features, y, 3, d=12)
    assert torch.equal(h.W, s.W) and torch.allclose(h.W, f.W, atol=1e-3 * float(h.W.abs().max()))
    print("table, ask/tell and features by function: ok;", len(calls), "calls for", f.t, "updates")


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    torch.set_num_threads(1)
    table(device)
    for dtype in ((torch.float32,) if device == "cuda" else (F64, torch.float32)):
        compare(6000, 20, 2, 128, device, dtype)
        compare(6000, 20, 4, 128, device, dtype)
    numpy_engine.D_CHOLESKY = ct12_torch.D_CHOLESKY = 50                # the shape for large D: conjugate gradients
    compare(6000, 20, 4, 128, device, torch.float32)
    print("all checks passed")
