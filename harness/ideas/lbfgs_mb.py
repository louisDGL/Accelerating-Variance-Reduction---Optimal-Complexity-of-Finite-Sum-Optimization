"""lbfgs_mb: stochastic L-BFGS on mini-batches, two published forms.

same = 0, multi-batch L-BFGS (Berahas, Nocedal and Takac 2016): batch S_k = [A_k | M_k | B_k] of b rows, B_k = A_{k+1} = O_k the overlap of r b rows with the next
batch; the curvature pair is taken on the overlap: s_k = w_{k+1} - w_k, y_k = g_{O_k}(w_{k+1}) - g_{O_k}(w_k). g_{O_k}(w_{k+1}) is the first part of the next
batch gradient, so a step reads exactly b rows, (1 - r) b of them fresh.
same = 1, oLBFGS (Schraudolph, Yu and Guenter 2007): y_k = g_{S_k}(w_{k+1}) - g_{S_k}(w_k) + damp s_k on the same batch: 2 b reads per step.
Both: d_k = -H_k g_{S_k}(w_k) by the two-loop recursion over the last `mem` pairs, H_0 = s'y / y'y; a pair is kept only if s'y > 1e-8 |s| |y|;
w_{k+1} = w_k + lr s(t) d_k, the step length capped at cap |w| when cap > 0; s(t): const, lin (to 0 at `hor` passes) or cos.  Before the first pair: a plain
gradient step of length lr0."""
import math

import numpy as np

KNOBS = {"b": 512, "r": 0.25, "lr": 0.3, "mem": 10, "same": 0, "damp": 0.0, "sched": "const", "hor": 100.0, "cap": 0.0, "lr0": 0.1}


def _s(o, passes):
    p = min(1.0, passes / o["hor"])
    if o["sched"] == "lin":
        return 1 - p
    if o["sched"] == "cos":
        return 0.5 * (1 + math.cos(math.pi * p))
    return 1.0


def _stream(n, seed):
    r = np.random.default_rng(np.random.SeedSequence([31, seed]))
    while True:
        yield from r.permutation(n)


def _take(it, k):
    return np.fromiter((next(it) for _ in range(k)), np.int64, k)


def _direction(g, S, Y):
    q = g.copy()
    al = []
    for s, y in zip(reversed(S), reversed(Y)):
        a = (s @ q) / (y @ s)
        al.append(a)
        q -= a * y
    s, y = S[-1], Y[-1]
    q *= (s @ y) / (y @ y)
    for (s, y), a in zip(zip(S, Y), reversed(al)):
        q += (a - (y @ q) / (y @ s)) * s
    return -q


def run(prob, o, seed, rec):
    n, same, mem = prob.n, int(o["same"]), int(o["mem"])
    b = min(int(o["b"]), n)
    ov = 0 if same else min(b // 2, max(1, int(round(o["r"] * b))))
    w = prob.start(seed)
    S, Y = [], []
    rec.note_memory((2 * mem + 4) * w.size)
    it = _stream(n, seed)
    A, gA = None, None                                                            # first part of the batch and its gradient at w (read at the last step)
    while True:
        if same:
            batch = _take(it, b)
            g = prob.grad(w, batch)
        else:
            k = b - ov if A is None else b - 2 * ov
            M, B = _take(it, k), _take(it, ov)
            gM, gB = prob.grad(w, M), prob.grad(w, B)
            g = (k * gM + ov * gB + (ov * gA if A is not None else 0.0)) / b
        step = o["lr"] * _s(o, rec.passes()) * _direction(g, S, Y) if S else -o["lr0"] * g
        if o["cap"] > 0:
            lim, nn = o["cap"] * (np.linalg.norm(w) + 1e-12), np.linalg.norm(step)
            if nn > lim:
                step *= lim / nn
        w = w + step
        if not np.isfinite(w).all():
            raise FloatingPointError("non-finite weights")
        if same:
            y = prob.grad(w, batch) - g + o["damp"] * step
        else:
            gA = prob.grad(w, B)
            A, y = B, gA - gB
        sy = float(step @ y)
        if sy > 1e-8 * np.linalg.norm(step) * np.linalg.norm(y):
            S.append(step)
            Y.append(y)
            if len(S) > mem:
                S.pop(0)
                Y.pop(0)
        if rec(w):
            return
