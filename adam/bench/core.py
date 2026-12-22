#!/usr/bin/env python3
"""Core of the benchmark harness of the Adam study (protocol: paper/adam/process/BENCH_PROTOCOL.md).

One problem class for every method: ridge multinomial logistic regression
    F(W) = (1/n) sum_i [ logsumexp(W x_i) - (W x_i)_{y_i} ] + (lam/2) ||W||_F^2,   W in R^{K x d}, W_0 = 0,
on a dense array or a scipy CSR matrix X (never densified). A method touches the data only through the counted
primitives of `Problem`; a `Recorder` created by the harness counts the passes, measures the loop time (objective
evaluations excluded) and records the relative gap (F(W) - F_ref)/(F(0) - F_ref) at fixed checkpoints.

The arithmetic of the residuals, of the objective, of the batches, of the SAGA loop, of `gauge` and of `polar_gauge` is
copied from adam/experiments/n3_mnist.py (reviewed), so that on MNIST the harness reproduces the stored runs of that
script (see `run.py check`). The exact interface is documented in adam/bench/README.md.
"""
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
REFDIR = ROOT / "adam" / "results" / "bench" / "ref"     # reference values: always the stored ones
# Result files of tune/time/report. ADAM_BENCH_OUT redirects them (checks and tests that must not touch the stored
# cells, e.g. a smoke run in a temporary directory); the reference values are read from REFDIR in every case.
RES = Path(os.environ["ADAM_BENCH_OUT"]) if os.environ.get("ADAM_BENCH_OUT") else ROOT / "adam" / "results" / "bench"
MNIST = ROOT / "_scratch" / "neurips_review" / "repro" / "data" / "mnist.npz"
MNIST_LAM = 1e-4
DIGITS_LAM = 1e-4                         # scikit-learn digits, development data (pixels / 16)
TARGETS = (1e-3, 1e-6, 1e-9)              # relative gaps of the protocol (Section 3); 1e-6 is the headline
HEADLINE = 1e-6
BUDGET = 100                              # passes (Section 4)
CERT_FACTOR = 100.0                       # a target is reportable if cert <= target * (f0 - fref) / 100
REMEAN_PASSES = 10                        # the table mean of saga_run is recomputed every REMEAN_PASSES passes
                                          # (1 until Amendment 1, A1.10, of the protocol: 22 Dec 2026, 22:05)
LAMS = ("main", "ill")
TRACKS = ("scaled", "raw")


# ------------------------------------------------------------------ arithmetic copied from n3_mnist.py
def softmax_rows(Z):
    P = Z - Z.max(axis=1, keepdims=True)
    np.exp(P, out=P)
    P /= P.sum(axis=1, keepdims=True)
    return P


def residual_rows(Z, y):
    P = softmax_rows(Z)
    P[np.arange(len(y)), y] -= 1.0
    return P


def gauge(S):
    """Project a K x d step on the gauge subspace 1^T S = 0 (in place; softmax is invariant to W + 1 v^T)."""
    S -= S.mean(axis=0, keepdims=True)
    return S


_Q = {}


def gauge_basis(K):
    """Orthonormal basis (K x (K-1)) of the vectors of R^K with zero sum, as in n3_mnist.py."""
    if K not in _Q:
        C = np.eye(K) - np.full((K, K), 1.0 / K)
        _Q[K] = np.linalg.qr(C[:, :K - 1])[0]
    return _Q[K]


def polar_gauge(M):
    """Polar factor of the K x d matrix M restricted to the gauge subspace (singular values below 1e-15 of the
    largest are dropped), as in n3_mnist.py."""
    Q = gauge_basis(M.shape[0])
    U, s, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    k = int(np.count_nonzero(s > 1e-15 * s[0]))
    return Q @ (U[:, :k] @ Vt[:k])


# ------------------------------------------------------------------ the problem and its counted primitives
def ref_path(dataset, lam, track):
    """File of the reference value (JSON); the iterate is next to it with the suffix .npz."""
    if dataset in ("mnist", "digits"):            # development data: one setting each, whatever lam and track
        return REFDIR / f"{dataset}.json"
    return REFDIR / f"{dataset}__{track}__{lam}.json"


class Problem:
    """Data of one (dataset, lam, track) and the counted primitives. Attributes for the methods: name, track,
    lam_name, lam, n, d, K, b (batch size of the cell, 128), sparse, fref, f0, cert, targets (the reportable ones). The counters `grads` (component
    gradients) and `matrix` (matrix passes) are reset by each Recorder and must not be written by a method.

    Index arrays passed to the primitives are integer arrays of distinct or repeated row numbers; the last sliced
    block X[idx] is cached, so calling residuals(W, idx) then backproject(Rb, idx) slices the data once."""

    def __init__(self, name, X, y, lam, track="scaled", lam_name="main"):
        self.name, self.track, self.lam_name, self.lam = name, track, lam_name, float(lam)
        self._X, self._y = X, np.asarray(y, dtype=np.int64)
        self.n, self.d = X.shape
        self.K = int(self._y.max()) + 1
        self.sparse = not isinstance(X, np.ndarray)
        self._rows = np.arange(self.n)
        self._cache_idx, self._cache_X, self._cache_X2 = None, None, None
        self._Xsq = None
        self.grads, self.matrix = 0, 0.0
        self.b = 128                                  # batch size of the benchmark cell (set by the harness)
        self.f0 = self.objective(np.zeros((self.K, self.d)))
        self.fref, self.cert, self.targets = None, None, ()

    # --- reference value
    def set_reference(self, fref, cert):
        self.fref, self.cert = float(fref), float(cert)
        scale = self.f0 - self.fref
        self.targets = tuple(t for t in TARGETS if CERT_FACTOR * self.cert <= t * scale)

    # --- internal slicing
    def _block(self, idx):
        c = self._cache_idx
        if c is None or len(c) != len(idx) or not np.array_equal(c, idx):
            self._cache_idx = np.array(idx, copy=True)
            self._cache_X = self._X[idx]
            self._cache_X2 = None
        return self._cache_X

    def _block2(self, idx):
        Xb = self._block(idx)
        if self._cache_X2 is None:
            self._cache_X2 = Xb.multiply(Xb).tocsr() if self.sparse else Xb * Xb
        return self._cache_X2

    def _squares(self):
        if self._Xsq is None:
            self._Xsq = self._X.multiply(self._X).tocsr() if self.sparse else self._X * self._X
        return self._Xsq

    # --- counted primitives
    def residuals(self, W, idx):
        """softmax(X[idx] W^T) - onehot(y[idx]), shape (len(idx), K). Charges len(idx) component gradients."""
        Xb = self._block(idx)
        self.grads += len(idx)
        return residual_rows(Xb @ W.T, self._y[idx])

    def backproject(self, Rb, idx, squared=False):
        """Rb^T X[idx], shape (K, d), dense. No charge (second half of the gradients charged by `residuals`).
        squared=True uses the entrywise squares of the features (diagonal curvature estimates)."""
        return Rb.T @ (self._block2(idx) if squared else self._block(idx))

    def full_residuals(self, W):
        """Residuals of all the samples, shape (n, K). Charges n."""
        self.grads += self.n
        return residual_rows(self._X @ W.T, self._y)

    def full_backproject(self, R, squared=False):
        """R^T X, shape (K, d), dense. No charge."""
        return R.T @ (self._squares() if squared else self._X)

    def probabilities(self, Rb, idx=None):
        """Rb + onehot(y[idx]): the softmax probabilities behind residuals computed on idx (all rows if idx is
        None). No charge, no access to the features."""
        y = self._y if idx is None else self._y[idx]
        P = np.array(Rb, copy=True)
        P[np.arange(len(y)), y] += 1.0
        return P

    def hess_vec_residuals(self, W, V, idx=None, R=None):
        """Directional derivative along V (K x d) of the residuals of the rows idx (all rows if None):
        P o (X V^T) - P (P . X V^T) row by row, shape (len(idx), K); backproject it and divide by the number of rows
        to get the Hessian-vector product of the data term. Charges len(idx) (one product on one sample = one
        gradient). R: residuals already computed at the same W on the same rows (saves time, same charge)."""
        Xb = self._X if idx is None else self._block(idx)
        m = self.n if idx is None else len(idx)
        self.grads += m
        if R is None:
            P = softmax_rows(Xb @ W.T)
        else:
            P = self.probabilities(R, idx)
        A = Xb @ V.T
        B = P * A
        B -= P * B.sum(axis=1, keepdims=True)
        return B

    def weighted_gram(self, idx=None, w=None):
        """X[idx]^T diag(w) X[idx], shape (d, d); dense datasets only. Charges len(idx)/n matrix passes (idx None:
        all rows, one matrix pass; w None: unit weights)."""
        if self.sparse:
            raise ValueError("weighted_gram: dense datasets only")
        Xb = self._X if idx is None else self._block(idx)
        self.matrix += Xb.shape[0] / self.n
        if w is None:
            return Xb.T @ Xb
        return (Xb * np.asarray(w)[:, None]).T @ Xb

    def gram_matvec(self, v, idx=None):
        """X[idx]^T (X[idx] v) for a vector v of R^d (all rows if idx is None), e.g. for a power iteration on the
        feature covariance. Charges len(idx)/K component gradients: the pair of matrix-vector products costs 1/K of
        the floating-point work of len(idx) gradients (K products with X and K with X^T)."""
        Xb = self._X if idx is None else self._block(idx)
        self.grads += Xb.shape[0] / self.K
        return np.asarray(Xb.T @ (Xb @ v)).ravel()

    def project(self, V, idx=None):
        """X[idx] @ V for V of shape (d, r) (all rows if idx is None), dense (len(idx), r); dense and sparse data.
        Charges len(idx) * r / (2 K) component gradients: r d multiplications per row against 2 K d for a component
        gradient, the accounting of gram_matvec (protocol, amendment A1.7 a)."""
        V = np.asarray(V, dtype=np.float64)
        if V.ndim == 1:
            V = V[:, None]
        Xb = self._X if idx is None else self._block(idx)
        self.grads += Xb.shape[0] * V.shape[1] / (2.0 * self.K)
        return np.asarray(Xb @ V)

    def feature_stats(self):
        """(row squared norms (n,), column root mean squares (d,)). No gradient charge; not cached, so that its time
        is counted in every run that calls it."""
        # recomputed at every call (same arithmetic as _squares, whose cache must not be used here: with the cache
        # only the first run of a process paid for it, so the timed repetitions 2 and 3 and every pool worker that
        # inherited the cache from the tuning centres did not; fixed 22 Dec 2026, checker "smoke")
        sq = self._X.multiply(self._X).tocsr() if self.sparse else self._X * self._X
        rows = np.asarray(sq.sum(axis=1)).ravel()
        cols = np.sqrt(np.asarray(sq.sum(axis=0)).ravel() / self.n)
        return rows, cols

    # --- for the harness only (never called by a method)
    def objective(self, W):
        Z = self._X @ W.T
        m = Z.max(axis=1)
        lse = np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m
        return float((lse - Z[self._rows, self._y]).mean() + 0.5 * self.lam * np.vdot(W, W))

    def value_and_grad(self, W):
        """F(W) and its gradient (K x d); used by the reference computation, not counted."""
        Z = self._X @ W.T
        off = Z.max(axis=1)
        E = np.exp(Z - off[:, None])
        s = E.sum(axis=1)
        loss = (np.log(s) + off - Z[self._rows, self._y]).mean()
        E /= s[:, None]
        E[self._rows, self._y] -= 1.0
        g = (E.T @ self._X) / self.n + self.lam * W
        return float(loss + 0.5 * self.lam * np.vdot(W, W)), np.asarray(g)


def _get_data():
    spec = importlib.util.spec_from_file_location("adam_get_data", ROOT / "adam" / "tools" / "get_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_problem(dataset, lam="main", track="scaled", need_ref=True):
    """The problem of the protocol. dataset: "mnist" (paper's setting: pixels/255, lam = 1e-4 whatever `lam`, no
    scaling whatever `track`) or a name of adam/tools/get_data.py. lam: "main" (1/n) or "ill" (1e-2/n). track:
    "scaled" (dense features divided by their root mean square, all-zero features dropped, no centering; sparse
    datasets unchanged) or "raw" (as distributed). The reference value is read from adam/results/bench/ref/
    (command `run.py ref`); need_ref=False returns a problem without it (fref None)."""
    if lam not in LAMS or track not in TRACKS:
        raise ValueError(f"lam must be one of {LAMS} and track one of {TRACKS}")
    if dataset == "mnist":
        with np.load(MNIST) as z:
            y = z["y_train"].astype(np.int64)
            X = z["x_train"].reshape(len(y), -1).astype(np.float64)
        X /= 255.0
        lam_value = MNIST_LAM
    elif dataset == "digits":
        # development data, special-cased like "mnist": scikit-learn's digits (1797 x 64, 10 classes), pixels / 16,
        # lam = 1e-4 whatever `lam`, no scaling whatever `track`
        from sklearn.datasets import load_digits
        dg = load_digits()
        y = np.asarray(dg.target, dtype=np.int64)
        X = np.ascontiguousarray(dg.data, dtype=np.float64) / 16.0
        lam_value = DIGITS_LAM
    else:
        X, y = _get_data().load(dataset)
        if isinstance(X, np.ndarray):
            if track == "scaled":
                rms = np.sqrt((X * X).mean(axis=0))
                keep = rms > 0
                X = X[:, keep] / rms[keep]
            X = np.ascontiguousarray(X, dtype=np.float64)
        else:
            X = X.tocsr().astype(np.float64)
        lam_value = (1.0 if lam == "main" else 1e-2) / X.shape[0]
    prob = Problem(dataset, X, y, lam_value, track=track, lam_name=lam)
    f = ref_path(dataset, lam, track)
    if f.exists():
        r = json.loads(f.read_text())
        prob.set_reference(r["fref"], r["cert"])
    elif need_ref:
        raise FileNotFoundError(f"no reference value for {dataset} (lam {lam}, track {track}): run "
                                f"python3 adam/bench/run.py ref --dataset {dataset} --lam {lam} --track {track}")
    return prob


# ------------------------------------------------------------------ recorder
def checkpoint_grid(budget):
    """Passes at which the gap is recorded: 1.5, 2, ..., 8, then every whole pass up to the budget."""
    return [1.5 + 0.5 * i for i in range(14)] + list(range(9, int(budget) + 1))


class Recorder:
    """One per run. The method calls rec.after_update(W) after every update of its iterate and leaves its loop when
    rec.stop is True. Checkpoints: the first update with at least 1.5, 2, ..., 8, 9, 10, ... passes of component
    gradients. Columns of rec.points: [passes, loop seconds, relative gap, matrix passes, updates].

    stop_gap: the run stops once a recorded gap is at or below it (default: the smallest reportable target of the
    problem; tuning runs use the selection target). stall=True adds the stall rule of n3_mnist.py (after 16 passes:
    gap above stop_gap and best gap of the last 10 passes not 1 % below the best gap before)."""

    def __init__(self, prob, budget=BUDGET, stop_gap=None, stall=False, setup_seconds=0.0, setup_grads=0.0,
                 setup_matrix=0.0):
        if prob.fref is None:
            raise ValueError("Recorder: the problem has no reference value")
        self.prob, self.budget, self.stall = prob, budget, stall
        if stop_gap is None:
            stop_gap = min(prob.targets) if prob.targets else 0.0
        self.stop_gap = stop_gap
        self.scale = prob.f0 - prob.fref
        self.values = [prob.f0]                       # F(W) at the checkpoints, full precision (not stored)
        self.status, self.stop = "complete", False
        self.memory, self.updates = 0, 0
        self._grid = [c * prob.n for c in checkpoint_grid(budget)]
        self._k = 0
        self._last_W, self._last_recorded = None, 0
        self._limit = budget * prob.n
        # setup_seconds, setup_grads: time and gradients already spent by the default rule (cheap statistics)
        prob.grads, prob.matrix = setup_grads, float(setup_matrix)   # matrix passes of the default rule count too
        self.elapsed = float(setup_seconds)
        self.points = [[setup_grads / prob.n, self.elapsed, 1.0, prob.matrix, 0]]      # the start: gap 1 at W_0
        self._t0 = time.perf_counter()

    def room(self, c):
        """True if c more component gradients fit in the budget."""
        return self.prob.grads + c <= self._limit

    def note_memory(self, extra_floats):
        """Floats stored by the method beyond the data and one iterate (largest value noted is kept)."""
        self.memory = max(self.memory, int(extra_floats))

    def passes(self):
        return self.prob.grads / self.prob.n

    def _record(self, W):
        F = self.prob.objective(W)
        gap = (F - self.prob.fref) / self.scale
        self.values.append(F)
        self.points.append([self.passes(), self.elapsed, gap, self.prob.matrix, self.updates])
        self._last_recorded = self.updates
        return gap

    def after_update(self, W):
        self.updates += 1
        self._last_W = W
        g = self.prob.grads
        due = self._k < len(self._grid) and g >= self._grid[self._k]
        if not due and g < self._limit:
            return
        self.elapsed += time.perf_counter() - self._t0          # the clock stops during the objective evaluation
        if due:
            gap = self._record(W)
            while self._k < len(self._grid) and g >= self._grid[self._k]:
                self._k += 1
            if not np.isfinite(gap) or gap > 10.0:
                self.status, self.stop = "diverged", True
            elif gap <= self.stop_gap:
                self.status, self.stop = "stopped: reached %g" % self.stop_gap, True
            elif self.stall and g >= 16 * self.prob.n:
                now = g / self.prob.n
                old = [p[2] for p in self.points if p[0] <= now - 10 + 1e-9]
                if old and min(p[2] for p in self.points) > 0.99 * min(old):
                    self.status, self.stop = "stopped: stalled", True
        if g >= self._limit:
            self.stop = True
        self._t0 = time.perf_counter()

    def finish(self):
        """Called by the harness when the method returns: stops the clock and records the last iterate if it was
        not a checkpoint (as n3_mnist.py does at the end of a complete run)."""
        self.elapsed += time.perf_counter() - self._t0
        if self.status == "complete" and self._last_W is not None and self._last_recorded != self.updates:
            gap = self._record(self._last_W)
            if not np.isfinite(gap) or gap > 10.0:
                self.status = "diverged"
        self.stop = True
        self._last_W = None
        return self


def passes_to(points, target, budget=BUDGET, col=0):
    """Passes (col=0) or seconds (col=1) at the first checkpoint within the budget whose gap is at or below the
    target; None if there is none."""
    for p in points:
        if p[0] > budget + 1e-9:
            break
        if p[2] <= target:
            return p[col]
    return None


# ------------------------------------------------------------------ batches and the SAGA loop
def batches(prob, seed, b, order="iid"):
    """Endless iterator of index arrays. "iid": independent batches of b distinct indices, exactly the stream of
    n3_mnist.py (and of the paper). "rr": random reshuffling, a fresh permutation per pass cut into consecutive
    blocks of b (the last block of a pass is shorter when b does not divide n)."""
    n = prob.n
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    if order == "iid":
        while True:
            yield draw.choice(n, b, replace=False, shuffle=False)
    elif order == "rr":
        while True:
            perm = draw.permutation(n)
            for s in range(0, n, b):
                yield perm[s:s + b]
    else:
        raise ValueError(order)


def saga_run(prob, cfg, seed, rec, step, b=128, order="iid", remean=True):
    """The loop of n3_mnist.py: a table R of the n x K residuals filled at W_0 = 0 (one pass), the estimator
        omega = mean + lam W + (R_new - R_old)^T X_B / |B|,       mean = R^T X / n,
    then S = step(state, W, omega, t, info) and W -= S. `state` is a dict owned by the step (empty at t = 0);
    t is the number of updates already made; info = {"idx", "new", "old" (residuals of the batch, new and from the
    table), "passes" (component gradients / n before this update, as a float: (n + t b)/n for full batches),
    "mean" (the table mean, read only), "R" (the table, read only), "b", "cfg", "prob", "rec"}.
    remean: the table mean is recomputed from the table every REMEAN_PASSES passes (every round(n/b) updates for
    one pass; not charged in passes, its time is counted); remean=False is the exact arithmetic of n3_mnist.py
    (incremental mean only). Measured on MNIST, 65 passes: the incremental mean is off by 9e-16 in Frobenius norm
    after 30,000 updates, and the recomputation every pass adds 26 % (SAGA-Muon) to 38 % (SAGA) to the loop time.
    Returns the final iterate."""
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    W = np.zeros((K, d))
    R = prob.full_residuals(W)
    mean = prob.full_backproject(R) / n
    rec.note_memory(n * K + K * d)                    # the table and its mean
    period = max(1, round(n / b)) * REMEAN_PASSES
    state, t = {}, 0
    stream = batches(prob, seed, b, order)
    info = {"mean": mean, "R": R, "b": b, "cfg": cfg, "prob": prob, "rec": rec}
    while not rec.stop and rec.room(b):
        idx = next(stream)
        info["passes"] = prob.grads / n
        cur = prob.residuals(W, idx)
        old = R[idx]
        delta = prob.backproject(cur - old, idx)
        omega = mean + lam * W + delta / len(idx)
        info["idx"], info["new"], info["old"] = idx, cur, old
        S = step(state, W, omega, t, info)
        mean += delta / n
        R[idx] = cur
        W -= S
        t += 1
        if remean and t % period == 0:
            mean[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    return W


# ------------------------------------------------------------------ reference value (harness only)
def reference(prob, max_seconds=1500.0, log=print):
    """Lowest value found by L-BFGS (scipy) from W_0 = 0 followed by Newton steps with conjugate gradients, until
    the certificate ||grad F||^2 / (2 lam) (an upper bound of F - min F, by strong convexity) stops improving.
    Returns a dict with W, fref (F at the point of smallest certificate), cert, the gradient norm and the seconds."""
    from scipy.optimize import minimize
    K, d, n, lam = prob.K, prob.d, prob.n, prob.lam
    X = prob._X
    t0 = time.perf_counter()
    last = {"x": np.zeros(K * d), "evals": 0}

    class _Timeout(Exception):
        pass

    def fg(flat):
        v, g = prob.value_and_grad(flat.reshape(K, d))
        last["evals"] += 1
        if time.perf_counter() - t0 > 0.4 * max_seconds:
            raise _Timeout
        return v, g.ravel()

    def keep(xk):
        last["x"] = np.array(xk, copy=True)

    try:
        sol = minimize(fg, np.zeros(K * d), method="L-BFGS-B", jac=True, callback=keep,
                       options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2500, "maxfun": 100000, "maxcor": 12})
        W, lb_it = sol.x.reshape(K, d), int(sol.nit)
    except _Timeout:
        W, lb_it = last["x"].reshape(K, d), -1
    W = W - W.mean(axis=0, keepdims=True)             # gauge: the minimizer has zero column means
    F, g = prob.value_and_grad(W)
    gn = float(np.linalg.norm(g))
    lb_secs = time.perf_counter() - t0
    log(f"  L-BFGS: {lb_it} iterations, {last['evals']} evaluations, {lb_secs:.1f} s, F = {F:.16g}, "
        f"|grad| = {gn:.3e}, certificate {gn * gn / (2 * lam):.3e}")
    best = {"W": W.copy(), "F": F, "gn": gn}
    newton, cg_total, weak = 0, 0, 0
    while time.perf_counter() - t0 < max_seconds and newton < 60 and weak < 2 and gn > 0:
        P = softmax_rows(X @ W.T)

        def hv(V):
            A = X @ V.T
            Bm = P * A
            Bm -= P * Bm.sum(axis=1, keepdims=True)
            return np.asarray(Bm.T @ X) / n + lam * V

        # conjugate gradients on H p = -g (H >= lam I), to a relative residual of 1e-2 min(1, sqrt|g|)
        tol = 1e-2 * min(1.0, np.sqrt(gn)) * gn
        p = np.zeros_like(W)
        r = -g.copy()
        q = r.copy()
        rr = float(np.vdot(r, r))
        for _ in range(3000):
            if np.sqrt(rr) <= tol or time.perf_counter() - t0 > max_seconds:
                break
            Hq = hv(q)
            a = rr / float(np.vdot(q, Hq))
            p += a * q
            r -= a * Hq
            rr_new = float(np.vdot(r, r))
            q = r + (rr_new / rr) * q
            rr = rr_new
            cg_total += 1
        # backtracking: accept a step that decreases F sufficiently, or (at the rounding level of F) the gradient
        slope = float(np.vdot(g, p))
        s, ok = 1.0, False
        for _ in range(30):
            Wn = W + s * p
            Fn, gnew = prob.value_and_grad(Wn)
            gnn = float(np.linalg.norm(gnew))
            if Fn <= F + 1e-4 * s * slope or gnn < gn:
                ok = True
                break
            s *= 0.5
        newton += 1
        if not ok:
            break
        # two steps in a row that neither halve |grad| nor lower F beyond its rounding level: rounding floor.
        # (Until 22 Dec 2026, 22:20 the test was on |grad| alone, which stopped the damped phase of an
        # ill-conditioned cell, sensorless at lam = 1e-2/n, after two steps; converged references are unaffected.)
        weak = weak + 1 if (gnn > 0.5 * gn and F - Fn <= 1e-13 * max(1.0, abs(F))) else 0
        W, F, g, gn = Wn, Fn, gnew, gnn
        if gn < best["gn"]:
            best = {"W": W.copy(), "F": F, "gn": gn}
        log(f"  Newton {newton}: step {s:g}, {cg_total} CG products so far, F = {F:.16g}, |grad| = {gn:.3e}")
    return {"W": best["W"], "fref": best["F"], "cert": best["gn"] ** 2 / (2 * lam), "grad_norm": best["gn"],
            "seconds": time.perf_counter() - t0, "lbfgs_iterations": lb_it, "lbfgs_seconds": lb_secs,
            "newton_steps": newton, "cg_products": cg_total}
