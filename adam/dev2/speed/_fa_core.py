"""Fast engine of the lineage `speed` (second round, development): the SAME iterates as `_ms_one_v2.run_one` with the
fixed options of ms_adam_one_v2 (function run_ms) and as `_msi_two.run_msi` with those of msi_half_v2 (function
run_msi) and as `_acc_ms_gate.py` with those of acc_ms_gate (run_ms with the option gate), up to rounding, with the same charged passes and matrix passes, in fewer seconds. It is not a method file.
The data are touched through the counted primitives of core.Problem only. The algorithms are defined by the docstrings
of the two original engines; nothing below is a new algorithm, except the three switches of BIG, which act only when
b is not 128 and leave b = 128 unchanged.

What is done differently from the originals (each item is an identity of the arithmetic, up to rounding):
  1. the gauge. Every K x d array of the loop (table mean, first moment, iterate) has zero column sums, so the matrix
     shapes hold its K-1 coordinates in the basis Q and the diagonal shape of a problem with K = 2 holds one row (the
     second is its opposite; the two rows of V are equal). The back-projections have K-1 columns instead of K.
  2. the diagonal of the table curvature and kappa_i = 1 - |p_i|^2 are functions of the table: they are brought up to
     date for the rows written since the last time only when they are READ (a feed of V, a new importance law), in
     blocks of rows, not at every update.
  3. importance rows: the uniform numbers and the searches of all the updates up to the next feed or the next law are
     made in one call (same random stream). run_msi: the refreshed rows and the batch are computed at the same iterate,
     so they are sliced, evaluated and back-projected together (two groups of columns).
  4. scalars (bias corrections, step, 1 - beta) are merged and the arrays updated in place: no temporary of the size of
     the iterate, which on sparse data (K d = 94,472 on rcv1) costs page faults at every update.
  5. the clipping test: the norm |N|_Sigma is computed only when the bound |N|_F sqrt(|Sigma|_inf) does not already
     show that the step is short enough (same decision).
  6. the factor of update 0 is block diagonal with equal blocks: one d x d eigendecomposition. The operator of a feed is
     kept as E, h (two products per step) when fewer than D updates follow before the next feed, instead of being
     multiplied out.
  7. the sum over the class pairs of a feed is one matrix product.

BIG (switches for b > 128; at b = 128 they change nothing):
  shape_b    the shape rule d <= dmax_mult * b is read at this batch size (128), so that the shape does not move with b;
  first_cap  the first feed after update 0 is at most `cap` (half a pass) updates away;
  beta1_law  "const": beta1 as given; "passes": beta1 ** (b / 128), the memory of the first moment is constant in rows.
  law_per_pass   refreshes of the importance law per pass (20 in the original).
"""
import math
import os
import sys

import numpy as np
from scipy.linalg.blas import daxpy, dscal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BIG = {"shape_b": 128, "first_cap": True, "beta1_law": "const", "law_per_pass": 20}
LAST = {}


def _beta1(o, b):
    return float(o["beta1"]) ** (b / 128.0) if o.get("beta1_law", "const") == "passes" else float(o["beta1"])


def _uniq(a):
    """Sorted distinct values of a small integer array and their counts (np.unique without its overhead)."""
    a = np.sort(a)
    new = a[1:] != a[:-1]
    if new.all():
        return a, None
    st = np.flatnonzero(np.concatenate(([True], new)))
    return a[st], np.diff(np.append(st, len(a)))


class Merge:
    """The distinct rows of a permutation block and of a few importance draws, with their counts (None: all 1). Small
    batches: sorted, as np.unique. Large ones: the block first, then the drawn rows that are not in it, found with a
    stamp per row instead of a sort (same set, same counts; the order of the rows only moves the rounding)."""

    def __init__(self, n, large):
        self.k, self.large = 0, large
        if large:
            self.stamp, self.place = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)

    def __call__(self, idx, draws):
        if not self.large:
            return _uniq(np.concatenate((idx, draws)))
        self.k += 1
        u, c = _uniq(draws)
        self.stamp[idx] = self.k
        self.place[idx] = np.arange(len(idx))
        dup = self.stamp.take(u) == self.k
        if c is None and not dup.any():
            return np.concatenate((idx, u)), None
        c = np.ones(len(u), dtype=np.int64) if c is None else c
        cnt = np.ones(len(idx) + len(u) - int(dup.sum()), dtype=np.int64)
        cnt[self.place.take(u[dup])] += c[dup]
        cnt[len(idx):] = c[~dup]
        return np.concatenate((idx, u[~dup])), cnt


class Table:
    """The residual table R and what is read off it: kappa and the diagonal Dg of the curvature, both lazily."""

    def __init__(self, prob, mode, need_diag, chunk=1024):
        # mode: "Q" (statistic [Q^T (diag p - p p^T) Q]_aa), "kappa" (one column: 1 - |p|^2), "class" (p (1 - p))
        self.prob, self.mode, self.need_diag, self.chunk = prob, mode, need_diag, chunk
        n, K = prob.n, prob.K
        self.n, self.K, self.two = n, K, K == 2
        self.R = np.zeros(n) if self.two else np.zeros((n, K))      # K = 2: the first column (the second is -it)
        self.kap = np.full(n, 1.0 - 1.0 / K)
        self.Q = core.gauge_basis(K)
        self.q2 = float(self.Q[0, 0] - self.Q[1, 0]) if self.two else None
        self.pend_k, self.pend_d, self.need_kap = [], [], True
        self.C = self.Dg = None

    def start_diag(self, colms):
        n, K = self.n, self.K
        if self.mode == "Q" and not self.two:
            self.C, self.Dg = np.full((n, K - 1), 1.0 / K), np.tile(colms / K, (K - 1, 1))
        elif self.mode == "class" and not self.two:
            c0 = (K - 1.0) / (K * K)
            self.C, self.Dg = np.full((n, K), c0), np.tile(colms * c0, (K, 1))
        else:                                                      # one column; K = 2: 2 p (1 - p) = kappa
            c0 = {"Q": 1.0 / K, "class": (K - 1.0) / (K * K), "kappa": 1.0 - 1.0 / K}[self.mode]
            self.C, self.Dg = np.full((n, 1), c0), (colms * c0)[None, :]

    def floats(self):
        return self.R.size + self.kap.size + (0 if self.C is None else self.C.size + self.Dg.size)

    def swap(self, rows, cur):
        """Write the residuals cur of the distinct rows; returns new - old in reduced columns (len(rows), K-1)."""
        if self.two:
            c = cur[:, 0]
            D = (c - self.R.take(rows)) * self.q2
            self.R[rows] = c
            D = D[:, None]
        else:
            D = (cur - self.R.take(rows, axis=0)) @ self.Q
            self.R[rows] = cur
        if self.need_kap:
            self.pend_k.append(rows)
        if self.need_diag:
            self.pend_d.append(rows)
        return D

    def _probs(self, rows):
        return self.prob.probabilities(self.R[rows], rows)          # no charge

    def kappa(self):
        if self.pend_k:
            rows = self.pend_k[0] if len(self.pend_k) == 1 else np.concatenate(self.pend_k)
            self.pend_k = []
            if self.two:
                a = np.abs(self.R.take(rows))                          # 1 - p_y
                self.kap[rows] = 2.0 * a * (1.0 - a)
            else:
                P = self._probs(rows)
                self.kap[rows] = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
        return self.kap

    def diagonal(self):
        if self.pend_d:
            mark = np.zeros(self.n, dtype=bool)
            for r in self.pend_d:
                mark[r] = True
            self.pend_d = []
            rows = np.flatnonzero(mark)
            for s in range(0, len(rows), self.chunk):
                r = rows[s:s + self.chunk]
                if self.two:
                    a = np.abs(self.R[r])
                    cn = (a * (1.0 - a) * (1.0 if self.mode == "class" else 2.0))[:, None]
                else:
                    P = self._probs(r)
                    if self.mode == "Q":
                        PQ = P @ self.Q
                        cn = P @ (self.Q * self.Q) - PQ * PQ
                    elif self.mode == "class":
                        cn = P * (1.0 - P)
                    else:
                        cn = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)[:, None]
                self.Dg += self.prob.backproject(cn - self.C[r], r, squared=True) / self.n
                self.C[r] = cn
        return self.Dg

    def reduced(self):
        return (self.R * self.q2)[:, None] if self.two else self.R @ self.Q


class Operator:
    """(V_hat + delta I)^(-p) on the reduced coordinates (K-1, d), from an eigendecomposition; three storages."""

    def __init__(self, K1, d, p, delta):
        self.K1, self.d, self.p, self.delta, self.kind = K1, d, p, delta, None

    def block(self, M):                                             # I (x) M: update 0
        h, E = np.linalg.eigh(M)
        self.kind, self.A = "right", (E * (np.maximum(h, 0.0) + self.delta) ** -self.p) @ E.T

    def full(self, Vd, uses):
        h, E = np.linalg.eigh(Vd)
        s = (np.maximum(h, 0.0) + self.delta) ** -self.p
        if uses < Vd.shape[0]:
            self.kind, self.E, self.s = "eig", E, s
        else:
            self.kind, self.A = "full", (E * s) @ E.T

    def kron(self, A, Bd):
        a, self.Ea = np.linalg.eigh(A)
        h, self.Eb = np.linalg.eigh(Bd)
        self.kind = "kron"
        self.s = (np.outer(np.maximum(a, 0.0), np.maximum(h, 0.0)) + self.delta) ** -self.p

    def classes(self, Vb, uses):                                    # K blocks d x d in the class basis
        self.kind, self.A = "classes", np.empty_like(Vb)
        for k in range(len(Vb)):
            h, E = np.linalg.eigh(Vb[k])
            self.A[k] = (E * (np.maximum(h, 0.0) + self.delta) ** -self.p) @ E.T

    def __call__(self, m):
        if self.kind == "full":
            return (self.A @ m.ravel()).reshape(m.shape)
        if self.kind == "right":
            return m @ self.A
        if self.kind == "eig":
            c = m.ravel() @ self.E
            c *= self.s
            return (self.E @ c).reshape(m.shape)
        if self.kind == "kron":
            c = (self.Ea.T @ m) @ self.Eb
            c *= self.s
            return self.Ea @ (c @ self.Eb.T)
        return np.matmul(self.A, m[:, :, None])[:, :, 0]


def pair_terms(prob, rows, P, w, pairs, rng, Q, blocks):
    """The sampled curvature term in the edge form (`_ms_one_v2.curvature_term`, `_msi_two.edge_matrix`): same random
    numbers, same kept items, same charge; the sum over the pairs is one matrix product."""
    K, d = P.shape[1], prob.d
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * w[:, None]
    if 0 < pairs < len(ia):
        theta = U.sum(axis=1) / float(pairs)
        keep = rng.random(U.shape) * theta[:, None] < U
        U = np.maximum(U, theta[:, None])
    else:
        keep = U > 0
    T = np.zeros((K, d, d)) if blocks else None
    G, c = [], []
    for l in range(len(ia)):
        k = keep[:, l]
        sel = np.flatnonzero(k)
        if len(sel):
            g = prob.weighted_gram(rows if len(sel) == len(rows) else rows[sel], U[sel, l])
            if blocks:
                T[ia[l]] += g
                T[ic[l]] += g
            else:
                q = Q[ia[l]] - Q[ic[l]]
                G.append(g.ravel()); c.append(np.outer(q, q).ravel())
    if blocks:
        return T
    K1 = K - 1
    if not G:
        return np.zeros((K1 * d, K1 * d))
    if len(G) == 1 and K1 == 1:
        return c[0][0] * G[0].reshape(d, d)
    S = (np.array(c).T @ np.array(G)).reshape(K1, K1, d, d)
    return S.transpose(0, 2, 1, 3).reshape(K1 * d, K1 * d)


class Law:
    """Row law (1 - share)/n + share a_i/sum(a), a_i = (kappa_i + lip mean kappa) |x_i|^2, and its cumulative sum."""

    def __init__(self, tab, rows2, lip):
        self.tab, self.rows2, self.lip, self.n = tab, rows2, lip, tab.n

    def get(self, share):
        kap = self.tab.kappa()
        a = (kap + self.lip * float(kap.mean())) * self.rows2
        sa = float(a.sum())
        if sa > 0:
            a *= share / sa
            a += (1.0 - share) / self.n
        else:
            a = np.full(self.n, 1.0 / self.n)
        return a, np.cumsum(a)

    def sample(self, C, u):
        return np.minimum(np.searchsorted(C, u * C[-1], side="right"), self.n - 1)


def _psi(rows2):
    m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
    return 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0


# ------------------------------------------------------------------------------------------ ms_adam_one_v2
def run_ms(prob, cfg, seed, rec, opts):
    o = dict(BIG)
    o.update(opts)
    o.update({k[1:]: v for k, v in cfg.items() if k.startswith("_")})
    want = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "exponent": "psi", "damp": 0.0,
            "curv_rows": "fresh", "rrw": True, "gauge": True, "law_metric": "euclid", "rows_dim": "matrix",
            "lazy_tol": 0.0, "schedule": "const", "clip_q": 1.0, "clip_norm": "sigma", "diag_src": "table",
            "second_diag": "fisher", "exponent_diag": 0.5, "imp_share_diag": 0.0, "big_shape": "kron", "bias": True}
    for k, v in want.items():
        if o[k] != v:
            raise KeyError(f"_fa_core.run_ms: option {k} = {o[k]!r} is not implemented (only {v!r})")
    n, K, d, b = prob.n, prob.K, prob.d, prob.b
    matrix = (not prob.sparse) and d <= float(o["dmax_mult"]) * float(o["shape_b"])
    burn = int(min(int(o["burn"]), n // (int(o["burn_div"]) * b)))
    return (_ms_matrix if matrix else _ms_diag)(prob, float(cfg["lr"]), seed, rec, o, burn)


def _ms_matrix(prob, lr, seed, rec, o, burn):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    K1, two = K - 1, K == 2
    b1, b2 = _beta1(o, b), float(o["beta2"])
    full = K1 * d <= int(o["full_max"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2, cols = prob.feature_stats()
    psi = _psi(rows2)
    p = 1.0 - 0.5 * psi
    b_imp = int(round(b * float(o["imp_share"]) * psi))
    b_perm = b - b_imp
    stream = core.batches(prob, seed, b_perm, "rr")
    burn_stream = core.batches(prob, seed, b, "iid") if burn else None
    period = max(1, round(n / b))
    remean = period * core.REMEAN_PASSES
    dfl = float(o["diag_floor"])
    tab = Table(prob, "Q" if full else "kappa", dfl > 0)
    if dfl > 0:
        tab.start_diag(cols ** 2)
    Q = tab.Q
    law = Law(tab, rows2, float(o["law_lip"]))
    Wr, Gr, m = np.zeros((K1, d)), np.zeros((K1, d)), np.zeros((K1, d))
    W = np.zeros((K, d))
    D = K1 * d if full else d
    if full:
        V = np.zeros((D, D))
    else:
        VA, VB = np.zeros((K1, K1)), np.zeros((d, d))
    op = Operator(K1, d, p, lam)
    s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * D))))
    vis = np.zeros(n, dtype=bool) if b_imp else None
    merge = Merge(n, b > 256)
    law_every = max(1, round(n / (int(o["law_per_pass"]) * b)))
    share = 1.0 - float(o["law_floor"])
    pairs = int(o["pairs"])
    rec.note_memory(tab.floats() + 4 * K * d + 2 * D * D + d * d + 4 * n)
    first, growth = max(1, int(o["refresh_first"])), float(o["refresh_growth"])
    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
    if o["first_cap"]:
        first = min(first, cap)
    nxt, gap = 0, first
    rho = float(o["clip"])
    lr1 = min(float(o["burn_lr"]), float(o["burn_mult"]) * lr)
    Sigma, sig_inf = None, 0.0
    t = pos = kfeed = clipped = seg_end = 0
    plaw = Claw = draws = None
    qc = Q[:, 0:1] if two else Q
    gate, Sp, bprod, unbias, restarts = bool(o.get("gate", False)), None, 1.0, True, 0
    X = W                                                           # the point where the estimator is evaluated
    while not rec.stop and rec.room(b):
        in_burn = t < burn
        if t >= nxt:                                                # ---- a feed of V
            ql, C = law.get(0.5)
            s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
            rows, cnt = np.unique(law.sample(C, rng.random(s_now)), return_counts=True)
            wts = cnt / (s_now * n * ql[rows])
            ngap = min(cap, max(gap + 1, int(round(gap * growth)))) if t else gap
            uses = first if t == 0 else gap
            if t == 0:
                Sigma = prob.weighted_gram(rows, wts)
                sig_inf = float(np.abs(Sigma).sum(axis=1).max())
                kfeed = 1
                if full:
                    for a in range(K1):
                        V[a * d:(a + 1) * d, a * d:(a + 1) * d] = ((1.0 - b2) / K) * Sigma
                else:
                    VA += (1.0 - b2) * np.eye(K1) / K
                    VB += (1.0 - b2) * Sigma
                op.block(Sigma / K)
            elif rec.room(len(rows) + b):
                cur = prob.residuals(W, rows)
                P = prob.probabilities(cur, rows)
                if not in_burn:
                    Gr += prob.backproject(tab.swap(rows, cur), rows) / n
                kfeed += 1
                corr = 1.0 / (1.0 - b2 ** kfeed) if b2 > 0 else 1.0
                if full:
                    S = pair_terms(prob, rows, P, wts, pairs, rng, Q, False)
                    V *= b2
                    S *= 1.0 - b2
                    V += S
                    Vd = V * corr
                    if dfl > 0:
                        di = np.diag_indices(D)
                        Vd[di] = np.maximum(Vd[di], dfl * tab.diagonal().ravel())
                    op.full(Vd, uses)
                else:
                    PQ = P @ Q
                    Ar = (Q.T * (wts @ P)) @ Q - (PQ * wts[:, None]).T @ PQ
                    wk = wts * np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
                    kbar = float(wk.sum())
                    Bm = prob.weighted_gram(rows, wk)
                    if kbar > 0:
                        Bm /= kbar
                    VA = b2 * VA + (1.0 - b2) * Ar
                    VB *= b2
                    VB += (1.0 - b2) * Bm
                    Bd = VB * corr
                    if dfl > 0:
                        di = np.diag_indices(d)
                        fl = dfl * tab.diagonal().ravel() / max(float(tab.kappa().mean()), 1e-300)
                        Bd[di] = np.maximum(Bd[di], fl)
                    op.kron(VA * corr, Bd)
            nxt = t + gap if t else first
            gap = ngap
        # ---- the batch and g_t (reduced coordinates)
        Xr = Wr
        if Sp is not None:                                          # gate: the look-ahead point W_t - beta1 S_{t-1}
            Xr = Wr - b1 * Sp
            X = np.dot(qc, Xr)
        if in_burn:
            idx = next(burn_stream)
            cur = prob.residuals(W, idx)
            g = prob.backproject((cur @ Q) if not two else cur[:, :1] * tab.q2, idx)
            g /= len(idx)
            Gb = None
        else:
            idx = next(stream)
            if pos >= n:
                pos = 0
                if b_imp:
                    vis[:] = False
            npart = len(idx)
            if b_imp:
                if t >= seg_end:
                    k = (t - burn) % law_every
                    if k == 0:
                        plaw, Claw = law.get(share)
                    seg0, seg_end = t, min(nxt, t + law_every - k)
                    draws = law.sample(Claw, rng.random((seg_end - t, b_imp)))
                ntot = npart + b_imp
                rows, cnt = merge(idx, draws[t - seg0])
                q = (b_imp / ntot) * plaw.take(rows)
                q += ((npart / ntot) / (n - pos)) * (~vis.take(rows))
                coef = (1.0 / n) / q if cnt is None else (cnt / n) / q
                vis[idx] = True
                pos += npart
                Dm = tab.swap(rows, prob.residuals(X, rows))
                both = prob.backproject(np.concatenate((Dm * (coef / ntot)[:, None], Dm), axis=1), rows)
                g, Gb = both[:K1], both[K1:]
                g = g + Gr
            else:
                Gb = prob.backproject(tab.swap(idx, prob.residuals(X, idx)), idx)
                g = Gb * ((n - pos) / n / npart)
                g += Gr
                pos += npart
        g += lam * Xr
        if Gb is not None:
            Gr += Gb / n
        # ---- first moment, step
        t1 = t + 1
        if Sp is not None and float(np.vdot(g, Sp)) < 0.0:          # gate: the last step went uphill
            m[...] = 0.0
            unbias = False
            restarts += 1
        m *= b1
        bprod *= b1
        g *= 1.0 - b1
        m += g
        N = op(m)
        eta = lr1 if in_burn else lr
        if unbias:
            eta /= 1.0 - bprod
        nn = float(np.vdot(N, N))
        if not eta * eta * nn * sig_inf <= 0.999 * rho * rho:       # the cheap bound does not settle the test
            ln = eta * math.sqrt(max(float(np.vdot(N @ Sigma, N)), 0.0))
            if ln > rho:
                eta *= rho / ln
                clipped += 1
        N *= eta
        Wr -= N
        np.dot(qc, Wr, out=W)
        if gate and not in_burn:
            Sp = N
        t = t1
        if not in_burn and (t - burn) % remean == 0:
            Gr[...] = prob.full_backproject(tab.reduced()) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "shape": "full" if full else "kron", "feeds": kfeed, "clipped": clipped, "b_imp": b_imp,
                 "exponent": p, "burn": burn, "restarts": restarts})
    return W


def run_big(prob, cfg, seed, rec, opts):
    """The method fa_big: ms_adam_one_v2 rewritten for a large batch. Two simplifications of the matrix shape: the batch
    that gives g_t also gives S_k (one sample for the two moments, as in Adam: no separate curvature rows, no gradient
    beyond those of the batch; only the Gram matrix is charged), and ONE clock (the row law is refreshed when V is fed).
    No burn-in by default. The diagonal shape is that of run_ms. beta1 = 0.9 ** (b / 128) in both."""
    o = dict(BIG)
    o.update(opts)
    o.update({k[1:]: v for k, v in cfg.items() if k.startswith("_")})
    n, d, b = prob.n, prob.d, prob.b
    if prob.sparse or d > float(o["dmax_mult"]) * float(o["shape_b"]):
        burn = int(min(int(o["burn"]), n // (int(o["burn_div"]) * b)))
        return _ms_diag(prob, float(cfg["lr"]), seed, rec, o, burn)
    return _big_matrix(prob, float(cfg["lr"]), seed, rec, o)


def _big_matrix(prob, lr, seed, rec, o):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    K1, two = K - 1, K == 2
    b1, b2 = _beta1(o, b), float(o["beta2"])
    full = K1 * d <= int(o["full_max"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2, cols = prob.feature_stats()
    psi = _psi(rows2)
    p = 1.0 - 0.5 * psi
    b_imp = int(round(b * float(o["imp_share"]) * psi))
    stream = core.batches(prob, seed, b - b_imp, "rr")
    period = max(1, round(n / b))
    remean = period * core.REMEAN_PASSES
    dfl = float(o["diag_floor"])
    tab = Table(prob, "Q" if full else "kappa", True)
    tab.start_diag(cols ** 2)
    Q, qc = tab.Q, (tab.Q[:, 0:1] if two else tab.Q)
    law = Law(tab, rows2, float(o["law_lip"]))
    share = 1.0 - float(o["law_floor"])
    plaw, Claw = law.get(share) if b_imp else (None, None)
    Wr, Gr, m, W = np.zeros((K1, d)), np.zeros((K1, d)), np.zeros((K1, d)), np.zeros((K, d))
    D = K1 * d if full else d
    V = np.zeros((D, D)) if full else None
    VA, VB = np.zeros((K1, K1)), np.zeros((d, d)) if not full else None
    op = Operator(K1, d, p, lam)
    vis = np.zeros(n, dtype=bool)
    merge = Merge(n, b > 256)
    rec.note_memory(tab.floats() + 4 * K * d + 2 * D * D + d * d + 3 * n)
    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
    gap, nxt = min(int(o["feed_first"]), cap), 0
    rho, sig_inf, Sigma = float(o["clip"]), 0.0, None
    t = pos = kfeed = clipped = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        if pos >= n:
            pos = 0
            vis[:] = False
        npart = len(idx)
        ntot = npart + b_imp
        if b_imp:
            rows, cnt = merge(idx, law.sample(Claw, rng.random(b_imp)))
            pl = plaw.take(rows)
            pl *= b_imp / ntot
            q = pl + ((npart / ntot) / (n - pos)) * (~vis.take(rows))
            one = 1.0 if cnt is None else cnt
            coef = one / (n * ntot) / q
            vis[idx] = True
        else:
            rows, coef, one, pl = np.sort(idx), (n - pos) / n / npart, 1.0, 0.0
        pos += npart
        cur = prob.residuals(W, rows)
        Dm = tab.swap(rows, cur)
        if b_imp:
            both = prob.backproject(np.concatenate((Dm * coef[:, None], Dm), axis=1), rows)
            g, dl = both[:K1] + Gr, both[K1:]
        else:
            dl = prob.backproject(Dm, rows)
            g = dl * coef + Gr
        g += lam * Wr
        Gr += dl / n
        if t >= nxt and (2 * npart >= b - b_imp or t == 0):         # ---- V fed by the batch, the law refreshed
            w = one / (ntot * n * (pl + npart / (ntot * n)))        # over a pass the permutation rows are uniform
            if np.ndim(w) == 0:
                w = np.full(len(rows), float(w))
            kfeed += 1
            if t == 0:
                Sigma = prob.weighted_gram(rows, w)
                sig_inf = float(np.abs(Sigma).sum(axis=1).max())
                if full:
                    for a in range(K1):
                        V[a * d:(a + 1) * d, a * d:(a + 1) * d] = ((1.0 - b2) / K) * Sigma
                else:
                    VA, VB = (1.0 - b2) * np.eye(K1) / K, (1.0 - b2) * Sigma
                op.block(Sigma / K)
                nxt = 1 if cap == 1 else gap
            else:
                P = prob.probabilities(cur, rows)
                corr = 1.0 / (1.0 - b2 ** kfeed) if b2 > 0 else 1.0
                if full:
                    S = pair_terms(prob, rows, P, w, int(o["pairs"]), rng, Q, False)
                    V *= b2
                    S *= 1.0 - b2
                    V += S
                    Vd = V * corr
                    di = np.diag_indices(D)
                    Vd[di] = np.maximum(Vd[di], dfl * tab.diagonal().ravel())
                    op.full(Vd, gap)
                else:
                    PQ = P @ Q
                    wk = w * np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
                    kbar = float(wk.sum())
                    VA = b2 * VA + (1.0 - b2) * ((Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ)
                    VB *= b2
                    VB += ((1.0 - b2) / max(kbar, 1e-300)) * prob.weighted_gram(rows, wk)
                    Bd = VB * corr
                    di = np.diag_indices(d)
                    Bd[di] = np.maximum(Bd[di], dfl * tab.diagonal().ravel() / max(float(tab.kappa().mean()), 1e-300))
                    op.kron(VA * corr, Bd)
                if b_imp:
                    plaw, Claw = law.get(share)
                gap = min(cap, max(gap + 1, int(round(gap * float(o["refresh_growth"])))))
                nxt = t + gap
        t += 1
        m *= b1
        g *= 1.0 - b1
        m += g
        N = op(m)
        eta = lr / (1.0 - b1 ** t)
        if not eta * eta * float(np.vdot(N, N)) * sig_inf <= 0.999 * rho * rho:
            ln = eta * math.sqrt(max(float(np.vdot(N @ Sigma, N)), 0.0))
            if ln > rho:
                eta *= rho / ln
                clipped += 1
        N *= eta
        Wr -= N
        np.dot(qc, Wr, out=W)
        if t % remean == 0:
            Gr[...] = prob.full_backproject(tab.reduced()) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "shape": "full" if full else "kron", "feeds": kfeed, "clipped": clipped, "b_imp": b_imp,
                 "exponent": p})
    return W


def _ms_diag(prob, lr, seed, rec, o, burn):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    two = K == 2
    b1, b2 = _beta1(o, b), float(o["beta2_diag"])
    er = float(o["eps_rel"])
    burn_stream = core.batches(prob, seed, b, "iid") if burn else None
    stream = core.batches(prob, seed, b, "rr")
    if float(o["imp_share_diag"]) == 0.0 and o["order"] == "strat":
        prob.feature_stats()                                        # read by the original for psi; time kept
    remean = max(1, round(n / b)) * core.REMEAN_PASSES
    k = 1 if two else K                                             # rows of the arrays kept
    R = np.zeros((n, k))
    G, m, v, Tq, w = (np.zeros((k, d)) for _ in range(5))
    fG, fm, fv, fT, fw = (x.ravel() for x in (G, m, v, Tq, w))      # flat views
    s = np.zeros((k, d))
    fs = s.ravel()
    WT = np.zeros((d, K))                                           # the iterate, features first (its transpose is W):
    W = WT.T                                                        # the forward product then reads it without a copy
    rec.note_memory(R.size + 7 * k * d + K * d + n)
    lr1 = min(float(o["burn_lr"]), float(o["burn_mult"]) * lr)
    t = pos = seen = 0

    def bp(M, idx, sq=False):
        return np.ascontiguousarray(prob.backproject(M, idx, squared=sq)).ravel()

    while not rec.stop and rec.room(b):
        in_burn = t < burn
        t1 = t + 1
        dscal(b1, fm)
        if in_burn:
            idx = next(burn_stream)
            nb = len(idx)
            cur = prob.residuals(W, idx)[:, :k]
            daxpy(bp(cur, idx), fm, a=(1 - b1) / nb)
            s2, c2 = bp(cur * cur, idx, True), 1.0 / nb
        else:
            idx = next(stream)
            nb = len(idx)
            if pos >= n:
                pos = 0
            cur = prob.residuals(W, idx)[:, :k]
            old = R[idx]
            dl = bp(cur - old, idx)
            daxpy(dl, fm, a=(1 - b1) * (n - pos) / n / nb)
            daxpy(fG, fm, a=1 - b1)
            daxpy(dl, fG, a=1.0 / n)
            daxpy(bp(cur * cur - old * old, idx, True), fT, a=1.0 / n)
            R[idx] = cur
            pos += nb
            seen = min(n, seen + nb)
            s2, c2 = np.maximum(fT, 0.0, out=fs), n / seen
        daxpy(fw, fm, a=(1 - b1) * lam)
        dscal(b2, fv)
        daxpy(s2, fv, a=(1 - b2) * c2)
        # S = eta m_hat / (sqrt(v_hat) + eps_rel sqrt(mean of the positive entries of v_hat)): the bias correction of v
        # is a common factor of the denominator
        npos = np.count_nonzero(fv)
        e = er * math.sqrt(float(fv.sum()) / npos) if npos else 0.0
        eta = (lr1 if in_burn else lr) * math.sqrt(1 - b2 ** t1) / (1 - b1 ** t1)
        np.sqrt(fv, out=fs)
        fs += e
        if e > 0:
            np.divide(fm, fs, out=fs)
        else:
            fs[:] = np.where(fs > 0, fm / np.where(fs > 0, fs, 1.0), 0.0)
        if two:
            daxpy(fs, fw, a=-eta)
            WT[:, 0] = fw
            np.negative(fw, out=WT[:, 1])
        else:
            core.gauge(s)
            daxpy(fs, fw, a=-eta)
            W[...] = w
        t = t1
        if not in_burn and (t - burn) % remean == 0:
            G[...] = prob.full_backproject(R) / n
            Tq[...] = np.asarray(prob.full_backproject(R * R, squared=True)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "shape": "diag", "burn": burn})
    return W


# ------------------------------------------------------------------------------------------ msi_half_v2
def run_msi(prob, cfg, seed, rec, opts):
    o = dict(BIG)
    o.update(opts)
    o.update({k[1:]: v for k, v in cfg.items() if k.startswith("_")})
    want = {"estimator": "visit", "second": "curv", "shape": "auto", "bias": True, "eps": 0.0, "schedule": "const",
            "gauge": True, "clip": None, "imp": "psi", "expo": 0.5}
    for k, v in want.items():
        if o[k] != v:
            raise KeyError(f"_fa_core.run_msi: option {k} = {o[k]!r} is not implemented (only {v!r})")
    n, K, d, lam, b, lr = prob.n, prob.K, prob.d, prob.lam, prob.b, float(cfg["lr"])
    K1, two = K - 1, K == 2
    dmax = int(o["full_max"])
    shape = "diag" if prob.sparse or d > dmax else ("full" if K1 * d <= dmax else "blocks")
    full, mat = shape == "full", shape != "diag"
    b1, b2 = _beta1(o, b), float(o["beta2"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    period = max(1, round(n / b))
    remean = period * core.REMEAN_PASSES
    rows2, cols = prob.feature_stats()
    b_imp = int(round(0.5 * _psi(rows2) * b))
    stream = core.batches(prob, seed, b - b_imp, "rr")
    tab = Table(prob, "Q" if full else "class", True)
    tab.start_diag(cols ** 2)
    Q = tab.Q
    law = Law(tab, rows2, float(o["law_lip"]))
    Wr, Gr, m = np.zeros((K1, d)), np.zeros((K1, d)), np.zeros((K1, d))
    fW, fG, fm = Wr.ravel(), Gr.ravel(), m.ravel()
    WT = np.zeros((d, K))
    W = WT.T
    fl = float(o["floor"])
    if mat:
        D = K1 * d if full else d
        V = np.zeros((D, D)) if full else np.zeros((K, d, d))
        op = Operator(K1, d, 0.5, lam)
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * D))))
        npairs = K * K1 // 2
        pe = min(int(o["pairs"]), npairs) if int(o["pairs"]) > 0 else npairs
        cap = max(1, int(round(max(float(o["cap"]), float(o["cost_mult"]) * pe * s_rows / n) * period)))
        first = max(1, int(o["first"]))
        if o["first_cap"]:
            first = min(first, cap)
        nxt, gap = 0, first
        mem = 2 * V.size + d * d
    else:
        nxt = 1 << 60
        k = 1 if two else K
        v = np.zeros((k, d))
        fv = v.ravel()
        den = np.zeros((k, d))
        fd = den.ravel()
        mem = 2 * v.size
        # the diagonal is read at every update here: no lazy statistic
        tab.need_diag, tab.need_kap = False, b_imp > 0
        Dg = tab.Dg
        fD = Dg.ravel() if Dg.flags.c_contiguous else None
    rec.note_memory(mem + tab.floats() + 4 * K * d + n)
    law_every = max(1, round(n / (20 * b)))
    t = pos = kfeed = seg_end = 0
    Cimp = draws = None
    while not rec.stop and rec.room(b):
        if mat and t >= nxt:
            ql, C = law.get(0.5)
            s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
            rows, cnt = np.unique(law.sample(C, rng.random(s_now)), return_counts=True)
            wts = cnt / (s_now * n * ql[rows])
            if t == 0:
                Sigma = prob.weighted_gram(rows, wts)
                kfeed = 1
                if full:
                    for a in range(K1):
                        V[a * d:(a + 1) * d, a * d:(a + 1) * d] = ((1.0 - b2) / K) * Sigma
                    op.block(Sigma / K)
                else:
                    c0 = K1 / float(K * K)
                    V += (1.0 - b2) * c0 * Sigma
                    op.block(Sigma * c0)                            # equal blocks: they commute with the gauge
            elif rec.room(len(rows) + b):
                cur = prob.residuals(W, rows)
                P = prob.probabilities(cur, rows)
                Gr += prob.backproject(tab.swap(rows, cur), rows) / n
                S = pair_terms(prob, rows, P, wts, int(o["pairs"]), rng, Q, not full)
                V *= b2
                S *= 1.0 - b2
                V += S
                kfeed += 1
                Vd = V * (1.0 / (1.0 - b2 ** kfeed))
                Dg = tab.diagonal()
                if full:
                    di = np.diag_indices(D)
                    Vd[di] = np.maximum(Vd[di], fl * Dg.ravel())
                    op.full(Vd, gap)
                else:
                    di = np.diag_indices(d)
                    for k in range(K):
                        Vd[k][di] = np.maximum(Vd[k][di], fl * Dg[k if len(Dg) > 1 else 0])
                    op.classes(Vd, gap)
            nxt = t + gap if t else first
            if t:
                gap = min(cap, max(gap + 1, int(round(gap * float(o["growth"])))))
        idx = next(stream)
        nb = len(idx)
        if pos >= n:
            pos = 0
        u = (n - pos) / n / nb
        old_c = None
        if b_imp:
            if t >= seg_end:
                k = t % law_every
                if k == 0:
                    Cimp = law.get(float(o["imp_law"]))[1]
                seg0, seg_end = t, min(nxt, t + law_every - k)
                draws = law.sample(Cimp, rng.random((seg_end - t, b_imp)))
            ri = _uniq(draws[t - seg0])[0]
            rows = np.concatenate((ri, idx))
            cur = prob.residuals(W, rows)
            ni = len(ri)
            if not mat:
                D1, c1 = _swap_diag(tab, ri, cur[:ni])
                D2, c2 = _swap_diag(tab, idx, cur[ni:])
                old_c = np.concatenate((c1, c2))
            else:
                D1, D2 = tab.swap(ri, cur[:ni]), tab.swap(idx, cur[ni:])
            both = np.concatenate((np.concatenate((D1 / n, D2 * u)), np.concatenate((D1, D2))), axis=1)
            both = np.ascontiguousarray(prob.backproject(both, rows))
            g, dl = both[:K1], both[K1:]
        else:
            rows = idx
            cur = prob.residuals(W, idx)
            if mat:
                D2 = tab.swap(idx, cur)
            else:
                D2, old_c = _swap_diag(tab, idx, cur)
            dl = np.ascontiguousarray(prob.backproject(D2, idx))
            g = None
        t1 = t + 1
        dscal(b1, fm)
        daxpy(fG, fm, a=1 - b1)
        daxpy(fW, fm, a=(1 - b1) * lam)
        if g is None:
            daxpy(dl.ravel(), fm, a=(1 - b1) * u)
        else:
            daxpy(g.ravel(), fm, a=1 - b1)
        daxpy(dl.ravel(), fG, a=1.0 / n)
        pos += nb
        eta = lr / (1.0 - b1 ** t1)
        if mat:
            if full or op.kind == "right":
                N = op(m)
            else:
                N = Q.T @ op(Q @ m)
            daxpy(N.ravel(), fW, a=-eta)
        else:
            dg = prob.backproject(old_c, rows, squared=True)
            if fD is not None:
                daxpy(np.ascontiguousarray(dg).ravel(), fD, a=1.0 / n)
            else:
                Dg += dg / n
            dscal(b2, fv)
            daxpy(Dg.ravel(), fv, a=1 - b2)
            np.multiply(fv, 1.0 / (1.0 - b2 ** t1), out=fd)
            fd += lam
            np.sqrt(fd, out=fd)
            if two:
                np.divide(fm, fd, out=fd)
                daxpy(fd, fW, a=-eta)
            else:
                np.divide(Q @ m, den, out=den)
                Wr -= eta * (Q.T @ den)                             # Q^T of the projected step
        if two:
            np.multiply(fW, float(Q[0, 0]), out=WT[:, 0])
            np.multiply(fW, float(Q[1, 0]), out=WT[:, 1])
        else:
            np.dot(Wr.T, Q.T, out=WT)
        t = t1
        if t % remean == 0:
            Gr[...] = prob.full_backproject(tab.reduced()) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "shape": shape, "feeds": kfeed, "b_imp": b_imp})
    return W


def _swap_diag(tab, rows, cur):
    """Table.swap for the diagonal shape of run_msi; also returns the change of the statistic p (1 - p)."""
    D = tab.swap(rows, cur)
    if tab.two:
        a = np.abs(cur[:, 0])
        cn = (a * (1.0 - a))[:, None]
    else:
        P = tab.prob.probabilities(cur, rows)
        cn = P * (1.0 - P)
    dc = cn - tab.C[rows]
    tab.C[rows] = cn
    return D, dc
