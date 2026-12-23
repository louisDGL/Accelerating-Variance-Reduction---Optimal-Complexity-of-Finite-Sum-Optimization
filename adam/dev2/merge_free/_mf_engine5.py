"""Fifth engine of the lineage merge_free: the fourth one with ONE addition to the matrix branch, the
DETERMINISTIC FINISH (option polish_after, off by default; see the comment in run_curv).
Fourth engine of the lineage merge_free: the third one (_mf_engine3.py, submission 1223-225911) with ONE
addition to the matrix branch, the LIVE FLOOR (option live_floor, off by default; MatrixMoment.live_scale).
Third engine of the lineage merge_free (second round of the Adam study; not a method file: no SPEC). Development
code (protocol, Amendments 4 to 6): nothing here is a published algorithm as a whole.

ONE METHOD, ONE RULE FOR THE SHAPE OF THE SECOND MOMENT. The three recurrences of Adam (Kingma and Ba,
arXiv:1412.6980, Algorithm 1) are kept in every configuration:

    m_t = beta1 m_{t-1} + (1 - beta1) g_t          g_t: table estimator of SAGA type on a table that starts EMPTY,
                                                   batches from a fresh permutation per pass, the table correction
                                                   weighted by the share of the rows not yet visited in the pass
    V   = beta2 V + (1 - beta2) S                  S: a second moment of the PER-SAMPLE gradients (not g_t o g_t)
    W_{t+1} = W_t - eta_t P(V) m_hat_t             P(V) = (V_hat + damping)^(-p)

and the SHAPE of V is the largest one whose factorized matrix has a dimension of at most dim_max (512):

    shape_rule(prob):   "full"  if the data are dense and (K-1) d <= dim_max    V: (K-1) d square, gauge subspace
                        "kron"  else if the data are dense and d <= dim_max      V = A (x) B, B: d x d
                        "diag"  otherwise (d > dim_max, or sparse data)          V: K x d, entrywise

Matrix shapes ("full", "kron"): the code of the engine _cc_curv.py of the lineage cheapcurv (submission 1223-224730
of the queue), copied unchanged; it is the engine _curv.py of the lineage design_adam_curv (submission 1223-222842)
with one addition of cheapcurv, the EDGE FORM of the curvature (switch pairs): diag(p) - p p^T = sum over the pairs
of classes a < c of p_a p_c (e_a - e_c)(e_a - e_c)^T, of which every curvature row keeps at most `pairs` terms in
expectation by thresholded sampling (unbiased, positive weights), the Gram matrix of a pair being computed on the
rows that kept it: at most pairs * rows / n matrix passes per refresh of the full shape instead of K (K-1)/2 * rows /
n. S is the model-label second moment of the per-sample gradient (Fisher matrix = Hessian of the loss for softmax
regression) on sampled rows, fed on a geometric clock; exponent p = 1 - psi/2; a clipped step; batches with an
importance part. Every switch: DEFAULTS and the functions below, and the notes paper/adam/notes/v2_design_adam_curv.md
(Section 5) and paper/adam/notes/v2_cheapcurv.md.

Diagonal shape: the code of the engine _tas.py of the lineage design_adam_sparse (submission 1223-222844 of the
queue), copied unchanged: S is the per-sample second moment of the gradients stored in the table (entrywise),
fed at every update with beta2 = 0.99; exponent 1/2; Adam's eps set relative to the root mean second moment.
Every switch: paper/adam/notes/v2_design_adam_sparse.md, Section 3, and the comments below.

Plain minibatch Adam (adam/bench/methods/adam.py) is: run_tas with the options PLAIN (diagonal branch), and also
run_curv with the options ADAM (matrix branch file, shape "diag"). Both are checked numerically against adam.py
by work/check_adam.py of the private copy of merge_free (copied to adam/dev2/merge_free/scripts/).

Dispatcher: run_mf(prob, cfg, seed, rec, opts) at the end of the file. opts = {"dim_max", "matrix": options of
run_curv, "diag": options of run_tas}. cfg keys: "lr" (tuned); "_mf_shape" forces a shape (ablations only); any
other key starting with "_" overrides a switch of the branch that runs (ablations only).

Random streams: as in the two engines (core.batches for the batches; SeedSequence(seed).spawn(2)[1] for the
importance draws, the curvature rows and the sampled pairs of the matrix shapes). Deterministic given the seed.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


# ==============================================================================================================
# MATRIX BRANCH: the engine _cc_curv.py of the lineage cheapcurv, unchanged from its DEFAULTS on
# ==============================================================================================================
DEFAULTS = {
    "estimator": "lazy", "order": "rr", "second": "curv", "shape": "auto", "exponent": 1.0,
    "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0,
    "rows": 1024, "rows_mult": 8.0, "refresh_first": 8, "refresh_growth": 2.0, "refresh_cap": 4.0,
    "full_max": 1024,
    "schedule": "const",
    "clip": None, "clip_q": 1.0, "gauge": True,
    "rrw": True, "clip_norm": "sigma", "curv_rows": "fresh", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
    "law_floor": 0.1, "diag_floor": 0.5, "damp_kind": "sigma", "rows0_mult": 4.0, "law_lip": 1.0,
    "imp_share": 0.5, "burn_mult": 3.0, "damp_rel": False,
    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
    "pairs": 0, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
    "live_floor": False, "clip_rel": 0.0, "clip_rel_beta": 0.99,
    "polish_after": 0.0, "polish_rows": 0.25, "polish_c1": 1e-4,
}
ADAM = {"estimator": "minibatch", "order": "iid", "second": "grad2", "shape": "diag", "exponent": 0.5,
        "beta1": 0.9, "beta2": 0.999, "bias": True, "eps": 1e-8, "schedule": "inv", "clip": None, "gauge": False}
LAST = {}                         # diagnostics of the last run of this process
DEBUG = int(os.environ.get("CURV_DEBUG", "0"))   # print a line every DEBUG updates (diagnosis only)


def options(fixed, cfg):
    """DEFAULTS, overridden by the method's fixed options, overridden by the cfg keys starting with "_"."""
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_mf_engine5 (matrix): unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_curv: unknown override {k!r}")
            o[k[1:]] = v
    if o["estimator"] not in ("minibatch", "saga", "lazy") or o["order"] not in ("iid", "rr", "strat"):
        raise KeyError("_curv: estimator or order not known")
    if o["second"] not in ("grad2", "curv") or o["shape"] not in ("diag", "full", "kron", "auto", "blocks"):
        raise KeyError("_curv: second or shape not known")
    if o["second"] == "grad2" and o["shape"] != "diag":
        raise KeyError("_curv: second 'grad2' is the diagonal second moment of Adam (shape 'diag')")
    if o["estimator"] == "lazy" and o["order"] == "iid":
        raise KeyError("_curv: estimator 'lazy' needs a permutation ('rr' or 'strat'): it completes the table")
    if o["order"] == "strat" and o["estimator"] == "minibatch":
        raise KeyError("_curv: order 'strat' reads its law from the table")
    if o["schedule"] not in ("const", "geom", "inv"):
        raise KeyError("_curv: schedule not known")
    if o["big_shape"] not in ("kron", "blocks") or o["rows_dim"] not in ("matrix", "feature", "rank"):
        raise KeyError("_mf_engine5 (matrix): big_shape or rows_dim not known")
    if float(o["lazy_tol"]) > 0 and o["estimator"] == "minibatch":
        raise KeyError("_mf_engine5 (matrix): lazy_tol reads the table")
    return o


# ---------------------------------------------------------------------------------------------------------------
# The curvature module (usable on its own). One sampled term of the second moment,
#     S = sum_i w_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T        (softmax regression: Fisher matrix = Hessian),
# from rows idx, their probabilities P (len(idx) x K, rows of the simplex) and weights w (they sum to one, exactly
# or in expectation). The only access to the data is prob.weighted_gram (len(rows)/n matrix passes per call).
# ---------------------------------------------------------------------------------------------------------------
def edge_terms(P, w, pairs, rng):
    """The edge form of the class factor. Identity (proved): for p in the simplex,
        diag(p) - p p^T = sum_{a < c} p_a p_c (e_a - e_c)(e_a - e_c)^T,
    since the right side has the entry -p_a p_c off the diagonal and sum_{c != a} p_a p_c = p_a (1 - p_a) on it.
    Returns (ia, ic, keep, Wt): the L = K (K-1)/2 pairs (ia[l], ic[l]), the boolean array keep (len(P) x L) of the
    (row, pair) items kept and their weights Wt (to be read where keep is True). pairs <= 0 or pairs >= L: every
    item of positive weight, exact weights w_i p_ia p_ic. Otherwise thresholded sampling with at most `pairs` items
    per row in expectation: item kept with probability min(1, u/theta_i), theta_i = (row sum of u)/pairs, weight
    max(u, theta_i): unbiased (E[weight * kept] = u) and every weight is positive."""
    K = P.shape[1]
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * np.asarray(w)[:, None]
    if pairs <= 0 or pairs >= len(ia):
        return ia, ic, U > 0, U
    theta = U.sum(axis=1) / float(pairs)
    draw = rng.random(U.shape)
    keep = (draw * theta[:, None] < U)                 # probability min(1, u/theta); never for u = 0
    return ia, ic, keep, np.maximum(U, theta[:, None])


def curvature_term(prob, idx, P, w, shape="full", pairs=0, rng=None, Q=None):
    """One sampled term S (see above) and the number of (row, Gram) items charged.
    shape "full":   ((K-1) d square) in the orthonormal gauge basis Q = core.gauge_basis(K); entry [(a, j), (c, l)].
    shape "blocks": (K, d, d), block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T (class-diagonal blocks, class basis).
    shape "kron":   the pair (A, B) of `_curv.py`: A = sum_i w_i Q^T (diag(p_i) - p_i p_i^T) Q, B = sum_i w_i
                    kappa_i x_i x_i^T / sum_i w_i kappa_i (one Gram matrix).
    pairs = 0: all the pairs on all the rows (K (K-1)/2 Gram matrices for "full", K for "blocks"). pairs = m > 0:
    the edge form of `edge_terms`, at most m items per row in expectation (rng: a numpy Generator)."""
    idx, w = np.asarray(idx), np.asarray(w, dtype=float)
    K, d = P.shape[1], prob.d
    K1 = K - 1
    if Q is None:
        Q = core.gauge_basis(K)
    items = 0
    if shape == "kron":
        PQ = P @ Q
        Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
        wk = w * np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
        kbar = float(wk.sum())
        Bm = prob.weighted_gram(idx, wk)
        if kbar > 0:
            Bm /= kbar
        return (Ar, Bm), len(idx)
    if pairs <= 0 and shape == "full":                 # the form of `_curv.py`: K (K-1)/2 Gram matrices in the basis Q
        PQ = P @ Q
        S = np.empty((K1, d, K1, d))
        for a in range(K1):
            for c in range(a, K1):
                wa = w * ((P * (Q[:, a] * Q[:, c])).sum(axis=1) - PQ[:, a] * PQ[:, c])
                Bm = prob.weighted_gram(idx, wa)
                items += len(idx)
                S[a, :, c, :] = Bm
                if c != a:
                    S[c, :, a, :] = Bm
        return S.reshape(K1 * d, K1 * d), items
    if pairs <= 0 and shape == "blocks":               # K Gram matrices
        S = np.empty((K, d, d))
        for k in range(K):
            S[k] = prob.weighted_gram(idx, w * P[:, k] * (1.0 - P[:, k]))
            items += len(idx)
        return S, items
    ia, ic, keep, Wt = edge_terms(P, w, pairs, rng)
    T = np.zeros((K1, K1, d, d)) if shape == "full" else np.zeros((K, d, d))
    for l in range(len(ia)):
        sel = np.flatnonzero(keep[:, l])
        if not len(sel):
            continue
        G = prob.weighted_gram(idx[sel], Wt[sel, l])   # len(sel)/n matrix passes, charged
        items += len(sel)
        if shape == "full":
            q = Q[ia[l]] - Q[ic[l]]                    # Q^T (e_a - e_c)
            T += np.multiply.outer(np.outer(q, q), G)
        else:
            T[ia[l]] += G
            T[ic[l]] += G
    if shape == "full":
        return np.ascontiguousarray(T.transpose(0, 2, 1, 3)).reshape(K1 * d, K1 * d), items
    return T, items


class MatrixMoment:
    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B); or shape "blocks":
    K matrices d x d in the class basis."""

    def __init__(self, prob, shape, beta2, bias, exponent, damp, damp_kind="sigma", pairs=0, rng=None, blk_mult=2.0):
        self.pairs, self.rng, self.blk_mult, self.items = int(pairs), rng, float(blk_mult), 0
        self.prob, self.shape, self.beta2, self.bias = prob, shape, float(beta2), bool(bias)
        self.p, self.damp, self.damp_kind = float(exponent), float(damp), damp_kind
        self.V0 = None                                 # the term of update 0 (curvature at W_0)
        self.K1, self.d = prob.K - 1, prob.d
        self.Q = core.gauge_basis(prob.K)
        self.k = 0
        if shape == "full":
            D = self.K1 * self.d
            self.V = np.zeros((D, D))
            self.op = None
        elif shape == "blocks":
            self.Vb = np.zeros((prob.K, self.d, self.d))
            self.ops = None
        else:
            self.A, self.B = np.zeros((self.K1, self.K1)), np.zeros((self.d, self.d))
        self.delta = None
        self.Sigma = None                              # X_s^T X_s / s of the curvature rows of update 0
        self.floor = None                              # lower bound of the diagonal of V_hat (set by the caller)
        self.scale = 1.0                               # factor of the damping (set by the caller)

    def sigma_norm(self, N):
        """sqrt(trace(N Sigma N^T)): root mean square over the rows of the change of the logits |N x_i|."""
        return math.sqrt(max(float(np.vdot(N @ self.Sigma, N)), 0.0))

    def floats(self):
        if self.shape == "full":
            return 2 * self.V.size + self.d * self.d
        if self.shape == "blocks":
            return 2 * self.Vb.size + self.d * self.d
        return 2 * (self.A.size + self.B.size) + self.d * self.d

    def _average(self, S, Ar=None, Bm=None):
        b2 = self.beta2
        if self.shape == "full":
            self.V *= b2
            self.V += (1.0 - b2) * S
        elif self.shape == "blocks":
            self.Vb *= b2
            self.Vb += (1.0 - b2) * S
        else:
            self.A *= b2
            self.A += (1.0 - b2) * Ar
            self.B *= b2
            self.B += (1.0 - b2) * Bm
        self.k += 1
        self._factor()

    def feed_start(self, idx, w):
        """The term of update 0: at W_0 = 0 every p_i is 1/K, so Q^T (diag(p) - p p^T) Q = I/K and the term is
        (I/K) (x) Sigma_s, Sigma_s = sum_i w_i x_i x_i^T (an estimate of X^T X / n): one Gram matrix (len(idx)/n
        matrix passes, charged)."""
        K1, d, K = self.K1, self.d, self.prob.K
        self.Sigma = self.prob.weighted_gram(idx, w)
        if self.shape == "full":
            S = np.zeros((K1, d, K1, d))
            for a in range(K1):
                S[a, :, a, :] = self.Sigma / K
            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        elif self.shape == "blocks":                   # p_k (1 - p_k) = (1/K)(1 - 1/K) for every class
            S = np.tile(self.Sigma * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1, 1))
            self.V0 = S.copy()
            self._average(S)
        else:
            self._average(None, np.eye(K1) / K, self.Sigma.copy())

    def feed(self, idx, P, w):
        """One term S of the recurrence from the rows idx with probabilities P (rows of the simplex) and weights w
        (they sum to one, exactly or in expectation), then the factorization used by the step."""
        prob, Q, K1, d = self.prob, self.Q, self.K1, self.d
        if self.shape == "blocks" or (self.shape == "full" and self.pairs > 0):
            S, it = curvature_term(prob, idx, P, w, self.shape, self.pairs, self.rng, Q)
            self.items += it
            self._average(S)
            return
        PQ = P @ Q
        if self.shape == "full":
            self.items += len(idx) * (K1 * (K1 + 1) // 2)
            S = np.empty((K1, d, K1, d))
            for a in range(K1):
                for c in range(a, K1):
                    wa = w * ((P * (Q[:, a] * Q[:, c])).sum(axis=1) - PQ[:, a] * PQ[:, c])
                    Bm = prob.weighted_gram(idx, wa)                   # len(idx)/n matrix passes, charged
                    S[a, :, c, :] = Bm
                    if c != a:
                        S[c, :, a, :] = Bm
            self._average(S.reshape(K1 * d, K1 * d))
        else:
            self.items += len(idx)
            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
            kap = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
            wk = w * kap
            kbar = float(wk.sum())
            Bm = prob.weighted_gram(idx, wk)                           # one Gram matrix, charged
            if kbar > 0:
                Bm /= kbar
            self._average(None, Ar, Bm)

    def _factor(self):
        """Factorization of V_hat + damp * Diag(V_hat) + lam I (Marquardt's damping: relative to the diagonal, so
        that it is invariant to the scale of each coordinate; lam is the exact curvature of the ridge term)."""
        corr = 1.0 / (1.0 - self.beta2 ** self.k) if (self.bias and self.beta2 > 0) else 1.0
        self.delta = self.prob.lam
        if self.shape == "full":
            Vd = self.V * corr
            di = np.diag_indices_from(Vd)
            if self.floor is not None:                 # blind coordinates of the sample: the table's diagonal
                Vd[di] = np.maximum(Vd[di], self.floor.ravel())
            if self.damp > 0:
                if self.damp_kind == "sigma":          # damp * (curvature at W_0) = (damp/K) mean_i |S x_i|^2
                    Vd += (self.damp * self.scale) * self.V0
                else:
                    Vd[di] *= 1.0 + self.damp
            self.vref = Vd[di].copy()                  # diagonal used by this factorization (live floor)
            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
            self.E1, self.h1 = E, h                    # for the exponent-one step of the deterministic finish
        elif self.shape == "blocks":
            self.ops = np.empty_like(self.Vb)
            for k in range(self.prob.K):
                Vd = self.Vb[k] * (corr * self.blk_mult)
                di = np.diag_indices_from(Vd)
                if self.floor is not None:
                    Vd[di] = np.maximum(Vd[di], self.floor[k])
                if self.damp > 0:
                    if self.damp_kind == "sigma":
                        Vd += (self.damp * self.scale * self.blk_mult) * self.V0[k]
                    else:
                        Vd[di] *= 1.0 + self.damp
                h, E = np.linalg.eigh(Vd)
                h = np.maximum(h, 0.0)
                self.ops[k] = (E * (h + self.delta) ** -self.p) @ E.T
        else:
            Bd = self.B * corr
            di = np.diag_indices_from(Bd)
            if self.floor is not None:
                Bd[di] = np.maximum(Bd[di], self.floor.ravel())
            a, Ea = np.linalg.eigh(self.A * corr)
            a = np.maximum(a, 0.0)
            if self.damp > 0:
                if self.damp_kind == "sigma":
                    Bd += (self.damp * self.scale / (self.prob.K * max(float(a.mean()), 1e-300))) * self.Sigma
                else:
                    Bd[di] *= 1.0 + self.damp
            self.vref = Bd[di].copy()                  # diagonal used by this factorization (live floor)
            self.amean = max(float(a.mean()), 1e-300)
            h, Eb = np.linalg.eigh(Bd)
            h = np.maximum(h, 0.0)
            self.Ea, self.Eb = Ea, Eb
            self.den = (np.outer(a, h) + self.delta) ** -self.p
            self.den1 = 1.0 / (np.outer(a, h) + self.delta)

    def apply_newton(self, M):
        """(V_hat + delta I)^(-1) M on the gauge subspace: the exponent-one (Newton-type) step of the deterministic
        finish, from the factorization in use (shapes "full" and "kron")."""
        Mr = self.Q.T @ M
        if self.shape == "full":
            Nr = (self.E1 @ ((self.E1.T @ Mr.ravel()) / (self.h1 + self.delta))).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den1) @ self.Eb.T
        return self.Q @ Nr

    def live_scale(self, live):
        """LIVE FLOOR. The factorization in use was made at the last refresh with the diagonal vref (the sampled
        diagonal raised to the floor of that moment). `live` is the floor NOW (diag_floor times the exact diagonal
        of the curvature at the table points, which follows every row written). Where it has grown above vref the
        curvature of that coordinate is larger than the factorization knows, and the step would overshoot there:
        returns c with c^2 = ((vref + delta) / (max(vref, live) + delta))^p <= 1, one number per coordinate of the
        gauge-reduced matrix ("full") or per feature ("kron"); the step is then C P C m_hat with C = diag(c), which
        stays symmetric positive. Where the floor has not grown, c = 1 and nothing changes."""
        if self.shape == "full":
            c2 = (self.vref + self.delta) / (np.maximum(self.vref, live.ravel()) + self.delta)
            return (c2 ** (0.5 * self.p)).reshape(self.K1, self.d)
        c2 = (self.amean * self.vref + self.delta) / (self.amean * np.maximum(self.vref, live.ravel()) + self.delta)
        return (c2 ** (0.5 * self.p))[None, :]

    def apply(self, M, live=None):
        """(N, nu): N = (V_hat + delta I)^(-p) M on the gauge subspace (K x d), nu^2 = <M, (V_hat + delta I)^-1 M>.
        live (matrix shapes "full" and "kron"): the present floor, see live_scale."""
        if self.shape == "blocks":
            Mg = M - M.mean(axis=0)
            N = np.einsum("kij,kj->ki", self.ops, Mg)
            N -= N.mean(axis=0)
            nu2 = float(np.vdot(Mg, N)) if self.p == 1.0 else float(np.vdot(N, N))
            return N, math.sqrt(max(nu2, 0.0))
        Mr = self.Q.T @ M
        c = self.live_scale(live) if live is not None else None
        if c is not None:
            Mr = Mr * c
        if self.shape == "full":
            Nr = (self.op @ Mr.ravel()).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den) @ self.Eb.T
        if c is not None:
            Nr = Nr * c
        nu2 = float(np.vdot(Mr, Nr)) if self.p == 1.0 else float(np.vdot(Nr, Nr))
        return self.Q @ Nr, math.sqrt(max(nu2, 0.0))


def run_curv(prob, cfg, seed, rec, opts):
    """One run with the fixed options `opts` and the tuned values of `cfg` ("lr"; "q" for the schedule "geom" or,
    otherwise, for the cooling of the clipping radius). Returns the final iterate."""
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    b1, b2, eps, bias = float(o["beta1"]), float(o["beta2"]), float(o["eps"]), bool(o["bias"])
    p = None if o["exponent"] == "psi" else float(o["exponent"])
    est, shape = o["estimator"], o["shape"]
    if shape == "auto":
        shape = "full" if (K - 1) * d <= int(o["full_max"]) else o["big_shape"]
    matrix = shape in ("full", "kron", "blocks")
    pairs, lazy_tol = int(o["pairs"]), float(o["lazy_tol"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    strat = o["order"] == "strat"
    rows2 = kap = None
    b_imp = 0
    if strat:
        # share of the batch drawn by importance: imp_share * psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (the
        # part of the second moment of the squared row norms that is due to their dispersion; 0 for rows of
        # equal norm, where importance sampling by the norms has nothing to gain)
        rows2 = prob.feature_stats()[0]                # |x_i|^2 (no gradient charge; its time is counted)
        m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
        psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        b_imp = int(round(b * float(o["imp_share"]) * psi))
        if b_imp == 0:
            strat = False                              # a plain permutation with the unvisited-fraction weight
    b_perm = b - b_imp
    stream = core.batches(prob, seed, b_perm, "rr" if o["order"] == "strat" else o["order"])
    if p is None:
        # exponent "psi": p = 1 - psi/2, from 1 (rows of equal norm: the Newton-type step) down to Adam's 1/2 (row
        # norms fully dispersed), psi = 1 - (mean |x|^2)^2 / mean |x|^4 as above
        if rows2 is None:
            rows2 = prob.feature_stats()[0]
            m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
            psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        p = 1.0 - 0.5 * psi
    lev_rank = 0
    if o["order"] == "strat" and o["law_metric"] == "sigma":
        lev_rank = int(o["law_rank"])
        if o["law_rank_rule"]:                         # fewer directions where the row norms are less dispersed
            lev_rank = int(round(lev_rank * psi))
    period = max(1, round(n / b))

    W = np.zeros((K, d))
    m = np.zeros((K, d))
    table = est in ("saga", "lazy")
    R = Gbar = None
    burn = 0
    if est == "saga":
        R = prob.full_residuals(W)                     # one pass, charged
        Gbar = prob.full_backproject(R) / n
    elif est == "lazy":
        R, Gbar = np.zeros((n, K)), np.zeros((K, d))   # the empty table: no pass
        burn = int(min(int(o["burn"]), n // (int(o["burn_div"]) * b)))
        burn_stream = core.batches(prob, seed, b, "iid") if burn else None
    mem = 2 * K * d + (n * K if table else 0)
    v = mom = None
    recent, s_rows = [], 0
    if matrix:
        mom = MatrixMoment(prob, shape, b2, bias, p, cfg.get("damp", o["damp"]), o["damp_kind"], pairs, rng,
                           o["blk_mult"])
        # rows_mult rows per dimension of the matrix that the rows estimate ((K-1) d square, or the d x d factor B)
        dim_rows = float((K - 1) * d if shape == "full" else d)
        if o["rows_dim"] == "feature":
            dim_rows = float(d)
        elif o["rows_dim"] == "rank":
            if shape == "full":
                dim_rows = (K - 1) * d / float(min(K - 1, pairs) if pairs > 0 else K - 1)
            elif shape == "blocks" and pairs > 0:
                dim_rows = d * max(1.0, K / (2.0 * pairs))
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * dim_rows))))
        if rows2 is None:
            rows2 = prob.feature_stats()[0]            # |x_i|^2 (no gradient charge; its time is counted)
        kap = np.full(n, 1.0 - 1.0 / K)                # kappa_i at the table point (W_0: p = 1/K)
        mem += 2 * n + mom.floats() + s_rows * (K + 1)
    else:
        v = np.zeros((K, d))
        mem += K * d
    # exact diagonal of the curvature at the table points, kept up to date with every row written (squared
    # back-projection of the rows already loaded: no charge), used as a floor of the diagonal of V_hat
    dfl = float(o["diag_floor"]) if (matrix and table) else 0.0
    Dg = Cd = None
    if dfl > 0:
        colms = prob.feature_stats()[1] ** 2
        Qb = core.gauge_basis(K)
        if shape == "full":                            # c_ia = [Q^T (diag(p_i) - p_i p_i^T) Q]_aa; 1/K at W_0
            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        elif shape == "blocks":                        # c_ik = p_ik (1 - p_ik); (1/K)(1 - 1/K) at W_0
            Cd = np.full((n, K), (1.0 / K) * (1.0 - 1.0 / K))
            Dg = np.tile(colms * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1))
            mem += n * K + K * d
        else:                                          # the diagonal of sum_i kappa_i x_i x_i^T / n
            Dg = colms * (1.0 - 1.0 / K)
            mem += d

    def table_diag(rows, Pr, kap_new):
        """Update of the exact diagonal for the rows being written (called before kap[rows] is overwritten)."""
        if shape == "full":
            PQ = Pr @ Qb
            cn = Pr @ (Qb * Qb) - PQ * PQ
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        elif shape == "blocks":
            cn = Pr * (1.0 - Pr)
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:
            Dg[...] += prob.backproject((kap_new - kap[rows])[:, None], rows, squared=True)[0] / n

    def set_floor():
        if o["damp_rel"]:                              # damping relative to the curvature mass left in the table
            mom.scale = float(kap.mean()) / (1.0 - 1.0 / K)
        if dfl > 0:
            if shape == "full":
                mom.floor = dfl * Dg
            elif shape == "blocks":
                mom.floor = (dfl * float(o["blk_mult"])) * Dg
            else:
                mom.floor = dfl * Dg / max(float(kap.mean()), 1e-300)

    vis = plaw = Claw = None
    if o["order"] == "strat":
        if kap is None:
            kap = np.full(n, 1.0 - 1.0 / K)
            mem += 2 * n
        vis = np.zeros(n, dtype=bool)                  # rows of the current permutation already visited
        law_every = max(1, round(n / (20 * b)))
        floor = float(o["law_floor"])
        mem += 3 * n
    kap_ref = None                                     # kappa at the last refresh made (lazy_tol > 0)
    if lazy_tol > 0 and matrix:
        mem += n
    rec.note_memory(mem)

    first, growth = max(1, int(o["refresh_first"])), float(o["refresh_growth"])
    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
    next_refresh, gap_refresh = 0, first
    clip0, clip_q = o["clip"], float(o["clip_q"])
    if "q" in cfg and o["schedule"] != "geom":
        clip_q = q                                     # the tuned q cools the clipping radius
    lr1 = min(float(o["burn_lr"]), float(o["burn_mult"]) * lr)      # step of the burn-in
    diag = {"refreshes": 0, "clipped": 0, "updates": 0, "nu_first": None, "nu_last": None, "shape": shape,
            "rows": s_rows, "burn": burn, "curv_grads": 0, "b_imp": b_imp, "exponent": p, "skipped": 0,
            "last_refresh_passes": 0.0}
    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
    crel, cbeta = float(o["clip_rel"]), float(o["clip_rel_beta"])
    len_ema, len_k = 0.0, 0                            # running mean of the lengths of the steps taken (clip_rel)
    polish_after = float(o["polish_after"])
    while not rec.stop and rec.room(b):
        in_burn = t < burn
        if (polish_after > 0 and matrix and table and shape in ("full", "kron") and not in_burn
                and prob.grads >= polish_after * n):
            break                                      # the deterministic finish below takes over
        # ---- second moment, matrix shapes: fed on a geometric schedule (before the batch of this update)
        if matrix and t >= next_refresh:
            fresh = o["curv_rows"] == "fresh" or (o["curv_rows"] == "table" and not table)
            skip = False
            if lazy_tol > 0 and kap_ref is not None and not in_burn:
                # the stored probabilities have not moved since the last refresh made: V keeps its value
                den = float((rows2 * kap_ref).sum())
                drift = float((rows2 * np.abs(kap - kap_ref)).sum()) / den if den > 0 else math.inf
                skip = drift < lazy_tol
            if skip:
                diag["skipped"] += 1
            else:
                if t == 0 or o["curv_rows"] in ("table", "fresh"):
                    # s draws from q_i = 1/(2n) + a_i/(2 sum a), a_i = kappa_i |x_i|^2 with kappa_i read from the table
                    # (a row not yet written counts at W_0, kappa = 1 - 1/K), weights 1/(s n q_i)
                    a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
                    sa = float(a.sum())
                    qlaw = np.full(n, 1.0 / n) if not sa > 0 else 0.5 / n + a * (0.5 / sa)
                    C = np.cumsum(qlaw)
                    s_now = s_rows if t else int(min(n, round(float(o["rows0_mult"]) * s_rows)))
                    draws = np.minimum(np.searchsorted(C, rng.random(s_now) * C[-1], side="right"), n - 1)
                    rows, cnt = np.unique(draws, return_counts=True)
                    wts = cnt / (s_now * n * qlaw[rows])
                    if t == 0:                             # W_0 = 0: p_i = 1/K for every row, no residual is needed
                        mom.feed_start(rows, wts)
                        if lev_rank > 0:
                            # squared norms of the rows in the metric of the curvature at W_0, x_i^T (Sigma_s + K lam)^-1
                            # x_i, estimated with lev_rank Gaussian directions (prob.project: n r/(2K) gradients, charged)
                            hs, Es = np.linalg.eigh(mom.Sigma)
                            Gs = rng.standard_normal((d, lev_rank)) / math.sqrt(lev_rank)
                            Zs = prob.project((Es * (np.maximum(hs, 0.0) + K * lam) ** -0.5) @ (Es.T @ Gs))
                            rows2 = np.einsum("ij,ij->i", Zs, Zs)
                            del Zs
                            m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
                            psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
                            b_imp = int(round(b * float(o["imp_share"]) * psi))
                            strat = b_imp > 0
                            b_perm = b - b_imp
                            stream = core.batches(prob, seed, b_perm, "rr")
                            diag["b_imp"], diag["psi_metric"] = b_imp, psi
                    elif fresh:                            # probabilities at the current iterate: len(rows) gradients
                        if rec.room(len(rows) + b):
                            curC = prob.residuals(W, rows)
                            diag["curv_grads"] += len(rows)
                            Pr = prob.probabilities(curC, rows)
                            if table and not in_burn:      # the rows computed are written in the table as well
                                Gbar += prob.backproject(curC - R[rows], rows) / n
                                R[rows] = curC
                                kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pr, Pr), 0.0)
                                if dfl > 0:
                                    table_diag(rows, Pr, kn)
                                kap[rows] = kn
                            set_floor()
                            mom.feed(rows, Pr, wts)
                    else:                                  # probabilities read from the table (stale, free)
                        Pr = prob.probabilities(R[rows], rows)
                        Pr[kap[rows] == 1.0 - 1.0 / K] = 1.0 / K          # rows not written yet: W_0
                        set_floor()
                        mom.feed(rows, Pr, wts)
                elif recent:                               # "recent": the last rows visited, as they were computed
                    rows = np.concatenate([r[0] for r in recent])[-s_rows:]
                    Pr = np.concatenate([r[1] for r in recent])[-s_rows:]
                    mom.feed(rows, Pr, np.full(len(rows), 1.0 / len(rows)))
                diag["refreshes"] += 1
                diag["last_refresh_passes"] = prob.grads / n
                if lazy_tol > 0 and table and t > 0 and not in_burn:
                    kap_ref = kap.copy()
            next_refresh = t + gap_refresh if t else first
            if t:
                gap_refresh = min(cap, max(gap_refresh + 1, int(round(gap_refresh * growth))))
        # ---- the batch and g_t
        if in_burn:
            idx = next(burn_stream)
        else:
            idx = next(stream)
            if pos >= n:
                pos = 0
                if strat:
                    vis[:] = False
        coef = None
        if strat and not in_burn:
            # half of the batch: the next rows of a permutation (a uniform sample of the rows not yet visited in
            # this pass); the other half: independent draws from p_i = (1 - floor) a_i/sum(a) + floor/n,
            # a_i = kappa_i |x_i|^2 at the table point. Each draw j is weighted by 1/(n Q_j), Q_j the density of
            # the mixture actually sampled: Q_j = (b_perm/b) 1[j unvisited]/u + (b_imp/b) p_j (balance heuristic).
            if (t - burn) % law_every == 0:
                a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
                sa = float(a.sum())
                plaw = np.full(n, 1.0 / n) if not sa > 0 else floor / n + a * ((1.0 - floor) / sa)
                Claw = np.cumsum(plaw)
            draws = np.minimum(np.searchsorted(Claw, rng.random(b_imp) * Claw[-1], side="right"), n - 1)
            npart, ntot = len(idx), len(idx) + b_imp
            rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
            Qd = (npart / ntot) * (~vis[rows_b]) / (n - pos) + (b_imp / ntot) * plaw[rows_b]
            coef = cnt / (n * Qd)
            vis[idx] = True
            pos += npart
            idx, nb = rows_b, ntot
        else:
            nb = len(idx)
        cur = prob.residuals(W, idx)                   # one gradient per distinct row, charged
        if not table or in_burn:
            g = prob.backproject(cur, idx) / nb + lam * W
        elif coef is not None:                         # weighted estimator and unweighted table update at once
            Dm = cur - R[idx]
            both = prob.backproject(np.hstack([Dm * coef[:, None], Dm]), idx)
            g = Gbar + lam * W + both[:K] / nb
            Gbar += both[K:] / n
            R[idx] = cur
        else:
            dl = prob.backproject(cur - R[idx], idx)
            # under a permutation the batch is a uniform sample of the rows NOT YET visited in this pass (the stale
            # ones, or the unwritten ones during the first pass): the unbiased weight of its table correction is
            # the unvisited fraction ("rrw"); the rows already visited enter through the table mean only
            wgt = (n - pos) / n if (o["rrw"] and o["order"] in ("rr", "strat")) else 1.0
            g = Gbar + lam * W + dl * (wgt / nb)
            Gbar += dl / n
            R[idx] = cur
            pos += nb
        Pb = None
        if matrix or o["second"] == "curv":
            Pb = prob.probabilities(cur, idx)          # no charge
        if strat and Pb is None and not in_burn:
            Pb = prob.probabilities(cur, idx)
        if kap is not None and table and not in_burn:
            kn = np.maximum(1.0 - np.einsum("ij,ij->i", Pb, Pb), 0.0)
            if dfl > 0:
                table_diag(idx, Pb, kn)
            kap[idx] = kn
        if matrix:
            if o["curv_rows"] == "recent":
                recent.append((idx, Pb))
                while sum(len(r[0]) for r in recent[1:]) >= s_rows:
                    recent.pop(0)
        # ---- first moment
        t1 = t + 1
        m *= b1
        m += (1 - b1) * g
        mh = m / (1 - b1 ** t1) if (bias and b1 > 0) else m
        # ---- the step size
        if in_burn:
            eta = lr1
        elif o["schedule"] == "inv":
            eta = lr / (1.0 + t / (n / b))
        elif o["schedule"] == "geom" and q != 1.0:
            eta = lr * q ** (t * b / n)
        else:
            eta = lr
        # ---- second moment (diagonal shapes) and the step
        if matrix:
            live = None
            if o["live_floor"] and dfl > 0 and shape in ("full", "kron") and not in_burn:
                live = dfl * Dg if shape == "full" else dfl * Dg / max(float(kap.mean()), 1e-300)
            N, nu = mom.apply(mh, live)
            if diag["nu_first"] is None:
                diag["nu_first"] = nu
            diag["nu_last"] = nu
            if clip0 is not None:
                rho = float(clip0) * (clip_q ** (t * b / n) if clip_q != 1.0 else 1.0)
                ln = mom.sigma_norm(N) if o["clip_norm"] == "sigma" else nu
                if crel > 0 and len_k > 0 and not in_burn:
                    # RELATIVE RADIUS: a step is not allowed to be longer than clip_rel times the running mean
                    # (memory clip_rel_beta, bias-corrected) of the lengths of the steps taken so far: a scalar
                    # first moment of the step length used as a trust radius against the bursts of the estimator
                    rho = min(rho, crel * len_ema / (1.0 - cbeta ** len_k))
                if eta * ln > rho:                     # the length of the step actually taken
                    eta = rho / ln
                    diag["clipped"] += 1
                if crel > 0 and not in_burn:
                    len_ema = cbeta * len_ema + (1.0 - cbeta) * eta * ln
                    len_k += 1
            S = eta * N
            if DEBUG and (t % DEBUG == 0):
                j = int(np.abs(S).max(axis=0).argmax())
                gn = float(np.linalg.norm(g))
                print(f"dbg t={t} passes={prob.grads / n:.2f} nu={nu:.3g} eta={eta:.3g} |g|={gn:.3g} "
                      f"|S|_Sigma={mom.sigma_norm(S):.3g} |S|max={np.abs(S).max():.3g} at feature {j} "
                      f"|W|max={np.abs(W).max():.3g} kapmean={kap.mean():.3g} refreshes={diag['refreshes']}", flush=True)
        else:
            if o["second"] == "grad2":
                s2 = g * g
            else:
                s2 = prob.backproject(Pb * (1.0 - Pb), idx, squared=True) / nb + lam
            v *= b2
            v += (1 - b2) * s2
            vh = v / (1 - b2 ** t1) if (bias and b2 > 0) else v
            den = np.sqrt(vh) if p == 0.5 else vh ** p
            if eps > 0:
                S = eta * mh / (den + eps)
            else:
                S = np.zeros_like(mh)
                np.divide(mh, den, out=S, where=den > 0)
                S *= eta
            if o["gauge"]:
                S = core.gauge(S)
        W -= S
        t += 1
        if table and not in_burn and (t - burn) % (period * core.REMEAN_PASSES) == 0:
            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)
        rec.after_update(W)
    if (polish_after > 0 and matrix and table and shape in ("full", "kron") and not rec.stop
            and prob.grads >= polish_after * n):
        # ---- DETERMINISTIC FINISH (leaves Adam's recurrences: no first moment, exact gradients). From here on
        # every iteration is: the residuals of ALL the rows at W (one pass, charged; they are the table, exactly);
        # one more term of the second-moment recurrence from polish_rows * n rows drawn by the same law, with the
        # exact probabilities (no extra gradient; the Gram matrices are charged); the step W - t (V_hat + lam I)^-1
        # grad F(W), t = 1 halved until the Armijo test F(W - t N) <= F(W) - c1 t <grad, N> holds (each trial is
        # one pass, charged; the residuals of the accepted trial are the next table). F is computed from the
        # residuals: F = -(1/n) sum_i log p_{i, y_i} + (lam/2) |W|^2 with p = prob.probabilities(R).
        def objective(Rf, Wf):
            Pf = prob.probabilities(Rf)
            py = np.einsum("ij,ij->i", Pf, Pf - Rf)    # p_{i, y_i}: Pf - Rf is the one-hot label
            with np.errstate(divide="ignore"):
                return float(-np.log(py).mean() + 0.5 * lam * np.vdot(Wf, Wf)), Pf

        c1 = float(o["polish_c1"])
        s_pol = int(min(n, max(s_rows, round(float(o["polish_rows"]) * n))))
        Rf = prob.full_residuals(W) if rec.room(n) else None     # one pass, charged
        if Rf is not None:
            Fc, Pf = objective(Rf, W)
        while Rf is not None and not rec.stop and rec.room(n):
            G = prob.full_backproject(Rf) / n + lam * W
            kap[...] = np.maximum(1.0 - np.einsum("ij,ij->i", Pf, Pf), 0.0)
            if dfl > 0:                                # the exact diagonal of the curvature at W (no charge)
                if shape == "full":
                    PQ = Pf @ Qb
                    Cd[...] = Pf @ (Qb * Qb) - PQ * PQ
                    Dg[...] = prob.full_backproject(Cd, squared=True) / n
                else:
                    Dg[...] = prob.full_backproject(kap[:, None], squared=True)[0] / n
            a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
            sa = float(a.sum())
            qlaw = np.full(n, 1.0 / n) if not sa > 0 else 0.5 / n + a * (0.5 / sa)
            C = np.cumsum(qlaw)
            draws = np.minimum(np.searchsorted(C, rng.random(s_pol) * C[-1], side="right"), n - 1)
            rows, cnt = np.unique(draws, return_counts=True)
            set_floor()
            mom.feed(rows, Pf[rows], cnt / (s_pol * n * qlaw[rows]))     # Gram matrices, charged
            diag["refreshes"] += 1
            N = mom.apply_newton(G)
            slope = float(np.vdot(G, N))
            tstep, ok = 1.0, False
            while rec.room(n):
                Wt = W - tstep * N
                Rt = prob.full_residuals(Wt)           # one pass, charged
                Ft, Pt = objective(Rt, Wt)
                if np.isfinite(Ft) and Ft <= Fc - c1 * tstep * slope:
                    ok = True
                    break
                tstep *= 0.5
                if tstep < 1e-6:
                    break
            if not ok:
                break
            W[...] = Wt
            Rf, Fc, Pf = Rt, Ft, Pt
            t += 1
            diag["polish_steps"] = diag.get("polish_steps", 0) + 1
            rec.after_update(W)
    diag["updates"] = t
    if matrix:
        diag["delta"] = mom.delta
        diag["items"] = mom.items
    LAST.clear()
    LAST.update(diag)
    return W


# ==============================================================================================================
# DIAGONAL BRANCH: the engine _tas.py of the lineage design_adam_sparse, unchanged (options and LAST renamed)
# ==============================================================================================================
# the documented setting of the switches that IS plain minibatch Adam (adam.py: Kingma and Ba, Algorithm 1)
PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "vmax": False, "eps": 1e-8, "eps_rel": None, "eps_anchor": "running", "gauge": False,
         "sched": "inv", "rho_pow": 1.0}
# the setting that is the study's table_adam.py (Adam(0.7, 0.7) fed by the SAGA table, eps = 0, gauge, cooldown)
TABLE_ADAM = {"est": "saga", "init": "full", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.7,
              "beta2": 0.7, "bias": True, "vmax": False, "eps": 0.0, "eps_rel": None, "eps_anchor": "running",
              "gauge": True, "sched": "geo", "rho_pow": 1.0}

TAS_LAST = {}      # diagnostics of the last run of the diagonal branch


def tas_options(opts, cfg):
    o = dict(PLAIN)
    o.update(opts)
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in o:
                raise ValueError(f"unknown switch {k}")
            o[k[1:]] = v
    for k in ("eps", "eps_rel"):
        if k in cfg:
            o[k] = cfg[k]
    if o["est"] in ("visit", "visit2") and o["order"] != "rr":
        raise ValueError("est 'visit' needs order 'rr'")
    if o["est"] == "minibatch" and o["second"] in ("fisher", "curv"):
        raise ValueError("second 'fisher'/'curv' read the table: est must be 'saga' or 'visit'")
    return o


def run_tas(prob, cfg, seed, rec, opts):
    o = tas_options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    table = est != "minibatch"
    stat = second in ("fisher", "curv")
    W = np.zeros((K, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    vmax = np.zeros_like(W) if o["vmax"] else None
    R = mean = Q = seen = None
    n_seen = 0
    if table:
        if o["init"] == "full":
            R = prob.full_residuals(W)
            mean = np.ascontiguousarray(prob.full_backproject(R)) / n
            n_seen = n
        else:
            R = np.zeros((n, K))
            mean = np.zeros((K, d))
            seen = np.zeros(n, dtype=bool)
        if stat:
            Q = (np.ascontiguousarray(prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
                 if o["init"] == "full" else np.zeros((K, d)))
    rec.note_memory((n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0))
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    stream = core.batches(prob, seed, b, o["order"])
    t, pos, e_first = 0, 0, None
    Wc = Wp = None
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if not table:
            g = prob.backproject(cur, idx) / nb + lam * W
        else:
            old = R[idx]
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            if est in ("visit", "visit2"):
                rho = (n - pos) / n
                if o["rho_pow"] != 1.0:
                    rho = rho ** float(o["rho_pow"])
                if est == "visit2":
                    # secant guess of the dropped term: the staleness of the rows refreshed in this pass is taken
                    # as the share kappa of the staleness of the others, kappa = <W - Wc, W - Wp> / |W - Wp|^2
                    # clipped to [0, 1] (Wc, Wp: mean iterate of this pass so far and of the previous pass)
                    kappa = 0.0
                    if Wp is not None and pos > 0:
                        c = W - Wp
                        cc = float(np.vdot(c, c))
                        if cc > 0:
                            kappa = min(1.0, max(0.0, float(np.vdot(W - Wc, c)) / cc))
                    rho = rho + (1.0 - rho) * kappa
                    Wc = W.copy() if pos == 0 else Wc + (nb / (pos + nb)) * (W - Wc)
                g = mean + lam * W + (rho / nb) * delta
            else:
                g = mean + lam * W + delta / nb
            mean += delta / n
            if stat:
                Q += np.ascontiguousarray(prob.backproject(
                    _weights(prob, cur, idx, second) - _weights(prob, old, idx, second), idx, squared=True)) / n
            R[idx] = cur
            if seen is not None and n_seen < n:
                n_seen += int(nb - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
                if est == "visit2":
                    Wp = Wc
        if o["sched"] == "inv":
            lr = lr0 / (1.0 + t / (n / b))
        else:
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        t += 1
        # --- the three recurrences
        m *= b1
        m += (1 - b1) * g
        v *= b2
        if second == "grad":
            v += (1 - b2) * g * g                      # the arithmetic of adam.py and table_adam.py
        elif second == "batch":
            v += (1 - b2) * (np.ascontiguousarray(prob.backproject(cur * cur, idx, squared=True)) / nb)
        else:
            S = Q * (n / n_seen)
            if second == "curv":
                S = S + lam
            v += (1 - b2) * S
        if o["bias"]:
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        else:
            mh, vh = m, v
        if vmax is not None and (not table or n_seen >= n):
            np.maximum(vmax, vh, out=vmax)             # the largest V^ seen so far (as AMSGrad): P(V) never grows
            vh = vmax
        den = np.sqrt(vh) if expo == 0.5 else (vh if expo == 1.0 else vh ** expo)
        if o["eps_rel"] is not None:
            if o["eps_anchor"] == "first":             # Adam's absolute eps, in units of the first second moment
                if e_first is None:
                    e_first = float(o["eps_rel"]) * float(vh.mean()) ** expo
                e = e_first
            else:                                      # "running": relative to the present second moment
                pos_v = vh[vh > 0]
                e = float(o["eps_rel"]) * (float(pos_v.mean()) ** expo if pos_v.size else 0.0)
        else:
            e = float(eps)
        if e > 0:
            step = lr * mh / (den + e)
        else:
            step = np.zeros_like(mh)
            np.divide(mh, den, out=step, where=den > 0)
            step *= lr
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table and t % period == 0:                  # drift control of the running sums, as core.saga_run
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    TAS_LAST.clear()
    TAS_LAST.update({"updates": t, "n_seen": n_seen, "options": o})
    return W


def _weights(prob, Rb, idx, second):
    """Per-row weights whose squared back-projection is the table statistic: r o r ("fisher") or p o (1 - p)
    ("curv", p = r + e_y: prob.probabilities, no charge). A row never visited (zero table entry) weighs 0 in both:
    r = 0, and p = e_y gives p o (1 - p) = 0."""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)


# ==============================================================================================================
# DISPATCHER: one rule for the shape of the second moment
# ==============================================================================================================
MF_LAST = {}


def shape_rule(prob, dim_max=512):
    """The largest shape of V whose factorized matrix has a dimension of at most dim_max: "full" ((K-1) d square),
    else "kron" (d x d factor), else "diag". Sparse data: "diag" (prob.weighted_gram is a dense primitive)."""
    if prob.sparse or prob.d > dim_max:
        return "diag"
    return "full" if (prob.K - 1) * prob.d <= dim_max else "kron"


def psi_of(prob):
    """psi = 1 - (mean |x|^2)^2 / mean |x|^4 of the row norms (prob.feature_stats: no gradient charge, its time
    is counted)."""
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    return 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0


def run_mf(prob, cfg, seed, rec, opts):
    """One run. opts: {"dim_max": int, "matrix": options of run_curv, "diag": options of run_tas}."""
    cfg = dict(cfg)
    shape = cfg.pop("_mf_shape", None) or shape_rule(prob, int(opts["dim_max"]))
    MF_LAST.clear()
    MF_LAST["shape"] = shape
    if shape == "diag":
        return run_tas(prob, cfg, seed, rec, dict(opts["diag"]))
    o = dict(opts["matrix"])
    o["shape"] = shape
    return run_curv(prob, cfg, seed, rec, o)
