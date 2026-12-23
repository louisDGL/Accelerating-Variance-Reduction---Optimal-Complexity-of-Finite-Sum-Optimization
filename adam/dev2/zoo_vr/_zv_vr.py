"""Importable estimator of the lineage zoo_vr: the visit-weighted reshuffled table (the g_t of adam_visit, lineage
design_adam_sparse), with an optional importance part (the batch law of adam_curv_psi, lineage design_adam_curv)
and the per-sample second moment read off the table. Not a method file (no SPEC). Development code (protocol,
Amendments 4 to 6). Every primitive used is counted by the harness; nothing else touches the data.

Usage inside any loop (W the (K, d) iterate):

    est = VisitTable(prob, seed)                      # imp_share=0: exactly the estimator of adam_visit
    while not rec.stop and rec.room(prob.b):
        g = est.next(W)                               # draws the batch, |B| gradients charged, table refreshed
        S = est.fisher()                              # optional: (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)
        ... the step ..., then rec.after_update(W)

What g is (derived in paper/adam/notes/v2_design_adam_sparse.md, Section 3.1; measured against eight other estimators
in paper/adam/notes/v2_zoo_vr.md):

    g = Gbar + lam W + sum_{j in B} c_j (r_j(W) - T_j) x_j,      Gbar = T^T X / n (table mean, before the refresh)

- batches: consecutive blocks of a fresh permutation per pass (core.batches, order "rr"), table T zero at the start
  (no initial pass charged);
- without importance part: c_j = rho/|B|, rho = (n - rows of the pass visited before B)/n (the "visit weight");
- with importance part (imp_share > 0): b_imp = round(b imp_share psi) of the b rows are independent draws from
  p_i = (1 - floor) a_i/sum(a) + floor/n, a_i = (kappa_i + lip mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the
  table point (psi = 1 - (mean |x|^2)^2/mean |x|^4, prob.feature_stats: no charge); c_j = cnt_j/(n Q_j |B|), Q_j
  the density of the mixture actually sampled (balance heuristic, as _curv.py): it reduces to rho/|B| without draws.

Checked (work/check_vr.py of the private copy of zoo_vr): with imp_share = 0 a loop with the step of adam_visit gives
the iterates of adam_visit to the last bit.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


class VisitTable:
    def __init__(self, prob, seed, b=None, imp_share=0.0, law_floor=0.1, law_lip=1.0, fisher=True):
        self.prob = prob
        n, K, d = prob.n, prob.K, prob.d
        self.b = int(prob.b if b is None else b)
        self.T = np.zeros((n, K))
        self.mean = np.zeros((K, d))
        self.want_fisher = fisher
        self.Q = np.zeros((K, d)) if fisher else None
        self.seen = np.zeros(n, dtype=bool)
        self.n_seen = 0
        self.pos = 0
        self.t = 0
        self.period = max(1, round(n / self.b)) * core.REMEAN_PASSES
        self.b_imp = 0
        if imp_share > 0:
            self.rows2 = prob.feature_stats()[0]
            m1, m2 = float(self.rows2.mean()), float((self.rows2 * self.rows2).mean())
            psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
            self.b_imp = int(round(self.b * float(imp_share) * psi))
        if self.b_imp > 0:
            self.kap = np.full(n, 1.0 - 1.0 / K)
            self.vis = np.zeros(n, dtype=bool)
            self.law_every = max(1, round(n / (20 * self.b)))
            self.floor, self.lip = float(law_floor), float(law_lip)
            self.coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
            self.Claw = self.plaw = None
        self.stream = core.batches(prob, seed, self.b - self.b_imp, "rr")

    def floats(self):
        """Floats stored beyond the data and the iterate (table, mean, second moment)."""
        p = self.prob
        return p.n * p.K + p.K * p.d * (2 if self.want_fisher else 1)

    def next(self, W):
        prob, n, K, lam = self.prob, self.prob.n, self.prob.K, self.prob.lam
        if self.t > 0 and self.t % self.period == 0:      # drift control of the running sums, as core.saga_run
            self.mean[...] = np.ascontiguousarray(prob.full_backproject(self.T)) / n
            if self.want_fisher:
                self.Q[...] = np.ascontiguousarray(prob.full_backproject(self.T * self.T, squared=True)) / n
        idx = next(self.stream)
        nu = len(idx)
        coef = None
        if self.b_imp > 0:
            if self.t % self.law_every == 0:
                a = (self.kap + self.lip * self.kap.mean()) * self.rows2
                sa = float(a.sum())
                self.plaw = np.full(n, 1.0 / n) if not sa > 0 else self.floor / n + a * ((1.0 - self.floor) / sa)
                self.Claw = np.cumsum(self.plaw)
            draws = np.minimum(np.searchsorted(self.Claw, self.coin.random(self.b_imp) * self.Claw[-1],
                                               side="right"), n - 1)
            ntot = nu + self.b_imp
            rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
            Qd = (nu / ntot) * (~self.vis[rows_b]) / (n - self.pos) + (self.b_imp / ntot) * self.plaw[rows_b]
            coef = cnt / (n * Qd * ntot)
            self.vis[idx] = True
            idx = rows_b
        nb = len(idx)
        cur = prob.residuals(W, idx)                      # |B| gradients charged (distinct rows)
        old = self.T[idx]
        if coef is not None:
            Dm = cur - old
            both = np.ascontiguousarray(prob.backproject(np.hstack([Dm * coef[:, None], Dm]), idx))
            g = self.mean + lam * W + both[:K]
            delta = both[K:]
            Pb = prob.probabilities(cur, idx)
            self.kap[idx] = np.maximum(1.0 - np.einsum("ij,ij->i", Pb, Pb), 0.0)
        else:
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            rho = (n - self.pos) / n
            g = self.mean + lam * W + (rho / nb) * delta
        self.mean += delta / n
        if self.want_fisher:
            self.Q += np.ascontiguousarray(prob.backproject(cur * cur - old * old, idx, squared=True)) / n
        self.T[idx] = cur
        if self.n_seen < n:
            self.n_seen += int(nb - np.count_nonzero(self.seen[idx]))
            self.seen[idx] = True
        self.pos += nu
        if self.pos >= n:
            self.pos = 0
            if self.b_imp > 0:
                self.vis[:] = False
        self.t += 1
        self.idx, self.cur = idx, cur                     # for callers that want the batch residuals
        return g

    def fisher(self):
        """Per-sample second moment of the data-term gradients over the rows seen (K x d), as adam_visit."""
        return self.Q * (self.prob.n / self.n_seen) if self.n_seen > 0 else self.Q
