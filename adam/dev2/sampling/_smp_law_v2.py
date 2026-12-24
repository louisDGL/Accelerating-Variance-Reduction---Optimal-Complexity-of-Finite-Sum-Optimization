"""Batch laws for a table-fed Adam, version 2 (lineage "sampling" of the second round; helper, not a method file:
no SPEC). Version 2 = _smp_law.py plus the weights "cap" (argument wmax); every other option gives the same batches
and weights as version 1.

One class, `BatchLaw`, that any engine with a SAGA-type table can import. It decides which rows form the next
minibatch and with which weights their table corrections enter the estimator. Contract (three calls per update):

    law = BatchLaw(prob, seed, b, law="mix", score="curv", ...)        # once, before the loop
    idx, coef, nb = law.draw()            # idx: DISTINCT rows (sorted when the law has an importance part);
                                          # coef: None (all weights 1), a float (the same weight for all
                                          # rows) or one weight per row of idx; nb: divisor
    cur = prob.residuals(W, idx)          # the only charged call: len(idx) gradients
    D = cur - R[idx]
    g = Gbar + lam * W + prob.backproject(D * coef[:, None], idx) / nb     # the estimator
    Gbar += prob.backproject(D, idx) / n; R[idx] = cur                     # the table (unweighted)
    law.wrote(idx, cur)                   # scores of the rows just written (free: prob.probabilities)

`law.estimator(prob, W, R, Gbar, idx, coef, nb, cur)` does the two back-projections in one call and returns g.

Laws (argument `law`):
  "iid"   the common independent stream of the harness (core.batches "iid"); coef None.
  "rr"    blocks of a fresh permutation per pass (core.batches "rr"); coef None: the plain SAGA correction under
          reshuffling (biased: the batch is a sample of the rows not yet visited in the pass, applied to all).
  "rrw"   the same blocks with the VISIT WEIGHT u/n (u = rows not yet visited in the pass, before the batch): the
          correction is exact in expectation for the unvisited rows and the visited rows enter through the table
          mean only (the estimator "visit" of _tas.py, "rrw" of _curv.py).
  "srw"   stratified reshuffling with the visit weight: at the start of each pass the rows are sorted by their
          score and cut into b consecutive groups of ceil(n/b) rows; every batch takes one row of each group (a
          random matching inside the groups). Each row is still visited exactly once per pass, and every batch has
          the same composition in scores. Free.
  "mix"   b_perm = b - b_imp rows of the permutation stream plus b_imp independent draws (with replacement) from
          p_i = (1 - floor) s_i / sum(s) + floor / n, s the score. Weights (argument `weights`):
            "balance"  every draw j is weighted by 1/(n Q_j), Q_j = (b_perm/b) 1[j unvisited]/u + (b_imp/b) p_j, the
                       density of the mixture actually sampled: EXACTLY unbiased for the table-mean correction
                       (derived: sum over the two parts of density times 1/(n Q) is 1/n for every row; with
                       b_imp = 0 it is "rrw"). This is the law "strat" of _curv.py (design_adam_curv).
            "visit"    the same weights for the rows not yet visited, 0 for the rows already visited in the pass
                       (their importance draws still refresh the table): unbiased for the unvisited part, drops
                       the visited part as "rrw" does. Biased, bounded weights (at most n/u ... 1/(n Q_j) with
                       Q_j >= (b_perm/b)/u).
            "cap"      the weights of "balance" for the rows not yet visited; for a row already visited in the
                       pass, min(1/(n Q_j), wmax): wmax = 0 is "visit", wmax = infinity is "balance". The
                       weights of the unvisited rows are at most b/b_perm; only the visited rows drawn through
                       the floor of the law carry large weights (up to b/(b_imp floor)), and the cap removes
                       them at the price of a bias on rows of low score. Biased, bounded.
            "refresh"  the importance rows only refresh the table (weight 0); the permutation rows carry u'/n,
                       u' the unvisited rows. Biased; no importance weight at all.
  "imp"   all b draws from p (with replacement), weights 1/(n p_j): unbiased, no permutation (a lazy table is then
          never guaranteed complete).
Scores (argument `score`; all free of charge: row sizes from prob.feature_stats, the rest from residuals that the
loop has computed anyway):
  "norm"   s_i = z_i               z_i = |x_i|^2 (or the sizes given by set_sizes: e.g. x_i^T M x_i in a metric)
  "curv"   s_i = (kappa_i + lip mean(kappa)) z_i,   kappa_i = 1 - |p_i|^2 at the table point of row i (a bound of
           the curvature of the loss of row i along its logits; a row not yet written counts at W_0: 1 - 1/K)
  "resid"  s_i = (rho_i + lip mean(rho)) sqrt(z_i), rho_i = |R_i| the norm of the stored residual (the stored
           gradient norm |R_i| |x_i|; a row not yet written counts at W_0: sqrt(1 - 1/K))
  "kappa"  s_i = kappa_i + lip mean(kappa)   (no row size: for data with normalized rows)
`power`: the law uses s_i ** power (1/2: "root" laws. Heuristic reason: the variance of the correction is
sum_i |D_i|^2 / (n^2 p_i) and |D_i| grows like L_i times the age of the entry, which is itself 1/(b p_i) updates:
minimizing sum_i L_i^2 / p_i^3 gives p_i proportional to sqrt(L_i), not to L_i).
`share`, `share_rule`: b_imp = round(b * share * psi) with psi = 1 - (mean s0)^2 / mean s0^2 of the scores at the
start ("psi": no importance part where the scores are equal; the rule of _curv.py with s0 = |x|^2), or
b_imp = round(b * share) ("fixed"), or b_imp = round(b * max(share_min, share * psi)) ("psimax").
The law is recomputed every max(1, round(n/(20 b))) updates (cost O(n), its time is counted).

Random streams: the permutation is core.batches(prob, seed, b_perm, "rr"), the common stream of the harness; the
importance draws come from `rng` (default: np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])).
Deterministic given the seed.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

LAWS = ("iid", "rr", "rrw", "srw", "mix", "imp")
SCORES = ("norm", "curv", "resid", "kappa")
WEIGHTS = ("balance", "visit", "refresh", "cap")


def dispersion(s):
    """psi = 1 - (mean s)^2 / mean s^2 in [0, 1): 0 when the scores are equal."""
    m1, m2 = float(np.mean(s)), float(np.mean(np.square(s)))
    return 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0


class BatchLaw:
    def __init__(self, prob, seed, b, law="mix", score="curv", weights="balance", share=0.5, share_rule="psi",
                 floor=0.1, lip=1.0, power=1.0, rng=None, sizes=None, kap=None, psi_of="sizes", share_min=0.25, wmax=2.0):
        if law not in LAWS or score not in SCORES or weights not in WEIGHTS:
            raise KeyError("_smp_law: law, score or weights not known")
        self.prob, self.seed, self.b, self.law, self.score, self.weights = prob, seed, int(b), law, score, weights
        self.share, self.share_rule, self.floor, self.lip, self.power = float(share), share_rule, float(floor), \
            float(lip), float(power)
        self.psi_of, self.share_min, self.wmax = psi_of, float(share_min), float(wmax)
        n, K = prob.n, prob.K
        self.n, self.K = n, K
        self.rng = rng if rng is not None else np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
        self.pos, self.t = 0, 0
        self.vis = self.plaw = self.C = self.rn = None
        self.kap = kap
        self.z = sizes
        self.b_imp, self.psi = 0, 0.0
        scored = law in ("mix", "imp", "srw")
        if scored:
            if self.z is None and score != "kappa":
                self.z = prob.feature_stats()[0]            # |x_i|^2: no gradient charge, its time is counted
            if self.kap is None and score in ("curv", "kappa"):
                self.kap = np.full(n, 1.0 - 1.0 / K)
            if score == "resid":
                self.rn = np.full(n, math.sqrt(1.0 - 1.0 / K))
            self.vis = np.zeros(n, dtype=bool)
            self.every = max(1, round(n / (20 * self.b)))
        self._split()
        if law == "srw":
            self._gen = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
            self._blocks = iter(())

    # ------------------------------------------------------------------ set-up
    def _split(self):
        """b_imp and the permutation stream (called again by set_sizes)."""
        b = self.b
        if self.law == "mix":
            s0 = self.z if (self.psi_of == "sizes" and self.z is not None) else self._score()
            self.psi = dispersion(s0)
            if self.share_rule == "psimax":
                frac = max(self.share_min, self.share * self.psi)
            else:
                frac = self.share * (self.psi if self.share_rule == "psi" else 1.0)
            self.b_imp = int(min(b - 1, round(b * frac)))
        elif self.law == "imp":
            self.b_imp = b
        else:
            self.b_imp = 0
        self.b_perm = b - self.b_imp
        if self.law == "iid":
            self.stream = core.batches(self.prob, self.seed, b, "iid")
        elif self.law in ("rr", "rrw", "mix") and self.b_perm > 0:
            self.stream = core.batches(self.prob, self.seed, self.b_perm, "rr")
        else:
            self.stream = None

    def set_sizes(self, sizes):
        """Replace the row sizes z_i (for instance by x_i^T M x_i in the metric of the step, computed and charged by
        the caller); psi, b_imp and the permutation stream are set again. Call it before the first table batch."""
        self.z = sizes
        self._split()
        self.plaw = None

    def floats(self):
        """Floats stored by the law (for rec.note_memory)."""
        if self.law in ("iid", "rr", "rrw"):
            return 0
        return 3 * self.n + (self.n if self.kap is not None else 0) + (self.n if self.rn is not None else 0)

    # ------------------------------------------------------------------ scores and the law
    def _score(self):
        sc = self.score
        if sc == "norm":
            s = self.z
        elif sc == "curv":
            s = (self.kap + self.lip * self.kap.mean()) * self.z
        elif sc == "kappa":
            s = self.kap + self.lip * self.kap.mean()
        else:
            s = (self.rn + self.lip * self.rn.mean()) * np.sqrt(self.z)
        if self.power != 1.0:
            s = np.power(np.maximum(s, 0.0), self.power)
        return s

    def _law(self):
        n = self.n
        a = self._score()
        sa = float(a.sum())
        self.plaw = np.full(n, 1.0 / n) if not sa > 0 else self.floor / n + a * ((1.0 - self.floor) / sa)
        self.C = np.cumsum(self.plaw)

    def wrote(self, idx, cur):
        """Scores of the rows just written in the table (cur: their residuals at the point written). Free."""
        if self.kap is not None or self.rn is not None:
            if self.rn is not None:
                self.rn[idx] = np.sqrt(np.einsum("ij,ij->i", cur, cur))
            if self.kap is not None:
                P = self.prob.probabilities(cur, idx)
                self.kap[idx] = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)

    # ------------------------------------------------------------------ the batch
    def _next_srw(self):
        blk = next(self._blocks, None)
        if blk is None:
            n, b = self.n, self.b
            nbat = -(-n // b)
            s = self._score()
            p0 = self._gen.permutation(n)
            order = p0[np.argsort(s[p0], kind="stable")]            # rows by increasing score, ties at random
            grp = np.arange(n) // nbat                               # b groups of nbat consecutive rows
            o2 = np.lexsort((self._gen.random(n), grp))              # a random order inside each group
            bid = np.arange(n) - grp * nbat                          # rank inside the group = batch number
            fin = np.argsort(bid, kind="stable")
            rows, cuts = order[o2][fin], np.cumsum(np.bincount(bid, minlength=nbat))[:-1]
            self._blocks = iter(np.split(rows, cuts))
            blk = next(self._blocks)
        return blk

    def draw(self):
        n, law = self.n, self.law
        if law in ("iid", "rr"):
            idx = next(self.stream)
            self.t += 1
            return idx, None, len(idx)
        if law == "imp":
            if self.t % self.every == 0 or self.plaw is None:
                self._law()
            draws = np.minimum(np.searchsorted(self.C, self.rng.random(self.b) * self.C[-1], side="right"), n - 1)
            rows, cnt = np.unique(draws, return_counts=True)
            self.t += 1
            return rows, cnt / (n * self.plaw[rows]), self.b
        idx = self._next_srw() if law == "srw" else next(self.stream)
        if self.pos >= n:
            self.pos = 0
            if self.vis is not None:
                self.vis[:] = False
        u = n - self.pos
        if self.b_imp == 0:                                         # "rrw", "srw", or "mix" without importance part
            self.pos += len(idx)
            self.t += 1
            return idx, u / n, len(idx)
        if self.t % self.every == 0 or self.plaw is None:
            self._law()
        b_imp = self.b_imp
        draws = np.minimum(np.searchsorted(self.C, self.rng.random(b_imp) * self.C[-1], side="right"), n - 1)
        npart, ntot = len(idx), len(idx) + b_imp
        rows, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
        unv = ~self.vis[rows]
        if self.weights == "refresh":
            inperm = np.zeros(n, dtype=bool)
            inperm[idx] = True
            coef = inperm[rows] * (u / n)                           # divisor: the permutation part only
            nb = npart
        else:
            Qd = (npart / ntot) * unv / u + (b_imp / ntot) * self.plaw[rows]
            coef = cnt / (n * Qd)
            if self.weights == "visit":
                coef = coef * unv
            elif self.weights == "cap":
                coef = np.where(unv, coef, np.minimum(coef, self.wmax * cnt))
            nb = ntot
        self.vis[idx] = True
        self.pos += npart
        self.t += 1
        return rows, coef, nb

    def estimator(self, prob, W, R, Gbar, idx, coef, nb, cur):
        """g = Gbar + lam W + (1/nb) sum_j coef_j (cur_j - R_j) x_j^T with the table (R, Gbar) BEFORE the update,
        then the table update for the rows idx (in place) and the scores. Returns g."""
        K = prob.K
        D = cur - R[idx]
        if coef is None or np.isscalar(coef):
            dl = prob.backproject(D, idx)
            g = Gbar + prob.lam * W + dl * ((1.0 if coef is None else coef) / nb)
            Gbar += dl / prob.n
        else:
            both = prob.backproject(np.hstack([D * coef[:, None], D]), idx)
            g = Gbar + prob.lam * W + both[:K] / nb
            Gbar += both[K:] / prob.n
        R[idx] = cur
        self.wrote(idx, cur)
        return g
