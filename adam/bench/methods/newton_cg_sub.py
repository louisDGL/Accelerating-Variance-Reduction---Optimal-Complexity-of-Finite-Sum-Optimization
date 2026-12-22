"""Subsampled inexact Newton-CG ("Newton-CG" of Bollapragada, Byrd, Nocedal, "Exact and inexact subsampled Newton
methods for optimization", arXiv:1609.08502, IMA J. Numer. Anal. 2018), a full-batch reference of the benchmark
(protocol, Section 6, item 10).

As read on the rendered page 22 of the arXiv PDF (Section 5): w_{k+1} = w_k + alpha_k p_k, p_k an inexact solution
of grad^2 R_{S_k}(w_k) p = -grad R(w_k) by conjugate gradients, S_k a subsample redrawn at each iteration with
constant size |S_k|; full gradient; Armijo backtracking line search; CG stopped when
||grad^2 R_{S_k}(w_k) p^j + grad R(w_k)|| <= zeta ||grad R(w_k)|| or j = maxcg, with zeta = 0.01 and maxcg = 10
("common values in practice ... chosen beforehand and were not tuned"); sample sizes 5 %, 10 % and 50 % of the data.
(The paper prints the residual as "H p - grad R" in eq. (5.3), page 22, and eq. (3.14), page 17; with the system
H p = -grad R the residual is H p + grad R, which is what is implemented.)

Costs: each Hessian-vector product on s = round(frac n) rows charges s component gradients (s/n pass); each Armijo
trial value is one full pass; the accepted trial's residuals give the next full gradient at no extra charge.
The subsample is drawn uniformly without replacement (core.batches with batch size s, the seed's stream).

Tuned hyperparameters (two): frac = |S|/n, box centred on the published middle value 0.1 (ratio 4: coarse values
0.0125, 0.05, 0.2, 0.8; values above 1 are clipped to 1, the full Hessian), and maxcg, centred on the published 10
(ratio 2: 5, 10, 20; rounded to an integer). zeta = 0.01 is fixed at the published value. Default track: the
published zeta = 0.01, maxcg = 10 with |S| = 10 % (the middle of the three published sizes: the paper gives no
single recommended size). Armijo constants (not given by the paper): c1 = 1e-4, halving, unit initial step.
The loop is newton_cg.newton_loop (same file family)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton_cg  # noqa: E402

ZETA = 0.01

SPEC = {
    "name": "newton_cg_sub",
    "hypers": {"frac": {"center": 0.1, "kind": "log"},
               "maxcg": {"center": 10.0, "kind": "log", "ratio": 2.0}},
    "fixed": {"zeta": ZETA, "armijo_c1": newton_cg.C1, "backtracking": newton_cg.SHRINK,
              "max_trials": newton_cg.MAX_TRIALS, "frac_clipped_to": 1.0, "maxcg_rounded": True},
    "default": lambda prob: {"frac": 0.1, "maxcg": 10},
    "source": "Bollapragada, Byrd, Nocedal, Exact and inexact subsampled Newton methods for optimization, "
              "arXiv:1609.08502, Section 5 (methods, CG test (5.3), zeta = 0.01, maxcg = 10, |S| = 5/10/50 %), page 22 "
              "of the arXiv PDF (read on the rendered page); residual test (3.14) page 17",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    frac = min(1.0, float(cfg["frac"]))
    maxcg = max(1, int(round(float(cfg["maxcg"]))))
    return newton_cg.newton_loop(prob, rec, seed, frac=frac, zeta=ZETA, maxcg=maxcg)
