"""Ada Newton (Mokhtari, Daneshmand, Lucchi, Hofmann, Ribeiro, NeurIPS 2016, arXiv:1605.07659v1, Algorithm 1, page 4):
Newton steps on a sample whose size grows by a factor alpha per stage, each sample problem regularized at its
statistical accuracy c V_n with V_n = 1/n, then Newton with backtracking on the full objective. Role published
(lineage base_published, added under Amendment 4 A4.6 and Amendment 6 A6.2 of the protocol): the published
counterpart of growing-sample Newton designs. Engine, sources, adaptation and charges: _bp_ada.py (c = lam N so that
the final problem is the benchmark's objective; the paper's experiment had c = 200).

Tuned hyperparameters (two): c0, the initial sample size in units of (K - 1) d, m_0 = max(K d, c0 (K - 1) d) (box
centred on 1.68 = 124/74, the paper's m_0 = 124 for p = 74 features, page 7; ratio 4: coarse 0.21, 0.84, 3.4, 13.4),
and g = alpha_0 - 1, the growth of the sample per stage (box centred on 1, i.e. the paper's alpha = 2, page 7;
ratio 2: coarse alpha_0 = 1.5, 2, 3). Default rule: c0 = 1.68, alpha_0 = 2 (the paper's experiment). Fixed:
beta = 1/2 (the paper gives 0 < beta < 1 and never needed it in its experiment), Armijo c1 = 1e-4 and halving
(newton_cg.py) in the warm-up and the final phase, KD_MAX = 4096. Dense data only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_ada  # noqa: E402

SPEC = {
    "name": "bp_ada_newton",
    "hypers": {"c0": {"center": 124.0 / 74.0, "kind": "log"},
               "g": {"center": 1.0, "kind": "log", "ratio": 2.0}},
    "fixed": {"V_n": "1/n", "c": "lam N", "beta": 0.5, "warmup": "Newton with Armijo on R_{m0}, at most 50 steps",
              "final": "Newton with Armijo on the full objective", "armijo_c1": _bp_ada.C1,
              "backtracking": _bp_ada.SHRINK, "guard": "accept the step when alpha m < m + 1 or after 8 reductions",
              "kd_max": _bp_ada.KD_MAX},
    "default": lambda prob: {"c0": 124.0 / 74.0, "g": 1.0},
    "source": "Mokhtari, Daneshmand, Lucchi, Hofmann, Ribeiro, Adaptive Newton method for empirical risk "
              "minimization to statistical accuracy, NeurIPS 2016, arXiv:1605.07659v1: eq. (4) page 2, eqs. (5)-(7) "
              "and Proposition 2 page 3, Algorithm 1 and eq. (12) page 4, experiments pages 7-8 (rendered pages "
              "read); typos of Algorithm 1 (max, >) read as min, <= from the text of page 4",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_ada.ada_loop(prob, rec, seed, float(cfg["c0"]), 1.0 + float(cfg["g"]))
