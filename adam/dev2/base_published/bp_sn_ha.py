"""SN-HA, the global phase of SVRN-HA alone (sub-sampled Newton with Hessian averaging, the baseline "SN-HA" of the
same paper, page 9). Otherwise as bp_svrn_ha: SVRN with Hessian Averaging (SVRN-HA), Derezinski, "Stochastic Variance-Reduced Newton: Accelerating Finite-Sum
Minimization with Large Batches", arXiv:2206.02702v2, Algorithm 1 (page 9), with the paper's constants: Hessian
sample size k = 4d (page 9), local iterations t_max = floor(log2(n/d)) and gradient batch m = floor(n/log2(n/d))
(page 8), d read as (K - 1) d. No tuned hyperparameter (the paper fixes all three); the tuned track is the method as
it is; option cfg {"k": x} runs k = x (K - 1) d (development only). Role published (lineage base_published, added
under Amendment 4 A4.6 and Amendment 6 A6.2). Engine, sources, adaptation and charges: _bp_svrn.py (stored-residual
form of the variance-reduced inner gradient, as the roster's lsvrg_sr). Dense data only; K d > 4096 not attempted."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_svrn  # noqa: E402

K_MULT = 4.0

SPEC = {
    "name": "bp_sn_ha",
    "hypers": {},
    "fixed": {"k": "4 (K - 1) d", "t_max": "floor(log2(n/((K-1)d)))", "m": "floor(n/log2(n/((K-1)d)))",
              "hessian_average": "uniform, s/(s+1)", "local_phase": "none (SN-HA)", "armijo_c1": _bp_svrn.C1,
              "backtracking": _bp_svrn.SHRINK, "max_trials": _bp_svrn.MAX_TRIALS,
              "inner_reference_gradient": "stored full residuals (as lsvrg_sr)", "kd_max": _bp_svrn.KD_MAX},
    "default": lambda prob: {},
    "source": "Derezinski, Stochastic variance-reduced Newton, arXiv:2206.02702v2: Algorithm 1 (page 9), t_max and m "
              "(page 8), k = 4d (page 9) (rendered pages read)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_svrn.svrn_loop(prob, rec, seed, float(cfg.get("k", K_MULT)), local=False, store=True)
