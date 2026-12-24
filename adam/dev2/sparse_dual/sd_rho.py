"""sd_rho (second round, lineage sparse_dual, label strict): sd_gate_all with its one hyperparameter in a unit that does not
depend on the data, and one default value per shape instead of a formula. Engine: _sd_gate2.py.

The method is that of sd_gate_all.py (matrix shape: acc_ms_gate with the implicit own-row residual; diagonal shape: the
implicit table-fed diagonal Adam of the lineage; read its docstring). What changes is what is tuned:

    c = lr pbar_0 mean|x|^2 / b      the influence of a row of mean squared norm on its own logits, per unit of its
                                     residual, through the first step of a pass; lr = c b / (pbar_0 mean|x|^2)

pbar_0: the curvature-weighted mean of x_i^T P x_i / |x_i|^2 for the preconditioner P of the first update
(matrix shape: tr(V (V + lam)^-p) / tr V at the first factorization; diagonal shape: from the column mean squares at
W_0 = 0). It uses quantities the engine has already computed: no charge. lr is then constant during the run.

ONE tuned hyperparameter: c, log box centred on 0.3 (matrix shape) or 1.5 (diagonal shape). Default: the centre.
In the matrix shape pbar grows by a factor 2 to 3 over the first feeds on most datasets, which is why its c, defined at
the first one, is smaller. Both values were chosen on the stage A datasets (matrix: grid 0.1 to 2.4, seeds 0 to 3;
diagonal: rcv1, realsim, mnist): ADJUSTED ON THESE DATASETS. They replace the default rule 0.09 * 2^psi and the box
centre 0.1 of acc_ms_gate. The recurrences of Adam that survive are those of sd_gate_all. Plain minibatch Adam:
_sd_gate2.DIAG_PLAIN_ADAM (run_diag) and _sd_gate2.ADAM (run_one). Development results only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _sd_gate2  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8,
         "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4,
         "burn_lr": 1.0, "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh",
         "rrw": True, "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         # the curvature feed of the lineage cheapcurv (the switches of cc_curv_edge)
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         # the diagonal shape
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 1.0,
         "imp_share_diag": 0.0,
         # the gate of the lineage accel (matrix shape only)
         "gate": True,
         # the implicit own-row residual in the matrix shape (0: off)
         "own": 1.0, "unit": "rho"}
DIAG = {"estimator": "visit", "second": "curv", "own": 1.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.5, "bias": True,
        "eps": 0.0, "schedule": "const", "gauge": True}


def _matrix_shape(prob):
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.3 if _matrix_shape(prob) else 1.5


SPEC = {
    "name": "sd_rho",
    "hypers": {"c": {"center": _center, "kind": "log"}},
    "fixed": dict(FIXED, diag=DIAG),
    "default": lambda prob: {"c": _center(prob)},
    "source": "lineage sparse_dual (paper/adam/notes/v3_sparse_dual.md) on acc_ms_gate (lineage accel) and "
              "ms_adam_one_v2 (merge_strict); implicit own-row step: the one-dimensional problem of dual coordinate "
              "methods as implemented in _bp_mbsdca.py; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    if _matrix_shape(prob):
        return _sd_gate2.run_one(prob, cfg, seed, rec, FIXED)
    c = {k: v for k, v in cfg.items() if k != "c"}
    return _sd_gate2.run_diag(prob, dict(c, lr=_sd_gate2.step_rule(prob, float(cfg["c"]))), seed, rec, DIAG)
