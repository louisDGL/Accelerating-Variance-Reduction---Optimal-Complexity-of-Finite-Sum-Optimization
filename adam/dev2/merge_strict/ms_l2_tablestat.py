"""ms_l2_tablestat: rung 2 of the ablation ladder of ms_adam_one_v2 (lineage merge_strict; protocol A5.1 a). Engine:
_ms_one_v2.py. The ladder goes from plain minibatch Adam (rung 0: adam.py, = the setting _ms_one_v2.ADAM of the
switches, checked numerically) to ms_adam_one_v2 (rung 6), one group of switches at a time:
  0 adam.py            plain minibatch Adam, schedule lr_0 / (1 + t/t_0)
  1 ms_l1_table        + the estimator: table that starts empty, fresh permutation per pass, visit weights,
                         min(32, n/(4b)) minibatch steps first (g_t changes; m, V = g o g, the step and the schedule
                         are those of adam.py)
  2 ms_l2_tablestat    + the second moment read off the table (per-sample second moment, beta2 = 0.99), eps relative
                         (eps_rel = 1), gauge projection, constant step: the DIAGONAL shape of the method, on every
                         dataset
  3 ms_l3_matrix_half  + the shape rule: where the data are dense and d <= 4 b, V is the curvature MATRIX (model-label
                         second moment, all class pairs), beta2 = 0.5 per feed, step (V_hat + lam I)^(-1/2) m_hat
                         with the clipping; Adam's exponent 1/2 kept
  4 ms_l4_psi          + the exponent rule p = 1 - psi/2 in the matrix shape
  5 (ms_adam_one with eps_rel = 1; on the matrix datasets: adam_curv_psi, same code path)
                       + round(b psi/2) importance rows per batch in the matrix shape
  6 ms_adam_one_v2     + the edge form of the curvature feed for K > 2 (on the matrix datasets: cc_curv_edge)
THIS FILE IS RUNG 2: the diagonal shape of the method on every dataset.
One tuned hyperparameter, lr; box centre 0.4. Development method (A4.2)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _ms_one_v2  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "imp_share": 0.0, "rrw": True, "burn": 32, "burn_div": 4, "burn_lr": 1.0, "burn_mult": 3.0,
         "second": "curv", "shape": "diag", "beta1": 0.9, "bias": True, "eps": 0.0, "schedule": "const",
         "clip": None, "gauge": True,
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 1.0,
         "imp_share_diag": 0.0}


def _matrix_shape(prob):
    return False


SPEC = {
    "name": "ms_l2_tablestat",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}},
    "fixed": FIXED,
    "default": None,
    "source": "ablation ladder of ms_adam_one_v2 (lineage merge_strict), rung 2; Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _ms_one_v2.run_one(prob, cfg, seed, rec, FIXED)
