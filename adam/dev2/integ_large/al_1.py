"""al_1: Adam with a table of residuals whose few heavy rows also keep their curvature, a second moment made of curvature, and the exact solution of each row's
own move; one dimensionless hyperparameter c.  STRICT form of Adam's three recurrences (m, V, W; V a matrix of side (K-1) d, or a Kronecker product above 512).

Dense data with d <= 4 b: engine _al_1.py (its first lines state the algorithm).  It continues sd_lean (lineage sparse_dual); what is new:
  own move   D = softmax(l - rho D) - T is solved exactly (Wright omega function), not by one Newton step from D = 0;
  rows       the sensitivity of a row (law of the extra rows, rho) is measured by the change of its logits per unit of travel, not only by |x_i|^2;
  heavy rows (kappa_i q_i above three times the mean) keep one curvature weight per pair of classes, so that the table predicts the change of their residual;
             every (row, pair) payment is charged as a matrix pass / n;
  V          is fed by rows already visited only (no gradient is computed for it after the start), every quarter of a pass, max(2 b, (1 + psi) (K-1) d) rows;
  step       lr = min(c b / tr(V P), 1 / max eig(V P));  exponent 1 - psi/3 instead of 1 - psi/2.
  Default c = 0.12, adjusted on the seeds 0 to 7 of eight stage A datasets.
  Few rows, n <= 20 (K-1) d with (K-1) d <= 1024: every row keeps its curvature (a second-order table), V stays a full matrix, and the trace in the step law
             counts the rows without stored curvature only, so that lr = 1 / max eig(V P) once the rows are paid.  The limit 20 lies between the
             stage P problems at n/((K-1)d) <= 8, where paying every row is 1.4 to 5 times faster, and px_shuttle2k at 37, where it is 1.7 times slower.
Sparse data, or d > 4 b: the diagonal shape of sd_lean, unchanged (c = 1.5)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _al_1  # noqa: E402
import _sd_gate3  # noqa: E402

DMAX_MULT = 4.0
FIXED = {k: v for k, v in _al_1.DEF.items() if k != "c"}
DIAG = {"estimator": "visit", "second": "curv", "own": 1.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.5, "bias": True,
        "eps": 0.0, "schedule": "const", "gauge": True}


FEW = {"heavy": 1e-6, "ltr": True, "kron": 1024}


def _few_rows(prob):
    side = (prob.K - 1) * prob.d
    return side <= 1024 and prob.n <= 20 * side


def _matrix_shape(prob):
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.12 if _matrix_shape(prob) else 1.5


SPEC = {
    "name": "al_1",
    "hypers": {"c": {"center": _center, "kind": "log"}},
    "fixed": dict(FIXED, dmax_mult=DMAX_MULT, few_rows=FEW, rows_per_unknown=20, diag=DIAG),
    "default": lambda prob: {"c": _center(prob)},
    "source": "lineage integ_large (paper/adam/notes/v3_integ_large.md) on sd_lean (lineage sparse_dual) and the second-order "
              "table of the lineage smalln; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    if _matrix_shape(prob):
        return _al_1.run_al(prob, cfg, seed, rec, dict(FIXED, **FEW) if _few_rows(prob) else FIXED)
    c = {k: v for k, v in cfg.items() if k != "c"}
    return _sd_gate3.run_diag(prob, dict(c, lr=_sd_gate3.step_rule(prob, float(cfg["c"]))), seed, rec, DIAG)
