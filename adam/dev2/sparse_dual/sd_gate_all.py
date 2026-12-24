"""sd_gate_all (second round, lineage sparse_dual, label strict): acc_ms_gate with a new DIAGONAL shape, in which the influence
of each row on its own residual is treated implicitly, as dual coordinate methods do. Engine: _sd_gate.py.

SHAPE RULE (that of ms_adam_one_v2 and acc_ms_gate): matrix second moment when the data are dense and d <= 4 b,
diagonal otherwise (sparse data, or many features).

DIAGONAL SHAPE (this lineage; text and derivation: the string DIAG_DOC of the engine):
    p_i = softmax(W_t x_i), T_i the table entry, for the next rows i of a fresh permutation (u_t rows not yet visited)
    rho_i = lr (u_t/n)(1/|B_t|) pbar_t |x_i|^2     how far this step moves the row's own logits per unit of residual
    D_i = (I + rho_i (diag p_i - p_i p_i^T))^(-1) (p_i - T_i)              closed form (diagonal plus rank one)
    g_t = Gbar + lam W_t + (u_t/n)(1/|B_t|) sum_i D_i x_i^T;    T_i <- T_i + D_i;  Gbar follows
    m_t = 0.9 m_{t-1} + 0.1 g_t;   V_t = 0.5 V_{t-1} + 0.5 S_t;   W_{t+1} = W_t - lr m^_t / sqrt(V^_t + lam)
S_t: the diagonal of the second moment of the per-sample gradient with the label drawn from the model (= diagonal of the
Hessian of the loss) at the table points: exact and free. pbar_t: the curvature-weighted mean of x_i^T P_t x_i/|x_i|^2
(P_t the preconditioner), free. No burn-in, no eps, no importance rows. The three recurrences of Adam, its beta1 = 0.9,
its exponent 1/2 and its bias corrections are kept; not Adam's: g_t, S_t, lam in place of eps, the gauge projection.
Without the damping (rho_i = 0) this is the diagonal shape of msi_half_v2 (lineage merge_simple). Every quantity is read
from rows already loaded and charged: passes only, no matrix pass.

MATRIX SHAPE: acc_ms_gate with the same implicit own-row residual (the weight of row i in g_t is that of its
estimator, pbar the trace ratio tr(V (V + lam)^-p)/tr V at the last factorization); own = 0 gives acc_ms_gate.

ONE tuned hyperparameter: lr. Centre of the log box: matrix shape 0.1; diagonal shape the step rule
    lr = 1.5 b / (pbar_0 mean |x|^2)     (a row of mean norm has rho = 1.5 at the first batch of a pass, W_0 = 0),
which is also the default of the diagonal shape. Default of the matrix shape: 0.09 * 2^psi (acc_ms_gate).
Constants added by this lineage: the 1.5 of the step rule, chosen on rcv1, realsim (seeds 0 to 3) and mnist (seeds 0,
1): ADJUSTED ON THESE DATASETS (1 to 2 give the same passes within one checkpoint on rcv1 and realsim). The factor of
rho is 1 (derived: the influence through the step being made), not adjusted. Plain minibatch Adam: the setting
_sd_gate.DIAG_PLAIN_ADAM of the diagonal shape and _sd_gate.ADAM of the other one (same iterates as adam.py).
The other constants: see acc_ms_gate.py. Every figure on the stage A datasets is a development result."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _sd_gate  # noqa: E402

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
         "own": 1.0}
DIAG = {"estimator": "visit", "second": "curv", "own": 1.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.5, "bias": True,
        "eps": 0.0, "schedule": "const", "gauge": True}


def _matrix_shape(prob):
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.1 if _matrix_shape(prob) else _sd_gate.step_rule(prob, 1.5)


def _default(prob):
    if not _matrix_shape(prob):
        return {"lr": _sd_gate.step_rule(prob, 1.5)}
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.09 * 2.0 ** psi}


SPEC = {
    "name": "sd_gate_all",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": dict(FIXED, diag=DIAG),
    "default": _default,
    "source": "lineage sparse_dual (paper/adam/notes/v3_sparse_dual.md) on acc_ms_gate (lineage accel) and "
              "ms_adam_one_v2 (merge_strict); implicit own-row step: the one-dimensional problem of dual coordinate "
              "methods as implemented in _bp_mbsdca.py; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    if _matrix_shape(prob):
        return _sd_gate.run_one(prob, cfg, seed, rec, FIXED)
    return _sd_gate.run_diag(prob, cfg, seed, rec, DIAG)
