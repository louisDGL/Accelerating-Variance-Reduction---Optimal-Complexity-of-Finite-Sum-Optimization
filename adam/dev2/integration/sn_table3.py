"""sn_table3 (lineage smalln, development): acc_ms_gate, except when a pass has few updates, where the variance-reduced
gradient AND the second moment come from a SECOND-ORDER TABLE.

The rule. Dense data, (K-1) d <= 1024 and n <= 150 b: the second-order table (`run_matrix` of the engine _sn_gate.py).
Everything else: acc_ms_gate of the lineage accel, unchanged (same iterates and same charges, checked on ijcnn1, rcv1).
Among the thirteen counted datasets the rule selects mushrooms, phishing and protein (63, 86 and 139 updates per pass);
every threshold between 139 b and 340 b selects the same three, so the value 150 is not identified by them.

The second-order table. For every row: residual r_i, log-probabilities l_i of the last visit, curvature C_i (one weight
per class pair). It predicts the residual at any W, r_i + C_i (W x_i - l_i), and the mean prediction needs no data:
    T(W) = Gbar + theta (H[W] - c),   H = (1/n) sum_i C_i (x) x_i x_i^T,   c = (1/n) sum_i (C_i l_i) x_i^T
    g_t = T(W_t) + lam W_t + (u_t/n) mean over the batch of (true residual - predicted residual) x_i^T
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,        beta1 = 0.5, bias corrected
    V_t = beta2 V_{t-1} + (1 - beta2) H_t,        beta2 = 0.5 per refresh (at most about 20 refreshes per pass)
    W_{t+1} = W_t - eta_t (V_t + lam I)^(-1) m_t, eta_t = lr, shortened by a radius on the logits (rms at most
                                                  3 sqrt(K-1) per pass)

What is kept of Adam in that regime and what is not. Kept: the three recurrences, both moments accumulated. Changed: the
gradient estimator; V is fed by the model curvature of the table and not by g g^T; it is a D x D matrix; the exponent is
1 and not 1/2; lam I stands for epsilon; the radius. With beta1 = beta2 = 0, theta = 1 and an exact table this would be
an incremental Newton method: the regime owes its speed to that, not to the averages. Plain minibatch Adam is obtained
by run_small with max_updates = 0 and the gate options _sn_gate.ADAM, that is by the OTHER branch (compared with adam.py
on phishing: 3e-16); `run_matrix` itself has no such switch.

Constants of the regime (the same on all datasets; ADJUSTED on seeds 0 to 3 of small subsamples of the counted datasets
and of mushrooms, phishing, protein): beta1, beta2, tol 0.3 (a pair of a row is paid when its curvature moved by 30 %),
e0 0.1, s0 4 (4 d rows for the curvature at W = 0), imp 0.25 (share of the batch, times psi, that refreshes the rows of
large curvature x norm^2), radius 3 sqrt(K-1), at most min(1, (K-1)/2) paid items per computed row (above that,
unbiased thresholded sampling of the changes). One tuned hyperparameter: lr, the registered box centred
at 0.2 (regime), 0.1 or 0.4. On mushrooms the new branch is slower than acc_ms_gate (ten seeds: 8.4 against 7.3).

Charges: residuals, one gradient per row; every changed pair item, 1/n matrix pass through prob.weighted_gram (the
initial curvature included). Memory n (2 K + K (K-1)/2) + 3 D^2. Not a published method. Development code.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _sn_gate  # noqa: E402

TABLE = {"dmax": 1024, "max_updates": 150, "beta1": 0.5, "beta2": 0.5, "taylor": True, "theta": True, "s0": 4.0,
         "tol": 0.3, "e0": 0.1, "frac": 0.5, "imp": 0.25, "trav": 3.0, "per_class": True}
DMAX_MULT = 4.0
GATE = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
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
         "gate": True}


FIXED = {"table": TABLE, "gate": GATE}


def _small(prob):
    return _sn_gate.small(prob, TABLE)


def _matrix_shape(prob):
    """The shape rule of acc_ms_gate: a matrix second moment iff the data are dense and d <= 4 b."""
    return (not prob.sparse) and prob.d <= DMAX_MULT * prob.b


def _center(prob):
    return 0.2 if _small(prob) else 0.1 if _matrix_shape(prob) else 0.4


def _default(prob):
    """Few updates per pass: lr = 0.25. Otherwise the default rule of acc_ms_gate: 0.09 * 2^psi (matrix shape), 0.4."""
    if _small(prob):
        return {"lr": 0.25}
    if not _matrix_shape(prob):
        return {"lr": 0.4}
    return {"lr": 0.09 * 2.0 ** _sn_gate.psi_of(prob.feature_stats()[0])}


SPEC = {
    "name": "sn_table3",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 7), lineage smalln: the second-order "
              "table when a pass has few updates, the method acc_ms_gate of the lineage accel elsewhere (itself "
              "ms_adam_one_v2 of merge_strict with a gate); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (as cited "
              "by adam.py, not reopened by this lineage)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _sn_gate.run_small(prob, cfg, seed, rec, TABLE, GATE)
