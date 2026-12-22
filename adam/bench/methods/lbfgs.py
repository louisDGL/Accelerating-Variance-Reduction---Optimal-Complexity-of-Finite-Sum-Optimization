"""Full-batch L-BFGS (scipy's L-BFGS-B without bounds), a full-batch reference of the benchmark (protocol, Section 6,
item 10).

scipy.optimize.minimize(method="L-BFGS-B") is fed by the counted primitives: every function-gradient evaluation is
one pass (n component gradients): newton_cg.full_value_residuals, the helper that plays the role of the counted
primitive missing from the core (exact loss and residuals from one product X W^T, charged n like
prob.full_residuals; see newton_cg.py), then the gradient by prob.full_backproject. The iterate is handed to the
recorder after every iteration of L-BFGS-B (the callback is called when the line search has accepted a new iterate,
task NEW_X), with all the evaluations made so far charged, line-search trials included; before each evaluation the
run stops if the budget has no room for one more pass, and it stops when the recorder says so. The trajectory is
that of scipy's L-BFGS-B on the harness's own value_and_grad, bit for bit (adam/bench/tests/test_fullbatch.py).

Parameters: memory m (scipy option maxcor; scipy's default 10), maxls = 20 (scipy's default), the line search of
L-BFGS-B (Fortran code of Zhu, Byrd, Lu, Nocedal 1997 with the 2011 remark of Morales and Nocedal, as shipped in
scipy 1.9.3). The stopping tests of scipy (ftol, gtol) are disabled (set to 0): the harness stops the run at the
budget or at the target, as for every method; scipy may still stop by itself when its line search can make no
progress (rounding level).
Tuned track: the protocol's "the tuned track tries the two memories" cannot be expressed in the harness (it has no
discrete-choice hyperparameter, and a method cannot see the objective to choose). Therefore: the tuned track
(cfg {}) runs m = 30 and the default track runs m = 10 (scipy's default); the L-BFGS line of the tuned table is the
better of the two stored tracks by passes to 1e-6. L-BFGS does not use the seed, so this equals a selection on the
tuning seeds. Any m can be run with --cfg '{"m": 17}'."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton_cg  # noqa: E402  (full_value_residuals)

M_TUNED, M_DEFAULT, MAXLS = 30, 10, 20


class _Stop(Exception):
    pass


def lbfgs_loop(prob, rec, m):
    from scipy.optimize import minimize
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    # scipy's workspace (2mN + 5N + 11m^2 + 8m floats, N = Kd; see _lbfgsb_py.py) plus the residuals of a pass
    N = K * d
    rec.note_memory(2 * m * N + 5 * N + 11 * m * m + 8 * m + n * K)

    def fg(flat):
        if rec.stop or not rec.room(n):
            raise _Stop
        W = flat.reshape(K, d)
        F, R = newton_cg.full_value_residuals(prob, W)
        G = prob.full_backproject(R) / n + lam * W
        return F, G.ravel()

    def callback(xk):
        rec.after_update(xk.reshape(K, d))
        if rec.stop:
            raise _Stop

    try:
        minimize(fg, np.zeros(N), jac=True, method="L-BFGS-B", callback=callback,
                 options={"maxcor": int(m), "maxls": MAXLS, "ftol": 0.0, "gtol": 0.0,
                          "maxiter": 10 ** 9, "maxfun": 10 ** 9})
    except _Stop:
        pass


SPEC = {
    "name": "lbfgs",
    "hypers": {},                                 # see the docstring: tuned track m = 30, default track m = 10
    "fixed": {"m_tuned_track": M_TUNED, "m_default_track": M_DEFAULT, "maxls": MAXLS, "ftol": 0.0, "gtol": 0.0,
              "implementation": "scipy.optimize L-BFGS-B, no bounds"},
    "default": lambda prob: {"m": M_DEFAULT},
    "source": "scipy 1.9.3 L-BFGS-B (Byrd, Lu, Nocedal 1995; Zhu, Byrd, Lu, Nocedal 1997; Morales, Nocedal 2011: "
              "papers not on arXiv, not opened); options and defaults (maxcor 10, maxls 20) and references read in the "
              "docstring and source of the installed scipy/optimize/_lbfgsb_py.py",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    lbfgs_loop(prob, rec, cfg.get("m", M_TUNED))
