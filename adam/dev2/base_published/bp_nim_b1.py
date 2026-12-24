"""NIM (Rodomanov, Kropotov, ICML 2016), role published, as Algorithm 1 prints it: ONE row per iteration (page 7: "bigger mini-batches usually increase the number of
iterations needed for convergence"), empty start, unit step, cyclic order. No tuned number. The reading of A7.2 (passes do not depend on the batch size)
applies as for bp_dcd_lr. Engine _bp_nim2.py; charges as bp_nim. One Cholesky factorization per row: slow in seconds when (K - 1) d is large."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bp_nim2  # noqa: E402

SPEC = {
    "name": "bp_nim_b1",
    "hypers": {},
    "fixed": {"b": 1, "alpha": 1.0, "order": "cyclic over one random permutation", "solve": "Cholesky (exact)", "kd_max": _bp_nim2.KD_MAX},
    "default": lambda prob: {},
    "source": "Rodomanov, Kropotov, A Superlinearly-Convergent Proximal Newton-Type Method for the Optimization of Finite Sums, ICML 2016, PMLR 48: "
              "Algorithm 1 p. 4, Section 4.1 p. 5 (rendered pages read by audit_integ)",
    "needs_dense": True,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _bp_nim2.run(prob, {"b": 1}, seed, rec)
