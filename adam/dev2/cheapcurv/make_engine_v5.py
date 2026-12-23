"""Builds adam/bench/methods/_cc_curv_v5.py from _cc_curv_v3.py: one more switch, `snr` (Adam's ratio of the squared
first moment to the second moment of the estimator, taken once in the basis where V = I, as a trust factor: the
ingredient `snr` of the engine `_amat.py`, lineage design_adam_matrix). Reads and writes files only."""
import os
here = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(here, "..", "adam", "bench", "methods")
src = open(os.path.join(M, "_cc_curv_v3.py")).read()


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)


rep("  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off.",
    "  snr        (version 5, `_cc_curv_v5.py`) 0: off. beta in (0, 1): matrix shapes; the direction N = P(V) m_hat is\n"
    "             multiplied by min(1, nu_m^2 / s_hat), nu_m^2 = <m_hat, P(V) m_hat> (for an exponent other than 1:\n"
    "             |P(V) m_hat|^2) and s_hat the bias-corrected exponential average, with memory beta, of the same\n"
    "             quantity for the estimator g_t. It is Adam's ratio m_hat^2 / v_hat taken once in the basis where\n"
    "             V = I: 1 when the estimator is steady over the memory of m, about (1 - beta1)/(1 + beta1) when it\n"
    "             is noise. Taken from `_amat.py` (lineage design_adam_matrix, switches beta2s and snr).\n"
    "  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off.")
rep('"rm_t0": 0.0, "rm_lr1": 1.0, "mult_psi": 0.0,', '"rm_t0": 0.0, "rm_lr1": 1.0, "mult_psi": 0.0, "snr": 0.0,')
rep("""    first_done = False                                 # the first permutation is complete
""", """    first_done = False                                 # the first permutation is complete
    snr_b, s_acc = float(o["snr"]), 0.0
""")
rep("""            N, nu = mom.apply(mh)
""", """            N, nu = mom.apply(mh)
            if snr_b > 0:
                nug = mom.apply(g)[1]
                s_acc = snr_b * s_acc + (1.0 - snr_b) * nug * nug
                s_hat = s_acc / (1.0 - snr_b ** t1)
                if s_hat > 0:
                    fac = min(1.0, nu * nu / s_hat)
                    N = N * fac
                    diag["snr_last"] = fac
                    diag["snr_min"] = min(diag.get("snr_min", 1.0), fac)
""")
src = src.replace("_cc_curv_v3:", "_cc_curv_v5:")
open(os.path.join(M, "_cc_curv_v5.py"), "w").write(src)
print("_cc_curv_v5.py bytes:", len(src))
