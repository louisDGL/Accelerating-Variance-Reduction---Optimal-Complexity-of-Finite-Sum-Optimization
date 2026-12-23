"""Builds adam/bench/methods/_cc_curv_v4.py from _cc_curv_v3.py (diagnosis switches only: what a feed of V brings).
Reads and writes files only."""
import os
here = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(here, "..", "adam", "bench", "methods")
src = open(os.path.join(M, "_cc_curv_v3.py")).read()


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)


rep("  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off.",
    "  freeze_after, lazy_rows   (version 4, `_cc_curv_v4.py`, diagnosis) freeze_after = P > 0: from P passes on, every\n"
    "             scheduled feed of V is skipped (V frozen). lazy_rows True: a skipped feed (by lazy_tol or by\n"
    "             freeze_after) still recomputes its curvature rows at the current iterate and writes them in the\n"
    "             table (gradients charged), without any Gram matrix: it separates what a feed brings to V from\n"
    "             what it brings to the table.\n"
    "  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off.")
rep('"rm_t0": 0.0, "rm_lr1": 1.0, "mult_psi": 0.0,', '"rm_t0": 0.0, "rm_lr1": 1.0, "mult_psi": 0.0, "freeze_after": 0.0, "lazy_rows": False,')
rep("""                skip = drift < lazy_tol
""", """                skip = drift < lazy_tol
            if float(o["freeze_after"]) > 0 and t > 0 and prob.grads / n >= float(o["freeze_after"]):
                skip = True
            nogram = False
            if skip and o["lazy_rows"] and table and not in_burn and o["curv_rows"] == "fresh":
                skip, nogram = False, True
""")
rep("""                            set_floor()
                            mom.feed(rows, Pr, wts)
""", """                            if nogram:
                                diag["nogram"] = diag.get("nogram", 0) + 1
                            else:
                                set_floor()
                                mom.feed(rows, Pr, wts)
""")
src = src.replace("_cc_curv_v3:", "_cc_curv_v4:")
open(os.path.join(M, "_cc_curv_v4.py"), "w").write(src)
print("_cc_curv_v4.py bytes:", len(src))
