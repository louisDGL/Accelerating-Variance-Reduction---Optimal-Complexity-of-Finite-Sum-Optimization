"""Check that the module reproduces the two base methods (run inside a cluster job, from the root of the private copy):
adam_curv_psi (order "strat" of _curv.py) against _smp_curv with law mix/curv/psi/balance, and adam_visit (est
"visit" of _tas.py) against _smp_tas with law "rrw". Prints the largest difference of the recorded gaps and of the
final iterates."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, _curv, _smp_curv, _tas, _smp_tas, adam_curv_psi, adam_visit

def one(prob, fn, seed, passes):
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    W = fn(rec, seed)
    rec.finish()
    return W, np.array([p[2] for p in rec.points]), prob.grads / prob.n, prob.matrix

for ds, passes in (("mushrooms", 12), ("shuttle", 6), ("rcv1", 4)):
    prob = core.load_problem(ds, "main", "scaled"); prob.b = 128
    for seed in (0, 1):
        if not prob.sparse:
            lr = {"mushrooms": 0.6168843301631763, "shuttle": 1.2337686603263527}[ds]
            a = one(prob, lambda rec, s: _curv.run_curv(prob, {"lr": lr}, s, rec, adam_curv_psi.FIXED), seed, passes)
            cfg = {"lr": lr, "_order": "law", "_law": dict(law="mix", score="curv", share=0.5, share_rule="psi")}
            b = one(prob, lambda rec, s: _smp_curv.run_curv(prob, cfg, s, rec, adam_curv_psi.FIXED), seed, passes)
            print(ds, seed, "curv: b_imp", _smp_curv.LAST.get("law_b_imp"), "max |W - W'|", float(np.abs(a[0] - b[0]).max()),
                  "max |W|", float(np.abs(a[0]).max()), "gaps equal", bool(np.array_equal(a[1], b[1])), "passes", a[2], b[2], "matrix", a[3], b[3])
        cfgv = {"lr": 0.4, "eps_rel": 1.0}
        a = one(prob, lambda rec, s: _tas.run_tas(prob, cfgv, s, rec, adam_visit.FIXED), seed, passes)
        cfg = dict(cfgv, _est="law", _law=dict(law="rrw"))
        b = one(prob, lambda rec, s: _smp_tas.run_tas(prob, cfg, s, rec, dict(adam_visit.FIXED, law=None)), seed, passes)
        print(ds, seed, "tas: max |W - W'|", float(np.abs(a[0] - b[0]).max()), "max |W|", float(np.abs(a[0]).max()),
              "gaps equal", bool(np.array_equal(a[1], b[1])), "passes", a[2], b[2])
