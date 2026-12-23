"""Honesty requirement (a) of the label "strict" for the two engines of the lineage: the documented settings
_smp_curv.ADAM and _smp_tas.PLAIN against adam/bench/methods/adam.py (same iterates), and the two method files
against their abl.py equivalents. Run inside a cluster job from the root of the private copy."""
import importlib.util, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, _smp_curv, _smp_tas, adam, smp_curv_pmax, smp_visit_mix, adam_visit, adam_curv_psi

class Rec(core.Recorder):
    keep, kept = 0, None
    def after_update(self, W):
        super().after_update(W)
        if self.updates == self.keep:
            self.kept = W.copy(); self.stop = True

def one(prob, fn, cfg, seed, updates):
    rec = Rec(prob, budget=100, stop_gap=0.0); rec.keep = updates
    with np.errstate(all="ignore"):
        fn(prob, cfg, seed, rec)
    rec.finish()
    return rec.kept, prob.grads

for ds in ("mushrooms", "rcv1"):
    prob = core.load_problem(ds); prob.b = 128
    U, cfg = 600, {"lr": 0.02}
    Wa, ca = one(prob, adam.run, cfg, 3, U)
    Wt, ct = one(prob, lambda p, c, s, r: _smp_tas.run_tas(p, c, s, r, _smp_tas.PLAIN), cfg, 3, U)
    print(f"{ds}: _smp_tas.PLAIN vs adam.py, seed 3, {U} updates: max |W - W_adam| = {np.abs(Wa - Wt).max():.3e} (max |W_adam| = {np.abs(Wa).max():.3e}), gradients {ca:g} and {ct:g}")
    if not prob.sparse:
        Wc, cc = one(prob, lambda p, c, s, r: _smp_curv.run_curv(p, c, s, r, _smp_curv.ADAM), cfg, 3, U)
        print(f"{ds}: _smp_curv.ADAM vs adam.py, seed 3, {U} updates: max |W - W_adam| = {np.abs(Wa - Wc).max():.3e}, gradients {ca:g} and {cc:g}")
        W1, _ = one(prob, smp_curv_pmax.run, {"lr": 0.3}, 3, 300)
        print(f"{ds}: smp_curv_pmax runs, 300 updates, b_imp {_smp_curv.LAST.get('law_b_imp')}, max |W| {np.abs(W1).max():.3e}")
    cfgv = {"lr": 0.4, "eps_rel": 1.0}
    W2, _ = one(prob, smp_visit_mix.run, cfgv, 3, 300)
    W3, _ = one(prob, adam_visit.run, cfgv, 3, 300)
    print(f"{ds}: smp_visit_mix vs adam_visit, 300 updates: max |W - W'| = {np.abs(W2 - W3).max():.3e} (0 expected when psi = 0: rows of equal norm), max |W| {np.abs(W3).max():.3e}")
