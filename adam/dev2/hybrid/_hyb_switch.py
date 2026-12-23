"""Engine of hyb_switch (lineage hybrid, second round, label OTHER): a stochastic head, then a Newton tail.

Head: the method adam_curv_psi of the lineage design_adam_curv, through its stored engine _curv.py and its FIXED
options, both unchanged (this file imports them; nothing of that lineage is copied or edited). The head is stopped
by a proxy recorder as soon as `hswitch` passes of component gradients are spent (a free signal: the counter of the
problem), unless it has reached the stopping gap of the harness before.
Tail: the engine of hyb_grow2 (_hyb_grow_v5.py, unchanged) started at the head's iterate on all the rows: full
gradients (one pass each), a Newton step with the Hessian estimated block by block on importance-sampled rows,
Armijo test, no growth, no base memory (stages 0, hmem 0). Its first gradient costs one pass.
Rows per Hessian: phi * n per block of class pairs with phi = 1 when there is one block (K = 2: the exact Hessian
then costs one matrix pass, the price of the gradient next to it) and phi = 0.25 otherwise (the constant of
hyb_grow2). This rule was chosen on seeds 0 and 1 of w8a (K = 2), where phi = 0.25 needs 12 to 38 passes after the
switch and phi = 1 needs 5 to 6 (note of the lineage, Section 2.6).
Everything is counted by the problem's counters; the proxy only forwards to the recorder of the harness."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _curv  # noqa: E402   (stored engine of the lineage design_adam_curv)
import adam_curv_psi as _head  # noqa: E402   (its FIXED options and default rule)
import _hyb_grow_v5 as _tail  # noqa: E402


class _Proxy:
    """Forwards to the recorder of the harness and reports stop once h passes of gradients are spent."""

    def __init__(self, rec, prob, h):
        self.rec, self.prob, self.h = rec, prob, float(h)

    @property
    def stop(self):
        return self.rec.stop or self.prob.grads >= self.h * self.prob.n

    def after_update(self, W):
        self.rec.after_update(W)

    def room(self, c):
        return self.rec.room(c)

    def note_memory(self, x):
        self.rec.note_memory(x)


def tail_phi(prob):
    return 1.0 if prob.K == 2 else 0.25


def run_switch(prob, cfg, seed, rec):
    W = _curv.run_curv(prob, {"lr": float(cfg["lr"])}, seed, _Proxy(rec, prob, cfg["hswitch"]), _head.FIXED)
    if rec.stop:
        return W
    return _tail.run_grow(prob, {"stages": 0, "W0": W, "phi": tail_phi(prob), "hmem": 0.0}, seed, rec, None)
