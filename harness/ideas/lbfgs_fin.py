"""lbfgs_fin: full-batch L-BFGS (Liu and Nocedal 1989; scipy's L-BFGS-B without bounds, More-Thuente line search with strong Wolfe conditions), alone or as a
FINISHER after a first phase of a tuned rival (schedule-free Adam or Adam from rivals_adam, Muon / mN8 from rivals_muon).

pstem = "none": L-BFGS from the start.  Otherwise the rival `pstem` runs with the knobs `pre` (a JSON string) for T passes, then L-BFGS starts from the point
the rival returns (the schedule-free / EMA point when the rival returns one).  L-BFGS: memory `mem` pairs, every function and gradient evaluation of the line
search is a full pass over the n rows (charged by loss_grad).  When scipy stops (line search failure near the precision of the floats), it restarts with an
empty memory, at most `restarts` times.  Every accepted iterate goes to the recorder.

  minimize f(w) = mean loss + (1e-4 / 2) |w|^2;  d_k = -H_k g_k (two-loop recursion, H_0 = s'y / y'y);  w_{k+1} = w_k + a_k d_k, a_k strong Wolfe (c1 = 1e-3 in
  scipy's ftol of the line search, c2 = .9)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

KNOBS = {"pstem": "none", "pre": "{}", "T": 0.0, "mem": 20, "restarts": 5, "maxls": 20}


class _Done(Exception):
    pass


class _Pre:
    """The recorder seen by the first phase: forwards every update and answers True at T passes."""

    def __init__(self, rec, T):
        self.rec, self.T, self.w, self.over = rec, T, None, False
        self.passes, self.note_memory, self.log, self.room = rec.passes, rec.note_memory, rec.log, rec.room
        self.budget = getattr(rec, "budget", None)

    def __call__(self, w):
        self.w = w
        if self.rec(w):
            self.over = True
            return True
        return self.rec.passes() >= self.T

    after_update = __call__


def _module(stem):
    f = Path(__file__).resolve().parent / f"{stem}.py"
    spec = importlib.util.spec_from_file_location("lbfgs_pre_" + stem, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(prob, o, seed, rec):
    w = prob.start(seed)
    if o["pstem"] != "none" and o["T"] > 0:
        mod = _module(o["pstem"])
        k = dict(mod.KNOBS, **json.loads(o["pre"]))
        pre = _Pre(rec, o["T"])
        mod.run(prob, k, seed, pre)
        if pre.over:
            return
        w = np.array(pre.w, dtype=float)
    rec.note_memory((2 * int(o["mem"]) + 3) * w.size)

    cnt = [0, 0]                                                              # iterations, evaluations of the L-BFGS phase

    def fg(x):
        cnt[1] += 1
        v, g = prob.loss_grad(x, None)
        return v, g

    def cb(x):
        cnt[0] += 1
        rec.log(it=cnt[0], ev=cnt[1])
        if rec(x):
            raise _Done
    last = None
    for _ in range(int(o["restarts"]) + 1):
        try:
            r = minimize(fg, w, jac=True, method="L-BFGS-B", callback=cb,
                         options=dict(maxcor=int(o["mem"]), maxiter=10 ** 7, maxfun=10 ** 7, ftol=0.0, gtol=0.0, maxls=int(o["maxls"])))
        except _Done:
            return
        w = r.x
        if last is not None and r.fun >= last:
            break
        last = r.fun
        if rec(w):
            return
