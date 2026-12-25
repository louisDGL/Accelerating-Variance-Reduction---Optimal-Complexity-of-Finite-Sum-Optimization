"""Minibatch Adam with a tuned step schedule: the loop of adam.py (Kingma and Ba, arXiv:1412.6980v9, Algorithm 1; beta1 = 0.9,
beta2 = 0.999, eps = 1e-8; the minibatch gradient of F, ridge term included), where only the schedule, the order of the rows and the
AMSGrad maximum are options. Two tuned hyperparameters: the initial step lr and one parameter of the schedule. Purpose: measure whether
well-scheduled Adam reaches relative gaps of 1e-6 and 1e-9 (the protocol had restricted adam.py to 1e-3).

p = passes already made = t b / n:
    exp   lr q^p                               q: centre 0.85, scanned through 1 - q (box of the protocol, A1.6 c)
    inv   lr / (1 + p / t0)                    t0 in passes: centre 4, ratio 4 (adam.py is t0 = 1, a coarse point)
    cos   lr (1 + cos(pi min(p / T, 1))) / 2   T in passes: centre 40, ratio 2, at most 100 (the budget); the run ends at p = T
Box of lr: centre 0.02, ratio 4. The centre is NOT Adam's default 1e-3: it is about the geometric middle of the steps selected for
adam.py on the 13 datasets (0.0018 to 0.39), a choice made after seeing them, in favour of Adam."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
SECOND = {"exp": ("q", {"center": 0.85, "kind": "log1m"}), "inv": ("t0", {"center": 4.0, "kind": "log"}),
          "cos": ("T", {"center": 40.0, "kind": "log", "ratio": 2.0})}
SECOND_DEFAULT = {"exp": 0.85, "inv": 1.0, "cos": 100.0}


def spec(name, schedule, order="iid", amsgrad=False):
    key, box = SECOND[schedule]
    return {"name": name, "hypers": {"lr": {"center": 0.02, "kind": "log"}, key: box},
            "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "schedule": schedule, "order": order, "amsgrad": amsgrad},
            "default": lambda prob: {"lr": 1e-3, key: SECOND_DEFAULT[schedule]},
            "source": "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1; schedules of the fairness study (_adam_fair.py)",
            "needs_dense": False, "targets": [1e-3, 1e-6, 1e-9]}


def run(prob, cfg, seed, rec, schedule, order="iid", amsgrad=False):
    n, b, lam = prob.n, prob.b, prob.lam
    lr0 = float(cfg["lr"])
    pass_ = n / b                                       # updates per pass
    if schedule == "exp":
        q = float(cfg["q"])
    elif schedule == "inv":
        t0 = float(cfg["t0"]) * pass_
    else:
        T = min(float(cfg["T"]), float(core.BUDGET)) * pass_
    W = np.zeros((prob.K, prob.d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    vmax = np.zeros_like(W) if amsgrad else None
    rec.note_memory((3 if amsgrad else 2) * W.size)
    stream = core.batches(prob, seed, b, order)
    t = 0
    while not rec.stop and rec.room(b):
        if schedule == "exp":
            lr = lr0 * q ** (t / pass_)
        elif schedule == "inv":
            lr = lr0 / (1.0 + t / t0)
        else:
            if t >= T:
                break
            lr = lr0 * 0.5 * (1.0 + math.cos(math.pi * t / T))
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        t += 1
        m *= BETA1
        m += (1 - BETA1) * g
        v *= BETA2
        v += (1 - BETA2) * g * g
        if amsgrad:                                     # torch.optim.Adam(amsgrad=True): maximum of v, bias correction afterwards
            np.maximum(vmax, v, out=vmax)
        W -= lr * (m / (1 - BETA1 ** t)) / (np.sqrt((vmax if amsgrad else v) / (1 - BETA2 ** t)) + EPS)
        rec.after_update(W)
    return W
