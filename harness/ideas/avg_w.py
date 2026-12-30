"""avg_w: averages of the weights on top of a tuned rival (agent `avg`, night of 29-30 December 2026).

base = "muon" runs harness/ideas/rivals_muon.py, base = "adam" runs rivals_adam.py (Adam or schedule-free AdamW), with their own knobs (all are knobs here).
The point x the base hands to the recorder is replaced by an average of the base's points; the average costs no read (one or two axpy per step, counted
in seconds). Set the base's own `ema` to 0 to replace its EMA (av = "base" keeps the base's point as it is).
  av = "none"  x itself.
  av = "ema"   A <- A + a (x - A), a = max(1/t, 1/H), H = hp n / b steps (the EMA of rivals_muon / rivals_adam).
  av = "pema"  power-function EMA (Karras et al. 2024, "Analyzing and improving the training dynamics of diffusion models"): a = 1 - (1 - 1/t)^(gam + 1),
               i.e. weights ~ t^gam over the whole run: the window grows with t (relative width sigma_rel = sqrt((g+1)/((g+2)^2 (g+3)))).
  av = "tail"  uniform average of the points from s0 = (1 - f) T passes on (x before s0); T = the planned length (knob T, passes).
  av = "lawa"  LAWA (Kaddour 2022): mean of the last k checkpoints, one every `ev` passes (x before the first one).
  av = "dema"  lag-free double EMA (Brown's double exponential smoothing; control of agent `accel`): E1 <- E1 + a (x - E1), E2 <- E2 + a (E1 - E2),
               point E1 + g (E1 - E2), g = lag1 / (lag2 - lag1) from the time centroids (a as for "ema").
  av = "swa"   SWA (Izmailov et al. 2018): the base's schedule is replaced by: 1 until s0 = (1 - f) T passes, then cycles of `cyc` passes in which the
               step factor falls linearly from 1 to `lo`; the point is the uniform mean of the iterates at the ends of the cycles (x before the first end).
Extra memory: one copy (ema, pema, tail, swa), three (dema), k + 1 (lawa)."""
import importlib.util
import math
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def _load(stem):
    spec = importlib.util.spec_from_file_location("avg_base_" + stem, _HERE / f"{stem}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_MUON, _ADAM = _load("rivals_muon"), _load("rivals_adam")
_SCHED = {id(_MUON): _MUON.schedule, id(_ADAM): _ADAM.schedule}
KNOBS = dict(_ADAM.KNOBS, **_MUON.KNOBS)
KNOBS.update({"base": "muon", "av": "none", "hp": 1.0, "gam": 7.0, "f": 0.5, "T": 10.0, "k": 5, "ev": 0.2, "cyc": 0.5, "lo": 0.1})


class _Watch:
    def __init__(self, rec, prob, o):
        self._rec, self._p, self._o = rec, prob, o
        self.av, self.t = o["av"], 0
        self.H = max(1.0, o["hp"] * prob.n / max(int(o["b"]) or prob.b, 1))
        self.s0 = (1.0 - o["f"]) * o["T"]
        self.n = 0
        self.next = o["ev"]
        self.buf, self.S = [], None
        self.cycle = 0
        rec.note_memory({"dema": 4, "lawa": int(o["k"]) + 3}.get(self.av, 3) * prob.d)

    def __getattr__(self, name):
        return getattr(self._rec, name)

    def __call__(self, x):
        rec, av = self._rec, self.av
        if av in ("none", "base"):
            return rec(x)
        self.t += 1
        t = self.t
        if av == "ema" or av == "pema":
            if t == 1:
                self.A = x.copy()
            else:
                a = max(1.0 / t, 1.0 / self.H) if av == "ema" else 1.0 - (1.0 - 1.0 / t) ** (self._o["gam"] + 1.0)
                self.A += a * (x - self.A)
            return rec(self.A)
        if av == "dema":
            if t == 1:
                self.E1, self.E2, self.Y = x.copy(), x.copy(), np.empty_like(x)
                self.T1 = self.T2 = 1.0
            a = max(1.0 / t, 1.0 / self.H)
            self.E1 += a * (x - self.E1)
            self.E2 += a * (self.E1 - self.E2)
            self.T1 += a * (t - self.T1)
            self.T2 += a * (self.T1 - self.T2)
            g = (t - self.T1) / (self.T1 - self.T2) if self.T1 - self.T2 > 1e-12 else 0.0
            np.subtract(self.E1, self.E2, out=self.Y)
            self.Y *= g
            self.Y += self.E1
            return rec(self.Y)
        p = rec.passes()
        if av == "tail":
            if p < self.s0:
                return rec(x)
            self.n += 1
            if self.n == 1:
                self.A = x.copy()
            else:
                self.A += (x - self.A) / self.n
            return rec(self.A)
        if av == "lawa":
            if p >= self.next:
                self.next = p + self._o["ev"]
                c = x.copy()
                self.buf.append(c)
                self.S = c.copy() if self.S is None else self.S + c
                if len(self.buf) > int(self._o["k"]):
                    self.S -= self.buf.pop(0)
                self.A = self.S / len(self.buf)
            return rec(self.A if self.buf else x)
        if av == "swa":
            if p >= self.s0:
                c = int((p - self.s0) / self._o["cyc"])
                if c > self.cycle:                      # a cycle has just ended (the step factor is back at its top): take the iterate
                    self.cycle = c
                    self.n += 1
                    if self.n == 1:
                        self.A = x.copy()
                    else:
                        self.A += (x - self.A) / self.n
            return rec(self.A if self.n else x)
        raise ValueError("unknown av " + str(av))


def run(prob, o, seed, rec):
    base = _MUON if o["base"] == "muon" else _ADAM
    orig = _SCHED[id(base)]
    if o["av"] == "swa":
        s0, cyc, lo = (1.0 - o["f"]) * o["T"], o["cyc"], o["lo"]

        def sched(oo, passes):
            if passes < s0:
                return orig(oo, passes) if oo["sched"] != "const" else 1.0
            u = ((passes - s0) / cyc) % 1.0
            return (1.0 - u) + u * lo
        base.schedule = sched
    else:
        base.schedule = orig
    try:
        base.run(prob, o, seed, _Watch(rec, prob, o))
    finally:
        base.schedule = orig
