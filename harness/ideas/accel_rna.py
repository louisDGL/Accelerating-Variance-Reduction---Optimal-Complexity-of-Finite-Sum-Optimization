"""accel_rna: regularized nonlinear acceleration (RNA: Scieur, d'Aspremont and Bach 2016; online form for deep nets: Scieur et al. 2018) on top of a tuned rival.

base = "muon" runs harness/ideas/rivals_muon.py, base = "adam" runs rivals_adam.py, with their own knobs (all of them are knobs here). The point x the base hands to
the recorder is watched: every `ev` passes a copy is stored; with k + 1 stored points x_0 .. x_k, residuals r_i = x_{i+1} - x_i (i = 0 .. k-1), G = R R^T / |R R^T|_2,
z = (G + lam I)^{-1} 1, c = z / sum(z), x_e = sum_i c_i x_{i+1}  (lam -> infinity gives the uniform average of x_1 .. x_k).
mode 1 (online): when `chk` > 0, the loss at x_e and at x on `chk` rows drawn at random (each row read twice, both charged) decides; if x_e is lower (or chk = 0),
  x <- x + al (x_e - x) IN PLACE (for Muon / Adam without EMA x is the iterate itself, momenta kept; with an EMA, x is the average; for schedule-free Adam, x is
  its averaged sequence) after each try (taken or not) the window restarts at the current point.
mode 2 (offline): the base runs unchanged; the recorded point is x_e of the last window (sliding, recomputed at each stored point), like an EMA: no read.
mode 3 (a control, not RNA): the recorded point is a lag-free average of the base's points, Brown's double exponential smoothing: E1 <- E1 + a (x - E1),
  E2 <- E2 + a (E1 - E2) at every step, a = max(1/t, 1/(hp n / b)), recorded point E1 + dg g (E1 - E2), g = lag1 / (lag2 - lag1) from the time centroids of the two averages (g = 1 for a constant a: DEMA; dg = 1 removes the
  lag of a linear drift exactly, dg = 0 gives the EMA of rivals_muon); no read.
mode 0: the base alone (same code path, for timing).
Extra memory: (k + 1) copies of the weights."""
import importlib.util
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def _load(stem):
    spec = importlib.util.spec_from_file_location("accel_base_" + stem, _HERE / f"{stem}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_MUON, _ADAM = _load("rivals_muon"), _load("rivals_adam")
KNOBS = dict(_ADAM.KNOBS, **_MUON.KNOBS)
KNOBS.update({"base": "muon", "mode": 1, "k": 5, "ev": 0.2, "lam": 1e-4, "chk": 256, "al": 1.0, "start": 0.0, "hp": 1.0, "dg": 1.0})


class _Watch:
    def __init__(self, rec, prob, o, seed):
        self._rec, self._p, self._o = rec, prob, o
        self.k, self.ev, self.lam, self.chk, self.al = int(o["k"]), float(o["ev"]), float(o["lam"]), int(o["chk"]), float(o["al"])
        self.mode, self.start = int(o["mode"]), float(o["start"])
        self.X, self.next, self.cur = [], self.start, None
        self.draw = np.random.default_rng(np.random.SeedSequence([seed, 9177]))
        self.tried = self.taken = self.t = 0
        rec.note_memory((self.k + 4) * prob.d)

    def __getattr__(self, name):
        return getattr(self._rec, name)

    def _extra(self):
        X = self.X
        R = np.stack([b - a for a, b in zip(X, X[1:])])
        G = R @ R.T
        G /= max(np.linalg.norm(G, 2), 1e-300)
        try:
            z = np.linalg.solve(G + self.lam * np.eye(len(G)), np.ones(len(G)))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(z).all() or abs(z.sum()) < 1e-300:
            return None
        c = z / z.sum()
        return np.tensordot(c, np.stack(X[1:]), axes=1)

    def __call__(self, x):
        rec = self._rec
        if self.mode == 3:
            self.t += 1
            if self.t == 1:
                self.E1, self.E2, self.Y = x.copy(), x.copy(), np.empty_like(x)
                self.H = max(1.0, self._o["hp"] * self._p.n / max(int(self._o["b"]), 1))
                self.T1 = self.T2 = 1.0
            a = max(1.0 / self.t, 1.0 / self.H)
            self.E1 += a * (x - self.E1)
            self.E2 += a * (self.E1 - self.E2)
            self.T1 += a * (self.t - self.T1)                          # time centroids of the two averages: their lags behind a linear drift
            self.T2 += a * (self.T1 - self.T2)
            g = (self.t - self.T1) / max(self.T1 - self.T2, 1e-12) if self.T1 - self.T2 > 1e-12 else 0.0
            np.subtract(self.E1, self.E2, out=self.Y)
            self.Y *= self._o["dg"] * g
            self.Y += self.E1
            return rec(self.Y)
        if self.mode and rec.passes() >= self.next:
            self.next = rec.passes() + self.ev
            self.X.append(x.copy())
            if len(self.X) == self.k + 1:
                e = self._extra()
                if self.mode == 2:
                    self.cur = e
                    self.X.pop(0)
                else:
                    ok = e is not None and np.isfinite(e).all()
                    if ok and self.chk > 0:
                        idx = self.draw.choice(self._p.n, min(self.chk, self._p.n), replace=False)
                        ok = self._p.loss(e, idx) < self._p.loss(x, idx)
                    self.tried += 1
                    if ok:
                        self.taken += 1
                        x += self.al * (e - x)
                    self.X = [x.copy()]
                    rec.log(tried=self.tried, taken=self.taken)
        if self.mode == 2 and self.cur is not None:
            return rec(self.cur)
        return rec(x)


def run(prob, o, seed, rec):
    base = _MUON if o["base"] == "muon" else _ADAM
    base.run(prob, o, seed, _Watch(rec, prob, o, seed))
