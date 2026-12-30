"""accel_diag: accel_rna with diagnostics of the RNA weights c (same knobs, same behaviour).
Logged along the run: com = mean over windows of sum_i c_i i / k (i = 1..k: 1 = the newest point is used alone, (k+1)/(2k) = the uniform average,
above 1 is impossible, so `ahead` = |x_e - x_1| / |x_k - x_1|... measured as the signed position of x_e along x_k - x_1 in units of |x_k - x_1|^2: 1 = at x_k,
0 = at x_1, > 1 = beyond the newest point), l1 = mean |c|_1, cos = mean cosine of consecutive residuals in the window."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("accel_rna_for_diag", Path(__file__).resolve().parent / "accel_rna.py")
_R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_R)
KNOBS = dict(_R.KNOBS)


class _Diag(_R._Watch):
    def __init__(self, *a):
        super().__init__(*a)
        self.n_, self.s = 0, np.zeros(4)

    def _extra(self):
        e = super()._extra()
        if e is not None:
            X = self.X
            R = np.stack([b - a for a, b in zip(X, X[1:])])
            G = R @ R.T
            G /= max(np.linalg.norm(G, 2), 1e-300)
            z = np.linalg.solve(G + self.lam * np.eye(len(G)), np.ones(len(G)))
            c = z / z.sum()
            k = len(c)
            span = X[-1] - X[1]
            ahead = float((e - X[1]) @ span / max(span @ span, 1e-300)) if k > 1 else 1.0
            nr = np.linalg.norm(R, axis=1) + 1e-300
            cs = float(np.mean([(R[i] @ R[i + 1]) / (nr[i] * nr[i + 1]) for i in range(k - 1)])) if k > 1 else 0.0
            self.n_ += 1
            self.s += [float(c @ np.arange(1, k + 1)) / k, ahead, float(np.abs(c).sum()), cs]
            m = self.s / self.n_
            self._rec.log(com=m[0], ahead=m[1], l1=m[2], cos=m[3])
        return e


def run(prob, o, seed, rec):
    base = _R._MUON if o["base"] == "muon" else _R._ADAM
    base.run(prob, o, seed, _Diag(rec, prob, o, seed))
