"""Adds the metric "hlev16w" to work/metrics/<ds>.npz: the operator and scale of "hlev16", with the per-sample law
__Li replaced by the legal proxy tr(C_i) |x_i|^2 at W_ref (the weights used to draw the rows of hlev16), so that
orc_nrm_hlev16w_nus samples with weights a method could compute from the class probabilities and the row norms.
Usage: python3 work/add_hlevw.py <dataset> ... (atomic rewrite of the npz)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_lib as ol  # noqa: E402

for ds in sys.argv[1:]:
    prob, X, y, W = ol.load(ds)
    P = ol.probs(X, W)
    w = (P * (1 - P)).sum(axis=1) * (X * X).sum(axis=1) + 1e-12
    f = os.path.join(ol.METRIC_DIR, ds + ".npz")
    ops = dict(np.load(f))
    ops["hlev16w"] = ops["hlev16"]
    ops["hlev16w__wnorm"] = ops["hlev16__wnorm"]
    ops["hlev16w__Li"] = w
    tmp = f[:-4] + ".tmp.npz"
    np.savez(tmp, **ops)
    os.replace(tmp, f)
    Li = ops["hlev16__Li"]
    print(ds, "proxy max/med %.3g mean/med %.3g; Spearman-free check: corr(log proxy, log L_i) %.3f" % (
        w.max() / np.median(w), w.mean() / np.median(w), np.corrcoef(np.log(w), np.log(Li + 1e-300))[0, 1]))
