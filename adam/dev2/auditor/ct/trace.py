"""Version 9: the factor put on H. Is it (exact trace of the mean curvature at the table points) / trace of H? It is recomputed from the rows; range over a run."""
from common import *
import _ct_adam9 as v9, rob7
for ds, lam, wide in (("px_shuttle2k", "main", 0), ("syn26", "ill", 0), ("shuttle", "ill", 0), ("px_connect2k", "main", 1)):
    p = rob7.problem(ds, lam, ""); v9.D_MAX = 0 if wide else 1024; rec = core.Recorder(p, budget=9 if not wide else 6, stop_gap=0.0); f = v9.feed(p, 20, rec); T = f.T; k = T.known; log = []; err = [0.0]
    def known():
        r = k(); q = np.exp(T.l); C = (T.norm2 * (1 - (q ** 2).sum(1))).sum() / p.n; H = (T.norm2 * 2 * T.U.sum(1)).sum() / p.n
        err[0] = max(err[0], abs(min(3.0, max(1.0, C / H)) - r)); log.append((p.grads / p.n, C / H)); return r
    T.known = known; v9.adam(p, rec, f); at = [next((round(b, 3) for a, b in log if a >= x), None) for x in (1.5, 2, 3, 4, 6, 8)]
    print(type(f).__name__, ds, lam, "largest difference with the rows", "%.0e" % err[0], "| exact / held, at passes 1.5 2 3 4 6 8:", at, "min max", round(min(b for a, b in log), 3), round(max(b for a, b in log), 3), flush=True)
