"""Memory: arrays held by the feeds against the floats declared to the recorder."""
from common import *
import _ct_adam2 as v2
def total(o, seen):
    s = 0
    for v in vars(o).values():
        if isinstance(v, np.ndarray) and id(v) not in seen: seen.add(id(v)); s += v.nbytes
        elif isinstance(v, (v2.Table, v2.Validity)): s += total(v, seen)
        elif isinstance(v, tuple) and v and isinstance(v[0], np.ndarray): s += v[0].nbytes
    return s
for ds in ("phishing", "shuttle", "px_protein2k", "rcv1", "px_highd"):
    p = core.load_problem(ds); rec = core.Recorder(p, budget=2.5, stop_gap=0.0); f = v2.feed(p, 20, rec); v2.adam(p, rec, f)
    a = total(f, set()) / 8 + (2 * p.K * p.d if isinstance(f, v2.DiagonalTable) else p.K * p.d + f.D ** 2); print(ds, "held (feed + m + V)", round(a / 1e6, 3), "M floats, declared", rec.memory / 1e6, "ratio", round(a / rec.memory, 2), flush=True)
