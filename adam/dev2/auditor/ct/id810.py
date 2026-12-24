"""Version 8 with backlog 0 against version 6, and with backlog 1e9 against the audit variant 7z: same iterates?"""
from common import *
import _ct_adam8 as v8, _ct_adam10 as v10, importlib
z = importlib.import_module("_ct_adam7z")
class R:
    def __init__(s, p, b): s.p, s.b, s.stop = p, b, False
    def room(s, b): return s.p.grads < s.b * s.p.n
    def note_memory(s, x): pass
    def after_update(s, W): pass
for ds, lam in (("px_shuttle2k", "main"), ("mushrooms", "ill"), ("phishing", "main"), ("shuttle", "ill"), ("px_connect2k", "main")):
    p = core.load_problem(ds, lam, need_ref=False); W = []
    for e, g in ((v8, {"backlog": 1e9}), (v10, {})):
        p.grads = 0; p.matrix = 0.0; W.append((e.run(p, 20, R(p, 7), g), p.matrix))
    print(ds, lam, "version 8 with backlog 1e9 = version 10:", np.array_equal(W[0][0], W[1][0]), W[0][1] == W[1][1], flush=True)
