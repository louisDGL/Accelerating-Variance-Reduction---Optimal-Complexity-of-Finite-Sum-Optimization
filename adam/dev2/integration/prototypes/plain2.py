import os, sys
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, adam, ct_adam
class Rec:
    def __init__(s, k): s.k, s.W, s.stop, s.t = k, [], False, 0
    def room(s, b): return s.t < s.k
    def note_memory(s, *a): pass
    def after_update(s, W): s.t += 1; s.W.append(W.copy())
for ds in ("mushrooms", "px_connect2k"):
    for seed in (10, 11):
        prob = core.load_problem(ds, "main"); a, r = Rec(400), Rec(400)
        adam.run(prob, {"lr": 1e-2}, seed, a); ct_adam.run_plain(prob, {"lr": 1e-2}, seed, r)
        print(ds, seed, len(a.W), len(r.W), "largest difference", max(float(np.abs(x - y).max()) for x, y in zip(a.W, r.W)), "size", float(np.abs(a.W[-1]).max()))
