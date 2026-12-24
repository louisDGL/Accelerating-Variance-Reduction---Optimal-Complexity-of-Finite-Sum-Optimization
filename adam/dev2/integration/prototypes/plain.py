"""The setting {"plain": True} of both functions of an engine against adam.py: same iterates?  python3 work/plain.py ENGINE"""
import os, sys, importlib
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, adam
eng = importlib.import_module(sys.argv[1])
class Rec:
    def __init__(s, n, k): s.n, s.k, s.W, s.stop, s.t = n, k, [], False, 0
    def room(s, b): return s.t < s.k
    def note_memory(s, *a): pass
    def after_update(s, W): s.t += 1; s.W.append(W.copy())
for ds in ("mushrooms", "px_connect2k"):
    for seed in (10, 11):
        prob = core.load_problem(ds, "main")
        a = Rec(prob.n, 300); adam.run(prob, {"lr": 1e-2}, seed, a)
        for f in (eng.run_dense, eng.run_diagonal):
            r = Rec(prob.n, 300); f(prob, seed, r, {"plain": True, "lr": 1e-2})
            print(ds, seed, f.__name__, len(a.W), len(r.W), "largest difference", max(float(np.abs(x - y).max()) for x, y in zip(a.W, r.W)), "size", float(np.abs(a.W[-1]).max()))
