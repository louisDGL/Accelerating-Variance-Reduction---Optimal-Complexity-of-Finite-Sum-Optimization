"""Final engine against the prototype (same iterates?), the two other branches against acc_ms_gate, plain Adam."""
import sys, os, numpy as np
sys.path.insert(0, "work"); import scr, inst, core, run
class R(core.Recorder):
    def __init__(s, p, k): super().__init__(p, stop_gap=0.0); s.k = k; s.out = []
    def after_update(s, W):
        s.updates += 1
        if s.updates in (1, 5, 20, 60, s.k): s.out.append(W.copy())
        s.stop = s.updates >= s.k
def go(m, k, cfg, ds, nup=100):
    p = scr.getp(ds); r = R(p, nup); run.load_method(m).run(p, cfg, 3, r); return r.out, p.grads, p.matrix
def cmp(l, a, b): print(l, "max rel diff of the iterates", ["%.1e" % (np.abs(x - y).max() / np.abs(y).max()) for x, y in zip(a[0], b[0])], "charges", a[1:], b[1:])
P = {"_beta1": .5, "_imp": "psi", "_impc": .25, "_trav": 5, "_beta2": .5, "_theta": True, "_tol": .3, "_tolmode": "rel", "_e0": .1, "lr": .25}
for ds in ("phishing2000", "shuttle3000", "w8a2000", "connect43000"):
    cmp("sn_table2 = prototype " + ds, go("sn_table2", None, {"lr": .25}, ds), go("sn_tay", None, P, ds))
cmp("sn_table2 = acc_ms_gate ijcnn1", go("sn_table2", None, {"lr": .1}, "ijcnn1"), go("acc_ms_gate", None, {"lr": .1}, "ijcnn1"))
cmp("sn_table2 = acc_ms_gate rcv1", go("sn_table2", None, {"lr": .4}, "rcv1"), go("acc_ms_gate", None, {"lr": .4}, "rcv1"))
import _sn_gate
p = scr.getp("phishing"); r = R(p, 100); _sn_gate.run_one(p, {"lr": 1e-2}, 3, r, _sn_gate.ADAM); a = (r.out, p.grads, p.matrix)
cmp("engine at ADAM = adam.py phishing", a, go("adam", None, {"lr": 1e-2}, "phishing"))
