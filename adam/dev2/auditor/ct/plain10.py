"""Point 3: the shared loop with the feed Minibatch against adam.py: same iterates? And what the averages of CT-Adam do."""
from common import *
import adam as A
import _ct_adam10 as eng2, ct_adam10


class Rec:
    def __init__(s, prob, T): s.W, s.stop, s.T, s.p = [], False, T, prob
    def room(s, b): return True
    def note_memory(s, x): pass
    def after_update(s, W): s.W.append(W.copy()); s.stop = len(s.W) >= s.T


for ds, lr in (("phishing", 1e-3), ("px_shuttle2k", 0.05), ("px_connect2k", 1e-2), ("rcv1", 1e-2)):
    p = core.load_problem(ds); a, b = Rec(p, 400), Rec(p, 400)
    A.run(p, {"lr": lr}, 10, a); ct_adam10.run_plain(p, {"lr": lr}, 10, b)
    e = max(np.linalg.norm(x - y) / np.linalg.norm(x) for x, y in zip(a.W, b.W))
    print(f"{ds} lr {lr}: 400 updates, largest relative difference of the iterates {e:.1e}", flush=True)

for ds in ("mushrooms", "ijcnn1", "px_shuttle2k", "px_protein2k", "shuttle"):
    p = core.load_problem(ds); f = {}
    class R(Rec):
        def after_update(s, W):
            F = s.f; t = F.t; first = F.first; s.stop = p.grads >= 5 * p.n
            s.n = getattr(s, "n", {"first": 0, "later": 0, "V_first": 0, "V_later": 0, "p": []}); s.n["first" if first else "later"] += 1
            if F.next_refresh != getattr(s, "nr", 0): s.n["V_first" if first else "V_later"] += 1
            s.nr = F.next_refresh
            if first: s.last = t
    r = R(p, 0); r.f = eng2.DenseTable(p, 10, r); eng2.adam(p, r, r.f); D = r.f.D
    print(f"{ds}: n {p.n} D {D}: 5 passes, updates {r.n['first']} in the first pass and {r.n['later']} later; V changes {r.n['V_first']} times in the first pass, {r.n['V_later']} later; exponent at the end of the first pass "
          f"{1 - 0.5 / (1 + r.last * p.b / (100 * D)):.3f}; learning rate {r.f.lr:.4f}; steps shortened by the travel limit {r.f.shortened} of {r.f.t}; expired rows read again {r.f.reread / p.n:.2f} passes", flush=True)
