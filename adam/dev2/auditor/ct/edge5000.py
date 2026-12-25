"""Version 10 on 6,000 x 5,000 with 2 classes (D = 5,000): upper bound of the relative gap, |grad F|^2 / (2 lam) / (F(0) - F), along one run (seed 20)."""
from common import *
import _ct_adam10 as eng, time, sys
s = float(sys.argv[1]); p = synth(6000, 5000, 2, 0, "gauss", scale=s); p.set_reference(-1e9, 0.0); rec = core.Recorder(p, budget=14); a = rec.after_update; c = [0]; t = time.time()
def after(W):
    a(W); c[0] += 1
    if c[0] % 47 == 0:
        F, g = p.value_and_grad(W); print("signal %g: %.2f passes + %.2f matrix, bound of the relative gap %.1e, %.0f s" % (s, p.grads / p.n, rec.points[-1][3], np.linalg.norm(g) ** 2 / (2 * p.lam) / (p.f0 - F), time.time() - t), flush=True)
rec.after_update = after; eng.run(p, 20, rec)
