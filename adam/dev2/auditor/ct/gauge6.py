"""Wide shape: does the step keep the sum over the classes at zero? The part of W along (1,...,1) changes no probability, but costs lam/2 |W|^2. python3 gauge.py dataset seed passes"""
from common import *
import _ct_adam6 as v4
core.checkpoint_grid = lambda b: [1.5 + 1.0 * i for i in range(int(b) - 2)]
ds, seed, budget = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
if ds == "small":
    import edge2; p = synth(6000, 200, 5, 1, "gauss", scale=0.5); r = edge2.newton(p); p.set_reference(r["fref"], r["cert"]); v4.D_MAX = 0
    core.checkpoint_grid = lambda b: [1.5 + 1.0 * i for i in range(int(b) - 2)]
else: p = core.load_problem(ds)
def go(fix):
    rec = core.Recorder(p, budget=budget, stop_gap=0.0); f = v4.feed(p, seed, rec); o = f.travelled; log = []
    if fix:
        def travelled(eta, N): return o(eta, N - N.mean(0))
        f.travelled = travelled; st = f.step
        def step(m, V):
            s = st(m, V); f.x = f.x - f.x.mean(0); return s
        f.step = step
    a = rec.after_update; k = [0]
    def after(W):
        n = len(rec.points); a(W)
        if len(rec.points) > n:
            c = W.mean(0); log.append(f"{rec.points[-1][0]:.1f}: gap {rec.points[-1][2]:.1e}, of which gauge {0.5 * p.lam * p.K * (c @ c) / rec.scale:.1e}, |x| {np.linalg.norm(f.x):.1e}, its gauge part {np.sqrt(p.K) * np.linalg.norm(f.x.mean(0)):.1e}, ratio {f.val.ratio:.1e}")
    rec.after_update = after; v4.adam(p, rec, f); print(ds, "seed", seed, "with the projection" if fix else "as written"); print("   " + "\n   ".join(log), flush=True)
print(ds, "cert/scale", p.cert / (p.f0 - p.fref)); [go(x == "fix") for x in sys.argv[4:]]
