"""Which share of the updates made before the target falls in the first pass, where V is recomputed and not averaged?"""
from common import *
core.checkpoint_grid = fine
for ds in sys.argv[1:]:
    p = core.load_problem(ds); out = []
    for seed in (20, 21, 22):
        rec = core.Recorder(p, budget=20, stop_gap=1e-6); f = eng.feed(p, seed, rec); cnt = [0, 0]; o = f.step
        def step(m, V):
            cnt[0 if f.first else 1] += 1; return o(m, V)
        f.step = step; eng.adam(p, rec, f); out.append((cnt[0], cnt[1], round(p.grads / p.n, 2), f.shortened))
    print(ds, "updates in the first pass, later, passes at 1e-6, shortened:", out, flush=True)
