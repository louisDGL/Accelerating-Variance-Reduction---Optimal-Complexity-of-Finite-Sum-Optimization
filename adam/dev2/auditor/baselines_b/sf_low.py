"""Schedule-Free Adam and NAdam chosen for the gap 1e-3 (the stored selection aims at 1e-6): seeds 0, 1; 8 passes."""
import importlib, sys, numpy as np
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core
for ds in sys.argv[1:]:
    p = core.load_problem(ds, 'main', 'scaled')
    for m, grid in [('sf_sfadam', [{'lr': a, 'warmup': w} for a in (.02, .04, .08, .16, .32) for w in (.02, .1, .5)]),
                    ('zm_nadam', [{'lr': a} for a in (.01, .02, .04, .08, .16, .32)]), ('zm_amsgrad', [{'lr': a} for a in (.01, .02, .04, .08, .16, .32)])]:
        res = []
        for c in grid:
            t = []
            for s in (0, 1):
                r = core.Recorder(p, budget=8, stop_gap=1e-3); importlib.import_module(m).run(p, c, s, r); r.finish()
                t.append(core.passes_to(r.points, 1e-3) or 99)
            res.append((max(t), t, c))
        res.sort(key=lambda q: q[0]); print(ds, m, [(['%.2f' % x for x in q[1]], q[2]) for q in res[:3]], flush=True)
