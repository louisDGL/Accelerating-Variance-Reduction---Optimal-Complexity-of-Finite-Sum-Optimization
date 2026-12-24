"""Sensitivity of the SOAP file itself to rounding: the same run with the data multiplied by 1 + 2e-16 noise."""
import sys, numpy as np
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core, zp_soap
for ds in sys.argv[1:]:
    its, gaps = [], []
    for k in range(3):
        p = core.load_problem(ds, 'main', 'scaled')
        if k: p._X = p._X * (1 + 2.2e-16 * np.random.default_rng(k).choice([-1, 1], p._X.shape))
        r = core.Recorder(p, budget=30, stop_gap=0); keep = []; f = r.after_update
        r.after_update = lambda W: (keep.append(W.copy()) if len(keep) < 300 else None, f(W))
        zp_soap.run(p, {'lr': .016, 'beta2': .98}, 3, r); r.finish(); its.append(keep); gaps.append([q[2] for q in r.points][::8])
    print(ds, 'largest |difference| of 300 iterates', ['%.1e' % max(np.abs(a - b).max() for a, b in zip(its[0], its[k])) for k in (1, 2)])
    for g in gaps: print('   gaps', ['%.3e' % x for x in g])
