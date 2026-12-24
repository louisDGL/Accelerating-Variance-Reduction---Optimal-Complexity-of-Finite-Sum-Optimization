"""mushrooms, lam = 1e-2/n: can a method on fresh minibatches reach 1e-6 early? Coarse grids, seed 0, 100 passes."""
import importlib, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core
p = core.load_problem('mushrooms', 'ill', 'scaled')
G = {m: [{'lr': a} for a in (.004, .016, .064, .256, 1., 4.)] for m in ('zm_nadam', 'zm_amsgrad', 'zm_adabelief', 'zm_adan', 'zm_adan2', 'zm_adopt_clip', 'zm_ademamix', 'zm_lion')}
G['sf_dog'] = [{'alpha': a} for a in (1e-4, 1e-2, .1, 1., 5.)]; G['zp_soap'] = [{'lr': a, 'beta2': b} for a in (.016, .064, .256, 1.) for b in (.98, .996)]
G['sf_prodigy'] = [{'gamma': a, 'horizon': h} for a in (.25, 1, 4) for h in (12, 25, 50)]; G['sf_sfadam'] = [{'lr': a, 'warmup': .5} for a in (.02, .08, .32, 1.3)]
G['zv_mars'] = [{'lr': a, 'gamma': .1} for a in (.004, .016, .064, .256)]; G['zv_vradam_sr'] = [{'lr': a, 'gamma': g} for a in (.016, .064, .256, 1.) for g in (.6, .8, .9)]
G['zp_sophia'] = [{'lr': a, 'gamma': .05} for a in (.004, .016, .064, .256)]; G['zp_adahessian'] = [{'lr': a, 'k': 1.} for a in (.04, .15, .6)]; G['zp_shampoo'] = [{'lr': a, 'eps': 1e-4} for a in (.25, 1., 4.)]
def one(t):
    m, c = t; r = core.Recorder(p, stop_gap=1e-9)
    with np.errstate(all='ignore'): importlib.import_module(m).run(p, c, 0, r)
    r.finish(); f = lambda g: core.passes_to(r.points, g) or np.inf
    return m, c, f(1e-3), f(1e-6), f(1e-9), r.points[-1][2]
if __name__ == '__main__':
    with Pool(2) as q: R = q.map(one, [(m, c) for m in G for c in G[m]], chunksize=1)
    for m in G:
        S = [r for r in R if r[0] == m]; b = min(S, key=lambda r: (r[3], r[5] if np.isfinite(r[5]) else 9)); print(f"{m:14s} 1e-3 {min(r[2] for r in S):6.2f}  1e-6 {min(r[3] for r in S):6.2f}  1e-9 {min(r[4] for r in S):6.2f}  {b[1]}")
