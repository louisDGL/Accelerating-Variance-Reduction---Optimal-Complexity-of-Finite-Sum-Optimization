"""Would a choice made by the benchmark files (not by the paper) have made a published method slower? Small grids
around the stored selection, tuning seeds 0 and 1, 100 passes. Usage: sweep.py PART OUT.jsonl SECONDS"""
import importlib, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core
PART, OUT, LIMIT = sys.argv[1], sys.argv[2], float(sys.argv[3])
STORE = os.path.expanduser('~/adam-study-v2/evaluator/adam/results/bench/scaled/main')
T0 = time.time()
PROB = {}

def sel(ds, m):
    return json.load(open(f'{STORE}/{ds}/{m}.json'))['tuned']['selected']

def patched(name, old, new):
    """The method file (or engine) with one line changed: the change is the variant."""
    f = f'adam/bench/methods/{name}.py'; s = open(f).read(); assert s.count(old) >= 1, (name, old)
    import types
    mod = types.ModuleType(name + '_x'); mod.__file__ = os.path.abspath(f); exec(compile(s.replace(old, new), f, 'exec'), mod.__dict__); return mod

def runner(m, v):
    if m == 'zv_vradam_sr':
        base = 'zv_vradam'
        if v.startswith('eps'): mod = patched(base, 'EPS = 0.9, 0.999, 1e-8', f'EPS = 0.9, 0.999, {v[3:]}')
        elif v.startswith('m'): mod = patched(base, 'round(n / b)', f'round({v[1:]} * n / b)')
        else: mod = importlib.import_module(base)
        return lambda p, c, s, r: mod.run(p, c, s, r, stored=True)
    if m == 'zv_mars':
        mod = importlib.import_module(m); return lambda p, c, s, r: mod.run(p, c, s, r, approx=(v == 'approx'))
    if m == 'sf_dog':
        if v == 'eq2': return importlib.import_module(m).run
        if v == 'last':
            e = importlib.import_module('_sf_pub'); return lambda p, c, s, r: e.run_dog(p, c, s, r, {'average': False})
        e = patched('_sf_pub', '            wsum += rbar\n            Wbar += (rbar / wsum) * (W - Wbar)', '            pass')
        def poly(p, c, s, r):                                   # Shamir and Zhang, gamma = 8 (page 10, footnote 5)
            st = {'t': 0, 'a': np.zeros((p.K, p.d))}; real = r.after_update
            class R:
                stop = property(lambda q: r.stop); room = staticmethod(r.room); note_memory = staticmethod(r.note_memory)
                def after_update(q, W):
                    st['t'] += 1; w = 9.0 / (st['t'] + 8.0); st['a'] += w * (W - st['a']); real(st['a'])
            return e.run_dog(p, c, s, R(), {'average': False})
        return poly
    if m == 'zp_soap': return importlib.import_module(m).run
    if m == 'zp_adahessian':
        e = importlib.import_module('_zp_pub'); q = importlib.import_module(m)
        o = {k: x for k, x in q.FIXED.items() if k != 'block_size'}; o['beta2'] = .98 if v == 'b2_.98' else .999
        return lambda p, c, s, r: e.run_zp(p, c, s, r, o)
    if m == 'zp_shampoo':
        e = importlib.import_module('_zp_pub'); o = dict(importlib.import_module(m).FIXED); o['root_every'] = int(v[4:])
        return lambda p, c, s, r: e.run_zp(p, c, s, r, o)
    law = m[3:] if m != 'adam' else 'adam'                        # step schedule of the zm files
    new = {'inv': 'lr0 / (1.0 + t / t0)', 'sqrt': 'lr0 / math.sqrt(1.0 + t)', 'cos': 'lr0 * 0.5 * (1 + math.cos(math.pi * min(1.0, t / T_total)))'}
    if v.startswith('eps'): e = patched('_zm_pub', '"adabelief": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8}', '"adabelief": {"beta1": 0.9, "beta2": 0.999, "eps": %s}' % v[3:])
    else: e = patched('_zm_pub', 'lr0 / (1.0 + t / t0)', new[v])
    return lambda p, c, s, r: e.run_pub(p, c, s, r, law)

def tasks():
    ds_s = ['mushrooms', 'phishing', 'ijcnn1', 'codrna', 'w8a', 'connect4']
    out = []
    if PART == 'vr':
        for ds in ['connect4', 'ijcnn1', 'codrna', 'phishing', 'mushrooms', 'w8a', 'rcv1', 'protein', 'seismic', 'shuttle', 'realsim']:
            c = sel(ds, 'zv_vradam_sr')
            for v in ['base', 'eps1e-16', 'eps1e-12', 'm0.5', 'm2']:
                for f in (.25, .5, 1, 2, 4):
                    for g in sorted({round(c['gamma'], 4), .95 if c['gamma'] < .9 else .8}):
                        out += [(ds, 'zv_vradam_sr', v, {'lr': c['lr'] * f, 'gamma': g}, s) for s in (0, 1)]
        return out
    for ds in ds_s:
        c = sel(ds, 'zv_mars')
        out += [(ds, 'zv_mars', v, {'lr': c['lr'] * f, 'gamma': g}, s) for v in ('exact', 'approx') for f in (.25, .5, 1, 2) for g in {c['gamma'], .025} for s in (0, 1)]
        c = sel(ds, 'sf_dog')
        out += [(ds, 'sf_dog', v, {'alpha': a}, s) for v in ('eq2', 'last', 'poly8') for a in {c['alpha'], 1e-4, 1e-2} for s in (0, 1)]
        c = sel(ds, 'zp_soap')
        out += [(ds, 'zp_soap', 'beta2', {'lr': c['lr'] * f, 'beta2': g}, s) for g in (c['beta2'], .998, .999) for f in (.5, 1, 2) for s in (0, 1)]
        c = sel(ds, 'zp_adahessian')
        out += [(ds, 'zp_adahessian', v, {'lr': c['lr'] * f, 'k': c['k']}, s) for v in ('b2_.999', 'b2_.98') for f in (.5, 1, 2) for s in (0, 1)]
        c = sel(ds, 'zp_shampoo')
        out += [(ds, 'zp_shampoo', v, {'lr': c['lr'] * f, 'eps': c['eps']}, s) for v in ('root50', 'root20') for f in (.5, 1, 2) for s in (0, 1)]
        c = sel(ds, 'zm_adabelief')
        out += [(ds, 'zm_adabelief', v, {'lr': c['lr'] * f}, s) for v in ('eps1e-8', 'eps1e-16') for f in (.25, .5, 1, 2) for s in (0, 1)]
        for m in ('zm_amsgrad', 'zm_nadam'):
            c = sel(ds, m)
            out += [(ds, m, 'inv', {'lr': c['lr'] * f}, s) for f in (.5, 1, 2) for s in (0, 1)]
            out += [(ds, m, 'sqrt', {'lr': c['lr'] * f}, s) for f in (.25, .5, 1, 2, 4) for s in (0, 1)]
            out += [(ds, m, 'cos', {'lr': c['lr'] * f}, s) for f in (1/64, 1/16, 1/4, 1) for s in (0, 1)]
    return out

def work(t):
    if time.time() - T0 > LIMIT: return None
    ds, m, v, c, s = t
    if ds not in PROB: PROB.clear(); PROB[ds] = core.load_problem(ds, 'main', 'scaled')
    p = PROB[ds]; r = core.Recorder(p, stop_gap=1e-9, stall=(PART == 'vr')); t1 = time.time()
    try:
        with np.errstate(all='ignore'): runner(m, v)(p, c, s, r)
    except (FloatingPointError, np.linalg.LinAlgError, ValueError) as e: pass
    r.finish()
    f = lambda g: core.passes_to(r.points, g)
    gap = r.points[-1][2]
    return dict(ds=ds, m=m, v=v, cfg=c, seed=s, t3=f(1e-3), t6=f(1e-6), t9=f(1e-9), gap=gap if np.isfinite(gap) else 9e9, sec=time.time() - t1)

if __name__ == '__main__':
    ts = tasks(); print(len(ts), 'runs'); k = 0
    with Pool(len(os.sched_getaffinity(0))) as pool, open(OUT, 'w') as fo:
        for r in pool.imap(work, ts, chunksize=1):
            if r: fo.write(json.dumps(r) + '\n'); fo.flush(); k += 1
    print(k, 'done in', round(time.time() - T0), 's')
