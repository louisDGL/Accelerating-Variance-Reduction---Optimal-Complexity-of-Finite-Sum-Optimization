"""One seed, lam = 1e-2/n: python3 work/ill_one.py DATASET PASSES METHOD 'cfg;cfg;...' (two processes)"""
import importlib, json, sys, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core
ds, bud, m = sys.argv[1], int(sys.argv[2]), sys.argv[3]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
p = core.load_problem(ds, 'ill', 'scaled'); mod = importlib.import_module(m)
def one(c):
    r = core.Recorder(p, budget=bud, stop_gap=1e-9, stall=True); t = time.time()
    with np.errstate(all='ignore'): mod.run(p, c, SEED, r)
    r.finish(); print(ds, m, 'seed', SEED, c, [core.passes_to(r.points, k) and round(core.passes_to(r.points, k), 2) for k in (1e-3, 1e-6, 1e-9)], 'gap %.1e' % r.points[-1][2], '%.0f s' % (time.time() - t), flush=True)
if __name__ == '__main__':
    with Pool(2) as pool: pool.map(one, [json.loads(c) for c in sys.argv[4].split(';')], chunksize=1)
