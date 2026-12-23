"""Diagnostic 2: the free variance statistic at the tuned configurations of adam_visit and at lr x 2, lr / 2
(seed 0). Per pass: median of rho_m = sigma2 / |mhat|^2_P and rho_g = sigma2 / |g|^2_P. Then a smoke test of the three
published baselines (one run each, 6 passes)."""
import os, sys, json, importlib
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, _sf_eng
from diag1 import TUNED
def work(ds):
    prob = core.load_problem(ds); prob.b = 128
    lr, er = TUNED[ds]
    out = []
    for f in (0.5, 1.0, 2.0):
        rec = core.Recorder(prob, budget=20, stop_gap=1e-6, stall=False)
        with np.errstate(all="ignore"):
            _sf_eng.run(prob, {"lr": lr * f, "eps_rel": er, "_vstat": True}, 0, rec, _sf_eng.VISIT)
        rec.finish()
        p = core.passes_to(rec.points, 1e-6, 20)
        vt = np.array(_sf_eng.LAST["vtrace"])
        line = f"{ds:<10} lr x {f:<4} passes {str(None if p is None else round(p, 1)):<5} gap {rec.points[-1][2]:.1e} | rho_m per pass:"
        line2 = f"{'':<10} {'':<26} {'':<12}| rho_g per pass:"
        for k in range(0, int(vt[-1, 0]) + 1):
            sel = vt[(vt[:, 0] >= k) & (vt[:, 0] < k + 1)]
            if len(sel):
                line += f" {np.median(sel[:, 1] / sel[:, 2]):.2g}"
                line2 += f" {np.median(sel[:, 1] / sel[:, 3]):.2g}"
        out += [line, line2]
    if ds in ("mushrooms", "rcv1"):
        import run as harness
        for name, cfg in (("sf_prodigy", {"gamma": 1.0, "horizon": 6.0}), ("sf_dog", {"alpha": 1e-4}), ("sf_sfadam", {"lr": 0.01, "warmup": 0.5})):
            mod = harness.load_method(name)
            r = harness.execute(prob, mod, cfg, 0, budget=6)
            out.append(f"{ds:<10} smoke {name} {cfg}: status {r['status']}, passes {r['passes']}, gaps " + " ".join(f"{q[2]:.2e}" for q in r["points"][1:]))
    return "\n".join(out)
if __name__ == "__main__":
    dss = sys.argv[1].split(",") if len(sys.argv) > 1 else [d for d in TUNED if d not in ("shuttle", "protein", "w8a", "sensorless")]
    with Pool(min(len(dss), len(os.sched_getaffinity(0)))) as pool:
        for r in pool.imap(work, dss):
            print(r, flush=True)
