"""Diagnostic 1: at the tuned configurations of adam_visit (figures of design_adam_sparse), what is lr * lam_t?
One run per dataset (seed 0), tracker on (charged), step unchanged. Usage: python3 work/diag1.py [datasets]"""
import os, sys, json
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, _sf_eng
TUNED = {"mushrooms": (0.2, 1), "phishing": (3.81, 16), "codrna": (5.38, 1.59), "ijcnn1": (0.673, 1.59),
         "seismic": (0.673, 0.25), "connect4": (0.042, 1), "rcv1": (0.476, 2.52), "realsim": (0.2, 0.0625),
         "mnist": (0.673, 2.52), "shuttle": (0.238, 1), "protein": (0.673, 0.63), "w8a": (0.0149, 0.157),
         "sensorless": (0.0841, 0.397)}
def work(ds):
    prob = core.load_problem(ds); prob.b = 128
    lr, er = TUNED[ds]
    out = []
    for probe in (False, True):
        rec = core.Recorder(prob, budget=30, stop_gap=1e-6, stall=False)
        with np.errstate(all="ignore"):
            _sf_eng.run(prob, {"lr": lr, "eps_rel": er, "_probe": probe}, 0, rec, _sf_eng.VISIT)
        rec.finish()
        p = core.passes_to(rec.points, 1e-6, 30)
        out.append(f"{ds:<10} probe={probe} lr={lr} eps_rel={er}: passes {p}, final gap {rec.points[-1][2]:.2e}, s {rec.elapsed:.1f}")
    tr = _sf_eng.LAST["trace"]
    sel = [tr[i] for i in sorted(set([0, 1, 2] + [int(k) for k in np.linspace(0, len(tr) - 1, 12)]))]
    for (ps, rq, nr, srq, snr, eta) in sel:
        out.append(f"   passes {ps:6.2f}  rq {rq:9.3g} nr {nr:9.3g} | smooth rq {srq:9.3g} nr {snr:9.3g} | lr*rq {eta*srq:7.3g}  lr*nr {eta*snr:7.3g}")
    return "\n".join(out)
if __name__ == "__main__":
    dss = sys.argv[1].split(",") if len(sys.argv) > 1 else list(TUNED)
    with Pool(min(len(dss), len(os.sched_getaffinity(0)))) as pool:
        for r in pool.imap(work, dss):
            print(r, flush=True)
