"""Rule 1a (protocol A5.1): the setting PLAIN of the engine _sf_eng.py is plain minibatch Adam (adam.py), and the
setting VISIT with law "const" is the loop that adam_visit runs (checked against the queue copy of _tas.py when the
file is given). Seed 3, 600 updates; largest difference of the iterates and of the recorded gaps."""
import importlib.util, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, _sf_eng
import adam as adam_ref
tas = None
if len(sys.argv) > 2:
    spec = importlib.util.spec_from_file_location("_tas", sys.argv[2]); tas = importlib.util.module_from_spec(spec); spec.loader.exec_module(tas)
for ds in sys.argv[1].split(","):
    prob = core.load_problem(ds); prob.b = 128
    budget = 600 * 128 / prob.n
    pairs = [("PLAIN vs adam.py", lambda rec: adam_ref.run(prob, {"lr": 0.02}, 3, rec),
              lambda rec: _sf_eng.run(prob, {"lr": 0.02}, 3, rec, _sf_eng.PLAIN))]
    if tas is not None:
        fx = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
              "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo", "rho_pow": 1.0}
        pairs.append(("VISIT const vs _tas.py (adam_visit)", lambda rec: tas.run_tas(prob, {"lr": 0.4, "eps_rel": 1.0}, 3, rec, fx),
                      lambda rec: _sf_eng.run(prob, {"lr": 0.4, "eps_rel": 1.0}, 3, rec, _sf_eng.VISIT)))
    for name, fa, fb in pairs:
        out = []
        for f in (fa, fb):
            rec = core.Recorder(prob, budget=budget, stop_gap=0.0)
            W = f(rec); rec.finish()
            out.append((W.copy(), prob.grads, [p[2] for p in rec.points]))
        (Wa, ga, pa), (Wb, gb, pb) = out
        print(f"{ds:<10} {name:<36} max |W - W_ref| = {np.abs(Wa - Wb).max():.3e} (max |W_ref| = {np.abs(Wa).max():.3e}); gradients charged "
              f"{ga:.0f} and {gb:.0f}; checkpoints {len(pa)} and {len(pb)}, max |gap - gap_ref| = {max(abs(x - y) for x, y in zip(pa, pb)):.3e}", flush=True)
