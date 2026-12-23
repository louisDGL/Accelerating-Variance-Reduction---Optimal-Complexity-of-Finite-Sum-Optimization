"""Smoke test of method files: python3 work/smoke.py dataset method [method...] (tuning seed 0, default rule and one cfg)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as runmod
prob = core.load_problem(sys.argv[1], "main", "scaled"); prob.b = 128
for name in sys.argv[2:]:
    mod = runmod.load_method(name)
    for cfg in (None, {"lr": 0.16, "q": 0.5}):
        r = runmod.execute(prob, mod, cfg, 0, budget=40, stop_gap=1e-6)
        hit = next((p for p in r["points"] if p[2] <= 1e-6), None)
        import importlib; eng = sys.modules.get("_pol_curv")
        print(name, sys.argv[1], r["cfg"], r["status"], "hit", hit, "last gap", r["points"][-1][2], "diag", dict(eng.LAST) if eng else None)
