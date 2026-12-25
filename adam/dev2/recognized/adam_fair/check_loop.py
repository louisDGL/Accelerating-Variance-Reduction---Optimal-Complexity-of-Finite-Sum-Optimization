"""adam_inv with t0 = 1 pass against adam.py: same iterates, bit for bit (two small datasets, seed 10, 5 passes)."""
import sys, numpy as np
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/bench/methods")
import core, adam, adam_inv, adam_exp, adam_cos
for d in ("phishing", "mushrooms", "rcv1"):
    out = []
    for mod, cfg in ((adam, {"lr": 0.02}), (adam_inv, {"lr": 0.02, "t0": 1.0}), (adam_exp, {"lr": 0.02, "q": 1.0})):
        p = core.load_problem(d, "main", "scaled"); p.b = 128
        rec = core.Recorder(p, budget=5)
        W = mod.run(p, cfg, 10, rec); rec.finish()
        out.append((W, [x[2] for x in rec.points]))
    print(d, "bit-identical iterates:", np.array_equal(out[0][0], out[1][0]), "same gaps:", out[0][1] == out[1][1],
          "gaps", out[0][1][-1], out[1][1][-1], "(exp q=1, constant step:", out[2][1][-1], ")")
