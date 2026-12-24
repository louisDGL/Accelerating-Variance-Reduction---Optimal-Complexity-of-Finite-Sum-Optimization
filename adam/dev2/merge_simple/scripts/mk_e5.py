"""E5: the diagonal shape of the engine _msi_one.py (msi_dev) on the three datasets that take it (mnist: (K-1) d =
7056; rcv1 and realsim: sparse)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
gm, gs = [0.14, 0.17, 0.2, 0.24, 0.28], [0.2, 0.4, 0.8, 1.6]
g1 = [0.0025, 0.005, 0.01, 0.02]
labs = [("Y0 diag, imp=psi/2", {"_imp": "psi"}, None), ("Y1 diag, no imp", {}, None),
        ("Y2 Y1+beta1=0", {"_beta1": 0.0}, None), ("Y3 Y1+beta2=0.99", {"_beta2": 0.99}, None),
        ("Y4 Y1+expo=1", {"_expo": 1.0}, g1), ("Y5 Y1+beta1=0.95", {"_beta1": 0.95}, None)]
for g, dss, grid in (("m", ["mnist"], gm), ("s", ["rcv1", "realsim"], gs)):
    runs = [[ds, s, dict(ov, lr=lr), lab, "msi_dev"] for ds in dss for s in (0, 1) for lab, ov, gg in labs
            for lr in (gg or grid)]
    json.dump({"runs": runs}, open(os.path.join(here, "lists", f"e5{g}.json"), "w"))
    print("e5" + g, len(runs))
