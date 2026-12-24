"""E6: the shape "blocks" (class-diagonal blocks) of the engine _msi_two.py (msi_dev2) on mnist and protein."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
X = {"_imp": "psi"}
runs = []
for s in (0, 1):
    for lab, ov in (("Z0 blocks imp=psi/2", X), ("Z1 blocks no imp", {})):
        for lr in (0.05, 0.1, 0.2, 0.4, 0.8):
            runs.append(["mnist", s, dict(ov, lr=lr), lab, "msi_dev2"])
json.dump({"runs": runs}, open(os.path.join(here, "lists", "e6m.json"), "w"))
print("e6m", len(runs))
runs = []
for s in (0, 1):
    for lab, ov in (("Z2 protein blocks (full_max 512)", X), ("Z3 Z2+cost_mult=2", dict(X, _cost_mult=2.0)),
                    ("Z4 protein full cost_mult=2", dict(X, _full_max=1024, _cost_mult=2.0))):
        for lr in (0.0424, 0.0849, 0.17, 0.339, 0.679):
            runs.append(["protein", s, dict(ov, lr=lr), lab, "msi_dev2"])
json.dump({"runs": runs}, open(os.path.join(here, "lists", "e6p.json"), "w"))
print("e6p", len(runs))
