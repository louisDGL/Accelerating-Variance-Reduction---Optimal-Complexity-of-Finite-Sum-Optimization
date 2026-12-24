"""E3: the engine _msi_one.py (msi_dev) with importance REFRESHES of the table: none, a quarter, half of the batch, the
share psi/2. Exponent 1/2, no clipping, no burn-in."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
H = [0.0424, 0.0849, 0.17, 0.339, 0.679, 1.36, 2.72]
labs = [("M0 msi no imp", {}), ("M1 imp=1/4", {"_imp": 0.25}), ("M2 imp=1/2", {"_imp": 0.5}), ("M3 imp=psi/2", {"_imp": "psi"})]
groups = {"a": ["w8a", "sensorless"], "b": ["protein", "mushrooms", "phishing", "shuttle"],
          "c": ["seismic", "connect4", "codrna", "ijcnn1"]}
for g, dss in groups.items():
    runs = [[ds, s, dict(ov, lr=lr), lab, "msi_dev"] for ds in dss for s in (0, 1) for lab, ov in labs for lr in H]
    json.dump({"runs": runs}, open(os.path.join(here, "lists", f"e3{g}.json"), "w"))
    print("e3" + g, len(runs))
