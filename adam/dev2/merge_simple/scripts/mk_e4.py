"""E4: the engine _msi_one.py (msi_dev), exponent 1/2, importance refreshes with the share psi/2, full matrix up to
D = 1024: one switch changed at a time."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
H = [0.0424, 0.0849, 0.17, 0.339, 0.679, 1.36, 2.72]
X = {"_imp": "psi", "_full_max": 1024}
ALL = ["w8a", "sensorless", "protein", "mushrooms", "phishing", "shuttle", "codrna", "ijcnn1", "seismic", "connect4"]
labs = [("X0 imp=psi/2 full<=1024", X, ALL),
        ("X1 X0+law_lip=0", dict(X, _law_lip=0.0), ALL),
        ("X2 X0+one law (lip0, .5)", dict(X, _law_lip=0.0, _imp_law=0.5), ALL),
        ("X3 X0+cost_mult=2", dict(X, _cost_mult=2.0), ["protein"]),
        ("X4 X0+cost_mult=1", dict(X, _cost_mult=1.0), ["protein"]),
        ("X5 X0+rows_mult=4", dict(X, _rows_mult=4.0), ["protein", "sensorless", "w8a", "connect4"]),
        ("X6 X0+beta1=0", dict(X, _beta1=0.0), ALL),
        ("X7 X0+floor=0", dict(X, _floor=0.0), ALL),
        ("X8 X0+rows0_mult=1", dict(X, _rows0_mult=1.0), ALL),
        ("X9 X0+beta2=0", dict(X, _beta2=0.0), ALL),
        ("X11 X0+clip=1", dict(X, _clip=1.0), ALL),
        ("X12 X0+all pairs", dict(X, _pairs=0), ["connect4", "seismic", "shuttle", "sensorless"]),
        ("X13 X3+rows_mult=4", dict(X, _cost_mult=2.0, _rows_mult=4.0), ["protein"])]
groups = {"a": ["w8a"], "b": ["sensorless"], "c": ["protein", "seismic"],
          "d": ["mushrooms", "phishing", "shuttle", "codrna", "ijcnn1", "connect4"]}
for g, dss in groups.items():
    runs = [[ds, s, dict(ov, lr=lr), lab, "msi_dev"] for ds in dss for s in (0, 1) for lab, ov, where in labs
            if ds in where for lr in H]
    json.dump({"runs": runs}, open(os.path.join(here, "lists", f"e4{g}.json"), "w"))
    print("e4" + g, len(runs))
