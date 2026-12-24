"""Builds the run lists of E1 (descending ladder from cc_curv_edge of the lineage cheapcurv, overrides only) and E2
(diagonal shape, engine _tas.py of the lineage design_adam_sparse, overrides only)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
tuned = {"mushrooms": 0.6168843301631763, "phishing": 0.09170040432046712, "codrna": 0.04585020216023356,
         "shuttle": 1.2337686603263527, "ijcnn1": 0.05452538663326289, "protein": 0.016210494433137622,
         "w8a": 0.04585020216023356, "seismic": 0.10905077326652578, "connect4": 0.02292510108011678,
         "sensorless": 0.25936791093020195}
H = [0.0424, 0.0849, 0.17, 0.339, 0.679, 1.36]          # exponent 1/2
N = [0.0053, 0.0106, 0.0212, 0.0424, 0.0849]            # exponent 1
A1 = {"_exponent": 0.5}
A2 = dict(A1, _burn=0)
A3 = dict(A2, _order="rr")
rungs = [("A1 p=1/2", A1, H), ("A2 +noburn", A2, H), ("A3 +noimp", A3, H), ("A4 A3+beta1=0", dict(A3, _beta1=0.0), H),
         ("A5 A3+noclip", dict(A3, _clip=None), H), ("A6 A3+nofloor", dict(A3, _diag_floor=0.0), H),
         ("A9 A3+rows0x1", dict(A3, _rows0_mult=1.0), H), ("A10 A3+lawlip0", dict(A3, _law_lip=0.0), H),
         ("A11 A3+beta2=0", dict(A3, _beta2=0.0), H),
         ("B3 p=1 noburn noimp", {"_exponent": 1.0, "_burn": 0, "_order": "rr"}, N),
         ("B4 B3+beta1=0", {"_exponent": 1.0, "_burn": 0, "_order": "rr", "_beta1": 0.0}, N)]
groups = {"a": ["w8a"], "b": ["sensorless"], "c": ["protein", "mushrooms", "phishing"], "d": ["seismic", "connect4"],
          "e": ["codrna", "ijcnn1", "shuttle"]}
for g, dss in groups.items():
    runs = []
    for ds in dss:
        for s in (0, 1):
            for f in (0.5, 1.0, 2.0):
                runs.append([ds, s, {"lr": tuned[ds] * f}, "L0 cc_curv_edge", "cc_curv_edge"])
            for lab, ov, grid in rungs:
                for lr in grid:
                    runs.append([ds, s, dict(ov, lr=lr), lab, "cc_curv_edge"])
            if ds == "protein":
                for lab, ov in (("A7 A3+full1024", dict(A3, _full_max=1024)), ("A8 A2+full1024", dict(A2, _full_max=1024))):
                    for lr in H:
                        runs.append([ds, s, dict(ov, lr=lr), lab, "cc_curv_edge"])
    json.dump({"runs": runs}, open(os.path.join(here, "lists", f"e1{g}.json"), "w"))
    print("e1" + g, len(runs))
# E2: diagonal shape
C = {"_second": "curv", "_expo": 0.5}
for g, dss, grids in (("m", ["mnist"], ([0.4, 0.57, 0.8, 1.13], [0.14, 0.17, 0.2, 0.24, 0.28, 0.34])),
                      ("s", ["rcv1", "realsim"], ([0.4, 0.57, 0.8, 1.13], [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]))):
    runs = []
    for ds in dss:
        for s in (0, 1):
            for lr in grids[0]:
                runs.append([ds, s, {"lr": lr, "eps_rel": 1.0}, "D1 adam_visit eps_rel=1", "adam_visit"])
            for lab, ov in (("D2 curv diag p=1/2", C), ("D3 D2+beta2=.5", dict(C, _beta2=0.5)),
                            ("D4 D2+beta1=0", dict(C, _beta1=0.0)), ("D5 D2+eps_rel=.1", dict(C, eps_rel=0.1))):
                for lr in grids[1]:
                    runs.append([ds, s, dict(ov, lr=lr), lab, "adam_visit"])
    json.dump({"runs": runs}, open(os.path.join(here, "lists", f"e2{g}.json"), "w"))
    print("e2" + g, len(runs))
