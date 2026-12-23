"""Prints the task strings of the sparse-shape grid for work/par.py:  python3 work/sparse_grid.py DATASET BUDGET"""
import itertools, json, sys
ds, budget = sys.argv[1], sys.argv[2]
for expo, est, rs, imp in itertools.product((0.5, 1.0), ("zero", "lazy"), (0.2, 0.0), (0.5, 0.0)):
    for rho, lr in itertools.product((0.0155, 0.124), (0.175, 0.35, 0.7)):
        cfg = {"rho": rho, "lr": lr, "_shape": "diag", "_stat": "tfisher", "_eps_rel": True, "_expo": expo,
               "_est": est, "_restart": rs, "_imp_share": imp}
        print(f"{ds} {budget} {json.dumps(cfg, separators=(',', ':'))}")
