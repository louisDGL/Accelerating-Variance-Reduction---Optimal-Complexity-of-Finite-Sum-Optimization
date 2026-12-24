"""Pilot 2 of zoo_precond (tuning seeds below 10 only; design runs): table-fed SOAP (est visit) variants.
usage: python3 work/pilot2.py TAG DATASETS VARIANTSET [SEEDS]
Writes work/pilot_<TAG>.jsonl."""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P  # noqa: E402

BASE = {"algo": "soap", "est": "visit", "order": "rr", "gauge": True, "sched": "geo", "eps": 1e-8, "freq": 10,
        "bias": True, "rotate": True}

SETS = {
    "A": {
        "sv_95_98": dict(BASE, beta1=0.95, beta2=0.98),
        "sv_90_99": dict(BASE, beta1=0.9, beta2=0.99),
        "sv_90_90": dict(BASE, beta1=0.9, beta2=0.9),
        "nv_90_99": dict(BASE, beta1=0.9, beta2=0.99, rotate=False),
    },
    "B": {
        "sv_70_70": dict(BASE, beta1=0.7, beta2=0.7),
        "sv_90_95": dict(BASE, beta1=0.9, beta2=0.95),
        "sv_90_99_f1": dict(BASE, beta1=0.9, beta2=0.99, freq=1),
    },
}
SETS["C"] = {"sv_90_99": dict(BASE, beta1=0.9, beta2=0.99), "sv_90_95": dict(BASE, beta1=0.9, beta2=0.95)}
LRS = {"A": [0.004, 0.008, 0.016, 0.032, 0.064], "B": [0.008, 0.016, 0.032, 0.064, 0.128],
       "C": [0.016, 0.032, 0.064, 0.128, 0.256]}
SETS["F"] = {"sf_90_99": dict(BASE, beta1=0.9, beta2=0.99, engine=2, full_threshold=1200),
             "sf_90_95": dict(BASE, beta1=0.9, beta2=0.95, engine=2, full_threshold=1200)}
SETS["FP"] = SETS["F"]
LRS["F"] = [0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256]
LRS["FP"] = [0.016, 0.064, 0.256]
SETS["R"] = {"sfr25": dict(BASE, beta1=0.9, engine=2, full_threshold=1200, beta2_frac=0.25),
             "sfr50": dict(BASE, beta1=0.9, engine=2, full_threshold=1200, beta2_frac=0.5)}
LRS["R"] = [0.008, 0.016, 0.032, 0.064, 0.128]
SETS["V2"] = {"v2": dict(BASE, beta1=0.9, engine=2, full_threshold=600, beta2_frac=0.25)}
LRS["V2"] = [0.016, 0.032, 0.064, 0.128, 0.256]
V2 = dict(BASE, beta1=0.9, engine=3, full_threshold=600, beta2_frac=0.25)
SETS["G"] = {"g_gate20": dict(V2, sched="gate", theta=0.2), "g_gate30": dict(V2, sched="gate", theta=0.3),
             "g_ctrl20": dict(V2, sched="ctrl", theta=0.2), "g_ctrl30": dict(V2, sched="ctrl", theta=0.3)}
LRS["G"] = [0.016, 0.032, 0.064, 0.128]
V2b = dict(BASE, beta1=0.9, full_threshold=600, beta2_frac=0.25)
SETS["I"] = {"i_imp": dict(V2b, engine=4, est="visit_imp"), "i_base": dict(V2b, engine=2)}
LRS["I"] = [0.008, 0.016, 0.032, 0.064]
QS = {"I": [0.6, 0.75, 0.85], "G": [0.5, 0.7, 0.85], "V2": [0.6, 0.7, 0.8], "R": [0.5, 0.6, 0.7, 0.8, 0.9], "F": [0.5, 0.6, 0.75, 0.85, 0.92], "FP": [0.6, 0.75, 0.85], "A": [0.75, 0.85, 0.92], "B": [0.6, 0.7, 0.8], "C": [0.5, 0.6, 0.7]}


def main():
    tag, dsets, vs = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0]
    tasks = []
    for ds in dsets:
        for nm, opts in SETS[vs].items():
            for lr in LRS[vs]:
                for q in QS[vs]:
                    for s in seeds:
                        tasks.append((nm, opts, ds, {"lr": lr, "q": q}, s))
    out = os.path.join(P.ROOT, "work", f"pilot_{tag}.jsonl")
    with Pool(len(os.sched_getaffinity(0))) as pool, open(out, "w") as f:
        for r in pool.imap_unordered(P.task, tasks, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("done", len(tasks), out)


if __name__ == "__main__":
    main()
