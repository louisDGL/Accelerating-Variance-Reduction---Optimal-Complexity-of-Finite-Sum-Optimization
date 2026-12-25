"""Table 1: scheduled Adam against ct_adam10, passes (component gradients + matrix passes) and pool seconds (indicative) to 1e-3, 1e-6,
1e-9; median over the ten reporting seeds, a failure counted as infinite (finite when at least 6 of 10 reach).
python3 work/table1.py LAM [B] [extra methods, comma separated]"""
import json, os, sys
from statistics import median
import math
lam = sys.argv[1] if len(sys.argv) > 1 else "main"
b = sys.argv[2] if len(sys.argv) > 2 else "128"
extra = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else []
DS = "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim mnist".split()
REPO = os.path.expanduser("~/projetSTATS"); EV = os.path.expanduser("~/adam-study-v2/evaluator")
HERE = "."
suf = ".json" if b == "128" else f"__b{b}.json"
T = [1e-3, 1e-6, 1e-9]
def med(root, d, m):
    f = f"{root}/adam/results/bench/scaled/{lam}/{d}/{m}{suf}"
    if not os.path.exists(f): return None
    j = json.load(open(f)); r = {}
    for t in T:
        P, S = [], []
        for run in j["tuned"]["runs"]:
            h = next((q for q in run["points"] if isinstance(q[2], (int, float)) and q[2] <= t and q[0] <= 100 + 1e-9), None)
            P.append(h[0] + h[3] if h else math.inf); S.append(h[1] if h else math.inf)
        k = sum(p < math.inf for p in P)
        r[t] = (median(P), median(S), k) if k >= 6 else (math.inf, math.inf, k)
    r["best_gap"] = median(min(float(q[2]) for q in run["points"] if isinstance(q[2], (int, float))) for run in j["tuned"]["runs"])
    r["cfg"] = j["tuned"]["selected"]
    return r
f3 = lambda x: "-" if x == math.inf else f"{x:.3g}"
wins = {t: {"p": [0, 0], "s": [0, 0], "none": 0} for t in T}
print("| dataset | " + " | ".join(f"{h} {t:g}" for t in T for h in ("Adam passes", "ct passes", "Adam s", "ct s")) + " | best gap Adam | schedule |")
print("|" + "---|" * (3 + 4 * len(T)))
ng = []
for d in DS:
    A = {m: med(HERE, d, m) for m in ["adam_exp", "adam_cos", "adam_inv"] + extra}
    A["adam"] = med(REPO, d, "adam")
    A = {m: r for m, r in A.items() if r}
    ct = med(EV, d, "ct_adam10")
    if not ct or len(A) < 2: continue
    row = [d]
    for t in T:
        c = {m: r for m, r in A.items() if not ((m == "adam" or m.endswith("_t3")) and t < 1e-3)}
        p = min(r[t][0] for r in c.values()); s = min(r[t][1] for r in c.values())
        who = [m for m, r in c.items() if r[t][0] == p][0] if p < math.inf else ""
        kmax = max(r[t][2] for r in c.values())
        row += [f3(p) + (f" ({who.replace('adam_', '').replace('_t3', '*')})" if who else f" ({kmax}/10)"), f3(ct[t][0]), f3(s), f3(ct[t][1])]
        if p == ct[t][0] == math.inf: wins[t]["none"] += 1
        else:
            wins[t]["p"][0 if p < ct[t][0] else 1] += p != ct[t][0]
            wins[t]["s"][0 if s < ct[t][1] else 1] += s != ct[t][1]
    bm = min((m for m in A if m != "adam" and not m.endswith("_t3")), key=lambda m: A[m]["best_gap"])
    row += [f"{A[bm]['best_gap']:.1e}", bm + " " + " ".join(f"{k}={v:.3g}" for k, v in A[bm]["cfg"].items())]
    print("| " + " | ".join(row) + " |")
for t in T: print(f"{t:g}: passes Adam better {wins[t]['p'][0]}, ct better {wins[t]['p'][1]}; pool seconds Adam better {wins[t]['s'][0]}, ct better {wins[t]['s'][1]}; neither reaches {wins[t]['none']}")
