"""Print stored curves: python3 work/curves.py <root> dataset method [method...]"""
import json, sys
root = sys.argv[1]
ds = sys.argv[2]
for m in sys.argv[3:]:
    try:
        r = json.load(open(f"{root}/adam/results/bench/scaled/main/{ds}/{m}.json"))
    except Exception as e:
        print(ds, m, "missing"); continue
    t = r["tuned"]
    print(ds, m, "sel", {k: float("%.4g" % v) for k, v in t["selected"].items()}, "fixed", r.get("fixed"))
    for run in t["runs"][:2]:
        pts = run["points"]
        print("   seed", run["seed"], "sec %.2f" % run["seconds"], " ".join(f"{p[0]:.1f}:{p[2]:.1e}" for p in pts[1:26]), "| mat %.2f" % pts[-1][3])
