"""Compact markdown tables for the note (diagnoses (b), (d), (e)) from work/metrics/<dataset>.json and _extra.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DS = ["protein", "w8a", "sensorless", "shuttle", "seismic", "phishing", "codrna", "ijcnn1", "connect4", "mushrooms"]
B = ["eye", "adam_sqrt", "adam_v", "hdiag", "cov32", "covfull", "kron", "h0", "lr32d", "lr64d", "lr32rho"]
E = ["hsub64", "hsub16", "hsub4", "hlev16", "hlev4", "hbd90", "hmid50", "hmid90", "hmid99"]


def g(x):
    if x >= 1e4:
        return f"{x:.1e}".replace("e+0", "e").replace("e+", "e")
    return f"{x:.3g}"


def load(ds, extra=False):
    f = os.path.join(HERE, "metrics", ds + ("_extra.json" if extra else ".json"))
    return json.load(open(f)) if os.path.exists(f) else None


print("Table B1: condition number on the gauge subspace of the Hessian at W_ref seen through each metric "
      "(href = 1 by definition)")
print("| dataset | " + " | ".join(B) + " |")
print("|---|" + "---|" * len(B))
for ds in DS:
    i = load(ds)
    if i:
        print(f"| {ds} | " + " | ".join(g(i["metrics"][k]["kappa"]) if k in i["metrics"] else "-" for k in B) + " |")
print()
print("Table B2: iterations of preconditioned gradient descent at step 1/L on the quadratic model at W_ref, from "
      "W = 0, to the relative gap 1e-6 (href: 1)")
print("| dataset | " + " | ".join(B) + " |")
print("|---|" + "---|" * len(B))
for ds in DS:
    i = load(ds)
    if i:
        print(f"| {ds} | " + " | ".join(g(i["metrics"][k]["gd_iters_1e-06"]) if k in i["metrics"] else "-" for k in B)
              + " |")
print()
print("Table D1: per-sample curvature bounds L_i of the data term in the metric at W_ref: max/median and mean/median")
cols = ["eye", "adam_sqrt", "covfull", "h0", "href"]
print("| dataset | " + " | ".join(f"{k} max/med" for k in cols) + " | " + " | ".join(f"{k} mean/med" for k in cols) + " |")
print("|---|" + "---|" * (2 * len(cols)))
for ds in DS:
    i = load(ds)
    if i:
        m = i["metrics"]
        print(f"| {ds} | " + " | ".join(g(m[k]["Li_max_over_median"]) for k in cols) + " | "
              + " | ".join(g(m[k]["Li_mean_over_median"]) for k in cols) + " |")
print()
print("Table E1: approximations of H_ref that a legal method could build: condition number at W_ref / GD iterations "
      "to 1e-6")
print("| dataset | " + " | ".join(E) + " |")
print("|---|" + "---|" * len(E))
for ds in DS:
    i = load(ds, True)
    if i:
        print(f"| {ds} | " + " | ".join(f"{g(i[k]['kappa'])} / {g(i[k]['gd_iters_1e-06'])}" if k in i else "-"
                                         for k in E) + " |")
print()
print("Gap at the points of the segment (p W_ref) used by hmid and hbd:")
for ds in DS:
    i = load(ds, True)
    if i:
        print(f"- {ds}: " + "; ".join(f"{k}: {i[k]['desc'].split('relative gap there ')[-1].rstrip(')')}"
                                      for k in ("hmid50", "hmid90", "hmid99") if k in i))
