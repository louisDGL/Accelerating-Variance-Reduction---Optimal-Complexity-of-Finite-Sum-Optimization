"""Print the tuning record of a cell of the private copy: python3 work/tuning.py dataset method"""
import json, sys
ds, m = sys.argv[1], sys.argv[2]
r = json.load(open(f"adam/results/bench/scaled/main/{ds}/{m}.json"))
t = r["tuned"]
print(ds, m, "selected", {k: float("%.4g" % v) for k, v in t["selected"].items()}, "score", t["selected_score"],
      "edge", t["selected_at_edge_of_tried_values"], "configs", t["configurations"], "ext", t["extension_configurations"])
for c in t["tuning"]:
    print("  ", c["stage"][:6], {k: float("%.3g" % v) for k, v in c["cfg"].items()},
          [("%.1f" % x["passes_to_target"]) if x.get("passes_to_target") else "no(%.0e)" % x["final_gap"] if x.get("final_gap") is not None else x["status"] for x in c["runs"]])
for run in t["runs"][:10]:
    hit = next((p for p in run["points"] if p[2] <= 1e-6), None)
    print("   seed", run["seed"], "->", ("%.1f+%.2f, %.2f s" % (hit[0], hit[3], hit[1])) if hit else "no (final %.1e)" % run["points"][-1][2])
