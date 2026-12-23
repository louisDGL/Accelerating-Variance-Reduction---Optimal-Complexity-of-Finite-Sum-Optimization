"""Ten-seed medians of passes to 1e-3 of the published zoo (evaluator's tree, read only) against adam.py and the best
published method at 1e-3 (repository, stored cells of role published, at least 6 of 10 seeds). Reads files only.
Usage: python3 work/pub_1e3.py REPO_ROOT"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(os.path.dirname(HERE), "evaluator", "adam", "results", "bench", "scaled", "main")
REPO = os.path.join(sys.argv[1], "adam", "results", "bench", "scaled", "main")
DS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless",
      "rcv1", "realsim", "mnist"]
LAWS = ["nadam", "amsgrad", "adabelief", "adan", "adopt", "ademamix", "lion"]


def p3(f):
    if not os.path.exists(f):
        return None
    j = json.load(open(f))
    s = (j.get("tuned") or {}).get("summary", {}).get("0.001") or {}
    return s.get("passes_median"), s.get("reached"), (j.get("tuned") or {}).get("selected")


print(f"{'dataset':<11}{'best pub':>16}{'adam.py':>9}" + "".join(f"{l:>11}" for l in LAWS))
wins = {l: 0 for l in LAWS}
for ds in DS:
    best = None
    for f in glob.glob(os.path.join(REPO, ds, "*.json")):
        b = os.path.basename(f)
        if b.startswith("_") or "__b" in b:
            continue
        try:
            j = json.load(open(f))
        except Exception:
            continue
        if j.get("role", "published") != "published":
            continue
        s = (j.get("tuned") or {}).get("summary", {}).get("0.001") or {}
        if s.get("passes_median") is not None and (s.get("reached") or 0) >= 6:
            if best is None or s["passes_median"] < best[0]:
                best = (s["passes_median"], b[:-5])
    a = p3(os.path.join(REPO, ds, "adam.json"))
    cells = []
    for l in LAWS:
        r = p3(os.path.join(EVAL, ds, f"zm_{l}.json"))
        if r is None:
            cells.append("-")
        elif r[0] is None:
            cells.append(f"f{r[1]}/10")
        else:
            cells.append(f"{r[0]:.2f}" + ("*" if best and r[0] < best[0] else ""))
            if best and r[0] < best[0]:
                wins[l] += 1
    bt = f"{best[0]:.2f} {best[1][:6]}" if best else "-"
    at = "-" if a is None or a[0] is None else f"{a[0]:.2f}"
    print(f"{ds:<11}{bt:>16}{at:>9}" + "".join(f"{c:>11}" for c in cells))
print("datasets below the best published figure at 1e-3 (ten-seed medians):", wins)
