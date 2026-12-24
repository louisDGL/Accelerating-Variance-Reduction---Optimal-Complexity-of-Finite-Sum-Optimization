"""Table of the registered figures (ten reporting seeds) from the output of adam/tools/dev_score.py: mine (run in
this copy) next to the evaluator's cells of the base methods (read-only). A few seconds; reads result files only.
    python3 work/reg_table.py"""
import os, re, subprocess, sys
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ev = os.path.join(os.path.dirname(here), "evaluator")
ORDER = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
         "sensorless", "rcv1", "realsim", "mnist"]
pat = re.compile(r"^\s+(\S+)\s+target (.+?)\s+method (.+?)\s+\(passes (\S+), matrix (\S+), loop s (\S+)\)\s+better: (\S+)")
def score(root, methods):
    out = subprocess.run([sys.executable, "adam/tools/dev_score.py", "--methods", ",".join(methods)], cwd=root,
                         capture_output=True, text=True).stdout
    res, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"^== (\S+)", line)
        if m:
            cur = m.group(1); res[cur] = {}; continue
        m = pat.match(line)
        if m and cur:
            res[cur][m.group(1)] = (m.group(2), m.group(3).strip(), m.group(6), m.group(7))
        m = re.match(r"^\s+BETTER THAN THE BEST PUBLISHED METHOD ON (\d+) OF 14 DATASETS \((\d+) run", line)
        if m and cur:
            res[cur]["_count"] = (m.group(1), m.group(2))
    return res
cols = [("adam_curv_psi", ev, "evaluator"), ("smp_curv_pmax", here, "mine"), ("smp_curv_vis", here, "mine"),
        ("adam_visit", ev, "evaluator"), ("smp_visit_mix", here, "mine")]
cols += [(m, here, "mine") for m in sys.argv[1:]]
R = {}
for root in (ev, here):
    R.update(score(root, [c[0] for c in cols if c[1] == root]))
print("| dataset | target | " + " | ".join(f"`{c[0]}` ({c[2]})" for c in cols) + " |")
print("|---|---|" + "---|" * len(cols))
for ds in ORDER:
    tgt = next((R[c[0]][ds][0] for c in cols if ds in R.get(c[0], {})), "?")
    row = []
    for c in cols:
        x = R.get(c[0], {}).get(ds)
        if x is None or "not run" in x[1]:
            row.append("nr")
        else:
            row.append(f"{x[1]}{'*' if x[3] == 'YES' else ''} ({x[2]} s)")
    print(f"| {ds} | {tgt} | " + " | ".join(row) + " |")
print("| better (run) | | " + " | ".join("{} ({})".format(*R.get(c[0], {}).get("_count", ("?", "?"))) for c in cols) + " |")
