"""python3 work/tab.py LOG...: one table per file set, rows = arms, columns = datasets; cell = median of the 1e-6 figures (number of seeds that fail), gap after pass 1."""
import re, sys, statistics as st
D = {}; ds = None; order = []; arms = []
for f in sys.argv[1:]:
    for line in open(f):
        if line.startswith("## "): ds = line[3:].strip(); order.append(ds) if ds not in order else None
        elif "1e-6" in line and ds:
            lab = line[2:28].strip(); a = line.split("1e-6")[1].split("|")[0].split(); v = [float(x) if x != "-" else float("inf") for x in a]
            tr = line.rsplit("|", 1)[1].split(); arms.append(lab) if lab not in arms else None
            m = st.median_high(v); k = sum(x == float("inf") for x in v); D[lab, ds] = (f"{m:.2f}" if m < 1e9 else "-") + (f"({k})" if k else "") + (" " + tr[1].replace("e-0", "e-") if len(tr) > 1 else "")
print(f"{'':<18}" + "".join(f"{x.replace('px_', 'p_')[:13]:>15}" for x in order))
for a in arms: print(f"{a[:18]:<18}" + "".join(f"{D.get((a, x), ''):>15}" for x in order))
