"""Compact table "method x dataset" from the output of dev_score.py (run from the root of the private copy).
Usage: python3 work/est_table.py m1,m2,...   Prints the ten-seed median of passes + matrix passes to 1e-6 (k/10 when
fewer than ten seeds reach, '-' not reached, '.' not run), the target, then the count of dev_score.py."""
import re
import subprocess
import sys

methods = sys.argv[1].split(",")
DS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless",
      "rcv1", "realsim", "mnist"]
short = {"mushrooms": "mush", "phishing": "phish", "codrna": "codrna", "shuttle": "shuttle", "ijcnn1": "ijcnn1",
         "protein": "protein", "w8a": "w8a", "seismic": "seismic", "connect4": "conn4", "sensorless": "sensl",
         "rcv1": "rcv1", "realsim": "realsim", "mnist": "mnist"}
rows, targets, counts, nine = {}, {}, {}, {}
for m in methods:
    out = subprocess.run([sys.executable, "adam/tools/dev_score.py", "--methods", m], capture_output=True,
                         text=True).stdout
    rows[m], nine[m] = {}, {}
    for line in out.splitlines():
        s = line.strip()
        for d in DS:
            if s.startswith(d + " "):
                mt = re.search(r"target (\S+)", s)
                targets[d] = mt.group(1) if mt else "?"
                if "method: not run" in s:
                    rows[m][d] = "."
                elif "not reached" in s.split("(passes")[0]:
                    rows[m][d] = "-"
                else:
                    mm = re.search(r"method ([\d.]+) \[[^\]]*\] (\d+)/10", s)
                    v = f"{float(mm.group(1)):.4g}"
                    if mm.group(2) != "10":
                        v += f" ({mm.group(2)}/10)"
                    if "better: YES" in s:
                        v += "*"
                    rows[m][d] = v
                m9 = re.search(r"1e-9: ([^|]*?) against", s)
                nine[m][d] = m9.group(1).strip() if m9 else ""
        if s.startswith("BETTER THAN"):
            counts[m] = s
print("| method | " + " | ".join(short[d] for d in DS) + " |")
print("|---|" + "---|" * len(DS))
print("| target | " + " | ".join(targets.get(d, "?") for d in DS) + " |")
for m in methods:
    print(f"| `{m}` | " + " | ".join(rows[m].get(d, "?") for d in DS) + " |")
print()
for m in methods:
    print(m, ":", counts.get(m, "?"))
