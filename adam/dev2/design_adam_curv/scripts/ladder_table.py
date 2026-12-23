"""Markdown table of the ladder from the outputs of work/ladder.py (text files given as arguments, read in order;
a later file replaces the rungs it contains). Cell: the two seeds' passes + matrix passes at the best lr of the grid
("a / b"), or "no (gap)" with the larger of the two smallest gaps at the best lr. No computation.
Usage: python3 work/ladder_table.py file1.txt file2.txt ..."""
import re, sys
data, order, names = {}, [], {}
for f in sys.argv[1:]:
    ds = None
    for line in open(f):
        m = re.match(r"ladder on (\w+):", line)
        if m:
            ds = m.group(1)
            if ds not in order:
                order.append(ds)
            continue
        m = re.match(r"\s+(\d+\w*) (.*?)\s{2,}(best lr|no lr)(.*)", line)
        if not m or ds is None:
            continue
        key, name, kind, rest = m.groups()
        names[key] = name.strip()
        if kind == "best lr":
            sums = re.findall(r"= (\d+\.\d+)", rest)
            lr = re.match(r"\s*([\d.e-]+):", rest).group(1)
            cell = " / ".join(f"{float(x):.1f}" for x in sums) + f" ({lr})"
        else:
            gaps = re.findall(r"(\d\.\d+e[-+]\d+)", rest)
            cell = "no (" + f"{max(float(g) for g in gaps):.0e}" + ")"
        data[(key, ds)] = cell
keys = sorted(names, key=lambda k: (int(re.match(r"\d+", k).group()), k))
print("| rung | " + " | ".join(order) + " |")
print("|---|" + "---|" * len(order))
for k in keys:
    print(f"| {k} {names[k]} | " + " | ".join(data.get((k, ds), "not run") for ds in order) + " |")
