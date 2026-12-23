"""Summary of screen.py logs: per variant, the lr with the smallest mean passes over the seeds (both must reach);
if none reaches, the lr with the smallest (max over seeds of the) final gap. Reads files only."""
import json, re, sys
for f in sys.argv[1:]:
    rows = {}
    head = ""
    for line in open(f):
        if line.startswith("#"):
            head = line.strip(); continue
        m = re.match(r"(.{30}) (\{.*?\})\s+passes (\S+)\s+final (\S+) min (\S+) s (\S+) rst (\S+) bmean (\S+)", line)
        if not m:
            continue
        lab = m.group(1).strip(); cfg = json.loads(m.group(2))
        ps = [None if x == "-" else float(x) for x in m.group(3).split("/")]
        fin = [float(x) for x in m.group(4).split("/")]
        rows.setdefault(lab, []).append((cfg["lr"], ps, fin, m.group(7), m.group(8), m.group(6)))
    print(head)
    for lab, rs in rows.items():
        ok = [r for r in rs if all(p is not None for p in r[1])]
        if ok:
            r = min(ok, key=lambda r: sum(r[1]) / len(r[1]))
            print(f"  {lab:<28} best lr {r[0]:<7g} passes {'/'.join('%.1f' % p for p in r[1]):<10} mean {sum(r[1])/len(r[1]):5.1f}  "
                  f"(reaching lrs: {' '.join('%g:%.1f' % (x[0], sum(x[1])/len(x[1])) for x in ok)}) rst {r[3]} bmean {r[4]} s {r[5]}")
        else:
            r = min(rs, key=lambda r: max(r[2]))
            part = [x for x in rs if any(p is not None for p in x[1])]
            print(f"  {lab:<28} no lr reaches on both seeds; best final gap {'/'.join('%.1e' % g for g in r[2])} at lr {r[0]:g}"
                  + (f"; one seed reaches at lr {' '.join('%g' % x[0] for x in part)}" if part else ""))
