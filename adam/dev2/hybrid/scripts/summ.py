"""Compact view of grow_diag logs: per dataset and configuration, the per-seed 'passes+matrix=sum' to 1e-6 (and 1e-3)."""
import sys, re, collections
rows = collections.OrderedDict()
for f in sys.argv[1:]:
    for line in open(f):
        m = re.match(r"(\S+)\s+(\{.*?\}) s(\d+) \|(.*?)\|(.*?)\|(.*?)\| tail (\S+) \|.*?\| (\d+) upd \| bt (\d+) \| last gap (\S+)", line)
        if not m:
            continue
        ds, cfg, seed, h3, h6, h9, tail, upd, bt, last = m.groups()
        rows.setdefault((ds, cfg), []).append((h3.strip(), h6.strip(), h9.strip(), bt, last))
for (ds, cfg), v in rows.items():
    print("%-10s %-62s 1e-6: %s | 1e-3: %s | 1e-9: %s | bt %s" % (ds, cfg, "  ".join(x[1] if x[1] != "-" else "FAIL(%s)" % x[4] for x in v),
          "  ".join(x[0].split("=")[-1] for x in v), "  ".join(x[2].split("=")[-1] for x in v), ",".join(x[3] for x in v)))
