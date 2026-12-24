import sys, re, statistics as st
for f in sys.argv[1:]:
    ds = None
    for l in open(f):
        if l.startswith("##"): ds = l.split()[1]; continue
        p = l.split("|")
        if len(p) < 4: continue
        name = l.split("1e-6")[0].strip()
        g = lambda s: [float(x) if x != "-" else float("inf") for x in re.sub(r"^.*?1e-\d", "", s).split()]
        a, c = g(p[0]), g(p[2])
        print(f"{ds:16s} {name:8s} 1e-6 median {st.median(a):6.2f} worst {max(a):6.2f} | 1e-9 median {st.median(c):6.2f} worst {max(c):6.2f} | n {len(a)}")
