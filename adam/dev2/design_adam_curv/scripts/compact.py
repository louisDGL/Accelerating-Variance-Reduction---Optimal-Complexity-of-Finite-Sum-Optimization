import json, sys, math, os
from pathlib import Path
REPO = Path(os.environ.get("REPO", "."))
base = REPO / "adam/results/bench/scaled/main"
DS = ["protein","w8a","sensorless","shuttle","seismic","phishing","codrna","ijcnn1","connect4","mushrooms","mnist"]
ME = sys.argv[1].split(",") if len(sys.argv) > 1 else ["sketchysaga_ssn","sketchysaga_nys","cov_saga","nus_saga","table_adam","table_adam_white","cs_saga","wcs_polar_strat","wcs_linear_strat","cov32_nus_m2","cov32_srg","saga","newton_cg_sub","saga_muon"]
def med(v):
    v = sorted(v); n = len(v)
    return (v[n//2-1]+v[n//2])/2 if n % 2 == 0 else v[n//2]
for ds in DS:
    print("==", ds)
    for m in ME:
        f = base / ds / f"{m}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        t = d.get("tuned")
        if not t: continue
        out = []
        for tg in (1e-3, 1e-6, 1e-9):
            hits = []
            for r in t["runs"]:
                h = next((p for p in r["points"] if p[2] is not None and p[2] <= tg and p[0] <= 100+1e-9), None)
                hits.append(h)
            k = sum(h is not None for h in hits)
            v = [h[0]+ (h[3] or 0) if h else math.inf for h in hits]
            out.append(f"{med(v):7.2f} {k:2d}/10")
        mat = max((r["points"][-1][3] or 0) for r in t["runs"])
        fg = sorted(r["points"][-1][2] for r in t["runs"])
        sec = [next((p[1] for p in r["points"] if p[2] is not None and p[2] <= 1e-6), None) for r in t["runs"]]
        sec = [s for s in sec if s is not None]
        print(f"  {m:<18} 1e-3 {out[0]} | 1e-6 {out[1]} | 1e-9 {out[2]} | mat {mat:6.3f} | s {med(sec) if sec else float('nan'):7.2f} | final gap med {fg[len(fg)//2]:.2e} | {t.get('selected')}")
