"""Median over the ten seeds of passes + matrix passes to 1e-6 (reached/10), per dataset, one line per method, columns b."""
import json,glob,os,sys,math,statistics as st
R="adam/results/bench/scaled/main"; bs=[128,512,1024,2048,4096]
print("%-10s %-16s"%("","")+"".join("%22s"%("b=%d"%b) for b in bs))
for ds in sorted(os.listdir(R)):
    if not os.path.isdir(f"{R}/{ds}"): continue
    ms=sorted({os.path.basename(f)[:-5].split("__b")[0] for f in glob.glob(f"{R}/{ds}/*.json")}-{"_timing"})
    for m in ms:
        if len(sys.argv)>1 and not m.startswith(tuple(sys.argv[1].split(","))): continue
        l=""
        for b in bs:
            f=f"{R}/{ds}/{m}"+("" if b==128 else f"__b{b}")+".json"
            if not os.path.exists(f): l+="%22s"%"-"; continue
            j=json.load(open(f))["tuned"]; T=[]
            for r in j["runs"]:
                h=[p for p in r["points"] if isinstance(p[2],(int,float)) and p[2]<=1e-6]
                T.append(h[0][0]+h[0][3] if h else math.inf)
            k=sum(t<math.inf for t in T); c="%.2f"%st.median(T) if k>=6 else "fail"
            l+="%22s"%(c+("" if k==10 else f" ({k}/10)")+" lr %.2g"%list(j["selected"].values())[0] if j["selected"] else c)
        print("%-10s %-16s"%(ds,m)+l)
