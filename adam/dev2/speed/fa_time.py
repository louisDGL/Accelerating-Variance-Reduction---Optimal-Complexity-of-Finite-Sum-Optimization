"""Loop seconds to 1e-6 on one core, sequential, one process: every stored cell (method, b) of a dataset at its selected
configuration, seeds 10 to 19, one run per seed after one warm-up run (seed 9), stopped at 1e-6; medians over the ten
seeds of seconds, passes, matrix passes, updates (a run that does not reach counts as infinite).
argv: datasets [regular expression on "method" or "method__bB"]"""
import sys,os,json,glob,re,math,time
sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods"); sys.path.insert(0,"adam/tools")
import numpy as np, core, run as RUN, hostlabel
print("machine", hostlabel.label(), hostlabel.cpu(), "load before %.2f"%os.getloadavg()[0], "cores", os.cpu_count(), flush=True)
pat=re.compile(sys.argv[2] if len(sys.argv)>2 else ".*")
order=lambda f:(int(f.split("__b")[1]) if "__b" in f else 128,f)
for ds in sys.argv[1].split(","):
    prob=core.load_problem(ds); rows=[]
    names=[os.path.basename(f)[:-5] for f in glob.glob(f"adam/results/bench/scaled/main/{ds}/*.json")]
    for nm in sorted((x for x in names if not x.startswith("_") and pat.fullmatch(x)),key=order):
        j=json.load(open(f"adam/results/bench/scaled/main/{ds}/{nm}.json"))["tuned"]
        sm=j["summary"].get("1e-06",{})
        if (sm.get("reached") or 0)<6: continue
        m=nm.split("__b")[0]; prob.b=int(nm.split("__b")[1]) if "__b" in nm else 128
        mod=RUN.load_method(m); T=[]
        for s in range(9,20):
            prob._Xsq=None
            rec=core.Recorder(prob,100,1e-6); mod.run(prob,dict(j["selected"]),s,rec); rec.finish()
            h=[p for p in rec.points if p[2]<=1e-6]
            if s>9: T.append((h[0][1],h[0][0],h[0][3],h[0][4]) if h else (math.inf,)*4)
        A=np.array(T); q=np.median(A,axis=0)
        rows.append((q[0],nm)); ok=int(np.isfinite(A[:,0]).sum())
        lo,hi=A[:,0].min(),A[:,0].max()
        print("%-10s %-24s %8.4f s [%.4f, %.4f]  %d/10  passes %.2f + matrix %.2f = %.2f  updates %d  us/update %.0f"%(ds,nm,q[0],lo,hi,ok,q[1],q[2],np.median(A[:,1]+A[:,2]),q[3] if np.isfinite(q[3]) else -1,1e6*q[0]/q[3] if np.isfinite(q[3]) else -1),flush=True)
print("load after %.2f"%os.getloadavg()[0])
