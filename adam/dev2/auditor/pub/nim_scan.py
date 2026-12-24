import os,sys,json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
sys.path.insert(0,os.path.join(os.getcwd(),"adam","bench")); sys.path.insert(0,os.path.join(os.getcwd(),"adam","bench","methods"))
import core,run as harness,_bp_nim
from multiprocessing import Pool
class M: pass
def job(a):
    ds,seed,al,order,maxp,lam=a
    pr=core.load_problem(ds,lam); m=M(); m.SPEC={"name":"x","hypers":{},"fixed":{},"default":None}
    m.run=lambda prob,cfg,s,rec:_bp_nim.nim_loop(prob,rec,s,al,order)
    r=harness.execute(pr,m,{},seed,budget=maxp,stop_gap=1e-9); pts=r["points"]
    f=lambda t:next((f"{p[0]:.3f}+{p[3]:.3f}={p[0]+p[3]:.2f}" for p in pts if p[2]<=t),"-")
    return f"{ds:10s} {lam} seed {seed} alpha {al} {order}: 1e-6 {f(1e-6)} | 1e-9 {f(1e-9)} | end {pts[-1][0]:.1f} {pts[-1][2]:.1e} | "+" ".join(f"{p[0]:.1f}:{p[2]:.0e}" for p in pts[:14])
if __name__=="__main__":
    al=[float(x) for x in sys.argv[3].split(",")]; lam=sys.argv[6] if len(sys.argv)>6 else "main"
    jobs=[(d,int(s),a,o,float(sys.argv[5]),lam) for d in sys.argv[1].split(",") for a in al for o in sys.argv[4].split(",") for s in sys.argv[2].split(",")]
    with Pool(len(os.sched_getaffinity(0))) as p:
        for r in p.imap_unordered(job,jobs): print(r,flush=True)
