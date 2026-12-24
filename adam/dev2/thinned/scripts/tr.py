import os,sys,importlib
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","adam","bench"); sys.path.insert(0,B); sys.path.insert(0,B+"/methods")
import multiprocessing as mp, numpy as np, core
import th_log
core.checkpoint_grid=lambda b:[.1*i for i in range(1,31)]+[3+.5*i for i in range(1,int(2*b)-6)]
def w(a):
    ds,lr,s,opt,eng=a; E=importlib.import_module(eng); p=core.load_problem(ds); rec=core.Recorder(p,budget=14,stop_gap=1e-8)
    E.run_msi(p,{"lr":lr},s,rec,dict(th_log.FIXED,**opt)); r2=p.feature_stats()[0]; psi=1-r2.mean()**2/(r2*r2).mean()
    return a,psi,[f"{q[0]:.1f}:{q[2]:.0e}" for q in rec.points[1::2]], E.LAST["resets"], E.LAST["updates"]
if __name__=="__main__":
    ds,lr,eng=sys.argv[1],float(sys.argv[2]),sys.argv[3]; opt=eval(sys.argv[4]) if len(sys.argv)>4 else {}
    with mp.Pool(8) as P:
        for o in P.imap(w,[(ds,lr,s,opt,eng) for s in range(8)]): print(o[0][2],"psi %.3f"%o[1]," ".join(o[2]),"resets",o[3],"of",o[4])
