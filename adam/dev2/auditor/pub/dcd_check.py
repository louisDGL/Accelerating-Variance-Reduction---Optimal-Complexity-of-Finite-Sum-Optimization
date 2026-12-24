"""Auditor audit_pub: independent sequential dual coordinate ascent (exact row solves, C kernel), all K.
usage: dcd_check.py datasets seeds [maxpass] [perm: engine|own] ; prints passes to 1e-6/1e-9 on the harness's checkpoint grid,
with the primal gap relative to f0-fref AND the exact duality gap (P-D)/(P(0)-D), which needs no reference value."""
import ctypes,os,sys,time
import numpy as np, scipy.sparse as sp
from multiprocessing import Pool
sys.path.insert(0,os.path.join(os.getcwd(),"adam","bench"))
import core
here=os.path.dirname(os.path.abspath(__file__))
def lib():
    so="/tmp/audit_pub_dcd_%d.so"%os.getpid()
    if os.system("gcc -O3 -shared -fPIC -o %s %s/dcd.c -lm"%(so,here)): raise SystemExit("gcc")
    L=ctypes.CDLL(so); os.remove(so); L.mdca.restype=ctypes.c_long; return L
def pt(a): return a.ctypes.data_as(ctypes.c_void_p)
def job(a):
    ds,seed,maxp,mode,lamn=a; L=lib(); pr=core.load_problem(ds,lamn); n,K,d,lam=pr.n,pr.K,pr.d,pr.lam
    X=sp.csr_matrix(pr._X); ptr=X.indptr.astype(np.int64); col=X.indices.astype(np.int32); val=X.data.astype(np.float64)
    y=np.asarray(pr._y).astype(np.int32); sq=np.asarray(X.multiply(X).sum(1)).ravel(); 
    P=np.zeros((n,K)); P[np.arange(n),y]=1; W=np.zeros((K,d))
    ss=np.random.SeedSequence(seed).spawn(2)[1] if mode=="engine" else np.random.SeedSequence([777,seed])
    rng=np.random.default_rng(ss)
    grid=[1.5+.5*k for k in range(14)]+list(range(9,maxp+1)); hit={}; out=[]; F0=np.log(K); done=0; perm=None; ep=-1
    def ev():
        Z=np.asarray(X@W.T); m=Z.max(1); lse=np.log(np.exp(Z-m[:,None]).sum(1))+m
        reg=.5*lam*(W*W).sum(); pri=(lse-Z[np.arange(n),y]).mean()+reg
        with np.errstate(divide="ignore",invalid="ignore"): ent=-np.where(P>0,P*np.log(P),0).sum()/n
        return pri, ent-reg     # dual value: entropy - (lam/2)|W(alpha)|^2
    for g in grid:
        tgt=int(np.ceil(g*n-1e-9))
        while done<tgt:
            e=done//n
            if e!=ep: perm=rng.permutation(n).astype(np.int64); ep=e
            a0=done-e*n; a1=min(n,tgt-e*n)
            L.mdca(ctypes.c_long(a0),ctypes.c_long(a1),pt(perm),ctypes.c_long(n),K,ctypes.c_long(d),pt(ptr),pt(col),pt(val),pt(y),pt(sq),ctypes.c_double(lam),pt(P),pt(W))
            done=e*n+a1
        pri,du=ev(); rg=(pri-pr.fref)/(pr.f0-pr.fref); dg=(pri-du)/(F0-du) if g>=1 else np.nan
        out.append((g,rg,dg))
        for t in (1e-6,1e-9):
            if rg<=t: hit.setdefault(("P",t),g)
            if dg<=t: hit.setdefault(("PD",t),g)
        if ("PD",1e-9) in hit: break
    r=lambda k:hit.get(k); tr=" ".join("%g:%.1e"%(o[0],o[1]) for o in out if o[0] in (2,3,4,5,5.5,6,8,10,20,50,100))
    return "%-10s K=%d seed %d %s: 1e-6 at %s (duality gap %s), 1e-9 at %s (%s); end %.2e | %s"%(ds,K,seed,mode,r(("P",1e-6)),r(("PD",1e-6)),r(("P",1e-9)),r(("PD",1e-9)),out[-1][1],tr)
if __name__=="__main__":
    dss=sys.argv[1].split(","); seeds=[int(s) for s in sys.argv[2].split(",")]; mp=int(sys.argv[3]); modes=sys.argv[4].split(","); lam=sys.argv[5] if len(sys.argv)>5 else "main"
    with Pool(len(os.sched_getaffinity(0))) as p:
        for r in p.imap_unordered(job,[(d,s,mp,m,lam) for d in dss for m in modes for s in seeds]): print(r,flush=True)
