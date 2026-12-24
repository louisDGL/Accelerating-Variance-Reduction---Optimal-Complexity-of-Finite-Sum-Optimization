"""LIBLINEAR's compiled solver (scikit-learn, solver liblinear, dual) at 1..k outer iterations: relative gap of the harness objective."""
import os,sys,warnings
warnings.filterwarnings("ignore")
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,os.path.join(os.getcwd(),"adam","bench"))
import core
from sklearn.svm import _liblinear
from sklearn.linear_model import LogisticRegression
def job(a):
    ds,seed,its=a; pr=core.load_problem(ds); y=np.asarray(pr._y); yy=np.where(y==1,1,-1); C=2/(pr.lam*pr.n); o=[]
    for k in its:
        m=LogisticRegression(solver="liblinear",dual=True,penalty="l2",C=C,fit_intercept=False,tol=1e-30,max_iter=k,random_state=seed).fit(pr._X,yy)
        w=m.coef_.ravel(); W=np.stack([-w/2,w/2]); o.append((int(m.n_iter_[0]),(pr.objective(W)-pr.fref)/(pr.f0-pr.fref)))
    return "%-10s seed %d: "%(ds,seed)+" ".join("%d:%.2e"%t for t in o)
if __name__=="__main__":
    its=[int(i) for i in sys.argv[3].split(",")]
    with Pool(len(os.sched_getaffinity(0))) as p:
        for r in p.imap_unordered(job,[(d,int(s),its) for d in sys.argv[1].split(",") for s in sys.argv[2].split(",")]): print(r,flush=True)
