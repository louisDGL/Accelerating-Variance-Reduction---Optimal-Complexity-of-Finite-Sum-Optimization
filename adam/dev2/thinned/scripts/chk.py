"""Checks: (1) _th_three with PLAIN_ADAM = adam.py; (2) _th_three with msi_half_v2's options = _msi_two; (3) charges recounted;
(4) determinism. phishing and sensorless, seed 0, 3 passes."""
import os, sys
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","adam","bench"); sys.path.insert(0,B); sys.path.insert(0,B+"/methods")
import numpy as np, core, _th_three, _msi_two, adam, msi_half_v2, th_log2
def go(f, prob, cfg, seed=0, passes=3):
    rec=core.Recorder(prob,budget=passes,stop_gap=0.0); W=[None]
    a=rec.after_update
    def au(w): W[0]=w.copy(); a(w)
    rec.after_update=au; f(prob,cfg,seed,rec); return W[0], prob.grads/prob.n, prob.matrix, rec.updates
for ds in ("phishing","sensorless"):
    p=core.load_problem(ds)
    cnt=[0]; o=p.residuals
    def res(W,idx): cnt[0]+=len(idx); return o(W,idx)
    A=go(lambda *a: adam.run(*a),p,{"lr":0.01}); 
    B2=go(lambda pr,c,s,r:_th_three.run_msi(pr,c,s,r,_th_three.PLAIN_ADAM),p,{"lr":0.01})
    print(ds,"plain Adam: max diff",np.abs(A[0]-B2[0]).max(),"scale",np.abs(A[0]).max(),A[1:],B2[1:])
    A=go(lambda pr,c,s,r:_msi_two.run_msi(pr,c,s,r,msi_half_v2.FIXED),p,{"lr":0.2}); B2=go(lambda pr,c,s,r:_th_three.run_msi(pr,c,s,r,msi_half_v2.FIXED),p,{"lr":0.2})
    print(ds,"msi_half_v2: max diff",np.abs(A[0]-B2[0]).max(),A[1:],B2[1:])
    p.residuals=res; cnt[0]=0
    A=go(th_log2.run,p,{"lr":0.2}); c=cnt[0]/p.n; B2=go(th_log2.run,p,{"lr":0.2})
    print(ds,"th_log2: rerun diff",np.abs(A[0]-B2[0]).max(),"passes charged",A[1],"recounted",c,"matrix",A[2],"rounds",_th_three.LAST["rounds"],_th_three.LAST["share"],"resets",_th_three.LAST["resets"],"updates",A[3])
