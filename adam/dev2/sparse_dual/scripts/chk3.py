import sys; sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods")
import numpy as np, core, sd_rho, sd_gate_all, _sd_gate2, adam
class R2(core.Recorder):
    def after_update(self, W): self.W = W.copy(); super().after_update(W)
def go(f, pr, passes):
    r = R2(pr, budget=passes, stop_gap=0); f(r); return r.W, r
for d in ("mushrooms","protein","rcv1"):
    pr = core.load_problem(d); c=.3 if d!="rcv1" else 1.5
    A,ra=go(lambda r: sd_rho.run(pr,{"c":c},3,r),pr,3)
    r2=pr.feature_stats()[0].mean(); lr=None
    if d=="rcv1": lr=_sd_gate2.step_rule(pr,1.5)
    else:
        f=_sd_gate2.MatrixMoment._factor; L=[]
        def g(s): f(s); L.append(s.pbar)
        _sd_gate2.MatrixMoment._factor=g; go(lambda r: sd_rho.run(pr,{"c":c},3,r),pr,1); _sd_gate2.MatrixMoment._factor=f; lr=c*128/(L[0]*r2)
    B,_=go(lambda r: sd_gate_all.run(pr,{"lr":lr},3,r),pr,3); print(d,"lr",lr,"sd_rho = sd_gate_all at that lr:",np.abs(A-B).max(),np.abs(A).max(),flush=True)
pr=core.load_problem("mushrooms")
A,_=go(lambda r:_sd_gate2.run_one(pr,{"lr":.01},3,r,_sd_gate2.ADAM),pr,3);B,_=go(lambda r: adam.run(pr,{"lr":.01},3,r),pr,3); print("run_one plain Adam",np.abs(A-B).max())
A,_=go(lambda r:_sd_gate2.run_diag(pr,{"lr":.01},3,r,_sd_gate2.DIAG_PLAIN_ADAM),pr,3); print("run_diag plain Adam",np.abs(A-B).max())
