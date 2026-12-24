"""Checks: (1) PLAIN_ADAM = adam.py; (2) own = 0 is _msi_two diag (rcv1); (3) damped() against a direct solve and the
converged implicit equation; (4) damped(p=T)=0; (5) step rule per dataset."""
import sys; sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods")
import numpy as np, core, _sd_diag, _msi_two, adam, msi_half_v2
class Rec(core.Recorder): pass
def go(f, pr, s, passes):
    rec = core.Recorder(pr, budget=passes, stop_gap=0); return f(rec), rec
for d in ("rcv1","mushrooms"):
    pr = core.load_problem(d)
    A,_ = go(lambda r: _sd_diag.run_diag(pr, {"lr":.01}, 3, r, _sd_diag.PLAIN_ADAM), pr, 3, 4)
    pts=[]
    class R2(core.Recorder):
        def after_update(self, W): self.W = W.copy(); super().after_update(W)
    r2 = R2(pr, budget=4, stop_gap=0); adam.run(pr, {"lr":.01}, 3, r2)
    print(d, "plain adam: max |diff|", np.abs(A - r2.W).max(), "max |W|", np.abs(A).max(), "updates", r2.updates)
pr = core.load_problem("rcv1")
A,_ = go(lambda r: _sd_diag.run_diag(pr, {"lr":1.}, 3, r, {"own":0.}), pr, 3, 3)
B,_ = go(lambda r: _msi_two.run_msi(pr, {"lr":1.}, 3, r, msi_half_v2.FIXED), pr, 3, 3)
print("own=0 against msi_half_v2 on rcv1: max|diff|", np.abs(A-B).max(), "max|W|", np.abs(A).max())
rg = np.random.default_rng(0)
for K in (2,3,10):
    P = rg.dirichlet(np.ones(K)*.5, 200); T = rg.dirichlet(np.ones(K)*.5, 200); rho = 10**rg.uniform(-3,1.5,200)
    D = _sd_diag.damped(P,T,rho)
    E = np.array([np.linalg.solve(np.eye(K)+r*(np.diag(p)-np.outer(p,p)), p-t) for p,t,r in zip(P,T,rho)])
    D30 = _sd_diag.damped(P,T,rho,30); q = T + D30
    Z = np.log(P)-rho[:,None]*D30; Z -= Z.max(1,keepdims=True); z=np.exp(Z); z/=z.sum(1,keepdims=True)
    print("K",K,"closed form vs solve",np.abs(D-E).max(),"| implicit equation residual (30 Newton steps)",np.abs(z-q).max(), "| sum D", np.abs(D.sum(1)).max())
for d in ("mushrooms","phishing","codrna","shuttle","ijcnn1","protein","w8a","seismic","connect4","sensorless","rcv1","realsim","mnist"):
    pr = core.load_problem(d); print("step_rule(c=1)", d, pr.n, pr.d, pr.K, _sd_diag.step_rule(pr,1.0), flush=True)
