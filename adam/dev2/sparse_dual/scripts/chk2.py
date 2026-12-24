import sys; sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods")
import numpy as np, core, _sd_gate, _sd_diag, _acc_ms_gate, acc_ms_gate, sd_gate, adam
class R2(core.Recorder):
    def after_update(self, W): self.W = W.copy(); super().after_update(W)
def go(f, pr, passes):
    r = R2(pr, budget=passes, stop_gap=0); f(r); return r.W, r
for d in ("mushrooms","protein","shuttle"):
    pr = core.load_problem(d)
    A,ra=go(lambda r: sd_gate.run(pr,{"lr":.1},3,r),pr,3); B,rb=go(lambda r: acc_ms_gate.run(pr,{"lr":.1},3,r),pr,3)
    print(d,"sd_gate = acc_ms_gate:",np.abs(A-B).max(),np.abs(A).max(),ra.updates)
pr=core.load_problem("rcv1")
A,_=go(lambda r: sd_gate.run(pr,{"lr":1.8},3,r),pr,3); B,_=go(lambda r: _sd_diag.run_diag(pr,{"lr":1.8},3,r,{}),pr,3)
print("diag same as _sd_diag",np.abs(A-B).max())
A,_=go(lambda r: _sd_gate.run_diag(pr,{"lr":.01},3,r,_sd_gate.DIAG_PLAIN_ADAM),pr,3); B,_=go(lambda r: adam.run(pr,{"lr":.01},3,r),pr,3)
print("plain adam",np.abs(A-B).max(), np.abs(A).max())
