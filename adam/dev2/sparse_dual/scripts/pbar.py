"""rho of a row of mean norm at the start of a pass (c = lr pbar mean|x|^2 / b) in the matrix shape, per refresh."""
import sys; sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods")
import numpy as np, core, _sd_gate, sd_gate_all
best={"mushrooms":3.5,"phishing":.26,"codrna":.07,"shuttle":4.,"ijcnn1":.2,"w8a":.13,"seismic":.8,"connect4":.11,"sensorless":.7,"protein":.054}
L=[]; f0=_sd_gate.MatrixMoment._factor
def f(self): f0(self); L.append(self.pbar)
_sd_gate.MatrixMoment._factor=f
for d,lr in best.items():
    pr=core.load_problem(d); L.clear(); r2=pr.feature_stats()[0]
    rec=core.Recorder(pr,budget=5,stop_gap=1e-6); sd_gate_all.run(pr,{"lr":lr},0,rec)
    psi=1-r2.mean()**2/(r2*r2).mean(); dl=0.09*2**psi
    c=np.array(L)*r2.mean()/pr.b
    print(d,"psi %.2f p %.2f lr %.3g default %.3g | c at lr, per refresh:"%(psi,1-psi/2,lr,dl)," ".join("%.2g"%(x*lr) for x in c),"| lr for c=1 at refresh 0, 4, last: %.3g %.3g %.3g"%(1/c[0],1/c[min(4,len(c)-1)],1/c[-1]),flush=True)
