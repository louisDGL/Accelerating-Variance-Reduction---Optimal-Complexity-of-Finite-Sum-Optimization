import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pilot as P
o = dict(algo="soap", est="visit_imp", order="rr", gauge=True, sched="geo", eps=1e-8, freq=10, bias=True, rotate=True,
         beta1=0.9, full_threshold=600, beta2_frac=0.25, engine=4)
for ds in ("mushrooms", "w8a"):
    print(P.task(("imp", o, ds, {"lr": 0.032, "q": 0.75}, 0)), flush=True)
