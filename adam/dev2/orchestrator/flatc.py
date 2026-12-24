import sys, numpy as np
sys.path.insert(0, "work")
from sched import factor
cs = [0.5, 1.0, 1.7, 2.5, 4.0, 7.0, 12.0, 24.0, 48.0]
print("log factor of the gap per pass, exact V, N = 400; columns c =", cs)
for f in (2000, 512, 128, 32, 8):
    print(f" n/D {f:5d} ", " ".join(f"{np.log(factor(np.full(400, c), 1 / f)):7.2f}" for c in cs), flush=True)
