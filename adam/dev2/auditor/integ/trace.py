"""python3 work/trace.py DATASET SEED BUDGET JSON [LAM]: one run of _ig4 with, at every checkpoint of the 1/8 grid, the gap, theta, the step length ln, the share of clipped steps, the
re-read rows per charged row, the lowest and highest eigenvalue ratio of the present Hessian (at W, computed off the count) against V + lam I."""
import os, sys, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, scipy.linalg as sla
core.checkpoint_grid = lambda budget: [0.25 + 0.125 * i for i in range(int(8 * budget) - 1)]
src = open(os.path.join(B, "methods", "_ig4.py")).read(); a = "        rec.after_update(W)\n    LAST"; assert src.count(a) == 1
src = src.replace(a, "        HOOK(dict(locals()))\n" + a); log = []; st = {"t": 0, "cl": 0, "nq": 0, "ln": 0.0, "k": 0}
def HOOK(loc):
    p = prob; st["k"] += 1
    if p.grads / p.n < 0.25 + 0.125 * len(log): return
    v = loc; X, W = p._X, v["W"]; P = core.softmax_rows(X @ W.T); H = sum(np.kron(np.outer(v["EQ"][l], v["EQ"][l]), (X * (P[:, v["ia"][l]] * P[:, v["ic"][l]])[:, None]).T @ X / p.n) for l in range(v["L"]))
    M = v["V"] + p.lam * np.eye(v["D"]); ev = sla.eigh(H + p.lam * np.eye(v["D"]), M, eigvals_only=True)
    F = p.objective(W); g = p.value_and_grad(W)[1]; est = v["g"]; q = lambda z: float(z.ravel() @ sla.solve(M, (v["Q"].T @ z).ravel())) if z.shape[0] == v["K1"] else float((v["Q"].T @ z).ravel() @ sla.solve(M, (v["Q"].T @ z).ravel()))
    log.append((p.grads / p.n, p.matrix, (F - p.fref) / (p.f0 - p.fref), v["theta"], v["ln"], v["clipped"] - st["cl"], v["t"] - st["t"], (v["nq"] - st["nq"]) / p.n, ev[0], ev[-1], (q(est - g) / max(q(g), 1e-300)) ** 0.5)); st["cl"], st["t"], st["nq"] = v["clipped"], v["t"], v["nq"]
    print("pass %.2f mp %.2f gap %.1e theta %.2f ln %.2e clipped %d/%d reread %.3f  H/V eig %.2f..%.2f  err(g)/|g| %.2f" % log[-1], flush=True)
ns = {"__name__": "x", "__file__": os.path.join(B, "methods", "_ig4.py"), "HOOK": HOOK}; exec(compile(src, "_ig4_hooked", "exec"), ns)
prob = core.load_problem(sys.argv[1], sys.argv[5] if len(sys.argv) > 5 else "main"); opt = {"fresh": True, "ridge": 1.0, "imp": 0.25, "tau0": 0.7, "shr": 1.0}; o2 = json.loads(sys.argv[4]); cfg = {"lr": o2.pop("lr", 0.25)}; opt.update(o2)
rec = core.Recorder(prob, budget=float(sys.argv[3]), stop_gap=1e-9)
with np.errstate(all="ignore"): ns["run_few"](prob, cfg, int(sys.argv[2]), rec, opt)
