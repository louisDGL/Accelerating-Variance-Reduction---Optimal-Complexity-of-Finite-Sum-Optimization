"""Do the running quantities of _ig4.run_few equal their definition?  python3 work/inv.py DATASET PASSES [JSON]
Hooks inserted by text replacement: (1) just before "R[idx], LP[idx] = cur, lp": recompute the estimate g from its definition with the data matrix; (2) at the
end of an update, after a refresh: Gbar, c, H against the sums over the table."""
import os, sys, re, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core
src = open(os.path.join(B, "methods", "_ig4.py")).read()
a = "        R[idx], LP[idx] = cur, lp;"; assert src.count(a) == 1
src = src.replace(a, "        HOOK1(dict(locals()))\n" + a)
a = "        rec.after_update(W)\n    LAST"; assert src.count(a) == 1
src = src.replace(a, "        HOOK2(dict(locals()))\n" + a)
stat = {"g": 0.0, "Gbar": 0.0, "c": 0.0, "H": 0.0, "n1": 0, "n2": 0, "Umin": 9.0, "sum_todo": 0}
rel = lambda x, y: float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))
def C_l(U, L, E): return ((L @ E.T) * U) @ E
def HOOK1(v):
    if v["t"] % 7 or stat["n1"] > 40: return
    p, n = v["prob"], v["n"]; X = p._X; Wt = v["W"]
    # before this update the table rows idx still hold their old entries; Gbar and c were already moved by tot
    R, LP, U, E = v["R"], v["LP"], v["U"], v["E"]; Z = X @ Wt.T; th = v["theta"]
    model = R + th * C_l(U, Z - LP, E)                       # predicted residual of every row
    true = core.residual_rows(Z, p._y); idx = v["idx"]; nb = v["nb"]
    w = np.zeros(n); nl = v["nleft"] + nb                    # nleft was already reduced by nb
    if nb: w[idx[:nb]] = nl / nb
    w[idx[nb:]] += 1.0
    g = ((model + w[:, None] * (true - model)).T @ X) / n + p.lam * Wt
    stat["g"] = max(stat["g"], rel(v["g"], g)); stat["n1"] += 1
    stat["sum_todo"] = max(stat["sum_todo"], abs(int(np.count_nonzero(v["todo"])) - v["nleft"]))
def HOOK2(v):
    if v["pending"] or stat["n2"] > 25: return
    p, n = v["prob"], v["n"]; X = p._X; R, LP, U, E, EQ = v["R"], v["LP"], v["U"], v["E"], v["EQ"]
    stat["Gbar"] = max(stat["Gbar"], rel(v["Gbar"], R.T @ X / n))
    stat["c"] = max(stat["c"], rel(v["c"], C_l(U, LP, E).T @ X / n))
    H = sum(np.kron(np.outer(EQ[l], EQ[l]), (X * U[:, l:l + 1]).T @ X / n) for l in range(v["L"])); stat["H"] = max(stat["H"], rel(v["H"], H))
    stat["Umin"] = min(stat["Umin"], float(U.min())); stat["n2"] += 1
ns = {"__name__": "ig4_hooked", "__file__": os.path.join(B, "methods", "_ig4.py"), "HOOK1": HOOK1, "HOOK2": HOOK2}
exec(compile(src, "_ig4_hooked", "exec"), ns)
opt = {"fresh": True, "ridge": 1.0, "imp": 0.25, "tau0": 0.7, "shr": 1.0}; opt.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
p = core.load_problem(sys.argv[1]); rec = core.Recorder(p, budget=float(sys.argv[2]), stop_gap=1e-9)
with np.errstate(all="ignore"): ns["run_few"](p, {}, 3, rec, opt)
print(sys.argv[1], opt, {k: (float("%.1e" % x) if isinstance(x, float) else x) for k, x in stat.items()}, flush=True)
