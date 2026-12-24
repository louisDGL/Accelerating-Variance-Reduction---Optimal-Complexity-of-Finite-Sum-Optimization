"""A diverging run looked at closely (version 2): python3 div.py dataset lam seed passes [json options]"""
from common import *
import json
import _ct_adam2 as v2
core.checkpoint_grid = fine
ds, lam, seed, budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); opt = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
p = core.load_problem(ds, lam); rec = core.Recorder(p, budget=budget, stop_gap=1e-7); f = v2.feed(p, seed, rec, opt); T = f.T; full = p._X; nxt = [0]
o = f.step
def step(m, V):
    s = o(m, V)
    if p.grads >= nxt[0]:
        nxt[0] += p.n / 4; W = cur[0]; lp = np.log(core.softmax_rows(full @ W.T)); st = T.seen
        dz = full @ s.T; dz = dz - (np.exp(lp) * dz).sum(1, keepdims=True); real = np.sqrt((np.exp(lp) * dz ** 2).sum(1)); tr = (T.Q.T @ s).ravel()
        Str = np.sqrt(max(2 * ((T.psum / T.nseen) @ ((s @ f.Sigma) * s).sum(1)), 0)); i = int(np.argmax(np.abs(dz).max(1)))
        S = full.T @ full / p.n; Xs = np.sqrt((s @ S * s).sum(1)); Ss = np.sqrt((s @ f.Sigma * s).sum(1))
        j = np.abs(s[0]) * 1.0; top = np.argsort(-j)[:3]
        q = np.exp(lp); Ht = (full * (q[:, 0] * q[:, 1])[:, None]).T @ full / p.n * 2 if p.K == 2 else None
        r = float(tr @ T.H @ tr) / float(s[0] @ Ht @ s[0] * 2 / 1.0) if Ht is not None else np.nan
        print(f"pass {p.grads / p.n:.2f} first {f.first} gap {(p.objective(W) - p.fref) / rec.scale:.1e} | ratio {f.val.ratio:.2f} limit {f.val.limit:.2e} theta {f.theta:.2f} shortened {f.shortened}/{f.t} | step: predicted length {Str:.1e}, true rms on the data / same with Sigma {Xs.max() / max(Ss.max(), 1e-300):.2f}, largest move of a row {np.abs(dz).max():.2f} (row {i}, norm2 {f.norm2[i]:.0f}, mean {f.norm2.mean():.0f}) | s'H_table s / s'H_true s {r:.2f} | largest coordinates {[(int(t), round(float(s[0][t]), 3), int((full[:, t] != 0).sum())) for t in top]}, |W| {np.abs(W).max():.1f}", flush=True)
    return s
f.step = step; cur = [np.zeros((p.K, p.d))]; oa = rec.after_update
def after(W): cur[0] = W; oa(W)
rec.after_update = after
with np.errstate(all="ignore"): v2.adam(p, rec, f)
print(ds, lam, seed, opt, rec.status, [(q[0], "%.0e" % q[2]) for q in rec.points][-1], f.report())
