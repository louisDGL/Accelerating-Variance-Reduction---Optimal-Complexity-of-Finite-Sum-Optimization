"""Recount of the data accesses of the integration engines (auditor audit_integ). Same tally as adam/dev2/auditor/recount.py, with a finer
reading of the free back-projections. Each call of backproject is put in one class:
  paired    its rows are the rows of the last charged residuals call
  part      its rows are a part of them
  gram      every row with a nonzero weight was paid by a weighted_gram call made since the last residuals call (same rows, same refresh)
  OTHER     anything else: a row read again without a charge
and the script counts, row by row, how many residual charges and how many back-projected columns / K each row received.
  python3 work/recount_integ.py METHOD DATASET CFG_JSON SEED PASSES [LAM]"""
import json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench")); sys.path.insert(0, os.path.join(os.getcwd(), "work"))
import numpy as np
import core, recount as rc, run as harness

class P2(rc.AuditProblem):
    def residuals(self, W, idx):
        self.__dict__["_gr"] = []; self.__dict__["_resrows"] = np.asarray(idx).copy()
        np.add.at(self._cnt_res, idx, 1)
        return rc.AuditProblem.residuals(self, W, idx)
    def weighted_gram(self, idx=None, w=None):
        i = np.arange(self.n) if idx is None else np.asarray(idx)
        self._gr.append(i.copy()); np.add.at(self._cnt_gram, i, 1)
        return rc.AuditProblem.weighted_gram(self, idx=idx, w=w)
    def backproject(self, Rb, idx, squared=False):
        idx = np.asarray(idx); last = self.__dict__.get("_resrows"); fn, ln = rc._caller()
        cls = "OTHER"
        if last is not None:
            if len(last) == len(idx) and np.array_equal(last, idx): cls = "paired"
            elif np.isin(idx, last).all(): cls = "part"
        if cls == "OTHER":
            nz = idx[np.abs(Rb).sum(axis=1) != 0]
            g = np.concatenate(self._gr) if self._gr else np.zeros(0, int)
            if np.isin(nz, g).all(): cls = "gram"
        k = (cls, fn, ln, bool(squared)); t = self._classes.setdefault(k, [0, 0.0]); t[0] += 1; t[1] += len(idx) * Rb.shape[1] / self.K / self.n
        np.add.at(self._cnt_bp, idx, Rb.shape[1] / self.K)
        return rc.AuditProblem.backproject(self, Rb, idx, squared=squared)

def go(method, ds, cfg, seed, passes, lam):
    prob = core.load_problem(ds, lam, "scaled"); prob.b = 128
    mod = harness.load_method(method); prob.__class__ = P2; t = rc.Tally(prob)
    object.__setattr__(prob, "_tally", t)
    for k, v in (("_cnt_res", np.zeros(prob.n)), ("_cnt_bp", np.zeros(prob.n)), ("_cnt_gram", np.zeros(prob.n)), ("_classes", {}), ("_gr", [])):
        prob.__dict__[k] = v
    r = harness.execute(prob, mod, cfg, seed, budget=passes, stop_gap=1e-9)
    return prob, t, r

if __name__ == "__main__":
    m, ds, cfg, seed, passes = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]); lam = sys.argv[6] if len(sys.argv) > 6 else "main"
    cfg = None if cfg == "default" else json.loads(cfg)
    p, t, r = go(m, ds, cfg, seed, passes, lam); n = p.n
    ok = abs(p.grads - t.grad) < 1e-6 and abs(p.matrix - t.matrix) < 1e-9 * max(1, p.matrix)
    print(f"{m} {ds} {lam} cfg {r['cfg']} seed {seed}: harness {p.grads / n:.6f} + {p.matrix:.6f}, mine {t.grad / n:.6f} + {t.matrix:.6f} -> {'EQUAL' if ok else 'DIFFERENT'}; "
          f"direct reads {len(t.direct)}, counter writes {len(t.writes)}, duplicates in a call {t.dup_rows}, labels on other rows {t.label_only}; before the first update {t.first_update and (round(t.first_update['my_grads'] / n, 4), round(t.first_update['my_matrix'], 4))}; status {r['status']}, last gap {r['points'][-1][2]:.2e}")
    for (c, fn, ln, sq), (k, w) in sorted(p._classes.items()):
        print(f"     {c:<7} {fn}:{ln} squared={sq} calls {k}, columns/K rows/n = {w:.3f}")
    print(f"     free back-projection work beyond the second half of the charged gradients: {(t.bp_work - 0.5 * t.grad) / n / (t.grad / n):+.3f} pass per charged pass; full {t.full_bp_work / n:.2f}; "
          f"rows back-projected and never charged: {int(np.count_nonzero((p._cnt_bp > 0) & (p._cnt_res == 0) & (p._cnt_gram == 0)))}; rows whose gram count > pairs x residual count (+1 for the sample at W_0): {int(np.count_nonzero(p._cnt_gram > (p.K * (p.K - 1) / 2) * p._cnt_res + 1))}")
    p2, t2, r2 = go(m, ds, cfg, seed, passes, lam)
    a = [[q[0], q[2], q[3], q[4]] for q in r["_rec"].points]; b = [[q[0], q[2], q[3], q[4]] for q in r2["_rec"].points]
    print(f"     second run {'IDENTICAL' if a == b else 'DIFFERS'}", flush=True)
