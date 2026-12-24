"""Point 1: own recount. The data matrix is reached through a proxy that logs, row by row, every access of the primitives.
For each backproject: the rows with a nonzero coefficient must have been charged (gradient or Gram item) since the previous use; what is not is printed."""
from common import *
import json, collections
import _ct_adam6 as v4
import run as harness


def load(ds):
    """A named problem, or "wide": 24,000 x 2,000, 5 classes, correlated features, rows of log-normal length (sigma 0.7); no reference (gap against F = 0)."""
    if ds != "wide": return core.load_problem(ds)
    rng = np.random.default_rng([7, 24000]); Z = rng.standard_normal((24000, 2000)) * np.arange(1, 2001) ** -0.5; X = (Z + 0.3 * rng.standard_normal((24000, 1))) @ np.linalg.qr(rng.standard_normal((2000, 2000)))[0]
    X *= np.exp(0.7 * rng.standard_normal((24000, 1))); X /= np.sqrt((X * X).mean(0)); T = rng.standard_normal((5, 2000)) * 0.1
    y = (X @ T.T + rng.gumbel(size=(24000, 5))).argmax(1); p = core.Problem("wide", X, y, 1.0 / 24000); f = os.path.join("work", "out", "wide_ref.json")
    if not os.path.exists(f):
        r = core.reference(p, 700, log=lambda *a: None); json.dump({"fref": r["fref"], "cert": r["cert"]}, open(f, "w"))
    r = json.load(open(f)); p.set_reference(r["fref"], r["cert"]); return p


class P(core.Problem):
    pass


def main(ds, passes=8.0, seed=10, kappa=1.0):
    prob = load(ds); n, K, d = prob.n, prob.K, prob.d; prob.b = 128
    prob.__class__ = P
    st = dict(grad=0, gram=0.0, bp_rows=0.0, bp_unpaid=0.0, late=0.0, late_all=0.0, sq=0.0, full=0.0, fs=0, prob_other=0, touched_free=0.0)
    last = {"idx": np.zeros(0, int)}; paid_now = np.zeros(n, bool); events = collections.Counter(); per_row = np.zeros(n)
    B = core.Problem
    def residuals(W, idx):
        st["grad"] += len(idx); last["idx"] = np.array(idx); per_row[idx] += 1; paid_now[:] = False; paid_now[idx] = True; events["residuals"] += 1
        assert len(np.unique(idx)) == len(idx)
        return B.residuals(prob, W, idx)
    def weighted_gram(idx=None, w=None):
        st["gram"] += (n if idx is None else len(idx)) / n; events["weighted_gram"] += 1
        if idx is not None: gram_since[idx] = True
        return B.weighted_gram(prob, idx, w)
    gram_since = np.zeros(n, bool)
    def backproject(Rb, idx, squared=False):
        nz = np.abs(Rb).sum(1) > 0; w = nz.sum() * Rb.shape[1] / (2.0 * K); st["bp_rows"] += w
        batch = np.isin(idx, last["idx"]).all()
        if not batch:
            events["backproject of other rows (pay)"] += 1; st["late"] += w; st["late_all"] += nz.sum()
            bad = nz & ~gram_since[idx]; st["bp_unpaid"] += bad.sum(); gram_since[:] = False
        else: events["backproject of rows just read" + (" (squares)" if squared else "")] += 1
        if squared: st["sq"] += w
        return B.backproject(prob, Rb, idx, squared=squared)
    def full_backproject(R, squared=False):
        st["full"] += R.shape[1] / (2.0 * K); events["full_backproject"] += 1
        return B.full_backproject(prob, R, squared=squared)
    def probabilities(Rb, idx=None):
        events["probabilities"] += 1
        if idx is None or not np.array_equal(idx, last["idx"]): st["prob_other"] += 1
        return B.probabilities(prob, Rb, idx)
    def feature_stats():
        st["fs"] += 1; return B.feature_stats(prob)
    for f in ("full_residuals", "hess_vec_residuals", "gram_matvec", "project"):
        setattr(prob, f, lambda *a, _f=f, **k: (_ for _ in ()).throw(RuntimeError("called " + _f)))
    for f in (residuals, weighted_gram, backproject, full_backproject, probabilities, feature_stats): setattr(prob, f.__name__, f)
    core.checkpoint_grid = fine
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    Ws = []
    W = v4.run(prob, seed, rec, {"kappa": kappa}); rec.finish()
    p = rec.points; hit = next((q for q in p if q[2] <= 1e-6), None); print("   gaps", ["%.1f: %.0e" % (q[0], q[2]) for q in p[::12]], "matrix passes per checkpoint", [round(q[3], 2) for q in p[::12]], "cert/scale %.0e" % (prob.cert / rec.scale), v4.LAST)
    print(f"{ds}: harness {prob.grads / n:.4f} passes + {prob.matrix:.4f} matrix; recount {st['grad'] / n:.4f} + {st['gram']:.4f}; difference {(prob.grads - st['grad']) / n:.1e}, {prob.matrix - st['gram']:.1e}")
    print(f"   1e-6 at {hit and round(hit[0], 3)} + {hit and round(hit[3], 3)}; free back-projection {st['bp_rows'] / n:.3f} pass-equivalents (half of the gradients would be {0.5 * st['grad'] / n:.3f}); of rows not of the running batch {st['late'] / n:.3f} "
          f"({st['late_all'] / n:.3f} row reads / n), rows used there without a paid Gram item: {st['bp_unpaid']:.0f}; squares {st['sq'] / n:.3f}; full (drift control) {st['full']:.2f}")
    print(f"   labels of other rows: {st['prob_other']}; feature_stats x{st['fs']}; {dict(events)}")
    # second run, plain problem: same seed, same result
    q = load(ds); r2 = core.Recorder(q, budget=passes, stop_gap=0.0); W2 = v4.run(q, seed, r2, {"kappa": kappa}); r2.finish()
    print(f"   second run identical: {np.array_equal(W, W2) and [x[2:] for x in p] == [x[2:] for x in r2.points]}", flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]: main(d, 14.0)
