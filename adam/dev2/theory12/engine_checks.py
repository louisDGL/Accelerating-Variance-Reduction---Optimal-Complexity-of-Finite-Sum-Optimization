"""Note T10: checks of the statements (a), (b), (d), (e), (f), (g) on the engine itself (adam/bench/methods/_ct_adam12.py), with small random problems (part f3: the small digits set of the development sets, opened data).

Parts (each under two minutes on one core):
  a   the predicted gradient G: the value kept without matrix products against J + H[W] + lam W; G changes by - eta mh at a step; factor per update near the minimizer
  b   the estimator: its mean over the random order of the rows not read, against grad F minus the error of the table on the rows of the pass already read
  d   the floor on the kept curvature: K = 12, with `mass` = 4 and without it
  e   the function `thinned`: no bias, number kept, variance; the inverse of a thinned curvature with and without the prior worth D rows
  g   invariances: scaling of the data with the ridge, permutation and rotation of the features, permutation of the classes, columns of sum zero
  b2  the same in the first pass with a few long rows, which speak for themselves: the extra bias of the remark of the note
  g2  the causes of the two invariances that fail: the diagonal correction of S and the ridge of the first pass are switched off (here only)
  g3  rescaling of single features over 8 seeds and three draws of the factors: slower in law, or only another path?
  g4  the same with pieces of the engine switched off (here only), to look for the cause
  g5 K  all the pieces that see the units of the features made blind (here only), then one put back at a time; K = 2 or 3
  g6  a ridge of the first pass in the units of each feature (here only): invariance and speed
  e2  the price of the budget of the payments, in updates and in reads (gradient passes + matrix passes)
  f2 S [n]  small n in the engine itself: n = 1000 (or the n given), batches 16 to 250; S = D20, D200 or D200K11
  f3 B...  the same on the small digits set of the development sets (opened data, n = 1797), for the batches given
  g7  which part of the diagonal correction of S sees the units: only its first-pass term?
Usage: python3 engine_checks.py a|b|b2|d|e|e2|f2 S [n]|f3 B...|g|g2|g3|g4|g5 K|g6|g7
"""
import copy, hashlib, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(os.path.dirname(os.path.dirname(HERE)), "bench")
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.join(BENCH, "methods"))
sys.path.insert(0, HERE)
import core  # noqa: E402
import _ct_adam12 as engine  # noqa: E402
from devcount import newton, softmax  # noqa: E402


def make(n, d, K, seed, rho=2.0, equal_length=False, lam=None, X=None, y=None, shift=0.0):
    rng = np.random.default_rng(seed)
    if X is None:
        X = rng.standard_normal((n, d)) + shift
        if equal_length:
            X *= np.sqrt(d) / np.linalg.norm(X, axis=1, keepdims=True)
        W0 = rng.standard_normal((K, d)) * rho / np.sqrt(d)
        P = softmax(X @ W0.T)
        y = (P.cumsum(1) < rng.random(n)[:, None]).sum(1).clip(0, K - 1)
        y[:K] = np.arange(K)                                    # every class is present
    prob = core.Problem("synthetic", np.ascontiguousarray(X), y, (1.0 / n) if lam is None else lam)
    Ws, _ = newton(prob._X, prob._y, prob.K, prob.lam)
    prob.set_reference(prob.objective(Ws), 1e-15)
    return prob, Ws


def loop(prob, seed, opts, passes, hook=None, most=None):
    """The loop of engine.adam, with a hook after each step."""
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    rec._grid = []
    table = engine.shape(prob)(prob, seed, rec, opts)
    W, m, t = np.zeros((prob.K, prob.d)), 0.0, 0
    while rec.room(table.b) and (most is None or t < most):
        t += 1
        g = table.gradient(W)
        m = table.beta1 * m + (1.0 - table.beta1) * g
        table.second_moment()
        mh = m / (1.0 - table.beta1 ** t)
        Gb = None if table.G is None else table.G.copy()
        Wn = W - table.step(mh)
        if hook is not None:
            hook(table, t, W, Wn, g, mh, Gb)
        W = Wn
    return W, table


def fingerprint():
    return hashlib.md5(open(engine.__file__, "rb").read()).hexdigest()[:10]


# ------------------------------------------------------------------------------------------------ (a)
def part_a():
    print("PART a. Engine file: md5 %s. Problem: n = 4000, d = 12, K = 3 (D = 24), ridge 1/n, 6 passes, seed 0." % fingerprint())
    prob, Ws = make(4000, 12, 3, 1)
    Hs = None
    for beta1 in (0.0, 0.3):
        acc = {"tracked": 0, "recomputed": 0, "err": 0.0, "fit": 0.0, "eta": [], "ratio": [], "first": 0, "gap": []}
        def hook(tb, t, W, Wn, g, mh, Gb):
            if tb.first:
                acc["first"] = t
            ref = tb.Jbar + tb.product(tb.H, Wn) + prob.lam * Wn
            if tb.G is None:
                acc["recomputed"] += 1
                return
            acc["tracked"] += 1
            acc["err"] = max(acc["err"], np.abs(tb.G - ref).max() / np.abs(ref).max())
            if Gb is not None:
                eta = float(np.vdot(Gb - tb.G, mh) / np.vdot(mh, mh))
                acc["fit"] = max(acc["fit"], np.abs(tb.G - Gb + eta * mh).max() / np.abs(eta * mh).max())
                acc["eta"].append(eta)
                if not tb.first:
                    acc["ratio"].append((prob.grads / prob.n, np.linalg.norm(tb.G) / np.linalg.norm(Gb), np.linalg.norm(mh - Gb) / np.linalg.norm(Gb)))
            acc["gap"].append((prob.grads / prob.n, (prob.objective(Wn) - prob.fref) / (prob.f0 - prob.fref)))
        W, tb = loop(prob, 0, {"beta1": beta1}, 6, hook)
        eta = tb.lr
        roots = np.roots([1.0, -(1 + beta1 - eta * (1 - beta1)), beta1])
        print("  beta1 = %.1f: b = %d, lr = %.3f; first pass ends at update %d; G kept at %d updates and computed again at %d (first pass, and after each payment)"
              % (beta1, tb.b, eta, acc["first"], acc["tracked"], acc["recomputed"]))
        print("     largest relative difference between the kept G and J + H[W] + lam W: %.1e" % acc["err"])
        print("     G(after) - G(before) = - eta mh: largest relative misfit %.1e; eta: median %.4f, smallest %.4f (lr = %.4f)" % (acc["fit"], np.median(acc["eta"]), np.min(acc["eta"]), eta))
        r, gp = np.array(acc["ratio"]), np.array(acc["gap"])
        print("     1 - eta = %.4f; larger modulus of the roots of z^2 - (1 + b1 - eta(1 - b1)) z + b1: %.4f; per pass of %.1f updates: %.1e" % (1 - eta, np.abs(roots).max(), prob.n / tb.b, np.abs(roots).max() ** (prob.n / tb.b)))
        for lo, hi in ((1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0)):
            q = r[(r[:, 0] > lo) & (r[:, 0] <= hi)]
            if len(q) and (gp[:, 0] <= lo).any():
                g_lo, g_hi = gp[gp[:, 0] <= lo][-1, 1], gp[gp[:, 0] <= hi][-1, 1]
                print("     rows read %.0f to %.0f n: |G after the step| / |G before it|: median %.3f (quartiles %.3f, %.3f); |correction of the batch| / |G|: median %.2f; relative gap %.1e -> %.1e"
                      % (lo, hi, np.median(q[:, 1]), np.quantile(q[:, 1], 0.25), np.quantile(q[:, 1], 0.75), np.median(q[:, 2]), g_lo, g_hi))
        print("     final relative gap %.1e" % ((prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)))
    # the recursion itself, on numbers: G_(t+1) = G_t - eta mh_t with the bias correction
    print("  Recursion with a table without error (scalar): modulus of G_t^(1/t) after 60 updates, against the larger root")
    for beta1, eta in ((0.0, 0.5), (0.3, 0.5), (0.3, 0.125), (0.3, 0.292), (0.5, 0.5), (0.9, 0.5)):
        G, m, seq = 1.0, 0.0, []
        for t in range(1, 400):
            m = beta1 * m + (1 - beta1) * G
            G = G - eta * m / (1 - beta1 ** t)
            seq.append(abs(G))
        k = 60
        rate = (max(seq[k - 5:k + 5]) / max(seq[k // 2 - 5:k // 2 + 5])) ** (1.0 / (k - k // 2)) if seq[k] > 0 else 0.0
        print("     beta1 = %.2f, eta = %.3f: measured %.4f, larger root %.4f, 1 - eta = %.4f"
              % (beta1, eta, rate, np.abs(np.roots([1.0, -(1 + beta1 - eta * (1 - beta1)), beta1])).max(), 1 - eta))


# ------------------------------------------------------------------------------------------------ (b)
def table_errors(tb, prob, W):
    """e_i(W) for every row: what the table does not predict; zero rows never read have J = U = 0, so e is their residual."""
    R = core.residual_rows(prob._X @ W.T, prob._y)
    P = R.copy()
    P[np.arange(prob.n), prob._y] += 1.0
    l = np.log(np.maximum(P, 1e-300))
    return R - tb.J - ((l @ tb.E.T) * tb.U) @ tb.E, R


def part_b():
    print("PART b. Engine file: md5 %s. n = 3000, d = 10, K = 3, ridge 1/n, seed 0; the state is frozen before one update and the order of the rows" % fingerprint())
    print("not read yet in the pass is drawn again 3000 times.")
    for name, kw, stop in (("rows of equal length, second pass, early", dict(equal_length=True), 1.4), ("rows of equal length, second pass, late", dict(equal_length=True), 1.85),
                           ("Gaussian rows (long rows are drawn), second pass, late", {}, 1.85), ("rows of equal length, first pass", dict(equal_length=True), 0.5)):
        prob, Ws = make(3000, 10, 3, 2, **kw)
        b = 128
        W, tb = loop(prob, 0, {}, 6, most=int(stop * prob.n / b))
        E, R = table_errors(tb, prob, W)
        V = E[:, :, None] * prob._X[:, None, :]                          # e_i x_i^T for every row
        grad = R.T @ prob._X / prob.n + prob.lam * W
        G = tb.Jbar + tb.product(tb.H, W) + prob.lam * W
        ident = np.abs(grad - G - V.sum(0) / prob.n).max() / np.abs(grad).max()
        rng = np.random.default_rng(7)
        diffs, gs, b1s, others, exact, var_pred = [], [], [], [], 0.0, []
        for r in range(3000):
            c = copy.copy(tb)                                           # a shallow copy: gradient() writes arrays, so copy those
            for k, v in tb.__dict__.items():
                if isinstance(v, np.ndarray):
                    setattr(c, k, v.copy())
            c.waiting, c.stats, c.rng = [], dict(tb.stats), np.random.default_rng(rng.integers(1 << 30))
            c.order[c.pos:] = rng.permutation(c.order[c.pos:])
            todo, got, rows = c.todo.copy(), {}, c.rows
            def spy():
                got["new"], got["other"] = rows()
                return got["new"], got["other"]
            c.rows = spy
            apart = c.stats["apart"]
            g = c.gradient(W)
            new, other = got["new"], got["other"]
            if c.stats["apart"] != apart:
                continue
            todo[other] = False
            u = int(todo.sum())                                         # rows not read yet in the pass, the new ones included
            exact = max(exact, np.abs(g - G - (u / (prob.n * len(new))) * V[new].sum(0) - V[other].sum(0) / prob.n).max() / np.abs(g).max())
            done = ~todo
            done[other] = False                                         # read now: exact
            diffs.append(g - (grad - V[done].sum(0) / prob.n))
            gs.append(g - V[other].sum(0) / prob.n)
            b1s.append(len(new))
            others.append(len(other))
            pop = float(((V[todo] - V[todo].mean(0)) ** 2).sum() / u)
            var_pred.append(u * u / (prob.n ** 2 * len(new)) * (u - len(new)) / (u - 1.0) * pop)
        diffs, gs = np.array(diffs), np.array(gs)
        mean, se = diffs.mean(0), diffs.std(0) / np.sqrt(len(diffs))
        done = ~tb.todo
        print("  %s: update %d, %d rows of the pass not read yet, new rows per update %.1f, others %.1f" % (name, tb.t + 1, int(tb.todo.sum()), np.mean(b1s), np.mean(others)))
        print("     grad F = G + (1/n) sum_i e_i x_i^T: relative misfit %.1e;   g = G + (u/(n b1)) sum_new e_i x_i^T + (1/n) sum_others e_i x_i^T: %.1e" % (ident, exact))
        print("     |mean of g - prediction| = %.2e; statistical error of this mean %.2e; size of the predicted bias %.2e; |grad F| = %.2e"
              % (np.linalg.norm(mean), np.linalg.norm(se), np.linalg.norm(V[done].sum(0)) / prob.n, np.linalg.norm(grad)))
        print("     variance of the part of the new rows (sum over the entries): measured %.3e, formula %.3e" % (float(gs.var(0).sum()), float(np.mean(var_pred))))


def part_b2():
    """Remark of the note on the rows that speak for themselves (first pass): the long rows not read yet are counted as average rows."""
    print("PART b2. Engine file: md5 %s. n = 3000, d = 10, K = 3, ridge 1/n; rows of equal length, except 4 %% of them 4 times longer (|x|^2 16 times the others;" % fingerprint())
    print("threshold `apart`: 5 times the mean). The state is frozen before one update of the FIRST pass and the order of the rows not read is drawn again 4000 times.")
    n, d, K, b = 3000, 10, 3, 128
    rng0 = np.random.default_rng(11)
    X = rng0.standard_normal((n, d))
    X *= np.sqrt(d) / np.linalg.norm(X, axis=1, keepdims=True)
    long = rng0.random(n) < 0.04
    X[long] *= 4.0
    W0 = rng0.standard_normal((K, d)) * 2.0 / np.sqrt(d)
    P = softmax(X @ W0.T / np.where(long, 4.0, 1.0)[:, None])          # the labels do not depend on the length
    y = (P.cumsum(1) < rng0.random(n)[:, None]).sum(1).clip(0, K - 1)
    y[:K] = np.arange(K)
    prob, Ws = make(n, d, K, 0, X=X, y=y)
    for stop in (0.3, 0.6):
        W, tb = loop(prob, 0, {}, 6, most=int(stop * n / b))
        assert tb.first
        E, R = table_errors(tb, prob, W)
        V = E[:, :, None] * prob._X[:, None, :]
        grad = R.T @ prob._X / n + prob.lam * W
        G = tb.Jbar + tb.product(tb.H, W) + prob.lam * W
        T = tb.todo.copy()
        Tfar, Tnear = T & long, T & ~long
        rng = np.random.default_rng(7)
        d0, d1, exact, nfar, mismatch, sizes = [], [], 0.0, [], 0, []
        for r in range(4000):
            c = copy.copy(tb)
            for k, v in tb.__dict__.items():
                if isinstance(v, np.ndarray):
                    setattr(c, k, v.copy())
            c.waiting, c.stats, c.rng = [], dict(tb.stats), np.random.default_rng(rng.integers(1 << 30))
            c.order[c.pos:] = rng.permutation(c.order[c.pos:])
            got, rows = {}, c.rows
            def spy():
                got["new"], got["other"] = rows()
                return got["new"], got["other"]
            c.rows = spy
            g = c.gradient(W)
            new, other = got["new"], got["other"]
            far = c.norm2[new] > c.o["apart"] * c.norm2.sum() / max(1, tb.nseen + len(new))
            if far.all() or not np.array_equal(far, long[new]):
                mismatch += 1
                continue
            u, b1 = int(T.sum()) - int(far.sum()), int((~far).sum())
            exact = max(exact, np.abs(g - G - (u / (n * b1)) * V[new[~far]].sum(0) - V[new[far]].sum(0) / n - V[other].sum(0) / n).max() / np.abs(g).max())
            done = ~T
            done[other] = False
            base = grad - V[done].sum(0) / n                               # the mean without rows that speak for themselves
            bias = -(1.0 - len(new) / T.sum()) * (V[Tfar] - V[Tnear].mean(0)).sum(0) / n
            d0.append(g - base)
            d1.append(g - base - bias)
            nfar.append(int(far.sum()))
            sizes.append(np.linalg.norm(bias))
        d0, d1 = np.array(d0), np.array(d1)
        se = np.linalg.norm(d0.std(0) / np.sqrt(len(d0)))
        print("  first pass, update %d: %d rows not read, %d of them long; long rows per block %.2f; replicates used %d, set aside %d (the rule of the engine did not split the block as the lengths do)"
              % (tb.t + 1, int(T.sum()), int(Tfar.sum()), np.mean(nfar), len(d0), mismatch))
        print("     form of g with the long rows at weight 1/n and u lowered: largest relative misfit %.1e" % exact)
        print("     |mean of g - (grad F - rows already read)| = %.2e   (statistical error %.2e): the plain formula of the mean is off by this much"
              % (np.linalg.norm(d0.mean(0)), se))
        print("     with the term -(1 - b'/|T|)(1/n) sum over the long rows not read of (v_i - mean of the others): |mean| = %.2e; size of this term %.2e; |grad F| = %.2e"
              % (np.linalg.norm(d1.mean(0)), float(np.mean(sizes)), np.linalg.norm(grad)))


# ------------------------------------------------------------------------------------------------ (d)
def part_d():
    print("PART d. Engine file: md5 %s. K = 12 classes, d = 10 (D = 110, 66 weights per row), n = 6000, ridge 1/n, 8 passes, seeds 0 and 1." % fingerprint())
    print("`rho`: norm of the model that draws the labels (small: no row is confident, its 66 weights are all of the same order).")
    for rho, shift in ((0.5, 0.0), (1.5, 0.0), (4.0, 3.0)):
        prob, Ws = make(6000, 10, 12, 3, rho=rho, shift=shift)
        for mass in (4.0, 0.0):
            for seed in (0, 1):
                acc = {"ratio": [], "gap": [], "long": []}
                def hook(tb, t, W, Wn, g, mh, Gb):
                    if not tb.first:
                        acc["ratio"].append(float(np.einsum("qii->", tb.H)) * prob.n / (0.5 * float(tb.k @ tb.norm2)))
                    acc["gap"].append((prob.objective(Wn) - prob.fref) / (prob.f0 - prob.fref))
                    if not np.isfinite(acc["gap"][-1]) or acc["gap"][-1] > 1e6:
                        raise FloatingPointError
                try:
                    W, tb = loop(prob, seed, {"mass": mass}, 8, hook)
                    status = ""
                except FloatingPointError:
                    status = " DIVERGED (run stopped above a gap of 1e6)"
                r, gp = np.array(acc["ratio"]), np.array(acc["gap"])
                first = prob.n // 128
                line = "  rho = %.1f, features of mean %.0f, mass = %g, seed %d:%s kept trace / true trace after the first pass: smallest %.4f, median %.3f, last %.3f;" % (rho, shift, mass, seed, status, r.min(), np.median(r), r[-1])
                if not status:
                    # direction by direction: the kept curvature against the curvature of the same rows at their last visit
                    P = np.exp(tb.l)
                    true = np.array([prob._X.T @ (prob._X * (P[:, a] * P[:, c])[:, None]) / prob.n for a, c in zip(tb.a, tb.c)])
                    def full(H):
                        K1, d = prob.K - 1, prob.d
                        M = (tb.blocks.T @ H.reshape(len(H), -1)).reshape(K1, K1, d, d).transpose(0, 2, 1, 3).reshape(K1 * d, K1 * d)
                        return M + prob.lam * np.eye(K1 * d)
                    ev = np.linalg.eigvals(np.linalg.solve(full(tb.H), full(true))).real
                    line += " rebalanced payments %d; at the end, eigenvalues of (kept + lam)^-1 (true + lam): %.2f to %.1f, lr x largest = %.2f (stable below 2);" % (tb.stats["balanced"], ev.min(), ev.max(), tb.lr * ev.max())
                print(line)
                print("     relative gap: at the end of pass 1: %.1e, smallest %.1e, largest after pass 1: %.1e, last %.1e" % (gp[min(first, len(gp) - 1)], gp.min(), gp[min(first, len(gp) - 1):].max(), gp[-1]))


# ------------------------------------------------------------------------------------------------ (e)
def part_e():
    print("PART e. Engine file: md5 %s." % fingerprint())
    rng = np.random.default_rng(5)
    rows, P = 400, 6
    target = rng.random((rows, P)) ** 3 * 0.25
    old = np.where(rng.random((rows, P)) < 0.3, target * rng.uniform(0.0, 4.0, (rows, P)), 0.0)
    n2 = rng.chisquare(10, rows)[:, None]
    change = target - old
    size = np.abs(change) * n2
    budget = 0.25 * rows
    tot, tot2, kept, neg, reps = np.zeros_like(change), np.zeros_like(change), 0.0, 0, 4000
    for r in range(reps):
        c = engine.thinned(change, old, size, budget, rng)
        tot += c
        tot2 += c * c
        kept += np.count_nonzero(c)
        neg += int((old + c < -1e-15).sum())
    mean = tot / reps
    se = np.sqrt(np.maximum(tot2 / reps - mean ** 2, 0) / reps)
    z = (mean - change)[se > 0] / se[se > 0]
    print("  thinned(): %d changes, budget %.0f. Mean of the kept change minus the change, in standard errors: mean %.3f, root mean square %.3f (1 if no bias); largest %.1f"
          % (change.size, budget, z.mean(), np.sqrt((z ** 2).mean()), np.abs(z).max()))
    print("     changes kept per call: %.1f (budget %.0f; more when a weight must stay nonnegative); kept weights below zero: %d" % (kept / reps, budget, neg))
    # the total curvature, weighted by |x|^2: variance of the thinned total against sum size^2 (1/pr - 1)
    s = np.sort(size[size > 0])[::-1]
    room, tail = budget - np.arange(len(s)), np.cumsum(s[::-1])[::-1]
    th = np.where(room > 0, tail / np.maximum(room, 1e-300), np.inf)
    j = np.flatnonzero(s <= th)
    pr = np.minimum(1.0, size / th[j[0]])
    pr = np.maximum(pr, np.where((change < 0) & (old > 0), -change / np.maximum(old, 1e-300), 0.0))
    var_formula = float((size ** 2 * (1.0 / np.maximum(pr, 1e-300) - 1.0))[size > 0].sum())
    tots = np.array([float((engine.thinned(change, old, size, budget, rng) * n2).sum()) for r in range(4000)])
    print("     total of (kept change x |x|^2): mean %.2f (exact %.2f), variance %.1f (sum of size^2 (1/pr - 1) = %.1f)" % (tots.mean(), float((change * n2).sum()), tots.var(), var_formula))
    unif = float((size ** 2)[size > 0].sum() * (1.0 / (budget / np.count_nonzero(size)) - 1.0))
    print("     the same variance if every change were kept with the same probability: %.1f" % unif)
    print("  The inverse of a thinned curvature (Gaussian rows, true curvature I, D = 20): mean of tr(M^-1)/D over 300 draws; 1 = no overshoot")
    D = 20
    print("     rows seen N      p     kept rows   no prior    prior worth D rows   exact curvature of the N rows")
    for N, p in ((40, 1.0), (80, 0.25), (160, 0.25), (320, 0.25), (1280, 0.25), (320, 1.0)):
        a = {"no": [], "prior": [], "exact": []}
        for r in range(300):
            A = rng.standard_normal((N, D))
            keep = (rng.random(N) < p) / p
            Hk = (A * keep[:, None]).T @ A / N
            w = D / (D + N)
            a["no"].append(np.trace(np.linalg.pinv(Hk, rcond=1e-10)) / D if np.count_nonzero(keep) > D else np.inf)
            a["prior"].append(np.trace(np.linalg.inv((1 - w) * Hk + w * np.trace(Hk) / D * np.eye(D))) / D)
            a["exact"].append(np.trace(np.linalg.inv(A.T @ A / N)) / D)
        print("     %8d   %5.2f   %8.0f   %9.3f   %12.3f   %18.3f" % (N, p, N * p, np.median(a["no"]), np.median(a["prior"]), np.median(a["exact"])))


# ------------------------------------------------------------------------------------------------ (g)
def path(prob, seed, updates, opts=None):
    gaps = []
    def hook(tb, t, W, Wn, g, mh, Gb):
        gaps.append((prob.objective(Wn) - prob.fref) / (prob.f0 - prob.fref))
    W, tb = loop(prob, seed, opts or {}, 50, hook, most=updates)
    return np.array(gaps), W


def part_g():
    print("PART g. Engine file: md5 %s. n = 3000, d = 10, ridge 1/n, seed 0, 60 updates (2.5 passes)." % fingerprint())
    def rel(a, b):
        k = min(len(a), len(b))
        return float(np.max(np.abs(a[:k] - b[:k]) / np.maximum(np.abs(a[:k]), 1e-300)))
    for K in (2, 3):
        prob, Ws = make(3000, 10, K, 4)
        X, y, lam = prob._X, prob._y, prob.lam
        g0, W0 = path(prob, 0, 60)
        print("  K = %d: relative gap after 20, 40, 60 updates: %.2e %.2e %.2e; largest |column sum of W|: %.1e" % (K, g0[19], g0[39], g0[59], np.abs(W0.sum(0)).max()))
        rng = np.random.default_rng(9)
        s = 7.3
        p2 = core.Problem("s", s * X, y, s * s * lam); p2.set_reference(prob.fref, 1e-15)
        g1, W1 = path(p2, 0, 60)
        print("     data x %.1f and ridge x %.1f^2: largest relative difference of the gaps, updates 1-20 / 1-60: %.1e / %.1e; of W x s: %.1e" % (s, s, rel(g0[:20], g1[:20]), rel(g0, g1), np.abs(W1 * s - W0).max() / np.abs(W0).max()))
        p3 = core.Problem("s", s * X, y, lam, ); W3s, _ = newton(p3._X, y, K, lam); p3.set_reference(p3.objective(W3s), 1e-15)
        g3, _ = path(p3, 0, 60)
        print("     data x %.1f, same ridge (another problem): gaps after 20, 40, 60 updates: %.2e %.2e %.2e" % (s, g3[19], g3[39], g3[59]))
        perm = rng.permutation(X.shape[1])
        p4 = core.Problem("s", np.ascontiguousarray(X[:, perm]), y, lam); p4.set_reference(prob.fref, 1e-15)
        g4, _ = path(p4, 0, 60)
        print("     features permuted: updates 1-20 / 1-60: %.1e / %.1e" % (rel(g0[:20], g4[:20]), rel(g0, g4)))
        Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
        p5 = core.Problem("s", np.ascontiguousarray(X @ Q), y, lam); p5.set_reference(prob.fref, 1e-15)
        g5, _ = path(p5, 0, 60)
        print("     features rotated (same problem): updates 1-20 / 1-60: %.1e / %.1e; gaps after 20, 40, 60: %.2e %.2e %.2e" % (rel(g0[:20], g5[:20]), rel(g0, g5), g5[19], g5[39], g5[59]))
        A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
        p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
        p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
        g6, _ = path(p6, 0, 60); g7, _ = path(p7, 0, 60)
        print("     ridge 1e-12, features rescaled one by one by factors between 0.22 and 4.5 (the same problem up to rounding): gaps after 20, 40, 60: %.2e %.2e %.2e against %.2e %.2e %.2e"
              % (g6[19], g6[39], g6[59], g7[19], g7[39], g7[59]))
        cp = rng.permutation(K) if K > 2 else np.array([1, 0])
        p8 = core.Problem("s", X, cp[y], lam); p8.set_reference(prob.fref, 1e-15)
        g8, W8 = path(p8, 0, 60)
        print("     classes permuted: updates 1-20 / 1-60: %.1e / %.1e; gaps after 20, 40, 60: %.2e %.2e %.2e" % (rel(g0[:20], g8[:20]), rel(g0, g8), g8[19], g8[39], g8[59]))
        if K > 2:
            a = np.array([path(prob, sd, 60)[0][[19, 39, 59]] for sd in range(1, 9)])
            c = np.array([path(p8, sd, 60)[0][[19, 39, 59]] for sd in range(1, 9)])
            print("        in law (seeds 1-8): median gaps after 20, 40, 60 updates: %.2e %.2e %.2e (classes as given), %.2e %.2e %.2e (permuted); spread over the seeds (max/min): %.1f %.1f %.1f"
                  % (*np.median(a, 0), *np.median(c, 0), *(a.max(0) / a.min(0))))


def part_g2():
    """Causes of the two invariances that fail, by switching pieces off in this script only (the engine file is not changed):
    the diagonal correction of the matrix S of the data, and the ridge of the first pass (`guard`)."""
    print("PART g2. Engine file: md5 %s. Same problems, rotation and rescaling as part g (n = 3000, d = 10, seed 0, 60 updates)." % fingerprint())
    def rel(a, b):
        k = min(len(a), len(b))
        return float(np.max(np.abs(a[:k] - b[:k]) / np.maximum(np.abs(a[:k]), 1e-300)))
    plain = engine.Dense.data_moment
    def no_diagonal(self):
        self.S = self.Sigma
    try:
        for K in (2, 3):
            prob, Ws = make(3000, 10, K, 4)
            X, y, lam = prob._X, prob._y, prob.lam
            rng = np.random.default_rng(9)
            rng.permutation(X.shape[1])                                  # the same draws as in part g
            Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
            A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
            p5 = core.Problem("s", np.ascontiguousarray(X @ Q), y, lam); p5.set_reference(prob.fref, 1e-15)
            p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
            p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
            print("  K = %d" % K)
            for label, patch, opts in (("the engine as it is", plain, {}), ("S without its diagonal correction", no_diagonal, {}),
                                       ("guard = 0 (no ridge of the first pass)", plain, {"guard": 0.0}), ("both", no_diagonal, {"guard": 0.0})):
                engine.Dense.data_moment = patch
                g0, _ = path(prob, 0, 60, opts); g5, _ = path(p5, 0, 60, opts)
                g6, _ = path(p6, 0, 60, opts); g7, _ = path(p7, 0, 60, opts)
                print("     %-40s rotation: largest relative difference of the gaps, updates 1-20 / 1-60: %.1e / %.1e;   rescaled features, gap after 20, 40, 60 updates over the gap without rescaling: %.2f %.2f %.2f"
                      % (label, rel(g0[:20], g5[:20]), rel(g0, g5), g6[19] / g7[19], g6[39] / g7[39], g6[59] / g7[59]))
    finally:
        engine.Dense.data_moment = plain


def part_g3():
    """Rescaling of single features, over seeds: is the engine slower in law, or does the path only change?"""
    print("PART g3. Engine file: md5 %s. n = 3000, d = 10, ridge 1e-12, 60 updates; seeds 0 to 7 of the engine; three draws of the factors (between 0.22 and 4.5)." % fingerprint())
    print("Relative gap after 20, 40, 60 updates: median over the seeds [smallest, largest at 60 updates].")
    for K in (2, 3):
        prob, Ws = make(3000, 10, K, 4)
        X, y = prob._X, prob._y
        p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
        base = np.array([path(p7, sd, 60)[0][[19, 39, 59]] for sd in range(8)])
        print("  K = %d, features as given:      %.2e %.2e %.2e   [%.1e, %.1e]" % (K, *np.median(base, 0), base[:, 2].min(), base[:, 2].max()))
        for draw in range(3):
            rng = np.random.default_rng(9 + 100 * draw)
            if draw == 0:
                rng.permutation(X.shape[1]); np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))     # the factors of part g
            A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
            p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
            res = np.array([path(p6, sd, 60)[0][[19, 39, 59]] for sd in range(8)])
            print("         rescaled, draw %d:         %.2e %.2e %.2e   [%.1e, %.1e]   ratio of the medians: %.2f %.2f %.2f"
                  % (draw, *np.median(res, 0), res[:, 2].min(), res[:, 2].max(), *(np.median(res, 0) / np.median(base, 0))))


def part_g4():
    """The causes of the slowdown under a rescaling of single features, over seeds: pieces of the engine are switched off in this script only."""
    print("PART g4. Engine file: md5 %s. As part g3 (seeds 0 to 7, three draws of the factors), with pieces switched off here only." % fingerprint())
    print("Printed: median relative gap after 60 updates with the features as given, then the ratio rescaled / as given of the medians after 40 and 60 updates, for the three draws.")
    print("(*) share = 1: one weight per row read may be paid. For K = 2 this is every change beyond the tolerance (no choice by |x|^2, no floor); for K = 3 it is one weight of three per row.")
    plain = engine.Dense.data_moment
    def no_diagonal(self):
        self.S = self.Sigma
    try:
        for K in (2, 3):
            prob, Ws = make(3000, 10, K, 4)
            X, y = prob._X, prob._y
            p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
            scaled = []
            for draw in range(3):
                rng = np.random.default_rng(9 + 100 * draw)
                if draw == 0:
                    rng.permutation(X.shape[1]); np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
                A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
                p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
                scaled.append(p6)
            print("  K = %d" % K)
            for label, patch, opts in (("the engine as it is", plain, {}), ("S without its diagonal correction", no_diagonal, {}),
                                       ("guard = 0 (no ridge of the first pass)", plain, {"guard": 0.0}), ("both", no_diagonal, {"guard": 0.0}),
                                       ("both, and no row speaks for itself", no_diagonal, {"guard": 0.0, "apart": 1e30}),
                                       ("the same, and share = 1 (*)", no_diagonal, {"guard": 0.0, "apart": 1e30, "share": 1.0, "pay": 1e9})):
                engine.Dense.data_moment = patch
                base = np.median([path(p7, sd, 60, opts)[0][[39, 59]] for sd in range(8)], 0)
                rat = [np.median([path(p6, sd, 60, opts)[0][[39, 59]] for sd in range(8)], 0) / base for p6 in scaled]
                print("     %-48s as given: %.2e;   ratios after 40 updates: %.2f %.2f %.2f;   after 60 updates: %.2f %.2f %.2f"
                      % (label, base[1], rat[0][0], rat[1][0], rat[2][0], rat[0][1], rat[1][1], rat[2][1]))
    finally:
        engine.Dense.data_moment = plain


def part_g5(K):
    """Which pieces of the engine see the units of the features. All of them are made blind to the units (in this script only), then one is put back at a time."""
    print("PART g5, K = %d. Engine file: md5 %s. Problems, seeds and factors of part g3 (n = 3000, d = 10, ridge 1e-12, three draws of the factors exp(U(-1.5, 1.5)))." % (K, fingerprint()))
    plain = {"S": engine.Dense.data_moment, "base": engine.Dense.meet, "prior": engine.Dense.factorize, "payments": engine.Dense.prepare}
    def moment(self):                                                   # S: the second moment of the sample only
        self.S = self.Sigma
    def meet(self, idx):                                                # speed of the logits of a row: the same for all the rows, not |x| / rms |x|
        plain["base"](self, idx)
        self.base[idx] = 1.0
    def factorize(self):                                                # weight of S in the first pass: tr(S^-1 H) / d in place of tr H / tr S
        if self.first:
            w = self.D / (self.D + self.nseen)
            self.prior = w * self.p.n / self.nseen * 2.0 * float(np.einsum("qij,ji->", self.H, np.linalg.inv(self.S))) / ((self.p.K - 1) * self.p.d)
        plain["prior"](self)
    def prepare(self):                                                  # every change of weight beyond the tolerance is paid: no choice by |x|^2, no floor
        plain["payments"](self)
        self.share = float(len(self.E))
    blind = {"S": moment, "base": meet, "prior": factorize, "payments": prepare}
    names = {"S": "data_moment", "base": "meet", "prior": "factorize", "payments": "prepare"}
    options = {"ridge": {"guard": 0.0}, "apart": {"apart": 1e30}, "long": {"long": 0.0}}
    pieces = [("S", "diagonal of S (mean squares of the columns, + mean / (1 + m))"), ("ridge", "ridge of the first pass (guard x mean |x|^2 / d / N)"),
              ("prior", "weight of S in the first pass (tr H / tr S)"), ("base", "speed of a row taken as |x| / rms |x|"),
              ("apart", "rows 5 times longer than the mean speak for themselves"), ("long", "draws of long rows (in proportion to |x|^2)"),
              ("payments", "choice of the payments by |change| |x|^2, and the floor")]

    def setup(back):
        opts = {}
        for key, _ in pieces:
            if key in options:
                if key != back:
                    opts.update(options[key])
            else:
                setattr(engine.Dense, names[key], plain[key] if key == back else blind[key])
        return opts

    try:
        prob, Ws = make(3000, 10, K, 4)
        X, y = prob._X, prob._y
        p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
        scaled = []
        for draw in range(3):
            rng = np.random.default_rng(9 + 100 * draw)
            if draw == 0:
                rng.permutation(X.shape[1]); np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
            A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
            p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
            scaled.append(p6)
        opts = setup(None)
        g7 = path(p7, 0, 60, opts)[0]
        diffs = [np.abs(path(p6, 0, 60, opts)[0] / g7 - 1.0) for p6 in scaled]
        print("  (A) all seven pieces blind to the units, seed 0: largest relative difference of the gap between the rescaled features and the given ones,")
        print("      over the first 20 updates: %s;   over 60 updates: %s   (gap after 60 updates: %.2e)"
              % (" ".join("%.1e" % dd[:20].max() for dd in diffs), " ".join("%.1e" % dd.max() for dd in diffs), g7[59]))
        print("  (B) one piece put back, the six others blind; seeds 0 to 7. Printed: median gap after 60 updates with the features as given; ratio rescaled / as given of the medians after 40 and 60 updates (three draws).")
        for key, text in [(None, "none (all blind)")] + pieces:
            opts = setup(key)
            base = np.median([path(p7, sd, 60, opts)[0][[39, 59]] for sd in range(8)], 0)
            rat = [np.median([path(p6, sd, 60, opts)[0][[39, 59]] for sd in range(8)], 0) / base for p6 in scaled]
            print("     %-66s as given: %.2e;   after 40: %.2f %.2f %.2f;   after 60: %.2f %.2f %.2f"
                  % (text, base[1], rat[0][0], rat[1][0], rat[2][0], rat[0][1], rat[1][1], rat[2][1]))
    finally:
        for key in names:
            setattr(engine.Dense, names[key], plain[key])


def part_g6():
    """A ridge of the first pass in the units of each feature (guard x S_jj / N on feature j, in this script only) in place of the same number on all the features."""
    import scipy.linalg
    print("PART g6. Engine file: md5 %s. Problems, seeds and factors of part g3. The ridge of the first pass is max(lam, guard x S_jj / N) on feature j (a copy of `factorize` with that line changed, here only)." % fingerprint())
    plain = {"data_moment": engine.Dense.data_moment, "meet": engine.Dense.meet, "factorize": engine.Dense.factorize, "prepare": engine.Dense.prepare}

    def factorize_units(self):
        K1, d, D = self.p.K - 1, self.p.d, self.D
        M = self.scale * (self.blocks.T @ self.H.reshape(len(self.H), -1)).reshape(K1, K1, d, d)
        if self.prior:
            for i in range(K1):
                M[i, i] += self.prior * self.S
        M = M.transpose(0, 2, 1, 3).reshape(D, D)
        diagonal = np.diag(M).copy()
        ridge = np.tile(np.maximum(self.p.lam, self.o["guard"] * np.diag(self.S) / self.nseen), K1) if self.first else self.ridge
        for extra in (0.0, 1e-10, 1e-8, 1e-6):
            M[np.diag_indices(D)] = diagonal + ridge + extra * float(diagonal.sum()) / D
            try:
                self.factor = scipy.linalg.cho_factor(M, lower=True, check_finite=False)
                self.exact = self.exact and not extra
                return
            except np.linalg.LinAlgError:
                continue
    def factorize_blind(self):
        if self.first:
            w = self.D / (self.D + self.nseen)
            self.prior = w * self.p.n / self.nseen * 2.0 * float(np.einsum("qij,ji->", self.H, np.linalg.inv(self.S))) / ((self.p.K - 1) * self.p.d)
        factorize_units(self)
    def moment(self):
        self.S = self.Sigma
    def meet(self, idx):
        plain["meet"](self, idx)
        self.base[idx] = 1.0
    def prepare(self):
        plain["prepare"](self)
        self.share = float(len(self.E))

    try:
        for K in (2, 3):
            prob, Ws = make(3000, 10, K, 4)
            X, y = prob._X, prob._y
            p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
            scaled = []
            for draw in range(3):
                rng = np.random.default_rng(9 + 100 * draw)
                if draw == 0:
                    rng.permutation(X.shape[1]); np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
                A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
                p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
                scaled.append(p6)
            print("  K = %d" % K)
            engine.Dense.data_moment, engine.Dense.meet, engine.Dense.factorize, engine.Dense.prepare = moment, meet, factorize_blind, prepare
            opts = {"apart": 1e30, "long": 0.0}
            g7 = path(p7, 0, 60, opts)[0]
            diffs = [np.abs(path(p6, 0, 60, opts)[0] / g7 - 1.0) for p6 in scaled]
            print("     (A) this ridge, the six other pieces blind to the units, seed 0: largest relative difference of the gap, rescaled against given, over the first 20 updates: %s"
                  % " ".join("%.1e" % dd[:20].max() for dd in diffs))
            print("     (B) seeds 0 to 7: medians of the gap after 20, 40, 60 updates with the features as given; ratio rescaled / as given of the medians after 40 and 60 updates (three draws)")
            for label, fac in (("the engine as it is", plain["factorize"]), ("the engine with this ridge, all the rest as it is", factorize_units)):
                for name in plain:
                    setattr(engine.Dense, name, plain[name])
                engine.Dense.factorize = fac
                base = np.median([path(p7, sd, 60)[0][[19, 39, 59]] for sd in range(8)], 0)
                rat = [np.median([path(p6, sd, 60)[0][[19, 39, 59]] for sd in range(8)], 0) / base for p6 in scaled]
                print("         %-50s as given: %.2e %.2e %.2e;   after 40: %.2f %.2f %.2f;   after 60: %.2f %.2f %.2f"
                      % (label, base[0], base[1], base[2], rat[0][1], rat[1][1], rat[2][1], rat[0][2], rat[1][2], rat[2][2]))
    finally:
        for name in plain:
            setattr(engine.Dense, name, plain[name])


def part_e2():
    """The price of the budget of the payments: the engine as it is against larger budgets, in updates and in reads (row gradients + rows entering a weighted Gram matrix, both over n: the count of the study)."""
    print("PART e2. Engine file: md5 %s. The problems of part g3 with the features as given (n = 3000, d = 10, ridge 1e-12), seeds 0 to 7, at most 140 updates." % fingerprint())
    print("Budgets: share = 1/4 (the engine), 1/2, 1 (options of the engine: weights that may be paid per row read), and `all`: every change beyond the tolerance is paid (in this script only).")
    print("Printed: medians over the seeds. Gap after 20, 40, 60 updates; then, to reach a relative gap 1e-3, 1e-4, 1e-5, 1e-6: updates, and reads = gradient passes + matrix passes; then the matrix passes spent when 1e-6 is reached.")
    plain = engine.Dense.prepare
    def prepare(self):
        plain(self)
        self.share = float(len(self.E))
    targets = (1e-3, 1e-4, 1e-5, 1e-6)
    try:
        for K in (2, 3):
            prob, Ws = make(3000, 10, K, 4)
            X, y = prob._X, prob._y
            p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
            print("  K = %d (%d weights per row)" % (K, K * (K - 1) // 2))
            for label, patch, opts in (("share 1/4 (the engine)", plain, {}), ("share 1/2", plain, {"share": 0.5}), ("share 1", plain, {"share": 1.0}), ("all", prepare, {})):
                if K == 2 and label == "all":
                    continue                                            # one weight per row: the same as share 1
                engine.Dense.prepare = patch
                G, U, R, M = [], [], [], []
                for sd in range(8):
                    gaps, reads, mats = [], [], []
                    def hook(tb, t, W, Wn, g, mh, Gb):
                        g0, m0 = p7.grads, p7.matrix
                        gaps.append((p7.objective(Wn) - p7.fref) / (p7.f0 - p7.fref))
                        p7.grads, p7.matrix = g0, m0                    # the evaluation of F is not a read of the method
                        reads.append(g0 / p7.n + m0)
                        mats.append(m0)
                    loop(p7, sd, opts, 50, hook, most=140)
                    gaps, reads, mats = np.array(gaps), np.array(reads), np.array(mats)
                    first = [int(np.argmax(gaps <= tg)) if (gaps <= tg).any() else -1 for tg in targets]
                    G.append(gaps[[19, 39, 59]])
                    U.append([f + 1 if f >= 0 else np.nan for f in first])
                    R.append([reads[f] if f >= 0 else np.nan for f in first])
                    M.append(mats[first[-1]] if first[-1] >= 0 else np.nan)
                G, U, R, M = np.median(G, 0), np.median(U, 0), np.median(R, 0), float(np.median(M))
                print("     %-24s gap: %.2e %.2e %.2e;   updates: %3.0f %3.0f %3.0f %3.0f;   reads: %.2f %.2f %.2f %.2f;   matrix passes at 1e-6: %.2f"
                      % (label, G[0], G[1], G[2], U[0], U[1], U[2], U[3], R[0], R[1], R[2], R[3], M))
    finally:
        engine.Dense.prepare = plain


def part_f2(which, n=1000):
    """Small n in the engine itself: n = 1000 (or the n given), the batch given by the option `b` of the engine (the step follows the engine's rule lr = min(1/2, 5 b / n))."""
    shapes = {"D20": (10, 3), "D200": (100, 3), "D200K11": (20, 11)}
    d, K = shapes[which]
    print("PART f2 %s. Engine file: md5 %s. Random softmax problems, n = %d, d = %d, K = %d (D = %d, %d weights per row), ridge 1/n, two draws of the data; seeds 0 to 7 of the engine."
          % (which, fingerprint(), n, d, K, (K - 1) * d, K * (K - 1) // 2))
    print("The batch is the option `b` of the engine (its rule gives 128 here); everything else is the engine as it is. A run stops at a relative gap 1e-6 or after 20 passes of row gradients.")
    print("Printed: medians over the seeds of the reads (passes of row gradients + matrix passes) to reach a relative gap 1e-2, 1e-3, 1e-4, 1e-6 [smallest, largest for 1e-6]; runs that did not reach 1e-6; matrix passes at the end (median).")
    targets = (1e-2, 1e-3, 1e-4, 1e-6)
    for data in (4, 5):
        prob, Ws = make(n, d, K, data)
        print("  data draw %d: F(0) - F* = %.4f" % (data, prob.f0 - prob.fref))
        for b in (16, 32, 64, 128, 250):
            R, M, failed, info = [], [], 0, None
            for sd in range(8):
                rec = core.Recorder(prob, budget=20, stop_gap=0.0)
                rec._grid = []
                table = engine.shape(prob)(prob, sd, rec, {"b": b})
                info = (table.lr, table.share, type(table).__name__)
                W, m, t, gaps, reads = np.zeros((prob.K, prob.d)), 0.0, 0, [], []
                while rec.room(table.b):
                    t += 1
                    g = table.gradient(W)
                    m = table.beta1 * m + (1.0 - table.beta1) * g
                    table.second_moment()
                    W = W - table.step(m / (1.0 - table.beta1 ** t))
                    g0, m0 = prob.grads, prob.matrix
                    gap = (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)
                    prob.grads, prob.matrix = g0, m0                # the evaluation of F is not a read of the method
                    gaps.append(gap); reads.append(g0 / prob.n + m0)
                    if not np.isfinite(gap) or gap <= targets[-1]:
                        break
                gaps, reads = np.array(gaps), np.array(reads)
                row = [reads[int(np.argmax(gaps <= tg))] if (gaps <= tg).any() else np.inf for tg in targets]
                failed += int(not np.isfinite(row[-1]))
                R.append(row); M.append(prob.matrix)
            R = np.array(R)
            med = np.median(R, 0)
            print("     b = %3d (%4.1f updates per pass, lr = %.3f, share = %.2f, %s):   reads %5.2f %5.2f %5.2f %5.2f   [%.2f, %.2f];   not reached: %d of 8;   matrix passes %.2f"
                  % (b, prob.n / b, info[0], info[1], info[2], med[0], med[1], med[2], med[3], R[:, 3].min(), R[:, 3].max(), failed, float(np.median(M))))


def part_f3(batches):
    """Small n on opened data: the small digits set of the development sets (n = 1797), the batch given by the option `b` of the engine."""
    prob = core.load_problem("digits", lam="main")
    print("PART f3. Engine file: md5 %s. Development set digits (opened data), ridge of the main track: n = %d, d = %d, K = %d (D = %d); seeds 0 to 7 of the engine."
          % (fingerprint(), prob.n, prob.d, prob.K, (prob.K - 1) * prob.d))
    print("The batch is the option `b` of the engine (its rule gives 128 here); everything else is the engine as it is. A run stops at a relative gap 1e-6 or after 20 passes of row gradients.")
    print("Printed: medians over the seeds of the reads (passes of row gradients + matrix passes) to reach a relative gap 1e-2, 1e-3, 1e-4, 1e-6 [smallest, largest for 1e-3; for 1e-6]; runs that did not reach 1e-6; updates (median).")
    targets = (1e-2, 1e-3, 1e-4, 1e-6)
    for b in batches:
        R, T, failed, info = [], [], 0, None
        for sd in range(8):
            rec = core.Recorder(prob, budget=20, stop_gap=0.0)
            rec._grid = []
            table = engine.shape(prob)(prob, sd, rec, {"b": b})
            info = (table.lr, table.share, type(table).__name__)
            W, m, t, gaps, reads = np.zeros((prob.K, prob.d)), 0.0, 0, [], []
            while rec.room(table.b):
                t += 1
                g = table.gradient(W)
                m = table.beta1 * m + (1.0 - table.beta1) * g
                table.second_moment()
                W = W - table.step(m / (1.0 - table.beta1 ** t))
                g0, m0 = prob.grads, prob.matrix
                gap = (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)
                prob.grads, prob.matrix = g0, m0                    # the evaluation of F is not a read of the method
                gaps.append(gap); reads.append(g0 / prob.n + m0)
                if not np.isfinite(gap) or gap <= targets[-1]:
                    break
            gaps, reads = np.array(gaps), np.array(reads)
            row = [reads[int(np.argmax(gaps <= tg))] if (gaps <= tg).any() else np.inf for tg in targets]
            failed += int(not np.isfinite(row[-1]))
            R.append(row); T.append(t)
        R = np.array(R)
        med = np.median(R, 0)
        print("     b = %3d (%5.1f updates per pass, lr = %.3f, share = %.2f, %s):   reads %5.2f %5.2f %5.2f %5.2f   [%.2f, %.2f; %.2f, %.2f];   not reached: %d of 8;   updates %d"
              % (b, prob.n / b, info[0], info[1], info[2], med[0], med[1], med[2], med[3], R[:, 1].min(), R[:, 1].max(), R[:, 3].min(), R[:, 3].max(), failed, int(np.median(T))), flush=True)


def part_g7():
    """Which part of the diagonal correction of S sees the units of the features: only its first-pass term mean / (1 + m)? The six other pieces are blind (here only)."""
    print("PART g7. Engine file: md5 %s. Problems and factors of part g3, seed 0, 60 updates; the six other pieces that see the units are blind, as in part g5." % fingerprint())
    print("S keeps its diagonal correction (mean squares of the columns over the rows read), with or without the term mean / (1 + m) of the first pass. Printed: largest relative difference of the gap, rescaled features against given ones, over the first 20 updates (three draws).")
    plain = {"data_moment": engine.Dense.data_moment, "meet": engine.Dense.meet, "factorize": engine.Dense.factorize, "prepare": engine.Dense.prepare}
    def moment(self):                                                   # the engine's correction without its first-pass term
        rms2 = self.sq / self.sq_rows
        self.S = self.Sigma + np.diag(np.maximum(rms2 - np.diag(self.Sigma), 0.0))
    def meet(self, idx):
        plain["meet"](self, idx)
        self.base[idx] = 1.0
    def factorize(self):
        if self.first:
            w = self.D / (self.D + self.nseen)
            self.prior = w * self.p.n / self.nseen * 2.0 * float(np.einsum("qij,ji->", self.H, np.linalg.inv(self.S))) / ((self.p.K - 1) * self.p.d)
        plain["factorize"](self)
    def prepare(self):
        plain["prepare"](self)
        self.share = float(len(self.E))
    opts = {"guard": 0.0, "apart": 1e30, "long": 0.0}
    try:
        engine.Dense.meet, engine.Dense.factorize, engine.Dense.prepare = meet, factorize, prepare
        for K in (2, 3):
            prob, Ws = make(3000, 10, K, 4)
            X, y = prob._X, prob._y
            p7 = core.Problem("s", X, y, 1e-12); W7s, _ = newton(X, y, K, 1e-12); p7.set_reference(p7.objective(W7s), 1e-15)
            scaled = []
            for draw in range(3):
                rng = np.random.default_rng(9 + 100 * draw)
                if draw == 0:
                    rng.permutation(X.shape[1]); np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))
                A = np.diag(np.exp(rng.uniform(-1.5, 1.5, X.shape[1])))
                p6 = core.Problem("s", np.ascontiguousarray(X @ A), y, 1e-12); W6s, _ = newton(p6._X, y, K, 1e-12); p6.set_reference(p6.objective(W6s), 1e-15)
                scaled.append(p6)
            for label, mom in (("with the first-pass term (the engine's S)", plain["data_moment"]), ("without it", moment)):
                engine.Dense.data_moment = mom
                g7 = path(p7, 0, 60, opts)[0]
                diffs = [np.abs(path(p6, 0, 60, opts)[0] / g7 - 1.0)[:20].max() for p6 in scaled]
                print("  K = %d, diagonal correction %-44s %s" % (K, label + ":", " ".join("%.1e" % dd for dd in diffs)))
    finally:
        for name in plain:
            setattr(engine.Dense, name, plain[name])


if __name__ == "__main__":
    if sys.argv[1] == "g5":
        part_g5(int(sys.argv[2]))
    elif sys.argv[1] == "f3":
        part_f3([int(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "f2":
        part_f2(sys.argv[2], *[int(x) for x in sys.argv[3:4]])
    else:
        {"a": part_a, "b": part_b, "b2": part_b2, "d": part_d, "e": part_e, "g": part_g, "g2": part_g2, "g3": part_g3, "g4": part_g4, "g6": part_g6, "g7": part_g7, "e2": part_e2}[sys.argv[1]]()
