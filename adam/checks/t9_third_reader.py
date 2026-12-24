"""Third reader of note T9, Section 14.1: Propositions `prop:weak` and `prop:nec`, written from the statements only.
Parts: kappa (largest steps allowed by eq. weak), nec (threshold 2/(3N-2) on rows, quadratic and softmax), ineq (the inequalities of the
proof of prop:weak, hill climbing over moves, orders, rows read again, incomplete blocks), run (greedy adversary at 0.98 of the step), side
(factors quoted after prop:nec).   bash adam/tools/calc.sh -t 2 python3 adam/checks/t9_third_reader.py --part P"""
import argparse, math
import numpy as np


def schedule(n, b, passes, again, kind, rng):
    """List of passes; an update is (new rows, rows read again, c). A row read again before its turn is no longer new."""
    out, perm = [], rng.permutation(n)
    for k in range(passes):
        if kind == "fresh":
            perm = rng.permutation(n)
        elif kind == "reversed":
            perm = perm[::-1]
        todo, ups, pos = np.ones(n, bool), [], 0
        while pos < n:
            ex = np.flatnonzero(rng.random(n) < again / n)
            todo[ex] = False
            blk = perm[pos:pos + b]
            pos += len(blk)
            left = int(todo.sum())
            new = blk[todo[blk]]
            todo[new] = False
            if len(new) + len(ex) == 0:
                continue
            ups.append((new, ex, left / len(new) if len(new) else None))
        out.append(ups)
    return out


def constants(sch, n):
    """Q (every row read in any Q successive updates, table filled at update -1) and Sigma."""
    Q, last, t = 1, -np.ones(n), 0
    for ups in sch:
        for new, ex, c in ups:
            i = np.concatenate([new, ex])
            Q = max(Q, int((t - last[i]).max()))
            last[i] = t
            t += 1
    Q = max(Q, int((t - last).max()))
    Sig = max(math.sqrt(sum((c - 1) ** 2 for _, _, c in ups if c is not None)) for ups in sch)
    return Q, Sig


def weak(Gam, vm, vp, bo):
    return min(vm, vm ** 2 / ((vm + vp) * Gam + vp * bo / (1 - bo)))


def part_kappa():
    for N in (24, 50, 100, 150):
        S = math.sqrt((N - 1) * N * (2 * N - 1) / 6)
        G = 2 * N - 1 + 2 * S
        row = [N, G / (2 * N + 1.16 * N ** 1.5)]
        for vm, vp in ((1, 1), (0.79, 1.35)):
            row.append(1 / (weak(G, vm, vp, 0.5) / min(0.5, 5 / N)))
        row.append((2 / (3 * N - 2)) / weak(G, 1, 1, 0.0))
        print("N %d  Gamma/(2N+1.16N^1.5) %.4f  1/kappa exact metric %.2f  eigenvalues .79-1.35 %.2f  step nec/step weak (b1=0) %.1f" % tuple(row))


def problem(n, D, lam, rng, heavy):
    a = rng.standard_normal((n, D)) * np.exp(heavy * rng.standard_normal((n, 1)))
    h = rng.uniform(0.01, 0.25, n)
    H = (a * h[:, None]).T @ a / n + lam * np.eye(D)
    w, P = np.linalg.eigh(H)
    a = a @ P / np.sqrt(w)                                              # coordinates where H* = I: the norm of the note is the Euclidean one
    return a * np.sqrt(h)[:, None]                                      # rows s_i = C_i^{1/2} x_i, sum s_i s_i' / n <= I


def part_ineq(rng, cases):
    worst = np.zeros(4)
    for c in range(cases):
        n, D = int(rng.integers(4, 14)), int(rng.integers(1, 4))
        b = int(rng.integers(1, max(2, n // 2)))
        s = problem(n, D, rng.choice([0, 0.1]) if n > D else 0.1, rng, rng.choice([0, 1.5]))
        sch = schedule(n, b, 4, rng.choice([0, 1.0]), rng.choice(["fresh", "same", "reversed"]), rng)
        Q, Sig = constants(sch, n)
        T = sum(map(len, sch))

        def ratios(X):
            W = np.vstack([np.zeros(D), np.cumsum(X, 0)])
            ln = np.linalg.norm(X, axis=1)
            tab, t, r1, r2, r3, tot, st = np.zeros((n, D)), 0, 0, 0, 0, 0, []
            for k, ups in enumerate(sch):
                st.append(t)
                nus = 0
                for new, ex, cc in ups:
                    pr = (s * (W[t] - tab)).sum(1)
                    w = np.ones(n)
                    w[ex] = 0
                    nu = 0
                    if len(new):
                        w[new] = 1 - cc
                        nu = math.sqrt((pr[new] ** 2).sum() / n)
                    # worst signs of the errors for the norm of the sum: the direction of the sum, iterated
                    v = np.ones(D) / math.sqrt(D)
                    for _ in range(6):
                        q = w * pr
                        z = (s * (np.abs(q) * np.sign(s @ v))[:, None]).sum(0) / n
                        v = z / max(np.linalg.norm(z), 1e-300)
                    E = np.linalg.norm(z)
                    Lam = ln[max(0, t - Q):t].sum()
                    r1 = max(r1, E / max(Lam + ((cc or 1) - 1) * nu, 1e-300))
                    nus += nu ** 2
                    tot += E
                    i = np.concatenate([new, ex])
                    tab[i] = W[t]
                    t += 1
                    end = t
                r2 = max(r2, math.sqrt(nus) / max(ln[st[max(0, k - 1)]:end].sum(), 1e-300))
            return r1, r2, tot / ((Q + 2 * Sig) * ln.sum())
        X = rng.standard_normal((T, D)) * (rng.random((T, 1)) < 0.4)
        X[0] += 1e-3
        for j in range(3):
            Y, best = X.copy(), ratios(X)[j]
            for _ in range(60):
                Z = Y + rng.standard_normal(Y.shape) * rng.choice([0.1, 1.0]) * (rng.random((T, 1)) < 0.2)
                r = ratios(Z)[j]
                if r > best:
                    best, Y = r, Z
            worst[j] = max(worst[j], best)
    print("%d problems; largest ratio to the bound: one update %.4f, one pass (nu) %.4f, sum over the updates %.4f; largest excess over 1: %.1e"
          % (cases, *worst[:3], max(0.0, worst.max() - 1)))


def part_run(rng, cases):
    """Linearised iteration, errors of the kept curvatures and metric chosen greedily against the convergence."""
    bad, top, slow = 0, 0, 0
    for c in range(cases):
        n, D = int(rng.integers(4, 13)), int(rng.integers(1, 4))
        b = int(rng.integers(1, max(2, n // 2)))
        s = problem(n, D, 0.1, rng, rng.choice([0, 1.5]))
        vm, vp = (1, 1) if c % 3 == 0 else (rng.uniform(0.2, 1), rng.uniform(1, 3))
        bo, vt = rng.choice([0, 0.5, 0.9]), rng.choice([0.3, 1.0, 2.0])
        sch = schedule(n, b, 400, rng.choice([0, 1.0]), rng.choice(["fresh", "same", "reversed"]), rng)
        Q, Sig = constants(sch, n)
        gam = 0.98 * weak(vt * (Q + 2 * Sig), vm, vp, bo)
        e, mu, tab = rng.standard_normal(D), np.zeros(D), rng.standard_normal((n, D)) * rng.choice([0, 1.0])
        size0, peak = max(np.linalg.norm(e), np.linalg.norm(tab, axis=1).max()), 0
        for ups in sch:
            for new, ex, cc in ups:
                pr = (s * (e - tab)).sum(1)
                w = np.ones(n)
                w[ex] = 0
                if len(new):
                    w[new] = 1 - cc
                q = w * pr
                goal = e if rng.random() < 0.5 else mu                  # push against the point or along the first moment
                E = -(s * (vt * np.abs(q) * np.sign(s @ goal))[:, None]).sum(0) / n
                i = np.concatenate([new, ex])
                tab[i] = e
                mu = bo * mu + (1 - bo) * (e + E)
                u = mu / max(np.linalg.norm(mu), 1e-300)
                R = np.linalg.qr(np.column_stack([u, rng.standard_normal((D, max(D - 1, 0)))]))[0] if D > 1 else np.eye(1)
                val = rng.choice([1 / vm, 1 / vp], D)
                val[0] = 1 / vm if mu @ e < 0 else 1 / vp
                e = e - gam * R @ (val * (R.T @ mu))
                peak = max(peak, np.linalg.norm(e) / size0)
        f = max(np.linalg.norm(e), np.linalg.norm(tab, axis=1).max()) / size0
        bad += f > 0.999
        top = max(top, peak)
        slow = max(slow, f)
    print("%d runs at 0.98 of the step of eq. weak: %d did not decrease; largest peak %.3f, largest final/start after 400 passes %.2e" % (cases, bad, top, slow))


def part_nec(rng):
    for N in (2, 3, 8, 24, 64):
        for D, b in ((1, 1), (3, 5)):
            n = N * b
            s = np.zeros((n, D))
            s[:b] = rng.standard_normal((b, D))
            w, P = np.linalg.eigh(s.T @ s / n)
            s = s @ P / np.sqrt(w)
            out = []
            for f in (0.98, 1.02):
                g = f * 2 / (3 * N - 2)
                e, tab, size = rng.standard_normal(D), rng.standard_normal((n, D)), []
                for k in range(400):
                    for j in range(N):
                        i = slice(j * b, j * b + b)
                        new = (s * e).sum(1)
                        old = (s * tab).sum(1)
                        wt = np.zeros(n)
                        wt[i] = (n - j * b) / b
                        grad = s.T @ (old + wt * (new - old)) / n
                        tab[i] = e
                        e = e - g * grad
                    size.append(np.linalg.norm(e))
                r = np.roots([1, -(1 - g * (2 * N - 1)), -g * (N - 1)])
                out.append("%.5f (root %.5f)" % ((size[-1] / size[-101]) ** 0.01, np.abs(r).max()))
            # softmax, two classes, first block: rows x = 1 of opposite labels, all other rows x = 0; W* = 0, C = 1/4 of the difference
            sm = []
            for f in (0.98, 1.02):
                g = f * 2 / (3 * N - 2)
                e, z, size = 1e-7, 0.7e-7, []                           # logit difference; curvature p(1-p) of it; H* = (1/N) * 1/4
                p = lambda v: 0.5 * np.tanh(v / 2)                      # p(v) - 1/2, mean residual of the first block
                for k in range(300):
                    for j in range(N):
                        G = (p(z) + (N * (p(e) - p(z)) if j == 0 else 0)) / N
                        if j == 0:
                            z = e
                        e = e - g * G * N / 0.25
                    size.append(abs(e))
                sm.append("%.5f" % ((size[-1] / size[-101]) ** 0.01) if f < 1 else "%.5f, end %.2g" % ((size[120] / size[20]) ** 0.01, size[-1]))
            print("N %d D %d b %d: factor per pass at 0.98 and 1.02 of 2/(3N-2): %s; softmax with rows x=0: %s" % (N, D, b, " / ".join(out), " / ".join(sm)))


def part_side(rng):
    """Default step min(1/2, 5/N), one scalar heavy block, first of the pass or at a random place; V = H*."""
    for N in (16, 32, 64, 128):
        g, row = min(0.5, 5 / N), []
        for bo, place, reps in ((0.0, "first", 1), (0.5, "first", 1), (0.5, "random", 40)):
            for th in (0.0, 0.5, 0.8, 1.0):
                lg = []
                for _ in range(reps):
                    e, z, m, L, P = 1.0, 1.0, 0.0, 0.0, 60 if reps == 1 else 200
                    for k in range(P):
                        h = 0 if place == "first" else int(rng.integers(N))
                        for j in range(N):
                            G = z + th * (e - z)
                            if j == h:
                                G += (N - j) * (1 - th) * (e - z)
                                z = e
                            m = bo * m + (1 - bo) * G
                            e = e - g * m
                        r = max(abs(e), abs(z), abs(m))
                        if r == 0:
                            break
                        L += math.log(r) if k >= P // 4 else 0
                        e, z, m = e / r, z / r, m / r
                    lg.append(L / (P - P // 4))
                row.append("%.3f" % math.exp(np.mean(lg)))
        print("N %d theta 0,.5,.8,1 | b1=0 first: %s | b1=.5 first: %s | b1=.5 random place: %s" % (N, " ".join(row[:4]), " ".join(row[4:8]), " ".join(row[8:])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="kappa")
    ap.add_argument("--cases", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    {"kappa": part_kappa, "nec": lambda: part_nec(rng), "ineq": lambda: part_ineq(rng, a.cases), "run": lambda: part_run(rng, a.cases), "side": lambda: part_side(rng)}[a.part]()
