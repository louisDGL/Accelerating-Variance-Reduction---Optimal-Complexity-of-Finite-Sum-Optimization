"""blocks_exact: Ramp, but the implicit step of a whole group of m rows is solved exactly: the scores after the step z = v - H D (q(z) - r), H the m x m Gram matrix of the rows
in the metric P (charged one read per row by the meter), D the steps of the rows, solved by damped Newton on m K unknowns from Ramp's row-by-row solution."""
import numpy as np
from scipy.special import wrightomega                       # w with w + log w = z

KNOBS = {"growth": 1 / 3,       # growth of the step per pass, in units of 1/(mean curvature of the rows)
         "cut": 0.6,            # a row corrects its own entry with its share of the step less cut/(its curvature); 0: with its whole share
         "even": 1,             # 1: from the second pass on, curved rows come more often and each at regular times; 0: every row once a pass, in a new random order
         "jitter": 0.5,         # part of the interval between two visits of a row that is random
         "average": 0.3,        # length of the average that is returned, in passes; 0: the last point
         "share": 1 / 16,       # part of the energy left to the mean direction of the rows by the metric; 1: a diagonal metric
         "columns": 1,          # 1: each column divided by its size; 0: one scale for all of them
         "block": 0,            # visits between two uses of the stored gradients; 0: 8 for two classes, 16 for more
         "group": 8,            # rows treated side by side, at the same point
         "exact": 1,            # 1: the group's implicit step solved exactly with its Gram matrix; 0: Ramp's row-by-row step
         "beta": 0,             # 1: keep Ramp's overlap factor on top of the exact step; 0: none (the exact step has no overshoot to correct)
         "tol": 1e-10,
         "fixed": 0}            # (2: fixed groups, Gram computed again at each visit: a test of the order alone)            # 1: from the second pass on, the same groups of rows every pass (in a new random order of the groups), their Gram matrices kept: charged once          # Newton stops when the largest error on a score is below it


# ------------------------------------------------------------------ ingredients
class Metric:
    """P = diag(M) - c (Ma)(Ma)': steps are longer in small columns, shorter along the mean row. a, q: means of x and x^2 over the m rows read so far; ahead: a few rows kept in memory."""

    def __init__(self, a, q, m, n, lam, ahead, o, along):
        s = q if m == n else (m * q + 200 * q.mean()) / (m + 200)                       # 200 imaginary rows of usual size, while few are known
        if not o["columns"]:
            s = np.full_like(q, s.mean())
        self.a, self.M, self.along = a, 1 / (s + 4 * lam), along
        e, share = (self.M * a * a).sum(), o["share"]
        rest = (self.M * q).sum() - e + n * lam / (1 / self.M).mean()
        b = max(0.0, 1 - share / (1 - share) * rest / e) if e > 0 and share < 1 else 0.0
        self.Ma, self.c, self.rho, self.mu = self.M * a, b / e if b else 0.0, b / ((1 - b) * e) if b else 0.0, lam * self.M.min()
        plain = (ahead ** 2 @ self.M).sum()
        self.kap = (self.times(ahead) * ahead).sum() / plain if plain > 0 else 1.0

    def times(self, X):                                                                 # rows times P. The direction Ma comes from the data alone: X @ Ma is no evaluation, `along` says so
        return X * self.M - self.c * np.outer(self.along(X, self.Ma), self.Ma)

    def length(self, q):                                                                # mean of |x|_P^2 over rows whose columns have the mean squares q
        return self.kap * (self.M * q).sum()

    def distance(self, W):                                                              # |W| in the norm of P^-1
        return np.sqrt((W * W / self.M).sum() + self.rho * ((W @ self.a) ** 2).sum())

    def stored_gradients(self, W, J, g, lam):
        """Move of length g along the stored gradients J, then the implicit step of the ridge: g (J + lam W)(P^-1 + g lam I)^-1."""
        E = 1 / (1 / self.M + g * lam)
        Y, v = (J + lam * W) * E, self.a * E
        return g * (Y - (self.rho / (1 + self.rho * (self.a * v).sum())) * np.outer(Y @ self.a, v))


def row_step(v, s, r, y):
    """The new errors q of the rows of a group: q = softmax(v - s (q - r)) - e_y, the errors at the point AFTER the step (v: scores before it, r: stored errors, s: step times |x|^2).
    For a given l the probabilities omega(c - l + log s)/s are explicit; Newton finds the l for which they add up to 1."""
    e, s = np.arange(len(v)), s[:, None]
    c = v + s * r
    c[e, y] += s[:, 0]
    top = v.max(1, keepdims=True)
    low = c.max(1, keepdims=True) - s
    l, ls, last = np.maximum(top + np.log(np.exp(v - top).sum(1, keepdims=True)), low), np.log(np.maximum(s, 1e-300)), np.inf
    for _ in range(200):
        P = wrightomega(c - l + ls) / np.maximum(s, 1e-300)
        S = P.sum(1, keepdims=True)
        move = (S - 1) / (P / (1 + s * P)).sum(1, keepdims=True)
        far, err = np.abs(move), np.abs(S - 1)
        if ((far <= 1e-15 * (1 + np.abs(l))) | (err <= 1e-15) | (far >= last / 2) & (err < 1e-9)).all():
            break
        last, low = far, np.where(S >= 1, np.maximum(low, l), low)
        l = np.maximum(l + move, low)
    q = P / S
    q[e, y] = 0.0
    q[e, y] = -q.sum(1)
    return q


STATS = {"newton": 0, "groups": 0, "fail": 0}


def group_step(v, H, own, r, y, q0, tol):
    """Exact implicit step of a group: z = u - H D q(z), u = v + H D r, q(z) = softmax(z) - e_y. Stationary point of the convex
    sum_j own_j f_j(W) + |W - W'|^2_{P^-1} / 2 restricted to the span of the rows. Damped Newton on z, started from the coupled image of Ramp's q0."""
    m, K = v.shape
    e = np.arange(m)
    HD = H * own[None, :]
    u = v + HD @ r
    z = u - HD @ q0

    def resid(z):
        t = z - z.max(1, keepdims=True)
        p = np.exp(t)
        p /= p.sum(1, keepdims=True)
        q = p.copy()
        q[e, y] -= 1.0
        return z - u + HD @ q, p, q

    G, p, q = resid(z)
    nG = np.abs(G).max()
    for it in range(30):
        if nG <= tol * (1 + np.abs(z).max()):
            break
        C = p[:, :, None] * np.eye(K)[None] - p[:, :, None] * p[:, None, :]                    # m x K x K
        Jm = np.einsum('jk,kab->jakb', HD, C).reshape(m * K, m * K) + np.eye(m * K)
        dz = -np.linalg.solve(Jm, G.reshape(-1)).reshape(m, K)
        t = 1.0
        while True:
            G2, p2, q2 = resid(z + t * dz)
            n2 = np.abs(G2).max()
            if n2 < nG or t < 1e-4:
                break
            t /= 2
        z, G, p, q, nG = z + t * dz, G2, p2, q2, n2
        STATS["newton"] += 1
    else:
        STATS["fail"] += 1
    STATS["groups"] += 1
    return q


def curvature(q, y):
    """Mean curvature of the softmax at the errors q: tr(C^2)/tr(C), C = diag(p) - pp'. Times |x|_P^2: the curvature of the row."""
    e = np.arange(len(q))
    p = np.maximum(q, 0.0)
    p[e, y] = 1 + q[e, y]
    m = p.argmax(1)
    top = p[e, m].copy()
    p[e, m] = 0.0
    rest, o2, o3 = p.sum(1), (p ** 2).sum(1), (p ** 3).sum(1)
    tr = top * rest + rest - o2
    return np.where(tr > 0, (top ** 2 * (rest ** 2 + 2 * o2) + o2 - 2 * o3 + o2 ** 2) / np.where(tr > 0, tr, 1.0), 0.0)


def visits(T, L, u, rng, o):
    """The order of pass T: (rows in the order of their visits, visits planned for each row). u: what is left of the visits of each row from pass to pass, changed in place."""
    n = len(L)
    if not o["even"]:
        return rng.permutation(n), np.ones(n)
    v = np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / L.mean()), 1 / 4, 50.0)      # a row four times more curved comes twice as often, once the table is good
    count = (np.floor(u + v) - np.floor(u)).astype(int)
    i = np.repeat(np.arange(n), count)
    j = np.concatenate([np.arange(1, k + 1) for k in count])
    time = (j - (u[i] - np.floor(u[i])) + o["jitter"] * (rng.random(len(i)) - 0.5)) / v[i]
    u += v
    return i[np.argsort(np.abs(1 - np.abs(1 - np.abs(time))), kind="stable")], v


# ------------------------------------------------------------------ the method
def run(prob, knobs, seed, rec):
    o, n, d, K, lam = knobs, prob.n, prob.d, prob.K, prob.lam
    STATS.update(newton=0, groups=0, fail=0)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    y, B, G = prob.labels(), int(o["block"]) or (8 if K == 2 else 16), int(o["group"])
    B = max(B, G)                                                                      # a group lives inside a block
    order, u = rng.permutation(n), rng.random(n)
    W, J, A = (np.zeros((K, d)) for _ in range(3))                                      # the point; the mean of the stored gradients; the average, which is returned
    r, L = np.zeros((n, K)), np.zeros(n)                                                # the table: last error and last curvature of each row
    s = {"t": 0, "overlap": 1.0, "S": 0.0, "sum": np.zeros(d), "sq": np.zeros(d), "len": 0.0}
    rec.note_memory(n * (K + 2) + 2 * K * d + 64 * d + (n * G if o["fixed"] else 0))
    gid = np.empty(n, int)
    gid[order] = np.arange(n) // G                                                      # the fixed groups: consecutive rows of the first order
    ng = int(gid.max()) + 1
    cache = {}

    def full(X):
        return X if isinstance(X, np.ndarray) else X.toarray()

    def chunk(rows, eta, N, P, v):
        """Visits of these rows with the step eta; N visits in the whole pass; v: visits planned for each row, None in the first pass. False when the run is over."""
        beta, num, den, w = max(1.0, s["overlap"]) if (o["beta"] or not o["exact"]) else 1.0, 0.0, 0.0, 1.0
        if o["fixed"] == 3 and v is not None:                                           # whole fixed groups, one per block
            cut = np.flatnonzero(np.diff(gid[rows])) + 1
            starts = np.concatenate([[0], cut])
            pieces = zip(starts.tolist(), np.split(rows, cut))
        else:
            pieces = ((j, rows[j:j + B]) for j in range(0, len(rows), B))
        for j, block in pieces:
            W[:] -= P.stored_gradients(W, J if v is not None else 0.0, eta * len(block) * n / N, lam)
            for k in range(0, len(block), G):
                i = np.array(list(dict.fromkeys(block[k:k + G].tolist())))              # a row met twice in the group is taken once
                x = full(prob.rows(i))                                                  # charged: one read per row
                xP = P.times(x)
                x2 = (xP * x).sum(1)
                if v is None:
                    own = np.full(len(i), eta)
                    s["sum"] += x.sum(0)
                    s["sq"] += (x * x).sum(0)
                else:
                    own = eta / v[i]
                    own = np.maximum(own / 2, own - o["cut"] / np.maximum(L[i], 1e-300))
                sc = x @ W.T
                q = row_step(sc, beta * own * x2, r[i], y[i])
                key = int(gid[i[0]]) if (o["fixed"] and v is not None) else None
                if o["exact"] and len(i) > 1 and key is not None and key in cache and o["fixed"] in (1, 3) and np.array_equal(cache[key][0], i):
                    q = group_step(np.asarray(sc), cache[key][1], own, r[i], y[i], q, o["tol"])           # the metric no longer changes after the first pass: the kept Gram matrix
                elif o["exact"] and len(i) > 1:
                    xa = prob.along(x, P.Ma)                                            # the Gram matrix in the metric, X diag(M) X' - c (X Ma)(X Ma)': rows times rows, one read per row
                    H = (x * P.M) @ x.T - P.c * np.outer(xa, xa)                       # (written so; xP @ x.T is taken by the meter for weights times rows, m/K reads per row)
                    H = np.asarray(H)
                    if key is not None:
                        cache[key] = (i, H)
                    q = group_step(np.asarray(sc), H, own, r[i], y[i], q, o["tol"])
                g = own[:, None] * (q - r[i])
                Z, ZP = g.T @ x, g.T @ xP
                W[:] -= ZP
                J[:] += (q - r[i]).T @ x / n
                num += (Z * ZP).sum()                                                   # how much the steps of a group add up: beta shortens them
                den += ((g * g).sum(1) * x2).sum()
                L[i] = np.maximum(curvature(q, y[i]) * x2, L[i] / 10)
                r[i] = q
                if v is None:
                    s["S"] += ((q * q).sum(1) * x2).sum()
                    s["len"] += x2.sum()
            for _ in range(len(block)):
                s["t"] += 1
                w *= 1 - min(1.0, max(3 / (s["t"] + 3), 1 / max(1e-9, o["average"] * n)))
            if (j + len(block)) % 32 == 0 or j + len(block) >= len(rows) or o["fixed"] == 3:
                A[:] += (1 - w) * (W - A)
                w = 1.0
            if rec(A):
                return False
        if den > 0:
            s["overlap"] = (s["overlap"] + num / den) / 2
        return True

    def longest(curv):                                                                  # the ridge stops the growth there: the accelerated step 1/sqrt(n mu L)
        return 1 / np.sqrt(n * P.mu * curv) if curv > 0 else np.inf

    def first_step(curv):
        return min(1 / (2 * curv), longest(curv)) if curv > 0 else 0.0

    # --- the first pass: every row once; the step is the distance travelled over the size of the gradients met
    k0 = m = last = min(64, n)
    ahead = full(prob.rows(order[:k0]))
    P, m, D = Metric(ahead.mean(0), (ahead ** 2).mean(0), k0, n, lam, ahead, o, prob.along), 0, 0.0
    eta = first_step((P.times(ahead) * ahead).sum(1).mean() / K)
    while m < n:
        size = min(-(-min(max(24, m // 8), max(1, n // 20)) // B) * B, n - m)
        if not chunk(order[m:m + size], eta, n, P, None):
            return
        m += size
        if 2 * last <= m < n:                                                           # enough new rows: a better metric
            q = s["sq"] / m
            before, P = P.length(q), Metric(s["sum"] / m, q, m, n, lam, ahead, o, prob.along)
            f = P.length(q) / before if before > 0 else 1.0
            L *= f
            s["S"] *= f
            D, last = 0.0, m
        D = max(D, P.distance(W))
        eta = min(D / np.sqrt(s["S"]), longest(L[order[:m]].mean())) if D > 0 else first_step(s["len"] / m / K)
    c, q = min(1.0, eta * L.mean() / o["growth"]) if o["growth"] else 1.0, s["sq"] / n
    before, P = P.length(q), Metric(s["sum"] / n, q, n, n, lam, ahead, o, prob.along)
    L *= P.length(q) / before if before > 0 else 1.0

    # --- the later passes: the step grows by growth/(mean curvature) at each of them
    T = 1
    while True:
        T += 1
        mean = L.mean()
        if o["fixed"] == 3:
            if T == 2:                                                                  # fixed groups of rows of like curvature, formed once
                perm = np.argsort(L, kind="stable")
                gid[perm] = np.arange(n) // G
                ng = int(gid.max()) + 1
                members = [perm[k * G:(k + 1) * G] for k in range(ng)]
                ug = rng.random(ng)
            Lg = np.array([L[mb].mean() for mb in members])
            go, vg = visits(T, Lg, ug, rng, o)                                          # Ramp's unequal, evenly spaced visits, for the groups
            rows, v = np.concatenate([members[g] for g in go]), vg[gid]
        elif o["fixed"]:
            gs = rng.permutation(ng)
            last_g = ng - 1                                                             # the short group, if any, stays last so that groups stay aligned with the blocks
            gs = np.concatenate([gs[gs != last_g], [last_g]])
            idx = (gs[:, None] * G + np.arange(G)[None, :]).ravel()
            rows, v = order[idx[idx < n]], np.ones(n)
        else:
            rows, v = visits(T, L, u, rng, o)
        eta = min((o["growth"] * (c + T - 1) or 1 / 3) / mean, longest(mean)) if mean > 0 else 0.0
        rec.log(step=eta * mean, overlap=s["overlap"], newton=STATS["newton"] / max(1, STATS["groups"]), fail=STATS["fail"])
        size = -(-max(1, n // 20) // B) * B
        if o["fixed"] == 3:
            ends = np.flatnonzero(np.diff(gid[rows])) + 1
            ends = np.concatenate([ends[::max(1, size // G)], [len(rows)]]) if size >= G else np.concatenate([ends, [len(rows)]])
            ends = np.unique(ends[(ends > 0)])
            cuts = list(zip(np.concatenate([[0], ends[:-1]]).tolist(), ends.tolist()))
        else:
            cuts = [(j, j + size) for j in range(0, len(rows), size)]
        for a0, a1 in cuts:
            if not chunk(rows[a0:a1], eta, len(rows), P, v):
                return
