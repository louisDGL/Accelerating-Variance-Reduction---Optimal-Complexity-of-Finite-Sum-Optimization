"""cap_ramp: ramp_plain with safeguards on the growing step, all from quantities the run has already (no extra reads): the growth and the cap counted in units of 1/(beta L)
with beta the measured overlap of the moves (Theorem B of the growing-step section counts beta L_i), a cap from the largest curvature seen of each row, a test on the change of the table."""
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
         "bgrow": 0,            # 1: the step grows by growth/beta per pass (beta = measured overlap), in units of 1/(mean curvature)
         "bcap": 0,             # 1: cap 1/sqrt(beta n mu L) in place of 1/sqrt(n mu L)
         "lmax": 0,             # 1: cap min_i v_i/sqrt(beta^bcap n mu Lmax_i), Lmax_i the largest curvature seen of row i, v_i its visits in the pass
         "guard": 0,            # 1: when the mean change of the table per visit grows from a pass to the next, the counter of the growth is multiplied by back
         "back": 0.5,           # with guard: the factor; gtol: the guard acts only when the change grows by more than gtol times
         "gtol": 1.0,
         "smooth": 0,           # 1: the step rises within the pass, at each chunk, from the value of half a pass before to half a pass after (same mean step)
         "gfit": 0,             # > 0: from the second pass on, rows side by side g = clip(1 + gfit/rho, 2, group), rho = (beta - 1)/(g - 1) the mean overlap of two moves of a group
         "qgrow": 0,            # 1: q = sum max(L_new, L_old) / sum L_old over the visits of a pass (how much the curvatures rose between two visits); counter += 1/q
         "qcut": 0,             # > 1: when q > qcut, the counter is divided by q (the steps left the region where the curvatures were measured)
         "qmax": 0}             # > 1: when a row of at least the mean curvature comes back with a curvature more than qmax times the one it had, the counter is halved
TRACE = []                      # one entry per later pass, for diagnosis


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
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    y, B, G = prob.labels(), int(o["block"]) or (8 if K == 2 else 16), int(o["group"])
    order, u = rng.permutation(n), rng.random(n)
    W, J, A = (np.zeros((K, d)) for _ in range(3))                                      # the point; the mean of the stored gradients; the average, which is returned
    r, L = np.zeros((n, K)), np.zeros(n)                                                # the table: last error and last curvature of each row
    Lh = np.zeros(n)                                                                    # the largest curvature seen of each row
    s = {"t": 0, "overlap": 1.0, "S": 0.0, "sum": np.zeros(d), "sq": np.zeros(d), "len": 0.0, "dS": 0.0, "dN": 0, "G": G, "qn": 0.0, "qd": 0.0, "qm": 0.0, "Lm": np.inf}
    del TRACE[:]
    rec.note_memory(n * (K + 2) + 2 * K * d + 64 * d)

    def full(X):
        return X if isinstance(X, np.ndarray) else X.toarray()

    def chunk(rows, eta, N, P, v):
        """Visits of these rows with the step eta; N visits in the whole pass; v: visits planned for each row, None in the first pass. False when the run is over."""
        beta, num, den, w = max(1.0, s["overlap"]), 0.0, 0.0, 1.0
        for j in range(0, len(rows), B):
            block = rows[j:j + B]
            W[:] -= P.stored_gradients(W, J if v is not None else 0.0, eta * len(block) * n / N, lam)
            g_ = s["G"]
            for k in range(0, len(block), g_):
                i = np.array(list(dict.fromkeys(block[k:k + g_].tolist())))              # a row met twice in the group is taken once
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
                q = row_step(x @ W.T, beta * own * x2, r[i], y[i])
                g = own[:, None] * (q - r[i])
                Z, ZP = g.T @ x, g.T @ xP
                W[:] -= ZP
                J[:] += (q - r[i]).T @ x / n
                num += (Z * ZP).sum()                                                   # how much the steps of a group add up: beta shortens them
                den += ((g * g).sum(1) * x2).sum()
                if v is not None:
                    s["dS"] += (((q - r[i]) ** 2).sum(1) * x2).sum()
                    s["dN"] += len(i)
                Ln = curvature(q, y[i]) * x2
                if v is not None:
                    s["qn"] += np.maximum(Ln, L[i]).sum()
                    s["qd"] += L[i].sum()
                    h = L[i] >= s["Lm"]
                    if h.any():
                        s["qm"] = max(s["qm"], float((Ln[h] / L[i][h]).max()))
                L[i] = np.maximum(Ln, L[i] / 10)
                Lh[i] = np.maximum(Lh[i], L[i])
                r[i] = q
                if v is None:
                    s["S"] += ((q * q).sum(1) * x2).sum()
                    s["len"] += x2.sum()
            for _ in range(len(block)):
                s["t"] += 1
                w *= 1 - min(1.0, max(3 / (s["t"] + 3), 1 / max(1e-9, o["average"] * n)))
            if (j + B) % 32 == 0 or j + B >= len(rows):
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
            Lh *= f
            s["S"] *= f
            D, last = 0.0, m
        D = max(D, P.distance(W))
        eta = min(D / np.sqrt(s["S"]), longest(L[order[:m]].mean())) if D > 0 else first_step(s["len"] / m / K)
    c, q = min(1.0, eta * L.mean() / o["growth"]) if o["growth"] else 1.0, s["sq"] / n
    before, P = P.length(q), Metric(s["sum"] / n, q, n, n, lam, ahead, o, prob.along)
    L *= P.length(q) / before if before > 0 else 1.0

    # --- the later passes: the step grows by growth/(mean curvature) at each of them
    T, Te, last = 1, 1.0, None
    Lh *= P.length(q) / before if before > 0 else 1.0
    while True:
        T += 1
        bet = max(1.0, s["overlap"]) if o["bcap"] or o["bgrow"] else 1.0
        now = s["dS"] / s["dN"] if s["dN"] else None                                     # mean change of the table per visit in the last pass
        s["dS"], s["dN"] = 0.0, 0
        qT = s["qn"] / s["qd"] if s["qd"] > 0 else 1.0
        s["qn"], s["qd"] = 0.0, 0.0
        if o["guard"] and now is not None and last is not None and now > o["gtol"] * last:
            Te = max(1.0, Te * o["back"]) if o["back"] < 1 else Te
        elif o["qmax"] and s["qm"] > o["qmax"]:
            Te = max(1.0, Te / 2)
        elif o["qcut"] and qT > o["qcut"]:
            Te = max(1.0, Te / qT)
        else:
            Te += (1 / max(1.0, s["overlap"]) if o["bgrow"] else 1.0) / (qT if o["qgrow"] else 1.0)
        if now is not None:
            last = now
        if o["gfit"] and s["G"] > 1:
            rho = max(1e-9, (max(1.0, s["overlap"]) - 1) / (s["G"] - 1))
            s["G"] = int(min(G, max(2, np.floor(1 + o["gfit"] / rho))))
        qm, s["qm"] = s["qm"], 0.0
        mean = L.mean()
        s["Lm"] = mean
        rows, v = visits(T, L, u, rng, o)
        cap = 1 / np.sqrt(n * P.mu * mean * (bet if o["bcap"] else 1.0)) if mean > 0 else np.inf
        if o["lmax"] and mean > 0:
            cap = min(cap, float(np.min(v / np.sqrt(n * P.mu * np.maximum(Lh, 1e-300) * (bet if o["bcap"] else 1.0)))))
        eta = min((o["growth"] * (c + Te - 1) or 1 / 3) / mean, cap) if mean > 0 else 0.0
        TRACE.append((T, s["G"] + Te / 1000 if o["gfit"] else round(Te, 3), eta * mean, cap * mean, now, float(Lh.max() / mean) if mean > 0 else 0.0, s["overlap"], qT, qm))
        rec.log(step=eta * mean, overlap=s["overlap"])
        size = -(-max(1, n // 20) // B) * B
        for j in range(0, len(rows), size):
            e = eta
            if o["smooth"] and mean > 0:
                e = min((o["growth"] * (c + Te - 1 + (j + size / 2) / len(rows) - 0.5) or 1 / 3) / mean, cap)
            if not chunk(rows[j:j + size], e, len(rows), P, v):
                return
