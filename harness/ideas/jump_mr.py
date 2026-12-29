"""jump_mr: trap_mr (ramp_mr with safeguards on its restart) with guards on its end-of-pass jump (knobs jfull, jsec, jback, rfcos; all 0 = trap_mr exactly, rfloor 0 = ramp_mr).
Setting kept by the jump agent: rfloor=0.5 rfcos=0.3 jback=1 (the pass after a jump judges it: a turn-back halves the jump length; the floor of the restart is waived
when cos(D_T, D_{T-1}) < -0.3). jfull and jsec were tried and rejected (jfull changes no decision; jsec's filter removes the gains on the development tasks).
trap_mr: ramp_mr with safeguards on its restart (knobs rtwo, rfloor, rjump, rcos, rgap; all 0 = ramp_mr exactly).
ramp_mr: Ramp's own switch (grit_rules.md Section 10: RampNewton if K = 2, full rows, n >= d^2 and d <= 100) with smallridge_mr in place of RampSAGA elsewhere: the change under test
(an end-of-pass guarded extrapolation and a restart of the step's growth) only where Ramp runs RampSAGA. RampNewton is harness/methods/ramp_newton.py, RampSAGA+change is
harness/ideas/smallridge_mr.py with its defaults, both copied here unchanged (only their run functions renamed) so that the version of this file covers all the code that runs.
The settings are those of smallridge_mr; RampNewton has none."""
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
         "group": 8,
         "mom": 0.5,            # end of pass: W += mom * (W_T - W_{T-1}) when guarded test passes
         "guard": 1,            # 1: extrapolate only when <D_T, D_{T-1}> > 0 in the norm of P^-1 and <drift, D_T> < 0
         "restart": 2,          # 1: halve the effective pass count of the step growth when <drift, D_T> > 0 (O'Donoghue-Candes test with the table's drift); 2: when <D_T, D_{T-1}> < 0
         "rtwo": 0,             # restart (2) only when the sign <D_T, D_{T-1}> was also negative at the previous test: a contracting mode with factor a < 0 is negative at every pass
         "rfloor": 0.0,         # after a restart the effective pass count never goes below rfloor * (T - 1)
         "rfree": 0,            # 1: the floor rfloor is waived when the sign was also negative at the previous test (two negatives in a row: an overshooting mode)
         "rjump": 0,            # 1: after a restart the effective pass count never goes below its value at the last accepted jump
         "rfcos": 0.0,          # > 0: the floor rfloor is waived when cos(D_T, D_{T-1}) < -rfcos in the norm of P^-1 (a clearly oscillating sign)
         "jfull": 0,            # 1: the jump's sign test <D_T, D_{T-1}> and its cos in the full norm of P^-1 (rank-one part included), not diag(M)^-1
         "jback": 0,            # 1: the pass after a jump judges it: if its displacement turns back (cos(D_T+1, D_T) < 0) the jump length is halved, else doubled back up to mom; 2: also no restart on such a turn-back (caused by the jump, not by the step)
         "jsec": 0.0,           # > 0: jump length m <= jsec * t*, t* = -s1/(s1 - s0) the minimum along D_T of the secant model of the table's slopes s1 = <drift_T, D_T>, s0 = <drift_{T-1}, D_T>; no jump if s1 <= s0
         "rcos": 0.0,           # restart (2) only when cos(D_T, D_{T-1}) < -rcos in the norm of P^-1
         "rgap": 0,             # at least rgap passes between two restarts
         "cos": 0.0,            # guard: also require cos(D_T, D_{T-1}) > cos in the norm of P^-1
         "mmax": 0.0,           # > 0: adaptive extrapolation (Aitken on one direction): m = min(mmax, mom * r/(1-r)), r = <D_T,D_{T-1}>/|D_{T-1}|^2, used only if 0 < r < 1
         "off": 0,              # 1: switch the extrapolation off for good after the first pass whose displacement turns back (cos < 0) after a move
         "cat": 0.0,            # Catalyst: extra ridge kappa = cat * lam (raw units), centred at Y, updated every catp passes
         "catp": 2,
         "catdecay": 1.0}       # kappa multiplied by this at each outer step            # rows treated side by side, at the same point


TRACE = None                                                                            # a list to record the end-of-pass tests (diagnostics only; None in runs)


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
def run_saga(prob, knobs, seed, rec):
    o, n, d, K, lam = knobs, prob.n, prob.d, prob.K, prob.lam
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    y, B, G = prob.labels(), int(o["block"]) or (8 if K == 2 else 16), int(o["group"])
    order, u = rng.permutation(n), rng.random(n)
    W, J, A = (np.zeros((K, d)) for _ in range(3))                                      # the point; the mean of the stored gradients; the average, which is returned
    r, L = np.zeros((n, K)), np.zeros(n)                                                # the table: last error and last curvature of each row
    s = {"t": 0, "overlap": 1.0, "S": 0.0, "sum": np.zeros(d), "sq": np.zeros(d), "len": 0.0, "kap": 0.0, "Y": 0.0}
    rec.note_memory(n * (K + 2) + 2 * K * d + 64 * d)

    def full(X):
        return X if isinstance(X, np.ndarray) else X.toarray()

    def chunk(rows, eta, N, P, v):
        """Visits of these rows with the step eta; N visits in the whole pass; v: visits planned for each row, None in the first pass. False when the run is over."""
        beta, num, den, w = max(1.0, s["overlap"]), 0.0, 0.0, 1.0
        for j in range(0, len(rows), B):
            block = rows[j:j + B]
            W[:] -= P.stored_gradients(W, (J - s["kap"] * s["Y"]) if v is not None else 0.0, eta * len(block) * n / N, lam + (s["kap"] if v is not None else 0.0))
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
                q = row_step(x @ W.T, beta * own * x2, r[i], y[i])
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
            if (j + B) % 32 == 0 or j + B >= len(rows):
                A[:] += (1 - w) * (W - A)
                w = 1.0
            if rec(A):
                return False
        if den > 0:
            s["overlap"] = (s["overlap"] + num / den) / 2
        return True

    def longest(curv):                                                                  # the ridge stops the growth there: the accelerated step 1/sqrt(n mu L)
        mu = P.mu * (lam + s["kap"]) / lam if lam > 0 else P.mu
        return 1 / np.sqrt(n * mu * curv) if curv > 0 else np.inf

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
    T, Te, Wp, Dp, restarts, moves, moved, dead = 1, 1.0, W.copy(), None, 0, 0, False, False
    wasneg, lastr, Tjump, dr_p, mfac = False, -10 ** 9, 0.0, None, 1.0
    kap0 = o["cat"] * lam
    if kap0 > 0:                                                                        # Catalyst: start the outer loop at the end of the first pass
        s["kap"], s["Y"], Xp, alpha, qc = kap0, W.copy(), W.copy(), 1.0, lam / (lam + kap0)
        alpha = np.sqrt(qc) if qc > 0 else 0.5
    while True:
        T += 1
        Te += 1
        mean = L.mean()
        rows, v = visits(T, L, u, rng, o)
        eta = min((o["growth"] * (c + Te - 1) or 1 / 3) / mean, longest(mean)) if mean > 0 else 0.0
        rec.log(step=eta * mean, overlap=s["overlap"], restarts=restarts, moves=moves)
        size = -(-max(1, n // 20) // B) * B
        for j in range(0, len(rows), size):
            if not chunk(rows[j:j + size], eta, len(rows), P, v):
                return
        D = W - Wp                                                                      # displacement of this pass; no read
        drift = J + lam * W + (s["kap"] * (W - s["Y"]) if kap0 > 0 else 0.0)            # the table's estimate of the gradient
        if o["restart"]:
            prev = wasneg
            if o["restart"] == 1:
                bad = (drift * D).sum() > 0
            elif Dp is None:
                bad = False
            else:
                d0, p0, q0 = (D * Dp / P.M).sum(), (Dp * Dp / P.M).sum(), (D * D / P.M).sum()
                c0 = d0 / np.sqrt(p0 * q0) if p0 > 0 and q0 > 0 else 0.0
                neg = c0 < -o["rcos"]
                bad = neg and (not o["rtwo"] or wasneg)
                wasneg = neg
            if bad and o["jback"] >= 2 and o["restart"] == 2 and moved and c0 < 0:
                bad = False
            if bad and o["rgap"] and T - lastr < o["rgap"]:
                bad = False
            if bad:
                waive = (o["rfree"] and prev) or (o["rfcos"] > 0 and o["restart"] == 2 and c0 < -o["rfcos"])
                Te, restarts, lastr = max(1.0, Te / 2, 0.0 if waive else o["rfloor"] * (T - 1), Tjump if o["rjump"] else 0.0), restarts + 1, T
        if o["mom"] > 0 and Dp is not None:
            dd, pp, ddn = (D * Dp / P.M).sum(), (Dp * Dp / P.M).sum(), (D * D / P.M).sum()
            if o["jfull"]:                                                              # rank-one part of P^-1: rho (W a)(W a)'
                dd, pp, ddn = dd + P.rho * ((D @ P.a) * (Dp @ P.a)).sum(), pp + P.rho * ((Dp @ P.a) ** 2).sum(), ddn + P.rho * ((D @ P.a) ** 2).sum()
            cs = dd / np.sqrt(pp * ddn) if pp > 0 and ddn > 0 else 0.0
            if o["jback"] and moved:
                mfac = mfac / 2 if cs < 0 else min(1.0, 2 * mfac)
            if o["off"] and moved and cs < 0:
                dead = True
            ok = not dead and (not o["guard"] or (dd > 0 and (drift * D).sum() < 0 and cs > o["cos"]))
            moved = False
            m = o["mom"] * mfac
            if o["mmax"] > 0:
                rr = dd / pp if pp > 0 else 0.0
                m = min(o["mmax"], o["mom"] * rr / (1 - rr)) if 0 < rr < 1 else 0.0
            s1 = (drift * D).sum()
            tstar = None
            if o["jsec"] > 0:
                s0 = (dr_p * D).sum() if dr_p is not None else s1
                tstar = -s1 / (s1 - s0) if s1 - s0 > 0 else 0.0
                m = min(m, o["jsec"] * tstar)
            if TRACE is not None:
                TRACE.append({"T": T, "Te": Te, "W": W.copy(), "D": D.copy(), "Dp": Dp.copy(), "drift": drift.copy(), "drp": None if dr_p is None else dr_p.copy(),
                              "ok": bool(ok), "m": float(m), "dd": float(dd), "cs": float(cs), "s1": float(s1), "tstar": tstar, "Mdiag": P.M.copy(), "rho": P.rho, "a": P.a.copy(), "restarts": restarts})
            if ok and m > 0:
                W[:] += m * D
                moves, moved, Tjump = moves + 1, True, Te
        if kap0 > 0 and (T - 1) % int(o["catp"]) == 0:                                  # Catalyst outer step (Lin, Mairal, Harchaoui 2015, constant kappa form)
            a2 = alpha * alpha
            anew = (-(a2 - qc) + np.sqrt((a2 - qc) ** 2 + 4 * a2)) / 2
            beta = alpha * (1 - alpha) / (a2 + anew)
            s["Y"] = W + beta * (W - Xp)
            Xp, alpha = W.copy(), anew
            s["kap"] *= o["catdecay"]
            qc = lam / (lam + s["kap"]) if s["kap"] > 0 else 1.0
        Dp, Wp, dr_p = D, W.copy(), J + lam * W + (s["kap"] * (W - s["Y"]) if kap0 > 0 else 0.0)


# ================================================================== RampNewton (harness/methods/ramp_newton.py)
RULES = {"block": 64, "grow": 1 / 4, "largest": 1 / 10, "later": 5,                             # first block; next ones: part of the rows read, of all the rows; blocks in a later pass
         "vectors": 7,                                                                          # random vectors for the leverages; up to so many columns the leverages are exact
         "pay": 10.0, "more": 4.0, "still": 0.1, "flat": 1e-12,                                 # rows that pay for the curvature: C, its growth per pass; change of curvature that is not made; model without curvature
         "kept": 0.5, "near": 0.3, "chord": 2.0, "cut": (1 - 1e-6, 0.9),                        # drift after which the factor is renewed; row equation; chord beyond this move; largest s h (few columns, more)
         "memory": 0.75, "errors": 3.0}                                                         # test of the point returned (Q7)


# ------------------------------------------------------------------ Section Q3: random numbers
class Stream:
    """a <- a + constant; the two halves of the 128-bit product a (a xor constant), one xor the other."""
    def __init__(self, a):
        self.a = a % 2 ** 64

    def next(self):
        self.a = (self.a + 0xa0761d6478bd642f) % 2 ** 64
        p = self.a * (self.a ^ 0xe7037ed1a0b428db)
        return (p >> 64) ^ (p % 2 ** 64)


def stream(seed):
    """One sequence for the order of the rows, one for the signs."""
    return Stream(seed * 0x9E3779B97F4A7C15 + 1234567), Stream(seed * 0x9E3779B97F4A7C15 + 7654321)


def permutation(n, s):
    p = list(range(n))
    for i in range(0, n - 1, 2):
        R = s.next()
        for k, half in ((i, R % 2 ** 32), (i + 1, R >> 32)):
            j = k + (half * (n - k) >> 32)
            p[k], p[j] = p[j], p[k]
    return np.array(p, dtype=np.int64)


def signs(d, r, s):
    E = np.empty((r, d))
    for j in range(0, d, 8):
        R = s.next()
        for k in range(min(8, d - j)):
            for v in range(1, r + 1):
                E[v - 1, j + k] = -1.0 if R >> (8 * k + v) & 1 else 1.0
    return E / np.sqrt(r)


# ------------------------------------------------------------------ the loss of a row as a function of its signed score z
def q_(z):
    return np.exp(-np.logaddexp(0.0, 2 * z))                    # error of a row: slope of f is -q


def h_(z):
    return 2 * q_(z) * q_(-z)                                   # curvature 2 q (1 - q)


def chord(z0, z):
    """Q5 (d): curvature with which the model that touches the loss at z has the right value at z0 too."""
    f = lambda x: np.logaddexp(0.0, -2 * x) / 2
    e = z0 - z
    return 2 * np.maximum(0.0, f(z0) - f(z) + q_(z) * e - 1e-6 * (np.abs(z0) + np.abs(z))) / np.maximum(e * e, 1e-30)


def points(A, s, r, k, near):
    """Q5 (c): z with (z - A) k = s (r + q(z)), to the accuracy that the rules ask."""
    z = A.copy()
    far = np.flatnonzero(np.abs(s * (r + q_(A)) / (k + s * h_(A))) > near)
    if len(far):
        a, s, r, k = A[far], s[far], r[far], k[far]
        lo = a + s / k * r
        hi = lo + s / k
        x = np.where(lo >= 0, lo, np.minimum(0.0, hi))
        on = np.ones(len(far), bool)
        for _ in range(60):
            D = (s * (r + q_(x)) - (x - a) * k) / (k + s * h_(x))
            x = np.where(on, np.clip(x + D, lo, hi), x)
            on &= np.abs(D) > near
            if not on.any():
                break
        z[far] = x
    return z


def first_block(n, d, o=RULES):
    """Q4: rows of the first block (counted twice, Q8)."""
    b = -(-max(int(o["block"]), d) // 8) * 8
    return n if b + b // 4 >= n else b


def checkpoints(n, budget):
    """The checkpoints, in visits, at which the compiled program reports (grit.run: the grid of the final test, suite.fine_grid, times n, rounded up)."""
    g = [0.05, 0.1, 0.15, 0.2] + [i / 4 for i in range(1, 33)] + [8 + i / 2 for i in range(1, 25)] + list(range(21, int(budget) + 1))
    return np.unique(np.maximum(1, np.ceil(np.array([c for c in g if c <= budget], float) * n - 1e-6)).astype(np.int64))


def run_newton(prob, knobs, seed, rec):
    o = RULES
    if prob.K != 2 or prob.sparse:
        raise ValueError("RampNewton takes two classes and full rows")
    n, d, lam = prob.n, prob.d, prob.lam
    rng = stream(seed)
    r_ = int(o["vectors"])
    few = d <= r_
    order = permutation(n, rng[0])                              # row i below is the i-th row of this order
    t = 2.0 * np.asarray(prob.labels(), float)[order] - 1
    eye = np.eye(d)
    u = (np.arange(n) * 2654435769 % 2 ** 32 // 2 ** 9) / 2 ** 23    # the number of each row
    w, g, S = np.zeros(d), np.zeros(d), np.zeros((d, d))
    c, h, cs, M, lev, at = (np.zeros(n) for _ in range(6))
    mu, HD, HE, e = 0.0, 0.0, 0.0, 0.0
    P = B = None
    rec.note_memory(8 * n + 3 * d * d)
    zero = np.zeros((2, d))

    def take(a, b):
        """The rows a .. b - 1 of the order: one read each, which pays for their one evaluation, the score A = t w.x, formed under the meter (it counts its multiplications);
        the rest is arithmetic in the study's count, done on a plain copy that the meter does not see (so the column `multiplications` leaves it out)."""
        x = prob.rows(order[a:b])
        return np.asarray(x, float), t[a:b] * np.asarray(x @ w, float)

    def leverages(x):
        return (np.linalg.solve(P, x.T).T * x).sum(1) if few else ((x @ B.T) ** 2).sum(1)

    def pays(s, new, i, C):                                     # Q5 (e), for a row without curvature in S
        f = C * s
        return np.where(u[i] < f * new, np.maximum(new, 1 / np.maximum(f, 1e-300)), 0.0)

    def test(A, first):                                         # Q7: is w better than 0 on the rows of the block?
        nonlocal HD, HE
        gain = np.log(2) - np.logaddexp(0.0, -2 * A)
        D, E = gain.sum(), (gain ** 2).sum()
        if not first:
            return D >= -o["errors"] * np.sqrt(E)
        HD, HE = o["memory"] * HD + D, o["memory"] ** 2 * HE + E
        return HD > o["errors"] * np.sqrt(HE)

    grid, at_k = checkpoints(n, getattr(rec, "budget", 100)), [0]

    def report(visits, passed):
        """rec(point returned) at the blocks where the compiled program reports; True when the run is over."""
        k = at_k[0]
        if k < len(grid) and visits < grid[k]:
            return False
        while at_k[0] < len(grid) and visits >= grid[at_k[0]]:
            at_k[0] += 1
        return rec(np.array([-w, w]) if passed else zero)

    prob.charge(first_block(n, d, o))                           # Q8: the rows of the first block are summed before their visit
    m = 0
    while m < n:                                                # the first pass
        b = -(-max(int(o["block"]), d, min(int(m * o["grow"]), int(n * o["largest"] + 1e-9))) // 8) * 8
        if m + b + b // 4 >= n:
            b = n - m
        i = slice(m, m + b)
        (x, A), ti = take(m, m + b), t[i]
        old, mu = mu, (m + b) * lam
        s = (x * x).sum(1) / mu if m == 0 else leverages(x)
        z = at[i] = points(A, s, np.zeros(b), np.ones(b), o["near"])
        h[i] = h_(z)
        c[i] = -q_(z) - h[i] * z
        r1 = c[i] + h[i] * A
        M[i] = pays(s, h[i], i, o["pay"])
        cs[i] = r1 - M[i] * A
        k = M[i] > 0
        g += (ti * r1) @ x + (mu - old) * w
        S += (x[k].T * M[i][k]) @ x[k]
        P = S + mu * eye
        passed = test(A, True) if m else False
        w = w - np.linalg.solve(P, g)
        g[:] = 0.0
        m += b
        if not few:
            B = np.linalg.solve(np.linalg.cholesky(P).T, signs(d, r_, rng[1]).T).T     # b_v = L^-T D^(-1/2) e_v
        if report(m, passed):
            return
    T, C, last = 1, o["pay"], P
    size = 8 * -(-(-(-n // 8)) // int(o["later"]))
    while True:                                                 # the later passes, same order
        T += 1
        C *= o["more"]
        for a in range(0, n, size):
            i = slice(a, min(a + size, n))
            (x, A), ti = take(a, min(a + size, n)), t[i]
            if T == 2:
                lev[i] = leverages(x)                           # with the last factor of the first pass
            s = np.minimum(lev[i], o["cut"][0 if few else 1] / np.maximum(h[i], 1e-300))
            r = c[i] + h[i] * A
            z = points(A, s, r, 1 - h[i] * s, o["near"])
            new = np.where(np.abs(at[i] - z) > o["chord"], np.maximum(h_(z), chord(at[i], z)), h_(z))
            at[i] = z
            c[i] = -q_(z) - new * z
            r1 = c[i] + new * A
            f = np.maximum(C * s, 1e-300)
            top = np.maximum(new, 1 / f)
            M1 = np.where((M[i] > 0) & (h[i] > o["flat"]), np.minimum(M[i] * new / np.maximum(h[i], 1e-300), top), pays(s, new, i, C))
            M1 = np.where(np.abs(M1 - M[i]) <= o["still"] * np.maximum(M1, M[i]), M[i], M1)
            dM = M1 - M[i]
            k = dM != 0
            g += (ti * (r1 - cs[i] - M[i] * A)) @ x
            S += (x[k].T * dM[k]) @ x[k]
            e += (np.abs(dM) * s).sum()
            h[i], M[i], cs[i] = new, M1, r1 - M1 * A
            fresh = e > o["kept"]
            if fresh:
                last = S + mu * eye
                e = 0.0
            dw = np.linalg.solve(last, g)
            w = w - dw
            g = np.zeros(d) if fresh else g - (S @ dw + mu * dw)
            if report((T - 1) * n + i.stop, test(A, False)):
                return


# ------------------------------------------------------------------ Ramp's switch: the sizes alone choose the form
def newton_form(prob):
    """grit_rules.md Section 10 (grit.engine with SWITCH rows 1, columns 100): d counts every column of the table."""
    return prob.K == 2 and not prob.sparse and prob.n >= prob.d * prob.d and prob.d <= 100


def run(prob, knobs, seed, rec):
    if newton_form(prob):
        return run_newton(prob, knobs, seed, rec)
    return run_saga(prob, knobs, seed, rec)
