"""Ramp ("grit" in the programs), the reference program: a transcription of grit_rules.md in numpy, double precision, written to be read and checked, not to be fast (15 to 100 microseconds per visit).
This file is the first form, RampSAGA (first part of the rules), and the choice of the form (Section 10); the second form, RampNewton, is in grit_ref_quad.py, and `run` hands over to it.
It was written from the page of rules alone, not from the compiled codes; every step carries the number of its section there. The K rows of W are always kept, also for two classes.

  steps(X, y, K, lam, rng)       generator: after each block of visits it gives (visits so far, A), A = the point returned
  run(prob, cfg, seed, rec)      method file of the harness (three seeds per task in the final test: a check of the compiled code, not a result), in the form that `engine` gives; cfg = {"engine": "ramp"} or "quad" forces one
  same random numbers as grit.py with cfg = {"exact": 1}: numpy's generator, in the order of Section 6: permutation of the rows, the n counters, one number per visit of a later pass
cfg (tests only): any key of RULES. COUNT: multiplications of the last run, by kind (see `multiplications` in grit.py)."""
import numpy as np
import grit_ref_quad
from scipy.special import wrightomega                       # w with w + log w = z

RULES = {"B": (8, 16), "G": 8, "every": 32,                                                    # visits per block (two classes, more), rows side by side, visits per average (Section 3)
         "growth": 1 / 3, "first": 1 / 2,                                                      # step: growth per pass, first chunk
         "cut": 0.6, "least": 1 / 4, "most": 50.0, "keep": 1 / 10,                             # own step: eta_i - cut/L_i; visits per pass; largest fall of a curvature
         "jitter": 1 / 2, "average": 0.3, "start": 3.0,                                        # order of the visits; average
         "ridge": 4.0, "share": 1 / 16, "ahead": 64, "virtual": 200.0,                         # metric
         "chunk": (24, 8, 20), "powers": (1.0,)}                                               # chunks: at least 24 rows, a part 1/8 of the rows read, at most 1/20 of the data; powers of the scales
SPARSE = {"B": 1, "G": 1, "every": 1, "share": 1.0, "powers": (1.0, 3 / 4, 1 / 2, 1 / 4, 0.0)}     # rows given in sparse form (Section 7): what replaces the values above
SPEC = {"name": "grit_ref", "hypers": {}, "fixed": {}, "default": lambda prob: {}, "source": "this study (rules: grit_rules.md)", "needs_dense": True, "role": "other"}
SOURCES = ("grit_ref.py", "grit_ref_quad.py", "grit_rules.md")
COUNT = {}


def add(kind, k):
    COUNT[kind] = COUNT.get(kind, 0) + int(k)


class Metric:
    """Section 2: P = diag(M) - c (Ma)(Ma)', P^-1 = diag(1/M) + rho aa'. a, q: means of x and x^2 over the m rows read; ahead: the 64 rows kept in memory; w: point whose size chooses the power (Section 7)."""
    def __init__(self, a, q, m, n, lam, ahead, o, w=None):
        s = q if m == n else (m * q + o["virtual"] * q.mean()) / (m + o["virtual"])
        M = 1 / (s + o["ridge"] * lam); self.power = 1.0
        if len(o["powers"]) > 1 or o["share"] == 1:                                             # Section 7
            w2 = (w ** 2).sum(0) if w is not None else np.zeros(len(s))
            if w2.any(): self.power = min(o["powers"], key=lambda p: (M ** p * s).sum() * (w2 / M ** p).sum())
            l = np.log2(np.where(s > 0, M ** self.power, np.nan)); low = np.floor(np.nanmin(l) + 0.5); wide = np.nanmax(l) - low; unit = 1.0 if wide <= 15.4 else np.ceil(8 * wide / 15) / 8
            M = 2.0 ** (low + unit * np.where(s > 0, np.clip(np.floor((np.nan_to_num(l) - low) / unit + 0.5), 0, 15), 0))
        self.M = M
        e = (M * a * a).sum(); rest = (M * q).sum() - e + n * lam / (1 / M).mean()
        b = max(0.0, 1 - o["share"] / (1 - o["share"]) * rest / e) if e > 0 and o["share"] < 1 else 0.0
        self.a, self.Ma, self.c, self.rho, self.mu = a, M * a, b / e if b else 0.0, b / ((1 - b) * e) if b else 0.0, lam * M.min()
        plain = (ahead ** 2 @ M).sum()
        self.kap = (self.times(ahead) * ahead).sum() / plain if plain > 0 else 1.0
        add("metric", 8 * len(a) + 4 * ahead.size)

    def times(self, X):                                     # rows times P
        return X * self.M - self.c * np.outer(X @ self.Ma, self.Ma)

    def length(self, q):                                    # l(P): mean of |x|_P^2 over the rows whose columns have the mean squares q
        return self.kap * (self.M * q).sum()

    def distance(self, W):                                  # |W| in the norm of P^-1
        return np.sqrt((W * W / self.M).sum() + self.rho * ((W @ self.a) ** 2).sum())

    def old_gradients(self, W, J, g, lam):                  # Section 3, point 1: g (J + lam W) (P^-1 + g lam I)^-1, the inverse by the formula of Sherman and Morrison
        E = 1 / (1 / self.M + g * lam); Y = (J + lam * W) * E; v = self.a * E
        return g * (Y - (self.rho / (1 + self.rho * (self.a * v).sum())) * np.outer(Y @ self.a, v))


def equation(v, s, r, y):
    """Section 3, point 2, for the rows of a group: the solution q of q = p(v - s (q - r)) - e_y. With the probabilities P = q + e_y and c = v + s (r + e_y): s P_k + log P_k = c_k - l, sum P = 1.
    For a given l, P_k = omega(c_k - l + log s)/s; the sum decreases with l and is convex, and is at least 1 at l = max c - s: Newton on l, kept above the largest l known to be too small."""
    K = v.shape[1]; e = np.arange(len(v)); c = v + s[:, None] * r; c[e, y] += s; s = s[:, None]; top = v.max(1, keepdims=True); low = c.max(1, keepdims=True) - s
    l = np.maximum(top + np.log(np.exp(v - top).sum(1, keepdims=True)), low); ls = np.log(np.maximum(s, 1e-300))      # first try: l at the old error
    last = np.inf
    for _ in range(200):
        P = wrightomega(c - l + ls) / np.maximum(s, 1e-300); S = P.sum(1, keepdims=True); move = (S - 1) / (P / (1 + s * P)).sum(1, keepdims=True); add("equation", 2 * K * len(v))
        far, err = np.abs(move), np.abs(S - 1)
        if ((far <= 1e-15 * (1 + np.abs(l))) | (err <= 1e-15) | (far >= last / 2) & (err < 1e-9)).all(): break             # the third: only rounding is left
        last = far; low = np.where(S >= 1, np.maximum(low, l), low); l = np.maximum(l + move, low)
    q = P / S; q[e, y] = 0.0; q[e, y] = -q.sum(1)                # the error at the right class is minus the sum of the others: no loss of digits when P_y is near 1
    return q


def curvature(q, y):
    """h = tr(C^2)/tr(C), C = diag(p) - pp', p = q + e_y; written with 1 - max p so that no digit is lost when a probability is near 1."""
    e = np.arange(len(q)); p = np.maximum(q, 0.0); p[e, y] = 1 + q[e, y]; m = p.argmax(1); top = p[e, m].copy(); p[e, m] = 0.0
    rest = p.sum(1); o2 = (p ** 2).sum(1); o3 = (p ** 3).sum(1); tr = top * rest + rest - o2
    return np.where(tr > 0, (top ** 2 * (rest ** 2 + 2 * o2) + o2 - 2 * o3 + o2 ** 2) / np.where(tr > 0, tr, 1.0), 0.0)


def steps(X, y, K, lam, rng, cfg=None, info=None):
    o = {**RULES, **(cfg or {})}; B, G, every = int(o["B"][K > 2] if isinstance(o["B"], tuple) else o["B"]), int(o["G"]), int(o["every"]); (n, d) = X.shape; info = {} if info is None else info; COUNT.clear()
    order = rng.permutation(n); u = rng.random(n)                                               # Section 6: the random numbers
    wide = d * n // max(1, np.count_nonzero(X)) if o["share"] == 1 else 0                       # Section 7: rows that hold d entries together
    if o["share"] == 1 and 2 * np.count_nonzero(X) > n * d: o["powers"] = (1.0,)
    W, J, A = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d)); r, L = np.zeros((n, K)), np.zeros(n)
    s = {"t": 0, "R": 1.0, "S": 0.0, "sum": np.zeros(d), "sq": np.zeros(d), "len": 0.0}

    def round_up(k): return -(-k // B) * B

    def chunk(rows, eta, N, P, v):
        """Section 3: the blocks of a chunk, A given after each; v = visits planned for each row, or None in the first pass."""
        beta = max(1.0, s["R"]); num = den = 0.0; w = 1.0
        for j in range(0, len(rows), B):
            block = rows[j:j + B]; b = len(block)
            W[:] -= P.old_gradients(W, J if v is not None else 0.0, eta * b * n / N, lam); add("block", 6 * K * d + 3 * d)
            for k in range(0, b, G):
                i = list(dict.fromkeys(block[k:k + G].tolist()))                                # a row met twice in the group is taken once
                x = X[i]; xP = P.times(x); x2 = (xP * x).sum(1); add("rows", len(i) * (3 * K * d + 4 * d))
                if v is None:
                    own = np.full(len(i), eta); s["sum"] += x.sum(0); s["sq"] += (x * x).sum(0); add("rows", len(i) * d)
                else: own = eta / v[i]; own = np.maximum(own / 2, own - o["cut"] / np.maximum(L[i], 1e-300))
                q = equation(x @ W.T, beta * own * x2, r[i], y[i]); dr = q - r[i]; g = own[:, None] * dr; Z, ZP = g.T @ x, g.T @ xP
                W[:] -= ZP; J[:] += dr.T @ x / n; num += (Z * ZP).sum(); den += ((g * g).sum(1) * x2).sum()
                L[i] = np.maximum(curvature(q, y[i]) * x2, o["keep"] * L[i]); r[i] = q
                if v is None: s["S"] += ((q * q).sum(1) * x2).sum(); s["len"] += x2.sum()
            for _ in range(b): s["t"] += 1; w *= 1 - min(1.0, max(o["start"] / (s["t"] + o["start"]), 1 / (o["average"] * n)))
            if (j + B) % every == 0 or j + B >= len(rows):
                A[:] += (1 - w) * (W - A); w = 1.0; add("average", K * d)
            yield s["t"], A
        if den > 0: s["R"] = (s["R"] + num / den) / 2

    # Section 4: the first pass
    k0 = min(int(o["ahead"]), n); ahead = X[order[:k0]]; last = k0
    P = Metric(ahead.mean(0), (ahead ** 2).mean(0), k0, n, lam, ahead, o)
    lim = lambda L_: 1 / np.sqrt(n * P.mu * L_) if L_ > 0 else np.inf
    begin = lambda L_: min(o["first"] / L_, lim(L_)) if L_ > 0 else 0.0
    eta = begin((P.times(ahead) * ahead).sum(1).mean() / K); D = 0.0; m = 0; info["steps"] = [(0, eta)]; info["metrics"] = [P]
    while m < n:
        size = min(round_up(max(wide, min(max(o["chunk"][0], m // o["chunk"][1]), max(1, n // o["chunk"][2])))), n - m)
        yield from chunk(order[m:m + size], eta, n, P, None); m += size
        if max(2 * last, wide) <= m < n:                                                       # (i): new metric
            q = s["sq"] / m; before = P.length(q); P = Metric(s["sum"] / m, q, m, n, lam, ahead, o, W); f = P.length(q) / before if before > 0 else 1.0
            L *= f; s["S"] *= f; D = 0.0; last = m; info["metrics"].append(P)
        D = max(D, P.distance(W)); add("chunk", 2 * K * d)                                      # (ii): the step
        eta = min(D / np.sqrt(s["S"]), lim(L[order[:m]].mean())) if D > 0 else begin(s["len"] / m / K)
        info["steps"].append((m, eta))
        if m == n:                                                                             # end of the pass
            c = min(1.0, eta * L.mean() / o["growth"]); q = s["sq"] / n; before = P.length(q)
            P = Metric(s["sum"] / n, q, n, n, lam, ahead, o, A); L *= P.length(q) / before if before > 0 else 1.0; info["metrics"].append(P)
    # Section 5: the later passes
    T = 1
    while True:
        T += 1; Lbar = L.mean(); v = 1 / (2 * T) + np.sqrt(1 / (4 * T * T) + (L / Lbar if Lbar > 0 else 0 * L)); v = np.clip(v, o["least"], o["most"])
        eta = min(o["growth"] * (c + T - 1) / Lbar, lim(Lbar)) if Lbar > 0 else 0.0; info["steps"].append((s["t"], eta))
        if hasattr(rng, "rows"): rows = rng.rows(T, v)                                          # tests: the order is given
        else:
            count = (np.floor(u + v) - np.floor(u)).astype(int); i = np.repeat(np.arange(n), count); j = np.concatenate([np.arange(1, k + 1) for k in count])
            time = (j - (u[i] - np.floor(u[i])) + o["jitter"] * (rng.random(len(i)) - 0.5)) / v[i]; time = np.abs(1 - np.abs(1 - np.abs(time)))   # reflected into [0, 1]
            rows = i[np.argsort(time, kind="stable")]; u = u + v
        N = len(rows)
        size = round_up(max(1, n // o["chunk"][2])); add("pass", 8 * n)
        for j in range(0, N, size): yield from chunk(rows[j:j + size], eta, N, P, v)


def stream(seed):
    """The random numbers of a seed, the same as in the other methods of the study."""
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])


def engine(n, d, K, sparse=False):
    """Section 10: RampNewton for two classes and full rows when the rows are at least as many as the square of the columns, and the columns at most 100; RampSAGA everywhere else."""
    if K == 2 and not sparse and d <= 100 and d ** 2 <= n: return "quad"
    return "ramp"


def run(prob, cfg, seed, rec):
    cfg = dict(cfg or {})
    if (cfg.pop("engine", None) or engine(prob.n, prob.d, prob.K, not isinstance(prob._X, np.ndarray))) == "quad": return grit_ref_quad.run(prob, cfg, seed, rec)
    n = prob.n; X = prob._X; y = np.asarray(prob._y)
    if not isinstance(X, np.ndarray):
        if n * prob.d > 2e8: raise ValueError("grit_ref: too large to be written as a full array")
        X = X.toarray(); cfg = {**SPARSE, **(cfg or {})}
    prob.matrix += min(RULES["ahead"], n) / n; t = 0; A = np.zeros((prob.K, prob.d))
    with np.errstate(all="ignore"):
        for visits, A in steps(X, y, prob.K, prob.lam, stream(seed), cfg):
            prob.grads += visits - t; rec.updates += max(1, (visits - t) // 8) - 1; t = visits
            rec.after_update(A)
            if rec.stop or not np.isfinite(A).all(): break
    return A.copy()
