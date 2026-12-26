"""RampNewton ("quad" in the programs), the reference program: a transcription of the second part of grit_rules.md in numpy, double precision, written to be read and checked, not to be fast.
Every step carries the number of its section there. The rows are kept in the order in which they are read, so "row i" is the i-th row of this order.

  steps(X, y, K, lam, rng)       generator: after each block of visits it gives (visits so far, W), W = the point returned
  run(prob, cfg, seed, rec)      method file of the harness (a check of the compiled code, not a result)
  same random numbers as grit.py with cfg = {"engine": "quad"}: the generator of Section Q3, no setting needed
cfg (tests only): any key of RULES. COUNT: what the last run did, by kind."""
import numpy as np

RULES = {"block": 64, "grow": 1 / 4, "largest": 1 / 10, "later": 5,                             # first block; next ones: part of the rows read, of all the rows; blocks in a later pass
         "vectors": 7,                                                                          # random vectors for the leverages; up to so many columns the leverages are exact
         "pay": 10.0, "more": 4.0, "still": 0.1, "flat": 1e-12,                                 # rows that pay for the curvature: C, its growth per pass; change of curvature that is not made; model without curvature
         "kept": 0.5, "near": 0.3, "chord": 2.0, "cut": (1 - 1e-6, 0.9),                        # drift after which the factor is renewed; row equation; move of a contact point beyond which the curvature is that of the chord; largest s h (few columns, more)
         "memory": 0.75, "errors": 3.0}                                                         # test of the point returned
SPEC = {"name": "grit_ref_quad", "hypers": {}, "fixed": {}, "default": lambda prob: {}, "source": "this study (rules: grit_rules.md, second part)", "needs_dense": True, "role": "other"}
SOURCES = ("grit_ref_quad.py", "grit_rules.md")
COUNT = {}


def add(kind, k):
    COUNT[kind] = COUNT.get(kind, 0) + int(k)


class Stream:
    """Section Q3: a <- a + constant; the two halves of the 128-bit product a (a xor constant), one xor the other."""
    def __init__(self, a): self.a = a % 2 ** 64
    def next(self):
        self.a = (self.a + 0xa0761d6478bd642f) % 2 ** 64; p = self.a * (self.a ^ 0xe7037ed1a0b428db); return (p >> 64) ^ (p % 2 ** 64)


def stream(seed):
    """The random numbers of a seed: one sequence for the order of the rows, one for the signs."""
    return Stream(seed * 0x9E3779B97F4A7C15 + 1234567), Stream(seed * 0x9E3779B97F4A7C15 + 7654321)


def permutation(n, s):
    p = list(range(n))
    for i in range(0, n - 1, 2):
        R = s.next()
        for k, half in ((i, R % 2 ** 32), (i + 1, R >> 32)): j = k + (half * (n - k) >> 32); p[k], p[j] = p[j], p[k]
    return np.array(p)


def signs(d, r, s):
    E = np.empty((r, d))
    for j in range(0, d, 8):
        R = s.next()
        for k in range(min(8, d - j)):
            for v in range(1, r + 1): E[v - 1, j + k] = -1.0 if R >> (8 * k + v) & 1 else 1.0
    return E / np.sqrt(r)


def q_(z): return np.exp(-np.logaddexp(0.0, 2 * z))                # error of a row at the signed score z
def h_(z): return 2 * q_(z) * q_(-z)                                # curvature 2 q (1 - q)


def chord(z0, z):
    """Section Q5, (d): curvature with which the model that touches the loss of the row at z has the right value at z0 too."""
    f = lambda x: np.logaddexp(0.0, -2 * x) / 2; e = z0 - z; return 2 * np.maximum(0.0, f(z0) - f(z) + q_(z) * e - 1e-6 * (np.abs(z0) + np.abs(z))) / np.maximum(e * e, 1e-30)


def points(A, s, r, k, near):
    """Section Q5, (c): z with (z - A) k = s (r + q(z)), as exactly as the rules ask."""
    z = A.copy(); far = np.flatnonzero(np.abs(s * (r + q_(A)) / (k + s * h_(A))) > near); add("extra", len(far))
    if len(far):
        a, s, r, k = A[far], s[far], r[far], k[far]; lo = a + s / k * r; hi = lo + s / k; x = np.where(lo >= 0, lo, np.minimum(0.0, hi)); on = np.ones(len(far), bool)
        for _ in range(60):
            D = (s * (r + q_(x)) - (x - a) * k) / (k + s * h_(x)); x = np.where(on, np.clip(x + D, lo, hi), x); add("extra", on.sum()); on &= np.abs(D) > near
            if not on.any(): break
        z[far] = x
    return z


def steps(X, y, K, lam, rng, cfg=None, info=None):
    o = {**RULES, **(cfg or {})}; COUNT.clear(); info = {} if info is None else info; info["blocks"] = []
    if K > 2: raise NotImplementedError
    n, d = X.shape; r_ = int(o["vectors"]); few = d <= r_; order = permutation(n, rng[0]); X, t = X[order], 2.0 * np.asarray(y)[order] - 1; eye = np.eye(d)
    u = (np.arange(n) * 2654435769 % 2 ** 32 // 2 ** 9) / 2 ** 23                               # the number of each row
    w, g, S = np.zeros(d), np.zeros(d), np.zeros((d, d)); c, h, cs, M, lev, at = (np.zeros(n) for _ in range(6)); mu = 0.0; HD = HE = 0.0; e = 0.0; P = B = None

    def leverages(x):
        return (np.linalg.solve(P, x.T).T * x).sum(1) if few else ((x @ B.T) ** 2).sum(1)

    def pays(s, new, i, C):                                                                     # (e), for a row without curvature in S
        f = C * s; return np.where(u[i] < f * new, np.maximum(new, 1 / np.maximum(f, 1e-300)), 0.0)

    def test(A, first):                                                                         # Section Q7: is the point w better than 0 on the rows of the block?
        nonlocal HD, HE
        gain = np.log(2) - np.logaddexp(0.0, -2 * A); D, E = gain.sum(), (gain ** 2).sum()
        if not first: return D >= -o["errors"] * np.sqrt(E)
        HD, HE = o["memory"] * HD + D, o["memory"] ** 2 * HE + E; return HD > o["errors"] * np.sqrt(HE)

    m = 0
    while m < n:                                                                                # the first pass
        b = -(-max(int(o["block"]), d, min(int(m * o["grow"]), int(n * o["largest"] + 1e-9))) // 8) * 8
        if m + b + b // 4 >= n: b = n - m
        i = slice(m, m + b); x, ti = X[i], t[i]; A = ti * (x @ w); old, mu = mu, (m + b) * lam; s = (x * x).sum(1) / mu if m == 0 else leverages(x)
        z = at[i] = points(A, s, np.zeros(b), np.ones(b), o["near"]); h[i] = h_(z); c[i] = -q_(z) - h[i] * z; r1 = c[i] + h[i] * A
        M[i] = pays(s, h[i], i, o["pay"]); cs[i] = r1 - M[i] * A; k = M[i] > 0; add("changed", k.sum()); add("visits", b)
        g += (ti * r1) @ x + (mu - old) * w; S += (x[k].T * M[i][k]) @ x[k]; P = S + mu * eye; passed = test(A, True) if m else False
        w = w - np.linalg.solve(P, g); g[:] = 0.0; add("factors", 1); m += b
        if not few: B = np.linalg.solve(np.linalg.cholesky(P).T, signs(d, r_, rng[1]).T).T       # b_v = L^-T D^(-1/2) e_v
        info["blocks"].append((m, int(k.sum()), 1, passed)); yield m, np.array([-w, w]) if passed else np.zeros((2, d))
    T, C, last = 1, o["pay"], P
    while True:                                                                                 # the later passes, same order
        T += 1; C *= o["more"]; size = 8 * -(-(-(-n // 8)) // int(o["later"]))
        for a in range(0, n, size):
            i = slice(a, min(a + size, n)); x, ti = X[i], t[i]; A = ti * (x @ w)
            if T == 2: lev[i] = leverages(x)                                                    # with the last factorization of the first pass (P, B)
            s = np.minimum(lev[i], o["cut"][0 if few else 1] / np.maximum(h[i], 1e-300)); r = c[i] + h[i] * A; z = points(A, s, r, 1 - h[i] * s, o["near"]); new = np.where(np.abs(at[i] - z) > o["chord"], np.maximum(h_(z), chord(at[i], z)), h_(z)); at[i] = z; c[i] = -q_(z) - new * z; r1 = c[i] + new * A
            f = np.maximum(C * s, 1e-300); top = np.maximum(new, 1 / f); M1 = np.where((M[i] > 0) & (h[i] > o["flat"]), np.minimum(M[i] * new / np.maximum(h[i], 1e-300), top), pays(s, new, i, C)); M1 = np.where(np.abs(M1 - M[i]) <= o["still"] * np.maximum(M1, M[i]), M[i], M1)
            dM = M1 - M[i]; k = dM != 0; g += (ti * (r1 - cs[i] - M[i] * A)) @ x; S += (x[k].T * dM[k]) @ x[k]; e += (np.abs(dM) * s).sum(); h[i], M[i], cs[i] = new, M1, r1 - M1 * A; fresh = e > o["kept"]; add("changed", k.sum()); add("visits", len(A))
            if fresh: last = S + mu * eye; e = 0.0; add("factors", 1)
            dw = np.linalg.solve(last, g); w = w - dw; g = np.zeros(d) if fresh else g - (S @ dw + mu * dw); passed = test(A, False); add("solves", 1)
            info["blocks"].append(((T - 1) * n + i.stop, int(k.sum()), int(fresh), passed)); yield (T - 1) * n + i.stop, np.array([-w, w]) if passed else np.zeros((2, d))


def run(prob, cfg, seed, rec):
    W = np.zeros((prob.K, prob.d)); b = -(-max(int({**RULES, **(cfg or {})}["block"]), prob.d) // 8) * 8; prob.matrix += (prob.n if b + b // 4 >= prob.n else b) / prob.n      # Section Q8: the first block counts twice
    for t, W in steps(prob._X, prob._y, prob.K, prob.lam, stream(seed), cfg):
        prob.grads = t; rec.updates = max(rec.updates, t // 8 - 1); rec.after_update(W)
        if rec.stop: break
    return W
