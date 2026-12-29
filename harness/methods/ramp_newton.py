"""ramp_newton: RampNewton (the second form of Ramp, grit_rules.md Sections Q0-Q9) in numpy: one quadratic model per row, one linear system per block, no step size. Two classes only.
A transcription of adam/recognized/grit_ref_quad.py (itself written from the rules) for the harness: the same random numbers (Section Q3), the same blocks, the point returned after every block.
Counting as the study counts it (Section Q8): one read per row visit (the score A = t w.x, paid by prob.rows), and the rows of the first block once more (prob.charge). The leverages (products with
seven vectors made from the factor), the products x x' that enter the matrix and the factorizations are arithmetic in the study's count, so the rows are taken out of sight of the meter (np.asarray)
right after prob.rows has paid for their one evaluation. The column `strict` of the stored Ramp also counts the rows that enter the matrix; here it equals `reads`. The column `multiplications`
counts the scores only (2 d per visit), not the leverages, the products x x' nor the factorizations: it understates the arithmetic of RampNewton (grit.work gives the study's model of it).
Measurements as for the stored Ramp: the compiled program (gritq2.c, CHECK and due() in grit.h) hands its point to the recorder after a block only when its visits (the first block's extra
read left out) have reached the next checkpoint of the grid of the final test; this file calls rec at the same blocks, so that the same iterates are measured. The iterates do not depend on it."""
import numpy as np

KNOBS = {}                                     # nothing to set: every constant is that of the rules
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


def run(prob, knobs, seed, rec):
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
