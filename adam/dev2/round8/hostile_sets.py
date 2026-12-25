#!/usr/bin/env python3
"""Hostile synthetic problems for the row method (rules R1): generators with fixed seeds, reference values, a small tuned Adam, a scan with failure flags.

Every problem is made from its name alone (the seed is a checksum of the name), so two calls give the same numbers. Sizes are small (50 to 100,000 rows) so that
one run of 100 reads takes seconds. Scalings follow the final test: "std" = columns centred and divided by their deviation plus a column of ones, "rms" = columns
divided by their root mean square, "raw" = nothing. Ridge names: main (1/n), ill (1e-2/n), or a number c (c/n), for instance 1e-6 or 10.

From the root of a private copy (lab.py and subs.py are looked for in the folder named by the variable ADAM_LAB, default: the folder of this file):
  python3 work/hostile_sets.py list                                   names, shapes, why each one is there
  python3 work/hostile_sets.py refs PROCS [NAMES|ALL|LIKELY] [LAMS] [TAG]   reference values (L-BFGS then Newton, the harness's function) into work/hostile_tab[.TAG].json
  python3 work/hostile_sets.py adam PROCS [NAMES] [LAMS] [TAG]        tuned compiled Adam, small grid (below), into work/hostile_tab[.TAG].json
  python3 work/hostile_sets.py scan METHOD PROCS [NAMES] [LAMS] [OPT ...] [--seeds 5] [--budget 100] [--save FILE]     reads next to Adam, with flags
  python3 work/hostile_sets.py lab METHOD CELLS [OPT ...] [--lam main] ...        lab.py itself, with these problems added: CELLS may be HOSTILE, LIKELY or names of this
                                                                                   file (and still SMALL, BIG, names of subs.py); --lam also takes a number c for c/n
LAMS: names separated by commas (default main,ill). NAMES: separated by commas, or a group: ALL (the first 47), NEW (19 made against the rules R2), FUZZ or FUZZa-b (450 random problems).
OPT of scan: options applied to every METHOD, or METHOD@OPTIONS for a column of its own.

Small grid of Adam (honest but smaller than the final test's 1,105 configurations): the 13 steps of cadam.STEPS (1e-4 to 3), schedules constant, exp 0.9,
cosine to 3, 10, 30, 100 passes, linear to 30, batches 8 (below 5,000 rows), 32, 128, last iterate or exponential average; two seeds (0, 1), the best mean per gap,
then five fresh seeds (10 to 14): median reads (not reached when fewer than three seeds reach the gap).

Flags of the scan (per problem and ridge, over the seeds): DIV a run ends above 10 or not finite; EXC the gap goes above 1.5 (an excursion above the starting value); STAG the median does not reach 1e-3 within the budget;
SEED the reads to 1e-3 of the slowest seed are more than 2 times those of the fastest (or some seeds reach it and others do not);
OSC after the second read the gap rises again to more than 10 times its lowest value so far; SLOW reads to 1e-3 more than 1.5 times those of tuned Adam; REF the
reference value is not certified to 1e-6 (reads to 1e-6 then mean little) or a run went below it."""
import glob, importlib, json, os, sys, time, zlib
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ADAM_LAB", HERE))       # the folder of lab.py and subs.py
import numpy as np
import subs                                                             # puts the harness (core, cadam) on the path
T = (1e-2, 1e-3, 1e-6)
GEN = {}
def gen(name, likely, note):
    """likely: 3 = a shape named for the final test, 2 = plausible there, 1 = stranger"""
    def deco(fn): GEN[name] = (fn, likely, note); return fn
    return deco
# ------------------------------------------------------------------ bricks
def std(Z):
    """scaling of the standardized tables of the final test: constant columns dropped, centred, unit deviation, a column of ones"""
    Z = Z[:, Z.max(0) > Z.min(0)]; Z = Z - Z.mean(0); return np.column_stack([Z / np.sqrt((Z ** 2).mean(0)), np.ones(len(Z))])
def rms(Z):
    r = np.sqrt((Z ** 2).mean(0)); return Z[:, r > 0] / r[r > 0]
def gauss(rng, n, d, spec=None):
    """Gaussian rows; spec: deviations along the axes of a random rotation"""
    Z = rng.standard_normal((n, d))
    return Z if spec is None else (Z * spec) @ np.linalg.qr(rng.standard_normal((d, d)))[0]
def scores(rng, Z, K):
    """random linear scores of unit size on the standardized columns of Z"""
    s = Z.std(0); Zs = (Z - Z.mean(0)) / np.where(s > 0, s, 1.0); return Zs @ rng.standard_normal((Z.shape[1], K)) / np.sqrt(Z.shape[1])
def labels(rng, S, temp=3.0, flip=0.0):
    """labels from scores S (n x K): the largest when temp is inf (separable), drawn from softmax(temp S) otherwise; flip: share drawn again uniformly"""
    n, K = S.shape
    if np.isinf(temp): y = S.argmax(1)
    else:
        P = np.exp(temp * (S - S.max(1, keepdims=True))); P /= P.sum(1, keepdims=True); y = np.minimum((P.cumsum(1) < rng.random((n, 1))).sum(1), K - 1)
    if flip: m = rng.random(n) < flip; y[m] = rng.integers(0, K, int(m.sum()))
    return y
def sized(rng, sizes, d, sep=2.0):
    """classes of given sizes: Gaussian clouds of unit spread around random centres at distance about sep; rows in a random order"""
    y = np.repeat(np.arange(len(sizes)), sizes); C = rng.standard_normal((len(sizes), d)) * sep / np.sqrt(2 * d); Z = C[y] + rng.standard_normal((len(y), d))
    p = rng.permutation(len(y)); return Z[p], y[p]
def zipf(rng, n, L, shift=1.0):
    p = 1.0 / (np.arange(L) + shift); return rng.choice(L, n, p=p / p.sum())
def text(rng, n, d, K, sharp=0.7):
    """bags of words: Zipf frequencies, class-dependent tilts, document lengths log-normal (median 60 words, a factor 3 either way)"""
    base = 1.0 / (np.arange(d) + 10.0); y = rng.integers(0, K, n); tilt = np.exp(sharp * rng.standard_normal((K, d))) * base; tilt /= tilt.sum(1, keepdims=True)
    ln = np.maximum(3, np.exp(np.log(60) + 1.1 * rng.standard_normal(n))).astype(int)
    return np.array([rng.multinomial(ln[i], tilt[y[i]]) for i in range(n)], dtype=np.float64), y
# ------------------------------------------------------------------ the problems
@gen("base_std", 3, "plain standardized table, 2,000 x 31, two classes: the control")
def _(r): Z = gauss(r, 2000, 30); return std(Z), labels(r, scores(r, Z, 2))
@gen("base_k5", 3, "plain standardized table, 2,000 x 31, five classes: the control")
def _(r): Z = gauss(r, 2000, 30); return std(Z), labels(r, scores(r, Z, 5))
@gen("n50", 3, "50 rows, 11 columns, two classes")
def _(r): Z = gauss(r, 50, 10); return std(Z), labels(r, scores(r, Z, 2))
@gen("n50_wide", 3, "50 rows, 301 columns, three classes: n < d, separable")
def _(r): Z = gauss(r, 50, 300); return std(Z), labels(r, scores(r, Z, 3), np.inf)
@gen("interp", 3, "300 rows, 1,001 columns, 20 % of the labels random: n < d")
def _(r): Z = gauss(r, 300, 1000); return std(Z), labels(r, scores(r, Z, 2), np.inf, 0.2)
@gen("rare_rows", 3, "12 classes, seven of them with one to three rows, 800 rows")
def _(r): Z, y = sized(r, [1, 1, 1, 2, 2, 3, 3, 150, 150, 160, 160, 167], 25); return std(Z), y
@gen("zipf_classes", 3, "30 classes of sizes 300 / rank^1.5: from 300 rows down to 1 (thirteen classes with at most 3 rows)")
def _(r): s = np.maximum(1, (300 / (np.arange(30) + 1) ** 1.5).astype(int)); Z, y = sized(r, s, 30, 2.5); return std(Z), y
@gen("major99", 3, "two classes, 99 % of 3,000 rows in one")
def _(r): Z, y = sized(r, [2970, 30], 20, 1.5); return std(Z), y
@gen("major99_k6", 3, "six classes, one with 99 % of 3,000 rows, five with 6 rows")
def _(r): Z, y = sized(r, [2970, 6, 6, 6, 6, 6], 20, 2.0); return std(Z), y
@gen("k100", 3, "100 classes, 3,000 rows, 41 columns")
def _(r): Z, y = sized(r, [30] * 100, 40, 3.0); return std(Z), y
@gen("k100_few", 3, "100 classes of 4 rows, 81 columns")
def _(r): Z, y = sized(r, [4] * 100, 80, 3.0); return std(Z), y
@gen("dup_rows", 3, "60 distinct rows, each 30 times, labels drawn independently (copies disagree), three classes")
def _(r): Z = gauss(r, 60, 20); i = r.permutation(np.repeat(np.arange(60), 30)); return std(Z[i]), labels(r, scores(r, Z, 3)[i], 2.0)
@gen("dup_cols", 3, "15 distinct columns, each 4 times")
def _(r): Z = gauss(r, 1500, 15); y = labels(r, scores(r, Z, 2)); return std(np.tile(Z, (1, 4))[:, r.permutation(60)]), y
@gen("collinear", 2, "40 columns that are combinations of 4, up to 1e-6")
def _(r): Z = gauss(r, 1500, 4); y = labels(r, scores(r, Z, 3)); return std(Z @ r.standard_normal((4, 40)) + 1e-6 * r.standard_normal((1500, 40))), y
@gen("units_raw", 3, "12 columns in units from 1e-6 to 1e6, no scaling")
def _(r): Z = gauss(r, 2000, 12); return np.ascontiguousarray(Z * 10.0 ** np.linspace(-6, 6, 12)[r.permutation(12)]), labels(r, scores(r, Z, 2))
@gen("units_k4", 3, "four classes, 8 columns in units from 1e-3 to 1e3 with offsets, no scaling")
def _(r): Z = gauss(r, 2000, 8) + r.standard_normal(8); return np.ascontiguousarray(Z * 10.0 ** np.linspace(-3, 3, 8)[r.permutation(8)]), labels(r, scores(r, Z, 4))
@gen("offsets_raw", 3, "20 columns with means 100 times their deviation, no scaling, no column of ones")
def _(r): Z = gauss(r, 2000, 20); return Z + 100.0 * np.sign(r.standard_normal(20)), labels(r, scores(r, Z, 2))
def fixed(tag): return np.random.default_rng(np.random.SeedSequence([zlib.crc32(tag.encode()), 2026]))      # one draw shared by several scalings
def _table():
    r = fixed("table"); n = 2000; Z = np.column_stack([40 + 12 * r.standard_normal(n), np.exp(10.5 + 0.8 * r.standard_normal(n)), 2000 + 10 * r.standard_normal(n), r.poisson(3, n), r.random(n) < 0.1, r.random(n) < 0.5,
                                    1e-3 * r.standard_normal(n), 1 + 0 * r.random(n)]).astype(np.float64)
    return np.ascontiguousarray(Z), labels(r, scores(r, Z[:, :7], 3))
@gen("table_raw", 3, "an unscaled table: ages, incomes, years, counts, flags, a column of ones; three classes")
def _(r): return _table()
@gen("table_rms", 3, "the same table, columns divided by their root mean square")
def _(r): Z, y = _table(); return rms(Z), y
@gen("table_std", 3, "the same table, standardized")
def _(r): Z, y = _table(); return std(Z), y
def _heavy(): r = fixed("heavy"); Z = r.standard_t(1.2, (2000, 20)); return Z, labels(r, np.tanh(Z) @ r.standard_normal((20, 2)) / 4, 2.0)
@gen("heavy_raw", 3, "entries with heavy tails (Student, 1.2 degrees of freedom), no scaling")
def _(r): return _heavy()
@gen("heavy_std", 3, "the same heavy tails, standardized")
def _(r): Z, y = _heavy(); return std(Z), y
@gen("row_lengths", 3, "rows of lengths from 1e-3 to 1e3 (log-uniform), no scaling")
def _(r): Z = gauss(r, 2000, 20); return Z * 10.0 ** r.uniform(-3, 3, (2000, 1)), labels(r, scores(r, Z, 2))
@gen("outliers", 2, "standardized table in which 5 rows of 2,000 are 1,000 times longer")
def _(r): Z = gauss(r, 2000, 20); y = labels(r, scores(r, Z, 2)); X = std(Z); X[:5] *= 1000.0; return X, y
@gen("bimodal", 2, "half of the rows 100 times longer than the others, no scaling")
def _(r): Z = gauss(r, 2000, 20); y = labels(r, scores(r, Z, 3)); Z[::2] *= 100.0; return Z, y
@gen("spec1", 3, "correlated columns: variances 1/j along rotated axes, 100 columns, divided by their root mean square")
def _(r): Z = gauss(r, 2000, 100, np.arange(1, 101) ** -0.5); return rms(Z), labels(r, scores(r, Z, 2))
@gen("spec2", 3, "correlated columns: variances 1/j^2 along rotated axes, 100 columns, divided by their root mean square")
def _(r): Z = gauss(r, 2000, 100, np.arange(1, 101) ** -1.0); return rms(Z), labels(r, scores(r, Z, 2))
@gen("spec2_std_k4", 3, "variances 1/j^2 along rotated axes, 60 columns, standardized, four classes")
def _(r): Z = gauss(r, 3000, 60, np.arange(1, 61) ** -1.0); return std(Z), labels(r, scores(r, Z, 4))
@gen("three_dirs", 3, "three dominant directions (30 times the rest) of zero mean; the labels depend on the rest")
def _(r):
    Z = gauss(r, 2000, 40); S = scores(r, Z, 2); V = np.linalg.qr(r.standard_normal((40, 3)))[0]
    return rms(Z + 30.0 * r.choice([-1.0, 1.0], (2000, 3)) @ V.T), labels(r, S)
@gen("anti_mean", 3, "two classes at opposite large offsets (10 times the spread): zero mean, one dominant direction that carries the labels, 10 % of labels flipped")
def _(r):
    Z = gauss(r, 2000, 30); y = r.integers(0, 2, 2000); v = r.standard_normal(30); X = Z + 10.0 * (2 * y[:, None] - 1) * v / np.linalg.norm(v)
    m = r.random(2000) < 0.1; y[m] = 1 - y[m]; return rms(X), y
@gen("clusters", 3, "blocks of nearly equal rows: 40 groups of 50 rows equal up to 1e-3, labels drawn row by row, file sorted by label then by group, four classes")
def _(r):
    C = gauss(r, 40, 30); g = np.repeat(np.arange(40), 50); y = labels(r, scores(r, C, 4)[g], 2.0); o = np.lexsort((g, y))
    return std(C[g] + 1e-3 * r.standard_normal((2000, 30)))[o], y[o]
def _onehot():
    r = fixed("onehot"); n = 3000; c = [zipf(r, n, 800), zipf(r, n, 300), zipf(r, n, 20)]; Z = gauss(r, n, 3); E = [r.standard_normal((L, 2)) for L in (800, 300, 20)]
    S = sum(e[i] for e, i in zip(E, c)) / 1.7 + scores(r, Z, 2); H = np.column_stack([np.eye(L)[i] for L, i in zip((800, 300, 20), c)] + [Z])
    return H, labels(r, S, 2.0)
@gen("onehot_std", 3, "one-hot of three symbolic columns with 800, 300 and 20 levels (frequencies 1/rank) and 3 numeric ones, standardized: 3,000 rows")
def _(r): H, y = _onehot(); return std(H), y
@gen("onehot_rms", 3, "the same one-hot table, columns divided by their root mean square")
def _(r): H, y = _onehot(); return rms(H), y
@gen("onehot_raw", 3, "the same one-hot table, no scaling (0/1 and numeric columns)")
def _(r): return _onehot()
@gen("binary_cols", 2, "200 columns of 0/1 with frequencies from 1e-3 to 0.5, divided by their root mean square")
def _(r): Z = (r.random((3000, 200)) < 10.0 ** r.uniform(-3, np.log10(0.5), 200)).astype(float); return rms(Z), labels(r, Z @ r.standard_normal((200, 2)), 1.5)
@gen("noise40", 3, "40 % of the labels random, three classes")
def _(r): Z = gauss(r, 2000, 30); return std(Z), labels(r, scores(r, Z, 3), np.inf, 0.4)
@gen("separable", 3, "separable, two classes, 1,000 x 21")
def _(r): Z = gauss(r, 1000, 20); return std(Z), labels(r, scores(r, Z, 2), np.inf)
@gen("separable_k4", 3, "separable, four classes, 1,500 x 16")
def _(r): Z = gauss(r, 1500, 15); return std(Z), labels(r, scores(r, Z, 4), np.inf)
@gen("n1e5_d4", 3, "100,000 rows, 4 columns, two classes")
def _(r): Z = gauss(r, 100000, 3); return std(Z), labels(r, scores(r, Z, 2), 1.5)
@gen("n1e5_d4_k3", 3, "100,000 rows, 4 columns, three classes")
def _(r): Z = gauss(r, 100000, 3); return std(Z), labels(r, scores(r, Z, 3), 1.5)
@gen("zero_rows", 3, "40 % of the rows are zeros only (random labels on them), no scaling, three classes")
def _(r): Z = gauss(r, 2000, 20); y = labels(r, scores(r, Z, 3)); m = r.random(2000) < 0.4; Z[m] = 0; y[m] = r.integers(0, 3, int(m.sum())); return Z, y
@gen("text_counts", 3, "bags of words, raw counts: 1,500 documents, 2,000 words, two classes")
def _(r): X, y = text(r, 1500, 2000, 2); return np.ascontiguousarray(X[:, np.any(X != 0, 0)]), y
@gen("text_n6k", 3, "bags of words, raw counts: 6,000 documents, 2,000 words, two classes (three rows per column)")
def _(r): X, y = text(r, 6000, 2000, 2); return np.ascontiguousarray(X[:, np.any(X != 0, 0)]), y
@gen("text_tfidf", 3, "bags of words, tf-idf with rows of unit length, four classes")
def _(r):
    X, y = text(r, 1500, 2000, 4); X = X[:, np.any(X != 0, 0)]; X = X * np.log(len(X) / (X != 0).sum(0)); X = X[:, np.any(X != 0, 0)]
    return np.ascontiguousarray(X / np.maximum(np.linalg.norm(X, None, 1, True), 1e-300)), y
@gen("text_binary", 3, "bags of words, presence 0/1, two classes, 20 % of labels flipped")
def _(r): X, y = text(r, 1500, 2000, 2); m = r.random(1500) < 0.2; y[m] = 1 - y[m]; X = (X > 0).astype(float); return np.ascontiguousarray(X[:, np.any(X != 0, 0)]), y
@gen("probe", 3, "linear probe: 256 nonnegative features (rectified random layer on 20 latent numbers), ten classes, no scaling")
def _(r):
    Z = gauss(r, 3000, 20); F = np.maximum(Z @ r.standard_normal((20, 256)) / np.sqrt(20) + 0.5, 0); return np.ascontiguousarray(F), labels(r, scores(r, Z, 10), 4.0)
@gen("probe_deep", 3, "linear probe: 128 features of two rectified random layers, nearly collinear, two classes, no scaling")
def _(r):
    Z = gauss(r, 3000, 10); F = np.maximum(Z @ r.standard_normal((10, 64)) / np.sqrt(10) + 0.3, 0); F = np.maximum(F @ r.standard_normal((64, 128)) / 8 + 1.0, 0)
    return np.ascontiguousarray(F[:, np.any(F != 0, 0)]), labels(r, scores(r, Z, 2), 4.0)
HOSTILE = list(GEN); LIKELY = [k for k in GEN if GEN[k][1] == 3]
# ------------------------------------------------------------------ second group (NEW): made against the rules R2 (own step shorter than the elapsed step, faster growth, rows visited every fourth pass)
def _base(r, n=2000, d=20): Z = gauss(r, n, d); return std(Z), labels(r, scores(r, Z, 2))
@gen("huge_row", 1, "standardized table, one row of 2,000 is 10,000 times longer, its label is wrong")
def _(r):
    Z = gauss(r, 2000, 20); S = scores(r, Z, 2); y = labels(r, S); X = std(Z); X[7] *= 1e4; y[7] = 1 - S[7].argmax(); return X, y
@gen("huge_pair", 1, "standardized table, one row 1,000 times longer present ten times, five copies with each label")
def _(r): X, y = _base(r); X[:10] = 1e3 * X[0]; y[:10] = np.arange(10) % 2; return X, y
@gen("long1pc", 2, "1 % of the rows are 30 times longer, along directions of their own; no scaling")
def _(r):
    Z = gauss(r, 3000, 30); y = labels(r, scores(r, Z, 3)); m = r.permutation(3000)[:30]; Z[m] = 30 * np.column_stack([0.1 * Z[m][:, :20], Z[m][:, 20:]]); return Z, y
def _newton(X, y, lam, it=60):
    w = np.zeros(X.shape[1]); s = 2.0 * y - 1                                             # two classes, margins x . w
    f = lambda w: np.logaddexp(0, -s * (X @ w)).mean() + lam / 2 * w @ w
    for _ in range(it):
        q = 1 / (1 + np.exp(np.clip(s * (X @ w), -500, 500))); g = -(X.T @ (s * q)) / len(y) + lam * w; st = np.linalg.solve((X.T * (q * (1 - q))) @ X / len(y) + lam * np.eye(len(w)), g); a = 1.0
        while f(w - a * st) > f(w) and a > 1e-8: a /= 2
        w = w - a * st
    return w
def _late(r, length, pairs):
    """long rows orthogonal to the solution of the other rows, along the direction that a first gradient step takes and the solution leaves: their curvature is nearly zero early and full at the solution"""
    Z = gauss(r, 2000, 40, np.arange(1, 41) ** -1.0); y = labels(r, scores(r, Z @ np.linalg.qr(r.standard_normal((40, 40)))[0], 2)); X = rms(Z); w = _newton(X, y, 1 / 2000)
    g = X.T @ (2.0 * y - 1); v = g - (g @ w) / (w @ w) * w; v *= np.sqrt(40) / np.linalg.norm(v); k = 2 * pairs
    X[:k] = length * (v + 0.1 * np.repeat(X[:pairs] - np.outer(X[:pairs] @ w, w) / (w @ w), 2, 0)); y[:k] = np.arange(k) % 2; return X, y
@gen("late_curv10", 2, "20 rows 10 times longer, nearly flat at the start, with their full curvature at the solution (both labels)")
def _(r): return _late(r, 10.0, 10)
@gen("late_curv300", 1, "the same with rows 300 times longer")
def _(r): return _late(r, 300.0, 10)
@gen("late_one", 1, "the same with one pair of rows 1,000 times longer")
def _(r): return _late(r, 1000.0, 1)
@gen("sep_lengths", 2, "separable, rows of lengths 1e-2 to 1e2")
def _(r): Z = gauss(r, 1500, 20); return Z * 10.0 ** r.uniform(-2, 2, (1500, 1)), labels(r, scores(r, Z, 2), np.inf)
@gen("sep_spec", 3, "separable, correlated columns (variances 1/j^2), three classes, standardized")
def _(r): Z = gauss(r, 1500, 40, np.arange(1, 41) ** -1.0); return std(Z), labels(r, scores(r, Z, 3), np.inf)
@gen("sep_but2", 2, "separable but for two rows with a wrong label")
def _(r): Z = gauss(r, 1000, 10); y = labels(r, scores(r, Z, 2), np.inf); y[:2] = 1 - y[:2]; return std(Z), y
@gen("dup10", 2, "ten distinct rows, 200 copies of each, copies agree")
def _(r): Z = gauss(r, 10, 20); i = r.permutation(np.repeat(np.arange(10), 200)); return std(Z[i]), (np.arange(10) % 3)[i]
@gen("dup10_mix", 2, "ten distinct rows, 200 copies of each, 10 % of the copies disagree")
def _(r): Z = gauss(r, 10, 6); i = r.permutation(np.repeat(np.arange(10), 200)); y = (np.arange(10) % 2)[i]; m = r.random(2000) < 0.1; y[m] = 1 - y[m]; return std(Z[i]), y
@gen("dup_long", 2, "one row 30 times longer present 100 times among 2,000, 30 % of its labels wrong")
def _(r): X, y = _base(r); X[:100] = 30 * X[0]; y[:100] = np.arange(100) % 10 < 3; p = r.permutation(2000); return X[p], y[p]
@gen("n2", 1, "two rows, three columns")
def _(r): return gauss(r, 2, 3), np.array([0, 1])
@gen("n5_k5", 1, "five rows, five classes, eight columns")
def _(r): return gauss(r, 5, 8), np.arange(5)
@gen("n12", 2, "twelve rows, five columns, two classes, labels at random")
def _(r): return std(gauss(r, 12, 4)), np.arange(12) % 2
@gen("n30_k3", 3, "thirty rows, six columns, three classes, standardized")
def _(r): Z = gauss(r, 30, 5); return std(Z), labels(r, scores(r, Z, 3), 2.0)
@gen("n40_wide", 3, "forty rows, 2,001 columns, two classes")
def _(r): Z = gauss(r, 40, 2000); return std(Z), np.arange(40) % 2
@gen("one_each", 2, "forty classes of one row, 61 columns")
def _(r): return std(gauss(r, 40, 60)), np.arange(40)
@gen("singles50", 2, "two classes of 475 rows and fifty classes of one row, 31 columns")
def _(r): Z, y = sized(r, [475, 475] + [1] * 50, 30, 3.0); return std(Z), y
NEW = [k for k in GEN if k not in HOSTILE]
def _long(size):
    r = fixed("long"); Z = gauss(r, 2000, 20); S = scores(r, Z, 2); y = labels(r, S); X = std(Z); X[7] *= size; y[7] = 1 - S[7].argmax(); return X, y
LONG = [f"long1e{k}" for k in range(1, 6)]
for _k in LONG: GEN[_k] = (lambda r, size=float(_k[4:]): _long(size), 1, "standardized table, one row with a wrong label is that many times longer")
def _fuzz(r):
    """one random problem: size, classes, spectrum, tails of the rows, copies, long rows, noise of the labels and scaling are drawn"""
    n = int(np.exp(r.uniform(np.log(20), np.log(1500)))); d = int(np.exp(r.uniform(np.log(2), np.log(150)))); K = int(r.choice([2, 2, 2, 3, 4, 8, 20])); K = min(K, max(2, n // 4))
    Z = gauss(r, n, d, np.arange(1, d + 1) ** -r.choice([0.0, 0.0, 0.5, 1.0, 1.5]))
    if r.random() < 0.2: Z = np.maximum(Z + r.uniform(-1, 1), 0)
    if r.random() < 0.2: Z = Z + r.choice([1.0, 5.0, 30.0]) * r.standard_normal(d)
    if not np.any(Z): Z = gauss(r, n, d)
    y = labels(r, scores(r, Z, K) + r.choice([0.0, 1.0]) * r.standard_normal(K), r.choice([0.5, 2.0, 5.0, np.inf]), r.choice([0.0, 0.0, 0.1, 0.4]))
    if r.random() < 0.25: i = r.integers(0, max(2, int(n * r.choice([0.02, 0.1, 0.5]))), n); Z = Z[i]; y = y[i] if r.random() < 0.5 else y
    s = r.choice(["std", "rms", "raw"]); X = std(Z) if s == "std" else rms(Z) if s == "rms" else Z
    t = r.random()
    if t < 0.2: X = X * np.exp(r.choice([0.5, 1.0, 2.0]) * r.standard_normal((n, 1)))
    elif t < 0.45: m = r.permutation(n)[:int(r.choice([1, 2, max(1, n // 100), max(1, n // 10)]))]; X[m] = X[m] * r.choice([5.0, 30.0, 300.0])
    if len(np.unique(y)) < 2: y = np.arange(n) % 2
    return X, y
FUZZ = [f"fz{i:03d}" for i in range(450)]
for _k in FUZZ: GEN[_k] = (_fuzz, 1, "random problem")
# ------------------------------------------------------------------ loading, reference values
_DATA, _TAB = {}, {}
def data(name):
    if name not in _DATA:
        X, y = GEN[name][0](np.random.default_rng(np.random.SeedSequence([zlib.crc32(name.encode()), 2026])))
        X = np.asarray(X, dtype=np.float64); _DATA[name] = (np.ascontiguousarray(X[:, np.any(X != 0, 0)]), np.unique(np.asarray(y), return_inverse=True)[1])   # empty columns removed, labels without holes
    return _DATA[name]
def lam_of(lam, n): return {"main": 1.0, "ill": 1e-2}.get(lam, None) / n if lam in ("main", "ill") else float(lam) / n
def table(refresh=False):
    """every stored figure: {name__lam: {"fref", "cert", "grad_norm", "adam": {...}}}, merged from work/hostile_tab*.json"""
    if refresh or not _TAB:
        _TAB.clear()
        for f in sorted(glob.glob(os.path.join(HERE, "hostile_tab*.json"))):
            for k, v in json.load(open(f)).items(): _TAB.setdefault(k, {}).update(v)
    return _TAB
def load(name, lam="main", need_ref=True):
    import core
    X, y = data(name); p = core.Problem(name, X, y, lam_of(lam, len(y)), track="scaled", lam_name=lam); p.b = min(128, p.n)
    r = table().get(f"{name}__{lam}")
    if r and "fref" in r: p.set_reference(r["fref"], r["cert"])
    elif need_ref: raise FileNotFoundError(f"no reference value for {name} at lam {lam}: python3 work/hostile_sets.py refs 8 {name} {lam}")
    return p
def _ref(t):
    import core
    name, lam = t; p = load(name, lam, need_ref=False); t0 = time.time(); r = core.reference(p, max_seconds=150, log=lambda *a: None)
    return name, lam, {"fref": float(r["fref"]), "cert": float(r["cert"]), "grad_norm": float(r["grad_norm"]), "f0": p.f0, "n": p.n, "d": p.d, "K": p.K, "ref_seconds": time.time() - t0}
def save(new, tag=""):
    f = os.path.join(HERE, f"hostile_tab{'.' + tag if tag else ''}.json"); old = json.load(open(f)) if os.path.exists(f) else {}
    for k, v in new.items(): old.setdefault(k, {}).update(v)
    json.dump(old, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
def refs(procs, names, lams, tag=""):
    import multiprocessing as mp
    todo = [(c, l) for c in names for l in lams if "fref" not in table().get(f"{c}__{l}", {})]
    with mp.get_context("fork").Pool(procs) as pool:
        for name, lam, r in pool.imap_unordered(_ref, todo, chunksize=1):
            save({f"{name}__{lam}": r}, tag); ok = 100 * r["cert"] <= 1e-6 * (r["f0"] - r["fref"])
            print(f"{name:14s} {lam:5s} n {r['n']:6d} d {r['d']:5d} K {r['K']:3d} f0 {r['f0']:.4g} fref {r['fref']:.6g} cert/scale {r['cert'] / (r['f0'] - r['fref']):.1e} {'' if ok else 'NOT CERTIFIED to 1e-6'} {r['ref_seconds']:.0f} s", flush=True)
# ------------------------------------------------------------------ tuned Adam, small grid
SCHED = (("const", 0), ("exp", 0.9), ("cos", 3), ("cos", 10), ("cos", 30), ("cos", 100), ("lin", 30))
_P = {}
def _adam_run(a):
    import cadam
    cfg, s = a; r = cadam.run(_P["p"], cfg, s, 100, T)
    return [next((q[0] for q in r if min(q[2], q[3] if cfg["avg"] != "none" and np.isfinite(q[3]) else np.inf) <= t), np.inf) for t in T]
def adam_tune(procs, names, lams, tag):
    import multiprocessing as mp, cadam
    for c in names:
        for l in lams:
            if "adam" in table().get(f"{c}__{l}", {}): continue
            p = _P["p"] = load(c, l); t0 = time.time(); bs = sorted({min(x, p.n) for x in ((8,) if p.n < 5000 else ()) + (32, 128)})
            C = [dict(lr=lr, sched=k, a=a, b=b, avg="ema1") for b in bs for k, a in SCHED for lr in cadam.STEPS]
            R = cadam.grid(p, C, seeds=(0, 1), budget=100, workers=procs, targets=T, keep=12, dtype="float64"); out = {"configs": len(C)}
            for j, t in enumerate(T):
                top = cadam.best(C, R, j, keep=1)
                if not top: out[f"{t:g}"] = None; continue
                cf = {**cadam.DEFAULT, **C[top[0][1]], "avg": "ema1" if top[0][2] == "avg" else "none"}
                with mp.get_context("fork").Pool(min(procs, 5)) as pool: rep = np.array(pool.map(_adam_run, [(cf, s) for s in range(10, 15)], chunksize=1))[:, j]
                out[f"{t:g}"] = {"reads": float(np.median(rep)), "hit": int(np.isfinite(rep).sum()), "all": [float(x) for x in rep], "cfg": {k: cf[k] for k in ("lr", "sched", "a", "b", "avg")}}
            out["seconds"] = time.time() - t0; save({f"{c}__{l}": {"adam": out}}, tag)
            sh = lambda x: "-" if not x else f"{x['reads']:.3g} ({x['hit']}/5) {x['cfg']['sched']}{x['cfg']['a']} lr{x['cfg']['lr']:.2g} b{x['cfg']['b']} {x['cfg']['avg']}"
            print(f"{c:14s} {l:5s} n {p.n} d {p.d} K {p.K} | " + " | ".join(f"{t:g}: {sh(out[f'{t:g}'])}" for t in T) + f" | {out['seconds']:.0f} s", flush=True)
def adam_reads(name, lam):
    a = table().get(f"{name}__{lam}", {}).get("adam")
    if not a: return [np.nan] * 3
    return [a[f"{t:g}"]["reads"] if a.get(f"{t:g}") else np.inf for t in T]
# ------------------------------------------------------------------ scan with flags
def soft():
    """with GOON=1 in the environment a gap above 10 never ends a run (the harness ends it after two passes); it is recorded all the same"""
    import core, lab
    if os.environ.get("GOON") and not getattr(core, "_goon", False):
        rec0 = lab._rec0; core._goon = True
        core.Recorder._record = lambda self, W: (lambda g: 9.99 if np.isfinite(g) and g > 10 else g)(rec0(self, W))
def _one(t):
    import core, lab
    soft(); m, o, s, budget = t; prob, mod = _P["p"], _P["mods"][m]; cfg = dict(mod.SPEC["default"](prob)); cfg.update(lab.parse(o)); rec = core.Recorder(prob, budget=budget, stop_gap=1e-6); err = ""
    try:
        with np.errstate(all="ignore"): W = mod.run(prob, cfg, s, rec)
    except Exception as e: err = f"{type(e).__name__}: {e}"[:90]
    rec.finish(); P = np.array([(p[0] + p[3], p[2]) for p in rec.points]); g = P[:, 1]; fin = np.isfinite(g).all() and not err
    first = [next((float(q[0]) for q in P if q[1] <= t), np.inf) for t in T]
    low = np.minimum.accumulate(np.where(np.isfinite(g), g, np.inf)); late = P[:, 0] >= 2
    rise = float(np.max(np.where(late[1:], g[1:] / np.maximum(low[:-1], 1e-300), 0), initial=0)) if fin and len(g) > 1 else np.inf
    return first, err, bool(fin), float(np.nanmax(g)) if len(g) else np.inf, rise, float(g[-1]), float(np.nanmin(g)), float(P[-1, 0]), [float(np.max(np.where(P[:, 0] >= q, g, 0), initial=0)) for q in (2, 5)]
def scan(methods, procs, names, lams, opts, seeds=5, budget=100.0, out=""):
    import multiprocessing as mp, lab
    sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench", "methods")); _P["mods"] = {m: importlib.import_module(m) for m in methods}
    cols = [(m, o) for m in methods for o in opts if "@" not in o] + [tuple(o.split("@")) for o in opts if "@" in o]; res = {}; _P["mods"].update({m: importlib.import_module(m) for m, _ in cols})
    for i, c in enumerate(cols): print(f"[{i}] {c[0]}: {c[1]}")
    print(f"{'problem':14s} {'lam':5s} {'n':>6s} {'d':>5s} {'K':>3s}  tuned Adam        | " + " | ".join(f"[{i}] 1e-2  1e-3  1e-6 hit  /Adam flags" for i in range(len(cols))), flush=True)
    for c in names:
        for l in lams:
            p = _P["p"] = load(c, l); jobs = [(m, o, s, budget) for m, o in cols for s in range(seeds)]
            with mp.get_context("fork").Pool(min(procs, len(jobs))) as pool: R = pool.map(_one, jobs, chunksize=1)
            ad = adam_reads(c, l); line = []; cert = 100 * p.cert <= 1e-6 * (p.f0 - p.fref)
            for i in range(len(cols)):
                x = R[i * seeds:(i + 1) * seeds]; rd = np.array([y[0] for y in x]); med = np.median(rd, 0); fl = []
                if any((not y[2]) or y[3] > 10 or y[1] for y in x): fl.append("DIV")
                elif any(y[3] > 1.5 for y in x): fl.append("EXC")
                if not np.isfinite(med[1]): fl.append("STAG")
                if (np.isfinite(rd[:, 1]).any() and not np.isfinite(rd[:, 1]).all()) or (np.isfinite(rd[:, 1]).all() and rd[:, 1].max() > 2 * rd[:, 1].min()): fl.append("SEED")
                if any(y[4] > 10 for y in x if y[2]): fl.append("OSC")
                ratio = med[1] / ad[1] if np.isfinite(ad[1]) and ad[1] > 0 else (0.0 if np.isfinite(med[1]) else np.nan)
                if np.isfinite(ad[1]) and not med[1] <= 1.5 * ad[1]: fl.append("SLOW")
                if not cert or any(y[6] < -1e-7 for y in x): fl.append("REF")
                e = next((y[1] for y in x if y[1]), "")
                line.append(" ".join(f"{v:5.3g}" for v in med) + f" {int(np.isfinite(rd[:, 2]).sum())}/{seeds} {ratio:5.2f} {','.join(fl) or '-'}" + (f" !{e}" if e else ""))
                res[f"{c}__{l}__{cols[i][0]}:{cols[i][1]}"] = {"reads": rd.tolist(), "median": med.tolist(), "adam": [float(v) for v in ad], "flags": fl, "highest": max(y[3] for y in x), "rise": max(y[4] for y in x), "last": [y[5] for y in x], "highs": [y[3] for y in x], "rises": [y[4] for y in x], "late": [y[8] for y in x],
                                                           "lowest": min(y[6] for y in x), "err": e, "n": p.n, "d": p.d, "K": p.K}
            print(f"{c:14s} {l:5s} {p.n:6d} {p.d:5d} {p.K:3d} " + " ".join(f"{v:5.3g}" for v in ad) + " | " + " | ".join(line), flush=True)
            if out: json.dump(res, open(out, "w"))
    for i in range(len(cols)):
        k = [v for q, v in res.items() if q.endswith(f"__{cols[i][0]}:{cols[i][1]}")]; lim = lambda v: np.where(np.isfinite(v), v, 200.0)
        A, M = lim(np.array([v["adam"] for v in k], float)), lim(np.array([v["median"] for v in k], float)); ok = ~np.isnan(np.array([v["adam"][1] for v in k], float))
        print(f"[{i}] {len(k)} cells; reads / tuned Adam (geometric mean, not reached = 200): " + " ".join(f"{v:.2f}" for v in np.exp(np.mean(np.log(M[ok] / A[ok]), 0))) + "; flags: " +
              ", ".join(f"{f} {sum(f in v['flags'] for v in k)}" for f in ("DIV", "EXC", "STAG", "SEED", "OSC", "SLOW", "REF")) + f"   {cols[i][0]}: {cols[i][1]}", flush=True)
# ------------------------------------------------------------------ lab.py with these problems
def lab_main(argv):
    import subs, lab
    old_load, old_adam = subs.load, lab.adam
    subs.load = lambda c, lam="main", need_ref=True: load(c, lam, need_ref) if c in GEN else old_load(c, lam, need_ref)
    lab.adam = lambda c, lam: adam_reads(c, lam) if c in GEN else old_adam(c, lam)
    subs.HOSTILE, subs.LIKELY, subs.NEW = HOSTILE, LIKELY, NEW; sys.argv = ["lab.py"] + argv; lab.main()
def _names(a): return {"ALL": HOSTILE, "HOSTILE": HOSTILE, "LIKELY": LIKELY, "NEW": NEW, "LONG": LONG, "FUZZ": FUZZ}.get(a) or (FUZZ[int(a[4:].split("-")[0]):int(a.split("-")[1])] if a.startswith("FUZZ") else a.split(","))
if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else "list"), sys.argv[2:]
    if cmd == "list":
        for k, (f, lk, note) in GEN.items(): X, y = data(k); print(f"{k:14s} {X.shape[0]:6d} x {X.shape[1]:5d}  K {y.max() + 1:3d}  smallest class {np.bincount(y).min():5d}  likely {lk}  {note}")
    elif cmd == "refs": refs(int(a[0]), _names(a[1] if len(a) > 1 else "ALL"), (a[2] if len(a) > 2 else "main,ill").split(","), a[3] if len(a) > 3 else "")
    elif cmd == "adam": adam_tune(int(a[0]), _names(a[1] if len(a) > 1 else "ALL"), (a[2] if len(a) > 2 else "main,ill").split(","), a[3] if len(a) > 3 else "")
    elif cmd == "scan":
        kw = {}
        for key, cast in (("--seeds", int), ("--budget", float), ("--save", str)):
            if key in a: i = a.index(key); kw[{"--seeds": "seeds", "--budget": "budget", "--save": "out"}[key]] = cast(a[i + 1]); del a[i:i + 2]
        scan(a[0].split(","), int(a[1]), _names(a[2] if len(a) > 2 else "ALL"), (a[3] if len(a) > 3 else "main,ill").split(","), a[4:] or ["-"], **kw)
    elif cmd == "lab": lab_main(a)
    else: print(__doc__)
