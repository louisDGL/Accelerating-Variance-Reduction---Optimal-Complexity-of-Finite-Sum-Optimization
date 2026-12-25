"""Trial repairs on top of psa_final (R2): levall = 1: the mean direction is measured on all the rows read so far, not on the first 64; coh = 1: the energy of the mean direction is the squared mean of the scaled rows (all rows read), not their mean square along it on the first 64; coh = q > 1: that mean square, but at most q times the squared mean; mem = m: the curvature kept for a row is at least m times the one of its visit before; lfloor = q: least number of visits of row i = floor x min(q, max(1, |x_i|^2_P / mean)).
The row method, rules R2 (RULES_R2.md): rules R1 with the seven changes fit, seq, init, floor, mumode, conv, slope, and the corrections of the check of 25 December (agent laws): psa_ref.py where it used, or did not count, something outside the rules. Loops: psa_clean.c.
  1. first step from the 64 rows read in advance (psa_ref: all the rows, not read yet); while W = 0 the same rule with the rows read so far
  2. chunks do not depend on the evaluation points of the recorder (psa_ref: a chunk also ends at each of them)
  3. look = 2: after a renewal of the metric all the L_i are multiplied by one number, so that their mean is k sum_c M_c q_c / m with q_c = sum of h_i x_ic^2 added up at the visits and k = sum |x|^2_P / sum |D x|^2
     over the first 64 rows, kept in memory (1 if they are zero; look = 3: k = 1): no second look at the rows. look = 1: |x_i|^2_P computed again for every row (psa_ref; one more look at the data, to be charged). look = 0: L_i as at its visit (diverges on hard data)
  4. weight of the average at most 1 (psa_ref diverges for n = 1);  5. the row equation is solved for any step and margins (psa_ref loses 1 row in 600 for K = 2 at s ~ 5, and rows with s >= 1e4 or margins >= 100 for K > 2);
  the curvature for K > 2 has no cancellation."""
import ctypes as C, os, shutil, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); P, I, D = C.c_void_p, C.c_int64, C.c_double
def build(src):
    t = tempfile.mkdtemp(prefix="psa_")
    try:
        r = subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-shared", "-fPIC", "-o", t + "/a.so", src, "-lm"], stderr=subprocess.PIPE, text=True)
        if r.returncode: raise RuntimeError(r.stderr)
        return C.CDLL(t + "/a.so")
    finally: shutil.rmtree(t, ignore_errors=True)
LIB = build(os.path.join(HERE, "psa_r7.c")); LIB.visits.restype = None
LIB.visits.argtypes = [I, I, I, P, P, P, P, D, P, P, D] + [P] * 7 + [D, D, D, P, I, I, D, I, D, P]
DEF = {"slope": 1 / 3,     # growth of the step per pass, in units of 1 / (mean curvature of the rows)
       "kappa": 1.0,      # first pass: step = kappa x distance / sqrt(sum of the squared row gradients)
       "avg": 0.3,        # the returned point averages the last 0.3 pass
       "floor": 0.25,      # least number of visits per pass (0.5: every second pass)
       "most": 50.0,      # largest
       "ridge": 4.0,      # column scale 1 / (second moment + 4 lam)
       "prior": 200.0,    # weight, in rows, of the mean second moment in the column scales of the first pass
       "lev": 1 / 16,     # the mean direction of the rows is brought down to 1/16 of the trace
       "ms": 64,          # rows read in advance for the first scales (charged)
       "B": 8, "metric": 1, "fit": 4, "tilt": 0.0, "init": 0.5, "fd1": 0.0, "mumode": 1, "seq": 0, "conv": 1, "beta": 1.0, "acc": 1.0, "look": 2, "robust": 1, "levall": 0, "mem": 0.1, "coh": 1, "plain": 1, "pw": 1.0, "every": 4, "cut": 1.0, "grp": 0, "ord": 0, "w": 0.5, "lfloor": 0.0, "trace": 0, "md": 0, "kap": 1.0, "dc": 1.0, "mcap": 0.0, "eps": 1e-3, "amax": 1e9, "every2": 0}
SPEC = {"name": "psa_r7", "hypers": {}, "fixed": {}, "default": lambda prob: dict(DEF), "source": "rules R1 of 25 December", "needs_dense": True, "role": "candidate"}
def run(prob, cfg, seed, rec):
    o = {**DEF, **cfg}; C.c_int64.in_dll(LIB, 'ROBUST').value = int(o['robust']); C.c_int64.in_dll(LIB, 'FIT').value = int(o['fit']); C.c_double.in_dll(LIB, 'CUT').value = float(o['cut']); C.c_int64.in_dll(LIB, 'SEQ').value = int(o['seq']); C.c_int64.in_dll(LIB, 'EVERY').value = int(o['every']); C.c_int64.in_dll(LIB, 'GRP').value = int(o['grp']); C.c_double.in_dll(LIB, 'TILT').value = o['tilt']; C.c_double.in_dll(LIB, 'MEM').value = o['mem']; n, d, K, lam = prob.n, prob.d, prob.K, prob.lam; Ke = 1 if K == 2 else K; B = int(o["B"]); ptr = lambda a: a.ctypes.data
    C.c_void_p.in_dll(LIB, 'PDM').value = None
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]); X0 = np.ascontiguousarray(prob._X); y = prob._y.astype(np.int32); first = order = rng.permutation(n)
    ms = int(min(o["ms"], n)); prob.matrix += ms / n
    POW = [1.0]
    def scale(s, w2):
        """M_c = (s_c + 4 lam)^-p; pw = -1: p in {0, 1/4, 1/2, 3/4, 1} with the smallest (sum M_c s_c)(sum w2_c / M_c), w2_c = squared numbers of the state in column c (1 while the state is zero)"""
        t = 1 / (s + o['ridge'] * lam)
        if o['pw'] >= 0: return t ** o['pw']
        v = [((t ** q * s).sum() * (w2 / t ** q).sum(), -q) for q in (0, .25, .5, .75, 1.0)] if w2 is not None and w2.sum() > 0 else [(0, -1.0)]
        POW[0] = -min(v)[1]; return t ** POW[0]
    def metric(m, w2=None):
        """scales of the columns and mean direction from the first m rows read (all of them: exact)"""
        Z = X0[first[:m]]; s = (Z ** 2).mean(0); s = (m * s + o["prior"] * s.mean()) / (m + o["prior"]) if m < n else s
        M = scale(s, w2) if o["metric"] else np.ones(d); D = np.sqrt(M); X = np.ascontiguousarray(X0 * D); u = Z.mean(0) * D; nu = np.linalg.norm(u); a = 0.0
        u = u / nu if nu > 0 else u; S = X[first[:m if o["levall"] else ms]]; c = S @ u; e = (c ** 2).mean(); rest = ((S - c[:, None] * u) ** 2).sum() / len(S) + n * lam / np.mean(1 / M)
        if o["coh"] > 1: q = min(e, o["coh"] * nu ** 2); rest += e - q; e = q
        if o["coh"] == 1: e = nu ** 2; rest = (M * (Z ** 2).mean(0)).sum() - e + n * lam / np.mean(1 / M)
        if e > 0 and o["lev"] < 1: a = 1 - min(1.0, o["lev"] / (1 - o["lev"]) * rest / e)          # keep = lev (rest + keep)
        Xp = np.ascontiguousarray(X - a * (X @ u)[:, None] * u); return M, D, X, u, a, Xp, (X * Xp).sum(1)
    M, Dg, X, u, a, Xp, x2 = metric(ms); W, J, A = (np.zeros((Ke, d)) for _ in range(3)); tab = np.zeros((n, Ke)); L = np.zeros(n); vis = np.ones(n); t = np.zeros(1); sm = np.zeros(4)
    def mean2():
        """mean of |x|^2 in the present metric, from the plain column sums of the rows read and the share of the mean direction measured on the 64 rows kept"""
        r = first[:max(pos, ms)]; f = (X[first[:ms]] ** 2).sum(); return float((M * (X0[r] ** 2).mean(0)).sum() * (x2[first[:ms]].sum() / f if f > 0 else 1.0))
    old = [1.0]
    def again(L, h, m):
        """the L_i of the m rows read, after a renewal of the metric"""
        if o["plain"]: return L * (mean2() / old[0])
        if o["look"] < 2: return np.ascontiguousarray(h * x2) if o["look"] else L
        r = first[:m]; q = (hv[r][:, None] * X0[r] ** 2).sum(0)                      # a running sum in a compiled version
        f = (X[first[:ms]] ** 2).sum(); k = x2[first[:ms]].sum() / f if f > 0 and o["look"] == 2 else 1.0
        return L * (k * (M * q).sum() / L[r].sum()) if L[r].sum() > 0 else L
    dist = lambda: np.sqrt((W ** 2).sum() + a / (1 - a) * ((W @ u) ** 2).sum()); full = lambda w: np.concatenate([-w * Dg, w * Dg]) if K == 2 else w * Dg
    limit = lambda Lb: o["acc"] / np.sqrt(n * lam * Lb / (np.max(1 / M) if o['mumode'] else np.mean(1 / M)))      # the accelerated step 1 / sqrt(n mu Lb), mu: harmonic mean of the ridge over the scaled columns
    hv = np.zeros(n); sx = 0.0; x0 = x2[first[:ms]].mean()
    start = lambda x0: min(o['init'] / (x0 / Ke if K > 2 else x0 / 2), limit(x0 / Ke if K > 2 else x0 / 2)) if x0 > 0 else 0.0
    eta = start(x0); far = S2 = curv = 0.0; T, pos, N, beta, due, acc = 1, 0, n, o["beta"], 2 * ms, rng.random(n)
    while not rec.stop:
        part = max(1, n // 20); part = min(part, max(24, pos // 8)) if T == 1 else part
        cnt = int(min(np.ceil(part / B) * B, N - pos)); sm[:] = 0
        LIB.visits(n, d, Ke, ptr(X), ptr(Xp), ptr(x2), ptr(y), lam, ptr(M), ptr(u), a, ptr(W), ptr(J), ptr(tab), ptr(A), ptr(L), ptr(order), ptr(vis), eta, n / N, 1 / (o["avg"] * n), ptr(t), pos, cnt, o['fd1'] if T == 1 else 1.0, B, 1.0 if o['seq'] else max(1.0, beta), ptr(sm))
        if T == 1: q = order[pos:pos + cnt]; hv[q] = L[q] / np.maximum(x2[q], 1e-300); sx += x2[q].sum()
        pos += cnt; prob.grads += cnt; rec.updates += max(1, cnt // B) - 1
        if sm[1] > 0 and B > 1: beta = 0.5 * beta + 0.5 * sm[0] / sm[1]        # overlap of the rows of a block, measured
        if T == 1:
            if pos >= due and pos < n:                                  # scales of all the rows read so far, each time their number has doubled
                due = 2 * pos; old[0] = mean2(); h, q = L / np.maximum(x2, 1e-300), Dg; M, Dg, X, u, a, Xp, x2 = metric(pos, ((W * Dg) ** 2).sum(0)); W *= q / Dg; A *= q / Dg; J *= Dg / q; L = again(L, h, pos); far = 0.0
                if o['plain']: rd = order[:pos]; S2 = (S2 + sm[2]) * mean2() / old[0]; curv = float(L[rd].sum()); sm[2] = sm[3] = 0.0
                elif o['conv']:                                       # the sums of the step rule in the new metric, from column sums weighted by |r|^2 (added up at the visits): no second look at the rows
                    rd = order[:pos]; q2 = ((tab[rd] ** 2).sum(1)[:, None] * X0[rd] ** 2).sum(0); f = (X[first[:ms]] ** 2).sum(); S2 = float((M * q2).sum() * (x2[first[:ms]].sum() / f if f > 0 else 1.0)); curv = float(L[rd].sum()); sm[2] = sm[3] = 0.0
            S2 += sm[2]; curv += sm[3]; far = max(far, dist()); eta = min(o["kappa"] * far / np.sqrt(max(S2, 1e-300)), limit(max(curv / pos, 1e-300))) if far > 0 else start(sx / pos)
        if pos == N:
            if T == 1:
                c1 = min(eta * L.mean() / o["slope"], 1.0)
                old[0] = mean2(); h, q = L / np.maximum(x2, 1e-300), Dg; M, Dg, X, u, a, Xp, x2 = metric(n, ((A * Dg) ** 2).sum(0)); W *= q / Dg; A *= q / Dg; J *= Dg / q; L = again(L, h, n)
            T += 1; pos = 0; Lb = max(L.mean(), 1e-300); eta = min(o["slope"] * (c1 + T - 1) / Lb, limit(Lb))
            low = o["floor"] * (np.clip(x2 / x2.mean(), 1, o["lfloor"]) if o["lfloor"] else 1.0)
            if o["trace"]: j = int(np.argmax(x2)); print(f"pass {T} eta {eta:.3g} Lb {Lb:.3g} a {a:.4f} longest row {j} x2/mean {x2[j] / x2.mean():.3g} L/Lb {L[j] / Lb:.3g} r {tab[j].ravel()[0]:.3g} |W|x {np.sqrt((W @ X[j]) @ (W @ X[j])):.3g} least L share {np.sort(L)[-3:] / L.sum()}")
            vis[:] = np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / Lb), low, o["most"]); new = acc + vis; times = (np.floor(new) - np.floor(acc)).astype(int); acc = new
            idx = np.repeat(np.arange(n), times); N = len(idx)
            if not o['ord']: order = rng.permutation(idx)
            else:                                                       # row i is visited when its running count (acc_i before the pass) + vis_i t crosses an integer, t in [0, 1), moved by a uniform part w / vis_i of the interval, reflected at the ends of the pass
                a0 = new - vis; j = np.arange(N) - np.repeat(np.concatenate([[0], np.cumsum(times)[:-1]]), times); t_ = (np.floor(a0[idx]) + 1 + j - a0[idx] + o['w'] * (rng.random(N) - 0.5)) / vis[idx]
                order = idx[np.argsort(np.abs(1 - np.abs(1 - np.abs(t_))), kind='stable')]
            if o['md']:
                if T == 2 or (o['every2'] and T <= o['every2']):
                    m = n if not o['mcap'] else int(min(n, max(64, o['mcap'] * d))); r = first[:m]; h = L[r] / np.maximum(x2[r], 1e-300); Hs = (X[r] * h[:, None]).T @ X[r] / m + lam * np.diag(M); q0 = 1 - np.sqrt(1 - a); half = lambda Z: Z - q0 * np.outer(Z @ u, u)
                    l_, V_ = np.linalg.eigh(half(half(Hs).T).T); l_ = np.maximum(l_, 0) + o['eps'] * max(l_.mean(), 1e-300); V_ = half(V_.T).T
                cg = o['dc'] * l_.sum() / np.sqrt(l_).sum() / np.sqrt(l_); nw = 1 + o['kap'] / (n * eta * l_)
                aj = np.clip(np.minimum(cg, nw) if o['md'] == 1 else nw if o['md'] == 2 else cg, 1, o['amax']); PD = np.ascontiguousarray((V_ * aj) @ V_.T); C.c_void_p.in_dll(LIB, 'PDM').value = ptr(PD)
        rec.after_update(full(A))
    return full(A)
def counters(): return [C.c_int64.in_dll(LIB, k).value for k in ('NROW', 'NHARD', 'NLOST')] + [C.c_double.in_dll(LIB, 'SMAX').value]
