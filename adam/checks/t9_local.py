"""Note T9, part B, local theorem for the second-order table (every row stores residual, logits and curvature of its last visit).
Written from the statement of the note, in multiple precision (a quadratic rate leaves double precision after two passes).
  g_t = mean over the rows of [r_i + C_i (W_t x_i - z_i)] x_i^T + lam W_t + (u/(n b)) sum over the block of [r_i(W_t) - r_i - C_i (W_t x_i - z_i)] x_i^T
  m_t = beta1 m + (1 - beta1) g_t,  V_t = beta2 V + (1 - beta2) H_t (H_t: mean of the stored curvatures + lam),  W <- W - gamma V_t^-1 m_t / (1 - beta1^t)
  L1  the inequality |e(t+1)| <= (1 - gamma)|e(t)| + gamma K d(t)^2 of the theorem at every update, for beta1 = beta2 = 0 (cyclic, fresh, adversarial orders)
  L2  orders of convergence with the unit step: digits of |e| at the end of every pass, one repeated order against fresh ones
  L3  rate per update with gamma < 1 or beta1 > 0 against the largest root of z^2 - (1 + beta1 - gamma (1 - beta1)) z + beta1; beta2 > 0
Usage: python3 t9_local.py [--seeds 2]"""
import argparse, math, random, time
from mpmath import mp, mpf, matrix, exp, sqrt, lu_solve, log10
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=2); A = ap.parse_args(); mp.dps = 260; t0 = time.time()


def problem(seed, n=24, d=2, K=3):
    rng = random.Random(seed); X = [[mpf(rng.gauss(0, 1)) * mpf(math.exp(0.5 * rng.gauss(0, 1))) for _ in range(d)] for _ in range(n)]
    W0 = [[rng.gauss(0, 1.5) for _ in range(d)] for _ in range(K)]; Y = []
    for x in X:
        s = [sum(W0[k][j] * float(x[j]) for j in range(d)) for k in range(K)]; m = max(s); p = [math.exp(v - m) for v in s]; r = rng.random() * sum(p); k = 0
        while r > p[k]: r -= p[k]; k += 1
        Y.append(k)
    Q = [[1 / sqrt(mpf(2)), 1 / sqrt(mpf(6))], [-1 / sqrt(mpf(2)), 1 / sqrt(mpf(6))], [mpf(0), -2 / sqrt(mpf(6))]]           # orthonormal basis of the zero-sum vectors
    return dict(X=X, Y=Y, n=n, d=d, K=K, Q=Q, lam=mpf(1) / n, D=(K - 1) * d)


def logits(P, w, x):                                                # w in R^D, coordinates (a, j)
    v = [sum(w[a * P["d"] + j] * x[j] for j in range(P["d"])) for a in range(P["K"] - 1)]
    return [sum(P["Q"][k][a] * v[a] for a in range(P["K"] - 1)) for k in range(P["K"])]


def row(P, z, y):
    m = max(z); e = [exp(v - m) for v in z]; s = sum(e); p = [v / s for v in e]; r = [p[k] - (1 if k == y else 0) for k in range(P["K"])]; Q = P["Q"]; q = P["K"] - 1
    rq = [sum(Q[k][a] * r[k] for k in range(P["K"])) for a in range(q)]
    pq = [sum(Q[k][a] * p[k] for k in range(P["K"])) for a in range(q)]
    Cq = [[sum(p[k] * Q[k][a] * Q[k][c] for k in range(P["K"])) - pq[a] * pq[c] for c in range(q)] for a in range(q)]
    return rq, Cq


def full(P, w):
    g = matrix(P["D"], 1); H = matrix(P["D"], P["D"]); d = P["d"]
    for x, y in zip(P["X"], P["Y"]):
        r, C = row(P, logits(P, w, x), y)
        for a in range(len(r)):
            for j in range(d):
                g[a * d + j] += r[a] * x[j] / P["n"]
                for c in range(len(r)):
                    for l in range(d): H[a * d + j, c * d + l] += C[a][c] * x[j] * x[l] / P["n"]
    for i in range(P["D"]): g[i] += P["lam"] * w[i]; H[i, i] += P["lam"]
    return g, H


def solve_star(P):
    w = matrix(P["D"], 1)
    for _ in range(60):
        g, H = full(P, w); s = lu_solve(H, g); w = w - s
        if max(abs(v) for v in s) < mpf(10) ** (-240): break
    return w, full(P, w)[1]


def nrm(H, e): return sqrt((e.T * H * e)[0])


def run(P, ws, Hs, dist, passes, order, gamma, b1, b2, b=3, seed=0):
    n, d, D, q = P["n"], P["d"], P["D"], P["K"] - 1; N = n // b; rng = random.Random(1000 + seed)
    def pt():
        v = matrix([mpf(rng.gauss(0, 1)) for _ in range(D)]); return ws + v * (dist / nrm(Hs, v))
    # table read during one pass at N points at distance dist, then a start at distance dist
    pts = [pt() for _ in range(N)]; perm = list(range(n)); rng.shuffle(perm); tab = [None] * n
    for k in range(N):
        for i in perm[k * b:(k + 1) * b]: tab[i] = (pts[k],) + row(P, logits(P, pts[k], P["X"][i]), P["Y"][i])
    w = pt(); m = matrix(D, 1); V = None; out = [nrm(Hs, w - ws)]; tr = []; t = 0; first = perm[:]; per0 = perm[:]
    for ps in range(passes):
        if order == "cyclic": perm = per0[:]
        elif order == "fresh": rng.shuffle(perm)
        elif order == "reversed": perm = per0[::-1] if ps % 2 == 0 else per0[:]
        for k in range(N):
            B = set(perm[k * b:(k + 1) * b]); wt = mpf(n - k * b) / b
            g = matrix(D, 1); H = matrix(D, D); dt = nrm(Hs, w - ws); seenp = {}
            for i in range(n):
                p0, r, C = tab[i]; x = P["X"][i]; dw = w - p0
                key = id(p0)
                if key not in seenp: seenp[key] = 1; dt = max(dt, nrm(Hs, p0 - ws))
                dv = [sum(dw[a * d + j] * x[j] for j in range(d)) for a in range(q)]
                pr = [r[a] + sum(C[a][c] * dv[c] for c in range(q)) for a in range(q)]
                if i in B: rn, Cn = row(P, logits(P, w, x), P["Y"][i]); co = [pr[a] + wt * (rn[a] - pr[a]) for a in range(q)]; tab[i] = (w, rn, Cn)
                else: co = pr
                for a in range(q):
                    for j in range(d):
                        g[a * d + j] += co[a] * x[j] / n
                        for c in range(q):
                            for l in range(d): H[a * d + j, c * d + l] += C[a][c] * x[j] * x[l] / n
            for i in range(D): g[i] += P["lam"] * w[i]; H[i, i] += P["lam"]
            V = H if V is None or b2 == 0 else V * b2 + H * (1 - b2)
            t += 1; m = m * b1 + g * (1 - b1); w = w - lu_solve(V, m) * (gamma / (1 - mpf(b1) ** t))
            out.append(nrm(Hs, w - ws)); tr.append((out[-2], out[-1], dt))
    return out, tr


def rho(gam, b1):
    T = 1 + b1 - gam * (1 - b1); disc = T * T - 4 * b1
    return math.sqrt(b1) if disc < 0 else (abs(T) + math.sqrt(disc)) / 2


for sd in range(A.seeds):
    P = problem(sd); ws, Hs = solve_star(P); d, q = P["d"], P["K"] - 1; N = 8; S = mpf(0)
    for x in P["X"]:
        for (a, c) in ((0, 1), (0, 2), (1, 2)):
            v = matrix([(P["Q"][a][i] - P["Q"][c][i]) * x[j] for i in range(q) for j in range(d)]); S = max(S, sqrt((v.T * lu_solve(Hs, v))[0]))
    Kc = 3.34 * S + 1.35 * math.sqrt(N - 1) * S ** 2; d0 = min(1 / (2 * Kc), 1 / (4 * S))
    print(f"problem {sd}: n 24, D 4, N 8, S {float(S):.3f}, K = 3.34 S + 1.35 sqrt(N-1) S^2 = {float(Kc):.1f}, radius 1/(2K) = {float(d0):.2e}  [{time.time()-t0:.0f}s]")
    for order in ("cyclic", "fresh", "reversed"):
        for gam in (1.0, 0.25):
            w1 = 0.0; viol = 0
            for s in range(2):
                out, tr = run(P, ws, Hs, d0, 4, order, gam, 0.0, 0.0, seed=s)
                for a, c, dd in tr:
                    v = (c - (1 - gam) * a) / (gam * dd ** 2); w1 = max(w1, float(v)); viol += v > Kc
            print(f"  L1 {order:8s} gamma {gam:4.2f}: violations {viol}; largest measured constant {w1:.3g} ({w1/float(Kc):.3f} of K)", flush=True)
    for order in ("cyclic", "fresh", "reversed"):
        for dist in (0.3,):
            out, _ = run(P, ws, Hs, mpf(dist) / S, 6, order, 1.0, 0.0, 0.0, seed=0)
            e = [out[k * N] for k in range(len(out) // N + 1)]; L = [float(-log10(v)) for v in e]
            print(f"  L2 {order:8s} start at S d = {dist}: digits of |e| at the end of passes 0.. : " + " ".join(f"{v:.1f}" for v in L) + "   ratio of the digits: " + " ".join(f"{L[k+1]/L[k]:.2f}" for k in range(1, len(L) - 1) if L[k] > 0 and L[k + 1] < 200), flush=True)
    for (gam, b1, b2) in ((0.25, 0.0, 0.0), (0.25, 0.5, 0.0), (0.05, 0.5, 0.0), (0.25, 0.9, 0.0), (1.0, 0.5, 0.0), (0.25, 0.5, 0.5), (1.0, 0.0, 0.5)):
        ps = 10 if not (gam == 1.0 and b1 == 0) else 5
        out, _ = run(P, ws, Hs, mpf(0.3) / S, ps, "fresh", gam, b1, b2, seed=1); h = len(out) // 2
        r = float((log10(out[-1]) - log10(out[h])) / (len(out) - 1 - h)); txt = f"measured rate per update {10**r:.4f}, root {rho(gam, b1):.4f}" if not (gam == 1.0 and b1 == 0) else "digits at the end of each pass " + " ".join(f"{float(-log10(out[k*N])):.1f}" for k in range(ps + 1)) + "; digits gained per update in the last pass " + " ".join(f"{float(log10(out[k]) - log10(out[k+1])):.1f}" for k in range(len(out) - 1 - N, len(out) - 1))
        print(f"  L3 gamma {gam:4.2f} beta1 {b1:3.1f} beta2 {b2:3.1f}: {txt}", flush=True)
print(f"[{time.time()-t0:.0f}s]")
