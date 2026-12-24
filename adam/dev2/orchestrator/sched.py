"""Exact second-moment recursion of the visit-weighted table in the whitened quadratic model with many directions (sketch, 24 Dec 2026).
One pass = N blocks. In the metric of the curvature, row i has curvature M_i, mean I, and r = D/n measures the noise:
  g_k = (1/N) sum_{j<k} w_j + (1-k/N) w_k   (mean part)   +   (1/N) sum_{j<k} d_j + (1-k/N) d_k   (noise, sum of d over the pass = 0)
  w_{k+1} = w_k - (c_k/N) m_k,  m = momentum of g (beta, bias corrected, restarted at each pass; beta = 0: no momentum)
  Var d_k = N r E|w_k - (point of the previous visit)|^2.
State per pass: E = E|w_N|^2, M = mean_s E|w_s|^2, X = mean_s E w_N w_s  -> a 3 x 3 linear map, whose spectral radius is the factor of the gap per pass.
Then the in-pass schedule c(t) is optimized. Usage: python3 sched.py"""
import sys, time
import numpy as np
from scipy.optimize import minimize


def maps(c, beta=0.0):
    N = len(c)
    # rows of the lower-triangular operator g = L (w + d)
    L = np.tril(np.full((N, N), 1.0 / N), -1) + np.diag(1 - np.arange(N) / N)
    # state w_k as affine function: phi_k (start = 1) and R[k, :] (response to d)
    phi = np.ones(N + 1); R = np.zeros((N + 1, N)); mp = 0.0; mR = np.zeros(N); a = 0.0
    sp = 0.0; sR = np.zeros(N)                                      # running sums of w over the visited blocks
    for k in range(N):
        gp = sp / N + (1 - k / N) * phi[k]
        gR = sR / N + (1 - k / N) * R[k] + L[k]
        a = beta * a + (1 - beta)
        mp = beta * mp + (1 - beta) * gp; mR = beta * mR + (1 - beta) * gR
        phi[k + 1] = phi[k] - c[k] / N * mp / a
        R[k + 1] = R[k] - c[k] / N * mR / a
        sp += phi[k]; sR = sR + R[k]
    return phi, R


def factor(c, r, beta=0.0, full=False):
    phi, R = maps(c, beta); N = len(c)
    if not np.isfinite(phi).all() or np.abs(phi).max() > 1e6 or np.abs(R).max() > 1e6:
        return (1e6, None) if full else 1e6
    Rc = R - R.mean(1, keepdims=True)
    A2 = N * r * Rc[:N] ** 2                                       # P_jj = phi_j^2 E + A2 V,  V = P + M - 2 phi X
    S = np.linalg.solve(np.eye(N) - A2, np.eye(N))
    ph = phi[:N]
    # V as a function of (E, M, X)
    P = np.stack([S @ (ph ** 2), S @ (A2 @ np.ones(N)), S @ (A2 @ (-2 * ph))], 1)
    V = P + np.stack([np.zeros(N), np.ones(N), -2 * ph], 1)
    T = np.zeros((3, 3))
    T[0] = N * r * (Rc[N] ** 2) @ V; T[0, 0] += phi[N] ** 2
    T[1] = P.mean(0)
    T[2] = N * r * (Rc[N] * Rc[:N].mean(0)) @ V; T[2, 0] += phi[N] * ph.mean()
    if P.min() < -1e3:
        return (1e6, None) if full else 1e6
    rho = np.abs(np.linalg.eigvals(T)).max()
    return (rho, (phi[N], (ph ** 2).mean(), N * (Rc[N] ** 2).sum(), N * (Rc[:N] ** 2).sum(1).mean())) if full else rho


if __name__ == "__main__":
    t0 = time.time()
    cs = [0.5, 1.0, 1.7, 3.0, 6.0, 12.0, 24.0, 48.0]
    print("constant step: log of the gap factor per pass from the 3 x 3 map (compare with ratelaw.log)")
    for N in (512, 128, 32):
        for f in (512, 128, 32, 8, 4):
            print(f"  N {N:4d} n/D {f:4d} ", " ".join(f"{np.log(factor(np.full(N, c), 1 / f)):7.2f}" for c in cs), flush=True)
    print("constants at N = 512 (q, C = mean square of the path, Lambda_1, Lambda), and the law sqrt(r C Lambda_1)")
    for c in (0.5, 1.0, 1.5, 1.708, 2.0, 2.5, 3.0):
        _, k = factor(np.full(512, c), 1e-9, full=True)
        print(f"  c {c:5.3f}  q {k[0]:7.4f}  C {k[1]:6.4f}  L1 {k[2]:6.4f}  L {k[3]:6.4f}   sqrt(C L1) {np.sqrt(k[1] * k[2]):6.4f}", flush=True)
    print(f"[{time.time() - t0:.0f}s]")
    for beta, N in ((0.0, 128), (0.9, 128), (0.9, 48), (0.9, 400)):
        for f in (512, 128, 32, 8, 4):
            r = 1 / f
            t = (np.arange(N) + 0.5) / N
            best = min(((factor(np.full(N, c), r, beta), c) for c in np.geomspace(0.4, 40, 40)))
            out = [f"const {np.log(best[0]):6.2f} (c {best[1]:5.2f})"]
            # families with a fixed shape and one step size
            fams = {"(1-t)": 1 - t, "(1-t)^.5": (1 - t) ** .5, "1/(1-t)": 1 / (1 - t), "(1-t)^-.5": (1 - t) ** -.5, "1/(t+.1)": 1 / (t + .1), "1/(t+.03)": 1 / (t + .03),
                    "U": 1 / (t + .1) + 1 / (1.1 - t), "e^-3t": np.exp(-3 * t)}
            for nm, s in fams.items():
                b = min(((factor(s * c, r, beta), c) for c in np.geomspace(0.05, 40, 45)))
                out.append(f"{nm} {np.log(b[0]):6.2f} ({b[1]:.2f})")
            # free schedule: 9 knots, log scale, interpolated
            kn = np.linspace(0, 1, 9)
            fun = lambda x: np.log(factor(np.exp(np.interp(t, kn, x)), r, beta))
            x = np.log(np.full(9, best[1])); val = fun(x)
            for rep in range(3):
                o = minimize(fun, x, method="Powell", options={"maxiter": 6, "xtol": 1e-3, "ftol": 1e-4})
                if o.fun > val - 1e-3:
                    break
                x, val = o.x, o.fun
            out.append(f"FREE {val:6.2f}  knots " + " ".join(f"{v:.2f}" for v in np.exp(x)))
            print(f"beta {beta} N {N:4d} n/D {f:4d} | " + " | ".join(out) + f"  [{time.time() - t0:.0f}s]", flush=True)
