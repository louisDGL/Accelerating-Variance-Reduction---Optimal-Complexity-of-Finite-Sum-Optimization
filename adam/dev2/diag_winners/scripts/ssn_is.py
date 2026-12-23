"""Ablation of the sampling law of SketchySAGA (diagnostic of finding 2; NOT a method of the benchmark). The loop of
sketchysaga_ssn.sketchy_saga with (i) the preconditioner P = H(W) + rho I built on ALL n rows at each refresh (once
per pass) and lambda_P on all n rows (as the variant ssn_both of sketchy_diag.py), and (ii) the reshuffled batches
replaced by b independent draws from p_i = 1/(2n) + L_i / (2 sum L), L_i = lambda_max(P^-1/2 (D_i (x) x_i x_i^T)
P^-1/2) the per-sample curvature in the metric at the refresh point, with the importance weights 1/(n p_i) in the
SAGA estimator (as nus_saga.py). Table at zero, regularizer exact, step step_scale * max{1/(2(lam n + lambda_P)),
1/(3 lambda_P)} as published. The full residuals of each refresh are charged (one pass per refresh), so the passes
are larger than those of a practical method; the updates are reported separately.
Usage: python3 work/ssn_is.py DATASET STEP_SCALE RHO SEED LAW   (LAW: is | uniform)"""
import sys
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/bench/methods")
import numpy as np, scipy.linalg as sla
import core, sketchysaga_ssn as ssn
ds, scale, rho, seed, law = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
RPP = int(sys.argv[6]) if len(sys.argv) > 6 else 1          # refreshes per pass (diagnostic)
BUDGET = float(sys.argv[7]) if len(sys.argv) > 7 else 100
prob = core.load_problem(ds); prob.b = 128
n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
rec = core.Recorder(prob, budget=BUDGET, stop_gap=1e-9)
rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
W = np.zeros((K, d)); R = np.zeros((n, K)); mean = np.zeros((K, d))
period = max(1, int(np.ceil(n / b)) // RPP); t = 0; log = []
pre = ssn.SubsampledNewton(prob, rho, rng)
allrows = np.arange(n)
X = prob._X                                            # diagnostic only: per-sample curvature in the metric
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    try:
        while not rec.stop:
            if t % period == 0:
                pre.update(W, allrows)
                lam_p = pre.smoothness(W, allrows)
                eta = scale * ssn.auto_step(lam, n, lam_p)
                if law == "is":
                    Pm = prob.probabilities(prob.full_residuals(W))          # charged: one pass
                    Hinv = sla.cho_solve(pre.chol, np.eye(K * d)).reshape(K, d, K, d)
                    G = np.empty((n, K, K))
                    for k in range(K):
                        for j in range(k, K):
                            g = np.einsum("ij,ij->i", X @ Hinv[k, :, j, :], X); G[:, k, j] = g; G[:, j, k] = g
                    Dm = np.einsum("ik,kl->ikl", Pm, np.eye(K)) - np.einsum("ik,il->ikl", Pm, Pm)
                    wD, VD = np.linalg.eigh(Dm); wD = np.clip(wD, 0, None)
                    Ds = np.einsum("ikl,il,iml->ikm", VD, np.sqrt(wD), VD)
                    L = np.linalg.eigvalsh(np.einsum("ikl,ilm,imn->ikn", Ds, G, Ds))[:, -1]
                    p = 0.5 / n + 0.5 * L / L.sum(); C = np.cumsum(p)
                    log.append((rec.passes(), lam_p, eta, float(L.max()), float(L.mean())))
                else:
                    log.append((rec.passes(), lam_p, eta, 0.0, 0.0))
                    stream_perm = rng.permutation(n) if (t // period) % RPP == 0 else stream_perm
            if not rec.room(b):
                break
            if law == "is":
                J = np.minimum(np.searchsorted(C, rng.random(b) * C[-1], side="right"), n - 1)
                U, mult = np.unique(J, return_counts=True); w = mult / (n * p[U])
            else:
                k0 = ((t % (period * RPP)) * b) % n; U = np.sort(stream_perm[k0:k0 + b]); w = np.ones(len(U))
                if len(U) == 0:
                    t += 1; continue
            cur = prob.residuals(W, U); Dl = cur - R[U]
            g = mean + lam * W + prob.backproject(Dl * w[:, None], U) / (b if law == "is" else len(U))
            mean += prob.backproject(Dl, U) / n; R[U] = cur
            W -= eta * pre.direction(g); t += 1
            rec.after_update(W)
    except Exception as e:
        print("error:", type(e).__name__, str(e)[:100])
rec.finish()
print(f"{ds} law={law} scale={scale} rho={rho} seed={seed} refreshes/pass={RPP}: {rec.status}, passes {rec.passes():.1f} (updates {rec.updates} = "
      f"{rec.updates*b/n:.1f} passes of batches), refreshes {len(log)}")
if log and law == "is":
    print("  per-sample curvature in the metric at the refreshes: max " + ", ".join(f"{l[3]:.3g}" for l in log[:5]) +
          "; mean " + ", ".join(f"{l[4]:.3g}" for l in log[:5]) + f"; lambda_P {log[0][1]:.3g}, eta {log[0][2]:.3g}")
print("  gap: " + "; ".join(f"{p[0]:.0f}p {p[2]:.2g}" for p in rec.points if round(p[0]) in (2, 4, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100) or p is rec.points[-1]))
for tg in (1e-3, 1e-6, 1e-9):
    hit = next((p for p in rec.points if p[2] <= tg), None)
    print(f"  {tg:g}: " + ("not reached" if hit is None else f"{hit[0]:.1f} passes, {hit[4]} updates = {hit[4]*b/n:.1f} passes of batches, {hit[3]:.0f} matrix passes"), end=";")
print()
