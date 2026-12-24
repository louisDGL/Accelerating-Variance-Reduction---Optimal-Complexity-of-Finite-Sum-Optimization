"""Engine of bp_tron (lineage base_published, role published): the trust region Newton method of LIBLINEAR (TRON),
Lin, Weng, Keerthi, "Trust region Newton method for large-scale logistic regression", JMLR 9 (2008) 627-650.

Sources read. Rendered pages of the JMLR PDF: p. 631 (Algorithm 1, ratio (8), acceptance (9) with eta_0, intervals
(10) for the radius), p. 632 (Algorithm 2: conjugate gradients with the stop (12) ||r^i|| <= xi_k ||grad f(w^k)|| and
the boundary step (13)), p. 635 (Delta_0 = ||grad f(w^0)||, eta_0 = 1e-4, eta_1 = 0.25, eta_2 = 0.75, sigma_1 = 0.25,
sigma_2 = 0.5, sigma_3 = 4.0, xi_k = 0.1, "the same rules as given by Lin and More (1999)" for choosing Delta_{k+1}
inside (10)). The paper leaves the choice inside (10) to Lin and More (1999), not opened here; the rules used below
are those of the authors' code, LIBLINEAR 1.94, tron.cpp (TRON::tron and TRON::trcg, read as text; release of the
paper's algorithm: no preconditioner, which later releases added), lines quoted in the comments.

Iteration (W_0 = 0, W of shape (K, d) treated as one vector, Euclidean norms):
  1. CG (Algorithm 2) on H s = -g from s = 0, stopped when ||r|| <= 0.1 ||g|| (12) or when the iterate leaves the
     ball ||s|| <= Delta, then cut back to the boundary by the positive root tau of ||s + tau d|| = Delta (13), with
     the cancellation-free formula of tron.cpp. Each Hessian-vector product is one pass (prob.hess_vec_residuals on
     all rows, charged n; the residuals R of the current point are reused, same charge).
  2. Predicted reduction prered = -q(s) = -(g's + s'Hs/2), computed as -0.5 (g's - s'r) with the CG residual
     r = -g - Hs (tron.cpp line 96); actual reduction actred = F(W) - F(W + s): one pass for the trial value
     (newton_cg.full_value_residuals, the accepted helper of the newton_cg family, charged n).
  3. Radius (tron.cpp lines 104-121): at the first iteration Delta = min(Delta, ||s||); alpha = sigma_3 if
     F_new - F - g's <= 0, else max(sigma_1, -0.5 g's / (F_new - F - g's)); then
       actred <  eta_0 prered: Delta = min(max(alpha, sigma_1) ||s||, sigma_2 Delta)
       actred <  eta_1 prered: Delta = max(sigma_1 Delta, min(alpha ||s||, sigma_2 Delta))
       actred <  eta_2 prered: Delta = max(sigma_1 Delta, min(alpha ||s||, sigma_3 Delta))
       otherwise:              Delta = max(Delta, min(alpha ||s||, sigma_3 Delta)).
  4. Accept W + s if actred > eta_0 prered (9); the residuals of the trial point give the new gradient at no extra
     charge (as in newton_cg.py); rec.after_update after each accepted step only. The iteration counter of the
     first-iteration rule advances only on acceptance, as in tron.cpp 1.94 (line 127).
  5. Stops of tron.cpp kept (lines 141-151): actred <= 0 and prered <= 0 (|actred| <= 0 in the code), or both below
     1e-12 |F|. The gradient-norm stop eps ||g_0|| of LIBLINEAR is not used: the run goes on until the recorder
     stops it (target gap or budget), as for every method of the benchmark.

Scaling of Delta_0 (the one scale-dependent constant). TRON minimises f(w) = 1/2 ||w||^2 + C sum_i loss_i, and
Delta_0 = ||grad f(w_0)|| is not invariant under a rescaling of f (the CG stop, the ratio rho, alpha and the radius
updates are). The harness objective is F = (1/n) sum_i loss_i + (lam/2) ||W||^2 = lam f with C = 1/(lam n), so the
engine takes Delta_0 = ||grad F(W_0)|| / lam, the published rule on the published scaling. For K = 2 (binary
problems run with K = 2) the iterates stay antisymmetric, W = (-w/2, w/2) (the gradient and the Hessian map
antisymmetric matrices to antisymmetric matrices), F = (lam/2) f_LIBLINEAR(w) with C = 2/(lam n), and this choice
gives the radius of LIBLINEAR in the coordinates of W (Delta_W = Delta_w / sqrt 2, CG invariant under the uniform
scaling): the trajectory is that of LIBLINEAR's -s 0 TRON without bias term, up to rounding (derived, not checked
against the binary). For K > 2 it is Algorithm 1 applied to the multinomial objective (LIBLINEAR's own multiclass
-s 0 is one-versus-rest, a different model, not usable for this objective).

No tuned hyperparameter, deterministic (the seed is not used). Cost per outer iteration: 1 + (CG iterations) passes,
no matrix pass."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import newton_cg  # noqa: E402

ETA0, ETA1, ETA2 = 1e-4, 0.25, 0.75            # JMLR p. 635; tron.cpp line 59
SIGMA1, SIGMA2, SIGMA3 = 0.25, 0.5, 4.0         # JMLR p. 635; tron.cpp line 62
XI = 0.1                                        # CG stop (12), JMLR p. 635; tron.cpp line 175
SMALL = 1e-12                                   # tron.cpp line 146

LAST = {}


class OutOfBudget(Exception):
    pass


def trcg(hv, G, delta, rec, n):
    """Algorithm 2 (JMLR p. 632), arithmetic of tron.cpp TRON::trcg (1.94). Returns (s, r, CG iterations, boundary)."""
    s = np.zeros_like(G)
    r = -G
    d = r.copy()
    cgtol = XI * float(np.linalg.norm(G))
    rTr = float(np.vdot(r, r))
    it = 0
    while True:
        if np.sqrt(rTr) <= cgtol:
            return s, r, it, False
        if not rec.room(n):
            raise OutOfBudget
        it += 1
        Hd = hv(d)
        alpha = rTr / float(np.vdot(d, Hd))
        s = s + alpha * d
        if float(np.linalg.norm(s)) > delta:
            s = s - alpha * d
            std = float(np.vdot(s, d))
            sts = float(np.vdot(s, s))
            dtd = float(np.vdot(d, d))
            dsq = delta * delta
            rad = np.sqrt(std * std + dtd * (dsq - sts))
            alpha = (dsq - sts) / (std + rad) if std >= 0 else (rad - std) / dtd
            s = s + alpha * d
            r = r - alpha * Hd
            return s, r, it, True
        r = r - alpha * Hd
        rnew = float(np.vdot(r, r))
        d = r + (rnew / rTr) * d
        rTr = rnew


def tron_loop(prob, rec, seed):
    n, lam = prob.n, prob.lam
    W = np.zeros((prob.K, prob.d))
    F, G, R = newton_cg.full_value_grad(prob, W)
    rec.note_memory(n * prob.K + 7 * prob.K * prob.d)   # residuals; g, s, r, d, Hd, trial point, its gradient
    delta = float(np.linalg.norm(G)) / lam              # Delta_0 = ||grad f(w_0)|| on the LIBLINEAR scaling f = F/lam
    it = 1
    LAST.clear()
    LAST.update({"outer": 0, "accepted": 0, "cg": [], "boundary": 0, "stop": "recorder"})
    try:
        while not rec.stop:
            Rc, Wc = R, W

            def hv(V):
                return prob.full_backproject(prob.hess_vec_residuals(Wc, V, None, R=Rc)) / n + lam * V

            s, r, cg, bnd = trcg(hv, G, delta, rec, n)
            LAST["outer"] += 1
            LAST["cg"].append(cg)
            LAST["boundary"] += int(bnd)
            gs = float(np.vdot(G, s))
            prered = -0.5 * (gs - float(np.vdot(s, r)))
            if not rec.room(n):
                raise OutOfBudget
            Wn = W + s
            Fn, Rn = newton_cg.full_value_residuals(prob, Wn)
            actred = F - Fn
            snorm = float(np.linalg.norm(s))
            if it == 1:
                delta = min(delta, snorm)
            if Fn - F - gs <= 0:
                alpha = SIGMA3
            else:
                alpha = max(SIGMA1, -0.5 * (gs / (Fn - F - gs)))
            if actred < ETA0 * prered:
                delta = min(max(alpha, SIGMA1) * snorm, SIGMA2 * delta)
            elif actred < ETA1 * prered:
                delta = max(SIGMA1 * delta, min(alpha * snorm, SIGMA2 * delta))
            elif actred < ETA2 * prered:
                delta = max(SIGMA1 * delta, min(alpha * snorm, SIGMA3 * delta))
            else:
                delta = max(delta, min(alpha * snorm, SIGMA3 * delta))
            if actred > ETA0 * prered:
                it += 1
                W, F, R = Wn, Fn, Rn
                G = prob.full_backproject(R) / n + lam * W
                LAST["accepted"] += 1
                rec.after_update(W)
                if float(np.linalg.norm(G)) == 0.0:
                    LAST["stop"] = "zero gradient"
                    break
            if abs(actred) <= 0 and prered <= 0:
                LAST["stop"] = "actred and prered <= 0"
                break
            if abs(actred) <= SMALL * abs(F) and abs(prered) <= SMALL * abs(F):
                LAST["stop"] = "actred and prered too small"
                break
    except OutOfBudget:
        LAST["stop"] = "budget"
    LAST["delta"] = delta
    return W
