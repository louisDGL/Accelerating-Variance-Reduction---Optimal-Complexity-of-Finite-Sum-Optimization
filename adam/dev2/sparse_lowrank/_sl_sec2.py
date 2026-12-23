"""Engine _sl_sec2.py (= _sl_sec.py plus the switch agate) of the lineage sparse_lowrank (second round of the Adam study; no SPEC: not a method file).

It is the engine _tas.py of the agent design_adam_sparse (the loop run_tas of adam_visit, copied unchanged: every
switch documented there keeps its meaning, and with rank = 0 the floating-point operations are the same), plus ONE
addition: a LOW-RANK PART of the second moment, kept in Adam's recurrence form next to the diagonal.

    m_t = beta1 m_{t-1} + (1 - beta1) g_t                                   (K x d, unchanged)
    v_t = beta2 v_{t-1} + (1 - beta2) S_t                                   (K x d diagonal, unchanged)
    M_k = beta_L M_{k-1} + (1 - beta_L) N_k        at the refreshes k = 1, 2, ...   (rank <= keep, factored)
    W_{t+1} = W_t - eta_t * s_t o [ Pi_k ( s_t o m^_t ) ],   s_t = (v^_t ** expo + eps_t) ** (-1/2) entrywise

- N_k is the randomized Nystrom approximation (rank `sketch`) of the WHITENED Hessian A = diag(s) H_S(W) diag(s)
  of F on a Hessian batch S of `hb_mult * floor(sqrt(n))` rows drawn without replacement: `sketch` Hessian-matrix
  products, each charged len(S) gradients through prob.hess_vec_residuals, exactly as sketchysaga_nys.py charges its
  sketch (its class NystromSSN; the stable construction with the shift and the Cholesky factor is the same). The
  products use the sparse block of the data and never densify it.
- M_k is stored as F F^T with F of shape (K d, keep); the exponential average is formed on the factors
  [sqrt(beta_L) F, sqrt(1 - beta_L) B] and cut back to rank `keep` by an eigendecomposition of their small Gram
  matrix (the only loss: the eigenvalues beyond `keep`). Bias correction: M^_k = M_k / (1 - beta_L ** k).
- Pi_k = I + U diag(tau / max(Lam, tau) - 1) U^T, (U, Lam) the eigenpairs of M^_k and tau = tau_mult * (smallest kept
  eigenvalue): in the whitened coordinates the curvature along the kept directions is brought down to the level
  tau, the rest is left to the diagonal. With no direction kept (rank = 0, or before the first refresh) Pi = I and
  the step is Adam's entrywise step m^ / (v^ ** expo + eps).
- Refreshes: the first after `start` passes of minibatches, then every `every` passes. `warm`: half of the test
  matrix of a refresh is taken from the present U (one step of subspace iteration per refresh), the other half is
  Gaussian.
Everything between two refreshes is two products with U per update (K d * keep flops each): no access to the data.

Switches added: rank (0: off; else the rank `keep` of M), sketch, hb_mult, beta_L, tau_mult, start, every, warm.

SECOND ADDITION OF THIS FILE (_sl_sec.py; switch source, default "sketch" = the above):
source = "ritz"    the low-rank part is built from FREE secant pairs of the table mean (class Secant, method
                   refresh_ritz): at the end of each pass, ds = Wbar_k - Wbar_{k-lag} (means of the iterates of the
                   passes) and dy = Gbar_k - Gbar_{k-lag} + lam ds (table means at the ends of the passes). The last
                   `rank` pairs give, by a Rayleigh-Ritz step in the whitened coordinates, orthonormal directions U
                   of the span of the displacements and their curvatures c_j. The step is
                       W_{t+1} = W_t - lr * s_t o [ (I + U diag(f_j - 1) U^T) (s_t o m^_t) ],
                       f_j = min(max_boost, kappa / (lr c_j)) if 0 < lr c_j < kappa, else 1:
                   a direction along which the iterates travel and whose measured curvature is low is boosted so that
                   lr * f_j * c_j = kappa. No gradient, no Hessian product, no access to the data is added.
                   Switches: kappa, max_boost, gcut (directions whose Gram eigenvalue is below gcut times the largest
                   are dropped), gate (> 0: boost only above gate times the most negative Ritz value), lag,
                   guard (> 0: when the free estimate |Gbar_k + lam Wbar_k| of the gradient norm at the end of a
                   pass is above guard times the one of the pass before, the pairs are dropped and the boost is off
                   until new pairs exist).
source = "secant"  (tried, REFUTED on rcv1: see the note) the block BFGS update of lr * I with the same pairs.
"""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

# the documented setting of the switches that IS plain minibatch Adam (adam.py: Kingma and Ba, Algorithm 1)
PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "vmax": False, "eps": 1e-8, "eps_rel": None, "eps_anchor": "running", "gauge": False,
         "sched": "inv", "rho_pow": 1.0,
         "rank": 0, "sketch": 10, "hb_mult": 1.0, "beta_L": 0.5, "tau_mult": 1.0, "start": 0.25, "every": 1.0,
         "warm": True, "lr_rule": "abs", "trace_log": False,
         "source": "sketch", "kappa": 1.0, "max_boost": 100.0, "sec_start": 2,
         "gcut": 1e-6, "gate": 0.0, "lag": 1, "guard": 0.0, "agate": 0.0}
# the setting that is the study's table_adam.py (Adam(0.7, 0.7) fed by the SAGA table, eps = 0, gauge, cooldown)
TABLE_ADAM = {"est": "saga", "init": "full", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.7,
              "beta2": 0.7, "bias": True, "vmax": False, "eps": 0.0, "eps_rel": None, "eps_anchor": "running",
              "gauge": True, "sched": "geo", "rho_pow": 1.0}

LAST = {}          # diagnostics of the last run of the process


def options(opts, cfg):
    o = dict(PLAIN)
    o.update(opts)
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in o:
                raise ValueError(f"unknown switch {k}")
            o[k[1:]] = v
    for k in ("eps", "eps_rel"):
        if k in cfg:
            o[k] = cfg[k]
    if o["est"] in ("visit", "visit2") and o["order"] != "rr":
        raise ValueError("est 'visit' needs order 'rr'")
    if o["est"] == "minibatch" and o["second"] in ("fisher", "curv"):
        raise ValueError("second 'fisher'/'curv' read the table: est must be 'saga' or 'visit'")
    return o


class LowRank:
    """Low-rank part of the second moment: M = beta_L M + (1 - beta_L) N at each refresh, N the rank-`sketch`
    Nystrom approximation of diag(s) H_S(W) diag(s); kept as F F^T, rank <= keep."""

    def __init__(self, prob, o, seed):
        self.prob, self.o = prob, o
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 20261223]))
        self.keep, self.sketch = int(o["rank"]), int(o["sketch"])
        self.beta = float(o["beta_L"])
        self.bH = int(min(prob.n, max(1, round(float(o["hb_mult"]) * np.floor(np.sqrt(prob.n))))))
        self.F = self.U = self.lam = self.coef = None
        self.k, self.tau, self.log = 0, None, []

    def refresh(self, W, s, t):
        prob, K, d = self.prob, self.prob.K, self.prob.d
        p, r = K * d, min(self.sketch, K * d)
        idx = np.sort(self.rng.choice(prob.n, self.bH, replace=False))
        G = self.rng.standard_normal((p, r))
        if self.o["warm"] and self.U is not None:
            h = min(r // 2, self.U.shape[1])
            G[:, :h] = self.U[:, :h]
        Om = sla.qr(G, mode="economic")[0]
        sf = s.ravel()
        Y = np.empty((p, r))
        for j in range(r):
            V = (sf * Om[:, j]).reshape(K, d)
            HV = np.asarray(prob.backproject(prob.hess_vec_residuals(W, V, idx), idx)) / len(idx) + prob.lam * V
            Y[:, j] = sf * HV.ravel()
        nu = np.sqrt(p) * np.spacing(np.linalg.norm(Y, 2))            # stabilizing shift, as sketchysaga_nys.py
        Y += nu * Om
        C = Om.T @ Y
        C = 0.5 * (C + C.T)
        try:
            L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            if not np.all(np.isfinite(C)):
                raise
            nu2 = abs(float(sla.eigh(C, eigvals_only=True).min())) + nu
            L = np.linalg.cholesky(C + nu2 * np.eye(r))
        B = sla.solve_triangular(L, Y.T, lower=True, check_finite=False).T          # N = B B^T (rank r)
        self.k += 1
        if self.F is None or self.beta == 0.0:
            Fn = np.sqrt(1.0 - self.beta) * B if self.beta > 0.0 else B
        else:
            Fn = np.hstack([np.sqrt(self.beta) * self.F, np.sqrt(1.0 - self.beta) * B])
        w, Q = sla.eigh(Fn.T @ Fn)                                     # small Gram matrix: M = Fn Fn^T
        order = np.argsort(w)[::-1][:self.keep]
        w, Q = w[order], Q[:, order]
        ok = w > w[0] * 1e-12
        w, Q = w[ok], Q[:, ok]
        self.U = np.ascontiguousarray((Fn @ Q) / np.sqrt(w))
        self.F = self.U * np.sqrt(w)
        corr = 1.0 - self.beta ** self.k if self.beta > 0.0 else 1.0
        self.lam = w / corr                                            # eigenvalues of the bias-corrected M
        self.tau = float(self.o["tau_mult"]) * float(self.lam[-1])
        self.coef = self.tau / np.maximum(self.lam, self.tau) - 1.0
        self.log.append((t, float(self.lam[0]), float(self.lam[min(len(self.lam), r) - 1]), float(self.lam[-1]),
                         len(self.lam)))

    def apply(self, a):
        """Pi a = a + U (tau / max(Lam, tau) - 1) U^T a for a flat whitened vector a."""
        return a + self.U @ (self.coef * (self.U.T @ a))


class Secant:
    """Low-rank part built from FREE secant pairs (switch source = "secant"; no access to the data).

    Under reshuffling every row is visited once per pass, so the table mean at the end of pass k is
    Gbar_k = (1/n) sum_i grad f_i(W at the visit of row i in pass k): the gradient of the data term at (about) the
    mean iterate Wbar_k of the pass. Hence the pair  ds_k = Wbar_k - Wbar_{k-1},  dy_k = Gbar_k - Gbar_{k-1} + lam ds_k
    is a secant pair of F (dy = H ds for a quadratic with equal per-row Hessians) that costs no gradient.
    The last `keep` pairs are whitened (S~ = ds / s, Y~ = s o dy, s the whitening of the diagonal second moment) and
    rotated so that the symmetric part of S~^T Y~ is diagonal, diag(w); columns with w <= 0 (no curvature measured)
    are dropped. The step in the whitened coordinates is the block BFGS update of the matrix lr * I:

        step~ = lr * (I - S' D Y'^T) (I - Y' D S'^T) a  +  kappa * S' D_f S'^T a,     D = diag(1/w),

    a = s o m^ (the whitened first moment); D_f = diag(1/max(w, |s'_j|^2 kappa / (lr max_boost))) caps the boost of
    a direction at max_boost times the diagonal step. Outside the span of the pairs this is Adam's step lr * a;
    along a pair direction it is kappa times the Newton step of the measured curvature."""

    def __init__(self, prob, o):
        self.keep, self.kappa, self.max_boost = int(o["rank"]), float(o["kappa"]), float(o["max_boost"])
        self.gcut, self.gate, self.agate = float(o["gcut"]), float(o["gate"]), float(o["agate"])
        self.S, self.Y = [], []
        self.Sp = self.Yp = self.w = self.wf = None
        self.log, self.sketch, self.bH = [], 0, 0

    def add(self, ds, dy):
        self.S.append(ds.ravel().copy())
        self.Y.append(dy.ravel().copy())
        if len(self.S) > self.keep:
            self.S.pop(0)
            self.Y.pop(0)

    def refresh(self, s, lr, t):
        sf = s.ravel()
        St = np.zeros((sf.size, len(self.S)))
        Yt = np.empty_like(St)
        pos = sf > 0
        for j, (ds, dy) in enumerate(zip(self.S, self.Y)):
            St[pos, j] = ds[pos] / sf[pos]
            Yt[:, j] = dy * sf
        nrm = np.sqrt((St * St).sum(axis=0))
        nrm[nrm == 0] = 1.0
        St /= nrm                                           # unit columns: a column scaling changes nothing else
        Yt /= nrm
        C = St.T @ Yt
        w, Q = sla.eigh(0.5 * (C + C.T))
        ok = w > 1e-9 * max(float(w.max()), 0.0)
        if not ok.any():
            self.Sp = None
            return
        Q, w = Q[:, ok], w[ok]
        self.Sp, self.Yp, self.w = np.ascontiguousarray(St @ Q), np.ascontiguousarray(Yt @ Q), w
        s2 = (self.Sp * self.Sp).sum(axis=0)
        self.curv = w / s2                                  # measured curvature along each rotated direction
        self.wf = np.maximum(w, s2 * self.kappa / (lr * self.max_boost))
        self.log.append((t, float(self.curv.max()), float(np.median(self.curv)), float(self.curv.min()), len(w)))

    def refresh_ritz(self, s, lr, t):
        """Rayleigh-Ritz form (switch source = "ritz"): only the scalars S~^T Y~ are used, never the vectors Y~.
        U: orthonormal basis of the span of the whitened displacements (directions whose Gram eigenvalue is below
        1e-6 of the largest are dropped), rotated so that the projected curvature U^T A U ~ sym(S~^T Y~) is diagonal,
        diag(c). A direction with 0 < lr c_j < kappa is boosted: its step is multiplied by
        min(max_boost, kappa / (lr c_j)); the others (and those with c_j <= 0: no curvature measured) are left to the
        diagonal step. Stored in self.Sp (U) and self.wf (the factors minus one)."""
        sf = s.ravel()
        St = np.zeros((sf.size, len(self.S)))
        pos = sf > 0
        C = np.empty((len(self.S), len(self.S)))
        for j, ds in enumerate(self.S):
            St[pos, j] = ds[pos] / sf[pos]
        for i, ds in enumerate(self.S):
            for j, dy in enumerate(self.Y):
                C[i, j] = float(ds[pos] @ dy[pos])          # S~^T Y~ = S^T Y: the whitening cancels
        g, Vg = sla.eigh(St.T @ St)
        ok = g > self.gcut * float(g.max())
        Vg = Vg[:, ok] / np.sqrt(g[ok])
        T = Vg.T @ (0.5 * (C + C.T)) @ Vg
        c, V = sla.eigh(T)
        self.Sp = np.ascontiguousarray(St @ (Vg @ V))
        self.curv = c
        boost = np.ones_like(c)
        m = (c > 0) & (lr * c < self.kappa)
        if self.agate > 0.0:                                # asymmetry gate: for exact secant pairs of a quadratic
            # S^T Y is symmetric; the antisymmetric part, in the Ritz basis, measures the error of each curvature
            Na = V.T @ (Vg.T @ (0.5 * (C - C.T)) @ Vg) @ V
            m &= c > self.agate * np.sqrt((Na * Na).sum(axis=1))
        if self.gate > 0.0:                                 # noise gate: the most negative Ritz value is a measure
            m &= c > self.gate * max(0.0, -float(c.min()))  # of the error of the curvatures; boost only above it
        boost[m] = np.minimum(self.max_boost, self.kappa / (lr * c[m]))
        self.wf = boost - 1.0
        self.log.append((t, float(c.max()), float(np.median(c)), float(c.min()), int(m.sum())))

    def apply_ritz(self, a, lr):
        return lr * (a + self.Sp @ (self.wf * (self.Sp.T @ a)))

    def apply(self, a, lr):
        Sp, Yp = self.Sp, self.Yp
        c = Sp.T @ a
        q = a - Yp @ (c / self.w)
        q -= Sp @ ((Yp.T @ q) / self.w)
        q *= lr
        q += Sp @ (self.kappa * c / self.wf)
        return q


def run_tas(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    table = est != "minibatch"
    stat = second in ("fisher", "curv")
    W = np.zeros((K, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    vmax = np.zeros_like(W) if o["vmax"] else None
    R = mean = Q = seen = None
    n_seen = 0
    if table:
        if o["init"] == "full":
            R = prob.full_residuals(W)
            mean = np.ascontiguousarray(prob.full_backproject(R)) / n
            n_seen = n
        else:
            R = np.zeros((n, K))
            mean = np.zeros((K, d))
            seen = np.zeros(n, dtype=bool)
        if stat:
            Q = (np.ascontiguousarray(prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
                 if o["init"] == "full" else np.zeros((K, d)))
    rec.note_memory((n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0))
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    sec = int(o["rank"]) > 0 and o["source"] in ("secant", "ritz")
    ritz = o["source"] == "ritz"
    if sec and o["order"] != "rr":
        raise ValueError("source 'secant' needs order 'rr' and a table")
    low = (Secant(prob, o) if sec else LowRank(prob, o, seed)) if int(o["rank"]) > 0 else None
    Wsum, wcount, npass, due = (np.zeros((K, d)) if sec else None), 0, 0, False
    hist, gn_prev = [], None
    if low is not None:
        rec.note_memory(n * K + (5 + (4 * low.keep if sec else low.keep + low.sketch)) * K * d)
        per_pass = max(1, round(n / b))
        low_first = max(1, int(round(float(o["start"]) * per_pass)))
        low_every = max(1, int(round(float(o["every"]) * per_pass)))
    stream = core.batches(prob, seed, b, o["order"])
    t, pos, e_first = 0, 0, None
    Wc = Wp = None
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if not table:
            g = prob.backproject(cur, idx) / nb + lam * W
        else:
            old = R[idx]
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            if est in ("visit", "visit2"):
                rho = (n - pos) / n
                if o["rho_pow"] != 1.0:
                    rho = rho ** float(o["rho_pow"])
                if est == "visit2":
                    # secant guess of the dropped term: the staleness of the rows refreshed in this pass is taken
                    # as the share kappa of the staleness of the others, kappa = <W - Wc, W - Wp> / |W - Wp|^2
                    # clipped to [0, 1] (Wc, Wp: mean iterate of this pass so far and of the previous pass)
                    kappa = 0.0
                    if Wp is not None and pos > 0:
                        c = W - Wp
                        cc = float(np.vdot(c, c))
                        if cc > 0:
                            kappa = min(1.0, max(0.0, float(np.vdot(W - Wc, c)) / cc))
                    rho = rho + (1.0 - rho) * kappa
                    Wc = W.copy() if pos == 0 else Wc + (nb / (pos + nb)) * (W - Wc)
                g = mean + lam * W + (rho / nb) * delta
            else:
                g = mean + lam * W + delta / nb
            mean += delta / n
            if stat:
                Q += np.ascontiguousarray(prob.backproject(
                    _weights(prob, cur, idx, second) - _weights(prob, old, idx, second), idx, squared=True)) / n
            R[idx] = cur
            if seen is not None and n_seen < n:
                n_seen += int(nb - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if sec:
            Wsum += nb * W                             # running mean of the iterates at which the rows were visited
            wcount += nb
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
                if est == "visit2":
                    Wp = Wc
                if sec:                                # end of a pass: one free secant pair from the table mean
                    npass += 1
                    if n_seen >= n and npass >= int(o["sec_start"]) - 1:
                        Wbar = Wsum / wcount
                        gn = float(np.linalg.norm(mean + lam * Wbar))      # free estimate of |grad F(Wbar)|
                        if float(o["guard"]) > 0.0 and gn_prev is not None and gn > float(o["guard"]) * gn_prev:
                            low.S.clear()                  # guard: the gradient norm rose over the pass: the
                            low.Y.clear()                  # pairs are dropped and the boost is switched off
                            low.Sp = None
                            hist.clear()
                            low.log.append((t, -1.0, -1.0, -1.0, 0))
                        gn_prev = gn
                        if len(hist) >= int(o["lag"]):
                            Wold, Gold = hist[-int(o["lag"])]
                            ds = Wbar - Wold
                            low.add(ds, mean - Gold + lam * ds)
                            due = True
                        hist.append((Wbar, mean.copy()))
                        del hist[:-int(o["lag"])]
                    Wsum[...] = 0.0
                    wcount = 0
        if o["sched"] == "inv":
            lr = lr0 / (1.0 + t / (n / b))
        else:
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        t += 1
        # --- the three recurrences
        m *= b1
        m += (1 - b1) * g
        v *= b2
        if second == "grad":
            v += (1 - b2) * g * g                      # the arithmetic of adam.py and table_adam.py
        elif second == "batch":
            v += (1 - b2) * (np.ascontiguousarray(prob.backproject(cur * cur, idx, squared=True)) / nb)
        else:
            S = Q * (n / n_seen)
            if second == "curv":
                S = S + lam
            v += (1 - b2) * S
        if o["bias"]:
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        else:
            mh, vh = m, v
        if vmax is not None and (not table or n_seen >= n):
            np.maximum(vmax, vh, out=vmax)             # the largest V^ seen so far (as AMSGrad): P(V) never grows
            vh = vmax
        den = np.sqrt(vh) if expo == 0.5 else (vh if expo == 1.0 else vh ** expo)
        if o["eps_rel"] is not None:
            if o["eps_anchor"] == "first":             # Adam's absolute eps, in units of the first second moment
                if e_first is None:
                    e_first = float(o["eps_rel"]) * float(vh.mean()) ** expo
                e = e_first
            else:                                      # "running": relative to the present second moment
                pos_v = vh[vh > 0]
                e = float(o["eps_rel"]) * (float(pos_v.mean()) ** expo if pos_v.size else 0.0)
        else:
            e = float(eps)
        if low is None:
            if e > 0:
                step = lr * mh / (den + e)
            else:
                step = np.zeros_like(mh)
                np.divide(mh, den, out=step, where=den > 0)
                step *= lr
        else:
            s = np.zeros_like(mh)
            np.divide(1.0, den + e, out=s, where=(den + e) > 0)
            np.sqrt(s, out=s)                          # s = (V^ ** expo + eps) ** (-1/2): the whitening
            if sec:
                if due:
                    (low.refresh_ritz if ritz else low.refresh)(s, lr, t)
                    due = False
            elif t >= low_first and (t - low_first) % low_every == 0 and rec.room(low.sketch * low.bH + b):
                low.refresh(W, s, t)
                if o["trace_log"]:                     # diagnostic only (free primitive; its time is counted):
                    # tr(A) = sum of s^2 o diag(H), diag(H) read off the table; tr(A)/b is the sampling-noise level
                    Pt = prob.probabilities(R, None)
                    dH = np.ascontiguousarray(prob.full_backproject(Pt * (1.0 - Pt), squared=True)) / max(n_seen, 1)
                    low.log[-1] = low.log[-1] + (float(((dH + lam) * s * s).sum()) / b,)
            if sec:
                if low.Sp is None:
                    step = lr * s * s * mh
                else:
                    step = s * (low.apply_ritz if ritz else low.apply)((s * mh).ravel(), lr).reshape(K, d)
            elif low.U is None:
                step = lr * s * s * mh
            else:
                eta = lr / low.tau if o["lr_rule"] == "tau" else lr
                step = eta * s * low.apply((s * mh).ravel()).reshape(K, d)
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table and t % period == 0:                  # drift control of the running sums, as core.saga_run
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o, "lowrank": low.log if low is not None else None})
    return W


def _weights(prob, Rb, idx, second):
    """Per-row weights whose squared back-projection is the table statistic: r o r ("fisher") or p o (1 - p)
    ("curv", p = r + e_y: prob.probabilities, no charge). A row never visited (zero table entry) weighs 0 in both:
    r = 0, and p = e_y gives p o (1 - p) = 0."""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)
