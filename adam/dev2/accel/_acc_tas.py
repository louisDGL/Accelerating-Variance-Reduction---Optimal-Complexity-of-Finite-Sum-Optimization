"""Engine of the lineage "accel" of the second round (no SPEC: not a method file): the loop of the engine _tas.py of
the agent design_adam_sparse (Adam fed by a table, every change of Adam's recurrences a switch; its docstring is the
reference of the switches est, init, order, second, expo, vmax, beta1, beta2, bias, eps, eps_rel, eps_anchor, gauge,
sched, rho_pow, kept here unchanged, "visit2" removed), PLUS A MOMENTUM LAW, the class `AccelLaw` below, written
so that another engine can adopt it (see its docstring: four calls per update).

    Y_t = W_t - eta_t * look_t * dir_{t-1}  [+ theta (A_t - Y_t)]      the point where the estimator is evaluated
    g_t = table estimator at Y_t            [+ kappa_c (Y_t - C_k)]    (the table stores the residuals at Y_t)
    m_t = beta_t m_{t-1} + (1 - beta_t) g_t                            Adam's first moment, beta_t given by the law
    V_t = beta2 V_{t-1} + (1 - beta2) S_t                              unchanged
    W_{t+1} = W_t - eta_t dir_t,   dir_t = gauge(m^_t / (V^_t ** expo + eps_t)),
    eta_t = lr * (1 - beta_ref) / (1 - beta_t)                         ("couple": the step per unit of fresh
                                                                        gradient, eta_t (1 - beta_t), stays lr/10)

New switches (all off = the engine _tas.py to the last bit, hence plain Adam with _tas.PLAIN)
-----------
accel     "none": Y_t = W_t, beta_t = beta1, eta_t = the schedule of _tas.py (nothing below is used);
          "hb":   the law of beta_t and the coupled eta_t, no look-ahead (heavy ball);
          "nag":  the same with the look-ahead look_t = beta_t: Y_t is W_t moved by the momentum part of the coming
                  step (Nesterov's method in the form of Sutskever et al.: v_{t+1} = mu v_t - eps grad(theta_t + mu
                  v_t)). Still Adam's three recurrences: what changes is where g_t is evaluated.
blaw      "const": beta_t = beta1.  "nesterov": beta_t = min(beta_max, (k + k0)/(k + k0 + 3)), k = updates since
          the last restart, k0 such that the value at k = 0 is beta1 (k0 = 27 for beta1 = 0.9).
beta_max  a number, or "pass": 1 - b/n (momentum horizon = one pass = the age of the table).
beta_ref  0.9: the value of beta at which cfg["lr"] has the meaning it has in Adam.
couple    True: eta_t = lr (1 - beta_ref)/(1 - beta_t) (times the schedule); False: eta_t = lr.
restart   "none"; "est": restart when <g_t, dir_{t-1}> < 0 (the estimator at the look-ahead point says that the
          last displacement goes uphill: the gradient test of O'Donoghue and Candes with the table estimator);
          "sag": the same test with the table mean Gbar_t + lam Y_t (free, low noise, one pass stale).
          A restart sets m = 0, k = 0, removes the look-ahead of this update's successor and switches the bias
          correction off (the next step is a plain preconditioned table step of size lr (1 - beta_ref)).
anchor    theta in [0, 1): Katyusha's negative momentum with the table in the role of the snapshot: Y_t is pulled
          towards A_t, an estimate of the mean of the points at which the table entries were computed
          (A_t = (pos/n) * mean of the Y of this pass + (1 - pos/n) * mean of the Y of the previous pass).
anchor_auto  True: theta_t is decided once per pass from a free signal of the run, the contraction of the
          displacement of a pass, rho_k = |W_end(k) - W_end(k-1)| / |W_end(k-1) - W_end(k-2)|:
              theta = anchor * clip((rho_k - 0.5)/0.4, 0, 1)        (0 during the first two passes)
          so that a run that converges fast (rho below 0.5) is the method without anchor, and a run that crawls
          (rho above 0.9) gets the full anchor.
boost     True: eta_t is multiplied by max(1, 0.6/(1 - theta_t)) (the anchor is a stabiliser: on the screens it
          does not change the passes at a given step, it makes a larger step usable: about 2 times larger at
          theta = 0.7, 4 times at 0.85; with boost the tuned lr keeps the meaning it has without anchor).
catalyst  kappa_mult >= 0 (0: off): Catalyst's outer loop on the table. g_t gets kappa_c (Y_t - C_k), kappa_c =
          kappa_mult * lam; at the end of every pass C <- W + bo (W - W_prev_end), bo = (1 - sqrt(q))/(1 + sqrt(q)),
          q = lam/(lam + kappa_c). The table is NOT restarted (the residuals do not depend on C).
kat       theta1 in (0, 1] (0: off): Katyusha's three-point coupling written on Adam's step, with the table in the
          role of the snapshot (no full gradient is ever computed). A second sequence Z takes the same directions
          with the step eta/theta1:
              Y_t = theta1 Z_t + theta2 A_t + (1 - theta1 - theta2) W_t,       theta2 = kat2 (Katyusha: 1/2),
              Z_{t+1} = Z_t - (eta_t/theta1) dir_t,    W_{t+1} = Y_t - eta_t dir_t  ( = Y_t + theta1 (Z_{t+1} - Z_t)).
          A_t as for "anchor". kat2 = 0: Nesterov's method in its linear-coupling form. Not in it: the
          strong-convexity averaging of Z (eta sigma, negligible at these lam). The step leaves from Y_t, not
          from W_t: with kat > 0 the method is outside A5.1 (label broad). Needs accel "none".
pjump     gamma >= 0 (0: off): Nesterov's extrapolation at the time scale of the table (one pass): at the end of
          every pass W <- W + gamma (W - W_end_of_last_pass), the jump being measured between the iterates BEFORE
          the jumps. pjump_restart True: no jump when <Gbar + lam W, W - W_end_of_last_pass> > 0 (the table mean
          says that the displacement of the pass goes uphill), and the first moment is then set to zero.
Diagnostics of the last run: LAST (restarts, mean and last beta).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

# the documented setting of the switches that IS plain minibatch Adam (adam.py: Kingma and Ba, Algorithm 1)
PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "vmax": False, "eps": 1e-8, "eps_rel": None, "eps_anchor": "running", "gauge": False,
         "sched": "inv", "rho_pow": 1.0,
         "accel": "none", "blaw": "const", "beta_max": 0.99, "beta_ref": 0.9, "couple": True, "restart": "none",
         "anchor": 0.0, "catalyst": 0.0, "pjump": 0.0, "pjump_restart": True,
         "kat": 0.0, "kat2": 0.5, "anchor_auto": False, "boost": False}
# the setting that is the study's table_adam.py (Adam(0.7, 0.7) fed by the SAGA table, eps = 0, gauge, cooldown)
TABLE_ADAM = {"est": "saga", "init": "full", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.7,
              "beta2": 0.7, "bias": True, "vmax": False, "eps": 0.0, "eps_rel": None, "eps_anchor": "running",
              "gauge": True, "sched": "geo", "rho_pow": 1.0,
              "accel": "none", "blaw": "const", "beta_max": 0.99, "beta_ref": 0.9, "couple": True, "restart": "none",
              "anchor": 0.0, "catalyst": 0.0, "pjump": 0.0, "pjump_restart": True,
         "kat": 0.0, "kat2": 0.5, "anchor_auto": False, "boost": False}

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
    if o["est"] == "visit2":
        raise ValueError("est 'visit2' is not in this engine")
    if o["accel"] not in ("none", "hb", "nag") or o["blaw"] not in ("const", "nesterov") \
            or o["restart"] not in ("none", "est", "sag"):
        raise ValueError("unknown accel / blaw / restart")
    if o["accel"] == "none" and (o["blaw"] != "const" or o["restart"] != "none"):
        raise ValueError("blaw and restart need accel 'hb' or 'nag'")
    if (o["anchor_auto"] or o["boost"]) and not float(o["anchor"]) > 0:
        raise ValueError("anchor_auto and boost need anchor > 0")
    if (float(o["anchor"]) > 0 or float(o["catalyst"]) > 0 or float(o["pjump"]) > 0) and o["order"] != "rr":
        raise ValueError("anchor and catalyst need order 'rr'")
    if float(o["kat"]) > 0 and (o["accel"] != "none" or float(o["anchor"]) > 0 or o["order"] != "rr"):
        raise ValueError("kat needs accel 'none', anchor 0 and order 'rr'")
    if o["est"] in ("visit", "visit2") and o["order"] != "rr":
        raise ValueError("est 'visit' needs order 'rr'")
    if o["est"] == "minibatch" and o["second"] in ("fisher", "curv"):
        raise ValueError("second 'fisher'/'curv' read the table: est must be 'saga' or 'visit'")
    return o


class AccelLaw:
    """The momentum law as a module (no data access, no charge). An engine whose step is
    W <- W - eta P(V) m^ adopts it with four calls per update:

        law = AccelLaw(shape, n_updates_per_pass, accel=..., blaw=..., beta1=..., beta_max=..., restart=..., ...)
        Y = law.point(W, eta_prev_or_None)     # where to evaluate the estimator (W itself when no look-ahead)
        ...  g = estimator at Y  ...
        beta = law.beta()                      # beta_t of this update
        if law.wants_restart(g, g_sag): m[...] = 0     # the engine zeroes its first moment
        ...  m = beta m + (1 - beta) g;  dir = P(V) m^ (bias correction: divide by 1 - law.bprod if law.bias) ...
        eta = lr * law.eta_scale()             # (1 - beta_ref)/(1 - beta_t) when coupled
        W -= eta * dir;  law.stepped(dir, eta) # remembers the direction for the next look-ahead and counts

    State: k (updates since the last restart), dirp (the last direction, gauge-projected by the engine), etap,
    bprod (product of the betas since the start: Adam's bias correction with a varying beta), restarts."""

    def __init__(self, shape, per_pass, accel="nag", blaw="nesterov", beta1=0.9, beta_max=0.99, beta_ref=0.9,
                 couple=True, restart="est", bias=True):
        self.accel, self.blaw, self.b1, self.bref = accel, blaw, float(beta1), float(beta_ref)
        self.bmax = (1.0 - 1.0 / max(2.0, per_pass)) if beta_max == "pass" else float(beta_max)
        self.bmax = max(self.bmax, self.b1) if blaw == "nesterov" else self.bmax
        self.couple, self.restart, self.bias = bool(couple), restart, bool(bias)
        self.k0 = 3.0 * self.b1 / (1.0 - self.b1)          # (k0)/(k0 + 3) = beta1
        self.k, self.bprod, self.restarts = 0, 1.0, 0
        self.dirp = np.zeros(shape)
        self.etap = 0.0
        self.bsum, self.t, self.bt = 0.0, 0, self.b1

    def beta(self):
        if self.blaw == "nesterov":
            kk = self.k + self.k0
            self.bt = min(self.bmax, kk / (kk + 3.0))
        else:
            self.bt = self.b1
        return self.bt

    def eta_scale(self):
        return (1.0 - self.bref) / (1.0 - self.bt) if self.couple else 1.0

    def point(self, W, lr):
        """Look-ahead point: W moved by the momentum part of the coming step, -eta_t beta_t dir_{t-1}."""
        if self.accel != "nag" or self.etap == 0.0:
            return W
        beta = self.beta()
        return W - (lr * self.eta_scale() * beta) * self.dirp

    def wants_restart(self, g, g_sag):
        """True when the last displacement (-dirp) has a positive slope along the gradient estimate."""
        if self.restart == "none" or self.etap == 0.0:
            return False
        ref = g if self.restart == "est" else g_sag
        if float(np.vdot(ref, self.dirp)) < 0.0:
            self.k, self.restarts = 0, self.restarts + 1
            self.bias = False                              # after a restart: plain steps of size lr (1 - beta_ref)
            self.bprod = 0.0
            self.dirp[...] = 0.0
            self.etap = 0.0
            return True
        return False

    def fed(self):
        """Call after m was updated with beta(): keeps the product of the betas (bias correction)."""
        self.bprod *= self.bt
        self.bsum += self.bt
        self.t += 1

    def stepped(self, direction, eta):
        self.dirp[...] = direction
        self.etap = eta
        self.k += 1


def run_tas(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    table = est != "minibatch"
    stat = second in ("fisher", "curv")
    acc = o["accel"] != "none"
    th_max = float(o["anchor"])
    auto, boost = bool(o["anchor_auto"]), bool(o["boost"])
    theta = 0.0 if auto else th_max
    Xe = dprev = None                                  # anchor_auto: iterate at the end of the last pass, |D_{k-1}|
    thetas = []
    kap = float(o["catalyst"]) * lam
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
    extra = (K * d if acc else 0) + (K * d if float(o["pjump"]) > 0 else 0) + (2 * K * d if th_max > 0 else 0) + (K * d if auto else 0) + (3 * K * d if float(o["kat"]) > 0 else 0) + (2 * K * d if kap > 0 else 0)
    rec.note_memory((n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0)
                    + extra)
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    stream = core.batches(prob, seed, b, o["order"])
    t, pos, e_first = 0, 0, None
    law = AccelLaw(W.shape, n / b, o["accel"], o["blaw"], b1, o["beta_max"], o["beta_ref"], o["couple"],
                   o["restart"], o["bias"]) if acc else None
    th1, th2 = float(o["kat"]), float(o["kat2"])
    Z = W.copy() if th1 > 0 else None
    gam = float(o["pjump"])
    Xend = W.copy() if gam > 0 else None               # pjump: the iterate at the end of the last pass, before its jump
    jumps = skipped = 0
    Yc = Yp = None                                     # anchor: mean gradient point of this pass / of the last one
    C = Wend = None                                    # catalyst: prox centre, iterate at the end of the last pass
    if kap > 0:
        C, Wend = W.copy(), W.copy()
        qc = lam / (lam + kap)
        bo = (1.0 - np.sqrt(qc)) / (1.0 + np.sqrt(qc))
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        if o["sched"] == "inv":
            lr = lr0 / (1.0 + t / (n / b))
        else:
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        # --- the point where the estimator is evaluated
        if boost and theta > 0:
            lr *= max(1.0, 0.6 / (1.0 - theta))
        Y = law.point(W, lr) if acc else W
        if th1 > 0:
            if Yp is None and Yc is None:
                A = W
            elif Yp is None:
                A = Yc
            elif Yc is None:
                A = Yp
            else:
                A = (pos / n) * Yc + (1.0 - pos / n) * Yp
            Y = th1 * Z + th2 * A + (1.0 - th1 - th2) * W
            Yc = Y.copy() if Yc is None else Yc + (nb / (pos + nb)) * (Y - Yc)
        if th_max > 0:
            if theta > 0 and (Yc is not None or Yp is not None):
                if Yp is None:
                    A = Yc
                elif Yc is None:
                    A = Yp
                else:
                    A = (pos / n) * Yc + (1.0 - pos / n) * Yp
                Y = Y + theta * (A - Y)
            Yc = Y.copy() if Yc is None else Yc + (nb / (pos + nb)) * (Y - Yc)
        cur = prob.residuals(Y, idx)
        if not table:
            g = prob.backproject(cur, idx) / nb + lam * Y
        else:
            old = R[idx]
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            if est == "visit":
                rho = (n - pos) / n
                if o["rho_pow"] != 1.0:
                    rho = rho ** float(o["rho_pow"])
                g = mean + lam * Y + (rho / nb) * delta
            else:
                g = mean + lam * Y + delta / nb
            mean += delta / n
            if stat:
                Q += np.ascontiguousarray(prob.backproject(
                    _weights(prob, cur, idx, second) - _weights(prob, old, idx, second), idx, squared=True)) / n
            R[idx] = cur
            if seen is not None and n_seen < n:
                n_seen += int(nb - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if kap > 0:
            g += kap * (Y - C)
        end_of_pass = False
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
                end_of_pass = True
        t += 1
        # --- the three recurrences
        if acc:
            bt = law.beta()
            if law.wants_restart(g, (mean + lam * Y) if (table and o["restart"] == "sag") else g):
                m[...] = 0.0
            m *= bt
            m += (1 - bt) * g
            law.fed()
        else:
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
        if acc:
            mh = m / (1 - law.bprod) if (law.bias and law.bprod < 1.0) else m
            vh = v / (1 - b2 ** t) if o["bias"] else v
        elif o["bias"]:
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
        if acc:
            eta = lr * law.eta_scale()
            if e > 0:
                step = mh / (den + e)
            else:
                step = np.zeros_like(mh)
                np.divide(mh, den, out=step, where=den > 0)
            if o["gauge"]:
                core.gauge(step)
            law.stepped(step, eta)
            W -= eta * step
        else:
            if e > 0:
                step = lr * mh / (den + e)
            else:
                step = np.zeros_like(mh)
                np.divide(mh, den, out=step, where=den > 0)
                step *= lr
            if o["gauge"]:
                core.gauge(step)
            if th1 > 0:                                # Katyusha's coupling: the step leaves from Y
                Z -= step / th1
                W = Y - step
            else:
                W -= step
        if end_of_pass:
            if auto:
                X = W.copy()
                if Xe is not None:
                    dk = float(np.linalg.norm(X - Xe))
                    if dprev is not None and dprev > 0:
                        theta = th_max * min(1.0, max(0.0, (dk / dprev - 0.5) / 0.4))
                    dprev = dk
                Xe = X
                thetas.append(theta)
            if th_max > 0 or th1 > 0:
                Yp, Yc = Yc, None
            if kap > 0:
                C = W + bo * (W - Wend)
                Wend = W.copy()
            if gam > 0:
                X = W.copy()
                D = X - Xend
                if o["pjump_restart"] and table and float(np.vdot(mean + lam * W, D)) > 0:
                    skipped += 1
                    m[...] = 0.0
                else:
                    W += gam * D
                    jumps += 1
                Xend = X
        if table and t % period == 0:                  # drift control of the running sums, as core.saga_run
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o, "jumps": jumps, "restarts": skipped,
                 "thetas": thetas})
    if acc:
        LAST.update({"restarts": law.restarts, "beta_mean": law.bsum / max(1, law.t), "beta_last": law.bt})
    return W


def _weights(prob, Rb, idx, second):
    """Per-row weights whose squared back-projection is the table statistic: r o r ("fisher") or p o (1 - p)
    ("curv", p = r + e_y: prob.probabilities, no charge). A row never visited (zero table entry) weighs 0 in both:
    r = 0, and p = e_y gives p o (1 - p) = 0."""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)
