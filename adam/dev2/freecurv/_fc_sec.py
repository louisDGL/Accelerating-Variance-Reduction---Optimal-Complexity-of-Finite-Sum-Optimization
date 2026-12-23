"""Engine of the lineage freecurv (no SPEC: not a method file): curvature at zero matrix passes inside Adam.

The loop, the switches est/init/order/second("grad","batch","fisher","curv")/expo/vmax/eps/eps_rel/gauge/sched and
their arithmetic are those of the engine _tas.py of the agent design_adam_sparse (adam_visit), copied here so that
this file stands alone; what this lineage adds is marked "freecurv":

  (1) second = "secmat": a SECANT-FED SECOND MOMENT kept as a matrix, at no matrix pass (dense data, small K d);
  (2) accel: the wrapper _fc_accel.GradAnderson (Anderson acceleration on window averages, no gradient cost).

Adam's three recurrences, as kept by run_fc:
    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    V_t = beta2 V_{t-1} + (1 - beta2) S_t
    W_{t+1} = W_t - eta_t P(V_t) m^_t

(1) second = "secmat" (freecurv). A table-fed estimator computes at every update, for its batch B_t,
        y_t = (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T          (the table correction: K x d, free)
    which is a secant observation: T_i was stored at an earlier iterate W_{t_i}, so y_t ~ H_{B_t} s_t with H_B the
    Hessian of the data term on the batch and s_t = W_t - Wc_t, Wc_t the centroid of the iterates at which the
    batch's entries were stored. Under reshuffling Wc_t is, up to O(1/sqrt|B|), the mean iterate of the previous
    pass (W_0 during the first pass when the table was filled at W_0): no memory per row is needed.
    Over the draw of the batch, Cov(y_t) = (1/|B|) Cov_i(H_i s_t) and E[y_t^T s_t] = s_t^T H s_t. For softmax
    regression H_i s = (x_i x_i^T) weighted by the class curvature, so
        |B| Cov(y_t) / (s^T H s) = (1/n) sum_i w_i H_i-like terms,  w_i = the share of row i in the secant energy,
    a Hessian whose rows are reweighted by their own curvature along the trajectory. It has the units and the
    off-diagonal structure of the Hessian, it does not vanish at the solution (numerator and denominator both
    scale with |s|^2), and it costs no data access beyond the gradients already charged.
        S_t = |B_t| vec(y_t) vec(y_t)^T                     (rank one per update)
        V_t = beta2 V_{t-1} + (1 - beta2) S_t               (Adam's second recurrence, matrix shape)
        mu_t = beta2 mu_{t-1} + (1 - beta2) y_t,   sigma_t = beta2 sigma_{t-1} + (1 - beta2) <y_t, s_t>
        C_t = V^_t - b mu^_t mu^_t^T                        (centred: removes the rank-one mean part H s s^T H)
        P(V_t) = ( C_t / sigma^_t + (lam + delta_t) I )^{-1},   delta_t = eps_rel * tr(C_t / sigma^_t)
    The damping is at the level of the TRACE (an upper bound of the largest eigenvalue), not of the mean
    eigenvalue: the statistic sees a row only through its projection on the trajectory, so whole directions of
    large curvature can be missing from it, and in those the step must stay a safe gradient step (the first
    version divided the trace by the number of directions held and diverged within 1.5 passes on 6 datasets of
    7: note, Section 6). What the matrix then buys is a deflation of the top of the spectrum. Shape: one D x D matrix with D = K d when K d <= FULL_MAX, else one d x d block per class
    (the diagonal blocks of the same matrix). beta2 = 1 - b/(mem_passes n): a memory of mem_passes passes.
    The inverse is refreshed 8 times per pass (and at the secant updates 1, 2, 4, 8, ...), used stale in between.
    Before the KMIN-th secant update (8 updates) the step is a gradient step m/L_mean,
    L_mean = 0.5 mean|x_i|^2 + lam (feature_stats: free).
    Needs est in ("saga", "visit"), order "rr"; init "full" gives secant pairs from the second update on.

(2) accel (freecurv): see _fc_accel.py. opts["accel"] = None or {"win", "mem", "reg", "cmax", "start"}.

A cfg key starting with an underscore overrides a switch (ablations), as in _wcs.py and _tas.py.
PLAIN below is plain minibatch Adam (adam.py): check in work/check_fc.py (copied to adam/dev2/freecurv/).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _fc_accel  # noqa: E402

KMIN = 8               # secant updates before the first inverse (gradient steps m/L_mean until then)
FULL_MAX = 1300        # largest K d kept as one full matrix (protein: 1068); above: one d x d block per class

PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "vmax": False, "eps": 1e-8, "eps_rel": None, "eps_anchor": "running",
         "gauge": False, "sched": "inv", "rho_pow": 1.0, "accel": None, "mem_passes": 2.0, "center": True}

LAST = {}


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
    if o["est"] == "visit" and o["order"] != "rr":
        raise ValueError("est 'visit' needs order 'rr'")
    if o["est"] == "minibatch" and o["second"] in ("fisher", "curv", "secmat"):
        raise ValueError("second 'fisher'/'curv'/'secmat' read the table: est must be 'saga' or 'visit'")
    if o["second"] == "secmat" and o["order"] != "rr":
        raise ValueError("second 'secmat' needs order 'rr' (the centroid of the stored iterates)")
    return o


def _weights(prob, Rb, idx, second):
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)


def run_fc(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    table = est != "minibatch"
    stat = second in ("fisher", "curv")
    secmat = second == "secmat"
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
    extra = (n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0)
    # ---------------------------------------------------------------- freecurv: secant matrix second moment
    if secmat:
        if prob.sparse:
            raise ValueError("second 'secmat' keeps a dense matrix: dense data only")
        full = K * d <= FULL_MAX
        Gn, D = (1, K * d) if full else (K, d)
        if D > FULL_MAX:
            raise ValueError("second 'secmat': d too large for a dense block")
        b2 = 1.0 - b / (float(o["mem_passes"]) * n)
        V2 = np.zeros((Gn, D, D))
        mu = np.zeros((Gn, D))
        sig, ksec, Pinv, y_prev = 0.0, 0, None, None
        L_mean = 0.5 * float(prob.feature_stats()[0].mean()) + lam
        refresh = max(1, round(n / b / 8.0))
        Wsum, rows_pass = np.zeros_like(W), 0.0
        Wc = W.copy() if o["init"] == "full" else None       # centroid of the iterates stored in the table
        extra += Gn * D * D * 2 + Gn * D + 2 * K * d
    acc = None
    if o["accel"]:
        a = o["accel"]
        acc = _fc_accel.GradAnderson(n, b, win=a.get("win", 0.25), mem=a.get("mem", 6), reg=a.get("reg", 1e-3),
                                     cmax=a.get("cmax", 30.0), start=a.get("start", 2.0),
                                     restart=a.get("restart", False), guard=a.get("guard", False), slow=a.get("slow"))
        acc_resid = a.get("resid", "step")
        extra += 2 * int(a.get("mem", 6)) * K * d + 2 * K * d
    rec.note_memory(extra)
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    stream = core.batches(prob, seed, b, o["order"])
    t, pos, e_first = 0, 0, None
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if not table:
            g = prob.backproject(cur, idx) / nb + lam * W
        else:
            old = R[idx]
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            if est == "visit":
                rho = (n - pos) / n
                if o["rho_pow"] != 1.0:
                    rho = rho ** float(o["rho_pow"])
                g = mean + lam * W + (rho / nb) * delta
            else:
                g = mean + lam * W + delta / nb
            if secmat:                                                   # freecurv: feed the secant statistics
                if Wc is not None:
                    s = W - Wc
                    ys = float(np.vdot(delta, s)) / nb
                    if ys > 0.0 or ksec > 0:
                        yv = (delta / nb).reshape(Gn, D)
                        if o["center"] == "diff":
                            # S_t = (|B|/2) (y_t - y_{t-1}) (y_t - y_{t-1})^T: the two batches are disjoint draws,
                            # the mean part H s cancels up to one step: no auxiliary mean, no drift of the mean
                            if y_prev is not None:
                                dy = yv - y_prev
                                V2 *= b2
                                V2 += ((1 - b2) * 0.5 * nb) * (dy[:, :, None] * dy[:, None, :])
                                sig = b2 * sig + (1 - b2) * ys
                                ksec += 1
                            y_prev = yv.copy()
                        else:
                            V2 *= b2
                            V2 += ((1 - b2) * nb) * (yv[:, :, None] * yv[:, None, :])
                            mu *= b2
                            mu += (1 - b2) * yv
                            sig = b2 * sig + (1 - b2) * ys
                            ksec += 1
                Wsum += nb * W
                rows_pass += nb
            mean += delta / n
            if stat:
                Q += np.ascontiguousarray(prob.backproject(
                    _weights(prob, cur, idx, second) - _weights(prob, old, idx, second), idx, squared=True)) / n
            R[idx] = cur
            if seen is not None and n_seen < n:
                n_seen += int(nb - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
                if secmat:
                    Wc = Wsum / rows_pass
                    Wsum, rows_pass = np.zeros_like(W), 0.0
        if o["sched"] == "inv":
            lr = lr0 / (1.0 + t / (n / b))
        else:
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        t += 1
        # --- the three recurrences
        m *= b1
        m += (1 - b1) * g
        if secmat:
            mh = m / (1 - b1 ** t) if o["bias"] else m
            # no metric before KMIN secant updates: a centred second moment of one sample is zero (the first
            # version built the inverse at the first update, i.e. a step m/lam: every run exploded there)
            if ksec >= KMIN and sig > 0.0 and (Pinv is None or ksec % refresh == 0 or (ksec & (ksec - 1)) == 0):
                c2 = 1.0 - b2 ** ksec
                C = V2 / c2
                if o["center"] is True or o["center"] == "mean":
                    mh_y = mu / c2
                    C = C - b * (mh_y[:, :, None] * mh_y[:, None, :])
                C /= (sig / c2)
                tr = float(np.trace(C, axis1=1, axis2=2).sum())
                dmp = lam + float(o["eps_rel"]) * tr
                C[:, np.arange(D), np.arange(D)] += dmp
                if expo == 1.0:
                    Pinv = np.linalg.inv(C)
                else:                               # (C/sigma + damping)^(-expo) by an eigendecomposition
                    ew, eU = np.linalg.eigh(C)
                    Pinv = np.einsum("gij,gj,gkj->gik", eU, np.maximum(ew, dmp) ** (-expo), eU)
            if Pinv is None:
                step = (lr / L_mean) * mh
            else:
                step = lr * np.einsum("gij,gj->gi", Pinv, mh.reshape(Gn, D)).reshape(K, d)
        else:
            v *= b2
            if second == "grad":
                v += (1 - b2) * g * g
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
                np.maximum(vmax, vh, out=vmax)
                vh = vmax
            den = np.sqrt(vh) if expo == 0.5 else (vh if expo == 1.0 else vh ** expo)
            if o["eps_rel"] is not None:
                if o["eps_anchor"] == "first":
                    if e_first is None:
                        e_first = float(o["eps_rel"]) * float(vh.mean()) ** expo
                    e = e_first
                else:
                    pos_v = vh[vh > 0]
                    e = float(o["eps_rel"]) * (float(pos_v.mean()) ** expo if pos_v.size else 0.0)
            else:
                e = float(eps)
            if e > 0:
                step = lr * mh / (den + e)
            else:
                step = np.zeros_like(mh)
                np.divide(mh, den, out=step, where=den > 0)
                step *= lr
        if o["gauge"]:
            core.gauge(step)
        if acc is not None:                                              # freecurv: acceleration wrapper
            jump = acc.observe(W, step if acc_resid == "step" else g, nb)
            W -= step
            if jump is not None:
                W += jump
        else:
            W -= step
        if table and t % period == 0:
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o})
    if acc is not None:
        LAST.update({"jumps": acc.jumps, "skips": acc.skips, "undone": acc.undone, "fast": acc.fast,
                     "last_c": None if acc.last_c is None else [float(x) for x in acc.last_c]})
    if secmat:
        LAST.update({"ksec": ksec, "sig": sig})
    return W
