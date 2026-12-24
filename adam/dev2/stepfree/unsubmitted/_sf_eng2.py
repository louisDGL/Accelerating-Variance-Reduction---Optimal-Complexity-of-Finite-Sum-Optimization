"""Engine of the lineage stepfree, SECOND VERSION (file _sf_eng2.py: _sf_eng.py is frozen as submitted at 23:18;
added here: the switches row_pm and row_unseen of the law "row"). Engine of the lineage stepfree (second round of the Adam study, 23 Dec 2026): table-fed Adam with a step law
that has no tuned step. Not a method file.

The loop is the loop of the engine _tas.py of the agent design_adam_sparse (adam/dev2/design_adam_sparse/_tas.py:
Adam's three recurrences, the table estimator with visit weights, the second moment read off the table), with the
same switches and the same arithmetic, to which this file adds the switch `law`:

    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    V_t = beta2 V_{t-1} + (1 - beta2) S_t
    W_{t+1} = W_t - eta_t * gauge( m^_t / (V^_t ** expo + eps_t) )

law   "const"  eta_t = lr * schedule(t)               (cfg["lr"]; Adam's, and adam_visit's)
      "curv"   eta_t = c * schedule(t) / lam_t          (cfg["c"]; lam_t from _sf_law.CurvatureLaw: the largest
               eigenvalue of P_t H_batch(W_t), P_t = 1/(V^_t ** expo + eps_t), tracked by one charged
               Hessian-vector product on the batch every law_every updates, law_warm products at the first update)
law_every, law_warm, law_smooth, law_kind ("rq" Rayleigh quotient, "nr" norm growth): see _sf_law.py.
probe  True (diagnostic only): the tracker runs and is charged but the step stays "const"; trace in LAST.
est, init, order, second, expo, beta1, beta2, bias, eps, eps_rel, gauge, sched ("inv", "geo"), rho_pow: as _tas.py.

PLAIN below is plain minibatch Adam (adam/bench/methods/adam.py) to the last bit (work/check_sf.py).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import core  # noqa: E402
import _sf_law2 as _sf_law  # noqa: E402

PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "eps": 1e-8, "eps_rel": None, "gauge": False, "sched": "inv", "rho_pow": 1.0,
         "law": "const", "law_every": 8, "law_warm": 6, "law_smooth": 0.8, "law_kind": "rq", "probe": False, "vstat": False,
         "snr_target": 1.0, "snr_gain": 2.0, "snr_mem": 0.95, "snr_start": "early", "snr_cmax": None, "snr_c0": 0.4,
         "snr_guard": True, "law_track": True,
         "row_c1": 4.0, "row_c2": 0.3, "row_q": 1.0, "row_every": 0.125, "row_boost": 1.0, "row_trace": False, "row_energy": True,
         "row_pm": "energy", "row_unseen": 1.0}
# adam_visit of design_adam_sparse (its FIXED), constant step
VISIT = dict(PLAIN, est="visit", order="rr", second="fisher", beta2=0.99, eps=0.0, gauge=True, sched="geo")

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
    if o["est"] == "minibatch" and o["second"] in ("fisher", "curv"):
        raise ValueError("second 'fisher'/'curv' read the table")
    return o


def _weights(prob, Rb, idx, second):
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)


def run(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    use_law = o["law"] == "curv"
    use_snr = o["law"] == "snr"
    use_row = o["law"] == "row"
    for k in ("snr_target", "snr_c0", "snr_gain", "snr_cmax", "row_c1", "row_c2", "row_q", "row_boost"):
        if k in cfg:
            o[k] = cfg[k]
    lr0 = float(cfg["c"]) if use_law else (float(cfg.get("c", 1.0)) if (use_snr or use_row) else float(cfg["lr"]))
    q = float(cfg.get("q", 1.0))
    table = est != "minibatch"
    stat = second in ("fisher", "curv")
    W = np.zeros((K, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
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
    law = None
    snr = None
    rowlaw = None
    if use_row:
        rowlaw = _sf_law.RowLaw(prob, every=max(1, int(round(float(o["row_every"]) * n / b))), q=float(o["row_q"]),
                                trace_bound=bool(o["row_trace"]))
    if use_law or use_snr or use_row or o["probe"]:
        law = _sf_law.CurvatureLaw(prob, seed, every=o["law_every"], warm=o["law_warm"], smooth=o["law_smooth"],
                                   kind=o["law_kind"], gauge=bool(o["gauge"]))
    rec.note_memory((n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0)
                    + (2 * K * d if law is not None else 0))
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    stream = core.batches(prob, seed, b, o["order"])
    t, pos = 0, 0
    trace, vtrace = [], []
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if not table:
            g = prob.backproject(cur, idx) / nb + lam * W
        else:
            old = R[idx]
            dres = cur - old
            delta = np.ascontiguousarray(prob.backproject(dres, idx))
            rho = 1.0
            if est == "visit":
                rho = (n - pos) / n
                if o["rho_pow"] != 1.0:
                    rho = rho ** float(o["rho_pow"])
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
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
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
        den = np.sqrt(vh) if expo == 0.5 else (vh if expo == 1.0 else vh ** expo)
        if o["eps_rel"] is not None:
            pos_v = vh[vh > 0]
            e = float(o["eps_rel"]) * (float(pos_v.mean()) ** expo if pos_v.size else 0.0)
        else:
            e = float(eps)
        if law is not None and e > 0 and (law.due(t - 1) if (o["law_track"] or t == 1) else False) and rec.room(nb * (law.warm if t == 1 else 1)):
            pinv = den + e
            lam_t = law.update(t - 1, W, idx, cur, lambda Y: Y / pinv, lambda Z: Z * pinv)
            trace.append((prob.grads / n, law.rq, law.nr, law.value("rq"), law.value("nr"), lr))
        if o["vstat"] and table and e > 0:
            pd = 1.0 / (den + e)
            s2 = rho * rho * _sf_law.batch_variance(prob, dres, delta, idx, pd)
            vtrace.append((prob.grads / n, s2, float(np.vdot(mh * pd, mh)), float(np.vdot(g * pd, g)), lr))
        if use_law:
            lam_t = law.value()
            lr = lr / lam_t if lam_t else 0.0
        if use_row:
            lam_t = law.value()
            pd = 1.0 / (den + e)
            pm = rowlaw.pmean_weighted(pd, Q) if (o["row_pm"] == "fisher" and Q is not None) else None
            if pm is None:
                pm = rowlaw.pmean(pd, bool(o["row_energy"]))
            Lrow = rowlaw.value(t - 1, R, seen, float(o["row_unseen"])) * pm
            lr = lr / (lam_t / float(o["row_c1"]) + Lrow / (float(o["row_c2"]) * b))
            if float(o["row_boost"]) > 1.0:
                pd = 1.0 / (den + e)
                if snr is None:
                    snr = _sf_law.SnrLaw(n, b, b1, 1.0, target=o["snr_target"], gain=o["snr_gain"], mem=o["snr_mem"],
                                         guard=False, lo=1.0, hi=float(o["row_boost"]))
                s2 = rho * rho * _sf_law.batch_variance(prob, dres, delta, idx, pd)
                lr = lr * snr.step(s2, float(np.vdot(mh * pd, mh)))
            if t % 16 == 0:
                vtrace.append((prob.grads / n, lr, lam_t, Lrow))
        if use_snr:
            pd = 1.0 / (den + e)
            lam_t = law.value()
            if snr is None:
                snr = _sf_law.SnrLaw(n, b, b1, float(o["snr_c0"]) / lam_t, target=o["snr_target"], gain=o["snr_gain"],
                                     mem=o["snr_mem"], cmax=o["snr_cmax"], guard=bool(o["snr_guard"]))
            dloss = None
            if n_seen >= n and t > n / b:
                Pn, Po = prob.probabilities(cur, idx), prob.probabilities(old, idx)
                dloss = float(np.mean(np.log(np.maximum((Po * (Po - old)).sum(axis=1), 1e-300))
                                      - np.log(np.maximum((Pn * (Pn - cur)).sum(axis=1), 1e-300))))
            s2 = rho * rho * _sf_law.batch_variance(prob, dres, delta, idx, pd)
            lr = lr * snr.step(s2, float(np.vdot(mh * pd, mh)), lam_hat=lam_t, dloss=dloss,
                               active=(o["snr_start"] == "early" or t > n / b))
            if t % 16 == 0:
                vtrace.append((prob.grads / n, lr, snr.snr, lam_t, snr.D))
        if e > 0:
            step = lr * mh / (den + e)
        else:
            step = np.zeros_like(mh)
            np.divide(mh, den, out=step, where=den > 0)
            step *= lr
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table and t % period == 0:
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o, "trace": trace, "vtrace": vtrace})
    return W
