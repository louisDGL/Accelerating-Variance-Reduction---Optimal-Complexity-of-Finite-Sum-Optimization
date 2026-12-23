"""Engine of the table-fed moment laws of the lineage zoo_momentum (no SPEC: not a method file).

It is the loop of _tas.py (engine of `adam_visit`, written by the agent design_adam_sparse; copied from the
submission of `adam_visit` in the shared evaluation folder), extended by switches that change only the moment laws:
the estimator g_t (SAGA table with visit weights), the batches, the table second moment S_t, eps_t, the gauge and the
schedule are those of _tas.run_tas. With every new switch at its neutral value the iterates are those of
_tas.run_tas to the last bit (checked numerically: work/check_tv.py of the private copy).

New switches (in opts, overridable from cfg with a leading underscore, as in _tas):
law1     what the step multiplies
         "adam"      mhat (Adam; neutral)
         "nesterov"  NAdam's Nesterov form with constant mu = beta1 (Dozat 2015, Algorithm 8, page 3, with
                     mu_t = mu): mbar = (1 - beta1) g / (1 - beta1^t) + beta1 m / (1 - beta1^(t+1))
         "adan"      Adan's extrapolation (Xie et al., Algorithm 1): d = mhat + (1 - b2a) vhat, with
                     v = (1 - b2a) v + b2a (g_t - g_{t-1}) (the estimator's difference), b2a = adan_b2 (paper: 0.08,
                     weight of the new term), vhat = v / (1 - (1 - b2a)^t)
         "ademamix"  AdEMAMix's slow average (Pagliardini et al., Algorithm 1): d = mhat + alpha(t) m2, m2 the
                     slow EMA of g with beta3(t) (the paper's two schedulers, T = the budget 100 n / b updates,
                     beta3 = ademamix_b3, alpha = ademamix_alpha, b_start = beta1)
order1   "adam" (neutral) or "adopt": ADOPT's ordering (Taniguchi et al., Algorithm 1): the first moment averages
         the NORMALISED estimator, m = beta1 m + (1 - beta1) g / (V^_{t-1}^expo + eps_{t-1}), with the V of the
         previous update (at the first update: the present S, as ADOPT takes v_0 = g_0^2), and the step is
         lr * mhat (bias-corrected); V is updated after the step.
second   adds to the values of _tas:
         "belief"    S_t = (g_t - m_t)^2 (AdaBelief's centred second moment on the estimator, plus nothing)
         "fisher_c"  the table Fisher of _tas ("fisher") CENTRED: (1/n_seen) sum_seen G_i^2 - ((1/n_seen) sum_seen
                     G_i)^2, G_i = T_i x_i^T (per-sample variance instead of second moment), clipped at 0 -- the
                     table analogue of AdaBelief's centring
vmax     (as in _tas) AMSGrad's maximum.

Labels (protocol A5.1, A6.1): law1 "adam" with order1 "adam" keeps the three recurrences (second "belief" or
"fisher_c" and vmax change S_t or how V enters: strict); law1 "nesterov", "adan", "ademamix" and order1 "adopt"
leave the step W_{t+1} = W_t - eta P(V_t) m_t: broad.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402

NEW = {"law1": "adam", "order1": "adam", "adan_b2": 0.08, "ademamix_b3": 0.9999, "ademamix_alpha": 8.0}

LAST = {}


def options(opts, cfg):
    base = dict(NEW)
    base.update(opts)
    plain_keys = {k: v for k, v in base.items() if k not in NEW}
    o = _tas.options(plain_keys, {k: v for k, v in cfg.items() if not (k.startswith("_") and k[1:] in NEW)})
    for k in NEW:
        o[k] = base[k]
    for k, v in cfg.items():
        if k.startswith("_") and k[1:] in NEW:
            o[k[1:]] = v
    return o


def run_tv(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    law1, order1 = o["law1"], o["order1"]
    table = est != "minibatch"
    stat = second in ("fisher", "curv", "fisher_c")
    qsec = "fisher" if second == "fisher_c" else second
    W = np.zeros((K, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    vmax = np.zeros_like(W) if o["vmax"] else None
    extra = 0
    if law1 == "adan":
        va, gprev = np.zeros_like(W), None
        extra += 2 * K * d
    if law1 == "ademamix":
        m2 = np.zeros_like(W)
        extra += K * d
        T_total = 100.0 * n / b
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
            Q = (np.ascontiguousarray(prob.full_backproject(_tas._weights(prob, R, None, qsec), squared=True)) / n
                 if o["init"] == "full" else np.zeros((K, d)))
    rec.note_memory((n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0)
                    + extra)
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    stream = core.batches(prob, seed, b, o["order"])
    t, pos, e_first = 0, 0, None
    den_prev = e_prev = None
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
            elif est == "saga":
                g = mean + lam * W + delta / nb
            else:
                raise ValueError("est " + est)
            mean += delta / n
            if stat:
                Q += np.ascontiguousarray(prob.backproject(
                    _tas._weights(prob, cur, idx, qsec) - _tas._weights(prob, old, idx, qsec), idx, squared=True)) / n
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
        # --- the statistic S_t
        if second == "grad":
            S = None
        elif second == "batch":
            S = np.ascontiguousarray(prob.backproject(cur * cur, idx, squared=True)) / nb
        elif second == "belief":
            S = None
        else:
            S = Q * (n / n_seen)
            if second == "curv":
                S = S + lam
            elif second == "fisher_c":
                mu_s = mean * (n / n_seen)
                S = np.maximum(S - mu_s * mu_s, 0.0)
        # --- first moment (ADOPT ordering: normalised by the previous V)
        if order1 == "adopt":
            if den_prev is None:                      # first update: V_0 = the present statistic (ADOPT's v_0)
                S0 = g * g if S is None else S
                den_prev = np.sqrt(S0) if expo == 0.5 else S0 ** expo
                pos_v = S0[S0 > 0]
                e_prev = (float(o["eps_rel"]) * (float(pos_v.mean()) ** expo if pos_v.size else 0.0)
                          if o["eps_rel"] is not None else float(eps))
            gn = np.zeros_like(g)
            if e_prev > 0:
                gn = g / (den_prev + e_prev)
            else:
                np.divide(g, den_prev, out=gn, where=den_prev > 0)
            m *= b1
            m += (1 - b1) * gn
        else:
            m *= b1
            m += (1 - b1) * g
        # --- second moment
        v *= b2
        if second == "grad":
            v += (1 - b2) * g * g
        elif second == "belief":
            dl = g - m
            v += (1 - b2) * dl * dl
        else:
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
        # --- the direction
        if order1 == "adopt":
            step = lr * mh
            den_prev, e_prev = den, e
        else:
            if law1 == "adam":
                dirn = mh
            elif law1 == "nesterov":
                dirn = (1 - b1) * g / (1 - b1 ** t) + b1 * m / (1 - b1 ** (t + 1))
            elif law1 == "adan":
                ba = float(o["adan_b2"])
                if gprev is None:
                    gprev = g.copy()
                va *= (1 - ba)
                va += ba * (g - gprev)
                gprev[...] = g
                dirn = mh + (1 - ba) * (va / (1 - (1 - ba) ** t))
            elif law1 == "ademamix":
                frac = min(t / T_total, 1.0)
                b3, al = float(o["ademamix_b3"]), float(o["ademamix_alpha"])
                lb3, lbs = math.log(b3), math.log(b1)
                b3t = min(math.exp(lbs * lb3 / ((1 - frac) * lb3 + frac * lbs)), b3)
                m2 *= b3t
                m2 += (1 - b3t) * g
                dirn = mh + min(t * al / T_total, al) * m2
            else:
                raise ValueError("law1 " + law1)
            if e > 0:
                step = lr * dirn / (den + e)
            else:
                step = np.zeros_like(dirn)
                np.divide(dirn, den, out=step, where=den > 0)
                step *= lr
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table and t % period == 0:
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_tas._weights(prob, R, None, qsec), squared=True)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o})
    return W
