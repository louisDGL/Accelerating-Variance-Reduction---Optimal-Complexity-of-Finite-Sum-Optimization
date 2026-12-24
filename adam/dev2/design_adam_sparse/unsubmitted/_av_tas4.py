"""Engine _av_tas4.py (lineage design_adam_sparse, second agent, 23 Dec 2026): the development engine _av_tas3.py
under a new name, frozen for the submission of av_lam_curv. It is the engine _av_tas.py with four more switches for
its replay block, "kappa", "alpha", "score" and "replay_rule" (see the end of this text); with kappa = 1,
alpha = None, score = "grad" and replay_rule = None it performs the arithmetic of _av_tas.py (checked numerically,
work/av_check4.py). The text of _av_tas.py follows: the engine _tas.py of adam_visit with
three additions. No SPEC: not a method file. With the additions switched off ("replay": 0, "cap": None) the loop
performs the arithmetic of _tas.py (checked numerically, see the note of the lineage).

One loop, `run_tas(prob, cfg, seed, rec, opts)`, that keeps Adam's three recurrences

    m_t = beta1 m_{t-1} + (1 - beta1) g_t,
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,
    W_{t+1} = W_t - eta_t * m^_t / (V^_t ** expo + eps)        (entrywise; ^ = bias correction when "bias" is True)

and exposes every change as a switch of `opts` (the SPEC["fixed"] of the method file; a cfg key starting with an
underscore overrides a switch for an ablation). All data access goes through the counted primitives of core.Problem.

Switches inherited from _tas.py (same meaning; "visit2" and "rho_pow", tried and dropped there, are removed)
----------------------------------------------------------------------------------------------------------
est     "minibatch" (plain Adam), "saga" (table estimator), "visit" (table estimator on a permutation with the
        correction weighted by the share u_t of the rows not yet visited in the running pass; order "rr" only).
init    "full" (table filled at W_0, one charged pass) or "zero" (T = 0, no pass charged).
order   "iid" or "rr".
second  "grad" (g o g, Adam), "batch", "fisher" (per-sample second moment of the gradients stored in the table),
        "curv" (Hessian diagonal read off the table, plus lam).
expo, vmax, beta1, beta2, bias, eps, eps_rel, eps_anchor, gauge, sched: as in _tas.py.

Additions
---------
replay  share of the batch (0: off) that is NOT taken from the permutation but drawn independently, with
        replacement, among ALL rows with the law q_i = (1 - theta)/n + theta w_i / sum(w), w_i = |T_i| |x_i| (norm of
        the gradient stored in the table; theta = opts["theta"]; q is recomputed 8 times per permutation pass).
        b2 = round(replay * b) rows are drawn, b1 = b - b2 rows come from the permutation (block B1, drawn among the
        rows U not yet visited by the permutation in the running pass; V = the others; u = |U|/n). The estimator is

            g = Gbar + lam W + (1 - a) (u/|B1|) sum_{i in B1} d_i
                             + (1/b2) sum_{draws i} d_i / (n q_i) * (a if i in U else 1),      a = b2/(|B1| + b2),

        d_i = grad_i(W) - (stored gradient of row i). Given the past, E[g] = grad F(W) exactly: the permutation
        block estimates the part of the correction carried by U, the draws that fall in V estimate the part that
        the visit weight drops, the draws that fall in U give a second unbiased estimate of the first part and the
        two are averaged with the weights (1 - a, a). Every row touched is refreshed in the table. Charged: the
        number of DISTINCT rows touched, at most b per update.
cap     None (off) or a constant c: the step length is  eta_t = min(lr, c * b / Lam_t),
            Lam_t = sum_{k,j} F_kj / (V^_kj ** expo + eps_t)  /  (mean over the seen rows of sum_k |T_ik|),
        F = the table statistic "fisher" at this update. Lam_t is the mean over the rows, weighted by |T_i|, of
        l_i = |T_i|_2^2/|T_i|_1 * x_i^T P_t x_i (P_t the diagonal preconditioner without lr), an upper bound of the
        per-sample smoothness h_i x_i^T P_t x_i up to a constant: what a SAGA-type step must stay below, divided by
        the batch size. Free: it uses the table statistic and the table only. Needs second = "fisher".
trace   True: LAST["trace"] receives [passes, Lam_t, eta_t, root mean V^] twice per pass (diagnostic).
probe   None or a function called before each update of a table method without replay with a dict (W, R, mean,
        idx, pos, n, t): a diagnostic hook (the script work/av_bias.py measures the bias and the variance of the
        estimators with it). It must restore the counters of the problem if it uses charged primitives.

Tuned values are read in cfg: "lr", and "q" or "eps" or "eps_rel" when present (cfg wins over opts).

Switches added by _av_tas2.py
-----------------------------
kappa   weight of the replay draws in the estimator (1: the unbiased estimator above; 0: the draws only refresh
        the table and the estimator is the visit-weighted permutation block of adam_visit on b1 rows):
            g = Gbar + lam W + (1 - kappa a) (u/|B1|) sum_{B1} d_i
                             + kappa (1/b2) sum_{draws i} d_i / (n q_i) * (a if i in U else 1).
        Given the past, E[g] - grad F(W) = -(1 - kappa)(1 - u) c  (c: mean of d_i over the rows already visited).
alpha   None: a = b2/(|B1| + b2) as in _av_tas.py; a number in [0, 1]: a = that number.
score   "grad" (as _av_tas.py) or "curv": the importance score w_i of the replay law (see _score below).
replay_rule  None, or a number rmax: the size of the replay block follows the table. Each time the law q is
        recomputed (8 times per pass),  b2 = round(rmax * b * (1 - neff)),  neff = (sum w)^2 / (n_seen sum w^2)
        over the rows seen so far, w_i = |T_i| |x_i| the norms of the stored gradients; b1 = b - b2 rows come from
        the permutation. neff is the ratio of the second moments of an importance-sampled and of a uniformly
        sampled estimate of sum_i w_i: 1 - neff is the share of the variance that importance sampling can remove,
        so the replay block is large when a few rows carry the stored gradients (mushrooms near its solution)
        and vanishes when the norms are even. The switch "replay" is then ignored. LAST["share"]: mean of b2/b.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

# the documented setting of the switches that IS plain minibatch Adam (adam.py: Kingma and Ba, Algorithm 1)
PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "vmax": False, "eps": 1e-8, "eps_rel": None, "eps_anchor": "running",
         "gauge": False, "sched": "inv", "replay": 0.0, "theta": 0.5, "cap": None, "trace": False, "probe": None,
         "kappa": 1.0, "alpha": None, "replay_rule": None, "score": "grad"}
# the setting that is the study's table_adam.py (Adam(0.7, 0.7) fed by the SAGA table, eps = 0, gauge, cooldown)
TABLE_ADAM = dict(PLAIN, est="saga", init="full", beta1=0.7, beta2=0.7, eps=0.0, gauge=True, sched="geo")
# the setting of adam_visit.py (first agent of the lineage); eps_rel and lr come from cfg
ADAM_VISIT = dict(PLAIN, est="visit", order="rr", second="fisher", beta2=0.99, eps=0.0, gauge=True, sched="geo")

LAST = {}          # diagnostics of the last run of the process
Q_REFRESH = 8      # the importance law of the replay part is recomputed this many times per permutation pass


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
        raise ValueError("second 'fisher'/'curv' read the table: est must be 'saga' or 'visit'")
    if (o["replay"] or o["replay_rule"] is not None) and o["est"] != "visit":
        raise ValueError("'replay' needs est 'visit'")
    if o["cap"] is not None and o["second"] != "fisher":
        raise ValueError("'cap' needs second 'fisher'")
    return o


def run_tas(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, second = o["est"], o["second"]
    b1, b2, eps, expo = float(o["beta1"]), float(o["beta2"]), o["eps"], float(o["expo"])
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    table = est != "minibatch"
    stat = second in ("fisher", "curv")
    cap = None if o["cap"] is None else float(o["cap"])
    probe = o["probe"]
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
    track = table and (cap is not None or bool(o["trace"]))      # the sum of |T| is kept for Lam_t
    rsum = float(np.abs(R).sum()) if track else 0.0
    # --- the replay part of the batch
    dyn = o["replay_rule"] is not None
    nrep = 0 if dyn else (int(round(float(o["replay"]) * b)) if o["replay"] else 0)
    bperm = b - nrep
    share_sum = 0.0
    if dyn:                                              # own permutation stream (blocks of varying size); the
        rmax = float(o["replay_rule"])                   # generator is the one of core.batches
        draw1 = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
        perm, ptr = draw1.permutation(n), 0
    if nrep or dyn:
        theta = float(o["theta"])
        draw2 = np.random.default_rng(np.random.SeedSequence([int(seed), 20261223]))
        rown = np.sqrt(prob.feature_stats()[0])          # row norms: no charge, its time is counted
        visited = np.zeros(n, dtype=bool)
        q_every = max(1, round(n / bperm / Q_REFRESH))
        qlaw = cum = None
    rec.note_memory((n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0)
                    + (3 * n if (nrep or dyn) else 0))
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    tr_every = max(1, round(n / b / 2))
    trace = [] if o["trace"] else None
    stream = core.batches(prob, seed, bperm, o["order"])
    t, pos = 0, 0
    e_first = None
    lam_t = 0.0
    while not rec.stop and rec.room(b):
        if dyn:
            if t % q_every == 0:
                w = _score(prob, R, rown, o["score"])
                sw, sw2 = float(w.sum()), float(np.dot(w, w))
                neff = sw * sw / (n_seen * sw2) if (sw2 > 0 and n_seen > 0) else 1.0
                nrep = min(int(round(rmax * b * (1.0 - min(1.0, neff)))), b - b // 4)   # at least b/4 permutation rows
                qlaw = (1.0 - theta) / n + (theta * w / sw if sw > 0 else np.full(n, theta / n))
                cum = np.cumsum(qlaw)
                cum /= cum[-1]
            idx = perm[ptr:ptr + (b - nrep)]
            ptr += len(idx)
            if ptr >= n:
                perm, ptr = draw1.permutation(n), 0
            share_sum += nrep / b
        else:
            idx = next(stream)
        nb = len(idx)
        if not table:
            cur = prob.residuals(W, idx)
            g = prob.backproject(cur, idx) / nb + lam * W
        elif not nrep and not dyn:
            if probe is not None:
                probe({"W": W, "R": R, "mean": mean, "idx": idx, "pos": pos, "n": n, "t": t})
            cur = prob.residuals(W, idx)
            old = R[idx]
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            if est == "visit":
                rho = (n - pos) / n
                g = mean + lam * W + (rho / nb) * delta
            else:
                g = mean + lam * W + delta / nb
            mean += delta / n
            rows = idx
        else:
            if not dyn and t % q_every == 0:
                w = _score(prob, R, rown, o["score"])
                sw = float(w.sum())
                qlaw = (1.0 - theta) / n + (theta * w / sw if sw > 0 else np.full(n, theta / n))
                cum = np.cumsum(qlaw)
                cum /= cum[-1]
            draws = np.minimum(np.searchsorted(cum, draw2.random(nrep), side="right"), n - 1)
            u = (n - pos) / n
            a = nrep / (nb + nrep) if o["alpha"] is None else float(o["alpha"])
            kap = float(o["kappa"])
            rows, inv = np.unique(np.concatenate([idx, draws]), return_inverse=True)
            coef = np.zeros(len(rows))
            np.add.at(coef, inv[:nb], (1.0 - kap * a) * u / nb)
            cd = kap / (n * qlaw[draws] * max(nrep, 1))
            cd[~visited[draws]] *= a
            np.add.at(coef, inv[nb:], cd)
            cur = prob.residuals(W, rows)
            old = R[rows]
            D = cur - old
            delta = np.ascontiguousarray(prob.backproject(D, rows))
            g = mean + lam * W + np.ascontiguousarray(prob.backproject(D * coef[:, None], rows))
            mean += delta / n
            visited[idx] = True
        if table:
            if stat:
                Q += np.ascontiguousarray(prob.backproject(
                    _weights(prob, cur, rows, second) - _weights(prob, old, rows, second), rows, squared=True)) / n
            if track:
                rsum += float(np.abs(cur).sum() - np.abs(old).sum())
            R[rows] = cur
            if seen is not None and n_seen < n:
                n_seen += int(len(rows) - np.count_nonzero(seen[rows]))
                seen[rows] = True
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
                if nrep or dyn:
                    visited[:] = False
        if o["sched"] == "inv":
            lr = lr0 / (1.0 + t / (n / b))
        else:
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        t += 1
        # --- the three recurrences
        m *= b1
        m += (1 - b1) * g
        v *= b2
        S = None
        if second == "grad":
            v += (1 - b2) * g * g                      # the arithmetic of adam.py and table_adam.py
        elif second == "batch":
            v += (1 - b2) * (np.ascontiguousarray(prob.backproject(cur * cur, rows, squared=True)) / len(rows))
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
        if cap is not None or trace is not None:
            if S is not None and second == "fisher" and rsum > 0 and e > 0:
                lam_t = float((S / (den + e)).sum()) / (rsum / n_seen)
            if cap is not None and lam_t > 0:
                lr = min(lr, cap * b / lam_t)
            if trace is not None and (t - 1) % tr_every == 0:
                trace.append([prob.grads / n, lam_t, lr, float(np.sqrt(vh.mean()))])
        if e > 0:
            step = lr * mh / (den + e)
        else:
            step = np.zeros_like(mh)
            np.divide(mh, den, out=step, where=den > 0)
            step *= lr
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table and t % period == 0:                  # drift control of the running sums, as core.saga_run
            mean[...] = np.ascontiguousarray(prob.full_backproject(R)) / n
            if stat:
                Q[...] = np.ascontiguousarray(
                    prob.full_backproject(_weights(prob, R, None, second), squared=True)) / n
            if track:
                rsum = float(np.abs(R).sum())
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": {k: x for k, x in o.items() if k != "probe"},
                 "trace": trace, "share": share_sum / max(t, 1)})
    return W


def _score(prob, R, rown, score):
    """Importance score of every row for the replay draws, from the table (no charge). "grad": |T_i| |x_i|, the norm
    of the stored gradient. "curv": (h_i + mean h) |x_i|^2 with h_i = 1 - |p_i|^2 at the table point of row i (the
    score of the lineages design_adam_curv and sampling: a bound of the per-sample curvature plus its mean)."""
    if score == "grad":
        return np.sqrt(np.einsum("ij,ij->i", R, R)) * rown
    P = prob.probabilities(R)
    h = 1.0 - np.einsum("ij,ij->i", P, P)
    return (h + h.mean()) * rown * rown


def _weights(prob, Rb, idx, second):
    """Per-row weights whose squared back-projection is the table statistic: r o r ("fisher") or p o (1 - p)
    ("curv", p = r + e_y: prob.probabilities, no charge). A row never visited (zero table entry) weighs 0 in both:
    r = 0, and p = e_y gives p o (1 - p) = 0."""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)
