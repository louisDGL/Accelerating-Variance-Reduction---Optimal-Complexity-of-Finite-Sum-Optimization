"""_zv_est2: _zv_est.py (immutable since its submission with zv_vi) plus one switch, "clip": None, or a radius
rho_0; the step S (after the gauge projection) is shortened to the length rho_0 when
sqrt(sum_{k,j} S_kj^2 s_j^2) > rho_0, s_j the root mean square of feature j (prob.feature_stats, no charge): the
root-mean-square change of the logits over the rows if the features were uncorrelated (the diagonal of the
clipping norm of adam_curv_psi, whose radius 1 is used). Everything else is _zv_est.py, whose text follows.

Engine of the lineage zoo_vr (second round of the Adam study): which variance-reduced estimator should feed Adam,
everything else held fixed. Not a method file (no SPEC). Development code (protocol, Amendments 4 to 6).

The step, the second moment and their constants are those of `adam_visit` (lineage design_adam_sparse, engine
`_tas.py`, read on 23 Dec 2026; this engine re-implements its loop and checks that est="visit" gives the iterates
of adam_visit to the last bit, see work/check_zv.py):

    m_t = beta1 m_{t-1} + (1 - beta1) g_t                              beta1 = 0.9
    V_t = beta2 V_{t-1} + (1 - beta2) S_t                              beta2 = 0.99
    S_t = (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)            per-sample second moment of the stored rows
    W_{t+1} = W_t - lr gauge( m^_t / (sqrt(V^_t) + eps_t) ),  eps_t = eps_rel sqrt(mean of V^_t over V^_t > 0)

Only g_t changes with the switch `est` (and with it the batch law and what is charged):

  "visit"    reshuffled batches (a fresh permutation per pass), table T of residuals starting at ZERO, correction
             weighted by the share of rows not yet visited in the pass (adam_visit):
                 g = Gbar + lam W + rho (1/|B|) sum_B (r_i(W) - T_i) x_i,   rho = (n - visited before B)/n.
             Charged |B| per update.
  "saga_rr0" the same with rho = 1 (plain SAGA correction under reshuffling, zero table; rung tas_fr0 of the
             lineage design_adam_sparse).
  "sag"      the same with rho = |B|/n: g = (table mean after the refresh) + lam W (SAG's average under
             reshuffling, zero table).
  "avrg"     reshuffled batches, zero table, the table mean FROZEN at the start of each pass:
                 g = M_pass + lam W + (1/|B|) sum_B (r_i(W) - T_i) x_i,     M_pass = Gbar at the start of the pass.
             Under a permutation T_i is the value of the previous pass for every row of B, so the estimator is
             unbiased over the permutation (not conditionally). This is the structure of AVRG (Ying, Yuan and Sayed,
             arXiv:1708.01383: only the abstract was opened, the body NOT read; the name is a pointer, not a claim
             of fidelity). In the first pass M = 0 and T = 0: g is the minibatch gradient (plain Adam).
  "saga"     independent batches (the common stream), table filled at W_0 (one pass charged), rho = 1: the
             estimator of core.saga_run / table_adam (rung tas_fi).
  "lsvrg"    loopless SVRG with the residuals of the reference point stored (as lsvrg_sr.py): independent batches,
                 g = grad F(w) + lam (W - w) ... written on the data term:  g = Gw + lam W + (1/|B|) sum_B
                 (r_i(W) - Rw_i) x_i,  Gw = Rw^T X / n,
             the reference w moved to the present iterate with probability |B|/n after an update (n charged, and
             the first reference at W_0, n charged). Charged |B| per update plus n per refresh.
  "page"     PAGE (Li, Bao, Zhang, Richtarik 2021; loopless SARAH): independent batches; with probability
             p = |B|/(n + |B|) the full gradient at W (n charged), otherwise
                 g_t = g_{t-1} + (1/|B|) sum_B (r_i(W_t) - r_i(W_{t-1})) x_i + lam (W_t - W_{t-1})
             (2|B| charged: the residuals of the batch at both iterates). g_0 = full gradient at W_0 (n charged).
  "storm"    STORM-type recursive momentum in the form of MARS with gamma = 1 (independent batches):
                 c_t = gB(W_t) + gamma beta1/(1 - beta1) (gB(W_t) - gB(W_{t-1})),  gB = minibatch gradient of F
             fed to m_t in place of g_t; with gamma = 1 the recursion of m is exactly STORM's
             d_t = gB(W_t) + beta1 (d_{t-1} - gB(W_{t-1})) up to the bias correction. 2|B| charged per update.
             `storm_gamma` (fixed switch) sets gamma (1: STORM).

For the estimators without a table of their own ("lsvrg", "page", "storm") the second moment S_t is read from a
table T_V that holds the residuals of each row at the last iterate where the method computed them (the batch rows
at W_t, and every row at a full-gradient refresh): the same statistic as for the table estimators, n K more floats
(noted in the memory). For "lsvrg" the residuals of the reference point are NOT used for S_t.

All data access goes through the counted primitives of core.Problem; the squared back-projection is not charged
(README Section 1: "the second half of the same gradients").
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BASE = {"est": "visit", "beta1": 0.9, "beta2": 0.99, "bias": True, "expo": 0.5, "eps": 0.0, "eps_rel": 1.0,
        "gauge": True, "storm_gamma": 1.0, "page_p": None, "lsvrg_p": None, "second": "fisher", "sched": "const", "bv_frac": 0.125,
        "imp_share": 0.5, "law_floor": 0.1, "law_lip": 1.0, "imp_rule": "psi", "clip": None}
# the documented setting of the switches that IS plain minibatch Adam (adam/bench/methods/adam.py), checked by
# work/check_zv.py: minibatch gradient on the common stream, S_t = g_t o g_t, eps = 1e-8, no gauge, lr/(1 + t b/n)
PLAIN = dict(BASE, est="minibatch", beta2=0.999, eps=1e-8, eps_rel=None, gauge=False, second="grad", sched="inv")

TABLE_EST = ("visit", "saga_rr0", "sag", "avrg", "saga", "visit_lin", "visit_u", "visit_imp", "visit_ir")
RR_EST = ("visit", "saga_rr0", "sag", "avrg", "visit_lin", "visit_u", "visit_imp", "visit_ir")
LAST = {}


def options(opts, cfg):
    o = dict(BASE)
    o.update(opts)
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in o:
                raise ValueError(f"unknown switch {k}")
            o[k[1:]] = v
    if "eps_rel" in cfg:
        o["eps_rel"] = cfg["eps_rel"]
    if o["est"] == "minibatch" and o["second"] != "grad":
        raise ValueError("est 'minibatch' has no table: second must be 'grad'")
    return o


def run_est(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est = o["est"]
    b1, b2, expo = float(o["beta1"]), float(o["beta2"]), float(o["expo"])
    lr = float(cfg["lr"])
    W = np.zeros((K, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    table = est in TABLE_EST
    order = "rr" if est in RR_EST else "iid"
    # T: the table of the estimator (table estimators) or the table T_V read by the second moment only (others)
    T = np.zeros((n, K))
    seen = np.zeros(n, dtype=bool)
    n_seen = 0
    Q = np.zeros((K, d))                 # sum_{i seen} (T_i o T_i)^T (x_i o x_i) / n
    mean = np.zeros((K, d))              # T^T X / n (table estimators)
    extra = 0
    if est == "saga":                    # table filled at W_0, one pass charged (core.saga_run)
        T = prob.full_residuals(W)
        mean = np.ascontiguousarray(prob.full_backproject(T)) / n
        Q = np.ascontiguousarray(prob.full_backproject(T * T, squared=True)) / n
        seen[:] = True
        n_seen = n
    Rw = Gw = None
    dprev = None
    if est in ("lsvrg", "page"):         # first full gradient at W_0 (n charged); fills T_V as well
        R0 = prob.full_residuals(W)
        G0 = np.ascontiguousarray(prob.full_backproject(R0)) / n
        T = R0.copy()
        Q = np.ascontiguousarray(prob.full_backproject(T * T, squared=True)) / n
        seen[:] = True
        n_seen = n
        if est == "lsvrg":
            Rw, Gw = R0, G0
            extra = n * K + K * d        # reference residuals and their mean (T_V counted below)
        else:
            dprev = G0                   # PAGE's running estimate of the data-term gradient
            extra = K * d
    if est == "storm":
        extra = K * d                    # previous iterate
    rec.note_memory(n * K + K * d * (3 if table else 2) + K * d + extra)
    p_lsvrg = min(1.0, float(o["lsvrg_p"]) if o["lsvrg_p"] is not None else b / n)
    p_page = min(1.0, float(o["page_p"]) if o["page_p"] is not None else b / (n + b))
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    b_v = int(round(b * float(o["bv_frac"]))) if est == "visit_u" else 0
    b_imp = 0
    if est in ("visit_imp", "visit_ir"):
        # the batch law of adam_curv_psi (engine _curv.py, order "strat", lineage design_adam_curv): b_perm rows of
        # a permutation plus b_imp independent draws from p_i = (1 - floor) a_i/sum(a) + floor/n,
        # a_i = (kappa_i + lip mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point of row i;
        # b_imp = round(b imp_share psi), psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no charge)
        rows2 = prob.feature_stats()[0]
        m1, m2 = float(rows2.mean()), float((rows2 * rows2).mean())
        psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
        b_imp = int(round(b * float(o["imp_share"]) * psi))
        if o["imp_rule"] == "cv1" and psi < 0.5:
            # importance part only when the squared row norms are dispersed: coefficient of variation of |x_i|^2
            # at least 1 (psi = cv^2/(1 + cv^2) >= 1/2); below, the estimator is exactly the visit-weighted table
            b_imp = 0
        kap = np.full(n, 1.0 - 1.0 / K)
        vis = np.zeros(n, dtype=bool)
        law_every = max(1, round(n / (20 * b)))
        floor, lip = float(o["law_floor"]), float(o["law_lip"])
        Claw = plaw = None
    stream = core.batches(prob, seed, b - b_v - b_imp, order)
    vis_rows = np.empty(n, dtype=np.int64) if est == "visit_u" else None
    gam = float(o["storm_gamma"])
    clip = o["clip"]
    if clip is not None:
        col2 = prob.feature_stats()[1] ** 2            # s_j^2, column mean squares (no charge)
    t, pos = 0, 0
    Mpass = np.zeros((K, d))
    Wprev = None
    page_full = False
    while not rec.stop and rec.room(b):
        if est == "page" and (t == 0 or page_full):
            if t > 0:                                         # a full gradient at W (n charged)
                if not rec.room(n):
                    break
                Rf = prob.full_residuals(W)
                dprev = np.ascontiguousarray(prob.full_backproject(Rf)) / n
                T[...] = Rf
                Q[...] = np.ascontiguousarray(prob.full_backproject(Rf * Rf, squared=True)) / n
            g = dprev + lam * W                               # (t = 0: the full gradient at W_0, computed above)
            idx = None
        else:
            idx = next(stream)
            nb = len(idx)
            nu = nb                                           # rows of the permutation in this batch
            coefi = None
            if est == "visit_ir" and b_imp > 0:
                # "importance refresh": the importance draws (rows not in the permutation block, once each) refresh
                # the table and enter g through the table mean only (weight 1/n, as SAG); the permutation block
                # keeps the visit weight. No importance weight 1/(n p_j) ever multiplies a correction.
                if t % law_every == 0:
                    a = (kap + lip * kap.mean()) * rows2
                    sa = float(a.sum())
                    plaw = np.full(n, 1.0 / n) if not sa > 0 else floor / n + a * ((1.0 - floor) / sa)
                    Claw = np.cumsum(plaw)
                draws = np.minimum(np.searchsorted(Claw, coin.random(b_imp) * Claw[-1], side="right"), n - 1)
                extra_rows = np.setdiff1d(np.unique(draws), idx, assume_unique=False)
                coefi = np.concatenate([np.full(nu, ((n - pos) / n) / nu), np.full(len(extra_rows), 1.0 / n)])
                idx = np.concatenate([idx, extra_rows])
                nb = len(idx)
            if est == "visit_imp" and b_imp > 0:
                if t % law_every == 0:
                    a = (kap + lip * kap.mean()) * rows2
                    sa = float(a.sum())
                    plaw = np.full(n, 1.0 / n) if not sa > 0 else floor / n + a * ((1.0 - floor) / sa)
                    Claw = np.cumsum(plaw)
                draws = np.minimum(np.searchsorted(Claw, coin.random(b_imp) * Claw[-1], side="right"), n - 1)
                ntot = nu + b_imp
                rows_b, cnt = np.unique(np.concatenate([idx, draws]), return_counts=True)
                Qd = (nu / ntot) * (~vis[rows_b]) / (n - pos) + (b_imp / ntot) * plaw[rows_b]
                coefi = cnt / (n * Qd * ntot)           # balance heuristic; = (n - pos)/(n |B|) without draws
                vis[idx] = True
                idx = rows_b
                nb = len(idx)
            if est == "visit_u":
                vis_rows[pos:pos + nu] = idx
                if pos > 0 and b_v > 0:                       # rows already visited in this pass, uniform
                    kv = min(b_v, pos)
                    idx = np.concatenate([idx, vis_rows[coin.choice(pos, kv, replace=False)]])
                    nb = len(idx)
            if est in ("page", "storm") and t > 0:
                if not rec.room(2 * nb):
                    break
            cur = prob.residuals(W, idx)
            old = T[idx]
            if coefi is not None:
                Dm = cur - old
                both = np.ascontiguousarray(prob.backproject(np.hstack([Dm * coefi[:, None], Dm]), idx))
                g = mean + lam * W + both[:K]
                delta = both[K:]
                mean += delta / n
                Pb = prob.probabilities(cur, idx)
                kap[idx] = np.maximum(1.0 - np.einsum("ij,ij->i", Pb, Pb), 0.0)
                if est == "visit_ir":
                    vis[idx[:nu]] = True
            elif est == "visit_u":
                # g = Gbar + lam W + u mean_{B_U}(r - T) x + (1 - u) mean_{B_V}(r - T) x: conditionally unbiased
                u = (n - pos) / n
                Dm = cur - old
                coef = np.full(nb, u / nu)
                if nb > nu:
                    coef[nu:] = (1.0 - u) / (nb - nu)
                both = np.ascontiguousarray(prob.backproject(np.hstack([Dm * coef[:, None], Dm]), idx))
                g = mean + lam * W + both[:K]
                delta = both[K:]
                mean += delta / n
            elif table:
                delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
                if est in ("visit", "visit_imp", "visit_ir"):
                    rho = (n - pos) / n
                elif est in ("visit_lin",):
                    u = (n - pos) / n                         # linear-drift model of the dropped term
                    rho = u + (1.0 - u) ** 2 / (3.0 - 2.0 * u)
                elif est == "sag":
                    rho = nb / n
                else:
                    rho = 1.0
                if est == "avrg":
                    if pos == 0:
                        Mpass[...] = mean
                    g = Mpass + lam * W + delta / nb
                else:
                    g = mean + lam * W + (rho / nb) * delta
                mean += delta / n
            elif est == "minibatch":
                g = np.ascontiguousarray(prob.backproject(cur, idx)) / nb + lam * W
            elif est == "lsvrg":
                g = Gw + lam * W + np.ascontiguousarray(prob.backproject(cur - Rw[idx], idx)) / nb
            elif est == "page":
                prv = prob.residuals(Wprev, idx)              # charged: the second |B| gradients
                dprev = dprev + np.ascontiguousarray(prob.backproject(cur - prv, idx)) / nb
                g = dprev + lam * W
            else:                                             # storm (MARS form)
                gb = np.ascontiguousarray(prob.backproject(cur, idx)) / nb + lam * W
                if t == 0:
                    g = gb
                else:
                    prv = prob.residuals(Wprev, idx)          # charged: the second |B| gradients
                    gp = np.ascontiguousarray(prob.backproject(prv, idx)) / nb + lam * Wprev
                    g = gb + (gam * b1 / (1.0 - b1)) * (gb - gp)
            # the second moment follows the stored rows
            if o["second"] == "fisher":
                Q += np.ascontiguousarray(prob.backproject(cur * cur - old * old, idx, squared=True)) / n
            T[idx] = cur
            if n_seen < n:
                n_seen += int(nb - np.count_nonzero(seen[idx]))
                seen[idx] = True
            if order == "rr":
                pos += nu
                if pos >= n:
                    pos = 0
                    if est in ("visit_imp", "visit_ir"):
                        vis[:] = False
        lr_t = lr / (1.0 + t / (n / b)) if o["sched"] == "inv" else lr
        t += 1
        m *= b1
        m += (1 - b1) * g
        v *= b2
        if o["second"] == "grad":
            v += (1 - b2) * g * g                      # Adam (the arithmetic of adam.py)
        else:
            v += (1 - b2) * (Q * (n / n_seen) if n_seen > 0 else Q)
        if o["bias"]:
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        else:
            mh, vh = m, v
        den = np.sqrt(vh) if expo == 0.5 else vh ** expo
        if o["eps_rel"] is not None:
            pos_v = vh[vh > 0]
            e = float(o["eps_rel"]) * (float(pos_v.mean()) ** expo if pos_v.size else 0.0)
        else:
            e = float(o["eps"])
        if e > 0:
            step = lr_t * mh / (den + e)
        else:
            step = np.zeros_like(mh)
            np.divide(mh, den, out=step, where=den > 0)
            step *= lr_t
        if o["gauge"]:
            core.gauge(step)
        if clip is not None:
            ln = float(np.sqrt(np.sum(step * step * col2)))
            if ln > float(clip):
                step *= float(clip) / ln
        if est in ("page", "storm"):
            Wprev = W.copy()
        if est == "lsvrg":
            renew = coin.random() < p_lsvrg
            wref = W.copy() if renew else None
        if est == "page":
            page_full = coin.random() < p_page
        W -= step
        if table and t % period == 0:                    # drift control of the running sums, as core.saga_run
            mean[...] = np.ascontiguousarray(prob.full_backproject(T)) / n
            Q[...] = np.ascontiguousarray(prob.full_backproject(T * T, squared=True)) / n
        elif (not table) and o["second"] == "fisher" and t % period == 0:
            Q[...] = np.ascontiguousarray(prob.full_backproject(T * T, squared=True)) / n
        rec.after_update(W)
        if est == "lsvrg" and renew and not rec.stop:
            if not rec.room(n):
                break
            Rw = prob.full_residuals(wref)
            Gw = np.ascontiguousarray(prob.full_backproject(Rw)) / n
            T[...] = Rw                                     # T_V: every row computed at the reference point
            Q[...] = np.ascontiguousarray(prob.full_backproject(Rw * Rw, squared=True)) / n
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o})
    return W
