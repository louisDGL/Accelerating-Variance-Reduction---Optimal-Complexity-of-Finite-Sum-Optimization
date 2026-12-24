"""Engine _smp_tas_v2.py of the lineage "sampling" (the same file as _smp_tas.py, loading the helper
_smp_law_v2.py instead of _smp_law.py): the engine _tas.py of design_adam_sparse (submission
1223-222844, unchanged below except where marked "smp:") with one more estimator, est "law": the table estimator
with the rows and weights of _smp_law.BatchLaw (option "law": its keyword arguments). The law "rrw" is est "visit".

Original docstring of _tas.py:

Engine of the second-round Adam-type methods for sparse data (no SPEC: not a method file).

One loop, `run_tas(prob, cfg, seed, rec, opts)`, that keeps Adam's three recurrences

    m_t = beta1 m_{t-1} + (1 - beta1) g_t,
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,
    W_{t+1} = W_t - eta_t * m^_t / (V^_t ** expo + eps)        (entrywise; ^ = bias correction when "bias" is True)

and exposes every change as a switch of `opts` (the SPEC["fixed"] of the method file; a cfg key starting with an
underscore overrides a switch for an ablation, as in the engine _wcs.py). All data access goes through the counted
primitives of core.Problem; nothing is charged that the harness does not charge, and nothing is used that it charges
without being charged (the squared back-projection of a batch is "the second half of the same gradients", README
Section 1).

Switches
--------
est     what g_t is
        "minibatch"  the minibatch gradient of F (plain Adam; no table, no memory beyond m and V);
        "saga"       the SAGA table estimator  Gbar + lam W + (1/|B|) sum_{i in B} (r_i(W) - T_i) x_i^T;
        "visit"      the same with the correction weighted by the share of the rows NOT yet visited in the running
                     permutation (order "rr" only):
                         g_t = Gbar + lam W + rho_t (1/|B|) sum_{i in B} (r_i(W) - T_i) x_i^T,
                         rho_t = (n - number of rows of this pass visited before the batch) / n.
                     Reason: under reshuffling the batch is drawn among the unvisited rows U only, so the plain SAGA
                     correction estimates mean_U(grad_i(W) - T_i) and applies it with weight 1, whereas the exact
                     correction of the table mean is (|U|/n) mean_U(...) + (|V|/n) mean_V(...), V the rows already
                     refreshed in this pass (whose entries are at most one pass old... in fact younger than the
                     pass). "visit" keeps the first term exactly and drops the second: rho = 1 at the first batch of
                     a pass (SAGA), rho = |B|/n at the last one (SAG).
                     Switch rho_pow (tried, see the note): the weight is rho_t ** rho_pow (1: as derived).
        "visit2"     (tried, see the note) "visit" with rho_t raised by a secant guess of the dropped term.
init    "full": the table is filled at W_0 by one charged pass (as core.saga_run); "zero": T = 0, Gbar = 0, no
        pass charged. With "visit" and "zero" the first pass is  g_t = Gbar + rho_t * (minibatch gradient of the
        data term): the minibatch gradient at the first batch (plain Adam), the table mean at the end.
order   "iid" (the common batch stream of the harness) or "rr" (a fresh permutation per pass, core.batches).
second  what S_t is
        "grad"    g_t o g_t (Adam);
        "batch"   the per-sample second moment of the data-term gradients of the batch,
                  (1/|B|) sum_{i in B} (r_i o r_i)^T (x_i o x_i)   (squared back-projection of the batch: no charge);
        "fisher"  the same statistic over the whole table, (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i), kept
                  up to date with the table by the squared back-projection of each batch (the empirical Fisher
                  diagonal "read off the table" of note T4);
        "curv"    the diagonal of the Gauss-Newton/Hessian of the data term read off the table,
                  (1/n_seen) sum_{i seen} (p_i o (1 - p_i))^T (x_i o x_i), p_i = T_i + e_{y_i}, plus lam.
expo    exponent of V in the step (Adam: 0.5).
vmax    True: the step uses the entrywise largest V^_t seen so far instead of V^_t (the device of AMSGrad), so that
        the preconditioner never grows when the second moment shrinks (near the minimizer the table second moment
        shrinks with the residuals, while the curvature of the hardest rows does not). With a table the maximum is
        taken from the moment every row has been visited once (before that, with a zero table, the statistic of a
        rare feature seen in an early batch is an overestimate that must be allowed to decrease).
beta1, beta2, bias (True: Adam's bias corrections), eps (added to V^ ** expo; 0: a 0/0 entry counts as 0),
eps_rel (if not None, eps is set by a rule instead of a constant; eps_anchor "running": eps_t = eps_rel * (mean of
        V^_t over the entries where V^_t > 0) ** expo, a damping relative to the present second moment; eps_anchor
        "first": eps = eps_rel * (mean of V^_1 over all the entries) ** expo, computed at the first update and kept:
        Adam's absolute eps written in units of the root mean second moment at W_0),
gauge   True: the step is projected on 1^T S = 0 (softmax is invariant to W + 1 v^T), as table_adam.
sched   "inv": eta_t = lr / (1 + t b / n) (the schedule of adam.py); "geo": eta_t = lr * q ** (t b / n), q = cfg["q"]
        (1 when absent); t = updates already made.

Tuned values are read in cfg: "lr", and "q" or "eps" or "eps_rel" when present (cfg wins over opts).

Checks (work/check_tas.py of the development copy, copied to adam/dev2/design_adam_sparse/): the setting PLAIN below
gives the iterates of adam/bench/methods/adam.py, and the setting TABLE_ADAM those of table_adam.py.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402
import _smp_law_v2 as _smp_law  # noqa: E402

# the documented setting of the switches that IS plain minibatch Adam (adam.py: Kingma and Ba, Algorithm 1)
PLAIN = {"est": "minibatch", "init": "zero", "order": "iid", "second": "grad", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.999, "bias": True, "vmax": False, "eps": 1e-8, "eps_rel": None, "eps_anchor": "running", "gauge": False,
         "sched": "inv", "rho_pow": 1.0}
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
    lawobj = None
    if est == "law":                                   # smp: rows and weights from the batch law
        lawobj = _smp_law.BatchLaw(prob, seed, b, **dict(o["law"]))
        stream = None
    else:
        stream = core.batches(prob, seed, b, o["order"])
    rec.note_memory((lawobj.floats() if lawobj is not None else 0) + (n * K + K * d if table else 0) + 2 * K * d + (K * d if stat else 0) + (K * d if o["vmax"] else 0))
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    t, pos, e_first = 0, 0, None
    Wc = Wp = None
    while not rec.stop and rec.room(b):
        if lawobj is not None:
            idx, lcoef, lnb = lawobj.draw()
        else:
            idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if not table:
            g = prob.backproject(cur, idx) / nb + lam * W
        else:
            old = R[idx]
            if lawobj is not None and lcoef is not None and not np.isscalar(lcoef):
                both = prob.backproject(np.hstack([(cur - old) * lcoef[:, None], cur - old]), idx)
                delta = np.ascontiguousarray(both[K:])
                g = mean + lam * W + np.ascontiguousarray(both[:K]) / lnb
            else:
                delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            if lawobj is not None:                     # smp
                if lcoef is None or np.isscalar(lcoef):
                    g = mean + lam * W + ((1.0 if lcoef is None else lcoef) / lnb) * delta
            elif est in ("visit", "visit2"):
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
            if lawobj is not None:
                lawobj.wrote(idx, cur)
            if seen is not None and n_seen < n:
                n_seen += int(nb - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if o["order"] == "rr":
            pos += nb
            if pos >= n:
                pos = 0
                if est == "visit2":
                    Wp = Wc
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
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "n_seen": n_seen, "options": o})
    return W


def _weights(prob, Rb, idx, second):
    """Per-row weights whose squared back-projection is the table statistic: r o r ("fisher") or p o (1 - p)
    ("curv", p = r + e_y: prob.probabilities, no charge). A row never visited (zero table entry) weighs 0 in both:
    r = 0, and p = e_y gives p o (1 - p) = 0."""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)
