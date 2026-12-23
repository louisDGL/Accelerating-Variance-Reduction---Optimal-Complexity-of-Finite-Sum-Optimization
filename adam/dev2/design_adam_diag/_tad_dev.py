"""Engine of the second-round design "diagonal Adam fed by a table" (agent design_adam_diag, 23 Dec 2026). It is not a
method file (no SPEC): thin method files call `run_tad` with fixed switches. Development code (protocol, Amendment 4).

The three recurrences of Adam are kept, each with switches (K x d arrays, every operation entrywise):
    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    V_t = beta2 V_{t-1} + (1 - beta2) S_t
    W_{t+1} = W_t - eta_t * [gauge]( mhat_t / (Vhat_t^expo + eps) ),     mhat, Vhat = m, V / (1 - beta^t) if bias

Switches (a dict fixed per method file; a cfg key starting with "_" overrides one for an ablation):
  est       what g_t is.
            "mb"    minibatch gradient of F on the batch (no table): plain Adam.
            "saga"  SAGA table estimator: table R of the n x K residuals filled at W_0 (one pass, charged), mean
                    Gbar = R^T X / n, g_t = Gbar + lam W + (1/nb) sum_draws w_i (cur_i - R_i) x_i^T.
            "lazy"  the table is filled DURING the first pass: the first ceil(n/b) batches are the blocks of one
                    permutation, g_t is the minibatch gradient there (plain Adam step) and the residuals computed for
                    it are stored; from the second pass on, the SAGA estimator. Same charge (n gradients) as filling
                    the table at W_0, but the first pass moves the iterate.
  order     the law of the batch in the table phase: "iid", "rr" (core.batches: the common streams of the harness),
            "iid_q", "sys_q", "strat" (the samplers of the frozen engine _wcs.py, imported unchanged, with unbiased
            weights 1/(n q_i)); law, alpha: as in _wcs ("curv", "curv_x2", "lip_x2", "gradnorm"; no metric here).
  feed      what S_t is (always a K x d array, the second moment stays a vector per class):
            "g2"     g_t o g_t                               (Adam; with a table, the variance-reduced estimator)
            "raw2"   the squared raw minibatch gradient (cur^T X_B / nb + lam W)^2
            "fisher" per-sample second moment of the batch, (1/nb) sum w_i r_ik^2 x_ij^2   (diagonal empirical Fisher)
            "hess"   diagonal of the Hessian on the batch, h = (1/nb) sum w_i p_ik (1 - p_ik) x_ij^2 + lam
            "hess2"  h o h                                   (the AdaHessian form: exponent 1/2 gives back h)
            "mix"    g_t o g_t + (c h) o (c h), c = lr / gamma  (cfg["gamma"]): with expo 1/2 the step is
                     m / sqrt(v/lr^2 + h^2/gamma^2): at most lr per coordinate (Adam's normalized step) and at most
                     the diagonal Newton step gamma m / h; the second takes over when |g|/h < lr/gamma.
            "tfisher" F_t, the per-sample second moment READ OFF THE TABLE: F = (1/n) sum_i r_ik^2 x_ij^2 over all the
                     rows, r_i the stored residuals (note T4: it tends to the diagonal of the empirical Fisher
                     matrix); kept exact by adding (cur^2 - old^2)^T X_B^2 / n at each update.
            "noise"  g_t o g_t + c^2 F_t / b  (c = cfg["c"], default 1): the EXPECTED square of a raw minibatch
                     gradient of size b, squared mean plus per-sample second moment over b, with the mean taken from
                     the variance-reduced estimator and the second moment from the table. With expo 1/2 the step is
                     Adam's normalized step while |g| is above the noise level of a minibatch and the linear step
                     lr sqrt(b) m / (c sqrt(F)) below it (SAGA in the fixed diagonal metric sqrt(F)).
            Every statistic is computed from the residuals already charged for g_t (prob.backproject with
            squared=True: no extra gradient, its time is counted).
  expo      exponent on Vhat (1/2: Adam; 1 with feed "hess": a diagonal Newton step)
  eps       damping added to Vhat^expo (0 with 0/0 counted as 0, as table_adam)
  beta1, beta2   numbers, or "cfg" (read cfg["beta1"] / cfg["beta2"]), or for beta2 "pass": 1 - b/n
  bias      bias corrections on/off
  schedule  "inv": eta_t = lr / (1 + t/t_0), t_0 = n/b (adam.py)   "geo": lr q^(t b/n) (table_adam)   "const": lr
            "dual": eta_t = min(lr, k ||mhat_t||_1) (k = cfg["k"]; ||.||_1 = sum of the absolute entries): not a
                    schedule but a function of the state. With Adam's ratio close to a sign this is the steepest
                    descent step of the l-infinity norm, (dual norm of the gradient) x (sign), capped at lr: the
                    step length follows the variance-reduced first moment down instead of a cooldown fixed in
                    advance.
            "gate" / "ctrl": closed-loop cooldown. rho_t = mean over the non-zero coordinates of |mhat| / sqrt(vhat)
                    (Adam's own ratio; with beta1 = beta2 = 0.7 it is about 0.33 for sign-flipping noise and tends
                    to 1 when the steps are too small to follow). "gate": eta is multiplied by q^(b/n) only at the
                    updates where rho_t < theta. "ctrl": multiplied by q^(b/n) when rho_t < theta and divided by it
                    otherwise, never above lr. theta is a fixed switch (0.37).
  clip      "none", or "table": Vhat^(1/2) is clipped from above by (eta_t / lr) F_t^(1/2), F_t the per-sample
            second moment read off the table (as in feed "tfisher"). The step is then
            m x max(eta_t / sqrt(vhat), lr / sqrt(F_t)): never smaller than the linear step lr m / sqrt(F) (SAGA in the
            fixed diagonal metric sqrt(F)), so that a fast cooldown cannot freeze the iterate. At the start
            vhat = g^2 <= F (Jensen) and the clip is inactive.
  gauge     project the step on 1^T S = 0 (table_adam) or not (adam.py)
  vrate     ONLY IN THIS DEVELOPMENT COPY (_tad_dev.py; the engine of the method files is _tad.py, which has no such
            switch). "none", or "gate" / "ctrl": the rate of V is (1 - beta2) a_t, a_0 = 1; in the table phase a_t is
            multiplied by q^(b/n) at the updates where rho_t < theta ("gate") and also divided by it otherwise, never
            above 1 ("ctrl"); the bias correction of V uses the product of the (1 - rate); the ratio mhat / sqrt(vhat)
            is clipped to [-1, 1] (Adam's bound, which holds by itself when beta1 = beta2 and a_t = 1). Meant to let
            the step become linear in m once V stops following g o g. Probe on phishing: no run reaches 1e-6 (note
            paper/adam/notes/v2_design_adam_diag.md, 3.11). Used by the scratch file tad_y.py only.

The setting {"est": "mb", "order": "iid", "feed": "g2", "expo": 0.5, "eps": 1e-8, "beta1": 0.9, "beta2": 0.999,
"bias": True, "schedule": "inv", "gauge": False} is adam/bench/methods/adam.py (same arithmetic, same batches).
The setting {"est": "saga", "order": "iid", "feed": "g2", "expo": 0.5, "eps": 0, "beta1": 0.7, "beta2": 0.7,
"bias": True, "schedule": "geo", "gauge": True} is adam/bench/methods/table_adam.py.

Random streams: the uniform orders and the permutation of the lazy first pass use core.batches (child 0 of the
seed); the weighted orders use np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]) as _wcs does.
Charges: n gradients for the table (either way), then the distinct rows of each batch; no matrix pass.
Memory noted: table and mean (n K + K d), m and V (2 K d), the sampler and the law of the weighted orders.
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import core  # noqa: E402
import _wcs  # noqa: E402  (frozen: Sampler, Law, Metric are used unchanged)

DEFAULTS = {"est": "mb", "order": "iid", "law": "curv", "alpha": 0.5, "feed": "g2", "expo": 0.5, "eps": 1e-8,
            "beta1": 0.9, "beta2": 0.999, "bias": True, "schedule": "inv", "gauge": False, "theta": 0.37, "clip": "none",
            "vrate": "none"}
ADAM = dict(DEFAULTS)
TABLE_ADAM = dict(DEFAULTS, est="saga", eps=0.0, beta1=0.7, beta2=0.7, schedule="geo", gauge=True)
ESTS = ("mb", "saga", "lazy")
ORDERS = ("iid", "rr", "iid_q", "sys_q", "strat")
FEEDS = ("g2", "raw2", "fisher", "hess", "hess2", "mix", "noise", "tfisher")
SCHEDULES = ("inv", "geo", "const", "dual", "gate", "ctrl")
LAST = {}


def options(fixed, cfg):
    o = dict(DEFAULTS)
    for k, v in fixed.items():
        if k not in DEFAULTS:
            raise KeyError(f"_tad: unknown option {k!r}")
        o[k] = v
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in DEFAULTS:
                raise KeyError(f"_tad: unknown override {k!r}")
            o[k[1:]] = v
    if o["est"] not in ESTS or o["order"] not in ORDERS or o["feed"] not in FEEDS or o["schedule"] not in SCHEDULES:
        raise KeyError("_tad: unknown value of est, order, feed or schedule")
    if o["est"] == "mb" and o["order"] not in ("iid", "rr"):
        raise KeyError("_tad: a weighted order needs a table")
    return o


def run_tad(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, order, feed = o["est"], o["order"], o["feed"]
    lr0 = float(cfg["lr"])
    q = float(cfg.get("q", 1.0))
    b1 = float(cfg["beta1"]) if o["beta1"] == "cfg" else float(o["beta1"])
    if o["beta2"] == "cfg":
        b2 = float(cfg["beta2"])
    elif o["beta2"] == "pass":
        b2 = 1.0 - b / n
    else:
        b2 = float(o["beta2"])
    expo, eps, bias, gauge, schedule = float(o["expo"]), float(o["eps"]), bool(o["bias"]), bool(o["gauge"]), o["schedule"]
    cmix = lr0 / float(cfg["gamma"]) if feed == "mix" else None
    t0 = n / b
    kdual = float(cfg["k"]) if schedule == "dual" else None
    lr_gate, qstep, theta = lr0, q ** (b / n), float(cfg.get("theta", o["theta"]))
    trace = [] if cfg.get("trace") else None
    need_h = feed in ("hess", "hess2", "mix")
    need_F = feed in ("noise", "tfisher") or o["clip"] == "table"
    clip = o["clip"] == "table"
    cn2 = float(cfg.get("c", 1.0)) ** 2 / b
    if need_F and est == "mb":
        raise KeyError("_tad: the feeds 'noise' and 'tfisher' and the clip 'table' need a table")
    if o["clip"] not in ("none", "table") or (clip and expo != 0.5):
        raise KeyError("_tad: clip is 'none' or 'table' (with expo 1/2)")
    weighted = order in ("iid_q", "sys_q", "strat")
    vrate = o["vrate"]
    if vrate not in ("none", "gate", "ctrl") or (vrate != "none" and (est == "mb" or expo != 0.5 or not bias)):
        raise KeyError("_tad: vrate is 'none', 'gate' or 'ctrl' (with a table, expo 1/2 and bias corrections)")
    a_v, prod_v = 1.0, 1.0                               # multiplier of (1 - beta2), product of the (1 - r_s)

    W = np.zeros((K, d))
    m, V = np.zeros_like(W), np.zeros_like(W)
    R = Gbar = sampler = law = F = None
    lazy_left = 0
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    mem = 2 * W.size + (W.size if need_F else 0)

    def make_sampler():
        s = _wcs.Sampler(prob, seed, b, order, o["alpha"], rng)
        lw = None
        if s.weighted:
            lw = _wcs.Law(prob, o["law"], _wcs.Metric(prob, 0, 0, rng), R)
            s.a = lw.a
        return s, lw

    if est == "mb":
        stream = core.batches(prob, seed, b, order)
    elif est == "saga":
        R = prob.full_residuals(W)                       # the table: one pass
        Gbar = prob.full_backproject(R) / n
        F = prob.full_backproject(R * R, squared=True) / n if need_F else None
        sampler, law = make_sampler()
        mem += n * K + K * d + sampler.floats() + (law.floats() if law else 0)
    else:                                                # lazy: the first permutation fills the table
        R = np.zeros((n, K))
        Gbar = np.zeros((K, d))
        F = np.zeros((K, d)) if need_F else None
        seen = 0
        stream = core.batches(prob, seed, b, "rr")
        lazy_left = -(-n // b)
        mem += n * K + K * d + (3 * n if weighted else 0)
    rec.note_memory(mem)
    LAST.clear()
    LAST.update({"options": o, "beta1": b1, "beta2": b2})

    period = max(1, round(n / b)) * core.REMEAN_PASSES
    remean = cfg.get("remean", True)
    t = 0
    while not rec.stop and rec.room(b):
        coef = None
        if est == "mb" or lazy_left > 0:
            idx = next(stream)
            nb = len(idx)
            cur = prob.residuals(W, idx)
            dlt = prob.backproject(cur, idx)
            g = dlt / nb + lam * W
            raw = g
            if lazy_left > 0:
                Gbar += dlt / n
                R[idx] = cur
                if need_F:                               # running mean over the rows seen so far
                    F += prob.backproject(cur * cur, idx, squared=True)
                    seen += nb
                    Fc = F / seen
        else:
            if sampler is None:                          # lazy: first update of the table phase
                if order == "rr":
                    class _S:                            # continue the permutation stream of the first pass
                        weighted = False

                        @staticmethod
                        def next():
                            i = next(stream)
                            return i, None, len(i)

                        @staticmethod
                        def floats():
                            return 0
                    sampler = _S
                else:
                    sampler, law = make_sampler()
            idx, coef, nb = sampler.next()
            cur = prob.residuals(W, idx)
            D = cur - R[idx]
            if coef is None:
                dlt = prob.backproject(D, idx)
                g = Gbar + lam * W + dlt / nb
            else:                                        # weighted estimator and unweighted table update at once
                both = prob.backproject(np.hstack([D * coef[:, None], D]), idx)
                g = Gbar + lam * W + both[:K] / nb
                dlt = both[K:]
            raw = None
            if need_F:
                old = R[idx]
                F += prob.backproject(cur * cur - old * old, idx, squared=True) / n
                np.maximum(F, 0.0, out=F)
                Fc = F
        # ---- the statistic S_t
        if need_h:
            P = prob.probabilities(cur, idx)
            kap = P * (1.0 - P)
            if coef is not None:
                kap *= coef[:, None]
            h = prob.backproject(kap, idx, squared=True) / nb + lam
        if feed == "g2":
            S = g * g
        elif feed == "raw2":
            if raw is None:
                raw = prob.backproject(cur if coef is None else cur * coef[:, None], idx) / nb + lam * W
            S = raw * raw
        elif feed == "fisher":
            c2 = cur * cur
            if coef is not None:
                c2 *= coef[:, None]
            S = prob.backproject(c2, idx, squared=True) / nb
        elif feed == "hess":
            S = h
        elif feed == "hess2":
            S = h * h
        elif feed == "mix":
            S = g * g + (cmix * h) ** 2
        elif feed == "tfisher":
            S = Fc
        else:                                            # "noise"
            S = g * g + cn2 * Fc
        # ---- the step (order of the operations of adam.py)
        if schedule == "inv":
            lr = lr0 / (1.0 + t / t0)
        elif schedule == "geo":
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        elif schedule in ("gate", "ctrl"):
            lr = lr_gate
        else:
            lr = lr0
        t += 1
        m *= b1
        m += (1 - b1) * g
        if vrate == "none":
            V *= b2
            V += (1 - b2) * S
        else:                                            # the rate of V is (1 - beta2) a_t, a_t set by the gate below
            r_v = (1 - b2) * a_v
            V *= 1 - r_v
            V += r_v * S
            prod_v *= 1 - r_v
        if bias:
            mh = m / (1 - b1 ** t)
            if vrate == "none":
                vh = V / (1 - b2 ** t) if b2 > 0 else V
            else:
                vh = V / (1 - prod_v)
        else:
            mh, vh = m, V
        if schedule == "dual":
            lr = min(lr0, kdual * float(np.abs(mh).sum()))
        den = np.sqrt(vh) if expo == 0.5 else (vh if expo == 1.0 else vh ** expo)
        if clip:                                         # Vhat clipped from above by (eta_t / eta_0)^2 F_t
            np.minimum(den, (lr / lr0) * np.sqrt(Fc), out=den)
        if eps > 0:
            step = lr * mh / (den + eps)
        else:
            step = np.zeros_like(mh)
            np.divide(mh, den, out=step, where=den > 0)
            if vrate != "none":                          # Adam's bound |step| <= eta per entry, kept when V lags
                np.clip(step, -1.0, 1.0, out=step)
            step *= lr
        if vrate != "none":
            nz = int(np.count_nonzero(step))
            rho = float(np.abs(step).sum()) / (nz * lr) if nz and lr > 0 else 0.0
            if lazy_left == 0:                           # armed once the estimator is the table estimator
                if rho < theta:
                    a_v *= qstep
                elif vrate == "ctrl":
                    a_v = min(1.0, a_v / qstep)
            if trace is not None:
                trace.append((t, a_v, rho))
        elif trace is not None or schedule in ("gate", "ctrl"):
            nz = int(np.count_nonzero(step))
            ratio = float(np.abs(step).sum()) / (nz * lr) if nz and lr > 0 else 0.0   # mean |mhat| / sqrt(vhat)
            if trace is not None:
                trace.append((t, lr, ratio))
            if ratio < theta:
                if schedule in ("gate", "ctrl"):
                    lr_gate *= qstep
            elif schedule == "ctrl":
                lr_gate = min(lr0, lr_gate / qstep)
        if gauge:
            core.gauge(step)
        # ---- table, mean, law
        if est != "mb" and lazy_left == 0:
            Gbar += dlt / n
            R[idx] = cur
            if law is not None:
                law.refresh(idx, cur)
        if lazy_left > 0:
            lazy_left -= 1
            if lazy_left == 0 and need_F:
                F /= n                                   # the table is complete: F is its exact second moment
        W -= step
        if R is not None and remean and t % period == 0 and lazy_left == 0:
            Gbar[...] = prob.full_backproject(R) / n
            if need_F:
                F[...] = prob.full_backproject(R * R, squared=True) / n
        rec.after_update(W)
    LAST["updates"] = t
    LAST["trace"] = trace
    return W
