"""Engine of the second-round design "diagonal Adam fed by a table", second agent of the lineage design_adam_diag
(23 Dec 2026, 23:20). It is the engine _tad.py (first agent, frozen at 20:32) with three more switches, "low", "visit"
and "first", and is not a method file (no SPEC). (_ad_u.py is the same engine with the switch "low" only.) Development code (protocol, Amendment 4). Everything said in the docstring of _tad.py holds
here; with low = "none", visit = False and first = "mb" the arithmetic is that of _tad.py, operation for operation.

The three recurrences of Adam are kept (K x d arrays, every operation entrywise):
    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    V_t = beta2 V_{t-1} + (1 - beta2) S_t
    W_{t+1} = W_t - [gauge]( mhat_t o P_t ),
    low = "none":  P_t = eta_t / (Vhat_t^expo + eps)                                   (_tad.py)
    low = "lin":   P_t = max( eta_t / Vhat_t^(1/2),  gam / (F_t^(1/2) + erel * mean(F_t)^(1/2)) )
                   F_t = (1/n) sum_i R_ik^2 x_ij^2, the per-sample second moment READ OFF THE TABLE (the statistic of
                   the feeds "tfisher" and "noise" of _tad.py; running mean over the rows seen during a lazy first
                   pass); mean(F_t): its mean over the K d entries; gam = cfg["gam"]; erel a fixed switch.
                   Reading: the per-coordinate rate of Adam, eta_t / sqrt(Vhat_t), is bounded from BELOW by the rate
                   of a linear step in the diagonal metric of the table. While eta_t is large the step is Adam's
                   normalized step; once the cooldown has brought eta_t / sqrt(Vhat) under the bound on a coordinate,
                   that coordinate moves by gam mhat / (sqrt(F) + ...): momentum SAGA in a slowly varying diagonal
                   metric, which converges linearly and cannot freeze. gam = 0 gives low = "none".
                   The gate of the cooldown reads rho_t on the normalized part only (as _tad.py).
                   LAST["low_share"]: list of (update, share of the moving coordinates on which the bound is active).
    visit = True (order "strat" only): the batch law is unchanged (half of the batch walks through a permutation,
                   half is drawn with probabilities p_i proportional to the law), but the importance weights take
                   into account WHICH rows the permutation can still deliver. With U the rows not yet reached by
                   the running permutation (n_U of them) a draw of row i has the density
                       Q_i = (b_c / b) p_i + (b_u / b) 1[i in U] / n_U         (_tad.py / _wcs.py: (b_u / b) / n)
                   and the estimator is g_t = Gbar + lam W + (1/b) sum_draws (r_i(W) - R_i) x_i^T / (n Q_i). Given
                   the past this is unbiased for the full gradient (derived: the permutation half is a uniform
                   sample of U, the other half a sample of p; balance heuristic of the two), whereas the weights
                   1/n of _wcs.py treat the permutation half as a uniform sample of ALL rows, which it is not under
                   reshuffling (the bias that the "visit weights" of the lineage design_adam_sparse remove, here
                   removed for a stratified batch). A lazy first pass uses first = "visit":
                   g_t = Gbar_t + lam W + rho_t (minibatch gradient of the data term), rho_t the share of the rows
                   not yet seen (adam_visit's first pass); first = "mb": the plain minibatch gradient (_tad.py).
Other switches: see _tad.py (est, order, law, alpha, feed, expo, eps, beta1, beta2, bias, schedule, theta, clip, gauge).
A fixed switch "q" (when not None) replaces cfg["q"]: the factor of the cooldown is then a constant of the method.

The setting {"est": "mb", "order": "iid", "feed": "g2", "expo": 0.5, "eps": 1e-8, "beta1": 0.9, "beta2": 0.999,
"bias": True, "schedule": "inv", "gauge": False, "low": "none"} is adam/bench/methods/adam.py (same arithmetic, same
batches); with est "saga", eps 0, beta1 = beta2 = 0.7, schedule "geo", gauge True it is table_adam.py.
Charges: n gradients for the table (either way), then the distinct rows of each batch; no matrix pass.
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

class VSampler(_wcs.Sampler):
    """The sampler "strat" of _wcs.py (same permutation half, same importance half, same refresh of the law every T
    updates) with the weights that are exact under reshuffling: see `visit` in the docstring of the module. The last
    block of a permutation may be shorter (it is not completed with the next permutation)."""

    def __init__(self, prob, seed, b, order, alpha, rng, a=None):
        super().__init__(prob, seed, b, order, alpha, rng, a)
        if order != "strat":
            raise KeyError("VSampler: order 'strat' only")
        self.pos = np.empty(self.n, dtype=np.int64)
        self.pos[self.perm] = np.arange(self.n)

    def floats(self):
        return 4 * self.n

    def next(self):
        n = self.n
        if self.t % self.T == 0:
            self._law(0.0)                               # self.q = p, self.C = its cumulative sum
        self.t += 1
        if self.ptr >= n:
            self.perm = self.rng.permutation(n)
            self.pos[self.perm] = np.arange(n)
            self.ptr = 0
        start = self.ptr
        part = self.perm[start:start + self.bu]
        self.ptr += len(part)
        draws = self._inverse(self.rng.random(self.bc))
        nd = len(part) + self.bc
        idx, count = np.unique(np.concatenate([part, draws]), return_counts=True)
        Q = (self.bc / nd) * self.q[idx]
        Q += (self.pos[idx] >= start) * ((len(part) / nd) / (n - start))
        return idx, count / (n * Q), nd


DEFAULTS = {"est": "mb", "order": "iid", "law": "curv", "alpha": 0.5, "feed": "g2", "expo": 0.5, "eps": 1e-8,
            "beta1": 0.9, "beta2": 0.999, "bias": True, "schedule": "inv", "gauge": False, "theta": 0.37, "clip": "none",
            "low": "none", "erel": 1.0, "q": None, "visit": False, "first": "mb"}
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
            raise KeyError(f"_ad_u: unknown option {k!r}")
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


def run_v(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    est, order, feed = o["est"], o["order"], o["feed"]
    lr0 = float(cfg["lr"])
    q = float(cfg.get("q", 1.0)) if o["q"] is None else float(o["q"])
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
    gam = float(cfg.get("gam", 0.0)) if o["low"] == "lin" else 0.0
    low = gam > 0.0
    erel = float(o["erel"])
    if o["low"] not in ("none", "lin") or (low and (expo != 0.5 or eps > 0)):
        raise KeyError("_ad_u: low is 'none' or 'lin' (with expo 1/2 and eps 0)")
    low_share = []
    need_F = feed in ("noise", "tfisher") or o["clip"] == "table" or low
    clip = o["clip"] == "table"
    cn2 = float(cfg.get("c", 1.0)) ** 2 / b
    if need_F and est == "mb":
        raise KeyError("_tad: the feeds 'noise' and 'tfisher' and the clip 'table' need a table")
    if o["clip"] not in ("none", "table") or (clip and expo != 0.5):
        raise KeyError("_tad: clip is 'none' or 'table' (with expo 1/2)")
    weighted = order in ("iid_q", "sys_q", "strat")
    visit = bool(o["visit"])
    first_visit = o["first"] == "visit"
    if o["first"] not in ("mb", "visit") or (visit and order != "strat"):
        raise KeyError("_ad_v: first is 'mb' or 'visit'; visit needs the order 'strat'")

    W = np.zeros((K, d))
    m, V = np.zeros_like(W), np.zeros_like(W)
    R = Gbar = sampler = law = F = None
    lazy_left = 0
    nseen = 0
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    mem = 2 * W.size + (W.size if need_F else 0)

    def make_sampler():
        s = (VSampler if visit else _wcs.Sampler)(prob, seed, b, order, o["alpha"], rng)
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
            if lazy_left > 0 and first_visit:           # table mean so far + share of unseen rows x minibatch
                g = Gbar + ((n - nseen) / n / nb) * dlt + lam * W
                nseen += nb
            else:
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
        V *= b2
        V += (1 - b2) * S
        if bias:
            mh = m / (1 - b1 ** t)
            vh = V / (1 - b2 ** t) if b2 > 0 else V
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
            step *= lr
        if trace is not None or schedule in ("gate", "ctrl"):
            nz = int(np.count_nonzero(step))
            ratio = float(np.abs(step).sum()) / (nz * lr) if nz and lr > 0 else 0.0   # mean |mhat| / sqrt(vhat)
            if trace is not None:
                trace.append((t, lr, ratio))
            if ratio < theta:
                if schedule in ("gate", "ctrl"):
                    lr_gate *= qstep
            elif schedule == "ctrl":
                lr_gate = min(lr0, lr_gate / qstep)
        if low:                                          # the rate is bounded from below by the linear rate
            lin = np.sqrt(Fc)
            lin += erel * float(np.sqrt(Fc.mean()))
            sl = np.zeros_like(mh)
            np.divide(mh, lin, out=sl, where=lin > 0)
            sl *= gam
            act = np.abs(sl) > np.abs(step)
            if t % 16 == 1:
                nzm = int(np.count_nonzero(mh))
                low_share.append((t, float(np.count_nonzero(act)) / nzm if nzm else 0.0))
            step = np.where(act, sl, step)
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
    LAST["low_share"] = low_share
    return W
