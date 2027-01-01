"""lastlayer_muon: the tuned Muon v3 (rivals2_muon.py) on every weight except the last layer (head: last weight matrix and its bias), which gets a
rule taken from Ramp's linear-model ingredients (agent lastlayer, 1 Jan 2027; exploration, nothing claimed new).
The head is a multinomial logistic model (squared loss on net:auto) on the penultimate features h_i. One call prob.loss_grad(w, idx, factors) per step:
one read per row, as the rival; it gives the gradient of the other weights and, for the head, G (rows x K: slope of the row loss in the logits) and A
(rows x d: the features h_i). Step of the head: eta = lrl * s(t) / mean_batch(|h_i|^2 + 1) (s(t): the rival's schedule), s_i = |h_i|^2 + 1.
  ll 1  SAGA table of the head's row slopes (G_i, h_i), refreshed only for the rows of the batch; an unseen row enters the table at its first visit
        (mean over seen rows, as SAG's n_seen): est = (1/m) sum_B (G_i h_i' - TG_i TA_i') + mean_seen(TG_j TA_j'); W -= eta (est + ridge W).
  ll 2  implicit (proximal) row step, averaged over the batch: for each row, g_i+ = slope at u_i, u_i = z_i - eta s_i g_i+ (the prox of the row loss
        in the head's weights, Toulis and Airoldi's implicit SGD, one prox per row from the same point); W -= eta (mean_B g_i+ h_i' + ridge W).
  ll 3  Point-SAGA-type (Defazio 2016, averaged over the batch): the prox of row i taken from the shifted point W + eta (TG_i TA_i' - mean table);
        W -= eta (mean_B g_i+ h_i' - mean_B TG_i TA_i' + mean table + ridge W); the table keeps the implicit slopes.
  llm   heavy-ball average of the head's direction (0: none).
  ll 0  the rival's own head (polar step if head = 0, Adam if head = 1): muon_v3 itself, computed from the same call; with diag = 1 a passive SAGA
        table of explicit head slopes is kept and logged (no effect on the run): rho = sum |g_i - T_i|^2 / sum |g_i - gbar_B|^2 over table rows
        (g_i = G_i h_i' the head's row gradient, T_i its table entry; below 1 the table removes variance), beta = |table mean - gbar_B|^2 /
        (sum |g_i - gbar_B|^2 / m^2) (the table mean's error against the batch mean's own noise; includes the batch noise itself, so about 1 + bias),
        both summed over the last pass.
  ll 4  the rival's own head update (as ll 0) fed with the SAGA-corrected head gradient: g_head <- g_head - cva (mean_B T_i - mean_seen T_j), T the
        table of explicit head row gradients (G_i h_i', bias G_i), refreshed for the rows of the batch (cva = 1: SAGA; < 1: a shrunken control variate).
  ll 7  the rival's own head update fed with a full head gradient on a table of FEATURES (h_j and the label / target of every row read so far,
        the rows of the batch refreshed): residuals recomputed with the current head at every step (no data product; arithmetic 2 n K d per step):
        g_head = (1 - cva) g_B + cva (1/n_seen) sum_j r_j(W h_j + b) h_j' (+ ridge), r_j the slope of row j's loss in its logits.
  ll 8  as ll 7 but SVRG-type: every kf steps a snapshot (W0, b0) of the head and its gradient tW0 over the feature table; at each step
        g_head = g_B(W) - cva g_B(A, W0) + cva tW0 (g_B(A, W0): the batch's fresh features and labels at the snapshot head; arithmetic 2 n K d / kf + m K d).
  ll 6  ORACLE, for a diagnosis in steps (not a method): the rival's head update fed with the exact full-data head gradient at the current point
        (one extra full pass per step, charged: compare with the rival in updates, not in reads).
  ll 5  the rival's own head update fed with the implicit row slopes: g_head = mean_B g_i+ h_i' + ridge W, g_i+ the slope at the prox point
        u_i = z_i - c_i g_i+, c_i = lrl s_i / mean_B s (a per-row shrink by the observed Fisher information, then the polar / Adam step).
Other knobs: those of rivals2_muon.py, same meaning (head is ignored: the head is never in the polar step or in Adam; the polar scale factors are
computed with the head matrix included, so that the hidden layers get the rival's factors exactly)."""
import math

import numpy as np

KNOBS = {"lr": 1e-3, "mom": 0.95, "nest": 0, "clip": 0.0, "lra": 1e-3, "head": 0, "b": 128, "sched": "lin", "hor": 50.0, "warm": 0.0, "dropf": 0.1,
         "ema": 0.0, "bend": 0, "rhor": 0.0, "rr": 0, "scale": "rms", "nu": -1.0, "gfa": 0.0, "gfl": 0.0, "gfo": 4, "dg": 0.0,
         "ll": 2, "lrl": 1.0, "llm": 0.0, "diag": 0, "cva": 1.0, "kf": 8}


def polar(M):
    if M.shape[0] > M.shape[1]:
        return polar(M.T).T
    e, Q = np.linalg.eigh(M @ M.T)
    e = np.maximum(e, 1e-12 * e[-1] + 1e-300)
    return (Q / np.sqrt(e)) @ (Q.T @ M)


def schedule(o, passes):
    s = 1.0
    if o["warm"] > 0 and passes < o["warm"]:
        s = max(passes / o["warm"], 1e-3)
    p = min(1.0, passes / o["hor"])
    k = o["sched"]
    if k == "lin":
        s *= 1 - p
    elif k == "cos":
        s *= 0.5 * (1 + math.cos(math.pi * p))
    elif k == "wsd":
        s *= min(1.0, (1 - p) / 0.2)
    elif k == "drop":
        s *= 1.0 if p < 0.5 else o["dropf"]
    return s


def stream(prob, o, seed, rec, b):
    rr, ramp = int(o["rr"]), int(o["bend"])
    if not ramp and not rr:
        yield from prob.batches(seed, b)
        return
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    e, R = ramp, (o["rhor"] or o["hor"])
    n, perm, pos = prob.n, None, prob.n
    while True:
        bt = int(round(b * (e / b) ** min(1.0, rec.passes() / R))) if ramp else b
        bt = min(max(bt, 1), n)
        if not rr:
            yield draw.choice(n, bt, replace=False, shuffle=False)
            continue
        if pos + bt > n:
            perm, pos = draw.permutation(n), 0
        yield perm[pos:pos + bt]
        pos += bt


def prox_slopes(Z, G, c, square):
    """Slope g+ of each row's loss at u, u = Z - c g+ (c > 0 per row): the implicit step. Softmax: Newton with Sherman-Morrison; labels read off G."""
    if square:
        return G / (1.0 + c)[:, None]
    m = len(Z)
    at = np.arange(m)
    y = G.argmin(axis=1)
    dead = np.abs(G).max(axis=1) < 1e-12
    u = Z.copy()
    cc = c[:, None]
    for _ in range(8):
        e = np.exp(u - u.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        g = p.copy()
        g[at, y] -= 1.0
        F = u - Z + cc * g
        Dinv = 1.0 / (1.0 + cc * p)
        a, q = Dinv * F, Dinv * p
        u -= a + cc * q * ((p * a).sum(axis=1) / (1.0 - c * (p * q).sum(axis=1)))[:, None]
    e = np.exp(u - u.max(axis=1, keepdims=True))
    g = e / e.sum(axis=1, keepdims=True)
    g[at, y] -= 1.0
    g[dead] = 0.0
    return g


def run(prob, o, seed, rec):
    b = int(o["b"]) or prob.b
    w = prob.start(seed)
    m_, v = np.zeros_like(w), np.zeros_like(w)
    W, M = prob.matrices(w), prob.matrices(m_)
    Wh = W[-1]                                                                   # the head matrix, K x d (a view on w)
    K, d = Wh.shape
    square = prob.n > 0 and K == W[0].shape[1]                                   # net:auto: output size = input size (squared loss)
    flat = np.ones(w.shape, bool)
    for x in prob.matrices(flat):
        x[...] = False
    flat[-K:] = False                                                            # the head's bias is the last K entries of w (all five nets)
    bh = w[-K:]
    mom, nest, clip = o["mom"], int(o["nest"]), o["clip"]
    nu = mom if o["nu"] < 0 else o["nu"]
    if o["scale"] in ("spec", "jordan"):
        r = [a.shape[0] / a.shape[1] for a in W]
        if o["scale"] == "jordan":
            r = [max(1.0, x) for x in r]
        c0 = np.mean([math.sqrt(max(a.shape)) for a in W]) / np.mean([math.sqrt(x) for x in r])
        fac = [c0 * math.sqrt(x) for x in r]
    else:
        fac = [math.sqrt(max(a.shape)) for a in W]
    ll = int(o["ll"])
    if ll in (0, 4, 5, 6, 7, 8):
        flat[-K:] = True
        if int(o["head"]):
            prob.matrices(flat)[-1][...] = True
            W, M = W[:-1], M[:-1]
            fac = _fac(o, W)
    else:
        W, M, fac = W[:-1], M[:-1], fac[:-1]
    gfa, gfl = o["gfa"], o["gfl"]
    h = np.zeros_like(w) if gfa > 0 else None
    if h is not None and int(o["gfo"]) in (3, 4):
        lam = np.zeros(w.shape)
        lam[(~flat) if int(o["gfo"]) == 3 else flat] = gfl
        if ll != 0:
            lam[-K:] = 0.0
            lam[_headmask(prob, w.shape)] = 0.0
    else:
        lam = gfl
    b1 = max(0.9, mom)
    mv = np.zeros(int(flat.sum()))
    ema = o["ema"] > 0
    A_ = w.copy() if ema else None
    H = max(1.0, o["ema"] * prob.n / b)
    dg = o["dg"] if ema else 0.0
    if dg > 0:
        E2, Y, T1, T2 = w.copy(), np.empty_like(w), 1.0, 1.0
    lrl, llm, ridge = o["lrl"], o["llm"], prob.lam
    diag = ll == 0 and int(o["diag"])
    tab = ll in (1, 3, 4) or diag
    snap = [None, None, None, None]                                            # W0, b0, tW0, tb0 (ll 8)
    if ll in (7, 8):
        FA, seen = np.zeros((prob.n, d)), np.zeros(prob.n, bool)
        FY = np.zeros((prob.n, K)) if square else np.zeros(prob.n, np.int64)
    acc, mark = np.zeros(4), prob.n
    if tab:
        TG, TA, seen = np.zeros((prob.n, K)), np.zeros((prob.n, d)), np.zeros(prob.n, bool)
        SW, Sb, ns = np.zeros((K, d)), np.zeros(K), 0
    DW, Db = np.zeros((K, d)), np.zeros(K)
    rec.note_memory((prob.n * (K + d) if ll in (7, 8) else 0) + (3 if ema else 2) * w.size + (2 * w.size if dg > 0 else 0) + (w.size if h is not None else 0) + (prob.n * (K + d) if tab else 0))
    clock = rec
    if ll == 6:                                                                  # the oracle's schedule and batch ramp follow the batch rows, not the charged reads
        clock = _Clock(prob.n)
    for t, idx in enumerate(stream(prob, o, seed, clock, b), 1):
        if ll == 6:
            clock.rows += len(idx)
        idx = np.asarray(idx)
        fs = []
        _, g = prob.loss_grad(w, idx, fs)
        G, A = fs[0]
        mb = len(idx)
        if G.shape[0] != mb:
            raise ValueError("head factors do not have one row per example")
        if ll == 4:
            _cv(G, A, idx, TG, TA, seen, SW, Sb, prob.matrices(g)[-1], g[-K:], o["cva"])
        elif ll == 7:
            _ftab(G, A, idx, FA, FY, seen, Wh, bh, square, prob.matrices(g)[-1], g[-K:], o["cva"], ridge)
        elif ll == 8:
            _svrg(G, A, idx, FA, FY, seen, Wh, bh, square, prob.matrices(g)[-1], g[-K:], o["cva"], ridge, snap, (t - 1) % int(o["kf"]) == 0)
        elif ll == 6:
            _, gfull = prob.loss_grad(w, None)
            prob.matrices(g)[-1][...] = prob.matrices(gfull)[-1]
            g[-K:] = gfull[-K:]
        elif ll == 5:
            si = (A * A).sum(axis=1) + 1.0
            Gp = prox_slopes(A @ Wh.T + bh, G, lrl * si / float(si.mean()), square)
            prob.matrices(g)[-1][...] = Gp.T @ A / mb + ridge * Wh
            g[-K:] = Gp.mean(axis=0) + ridge * bh
        if h is not None:
            h += (1 - gfa) * (g - h)
            g = g + lam * h
        s = schedule(o, clock.passes())
        for a, c, gg, f in zip(W, M, prob.matrices(g)[:len(W)], fac):
            c += (1 - mom) * (gg - c)
            D = (nu * c + (1 - nu) * gg) if nest else c
            U = f * polar(D / (1 - mom ** t))
            if clip > 0:
                lim = clip * math.sqrt(float((U * U).mean()))
                np.clip(U, -lim, lim, out=U)
            a -= o["lr"] * s * U
        if ll in (4, 5, 6, 7, 8):
            pass
        elif ll == 0:
            if diag:
                _diag(G, A, idx, TG, TA, seen, SW, Sb, acc, rec)
                ns = int(seen.sum())
                if rec.passes() * prob.n >= mark:
                    mark += prob.n
                    if acc[1] > 0:
                        rec.log(rho=acc[0] / acc[1], beta=acc[2] / max(acc[3], 1e-300))
                    acc[:] = 0.0
        else:
            _head(G, A, idx, Wh, bh, o, s, ll, lrl, llm, ridge, square, tab, DW, Db, TG if tab else None, TA if tab else None, seen if tab else None,
                  SW if tab else None, Sb if tab else None)
        # ---- Adam on the vectors other than the head's bias (as the rival)
        gf = g[flat]
        mv += (1 - b1) * (gf - mv)
        v[flat] += 0.001 * (gf * gf - v[flat])
        w[flat] -= o["lra"] * s * (mv / (1 - b1 ** t)) / (np.sqrt(v[flat] / (1 - 0.999 ** t)) + 1e-8)
        out = w
        if ema:
            al = max(1.0 / t, 1.0 / H)
            A_ += al * (w - A_)
            out = A_
            if dg > 0:
                E2 += al * (A_ - E2)
                T1 += al * (t - T1)
                T2 += al * (T1 - T2)
                gam = (t - T1) / (T1 - T2) if T1 - T2 > 1e-12 else 0.0
                np.subtract(A_, E2, out=Y)
                Y *= dg * gam
                Y += A_
                out = Y
        if rec(out):
            return


def _headmask(prob, shape):
    f = np.zeros(shape, bool)
    prob.matrices(f)[-1][...] = True
    return f

def _head(G, A, idx, Wh, bh, o, s, ll, lrl, llm, ridge, square, tab, DW, Db, TG, TA, seen, SW, Sb):
    """One step of the head (ll 1-3); the table (TG, TA, seen, SW, Sb) is updated in place."""
    mb = len(idx)
    si = (A * A).sum(axis=1) + 1.0
    eta = lrl * s / float(si.mean())
    if tab:
        new = ~seen[idx]
        if new.any():
            j = idx[new]
            TG[j], TA[j], seen[j] = G[new], A[new], True
            SW += G[new].T @ A[new]
            Sb += G[new].sum(axis=0)
        oG, oA = TG[idx], TA[idx]
        ns = int(seen.sum())
        meanW, meanb = SW / ns, Sb / ns
    if ll == 1:
        Gc = G
        dW = (Gc.T @ A - oG.T @ oA) / mb + meanW
        db = (Gc - oG).mean(axis=0) + meanb
    else:
        Z = A @ Wh.T + bh
        if ll == 3:
            Z = Z + eta * (oG * ((oA * A).sum(axis=1) + 1.0)[:, None] - A @ meanW.T - meanb)
        Gc = prox_slopes(Z, G, eta * si, square)
        dW = Gc.T @ A / mb
        db = Gc.mean(axis=0)
        if ll == 3:
            dW += meanW - oG.T @ oA / mb
            db += meanb - oG.mean(axis=0)
    if tab:
        SW += Gc.T @ A - oG.T @ oA
        Sb += (Gc - oG).sum(axis=0)
        TG[idx], TA[idx] = Gc, A
    dW += ridge * Wh
    db += ridge * bh
    if llm > 0:
        DW += (1 - llm) * (dW - DW)
        Db += (1 - llm) * (db - Db)
        dW, db = DW, Db
    Wh -= eta * dW
    bh -= eta * db


def _diag(G, A, idx, TG, TA, seen, SW, Sb, acc, rec):
    """Passive SAGA table of the explicit head slopes and its statistics (ll = 0, diag = 1)."""
    mb = len(idx)
    old = seen[idx]
    gbar = G.T @ A / mb
    g2 = (G * G).sum(axis=1) * (A * A).sum(axis=1)
    cross = ((G @ gbar) * A).sum(axis=1)
    dev = g2 - 2 * cross + float((gbar * gbar).sum())                   # |g_i - gbar|^2
    if old.any() and seen.sum() > 0:
        oG, oA = TG[idx], TA[idx]
        dt = g2 + (oG * oG).sum(axis=1) * (oA * oA).sum(axis=1) - 2 * (G * oG).sum(axis=1) * (A * oA).sum(axis=1)
        acc[0] += float(dt[old].sum())
        acc[1] += float(dev[old].sum())
        mW = SW / int(seen.sum())
        acc[2] += float(((mW - gbar) ** 2).sum())
        acc[3] += float(dev.sum()) / mb ** 2
    new = ~old
    if new.any():
        j = idx[new]
        TG[j], TA[j], seen[j] = G[new], A[new], True
        SW += G[new].T @ A[new]
        Sb += G[new].sum(axis=0)
    o = old
    if o.any():
        j = idx[o]
        SW += G[o].T @ A[o] - TG[j].T @ TA[j]
        Sb += (G[o] - TG[j]).sum(axis=0)
        TG[j], TA[j] = G[o], A[o]


def _fac(o, W):
    if o["scale"] in ("spec", "jordan") and W:
        r = [a.shape[0] / a.shape[1] for a in W]
        if o["scale"] == "jordan":
            r = [max(1.0, x) for x in r]
        c0 = np.mean([math.sqrt(max(a.shape)) for a in W]) / np.mean([math.sqrt(x) for x in r])
        return [c0 * math.sqrt(x) for x in r]
    return [math.sqrt(max(a.shape)) for a in W]


def _cv(G, A, idx, TG, TA, seen, SW, Sb, gW, gb, cva):
    """ll 4: SAGA control variate on the head's gradient (in place on gW, gb, views on g), then the table refresh. Unseen rows join at first visit."""
    mb = len(idx)
    new = ~seen[idx]
    if new.any():
        j = idx[new]
        TG[j], TA[j], seen[j] = G[new], A[new], True
        SW += G[new].T @ A[new]
        Sb += G[new].sum(axis=0)
    ns = int(seen.sum())
    oG, oA = TG[idx], TA[idx]
    gW -= cva * (oG.T @ oA / mb - SW / ns)
    gb -= cva * (oG.mean(axis=0) - Sb / ns)
    SW += G.T @ A - oG.T @ oA
    Sb += (G - oG).sum(axis=0)
    TG[idx], TA[idx] = G, A


class _Clock:
    def __init__(self, n):
        self.n, self.rows = n, 0

    def passes(self):
        return self.rows / self.n


def _ftab(G, A, idx, FA, FY, seen, Wh, bh, square, gW, gb, cva, ridge):
    """ll 7: refresh the feature table for the batch rows (labels read off G at the current head), then the head gradient over the table."""
    if square:
        FY[idx] = A @ Wh.T + bh - G                                          # targets: z - r
    else:
        y = G.argmin(axis=1)
        live = np.abs(G).max(axis=1) >= 1e-12
        old = seen[idx] & ~live
        y[old] = FY[idx[old]]
        FY[idx] = y
    FA[idx] = A
    seen[idx] = True
    S = np.flatnonzero(seen)
    F = FA[S]
    Z = F @ Wh.T + bh
    if square:
        R = Z - FY[S]
    else:
        E = np.exp(Z - Z.max(axis=1, keepdims=True))
        R = E / E.sum(axis=1, keepdims=True)
        R[np.arange(len(S)), FY[S]] -= 1.0
    tW = R.T @ F / len(S) + ridge * Wh
    tb = R.mean(axis=0) + ridge * bh
    gW *= 1.0 - cva
    gW += cva * tW
    gb *= 1.0 - cva
    gb += cva * tb


def _slopes(Z, y, square):
    if square:
        return Z - y
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    R = E / E.sum(axis=1, keepdims=True)
    R[np.arange(len(Z)), y] -= 1.0
    return R


def _svrg(G, A, idx, FA, FY, seen, Wh, bh, square, gW, gb, cva, ridge, snap, renew):
    """ll 8: refresh the feature table for the batch rows; every kf steps a new snapshot of the head and its full gradient over the table."""
    if square:
        y = A @ Wh.T + bh - G
    else:
        y = G.argmin(axis=1)
        live = np.abs(G).max(axis=1) >= 1e-12
        old = seen[idx] & ~live
        y[old] = FY[idx[old]]
    FY[idx] = y
    FA[idx] = A
    seen[idx] = True
    if renew or snap[0] is None:
        S = np.flatnonzero(seen)
        F = FA[S]
        R = _slopes(F @ Wh.T + bh, FY[S], square)
        snap[:] = [Wh.copy(), bh.copy(), R.T @ F / len(S), R.mean(axis=0)]
    W0, b0, tW0, tb0 = snap
    R0 = _slopes(A @ W0.T + b0, y, square)
    mb = len(idx)
    gW -= cva * (R0.T @ A / mb + ridge * W0 - tW0 - ridge * W0)
    gb -= cva * (R0.mean(axis=0) - tb0)
