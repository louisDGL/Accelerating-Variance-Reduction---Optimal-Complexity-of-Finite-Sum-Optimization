"""qning_miso: the published rivals of the Cyanure toolbox, QNing-MISO (Lin, Mairal, Harchaoui, arXiv 1610.00960v4, Algorithms 1-2) and Catalyst-MISO (arXiv 1712.05654,
Algorithm 2, one-pass criterion C3 with the dual warm start of its Section 5.3), written for multinomial logistic regression with a ridge. Not a new method: a stronger rival.

MISO-Prox (Lin, Mairal, Harchaoui 2015, arXiv 1506.02186, delta = min(1, mu n / (2 (L - mu)))) on h(W) = f(W) + kappa/2 |W - C|^2, f = mean loss + lam/2 |W|^2:
each row i keeps a lower bound whose minimizer is (kappa C - R_i' x_i)/mu, mu = lam + kappa, so the iterate is W = (kappa/mu) C - X'R/(mu n) with a table R (n x K)
of mixed residuals; a visit of row i: R_i <- (1 - delta) R_i + delta (softmax(W x_i) - e_y). One read per visit. A change of the centre C keeps the table
(the dual warm start: W moves by kappa/mu times the move of C).
mode 0: QNing, L-BFGS (memory `mem`, H0 = I/kappa) on the Moreau envelope, one MISO pass per call of ApproxGradient, F estimated by h(z) (one more pass of reads),
        line search eta in {1, 1/2, 1/4, 1/8, 0} on F_test <= F_k - |g_k|^2/(4 kappa); kappa = L/(2n) times `kappa`.
mode 1: Catalyst, one MISO pass per outer step (C3), Nesterov extrapolation with q = lam/(lam + kappa); kappa = (L - lam)/(n + 1) - lam times `kappa`.
mode 2: MISO alone (kappa = 0).
mode 3: Catalyst-SAGA (C3, one pass of batch-one SAGA with step 1/(3 (L + mu)) and its table kept, warm start z0 = x_k + kappa/(kappa+lam) (y_k - y_{k-1}), the rule (C1) for smooth f);
        kappa as in mode 1; the table starts with one full pass of residuals.
L = max_i |x_i|^2 / 2 (softmax curvature bound; `lmean` = 1: the mean instead)."""
import numpy as np

KNOBS = {"mode": 0, "kappa": 1.0, "mem": 100, "rowdelta": 0, "lmean": 0, "block": 16}


def _softmax_res(v, y):
    e = np.exp(v - v.max())
    e /= e.sum()
    e[y] -= 1.0
    return e


def run(prob, knobs, seed, rec):
    if prob.kind != "linear":
        raise ValueError("qning_miso: linear models only")
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    mode, mem, blk = int(knobs["mode"]), int(knobs["mem"]), int(knobs["block"])
    rng = np.random.default_rng(seed)
    squares, _ = prob.feature_stats()                               # one pass, charged
    squares = np.asarray(squares, dtype=float)
    Lrow = squares / 2.0                                            # curvature bound of each row's loss
    L = Lrow.mean() if knobs["lmean"] else Lrow.max()
    if mode == 0:
        kappa = knobs["kappa"] * L / (2 * n)
    elif mode in (1, 3):
        kappa = knobs["kappa"] * max((L - lam) / (n + 1) - lam, 0.0)
    else:
        kappa = 0.0
    mu = lam + kappa
    if knobs["rowdelta"]:
        delta = np.minimum(1.0, mu * n / (2 * np.maximum(Lrow, 1e-300)))
    else:
        delta = np.full(n, min(1.0, mu * n / (2 * L)))
    y = np.asarray(prob.labels())
    W = prob.start(seed).astype(float)
    C = W.copy()
    R = np.zeros((n, K))
    rec.note_memory(R.size + (2 * mem * K * d if mode == 0 else 2 * K * d))
    state = {"over": False, "report": None}                        # QNing reports its last accepted z (its output), not a trial point

    def shift(newC):                                                # dual warm start: same table, new centre
        nonlocal C
        if kappa > 0:
            W[...] += (kappa / mu) * (newC - C)
        C = newC.copy()

    def miso_pass():
        order = rng.permutation(n)
        scale = 1.0 / (mu * n)
        for s in range(0, n, blk):
            idx = np.sort(order[s:s + blk])
            X = prob.rows(idx)                                      # paid: one read per row, each row evaluated once below (np.asarray: out of the meter's sight)
            X = np.asarray(X.toarray() if hasattr(X, "toarray") else X)
            for j, i in enumerate(idx):
                x = X[j]
                r = _softmax_res(W @ x, y[i])
                dR = delta[i] * (r - R[i])
                R[i] += dR
                W[...] -= scale * np.outer(dR, x)
            if rec(W if state["report"] is None else state["report"]):
                state["over"] = True
                return

    saga = {}

    def saga_pass():
        if not saga:
            saga["T"] = prob.full_residuals(W)                       # one pass
            saga["A"] = prob.full_backproject(saga["T"]) / n
        T, A = saga["T"], saga["A"]
        eta = 1.0 / (3 * (L + mu))
        order = rng.permutation(n)
        for s in range(0, n, blk):
            idx = np.sort(order[s:s + blk])
            X = prob.rows(idx)                                      # paid: one read per row, each row evaluated once below
            X = np.asarray(X.toarray() if hasattr(X, "toarray") else X)
            for j, i in enumerate(idx):
                x = X[j]
                r = _softmax_res(W @ x, y[i])
                dT = r - T[i]
                G = np.outer(dT, x)
                W[...] -= eta * (G + A + lam * W + kappa * (W - C))
                A += G / n
                T[i] = r
            if rec(W):
                state["over"] = True
                return

    def approx_gradient(x):
        shift(x)
        miso_pass()
        if state["over"]:
            return None
        z = W.copy()
        Fa = prob.loss(z) + 0.5 * kappa * float(np.vdot(z - x, z - x))   # one pass of reads
        return kappa * (x - z), Fa, z

    if mode == 2:
        while not state["over"]:
            miso_pass()
        return

    if mode in (1, 3):
        q = lam / (lam + kappa)
        alpha = np.sqrt(q)
        x_prev = W.copy()
        while True:
            (miso_pass if mode == 1 else saga_pass)()
            if state["over"]:
                return
            xk = W.copy()
            a2 = alpha * alpha
            alpha_new = 0.5 * (-(a2 - q) + np.sqrt((a2 - q) ** 2 + 4 * a2))
            beta = alpha * (1 - alpha) / (a2 + alpha_new)
            shift(xk + beta * (xk - x_prev))
            x_prev, alpha = xk, alpha_new
            rec.log(step=beta)

    # mode 0: QNing
    x = W.copy()
    out = approx_gradient(x)
    if out is None:
        return
    g, F, z = out
    state["report"] = z
    S, Y = [], []

    def hmul(v):
        qv = v.copy()
        al = []
        for s_, y_ in zip(reversed(S), reversed(Y)):
            a = float(np.vdot(s_, qv)) / float(np.vdot(y_, s_))
            qv -= a * y_
            al.append(a)
        qv /= kappa
        for (s_, y_), a in zip(zip(S, Y), reversed(al)):
            b = float(np.vdot(y_, qv)) / float(np.vdot(y_, s_))
            qv += (a - b) * s_
        return qv

    while True:
        Hg = hmul(g)
        for eta in (1.0, 0.5, 0.25, 0.125, 0.0):
            xt = x - (eta * Hg + (1 - eta) * g / kappa)
            out = approx_gradient(xt)
            if out is None:
                return
            gt, Ft, zt = out
            if Ft <= F - float(np.vdot(g, g)) / (4 * kappa) or eta == 0.0:
                break
        rec.log(step=eta)
        s_, y_ = xt - x, gt - g
        if float(np.vdot(s_, y_)) > 1e-12 * np.sqrt(float(np.vdot(s_, s_)) * float(np.vdot(y_, y_))):
            S.append(s_)
            Y.append(y_)
            if len(S) > mem:
                S.pop(0)
                Y.pop(0)
        x, g, F, z = xt, gt, Ft, zt
        state["report"] = z
        if rec(z):
            return
