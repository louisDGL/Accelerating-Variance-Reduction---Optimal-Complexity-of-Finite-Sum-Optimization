"""Independent rewriting of the published variants of Adam, from the rendered pages of their papers, compared with the
benchmark files iterate by iterate. Also counts the component gradients charged. Usage (root of a private copy):
    python3 work/reimpl.py DATASET UPDATES"""
import importlib, math, os, sys
import numpy as np
sys.path.insert(0, 'adam/bench'); sys.path.insert(0, 'adam/bench/methods')
import core

ds, T = sys.argv[1], int(sys.argv[2])
p = core.load_problem(ds, 'main', 'scaled')
n, K, d, lam, b = p.n, p.K, p.d, p.lam, p.b
X, y = p._X, p._y
Y = np.eye(K)[y]
SEED = 3


class Stub:
    """Recorder that keeps every iterate and stops after T updates."""
    def __init__(self):
        p.grads, p.matrix = 0, 0.0
        self.it, self.stop, self.charge = [], False, []
    def room(self, c): return True
    def note_memory(self, c): pass
    def after_update(self, W):
        self.it.append(np.array(W)); self.charge.append(p.grads); self.stop = len(self.it) >= T


def smax(Z):
    E = np.exp(Z - Z.max(1, keepdims=True)); return E / E.sum(1, keepdims=True)
def grad(W, B=None, lab=None):
    Xb = X if B is None else X[B]
    L = Y if B is None else (Y[B] if lab is None else lab)
    return np.asarray(((smax(Xb @ W.T) - L).T @ Xb) / Xb.shape[0]) + lam * W
def hvp(W, V, B):
    P = smax(X[B] @ W.T); A = X[B] @ V.T
    return np.asarray((P * (A - (P * A).sum(1, keepdims=True))).T @ X[B]) / len(B) + lam * V


def mine(name, c):
    """Yields x_1, x_2, ... written from the page of the paper."""
    S = core.batches(p, SEED, b); x = np.zeros((K, d)); O = np.zeros_like
    lr = c.get('lr'); al = lambda t: lr / (1 + (t - 1) * b / n)          # protocol schedule, t = 1, 2, ...
    if name == 'zm_nadam':
        mu = lambda t: .99 * (1 - .5 * .96 ** (t / 250)); m, v, Pi = O(x), O(x), 1.
        for t in range(1, T + 1):
            g = grad(x, next(S)); Pi *= mu(t); m = .99 * m + .01 * g; v = .999 * v + .001 * g * g
            mb = (1 - mu(t)) * g / (1 - Pi) + mu(t + 1) * m / (1 - Pi * mu(t + 1))
            x = x - al(t) * mb / (np.sqrt(v / (1 - .999 ** t)) + 1e-8); yield x
    elif name == 'zm_amsgrad':
        m, v, h = O(x), O(x), O(x)
        for t in range(1, T + 1):
            g = grad(x, next(S)); m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; h = np.maximum(h, v)
            x = x - al(t) * np.where(h > 0, m / np.sqrt(np.where(h > 0, h, 1)), 0); yield x
    elif name == 'zm_adabelief':
        m, s = O(x), O(x)
        for t in range(1, T + 1):
            g = grad(x, next(S)); m = .9 * m + .1 * g; s = .999 * s + .001 * (g - m) ** 2 + 1e-8
            x = x - al(t) * (m / (1 - .9 ** t)) / (np.sqrt(s / (1 - .999 ** t)) + 1e-8); yield x
    elif name == 'zm_adan2':
        b1, b2, b3 = .02, .08, .01
        for k in range(T):
            g = grad(x, next(S))
            if k == 0: m, v, nn = g, O(x), g * g
            else:
                D = g - go; m = (1 - b1) * m + b1 * g; v = D if k == 1 else (1 - b2) * v + b2 * D
                nn = (1 - b3) * nn + b3 * (g + (1 - b2) * D) ** 2
            go = g; x = x - al(k + 1) / (np.sqrt(nn) + 1e-8) * (m + (1 - b2) * v); yield x
    elif name == 'zm_adan':                                             # the page's recursion from zeros
        b1, b2, b3 = .02, .08, .01; m, v, nn, go = O(x), O(x), O(x), None
        for k in range(T):
            g = grad(x, next(S)); D = O(x) if go is None else g - go
            m = (1 - b1) * m + b1 * g; v = (1 - b2) * v + b2 * D; nn = (1 - b3) * nn + b3 * (g + (1 - b2) * D) ** 2
            go = g; x = x - al(k + 1) / (np.sqrt(nn) + 1e-8) * (m + (1 - b2) * v); yield x
    elif name in ('zm_adopt', 'zm_adopt_clip'):
        g0 = grad(x, next(S)); v = g0 * g0; m = O(x)
        for t in range(1, T + 1):
            g = grad(x, next(S)); r = g / np.maximum(np.sqrt(v), 1e-6)
            if name == 'zm_adopt': m = r if t == 1 else .9 * m + .1 * r
            else: m = .9 * m + .1 * np.minimum(np.maximum(r, -t ** .25), t ** .25)
            x = x - al(t) * m; v = .9999 * v + .0001 * g * g; yield x
    elif name == 'zm_ademamix':
        Tt = 100 * n / b; m1, m2, v = O(x), O(x), O(x); ls, l3 = math.log(.9), math.log(.9999)
        for t in range(1, T + 1):
            g = grad(x, next(S)); u = t / Tt; b3 = min(math.exp(ls * l3 / ((1 - u) * l3 + u * ls)), .9999)
            m1 = .9 * m1 + .1 * g; m2 = b3 * m2 + (1 - b3) * g; v = .999 * v + .001 * g * g
            x = x - al(t) * (m1 / (1 - .9 ** t) + min(8 * u, 8) * m2) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8); yield x
    elif name == 'zm_lion':
        m = O(x)
        for t in range(1, T + 1):
            g = grad(x, next(S)); x = x - al(t) * np.sign(.9 * m + .1 * g); m = .99 * m + .01 * g; yield x
    elif name == 'sf_dog':
        xs, rs, G, rb = [], [], 0., c['alpha'] * 1.0
        num, den = O(x), 0.
        for t in range(T):
            g = grad(x, next(S)); rb = max(rb, np.linalg.norm(x)); G += (g * g).sum()
            num = num + rb * x; den += rb; x = x - rb / math.sqrt(G) * g; yield num / den
    elif name == 'sf_prodigy':
        dk, r, s, m, v = 1e-6, 0., O(x), O(x), O(x); H = round(c['horizon'] * n / b); q = math.sqrt(.999)
        for k in range(T):
            g = grad(x, next(S)); ga = c['gamma'] * (1 + math.cos(math.pi * k / H)) / 2
            m = .9 * m + .1 * dk * g; v = .999 * v + .001 * dk ** 2 * g * g
            r = q * r + (1 - q) * ga * dk ** 2 * (g * (0 - x)).sum(); s = q * s + (1 - q) * ga * dk ** 2 * g
            x = x - ga * dk * m / (np.sqrt(v) + dk * 1e-8); dk = max(dk, r / np.abs(s).sum()); yield x
    elif name == 'sf_sfadam':
        z, v, ss, Tw = x, O(x), 0., c['warmup'] * n / b
        for t in range(1, T + 1):
            yy = .1 * z + .9 * x; g = grad(yy, next(S)); v = .95 * v + .05 * g * g
            gt = lr * math.sqrt(1 - .95 ** t) * min(1, t / Tw); z = z - gt * g / (np.sqrt(v) + 1e-8)
            ss += gt ** 2; cc = gt ** 2 / ss; x = (1 - cc) * x + cc * z; yield x
    elif name == 'zp_adahessian':
        rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[1]); m, v = O(x), O(x)
        for t in range(1, T + 1):
            B = next(S); g = grad(x, B); z = rng.integers(0, 2, size=x.shape) * 2. - 1; D = z * hvp(x, z, B)
            m = .9 * m + .1 * g; v = .999 * v + .001 * D * D
            x = x - al(t) * (m / (1 - .9 ** t)) / np.sqrt(v / (1 - .999 ** t)) ** c['k']; yield x
    elif name == 'zp_sophia':
        rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[1]); m, h = O(x), O(x)
        for t in range(1, T + 1):
            B = next(S); m = .96 * m + .04 * grad(x, B)
            if t % 10 == 1:
                s = np.sort(rng.choice(B, 64, replace=False)); P = smax(X[s] @ x.T); u = rng.random(64)
                lab = np.eye(K)[np.minimum((np.cumsum(P, 1) < u[:, None]).sum(1), K - 1)]
                gh = grad(x, s, lab) - lam * x; h = .99 * h + .01 * (64 * gh * gh + lam)
            x = x - al(t) * np.clip(m / np.maximum(c['gamma'] * h, 1e-12), -1, 1); yield x
    elif name == 'zp_shampoo':
        L, R, gb = c['eps'] * np.eye(K), c['eps'] * np.eye(d), O(x)
        root = lambda M: (lambda w, U: (U * w ** -.25) @ U.T)(*np.linalg.eigh(M))
        for t in range(1, T + 1):
            g = grad(x, next(S)); L = L + g @ g.T; R = R + g.T @ g; gb = .9 * gb + .1 * g
            if (t - 1) % 50 == 0: A, C = root(L), root(R)
            x = x - lr * A @ gb @ C; yield x
    elif name == 'zp_soap':
        b2 = c['beta2']; m, v = O(x), O(x)
        for t in range(1, T + 1):
            g = grad(x, next(S))
            if t == 1:
                L, R = (1 - b2) * g @ g.T, (1 - b2) * g.T @ g
                QL, QR = np.linalg.eigh(L)[1][:, ::-1], np.linalg.eigh(R)[1][:, ::-1]
            gp = QL.T @ g @ QR; m = .95 * m + .05 * g; v = b2 * v + (1 - b2) * gp * gp
            N = (QL.T @ m @ QR / (1 - .95 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-8); x = x - al(t) * QL @ N @ QR.T
            if t > 1: L, R = b2 * L + (1 - b2) * g @ g.T, b2 * R + (1 - b2) * g.T @ g
            if t % 10 == 0: QL, QR = np.linalg.qr(L @ QL)[0], np.linalg.qr(R @ QR)[0]
            yield x
    elif name == 'zv_mars':
        xo, m, v = x, O(x), O(x)
        for t in range(1, T + 1):
            B = next(S); g = grad(x, B); cc = g + c['gamma'] * .95 / .05 * (g - grad(xo, B))
            nc = np.linalg.norm(cc); cc = cc / nc if nc > 1 else cc; m = .95 * m + .05 * cc; v = .99 * v + .01 * cc * cc
            xo = x; x = x - al(t) * (m / (1 - .95 ** t)) / (np.sqrt(v / (1 - .99 ** t)) + 1e-8); yield x
    elif name in ('zv_vradam', 'zv_vradam_sr'):
        k, out = 0, 0
        while True:
            w, G, m, v = x, grad(x), O(x), O(x)
            for k in range(1, round(n / b) + 1):
                B = next(S); g = grad(x, B) - grad(w, B) + G; m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
                x = x - lr * c['gamma'] ** out * (m / (1 - .9 ** k)) / np.sqrt(v / (1 - .999 ** k) + 1e-8); yield x
            out += 1


CFG = {'zm_nadam': dict(lr=.01), 'zm_amsgrad': dict(lr=.01), 'zm_adabelief': dict(lr=.01), 'zm_adan': dict(lr=.01),
       'zm_adan2': dict(lr=.01), 'zm_adopt': dict(lr=1e-4), 'zm_adopt_clip': dict(lr=.01), 'zm_ademamix': dict(lr=.01),
       'zm_lion': dict(lr=1e-3), 'sf_dog': dict(alpha=1e-2), 'sf_prodigy': dict(gamma=1., horizon=5.),
       'sf_sfadam': dict(lr=.01, warmup=.5), 'zp_adahessian': dict(lr=.15, k=.5), 'zp_sophia': dict(lr=4e-3, gamma=.05),
       'zp_shampoo': dict(lr=.25, eps=1e-4), 'zp_soap': dict(lr=.016, beta2=.98), 'zv_mars': dict(lr=.01, gamma=.1),
       'zv_vradam': dict(lr=.01, gamma=.8), 'zv_vradam_sr': dict(lr=.01, gamma=.8)}
print(f"{ds}: n {n} d {d} K {K} b {b}, {T} updates ({T*b/n:.1f} passes of batches)")
for name, c in CFG.items():
    mod = importlib.import_module(name); r = Stub()
    with np.errstate(all='ignore'):
        mod.run(p, c, SEED, r)
        e = nrm = 0.
        for A, B in zip(r.it, mine(name, c)):
            e = max(e, float(np.abs(A - B).max())); nrm = max(nrm, float(np.abs(A).max()))
    print(f"{name:15s} largest |difference| over {len(r.it)} iterates {e:.1e}  (largest entry {nrm:.2g})   "
          f"charged/update {r.charge[-1]/T/b:.3f} b", flush=True)
