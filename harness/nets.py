"""Small neural networks in numpy, for ideas that should not stop at linear models. EXPERIMENTAL: a first look, not a benchmark.

    "net:fashion"    784-128-10, ReLU, images of Fashion-MNIST
    "net:letter"     16-64-64-64-26, tanh, the letters of the task "letter"
    "net:auto"       an autoencoder 64-48-8-48-64, tanh, the digits of optdigits, squared error
    "net:pen"        two attention blocks (width 32, two heads) on the eight points of a pen stroke, ten digits
    "net:satellite"  36-64-6, GELU: the quick one

Each has 5,000 training rows.

The objective is the mean training loss plus (1e-4 / 2) |w|^2, w the vector of all the weights. A method sees the same `prob` as for linear models: start, batches,
grad, loss, loss_grad, matrices (the weight matrices, as views on w), factors (for each matrix the pair (G, A) with gradient G^T A / rows). There is no optimal
value: the costs are the reads to reach the training loss that tuned Adam has after 5, 15 and 40 passes (lab.py nets)."""
import math

import numpy as np

import engine

RIDGE, BUDGET, LEVELS = 1e-4, 50.0, (5, 15, 40)


# ------------------------------------------------------------------ layers: forward keeps what backward needs
class Dense:
    def __init__(self, a, b):
        self.shapes = [(b, a), (b,)]

    def start(self, r):
        b, a = self.shapes[0]
        return [r.standard_normal((b, a)) * math.sqrt(2.0 / (a + b)), np.zeros(b)]

    def forward(self, w, x):
        self.x = x.reshape(-1, x.shape[-1])                                    # one product for all the positions of all the rows
        return (self.x @ w[0].T + w[1]).reshape(*x.shape[:-1], len(w[1]))

    def backward(self, w, g, dw, factors=None):
        G, A = g.reshape(-1, g.shape[-1]), self.x
        dw[0] += G.T @ A
        dw[1] += G.sum(axis=0)
        if factors is not None:
            factors.append((G, A))
        return (G @ w[0]).reshape(*g.shape[:-1], A.shape[1])


class Act:
    shapes = []

    def __init__(self, kind):
        self.kind = kind

    def start(self, r):
        return []

    def forward(self, w, x):
        if self.kind == "relu":
            self.d = x > 0
            return x * self.d
        if self.kind == "tanh":
            y = 1 - 2 / (1 + np.exp(2 * x))                                    # five times faster than np.tanh here
            self.d = 1 - y * y
            return y
        s = 1 / (1 + np.exp(-1.702 * x))                                       # GELU, in its quick form x sigmoid(1.702 x)
        self.d = s + 1.702 * x * s * (1 - s)
        return x * s

    def backward(self, w, g, dw, factors=None):
        return g * self.d


class Norm:
    """Layer normalization with a gain and an offset."""

    def __init__(self, d):
        self.shapes = [(d,), (d,)]

    def start(self, r):
        return [np.ones(self.shapes[0]), np.zeros(self.shapes[0])]

    def forward(self, w, x):
        c = x - x.mean(axis=-1, keepdims=True)
        self.s = np.sqrt((c * c).mean(axis=-1, keepdims=True) + 1e-5)
        self.z = c / self.s
        return self.z * w[0] + w[1]

    def backward(self, w, g, dw, factors=None):
        dw[0] += (g * self.z).reshape(-1, g.shape[-1]).sum(axis=0)
        dw[1] += g.reshape(-1, g.shape[-1]).sum(axis=0)
        h = g * w[0]
        return (h - h.mean(axis=-1, keepdims=True) - self.z * (h * self.z).mean(axis=-1, keepdims=True)) / self.s


class Place:
    """Adds a learned vector to each position of a sequence."""

    def __init__(self, t, d):
        self.shapes = [(t, d)]

    def start(self, r):
        return [0.1 * r.standard_normal(self.shapes[0])]

    def forward(self, w, x):
        return x + w[0]

    def backward(self, w, g, dw, factors=None):
        dw[0] += g.sum(axis=0)
        return g


def _turn(x):
    return np.ascontiguousarray(x.transpose(0, 1, 3, 2))


class Attention:
    def __init__(self, d, heads):
        self.h, self.parts = heads, [Dense(d, 3 * d), Dense(d, d)]
        self.shapes = self.parts[0].shapes + self.parts[1].shapes

    def start(self, r):
        return self.parts[0].start(r) + self.parts[1].start(r)

    def forward(self, w, x):
        m, t, d = x.shape
        q = self.parts[0].forward(w[:2], x).reshape(m, t, 3, self.h, d // self.h).transpose(2, 0, 3, 1, 4)
        self.q, self.k, self.v = (np.ascontiguousarray(z) for z in q)          # contiguous: numpy is ten times slower on the others
        s = self.q @ _turn(self.k) / math.sqrt(d // self.h)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        self.a = s / s.sum(axis=-1, keepdims=True)
        return self.parts[1].forward(w[2:], (self.a @ self.v).transpose(0, 2, 1, 3).reshape(m, t, d))

    def backward(self, w, g, dw, factors=None):
        m, t, d = g.shape
        later = [] if factors is not None else None
        g = np.ascontiguousarray(self.parts[1].backward(w[2:], g, dw[2:], later).reshape(m, t, self.h, d // self.h).transpose(0, 2, 1, 3))
        dv = _turn(self.a) @ g
        s = g @ _turn(self.v)
        s = self.a * (s - (s * self.a).sum(axis=-1, keepdims=True)) / math.sqrt(d // self.h)
        q = np.stack([s @ self.k, _turn(s) @ self.q, dv]).transpose(1, 3, 0, 2, 4).reshape(m, t, 3 * d)
        out = self.parts[0].backward(w[:2], q, dw[:2], factors)
        if factors is not None:
            factors[-1:] = later + factors[-1:]                                # last layers first, as everywhere
        return out


class Residual:
    """x + layers(x)"""

    def __init__(self, *layers):
        self.net = Chain(layers)
        self.shapes = self.net.shapes

    def start(self, r):
        return self.net.start(r)

    def forward(self, w, x):
        return x + self.net.forward(w, x)

    def backward(self, w, g, dw, factors=None):
        return g + self.net.backward(w, g, dw, factors)


class Mean:
    """Mean over the positions of a sequence."""
    shapes = []

    def start(self, r):
        return []

    def forward(self, w, x):
        self.t = x.shape[1]
        return x.mean(axis=1)

    def backward(self, w, g, dw, factors=None):
        return np.repeat(g[:, None, :] / self.t, self.t, axis=1)


class Chain:
    def __init__(self, layers):
        self.layers, self.shapes, self.cut = list(layers), [], []
        for q in self.layers:
            self.cut.append(slice(len(self.shapes), len(self.shapes) + len(q.shapes)))
            self.shapes += q.shapes

    def start(self, r):
        return [x for q in self.layers for x in q.start(r)]

    def forward(self, w, x):
        for q, c in zip(self.layers, self.cut):
            x = q.forward(w[c], x)
        return x

    def backward(self, w, g, dw, factors=None):
        for q, c in zip(reversed(self.layers), reversed(self.cut)):
            g = q.backward(w[c], g, dw[c], factors)
        return g


# ------------------------------------------------------------------ the problem
class Net:
    kind, sparse, targets, X_test = "network", False, (), None

    def __init__(self, name, chain, X, target, X_test, test, b, square=False):
        self.name, self.chain, self.X, self.y, self.Xt, self.yt, self.b, self.square = name, chain, X, target, X_test, test, b, square
        self.n, self.lam, self.lam_name = len(X), RIDGE, "main"
        self.sizes = [int(np.prod(s)) for s in chain.shapes]
        self.size, self.ends = sum(self.sizes), np.cumsum([0] + self.sizes)
        self.reset()
        self.f0, self.fref = self.objective(self.first(0)), 0.0

    def reset(self):
        self.grads, self.matrix, self.other, self.mults, self.formed = 0, 0.0, 0.0, 0.0, 0.0

    def split(self, w):
        return [w[a:b].reshape(s) for a, b, s in zip(self.ends, self.ends[1:], self.chain.shapes)]

    def first(self, seed):
        return np.concatenate([x.ravel() for x in self.chain.start(np.random.default_rng(np.random.SeedSequence([7, seed or 0])))])

    def _value(self, Z, y, slope):
        m = len(Z)
        if self.square:
            R = Z - y
            return 0.5 * float((R * R).sum()) / m, R
        top = Z.max(axis=1)
        E = np.exp(Z - top[:, None])
        s, at = E.sum(axis=1), np.arange(m)
        value = float((np.log(s) + top - Z[at, y]).mean())
        if slope:
            E /= s[:, None]
            E[at, y] -= 1.0
        return value, E

    def _pass(self, w, idx, factors=None):
        X, y = (self.X, self.y) if idx is None else (self.X[idx], self.y[idx])
        self.grads += len(X)
        self.mults += 2.0 * len(X) * self.size                               # for the dense layers of a row; the tokens of a sequence are not counted
        parts, dw = self.split(w), np.zeros(self.size)
        value, G = self._value(self.chain.forward(parts, X), y, True)
        self.chain.backward(parts, G, self.split(dw), factors)
        return value + 0.5 * RIDGE * float(w @ w), dw / len(X) + RIDGE * w

    def objective(self, w):
        parts, total = self.split(w), 0.0
        for k in range(0, self.n, 2000):
            Z = self.chain.forward(parts, self.X[k:k + 2000])
            total += self._value(Z, self.y[k:k + 2000], False)[0] * len(Z)
        return total / self.n + 0.5 * RIDGE * float(w @ w)

    def held_out(self, w):
        Z = self.chain.forward(self.split(w), self.Xt)
        value = self._value(Z, self.yt, False)[0]
        return [value if self.square else float((Z.argmax(axis=1) != self.yt).mean()), value]

    def grid(self, budget):
        return [0.25, 0.5, 0.75] + [1 + 0.5 * i for i in range(18)] + list(range(10, int(budget) + 1))

    def open(self, o):
        """What a method sees (engine.Door)."""
        def loss(w, idx=None):
            X, y = (self.X, self.y) if idx is None else (self.X[idx], self.y[idx])
            self.grads += len(X)
            self.mults += len(X) * self.size
            return self._value(self.chain.forward(self.split(w), X), y, False)[0] + 0.5 * RIDGE * float(w @ w)

        def factors(w, idx):
            """(G, A) for each weight matrix, last layer first; more rows than idx for the layers that see the positions of a sequence. Charges len(idx)."""
            out = []
            self._pass(w, idx, out)
            return out

        def hvp(w, v, idx=None):
            """Hessian times v by a difference of two gradients: charged twice."""
            e = 1e-5 * (1 + np.linalg.norm(w)) / (np.linalg.norm(v) + 1e-30)
            return (self._pass(w + e * v, idx)[1] - self._pass(w - e * v, idx)[1]) / (2 * e)
        o.d, o.K, o.sparse, o.shape = self.size, 1, False, (self.size,)
        o.start = self.first
        o.batches = lambda seed, b=None, order="iid": engine.core.batches(self, seed, int(b or self.b), order)
        o.grad = lambda w, idx=None: self._pass(w, idx)[1]
        o.loss_grad = self._pass
        o.loss, o.factors, o.hvp = loss, factors, hvp
        o.matrices = lambda w: [x for x in self.split(w) if x.ndim == 2]


# ------------------------------------------------------------------ the five tasks
def _mlp(sizes, act):
    out = []
    for a, b in zip(sizes, sizes[1:]):
        out += [Dense(a, b), Act(act)]
    return Chain(out[:-1])


def _pen():
    block = lambda: [Residual(Norm(32), Attention(32, 2)), Residual(Norm(32), Dense(32, 64), Act("gelu"), Dense(64, 32))]            # noqa: E731
    return Chain([Dense(2, 32), Place(8, 32), *block(), *block(), Norm(32), Mean(), Dense(32, 10)])


TASKS = {"net:fashion": ("cc18_146825", lambda: _mlp((784, 128, 10), "relu")), "net:letter": ("cc18_6", lambda: _mlp((16, 64, 64, 64, 26), "tanh")),
         "net:auto": ("cc18_28", None), "net:pen": ("cc18_32", _pen), "net:satellite": ("cc18_2074", lambda: _mlp((36, 64, 6), "gelu"))}
_READY = {}


def problem(name):
    if name in _READY:
        return _READY[name]
    if name not in TASKS:
        raise ValueError(f"no network {name}; there are {', '.join(TASKS)}")
    source, build = TASKS[name]
    f = engine.DATA / f"{source}.npz"
    if not f.exists():
        raise FileNotFoundError(f"the data of {source} are not here: python3 adam/recognized/problems.py fetch {source}")
    with np.load(f) as z:
        X, y, Xt, yt = engine.problems._unpack(z, "X"), z["y"].astype(np.int64), engine.problems._unpack(z, "Xtest"), z["y_test"].astype(np.int64)
    if not isinstance(X, np.ndarray):
        X, Xt = np.asarray(X.todense()), np.asarray(Xt.todense())
    if np.ptp(X[:, -1]) == 0:                                                  # the column of ones: the layers have their own offsets
        X, Xt = X[:, :-1], Xt[:, :-1]
    keep = np.random.default_rng(0).permutation(len(X))[:5000]
    X, y, Xt, yt = X[keep], y[keep], Xt[:5000], yt[:5000]
    if name == "net:auto":
        chain = _mlp((X.shape[1], 48, 8, 48, X.shape[1]), "tanh")
        p = Net(name, chain, X, X, Xt, Xt, 128, square=True)
    elif name == "net:pen":
        p = Net(name, build(), X.reshape(len(X), 8, 2), y, Xt.reshape(len(Xt), 8, 2), yt, 128)
    else:
        p = Net(name, build(), X, y, Xt, yt, 128)
    _READY[name] = p
    return p


# ------------------------------------------------------------------ what the others need there (python3 harness/nets.py: some minutes on twenty cores)
RIVALS = {"adam": {"lr": [1e-4 * 2 ** k for k in range(10)], "last": [1.0, 0.0]}, "sgd": {"lr": [1e-3 * 2 ** k for k in range(10)], "last": [1.0, 0.0]},
          "muon": {"lr": [1e-4 * 2 ** k for k in range(10)], "last": [1.0, 0.0]}}
STORE = engine.HERE / "net_opponents.json"


def level(runs, at):
    """Median over the seeds of the smallest objective (relative to the start) in the first `at` passes."""
    import statistics
    return statistics.median(min(q[2] for q in r["points"] if q[0] <= at + 0.02) if r["status"] != "error" else math.inf for r in runs)


def build():
    """Tunes each rival on each network with two seeds, for each level; then five other seeds for the chosen settings. Stores the levels of tuned Adam and the reads of the others."""
    import json
    import statistics
    names, seeds, o = list(TASKS), (10, 11, 12, 13, 14), dict(budget=BUDGET, limit=300.0, floor=0.0)
    grid = {m: [dict(lr=a, last=b) for a in x["lr"] for b in x["last"]] for m, x in RIVALS.items()}
    jobs = [(engine.find(m, g), t, "main", (s,)) for m in RIVALS for g in grid[m] for t in names for s in (0, 1)]
    keys = [(m, t, g["lr"], g["last"]) for m in RIVALS for g in grid[m] for t in names for s in (0, 1)]
    tried = {}
    for k, (runs, _) in zip(keys, engine.run_jobs(jobs, **o)):
        tried.setdefault(k, []).extend(runs)
    best = {(m, t, P): min(((g["lr"], g["last"]) for g in grid[m]), key=lambda k: level(tried[(m, t) + k], P)) for m in RIVALS for t in names for P in LEVELS}
    keys = sorted({(m, t) + k for (m, t, P), k in best.items()})
    jobs = [(engine.find(m, {"lr": lr, "last": last}), t, "main", (s,)) for m, t, lr, last in keys for s in seeds]
    got, final = engine.run_jobs(jobs, **o), {}
    for i, k in enumerate(keys):
        final[k] = [r for runs, _ in got[i * len(seeds):(i + 1) * len(seeds)] for r in runs]
    out = {}
    for t in names:
        z = out[t] = {"levels": {}, "reads": {m: {} for m in RIVALS}, "knobs": {m: {} for m in RIVALS}, "end": {}}
        for P in LEVELS:
            goal = level(final[("adam", t) + best["adam", t, P]], P)
            z["levels"][str(P)] = float(f"{goal:.6g}")
            for m in RIVALS:
                k = best[m, t, P]
                v = statistics.median(engine.cost(r, z["levels"][str(P)] * (1 + 1e-6), budget=BUDGET) for r in final[(m, t) + k])
                z["reads"][m][str(P)], z["knobs"][m][str(P)] = None if v == math.inf else round(v, 3), {"lr": k[0], "last": k[1]}
        for m in RIVALS:
            runs = final[(m, t) + best[m, t, LEVELS[-1]]]
            z["end"][m] = [float(f"{level(runs, BUDGET):.4g}"), float(f"{statistics.median(r['held'][0] for r in runs if r['held']):.4g}")]
    dest = STORE                          # the store holds the rivals of 30 Dec (muon_v3, adam_best...): never overwrite them
    if STORE.exists() and "_v3_note" in json.loads(STORE.read_text()):
        dest = STORE.with_name("net_opponents_rebuilt.json")
        print(f"{STORE.name} holds the tuned rivals of 30 Dec: written to {dest.name}; merge by hand (new levels change every stored read)")
    dest.write_text(json.dumps(out, indent=1) + "\n")
    edges = [(k, v) for k, v in best.items() if v[0] in (RIVALS[k[0]]["lr"][0], RIVALS[k[0]]["lr"][-1])]
    print(f"{len(tried)} settings tried; choices at an end of the grid: {edges or 'none'}")
    for t in names:
        print(t, json.dumps(out[t]))


if __name__ == "__main__":
    import sys
    sys.modules["nets"] = sys.modules["__main__"]
    build()
