"""CT-Adam, version 12, in PyTorch: training a linear softmax head on fixed features, on a graphics card or on a CPU.

    F(W) = mean cross-entropy of softmax(W x) + (lam/2) |W|^2,     W of shape (K, d), start W = 0.

    from ct12_torch import CTAdamHead
    X = X.cuda(); y = y.cuda()                              # features (n, d), single precision; labels 0 .. K-1
    head = CTAdamHead(lam=1e-4)
    head.fit(X, y, passes=5)
    accuracy = (head.predict(X) == y).float().mean()

    head = CTAdamHead(lam=1e-4)                             # features that are computed when they are needed:
    head.start(n, d, K, device="cuda")                      # the method says which rows it wants, and is given their features
    while head.passes < 5:
        rows = head.ask()
        head.tell(backbone(images[rows]), y[rows])
    W = head.W                                              # double precision

The method is that of adam/bench/methods/_ct_adam12.py, whose docstring defines it: Adam's recurrences, with a gradient of all the rows predicted by a table in place of the gradient
of the batch, and the curvature of all the rows, from the same table, in place of the squares of the gradients. Same rules, same constants, same charges. What differs is only how it is computed:
  - the rows of the updates up to the next check of the table are chosen on the host and sent together; every other number stays on the device;
  - the table is one array of doubles with one line per row (J, l, U, k, at, own, norm2, base), read by one kernel and written by one;
  - the features read since the last payment are kept (at most about n/10 rows), so that the payment of the curvature never asks for a feature again: the features of a row are asked for
    once per gradient, plus the few rows of the first estimate of the second moment;
  - the matrix of the step is inverted (D <= 1,024) or solved by conjugate gradients (larger D) in single precision; the table, the means and W are in double precision;
  - the batch on a card is larger (function batch_rule).
Memory: about n (2 K + K(K-1)/2 + 4) + K(K-1)/2 d^2 doubles, and n/10 rows of features."""
import math

import numpy as np
import torch

F64 = torch.float64
OPTIONS = {"kappa": 1.0, "c": 5.0, "beta1": 0.3, "least": 40, "prior_rows": 2.0, "guard": 30.0, "first": 10.0, "start": 3.0, "longest": 1.0, "again": 0.25, "radius": 1.0, "quantile": 0.75, "check": 50,
           "long": 0.25, "apart": 5.0, "refresh": 10, "tol": 0.3, "share": 0.25, "cap": 1.0, "pay": 10.0, "mass": 4.0, "cg_tol": 0.005, "cg_loose": 0.1, "cg_most": 100,      # as in _ct_adam12.py
           "renew": 25, "solve": torch.float32, "compile": False}                                     # conjugate gradients: extra steps that pay for a new preconditioner; precision of the solves
# on a card: the payment of the curvature costs almost no time, so up to 4 weights per row read; steps after the first pass limited to 0.3 (root mean square change of the logits), not 1:
# large batches need it on some problems
CARD = {"tol": 0.1, "share": 4.0, "cap": 4.0, "longest": 0.3}
D_CHOLESKY = 1024
TINY = 1e-12


# ==================================================================== the parts that may still change
def batch_rule(n, D, device, o):
    """Rows per update. CPU: the rule of the numpy engine. Card: an update costs its launches, so an eighth of the data, at most 8,192 rows
    (fastest in seconds when the features are stored; where a row is expensive to read, the rule of the CPU reads fewer rows: batch=batch_rule(n, D, torch.device("cpu"), OPTIONS))."""
    b = max(128, min(n // o["least"], D // 4))
    return min(n, b if device.type == "cpu" else max(b, min(8192, n // 8)))


def first_pass_matrix(s):
    """During the first pass the matrix of the step is scale H + prior (I (x) S) + ridge: the curvature of the N rows seen, brought to n rows, and a prior worth D rows."""
    n, N, w = s.n, s.nseen_now, s.D / (s.D + s.nseen_now)
    traceH, traceS, mean2 = torch.stack([torch.einsum("qii->", s.H), torch.trace(s.S), s.mean2]).tolist()
    return (1.0 - w) * n / N, w * n / N * 2.0 * traceH / ((s.K - 1) * traceS), max(s.lam, s.o["guard"] * mean2 / s.d / N)


def first_pass_rate(s):
    return max(s.lr, min(1.0, s.o["first"] / (s.t + 2.0 * s.D / s.b)))


# ==================================================================== the method
class CTAdamHead:
    def __init__(self, lam=None, batch=None, seed=0, **options):
        """lam: the ridge (default 1/n). batch: rows per update (default: batch_rule). options: see OPTIONS."""
        self.given, self.batch, self.seed, self.options = lam, batch, seed, options

    def fit(self, X, y, passes=5, callback=None, d=None):
        """X: the features (n, d), or a function that computes the features of the rows it is given (then d is their number); y (n,) on the same device.
        callback(head), if given, is called after every update and stops the run when it returns True."""
        read = X if callable(X) else lambda rows: X.index_select(0, rows)
        d, dtype = (d, torch.float32) if callable(X) else (X.shape[1], X.dtype)
        self.start(len(y), d, int(y.max()) + 1, y.device, dtype)
        ready = []
        while self.passes < passes:
            if not ready:                                               # the features of the next updates are computed together
                rows = self.upcoming() if callable(X) else [self.ask()]
                ready = list(zip(rows, read(torch.cat(rows)).split([len(r) for r in rows])))[::-1]
            rows, Xb = ready.pop()
            self.tell(Xb, y.index_select(0, rows))
            if callback is not None and self.t and callback(self):
                break
        return self

    def predict(self, X):
        return (X @ self.W.to(X.dtype).T).argmax(1)

    @property
    def passes(self):
        """Gradients computed / n."""
        return self.reads / self.n

    @property
    def matrix_passes(self):
        return self.paid / self.n

    def start(self, n, d, K, device="cuda", dtype=torch.float32):
        dev = torch.device(device)
        o = self.o = {**OPTIONS, **(CARD if dev.type == "cuda" else {}), **self.options}
        self.n, self.d, self.K, self.dev, self.dt = n, d, K, dev, dtype
        self.lam, self.D, self.t = 1.0 / n if self.given is None else self.given, (K - 1) * d, 0
        b = self.b = min(n, self.batch or batch_rule(n, self.D, dev, o))
        self.rng, self.gen = np.random.default_rng([self.seed, 12]), torch.Generator(dev).manual_seed(self.seed)
        self.lr, self.beta1 = min(0.5, o["kappa"] * min(0.5, o["c"] * b / n)), o["beta1"]
        self.refresh, self.check = max(1, round(n / (o["refresh"] * b))), max(1, round(n / (o["check"] * b)))
        self.share = min(o["cap"], max(o["share"], o["pay"] * self.D / n))
        a, c = np.triu_indices(K, 1)                                    # the pairs of classes q = (a, c), the vectors e_q; Q: a basis of the vectors of sum zero
        P = self.P = len(a)
        E = np.zeros((P, K))
        E[np.arange(P), a], E[np.arange(P), c] = 1.0, -1.0
        Q = np.linalg.qr((np.eye(K) - 1.0 / K)[:, :K - 1])[0]
        T = lambda v: torch.as_tensor(v, dtype=F64, device=dev)         # noqa: E731
        self.E, self.Q, self.a, self.c = T(E), T(Q), torch.as_tensor(a, device=dev), torch.as_tensor(c, device=dev)
        self.blocks = T(np.einsum("qa,qc->qac", E @ Q, E @ Q).reshape(P, -1).T)
        zeros = lambda *s: torch.zeros(s, dtype=F64, device=dev)        # noqa: E731
        # the table: J (K) | l (K) | k | at | own | norm2 | base | U (P)
        self.columns = [K, K, 1, 1, 1, 1, 1, P]
        self.table = zeros(n, sum(self.columns))
        self.iU = 2 * K + 5
        self.Jbar, self.H, self.G, self.W, self.m = zeros(K, d), zeros(P, d, d), None, zeros(K, d), zeros(K, d)
        self.psum, self.norm2sum = zeros(K), zeros()
        self.travel, self.speed, self.limit, self.ratios = zeros(), zeros(), T(math.inf), []
        # host: which rows are read, and what is charged
        self.seen, self.nseen, self.waiting, self.plan = np.zeros(n, dtype=bool), 0, [], []
        self.order, self.pos, self.first, self.todo, self.left = self.rng.permutation(n), 0, True, np.ones(n, dtype=bool), n
        self.queue, self.n_again, self.n_long, self.draws = np.zeros(0, dtype=np.int64), 0, 0, None
        self.next_refresh = self.next_check = 0
        self.reads, self.paid, self.shortened, self.reread, self.balanced = 0, 0, 0, 0, 0
        self.exact, self.sample = False, np.sort(self.rng.choice(n, min(n, max(b, int(round(o["prior_rows"] * d)))), replace=False))
        self.visit, self.validity, self.wanted = visit, validity, wanted
        if o["compile"]:                                                # once per process: it takes many seconds
            for f in (visit, validity, wanted):
                COMPILED.setdefault(f, torch.compile(f, dynamic=True))
            self.visit, self.validity, self.wanted = COMPILED[visit], COMPILED[validity], COMPILED[wanted]
        self.solver = Cholesky(self) if self.D <= D_CHOLESKY else ConjugateGradients(self)
        return self

    # ---------------------------------------------------------------- which rows are read (host)
    def ask(self):
        """The rows whose features the next call of tell needs (index tensor on the device)."""
        if self.sample is not None:
            return torch.as_tensor(self.sample, device=self.dev)
        if not self.plan:
            self.make_plan()
        return self.plan[-1][0]

    def upcoming(self):
        """The rows of the updates already decided (at most about n/50 rows, or one update): `tell` will want them in this order. Useful when features are computed in larger groups."""
        first = self.ask()
        return [first] if self.sample is not None else [p[0] for p in reversed(self.plan)]

    def make_plan(self):
        """The rows of the updates up to the next event, sent to the device together."""
        o, n, b, t = self.o, self.n, self.b, self.t
        if self.pos >= n and self.first:
            self.end_of_first_pass()
        if t >= self.next_check and self.nseen:
            late = self.rng.permutation(self.out_of_date(int(o["again"] * b * self.check)))
            self.queue, self.n_again, self.next_check = late, min(int(o["again"] * b), math.ceil(len(late) / self.check)), t + self.check
            self.reread += len(late)
        if self.n_long and (self.draws is None or t % self.refresh == 0):
            norm2 = self.table[:, 2 * self.K + 3]
            w = self.table[:, 2 * self.K] * norm2
            law = torch.cumsum(0.1 / n + 0.45 * (w / w.sum() + norm2 / norm2.sum()), 0)
            u = torch.rand(self.refresh, self.n_long, generator=self.gen, device=self.dev, dtype=F64) * law[-1]
            self.draws = torch.searchsorted(law, u, right=True).clamp_max(n - 1).cpu().numpy()
        end = max(t + 1, self.next_check)
        if self.n_long:
            end = min(end, t - t % self.refresh + self.refresh)
        plan = []
        for j in range(t, end):
            if self.pos >= n and self.first:                            # the law of the long rows is needed first
                break
            new, other = self.rows(j)
            idx = np.concatenate([new, other])
            old = self.seen[idx]
            fresh = len(idx) - int(np.count_nonzero(old))
            if fresh:
                self.nseen += fresh
                self.seen[idx] = True
            plan.append([idx, old, len(new), self.left, fresh, self.nseen, self.first])
            self.left -= len(new)
        both = torch.from_numpy(np.stack([np.concatenate([p[j] for p in plan]).astype(np.int64) for j in (0, 1)])).to(self.dev)
        sizes = [len(p[0]) for p in plan]
        self.plan = [(i, o, p[0], *p[2:]) for i, o, p in zip(both[0].split(sizes), both[1].to(F64)[:, None].split(sizes), plan)][::-1]

    def rows(self, t):
        """(rows that are new in this pass, other rows: entries out of date, long rows)."""
        n, b = self.n, self.b
        while True:
            if self.pos >= n:                                           # a new pass, in a new random order
                self.new_pass()
            other, self.queue = self.queue[:self.n_again], self.queue[self.n_again:]
            if self.n_long:
                other = np.union1d(other, self.draws[t % self.refresh])
            self.left -= int(np.count_nonzero(self.todo[other]))
            self.todo[other] = False
            block = self.order[self.pos:self.pos + max(1, b - len(other))]
            self.pos += len(block)
            new = block[self.todo[block]]
            self.todo[new] = False
            if len(new) + len(other):
                return new, other

    def new_pass(self):
        self.first, self.pos, self.left, self.order = False, 0, self.n, self.rng.permutation(self.n)
        self.todo[:] = True

    def end_of_first_pass(self):
        self.new_pass()
        self.data_moment()
        norm2 = self.table[:, 2 * self.K + 3]
        m2, m4 = torch.stack([norm2.mean(), (norm2 * norm2).mean()]).tolist()
        self.n_long = int(round(self.b * self.o["long"] * (1.0 - m2 ** 2 / m4)))

    def out_of_date(self, most):
        """The rows whose logits will have moved by more than their radius before the next check, the worst first; sets the longest step."""
        ratio = 1.0
        if self.ratios:
            last = torch.cat(self.ratios)
            last = last[last >= 0][-1024:]                              # (-1: the row was read for the first time)
            self.ratios = [last]
            if len(last):
                ratio = torch.quantile(last, self.o["quantile"])
        mask = 1.0 if self.nseen == self.n else torch.as_tensor(self.seen, device=self.dev).to(F64)
        over, self.limit = self.validity(self.table[:, 2 * self.K:self.iU], mask, ratio, self.travel + self.check * self.speed, self.o["radius"], self.b)
        v, j = torch.topk(over, min(self.n, max(most, 1)), sorted=False)
        j = torch.where(v > 0, j, -1).cpu().numpy()
        return j[j >= 0]

    # ---------------------------------------------------------------- one update
    def tell(self, X, y):
        """X: the features of the rows given by `ask`, y: their labels."""
        if self.sample is not None:                                     # the first call: the second moment of the data, from a few rows (charged)
            s0, self.sample = len(self.sample), None
            self.Sigma = (X.T @ X).to(F64) / s0
            self.sq, self.sq_rows, self.count = s0 * torch.diagonal(self.Sigma), s0, torch.zeros_like(self.Sigma[0])
            self.mean2 = torch.trace(self.Sigma)
            self.paid += s0
            self.data_moment()
            return
        idx, old, idx_host, new, left, fresh, self.nseen_now, first = self.plan.pop()
        self.first_now = first
        g = self.gradient(X, y, idx, old, new, left, first and fresh > 0)
        self.waiting.append((idx_host, idx, X))
        self.reads += len(idx_host)
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g           # Adam: the same, with the gradient of the batch
        if self.t - 1 >= self.next_refresh:                             # Adam: v = beta2 v + (1 - beta2) g^2
            self.second_moment(first)
        self.W = self.W - self.step(self.m / (1.0 - self.beta1 ** self.t), first)       # Adam: lr m / (v^(1/2) + eps)

    def gradient(self, X, y, idx, old, new, left, meet):
        K, n, E = self.K, self.n, self.E
        T = self.table.index_select(0, idx)
        if meet:
            self.meet(X, T, idx)
        weight = torch.full((len(idx), 1), 1.0 / n, dtype=F64, device=self.dev)
        if new:
            weight[:new] = left / n / new
            if meet:                                                    # a row much longer than the mean speaks for itself only
                far = T[:new, 2 * K + 3:2 * K + 4] > self.o["apart"] * self.norm2sum / self.nseen_now
                many = far.sum()
                many = torch.where(many < new, many, 0)
                weight[:new] = torch.where(far & (many > 0), 1.0 / n, (left - many) / n / (new - many))
        if self.G is None:
            self.G = self.Jbar + self.product(self.W) + self.lam * self.W
        g, self.Jbar, self.G, self.psum, line, ratios = self.visit(X, T, y, old, weight, self.W, self.Jbar, self.G, self.psum, self.travel, self.E, self.a, self.c, n)
        self.table[:, :self.iU].index_copy_(0, idx, line)
        self.ratios.append(ratios)
        return g

    def meet(self, X, T, idx):
        """Rows read in the first pass: their lengths, and the squares of the columns. A row counts each time it is read."""
        j, X2 = 2 * self.K + 3, X * X
        norm2 = X2.sum(1).to(F64)
        self.norm2sum = self.norm2sum + norm2.sum() - T[:, j].sum()
        T[:, j], T[:, j + 1] = norm2, torch.sqrt(norm2 / self.mean2)
        self.sq, self.sq_rows, self.count = self.sq + X2.sum(0).to(F64), self.sq_rows + len(X), self.count + torch.count_nonzero(X2, dim=0)
        self.data_moment()

    def product(self, M):
        """H[M] = sum over the pairs of e_q e_q^T M H_q."""
        return self.E.T @ torch.bmm(self.H, (self.E @ M)[:, :, None])[:, :, 0]

    def data_moment(self):
        """S: the second moment of the sample, with the mean squares of the columns over all rows read."""
        rms2 = self.sq / self.sq_rows + (self.mean2 / self.d / (1.0 + self.count) if self.first else 0.0)
        self.S = self.Sigma + torch.diag((rms2 - torch.diagonal(self.Sigma)).clamp_min(0.0))

    # ---------------------------------------------------------------- second moment
    def second_moment(self, first):
        """10 times per pass: the curvature is paid and factorized. The matrix of the step is scale H + prior (I (x) S) + ridge, that is H + lam after the first pass."""
        u = self.t - 1
        self.pay(first)
        self.scale, self.prior, self.ridge = first_pass_matrix(self) if first else (1.0, 0.0, self.lam)
        self.exact = not first
        self.next_refresh = u + min(self.refresh, max(1, u))
        self.solver.factorize()

    def pay(self, first):
        """H follows the last visits of the rows read since the last call (charged)."""
        o, n, K = self.o, self.n, self.K
        host = np.concatenate([w[0] for w in self.waiting])
        idx, X = (torch.cat([w[j] for w in self.waiting]) if len(self.waiting) > 1 else self.waiting[0][j] for j in (1, 2))
        self.waiting = []
        once, where = np.unique(host, return_index=True)
        if len(once) < len(host):
            where = torch.from_numpy(where).to(self.dev)
            idx, X = idx[where], X.index_select(0, where)
        T = self.table.index_select(0, idx)
        J, l, n2, U = T[:, :K], T[:, K:2 * K], T[:, 2 * K + 3:2 * K + 4], T[:, self.iU:]
        change, size, weight, many = self.wanted(T, self.a, self.c, K, o["tol"])
        budget = self.share * len(idx)
        if size.numel() > budget and int(many) > budget:
            if first:
                change = thinned(change, U, size, budget, self.gen)
            else:
                change = torch.where(self.largest(change * n2, size, max(1, int(round(budget)))) | (weight == 0), change, 0.0)
        q, row = torch.nonzero(change.T, as_tuple=True)                 # sorted by pair
        if not len(q):
            return
        self.paid += len(q)
        Y = X if self.P == 1 and len(q) == len(idx) else X.index_select(0, row)
        Z = Y * (change[row, q] / n).to(self.dt)[:, None]
        if self.P == 1:
            self.H[0] += Z.T @ Y
        else:
            many = torch.bincount(q, minlength=self.P).tolist()
            for p, (u, v) in enumerate(zip(Z.split(many), Y.split(many))):
                if len(u):
                    self.H[p] += u.T @ v
        shift = ((l @ self.E.T) * change) @ self.E                      # the prediction at the last visit does not change
        self.Jbar = self.Jbar - (shift.to(self.dt).T @ X).to(F64) / n
        J -= shift                                                      # (J and U are parts of T)
        U += change
        self.table.index_copy_(0, idx, T)
        self.G = None

    def largest(self, change, size, most):
        """The `most` largest changes; if H would then keep less than `mass` x lr times the curvature of the rows seen, fewer decreases and more increases."""
        s = size.reshape(-1)
        pick = size >= torch.topk(s, most, sorted=False)[0].min()
        have = torch.einsum("qii->", self.H) * self.n
        least = min(1.0, self.o["mass"] * self.lr) * 0.5 * (self.table[:, 2 * self.K] @ self.table[:, 2 * self.K + 3])
        if bool(have + torch.where(pick, change, 0.0).sum() >= least):
            return pick
        self.balanced += 1
        flat = change.reshape(-1)
        up, down = torch.nonzero((flat > 0) & (s > 0))[:, 0], torch.nonzero((flat < 0) & (s > 0))[:, 0]
        up, down = up[torch.argsort(s[up], descending=True)], down[torch.argsort(s[down], descending=True)]
        gain, loss = (torch.cat([v.new_zeros(1), torch.cumsum(v, 0)]) for v in (flat[up], -flat[down]))
        j = torch.arange(min(most, len(down)) + 1, device=s.device)
        enough = torch.nonzero(have + gain[(most - j).clamp_max(len(up))] - loss[j] >= least)[:, 0]
        j = int(enough[-1]) if len(enough) else 0
        pick = torch.zeros(len(s), dtype=torch.bool, device=s.device)
        pick[up[:most - j]] = True
        pick[down[:j]] = True
        return pick.reshape(size.shape)

    # ---------------------------------------------------------------- the step
    def step(self, m, first):
        o, t = self.o, self.t
        eta = first_pass_rate(self) if first else self.lr
        N, MN = self.solver.solve(m)                                    # MN: the matrix of the step applied to N, that is m up to the precision of the solve
        length = eta * torch.sqrt((2.0 / self.nseen_now * (self.psum @ ((N @ self.S) * N).sum(1))).clamp_min(0.0))
        factor = (self.limit.clamp(o["start"] / t if first else 0.0, 1.0 if first else o["longest"]) / length.clamp_min(1e-300)).clamp_max(1.0)
        length = factor * length
        self.travel, self.speed = self.travel + length, 0.7 * self.speed + 0.3 * length
        self.G = self.G - (eta * factor) * MN if self.exact and self.G is not None else None
        return (eta * factor) * N


# ==================================================================== the solves
class Cholesky:
    """D <= 1,024: the inverse of the D x D matrix when several steps use it, its Cholesky factor when only one does."""

    def __init__(self, s):
        self.s = s

    def factorize(self):
        s, K1, d, D = self.s, self.s.K - 1, self.s.d, self.s.D
        M = s.scale * (s.blocks @ s.H.reshape(s.P, -1) if s.P > 1 else 2.0 * s.H).reshape(K1, K1, d, d)
        if s.prior:
            M = M + s.prior * torch.eye(K1, dtype=F64, device=s.dev)[:, :, None, None] * s.S
        M = M.transpose(1, 2).reshape(D, D)
        M.diagonal().add_(s.ridge)
        mean = None
        for dt, extra in ((s.o["solve"], 0.0), (F64, 0.0), (F64, 1e-10), (F64, 1e-8), (F64, 1e-6)):
            if extra:                                                   # rounding can make H slightly indefinite
                mean = torch.diagonal(M).mean() if mean is None else mean
                M.diagonal().add_(extra * mean)
            C, bad = torch.linalg.cholesky_ex(M.to(dt))
            if not int(bad):
                break
        s.exact = s.exact and not extra
        self.once = s.next_refresh <= s.t
        self.factor = C if self.once else torch.cholesky_inverse(C)

    def solve(self, m):
        s, r = self.s, (self.s.Q.T @ m).reshape(-1, 1).to(self.factor.dtype)
        N = torch.cholesky_solve(r, self.factor) if self.once else self.factor @ r
        return s.Q @ N.to(F64).reshape(s.K - 1, s.d), m


class ConjugateGradients:
    """Large D: conjugate gradients (no data read) from the solution of the previous update, until the error is about `cg_tol` / lr in the metric of the matrix.
    Preconditioner: the inverses of the K diagonal blocks, computed again when their age has cost `renew` steps."""

    def __init__(self, s):
        self.s, self.x, self.Mx, self.inverse, self.age, self.fresh = s, torch.zeros_like(s.W), None, None, 0, None
        self.steps = self.solves = self.renewals = 0

    def factorize(self):
        self.Mx = None

    def apply(self, x):
        y = self.s.scale * self.s.product(x)
        return y + self.s.prior * (x @ self.s.S) if self.s.prior else y

    def renew(self):
        s = self.s
        B = s.scale * ((s.E.T ** 2) @ s.H.reshape(s.P, -1)).reshape(s.K, s.d, s.d)
        if s.prior:
            B = B + s.prior * (s.K - 1.0) / s.K * s.S
        diagonal = torch.diagonal(B, dim1=1, dim2=2)
        trace = diagonal.sum(1, keepdim=True)
        diagonal.add_(s.ridge)
        for dt, extra in ((s.o["solve"], 0.0), (F64, 1e-13), (F64, 1e-10), (F64, 1e-7)):
            diagonal.add_(extra * trace)
            C, bad = torch.linalg.cholesky_ex(B.to(dt))
            if not bool(bad.any()):
                break
        self.inverse = torch.cholesky_inverse(C)
        self.age, self.fresh = 0, None
        self.renewals += 1

    def solve(self, m):
        s, ridge, rhs = self.s, self.s.ridge, m - m.mean(0)
        if self.inverse is None:
            self.renew()
        x, Mx = self.x, self.apply(self.x) if self.Mx is None else self.Mx
        goal = min(s.o["cg_loose"], s.o["cg_tol"] / s.lr) ** 2
        r, steps, done = rhs - Mx - ridge * x, 0, False
        while not done:                                                 # once, and once more each time the blocks are factorized again
            u, before, k = None, None, 0
            while True:
                y = torch.bmm(self.inverse, r[:, :, None].to(self.inverse.dtype))[:, :, 0].to(F64)
                y = y - y.mean(0)
                rz = (r * y).sum()
                done = bool(rz <= goal * (rhs * x).sum()) or steps >= s.o["cg_most"]
                if done or (self.fresh is not None and self.age + k - self.fresh > s.o["renew"]):
                    break
                u = y if u is None else y + (rz / before) * u
                Mu = self.apply(u)
                a = rz / ((u * Mu).sum() + ridge * (u * u).sum())
                x, Mx, r = x + a * u, Mx + a * Mu, r - a * (Mu + ridge * u)
                before, steps, k = rz, steps + 1, k + 1
            if not done:
                self.renew()
        self.fresh = max(k, 1) if self.fresh is None else self.fresh
        self.age += max(k - self.fresh, 0)
        self.x, self.Mx = x - x.mean(0), Mx
        self.steps, self.solves = self.steps + steps, self.solves + 1
        return self.x, self.Mx + ridge * self.x


# ==================================================================== the three pieces with many small kernels, written as functions of tensors only so that torch.compile can fuse them
def visit(X, T, y, old, weight, W, Jbar, G, psum, travel, E, a, c, n):
    """The rows X are read at W; T: their lines of the table, old: 1 for a row read before. Returns the estimate of the gradient, the means, the first columns of the new lines, and
    how fast the logits of the old rows have moved (-1 for the others)."""
    K = E.shape[1]
    J, l0, _, at, own, norm2, base = T[:, :2 * K + 5].split([K, K, 1, 1, 1, 1, 1], 1)
    l = torch.log_softmax((X @ W.to(X.dtype).T).to(F64), 1).clamp_min(-690.0)
    P, P0 = torch.exp(l), torch.exp(l0) * old
    half = 0.5 * (P + P0)
    w = (half.index_select(1, a) * half.index_select(1, c)).clamp_min(1e-300)
    moved = torch.sqrt((w * ((l - l0) @ E.T) ** 2).sum(1, keepdim=True) / w.sum(1, keepdim=True)) / (travel - at).clamp_min(1e-12)
    own = torch.where(old > 0, moved, own)
    e = P - torch.nn.functional.one_hot(y, K) - ((l @ E.T) * T[:, 2 * K + 5:]) @ E - J     # what the table did not predict
    A = (torch.cat([e * weight, e / n], 1).to(X.dtype).T @ X).to(F64)
    k = (1.0 - (P * P).sum(1, keepdim=True)).clamp_min(0.0)
    line = torch.cat([J + e, l, k, travel.expand_as(k), own, norm2, base], 1)
    return G + A[:K], Jbar + A[K:], G + A[K:], psum + P.sum(0) - P0.sum(0), line, torch.where(old > 0, moved / base.clamp_min(1e-12), -1.0)[:, 0]


def validity(columns, seen, ratio, travel, radius, b):
    """For every row, (path since its last visit) / (path at which its entry is out of date) - 1; and the longest step allowed."""
    k, at, own, _, base = columns.unbind(1)
    r = torch.log1p(2.0 * radius / torch.sqrt((2.0 * k).clamp(2e-12, 1.0))) / torch.maximum(ratio * base, own).clamp_min(1e-12)
    return ((travel - at) / r - 1.0) * seen, b / (seen / r).sum()


def wanted(T, a, c, K, tol):
    """The change of the weights U that brings them to the curvature at the last visit, zero where it is small; its size; the number of changes."""
    P, norm2, U = torch.exp(T[:, K:2 * K]), T[:, 2 * K + 3:2 * K + 4], T[:, 2 * K + 5:]
    weight = P.index_select(1, a) * P.index_select(1, c)
    weight = torch.where(weight < TINY, 0.0, weight)
    change = weight - U
    size = change.abs() * norm2
    still = (size <= tol * weight * norm2) & (weight > 0)
    size = torch.where(still, 0.0, size)
    return torch.where(still, 0.0, change), size, weight, torch.count_nonzero(size)


COMPILED = {}


def thinned(change, old, size, budget, gen):
    """Keeps about `budget` of the changes: change j with probability min(1, size_j / threshold), divided by it (no bias); the probability is raised where needed
    so that old + change stays nonnegative."""
    s = torch.sort(size.reshape(-1), descending=True)[0]                # the zeros at the end are never below the threshold's place
    room = budget - torch.arange(len(s), device=s.device, dtype=F64)
    tail = torch.flip(torch.cumsum(torch.flip(s, [0]), 0), [0])
    th = torch.where(room > 0, tail / room.clamp_min(1e-300), math.inf)
    pr = (size / th[(s <= th).to(torch.uint8).argmax()].clamp_min(1e-300)).clamp_max(1.0)
    pr = torch.maximum(pr, torch.where((change < 0) & (old > 0), -change / old.clamp_min(1e-300), 0.0))
    return torch.where(torch.rand(size.shape, generator=gen, device=size.device, dtype=F64) < pr, change / pr.clamp_min(1e-300), 0.0)
