"""Rows of a linear task that know what is done with them.

prob.rows(idx) is paid once, one read per row, and this covers one evaluation: the product of the rows with the weights at one point. A method may well multiply the same rows again, in an
inner loop, a line search or a small problem solved on the batch: they are read again at another point, and the final test counts it. `Rows` is a numpy array (`Sparse`, a scipy matrix) that
sees its own products and has the further ones charged. Slices, transposes, scaled copies and concatenations stay under the meter.

What is an evaluation: a product over the columns of the data with K - 1 columns of weights or more. A product with fewer (the mean row, a direction) is only arithmetic, and so are norms and
squares; with two classes one column is an evaluation. The product of the rows with each other, or a matrix X'DX, is a matrix pass, one read per row each time. The way back, residuals times
rows, is the second half of an evaluation and costs nothing.
Out of sight: np.asarray(X), np.array(X), a compiled program. `lab.py check` notices it; the method then declares its further evaluations with prob.charge(number of rows)."""
import numpy as np
import scipy.sparse as sp


class Lent:
    """The account of a block of rows: `left`, the rows that may still be evaluated without a new charge."""
    __slots__ = ("p", "idx", "left", "hidden", "blank", "start")

    def __init__(self, p, idx, left):
        self.p, self.idx, self.left, self.hidden, self.blank, self.start = p, idx, left, None, None, 0

    def about(self, idx):
        return self.idx is None if idx is None else self.idx is not None and len(self.idx) == len(idx) and bool((self.idx == idx).all())

    def evaluated(self, rows, columns, d):
        """A product of so many rows with so many columns of weights."""
        K = self.p.K
        points = 0 if columns < max(1, K - 1) else 1 if columns == d or columns < 2 * K else columns // K
        due = rows * points - self.left
        self.left = max(0, -due)
        if due > 0:
            self.p.other += due / self.p.n

    def matrix(self, rows):
        self.p.matrix += rows / self.p.n


def _account(x):
    return getattr(x, "account", None)


def _turned(x):
    """Is this array a transposed block, the columns of the data first?"""
    if x.ndim < 2:
        return False
    d, (m, k) = x.account.p.d, x.shape[-2:]
    return m == d if (m == d) != (k == d) else x.strides[-2] < x.strides[-1]


def _bare(x):
    """The plain array behind the rows. During `check` the visible numbers are hidden (nan) and only this function knows the true ones: what goes around the meter then shows."""
    a = _account(x)
    if a is None or a.hidden is None:
        return x.view(np.ndarray)
    at = x.__array_interface__["data"][0] - a.start
    return np.ndarray(x.shape, x.dtype, a.hidden, at, x.strides) if 0 <= at < a.hidden.nbytes and x.size else x.view(np.ndarray)


def _product(a, b, x, y, out):
    """Charges the product a @ b = out; x, y: the plain arrays."""
    A, B, p = _account(a), _account(b), (_account(a) or _account(b)).p
    inner = x.shape[-1]
    p.mults += out.size * inner
    if A is not None and B is not None and x.ndim > 1 and y.ndim > 1:
        return A.matrix(x.shape[-1] if _turned(a) else x.shape[-2])                    # rows times rows, or X'DX
    over = inner == p.d if (a if A is not None else b).ndim == 1 else not _turned(a) if A is not None else _turned(b)          # is the sum over the columns of the data?
    if over:
        rows, points = (x, y) if A is not None else (np.swapaxes(y, -1, -2) if y.ndim > 1 else y, x)
        m = rows.shape[-2] if rows.ndim > 1 else 1
        (A or B).evaluated(m, max(1, out.size // m), p.d)


def _lent(out, a):
    out = out.view(Rows)
    out.account = a
    return out


LINEAR = (np.multiply, np.true_divide, np.add, np.subtract, np.negative, np.positive)
NEW = (np.zeros_like, np.ones_like, np.empty_like, np.full_like)                      # arrays of the same shape, without the numbers
METHODS = {np.transpose: "transpose", np.swapaxes: "swapaxes", np.reshape: "reshape", np.copy: "copy", np.take: "take", np.repeat: "repeat", np.ravel: "ravel", np.squeeze: "squeeze"}


class Rows(np.ndarray):
    """Dense rows under the meter."""
    account = None

    def __array_finalize__(self, source):
        self.account = getattr(source, "account", None)

    def __getitem__(self, key):
        got = super().__getitem__(key)
        a = self.account
        if a is None or a.hidden is None or isinstance(got, np.ndarray) and 0 <= got.__array_interface__["data"][0] - a.start < a.hidden.nbytes:
            return got
        got = _bare(self)[key]                                                         # hidden numbers: a copy is made from the true ones
        return _lent(got, a) if isinstance(got, np.ndarray) else got

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **more):
        plain = [_bare(x) if isinstance(x, Rows) else x for x in inputs]
        if out is not None:
            more["out"] = tuple(x.view(np.ndarray) if isinstance(x, Rows) else x for x in out)
        got = getattr(ufunc, method)(*plain, **more)
        first = next((x for x in (*inputs, *(out or ())) if isinstance(x, Rows) and x.account is not None), None)
        if first is None or not isinstance(got, np.ndarray):
            return got
        if ufunc is np.matmul:
            _product(*(x if isinstance(x, Rows) else np.asarray(x) for x in inputs), *map(np.asarray, plain), got)
            return got
        if method == "__call__" and ufunc in (np.multiply, np.true_divide):
            first.account.p.mults += got.size
            if got.size > first.size and first.ndim > 1:                              # X[:, None, :] * W: a product in disguise
                first.account.evaluated(first.shape[0], got.size // first.size, first.account.p.d)
        linear = ufunc in LINEAR and sum(isinstance(x, Rows) for x in inputs) == 1 and (ufunc is not np.true_divide or isinstance(inputs[0], Rows))
        return _lent(got, first.account) if got.shape == first.shape and linear else got          # squares and the like give no scores: plain numbers

    def __array_function__(self, f, types, args, more):
        if f in METHODS and isinstance(args[0], Rows):
            return getattr(args[0], METHODS[f])(*args[1:], **more)
        if f in (np.dot, np.inner, np.vdot) and len(args) > 1:
            a, b = args[:2]
            return np.matmul(a, np.swapaxes(b, -1, -2) if f is np.inner and np.ndim(b) > 1 else b) if np.ndim(a) and np.ndim(b) and f is not np.vdot else f(*map(_strip, args), **more)
        seen = []
        got = f(*(_strip(x, seen) for x in args), **{k: _strip(v, seen) for k, v in more.items()})
        if f in (np.einsum, np.tensordot) and isinstance(got, np.ndarray):
            _contraction(f, args, seen, got)
            return got
        a = next((x.account for x in seen if x.account is not None), None)
        if a is None or f in NEW or not isinstance(got, np.ndarray) or got.ndim < 2 or got.shape[-1] != seen[0].shape[-1]:
            return got
        accounts = {id(x.account): x.account for x in seen if x.account is not None}
        if len(accounts) > 1:                                                         # blocks put together: their accounts too
            a = Lent(a.p, np.concatenate([np.arange(a.p.n) if x.idx is None else x.idx for x in accounts.values()]), sum(x.left for x in accounts.values()))
            for x in accounts.values():
                x.left = 0
        return _lent(got, a)

    def dot(self, other, out=None):
        return np.matmul(self, other) if np.ndim(other) else self * other

    def __reduce__(self):
        return _bare(self).copy().__reduce__()


def _copying(name):
    plain = getattr(np.ndarray, name)

    def method(self, *a, **k):
        if self.account is None or self.account.hidden is None:
            return plain(self, *a, **k)
        got = plain(_bare(self), *a, **k)
        return _lent(got, self.account) if isinstance(got, np.ndarray) and got.ndim == self.ndim and got.shape[-1] == self.shape[-1] else got
    return method


for _name in ("copy", "astype", "flatten", "take", "repeat", "ravel", "compress", "tolist", "argmax", "argmin", "argsort", "nonzero", "cumsum", "item", "diagonal", "trace"):
    setattr(Rows, _name, _copying(_name))


def _strip(x, seen=None):
    if isinstance(x, Rows):
        if seen is not None:
            seen.append(x)
        return _bare(x)
    return type(x)(_strip(v, seen) for v in x) if type(x) in (list, tuple) else x


def _contraction(f, args, seen, got):
    """einsum and tensordot: an evaluation when the result has the rows and K - 1 other entries for each, or more."""
    x = max(seen, key=lambda v: v.size)
    a = x.account
    if a is None or x.ndim < 2:
        return
    m = x.shape[-1] if _turned(x) else x.shape[0]
    others = [v for v in args if isinstance(v, np.ndarray) and v is not x]
    a.p.mults += x.size * max(1, got.size // m)
    if others and any(isinstance(v, Rows) and v.ndim > 1 for v in others):
        if got.ndim > 1:
            a.matrix(m)
    elif others and m in got.shape:
        a.evaluated(m, max(1, got.size // m), a.p.d)


class Sparse(sp.csr_matrix):
    """Sparse rows under the meter."""
    account = None

    def _seen(self, other, out):
        if self.account is not None:
            self.account.p.mults += self.nnz * max(1, other.size // max(1, other.shape[0]))
            self.account.evaluated(self.shape[0], 1 if other.ndim == 1 else other.shape[1], self.account.p.d)
        return out

    def _mul_vector(self, other):
        return self._seen(other, super()._mul_vector(other))

    def _mul_multivector(self, other):
        return self._seen(other, super()._mul_multivector(other))

    def _mul_sparse_matrix(self, other):
        if self.account is not None:
            self.account.matrix(self.shape[0])
        return sp.csr_matrix(self)._mul_sparse_matrix(other)

    def _with_data(self, data, copy=True):
        out = super()._with_data(data, copy)
        out.account = self.account
        return out

    def __getitem__(self, key):
        return sparse(super().__getitem__(key), self.account)

    def multiply(self, other):
        out = sp.csr_matrix(self).multiply(other)
        return out if sp.issparse(other) else sparse(out, self.account)

    def power(self, n, dtype=None):                                                  # squares give no scores
        return sp.csr_matrix(self).power(n, dtype)

    def toarray(self, order=None, out=None):
        x = super().toarray(order, out)
        return x if self.account is None else _lent(x, self.account)

    def todense(self, order=None, out=None):
        return self.toarray(order, out)

    def transpose(self, axes=None, copy=False):
        out = super().transpose(axes, copy)
        if self.account is not None:
            out = Turned((out.data, out.indices, out.indptr), shape=out.shape, copy=False)
            out.account = self.account
        return out


class Turned(sp.csc_matrix):
    """The transpose of sparse rows: the way back is free, W @ X' is an evaluation."""
    account = None

    def transpose(self, axes=None, copy=False):
        return sparse(super().transpose(axes, copy), self.account)

    def _work(self, other, out):
        if self.account is not None:
            self.account.p.mults += self.nnz * max(1, other.size // max(1, other.shape[0]))
        return out

    def _mul_vector(self, other):
        return self._work(other, super()._mul_vector(other))

    def _mul_multivector(self, other):
        return self._work(other, super()._mul_multivector(other))

    def _mul_sparse_matrix(self, other):
        if self.account is not None:
            self.account.matrix(self.shape[1])
        return sp.csc_matrix(self)._mul_sparse_matrix(other)


def sparse(x, account):
    if account is None or not sp.issparse(x):
        return x
    x = x if x.format == "csr" else x.tocsr()
    out = Sparse((x.data, x.indices, x.indptr), shape=x.shape, copy=False)
    out.account = account
    return out


def lend(block, account, hide=False):
    """The block under the meter, read only. hide: the numbers are shown to the meter alone (`check`)."""
    if sp.issparse(block):
        data = block.data.view()
        data.flags.writeable = False
        out = Sparse((data, block.indices, block.indptr), shape=block.shape, copy=False)
        out.account = account
        return out
    if hide and account.hidden is not None and account.blank.shape == block.shape:       # lent twice: the same hidden block
        block = account.blank
    elif hide:
        truth, block = np.array(block, order="C"), np.full(block.shape, np.nan)
        account.hidden, account.blank, account.start = truth, block, block.__array_interface__["data"][0]          # blank is kept: its addresses must not be used again
    out = _lent(block.view(), account)
    out.flags.writeable = False
    return out
