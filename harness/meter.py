"""Rows of a linear task that know what is done with them.

prob.rows(idx) is paid once, one read per row, and this covers one evaluation: the product of the rows with the weights at one point. A method may well multiply the same rows again, in an
inner loop, a line search or a small problem solved on the batch: they are read again at another point, and the final test counts it. `Rows` is a numpy array (`Sparse`, a scipy matrix) that
sees its own products and has the further ones charged. Slices, transposes, scaled copies and concatenations stay under the meter.

What is an evaluation: a product over the columns of the data with K - 1 columns of weights or more, written with @, dot, einsum or as (X * v).sum(1). Products with fewer columns add up:
a loop over the classes costs what the whole matrix costs. With two classes one column is an evaluation. A single product (the rows along one direction) is only arithmetic, and so are norms and
squares; `along` says it for a direction made from the data alone. The product of the rows with each other, a matrix X'DX, a decomposition of the rows: a matrix pass, one read per row each time.
The way back, residuals times rows, is the second half of an evaluation and costs nothing.
Out of sight: np.asarray(X), np.array(X), a compiled program. `lab.py check` notices it; the method then declares its further evaluations with prob.charge(number of rows)."""
import numpy as np
import scipy.sparse as sp


class Lent:
    """The account of a block of rows. left: the rows that may still be evaluated without a new charge; pieces: rows times columns of the products with fewer than K - 1 columns."""
    __slots__ = ("p", "idx", "left", "pieces", "hidden", "blank", "start")

    def __init__(self, p, idx, left):
        self.p, self.idx, self.left, self.pieces, self.hidden, self.blank, self.start = p, idx, left, 0, None, None, 0

    def about(self, idx):
        return self.idx is None if idx is None else self.idx is not None and len(self.idx) == len(idx) and bool((self.idx == idx).all())

    def evaluated(self, rows, columns, d):
        """A product of so many rows with so many columns of weights."""
        K = self.p.K
        points = 1 if columns == d or columns < 2 * K else columns // K
        if columns < K - 1:                                                           # one class after the other: K - 1 columns make an evaluation, the last class of the loop is in it
            self.pieces += rows * columns
            rows = max(rows, min(128, self.p.n if self.idx is None else len(self.idx)))
            if self.pieces < rows * (K - 1):
                return
            self.pieces -= rows * K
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


def _rows(a):
    """Number of rows of a block, turned or not."""
    return a.size // max(1, a.shape[-2 if _turned(a) else -1])


def _product(a, b, x, y, size):
    """Charges the product a @ b, a result of so many numbers; x, y: the plain arrays."""
    A, B = _account(a), _account(b)
    p, inner = (A or B).p, x.shape[-1]
    p.mults += size * inner
    if A is not None and B is not None and x.ndim > 1 and y.ndim > 1:
        if a.mixed == b.mixed:
            return A.matrix(_rows(a))                                                 # rows times rows, or X'DX
        A, B = (None, B) if a.mixed else (A, None)                                    # weights to which rows were added: still weights
    over = inner == p.d if (a if A is not None else b).ndim == 1 else not _turned(a) if A is not None else _turned(b)          # is the sum over the columns of the data?
    if over:
        rows = x if A is not None else np.swapaxes(y, -1, -2) if y.ndim > 1 else y
        m = rows.shape[-2] if rows.ndim > 1 else 1
        (A or B).evaluated(m, max(1, size // m), p.d)


def _summed(a, size, axis):
    """A sum over the columns of rows that were multiplied by weights number by number: (X * v).sum(1) is X @ v."""
    if a.by:
        data = a.ndim - (2 if _turned(a) else 1)
        if axis is None or data in [k % a.ndim for k in (axis if isinstance(axis, tuple) else (axis,))]:
            m = max(1, min(a.by, _rows(a)))
            a.account.evaluated(m, max(1, size // m), a.account.p.d)


def along(X, u):
    """X @ u for a direction u made from the data alone (the mean row, an axis), not from the weights: arithmetic only, never an evaluation."""
    if _account(X) is not None:
        X.account.p.mults += X.nnz if sp.issparse(X) else X.size
    return (sp.csr_matrix(X) if sp.issparse(X) else _bare(X) if isinstance(X, Rows) else X) @ u


def _lent(out, a, like=None):
    out = out.view(Rows)
    out.account = a
    if like is not None:
        out.by, out.mixed = like.by, like.mixed
    return out


LINEAR = (np.multiply, np.true_divide, np.add, np.subtract, np.negative, np.positive)
NEW = (np.zeros_like, np.ones_like, np.empty_like, np.full_like)                      # arrays of the same shape, without the numbers
METHODS = {np.transpose: "transpose", np.swapaxes: "swapaxes", np.reshape: "reshape", np.copy: "copy", np.take: "take", np.repeat: "repeat", np.ravel: "ravel", np.squeeze: "squeeze"}
KEEP = (np.concatenate, np.where, np.clip, np.nan_to_num, np.linalg.solve)            # their results are rows again
MATRIX = (np.linalg.svd, np.linalg.qr, np.linalg.lstsq, np.linalg.pinv, np.linalg.matrix_rank, np.cov, np.corrcoef)          # every row enters a matrix
FIGURES = (np.outer, np.kron, np.linalg.norm, np.median, np.percentile, np.quantile, np.unique, np.count_nonzero, np.histogram, np.sort, np.argsort, np.partition, np.argpartition, np.lexsort,
           np.searchsorted, np.digitize, np.bincount, np.allclose, np.isclose, np.array_equal, np.isin, np.in1d, np.trace, np.diff, np.shares_memory, np.may_share_memory)          # no scores in them


class Rows(np.ndarray):
    """Dense rows under the meter. by: how many rows, once they are multiplied by weights number by number; mixed: something of the same shape was added, these may be weights."""
    account, by, mixed = None, 0, False

    def __array_finalize__(self, source):
        if isinstance(source, Rows):
            self.account, self.by, self.mixed = source.account, source.by, source.mixed

    def __getitem__(self, key):
        got = super().__getitem__(key)
        a = self.account
        if a is None or a.hidden is None or isinstance(got, np.ndarray) and 0 <= got.__array_interface__["data"][0] - a.start < a.hidden.nbytes:
            return got
        got = _bare(self)[key]                                                         # hidden numbers: a copy is made from the true ones
        return _lent(got, a, self) if isinstance(got, np.ndarray) else got

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **more):
        plain = [_bare(x) if isinstance(x, Rows) else x for x in inputs]
        if out is not None:
            more["out"] = tuple(x.view(np.ndarray) if isinstance(x, Rows) else x for x in out)
        got = getattr(ufunc, method)(*plain, **more)
        rows = [x for x in inputs if isinstance(x, Rows) and x.account is not None]
        if not rows:
            return got if out is None else out[0]
        x, a = rows[0], rows[0].account
        if ufunc is np.matmul:
            _product(*(v if isinstance(v, Rows) else np.asarray(v) for v in inputs), *map(np.asarray, plain), np.size(got))
        elif ufunc is np.add and method == "reduce":
            _summed(x, np.size(got), more.get("axis", 0))
        elif method == "__call__":
            like = self._elementwise(ufunc, inputs, x, len(rows), got)
            if like is not None and out is None:
                return like
            if like is not None and isinstance(out[0], Rows):
                out[0].account, out[0].by, out[0].mixed = a, like.by, like.mixed
        return got if out is None else out[0]

    @staticmethod
    def _elementwise(ufunc, inputs, x, blocks, got):
        """The result of one number at a time, still under the meter when it is linear in the rows; None when it holds no scores (squares, residuals times rows)."""
        a = x.account
        if ufunc in (np.multiply, np.true_divide):
            a.p.mults += got.size
        if ufunc not in LINEAR or blocks > 1 or ufunc is np.true_divide and inputs[0] is not x:
            return None
        other = next((v for v in inputs if v is not x), 1.0)
        shape, data = np.shape(other), 2 if _turned(x) else 1
        weights = ufunc in (np.multiply, np.true_divide) and len(shape) >= data and shape[-data] > 1                    # each column by its own number: weights, or scales
        if got.shape != x.shape and not weights:
            return None                                                                # one row times each of the residuals: the way back
        out = _lent(got, a, x)
        if weights:
            out.by = x.by or _rows(x)
        elif ufunc in (np.add, np.subtract) and x.ndim > 1 and shape == x.shape:
            out.mixed = True
        return out

    def __array_function__(self, f, types, args, more):
        if f in METHODS and isinstance(args[0], Rows):
            return getattr(args[0], METHODS[f])(*args[1:], **more)
        if f in (np.dot, np.inner, np.vdot) and len(args) > 1 and np.ndim(args[0]) and np.ndim(args[1]) and (f is not np.vdot or np.ndim(args[0]) == np.ndim(args[1]) == 1):
            return np.matmul(args[0], np.swapaxes(args[1], -1, -2) if f is np.inner and np.ndim(args[1]) > 1 else args[1])
        if not (f in KEEP or f in MATRIX or f in FIGURES or f in NEW or f in (np.einsum, np.tensordot, np.vdot, np.dot, np.inner)):
            return super().__array_function__(f, types, args, more)                    # numpy's own steps, each under the meter; what goes through np.asarray there is out of sight, as in a method
        seen = []
        got = f(*(_strip(x, seen) for x in args), **{k: _strip(v, seen) for k, v in more.items()})
        accounts = {id(x.account): x.account for x in seen if x.account is not None}
        if f in (np.einsum, np.tensordot) and accounts:
            _contraction(args, seen, got)
        elif f in MATRIX and accounts:
            x = max(seen, key=lambda v: v.size)
            x.account.matrix(_rows(x))
        elif f in KEEP and accounts:
            a = next(iter(accounts.values()))
            if len(accounts) > 1:                                                     # blocks put together: their accounts too
                a = Lent(a.p, np.concatenate([np.arange(a.p.n) if x.idx is None else x.idx for x in accounts.values()]), sum(x.left for x in accounts.values()))
                for x in accounts.values():
                    x.left = 0
            return _lent(got, a, seen[0])
        return got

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
        return _lent(got, self.account, self) if isinstance(got, np.ndarray) and got.ndim == self.ndim and got.shape[-1] == self.shape[-1] else got
    return method


for _name in ("copy", "astype", "flatten", "take", "repeat", "ravel", "compress", "tolist", "argmax", "argmin", "argsort", "nonzero", "cumsum", "item", "diagonal", "trace"):
    setattr(Rows, _name, _copying(_name))


def _strip(x, seen=None):
    if isinstance(x, Rows):
        if seen is not None:
            seen.append(x)
        return _bare(x)
    return type(x)(_strip(v, seen) for v in x) if type(x) in (list, tuple) else x


def _contraction(args, seen, got):
    """einsum and tensordot: an evaluation when the result has the rows and K - 1 other entries for each, or more; a matrix pass when the rows appear twice and a matrix comes out."""
    x = max(seen, key=lambda v: v.size)
    a = x.account
    if a is None or x.ndim < 2:
        return
    m, got = _rows(x), np.asarray(got)
    others = [v for v in args if isinstance(v, np.ndarray)]
    others.pop([v is x for v in others].index(True))
    a.p.mults += x.size * max(1, got.size // m)
    if any(isinstance(v, Rows) and v.ndim > 1 for v in others):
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
