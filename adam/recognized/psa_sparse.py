"""psa_sparse: the row method (GRIT, one row at a time), final rules of 25 December, for rows stored in CSR form, at a cost proportional to the nonzero numbers read. Loops: psa_sparse.c."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import ctypes as C, shutil, subprocess, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-march=native", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fopenmp-simd", "-shared", "-fPIC"]
_L = {}
def lib():
    """The compiled loops: built once per process in a temporary folder, deleted as soon as they are loaded."""
    if not _L:
        for place in (None, "/dev/shm"):                                # the second one when the disk of the machine is full
            t = tempfile.mkdtemp(prefix="psas_", dir=place)
            try:
                r = subprocess.run(["gcc", *FLAGS, "-o", t + "/a.so", os.path.join(HERE, "psa_sparse.c"), "-lm"], env=dict(os.environ, TMPDIR=t), stderr=subprocess.PIPE, text=True)
                if r.returncode == 0: _L["so"] = C.CDLL(t + "/a.so"); break
            finally: shutil.rmtree(t, ignore_errors=True)
        if not _L: raise RuntimeError(r.stderr)
        for f in (_L["so"].run_d, _L["so"].run_s): f.argtypes, f.restype = [C.c_void_p], None
        for f in (_L["so"].row_d, _L["so"].row_s): f.argtypes, f.restype = [C.c_int64, C.c_void_p, C.c_double, C.c_int, C.c_void_p, C.c_double], C.c_double
    return _L["so"]
I, P, D = C.c_int64, C.c_void_p, C.c_double
RULES = ("slope", "kappa", "avg", "fl", "vmax", "ridge", "prior", "met", "delta", "pmin", "acc", "first", "jw", "least", "part", "cap", "look", "fit", "low", "mem", "unit", "full", "ord", "jit")
class Args(C.Structure):
    _fields_ = [(k, I) for k in ("n", "d", "K", "seed")] + [(k, P) for k in ("ptr", "ind", "val", "work", "y")] + [(k, D) for k in ("lam", *RULES, "power", "mults")] + [("ms", I)] + \
               [("ngrid", I), ("grid", P), ("eval", I), ("fstop", D), ("maxrows", I), ("maxpass", I), ("out", P), ("Aout", P), ("Wout", P), ("olog", P), ("elog", P), ("mlog", P)]
DEF = {"slope": 1 / 3, "kappa": 1.0, "avg": 0.3, "fl": 0.25, "vmax": 50.0, "ridge": 4.0, "prior": 200.0, "met": -1.0, "delta": 0.3, "pmin": 1e-4, "acc": 1.0, "first": 0.5, "jw": 0.0, "least": 24.0, "part": 0.125, "cap": 0.05, "look": 0.0, "fit": 4.0, "low": 1.0, "mem": 0.1, "unit": 0.0, "full": 0.5, "ord": 1.0, "jit": 0.5, "ms": 64, "dtype": 1}
R1 = {"slope": 0.25, "fl": 0.5, "first": 0.25, "fit": 0.0, "low": 0.0, "mem": 0.0, "full": 2.0, "ord": 0.0}      # the earlier rules
def fine_grid(budget):
    g = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, int(np.ceil(budget)) + 1))
    return [x for x in g if x < budget] + [float(budget)]
def csr(prob):
    """The rows of the problem: row starts, column numbers, values in double, labels, number of nonzeros, values in single precision, seconds of this last conversion (the second of two, as in cadam.prepare)."""
    if "_psas" not in prob.__dict__:
        import scipy.sparse as sp
        X = prob._X if sp.issparse(prob._X) else sp.csr_matrix(prob._X); val = X.data.astype(np.float64, copy=False)
        for _ in range(2): t = time.perf_counter(); single = val.astype(np.float32); ind = X.indices.astype(np.int32, copy=False); t = time.perf_counter() - t
        prob._psas = (X.indptr.astype(np.int64), ind, val, prob._y.astype(np.int32), X.nnz, single, t)
    return prob._psas
def call(prob, cfg, seed, rows, evaluate, fstop=-np.inf, maxrows=2 ** 62, log=False, passes=2 ** 62):
    """One run: checkpoints after the numbers of visits `rows`. Returns [visits, seconds, F(A), nonzeros read, evaluations of the softmax] at the checkpoints, A, W, the log."""
    if set(cfg) - set(DEF): raise ValueError(f"unknown options {sorted(set(cfg) - set(DEF))}")
    if prob.K > 32: raise ValueError("at most 32 classes")
    o = {**DEF, **cfg}; ptr, ind, val, y, nnz, single, conv = csr(prob); Ke = 1 if prob.K == 2 else prob.K; p = lambda a: a.ctypes.data; g = np.asarray(rows, np.int64)
    out, A, W = np.zeros((len(g) + 1, 5)), np.zeros((Ke, prob.d)), np.zeros((Ke, prob.d))
    a = Args(n=prob.n, d=prob.d, K=prob.K, seed=seed, ptr=p(ptr), ind=p(ind), val=p(val), work=p(single) if o["dtype"] else p(val), y=p(y), lam=prob.lam, ms=int(o["ms"]), **{k: o[k] for k in RULES},
             ngrid=len(g), grid=p(g), eval=int(evaluate), fstop=fstop, maxrows=maxrows, maxpass=passes, out=p(out), Aout=p(A), Wout=p(W))
    lg = None
    if log: lg = (np.full(int(g[-1]) + 1, -1, np.int32), np.zeros((int(g[-1]) + 1, 2)), np.zeros(min(passes, 10000), np.int64)); a.olog, a.elog, a.mlog = map(p, lg)
    (lib().run_s if o["dtype"] else lib().run_d)(C.addressof(a))
    out[:, 1] += conv if o["dtype"] else 0; prob._psas_power, prob._psas_mults = a.power, a.mults
    return out[out[:, 0] > 0], A, W, lg
def run_full(prob, cfg=None, seed=0, budget=60, targets=(1e-6,), timed=False, repeats=1):
    """Points [passes, seconds, relative gap of the average, passes in nonzero numbers, evaluations of the softmax per visit], as cadam.run_full. Passes: (visits + the rows read in advance) / n. timed: clock of a second run without evaluations."""
    ms = min(prob.n, int({**DEF, **(cfg or {})}["ms"])); g = [max(1, int(np.ceil(x * prob.n - 1e-6)) - ms) for x in fine_grid(budget)]; sc = (prob.f0 - prob.fref) if prob.fref is not None else np.nan; fs = prob.fref + min(targets) * sc if prob.fref is not None else -np.inf
    out, A, W, _ = call(prob, cfg or {}, seed, g, True, fs); q = out.copy()
    if timed: q[:, 1] = np.median([call(prob, cfg or {}, seed, g, False, maxrows=int(out[-1, 0]))[0][:, 1] for _ in range(repeats)], 0)
    q[:, 4] /= q[:, 0]; q[:, 0] = (q[:, 0] + ms) / prob.n; q[:, 3] = q[:, 3] / csr(prob)[4] + ms / prob.n; q[:, 2] = (q[:, 2] - prob.fref) / sc if prob.fref is not None else q[:, 2]
    return {"points": q.tolist(), "A": A, "W": W}
SPEC = {"name": "psa_sparse", "hypers": {}, "fixed": {}, "default": lambda prob: dict(DEF), "source": "Defazio 2016 with the rules of this study", "needs_dense": False, "role": "candidate"}
