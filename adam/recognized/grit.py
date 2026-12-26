"""Ramp, compiled: the registered row method of the study ("grit" in the programs). Rules: grit_rules.md. References written to be read: grit_ref.py, grit_ref_quad.py. Checks: test_grit.py.
Two forms, chosen by the sizes of the problem alone (`engine`): RampSAGA ("ramp": one linear model per row) and RampNewton ("quad": one quadratic model per row; two classes, full rows, n >= d^2, d <= 100).
Loops: grit2.c (dense rows, two classes), gritk.c (dense rows, more classes), grits.c (rows in CSR form), gritq2.c (RampNewton); one core, AVX2 + FMA, single precision inside. All the constants are in RULES, QUAD and SWITCH
below and nowhere else. gritl.c is not a form of the method: Laplace propagation, a published rival, run through the same calls ({"engine": "laplace"}).

  run(prob, cfg, seed, rec)                      method of the harness: the compiled run stops at every checkpoint of the recorder, gives it the point returned and ends when it says so.
                                                 prob.grads: rows visited; prob.matrix: the rows read before their visit / n (RampSAGA: 64; RampNewton: its first block, for the means of the columns; nothing else looks at the data);
                                                 prob.mults: multiplications, counted by the loops; prob.formed: rows whose products of columns entered the matrix of RampNewton, during their visit / n
  timing_entry(problem, cfg, seed, targets, budget=100, seconds=None) -> [[reads, seconds, relative gap], ...]   a first run gives the gaps (computed outside the clock) and the last checkpoint: the
                                                 first at or below the smallest target; the same run is then done three times without any copy and the median clock is kept. The clock starts before
                                                 the allocations, the copy of the rows, the reading of the labels, the statistics of the columns and the random orders; compiling is outside
  work(n, d, K, reads, nnz=None)                 multiplications of a run that has read `reads` n rows;   memory(n, d, K, nnz=None): bytes beyond the data
  engine(n, d, K, sparse=False)                  the form that runs on these sizes: "ramp" or "quad"
  fit(X, y, lam=None, seed=0, passes=20, seconds=None) -> (W, info)      for a user: X array or CSR matrix, y labels 0..K-1; scores X @ W.T
  LAST                                           figures of the last run: engine, visits, seconds, multiplications, bytes, evaluations of the softmax per visit, status, formed (see prob.formed)
The environment variable GRIT_FLAGS (other options of the compiler) is refused unless GRIT_CHECK is set too: for the checks of test_grit.py only.
DEF, cfg: nothing. {"engine": name} forces one form (for comparisons, never in a test of the method). For the checks only: any name of RULES or CODE, double = 1 (the double precision build of the same source), exact = 1 (the random numbers of grit_ref.py)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import ctypes as C, shutil, subprocess, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"ramp": ("grit2.c", "gritk.c", "grits.c"), "quad": ("gritq2.c",), "laplace": ("gritl.c",)}      # the loops of each engine
FLAGS = ("-O3", "-march=haswell", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fno-tree-slp-vectorize", "-fopenmp-simd", "-shared", "-fPIC")
SOURCES = ("grit.py", "grit.h", *(f for e in FILES.values() for f in e), "grit_rules.md", "grit_ref.py", "grit_ref_quad.py")
RULES = {"B": (8, 16), "G": 8, "every": 32,                                                        # the constants of grit_rules.md, with the names of grit_ref.RULES
         "growth": 1 / 3, "first": 1 / 2, "cut": 0.6, "least": 1 / 4, "most": 50.0, "keep": 1 / 10, "jitter": 1 / 2, "average": 0.3, "ridge": 4.0, "share": 1 / 16, "ahead": 64, "virtual": 200.0}
CODE = {"tol": -1.0, "tol1": -1.0, "numax": -1.0, "maxit": -1, "sweeps": 1, "jt": 1, "copy": -1, "pf": -1, "double": 0, "exact": 0}      # what Section 6 leaves free (-1: chosen by the code)
QUAD = {"block": 64, "grow": 1 / 4, "largest": 1 / 10, "later": 5, "vectors": 7, "pay": 10.0, "more": 4.0, "still": 0.1, "kept": 0.5, "near": 0.3, "chord": 2.0, "cut": (1 - 1e-6, 0.9), "memory": 0.75, "errors": 3.0}      # those of the second part, as in grit_ref_quad.RULES
SWITCH = {"rows": 1, "columns": 100}                                                           # RampNewton for two classes and full rows if n >= rows * d^2 and d <= columns (grit_rules.md, Section 10)
CODE_Q = {"single": -1, "centre": -2, "double": 0, "exact": 0}                                       # its arithmetic (factor in single precision, centred rows: chosen by the build); exact changes nothing: the random numbers are always those of the reference
SPEC = {"name": "grit", "hypers": {}, "fixed": {}, "default": lambda prob: {}, "source": "this study (rules: grit_rules.md)", "needs_dense": False, "role": "other"}
DEF, LAST, _L = {}, {}, {}
I, P, D = C.c_int64, C.c_void_p, C.c_double
TELL, PLAN = C.CFUNCTYPE(I, I, D), C.CFUNCTYPE(None, I, I, P, P, P, P)


class Dense(C.Structure):                                                                      # args_t of grit.h
    _fields_ = [(k, I) for k in "n d K seed".split()] + [("X", P), ("y", P)] + [(k, D) for k in "lam slope step0 kappa avg floor most ridge prior lev mem fd1 acc beta w cut tol tol1 numax tmax".split()] + \
               [(k, I) for k in "ms B every spread mode fit mumode conv coh plain copy maxit jt pf sweeps cols".split()] + [("opt", I * 4), ("ngrid", I)] + \
               [(k, P) for k in "grid snap clock at".split()] + [("tell", TELL), ("first", P), ("acc0", P), ("plan", PLAN), ("visits", D), ("evals", D), ("info", D * 16), ("done", I)]


SPARSE = "slope kappa avg fl vmax ridge prior met delta pmin acc first least part cap look fit low mem unit full ord jit cut".split()


class Sparse(C.Structure):                                                                     # args_t of grits.c
    _fields_ = [(k, I) for k in "n d K seed".split()] + [(k, P) for k in "ptr ind val work y".split()] + [(k, D) for k in ("lam", *SPARSE, "power", "mults")] + [("ms", I), ("ngrid", I), ("grid", P), ("eval", I),
               ("fstop", D), ("maxrows", I), ("maxpass", I), ("out", P), ("Aout", P), ("Wout", P), ("olog", P), ("elog", P), ("mlog", P), ("tell", TELL)]


class Second(C.Structure):                                                                     # args_t of grit.h, second part
    _fields_ = [(k, I) for k in "n d K seed".split()] + [("X", P), ("y", P), ("lam", D)] + [(k, I) for k in "block later vectors".split()] + [(k, D) for k in "grow largest pay more still kept near chord cut cut_few memory errors".split()] + \
               [("single", I), ("centre", I), ("opt", D * 16), ("ngrid", I)] + [(k, P) for k in "grid snap clock at".split()] + [("tell", TELL), ("tmax", D), ("mults", D), ("info", D * 16), ("done", I)]


def lib(double=False, form=None):
    """The compiled loops of an engine (of all of them when it is not given), built once per process in a temporary folder (in /dev/shm when the usual one is full) and deleted as soon as they are loaded."""
    if form is None: return [lib(double, f) for f in FILES][0]
    if os.environ.get("GRIT_FLAGS") and not os.environ.get("GRIT_CHECK"): raise RuntimeError("grit: GRIT_FLAGS changes the compiled code; it is for the checks only")
    if (form, double) not in _L:
        err = "no folder to build in"
        for place in (None, "/dev/shm"):
            try: t = tempfile.mkdtemp(prefix="grit_", dir=place)
            except OSError as e: err = str(e); continue
            try:
                r = subprocess.run(["gcc", *FLAGS, *os.environ.get("GRIT_FLAGS", "").split(), *(["-DDBL", "-DDOUBLE"] if double else []), "-o", t + "/a.so", *(os.path.join(HERE, f) for f in FILES[form]), "-lm"], env=dict(os.environ, TMPDIR=t), stderr=subprocess.PIPE, text=True)
                if r.returncode == 0:
                    L = C.CDLL(t + "/a.so")
                    if any(getattr(L, f[:-2] + "_args")() != C.sizeof(Sparse if f == "grits.c" else Dense if form == "ramp" else Second) for f in FILES[form]): raise RuntimeError("grit: the arguments of the C code and of grit.py differ")
                    _L[form, double] = L; break
                err = r.stderr
            except OSError as e: err = str(e)
            finally: shutil.rmtree(t, ignore_errors=True)
        if (form, double) not in _L: raise RuntimeError("grit: gcc failed: " + err)
    return _L[form, double]


def fine_grid(budget):
    """Checkpoints of the final test, in reads: 0.05, 0.1, 0.15, 0.2, every quarter up to 8, every half up to 20, every one up to 100, then every 1 %."""
    g = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, 101))
    while g[-1] < budget: g.append(g[-1] + g[-1] // 100)
    return [x for x in g if x < budget] + [float(budget)]


def _numpy_stream(seed, n, a, jitter):
    """Checks: the random numbers of grit_ref.py in the compiled code. The rows are named there by their place in the first order."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]); first = rng.permutation(n); u = rng.random(n); view = lambda p, t, k: np.ctypeslib.as_array(C.cast(p, C.POINTER(t)), (k,))
    place = np.empty(n, np.int64); place[first] = np.arange(n); order1 = first.astype(np.int64)
    def plan(T, N, times, v, count, out):
        c = np.empty(n, np.int64); w, a = np.empty(n), np.empty(n); c[first] = view(times, C.c_int32, n); w[first] = view(v, C.c_double, n); a[first] = view(count, C.c_double, n); i = np.repeat(np.arange(n), c)
        t = (np.arange(1, N + 1) - np.repeat(np.cumsum(c) - c, c) - a[i] + jitter * (rng.random(N) - 0.5)) / w[i]; view(out, C.c_int32, N)[:] = place[i[np.argsort(np.abs(1 - np.abs(1 - np.abs(t))), kind="stable")]]
    a.plan = PLAN(plan)
    a.first, a.acc0 = order1.ctypes.data, u.ctypes.data
    return order1, u


def _ramp(prob, cfg, seed, grid, tell, seconds):
    o = {**RULES, **CODE, **(cfg or {})}
    if set(o) - set(RULES) - set(CODE): raise ValueError(f"grit: unknown settings {sorted(set(o) - set(RULES) - set(CODE))}")
    n, d, K, X = prob.n, prob.d, prob.K, prob._X; dbl = bool(o["double"]); g = np.ascontiguousarray(grid, np.int64); m = len(g); error = []; p = lambda x: x.ctypes.data
    clock, at = np.full(m, np.nan), np.zeros(m, np.int64); W = np.zeros((K, d)); c = time.perf_counter(); y = np.ascontiguousarray(prob._y, np.int64); conv = time.perf_counter() - c if y is not prob._y else 0.0      # conversions are on the clock
    sparse = not isinstance(X, np.ndarray); two = K == 2
    if sparse and K > 32: raise ValueError("grit: at most 32 classes for rows in sparse form; give the rows as a full array")
    def told(t, sec):
        LAST["multiplications"] = a.mults if sparse else a.info[14 if two else 11]; sec += conv
        try: return int(bool(tell(int(t), float(sec), np.concatenate([-half, half]) if sparse and two else (half.copy() if sparse else W.copy()))) or bool(seconds and sec > seconds))
        except BaseException as e: error.append(e); return 1                                    # an error or a limit of time in the caller: the run stops, the error is raised again below
    half = np.zeros((1 if two else K, d)) if sparse else None; cb = TELL(told) if tell else TELL()
    if K < 2 or sparse and X.nnz == 0:                                                         # one class, or no entry: the solution is W = 0, where the run starts
        a = Sparse(); two = sparse = True; at, clock = g, np.zeros(m); any(tell and told(t, 0.0) for t in g); LAST.update(multiplications=0.0, evaluations=0.0, bytes=0.0)
    elif sparse:
        c = time.perf_counter() - conv; ptr, ind = X.indptr.astype(np.int64), X.indices.astype(np.int32, copy=False); val = X.data.astype(np.float64, copy=False); conv = time.perf_counter() - c
        out, last = np.zeros((m + 1, 5)), np.zeros_like(half)
        a = Sparse(n=n, d=d, K=K, seed=seed, ptr=p(ptr), ind=p(ind), val=p(val), work=p(val) if dbl else None, y=p(y), lam=prob.lam, slope=o["growth"], kappa=1.0, avg=o["average"], fl=o["least"], vmax=o["most"], ridge=o["ridge"],
                   prior=o["virtual"], met=-1.0, delta=0.3 if o["tol"] < 0 else o["tol"], pmin=1e-4, acc=1.0, first=o["first"], least=24.0, part=1 / 8, cap=1 / 20, look=0.0, fit=4.0, low=1.0, mem=o["keep"], unit=0.0, full=0.5, ord=1.0, jit=o["jitter"], cut=o["cut"],
                   ms=int(o["ahead"]), ngrid=m, grid=p(g), eval=0, fstop=-np.inf, maxrows=2 ** 62, maxpass=2 ** 62, out=p(out), Aout=p(half), Wout=p(last), tell=cb)
        if o["exact"]: a.delta = -1.0; log = (np.zeros(int(g[-1]) + 1, np.int32), np.zeros((int(g[-1]) + 1, 2)), np.zeros(max(10000, int(8 * g[-1] / n)), np.int64)); a.olog, a.elog, a.mlog = map(p, log); LAST["order"], LAST["steps"], LAST["sizes"] = log
        getattr(lib(dbl, "ramp"), "run_d" if dbl else "run_s")(C.byref(a)); k = out[:m, 0] > 0; at, clock = out[:m, 0][k].astype(np.int64), out[:m, 1][k] + conv
        LAST.update(multiplications=a.mults, evaluations=out[:m, 4][k][-1] / max(at[-1], 1) if k.any() else 0.0, bytes=memory(n, d, K, X.nnz), power=a.power)
    else:
        if not (X.flags.c_contiguous and X.dtype == np.float64): raise ValueError("grit: dense data must be a C-ordered float64 array (fit converts it)")
        pick = lambda k, s, e: o[k] if o[k] >= 0 else (e if dbl else s)
        a = Dense(n=n, d=d, K=K, seed=seed, X=p(X), y=p(y), lam=prob.lam, slope=o["growth"], step0=o["first"], kappa=1.0, avg=o["average"], floor=o["least"], most=o["most"], ridge=o["ridge"], prior=o["virtual"], lev=o["share"],
                  mem=o["keep"], fd1=0.0, acc=1.0, beta=1.0, w=o["jitter"], cut=o["cut"], tol=pick("tol", 0.3 if two else 0.5, 1e-12), tol1=pick("tol1", 0.3 if two else 0.5, 1e-12), numax=pick("numax", 3.0, 1e9), tmax=float(seconds or 0), ms=int(o["ahead"]), B=int(o["B"][K > 2] if isinstance(o["B"], tuple) else o["B"]), every=int(o["every"]) // 8, spread=1,
                  mode=0, fit=4, mumode=1, conv=1, coh=1, plain=1, maxit=int(pick("maxit", 8, 60)), jt=int(o["jt"]), sweeps=int(o["sweeps"]), cols=-1,
                  copy=int(o["copy"]) if o["copy"] >= 0 else 1 if n * d <= 2 ** 21 else 2, pf=2 if two and o["pf"] < 0 else int(o["pf"]),
                  ngrid=m, grid=p(g), snap=p(W) if tell else None, clock=p(clock), at=p(at), tell=cb)
        keep = _numpy_stream(seed, n, a, o["jitter"]) if o["exact"] else None
        getattr(lib(dbl, "ramp"), ("grit2" if two else "gritk") + ("_d" if dbl else "_s"))(C.byref(a)); k = int(a.info[0] if two else a.done); at, clock = at[:k], clock[:k] + conv
        LAST.update(multiplications=a.info[14 if two else 11], evaluations=a.evals / max(a.visits, 1), bytes=a.info[7 if two else 12], first_pass=a.info[5] if two else np.nan); del keep
    LAST.update(visits=int(at[-1]) if len(at) else 0, seconds=float(clock[-1]) if len(clock) else 0.0, status="finite" if np.isfinite(half if sparse else W).all() else "diverged")
    if error: raise error[0]
    return at, clock


def _second(form, code, prob, seed, grid, tell, seconds, double, **constants):
    """A run of one of the codes that take the arguments `Second`: RampNewton, Laplace propagation. Full rows only; labels as they are when they are 64-bit numbers."""
    n, d, K, X = prob.n, prob.d, prob.K, prob._X; g = np.ascontiguousarray(grid, np.int64); m = len(g); error = []; p = lambda x: x.ctypes.data
    if not (isinstance(X, np.ndarray) and X.flags.c_contiguous and X.dtype == np.float64): raise ValueError(f"grit: the form {form} needs the rows as a C-ordered float64 array")
    clock, at, W = np.full(m, np.nan), np.zeros(m, np.int64), np.zeros((K, d)); c = time.perf_counter(); y = np.ascontiguousarray(prob._y, np.int64); conv = time.perf_counter() - c if y is not prob._y else 0.0
    def told(t, sec):
        LAST["multiplications"], LAST["formed"] = a.mults, a.info[3] if form == "quad" else 0.0; sec += conv
        try: return int(bool(tell(int(t), float(sec), W.copy())) or bool(seconds and sec > seconds))
        except BaseException as e: error.append(e); return 1
    cb = TELL(told) if tell else TELL(); a = Second(n=n, d=d, K=K, seed=seed, X=p(X), y=p(y), lam=prob.lam, ngrid=m, grid=p(g), snap=p(W) if tell else None, clock=p(clock), at=p(at), tell=cb, tmax=float(seconds or 0), **constants)
    f = getattr(lib(double, form), code); f.restype = I
    if f(C.byref(a)) < 0: raise ValueError(f"grit: sizes that {code} does not take: n {n}, d {d}, K {K}")
    LAST.update(multiplications=a.mults, visits=int(at[a.done - 1]) if a.done else 0, seconds=float(clock[a.done - 1]) + conv if a.done else 0.0, status="finite" if np.isfinite(W).all() else "diverged", info=list(a.info))
    if error: raise error[0]
    return at[:a.done], clock[:a.done] + conv


def _quad(prob, cfg, seed, grid, tell, seconds):
    o = {**QUAD, **CODE_Q, **(cfg or {})}
    if set(o) - set(QUAD) - set(CODE_Q): raise ValueError(f"grit: unknown settings {sorted(set(o) - set(QUAD) - set(CODE_Q))}")
    if quad_refused(prob.d, prob.K): raise ValueError("grit: " + quad_refused(prob.d, prob.K))
    dbl = bool(o["double"]); few, cut = o["cut"]; c = {k: o[k] for k in QUAD if k != "cut"}; c["block"] = max(int(o["block"]), prob.d)
    out = _second("quad", "gritq2" + ("_d" if dbl else "_s"), prob, seed, grid, tell, seconds, dbl, **c, cut=cut, cut_few=few, single=int(not dbl) if o["single"] < 0 else o["single"], centre=(-1 if dbl else 0) if o["centre"] < -1 else o["centre"])
    i = LAST["info"]; LAST.update(factors=i[0], kept=i[1], evaluations=1 + 8 * i[2] / max(LAST["visits"], 1), changed=i[3], bytes=i[7], first_pass=i[6]); return out


def _laplace(prob, cfg, seed, grid, tell, seconds):
    if set(cfg or {}) - {"exact", "double"}: raise ValueError("grit: Laplace propagation has no setting")
    out = _second("laplace", "gritl", prob, seed, grid, tell, seconds, False); LAST.update(evaluations=LAST["info"][0] / max(LAST["visits"], 1), bytes=LAST["info"][2]); return out


def call(prob, cfg, seed, grid, tell=None, seconds=None):
    """One compiled run. grid: checkpoints in visits, increasing; the run ends at the last one, or when tell(visits, seconds, W) says so, or after `seconds` of its own clock.
    Returns (visits, seconds) at the checkpoints that it has passed. LAST: figures of the run."""
    LAST["engine"] = e = _which(prob, cfg); LAST["formed"] = 0.0; return ENGINES[e]["call"](prob, {k: v for k, v in (cfg or {}).items() if k != "engine"}, seed, grid, tell, seconds)


def run(prob, cfg, seed, rec):
    n, W = prob.n, [np.zeros((prob.K, prob.d))]; prob.matrix += ENGINES[_which(prob, cfg)]["ahead"](n, prob.d, cfg) / n
    grid = getattr(rec, "_grid", None) or [g * n for g in np.arange(1, 20 * int(np.ceil(getattr(rec, "budget", None) or getattr(rec, "b", 100))) + 1) / 20]      # another recorder: every twentieth of a pass
    def tell(t, sec, A):
        W[0] = A; prob.grads = t; prob.mults = LAST["multiplications"]; prob.formed = LAST["formed"]; rec.updates = max(rec.updates, t // 8 - 1); rec.after_update(A)
        return rec.stop or not np.isfinite(A).all()
    if hasattr(rec, "note_memory"): rec.note_memory(memory(n, prob.d, prob.K, None if isinstance(prob._X, np.ndarray) else prob._X.nnz, _which(prob, cfg)) / 8)
    call(prob, cfg, seed, np.unique(np.maximum(1, np.ceil(np.asarray(grid, float) - 1e-6)).astype(np.int64)), tell)
    return W[0]


def timing_entry(problem, cfg, seed, targets, budget=100, seconds=None, repeats=3):
    n = problem.n; ms = ENGINES[_which(problem, cfg)]["ahead"](n, problem.d, cfg); goal = min(t for t in targets if t > 0); scale = problem.f0 - problem.fref; gaps = {}
    def tell(t, sec, A):
        gaps[t] = float((problem.objective(A) - problem.fref) / scale) if np.isfinite(A).all() else np.inf
        return not gaps[t] < 1e12 or gaps[t] <= goal
    at, _ = call(problem, cfg, seed, np.unique(np.maximum(1, np.ceil(np.array(fine_grid(budget)) * n - 1e-6)).astype(np.int64)), tell, seconds)
    at = np.unique(at)
    if not len(at): return []
    clocks = [call(problem, cfg, seed, at)[1] for _ in range(max(1, repeats))]
    return [[(int(t) + ms) / n, float(s), gaps[int(t)]] for t, s in zip(at, np.median(clocks, 0))]


class _Data:
    """What `call` needs, for `fit`."""
    def __init__(self, X, y, lam):
        self._X, self._y, (self.n, self.d), self.K = X, y, X.shape, int(y.max()) + 1; self.lam = 1 / self.n if lam is None else float(lam)


def fit(X, y, lam=None, seed=0, passes=20, seconds=None):
    """Softmax regression with the ridge (lam/2)|W|^2, lam = 1/n by default. Ends after `passes` reads of the data or `seconds`. Returns W (K x d) and the figures of the run."""
    dense = isinstance(X, np.ndarray); X = np.ascontiguousarray(X, np.float64) if dense else X.tocsr(); y = np.asarray(y, np.int64)
    if X.ndim != 2 or y.shape != X.shape[:1] or not len(y) or y.min() < 0: raise ValueError("fit: X is n x d, y holds one label 0..K-1 for each row")
    q = _Data(X, y, lam); W = [np.zeros((q.K, q.d))]
    def tell(t, sec, A): W[0] = A; return not np.isfinite(A).all() or bool(seconds and sec >= seconds)
    call(q, None, seed, np.unique(np.maximum(1, np.ceil(np.arange(1, 4 * passes + 1) / 4 * q.n)).astype(np.int64)), tell)
    return W[0], dict(LAST, reads=(LAST.get("visits", 0) + ENGINES[_which(q)]["ahead"](q.n, q.d, None)) / q.n, status="finite" if np.isfinite(W[0]).all() else "diverged")


def work(n, d, K, reads, nnz=None, form=None):
    """Multiplications of a run that has read `reads` n rows (the rows read in advance included). form: the engine, chosen by the sizes when it is not given."""
    return ENGINES[form or engine(n, d, K, nnz is not None)]["work"](n, d, K, reads, nnz)


def memory(n, d, K, nnz=None, form=None):
    """Bytes beyond the data: the most that a run takes (the copy of the rows in single precision, the table, the vectors, the orders)."""
    return ENGINES[form or engine(n, d, K, nnz is not None)]["memory"](n, d, K, nnz)


def _ramp_work(n, d, K, reads, nnz):
    """As the loops do them (columns padded to a multiple of 8). The run itself counts them (LAST, prob.mults); this formula is
    for plans: it supposes the usual number of evaluations of the exponentials and no stop at checkpoints (each of them costs 7 k d for sparse rows)."""
    k = 1 if K == 2 else K; ld = (d + 7) // 8 * 8; s = min(RULES["ahead"], n); V = max(reads * n - s, 0.0); a = min(V, n); b = V - a; new = 1 + np.log2(max(n / s, 1)); one = 22.0 * k * (V + a * (0.2 if K == 2 else 1 + k / 40))      # evaluations of the exponentials: one per visit, more in the first pass
    chunk = min(8.0, max(n / 192, 1)) + max(0.0, 8.5 * np.log(max(min(n / 480, 1e9), 1) ** 0.25)) + 12 if n > 480 else 1 + n / 24
    if nnz is not None:
        r = nnz / n; new = max(0.0, 1 + np.log2(max(a, 1) / max(2 * s, d / r))) + (b > 0); return one + 5 * k * r * V + 2 * r * (a + min(b, n)) + k * d * (2 * min(chunk, a * r / d) + 7 * (1 + new + b / (2.8 * n))) + 20 * d * (1 + new)      # new: renewals of the scales
    if K == 2: w = ld <= 40; return 26 * V + s * (2 * d + ld) + a * (56.5 * ld + 110 if w else 56.25 * ld + 100) / 8 + (22 if w else 16) * ld * chunk + (13 * d + s * ld) * new + b * ((37.25 if w else 33.25) * ld + 130) / 8 + 14 * b + min(b, n) * 3 * ld      # w: the loops for few columns
    return one + k * ld * (a * (2.125 + 7.5 / 16) + b * (3.125 + 6.5 / 16) + 5 * chunk) + 3 * ld * a + 3 * ld * (s + k) * new + 14 * b + min(b, n) * 4 * ld      # the last: the new scales of a row, at its first visit after the first pass


def _ramp_memory(n, d, K, nnz):
    k = 1 if K == 2 else K; ld = (d + 7) // 8 * 8; k8 = (K + 7) // 8 * 8; s = min(RULES["ahead"], n); N = 1.25 * 1.25 * n + 64
    if nnz is not None: return 4.0 * (d * (4 if K == 2 else 3 * (4 if K <= 4 else k8)) + nnz + n * (1 if K == 2 else k8) + 4 * n + 4 * d + 3 * N) + d + 8 * (n + 1)
    if K == 2: return 4.0 * ((n + 21) * ld + 10 * (n + 16)) + 32 * ld + 2560 + 4.5 * (18 * (0.16 * n + 1) + 2.0625 * (2.531 * n + 16) + 113)      # the last: the visits of pass 2 by buckets
    most = 3 + max(0, int(np.ceil(np.log2(max(n / (2 * s), 1))))); return 4.0 * (5 * k * ld + (n + s + 48 + 2 * most) * ld + (n + 1) * k8 + 192 * k8 + n) + 32 * (n + 1) + 40.5 * n + 1280 + 56 * ld + 96 * K + 16384


def quad_refused(d, K):
    """Why RampNewton does not run on these sizes (work arrays of its factorization), or None."""
    return f"RampNewton takes two classes and at most 1,080 columns (d {d}, K {K})" if K != 2 or d > 1080 else None


def _quad_ahead(n, d, cfg):
    """Rows of the first block of RampNewton: they are summed before their visit, to see whether the columns need centring."""
    b = (max(int({**QUAD, **(cfg or {})}["block"]), d) + 7) // 8 * 8; return n if b + b // 4 >= n else b


def _quad_work(n, d, K, reads, nnz):
    """For plans, with the usual number of rows that change the matrix and of factorizations (both depend on the data; the run counts them)."""
    V = reads * n; a = min(V, n); b = min(V - a, n); c = V - a - b; m0 = max(64, d); blocks = 1 + min(np.log(max(a / m0, 1)) / np.log(1.25), np.log(max(0.4 * n / m0, 1)) / np.log(1.25) + 6); passes = max(np.ceil(V / n) - 1, 0)
    changed = min(min(a, m0 + 10 * d * np.log(max(a / m0, 1))) + sum(min(n, 0.5 * 10 * 4.0 ** k * d) for k in range(1, int(min(passes, 12)) + 1)), 1.9 * n); solve = d * (d * (d / 6 + 6) + 8)
    return (9 * d + 60) * (a + b) + (2 * d + 60) * c + changed * (d * d / 2 + 2.5 * d) + (blocks + min(5 * passes, 8)) * solve + 5 * passes * 2 * d * d


def _quad_memory(n, d, K, nnz):
    N, ld = (n + 7) // 8, (d + 9) // 8 * 8; G = (d + 8) // 8 if d <= 7 else 1; ch = min(max(32768 // (32 * d), 4), 32)      # the sum written in gritq2.c
    return 32.0 * N * (d + 1) + 224 * (N + 2) + 1056 * (d + 4) + 24 * (d + 1) * ld + 4 * (8 * G + 2) * (d + 1) + 128 * (ch + 1) + 64 * (ld + 8) + 128 * (d + 2) + 4 * (n + 8) + 8192


def _laplace_work(n, d, K, reads, nnz): k = K - 1; return reads * n * ((1 + k) * (k * d) ** 2 + (k * k + k + 2) * k * d + k * k * d / 2 + 6 * k ** 3 + 7 * (30 * k + k * k * (k / 3 + 3)))


def _laplace_memory(n, d, K, nnz): k = K - 1; q = k * d; return 8.0 * (q * q + q + 2 * q * k + 6 * k * k + 9 * k + 2 * n * k) + 5 * n


def engine(n, d, K, sparse=False):
    """Which form solves a problem of these sizes; nothing else is looked at. RampNewton ("quad") pays d^2 numbers per row that changes its matrix and d^3 per block: it is taken when the rows are many for the columns."""
    return "quad" if K == 2 and not sparse and n >= SWITCH["rows"] * d * d and d <= SWITCH["columns"] else "ramp"


def _which(prob, cfg=None): return (cfg or {}).get("engine") or engine(prob.n, prob.d, prob.K, not isinstance(prob._X, np.ndarray))


ENGINES = {"ramp": {"call": _ramp, "work": _ramp_work, "memory": _ramp_memory, "ahead": lambda n, d, cfg: min(int({**RULES, **(cfg or {})}["ahead"]), n)},      # ahead: rows read before their visit (counted as reads)
           "quad": {"call": _quad, "work": _quad_work, "memory": _quad_memory, "ahead": _quad_ahead},
           "laplace": {"call": _laplace, "work": _laplace_work, "memory": _laplace_memory, "ahead": lambda n, d, cfg: 0}}      # a published rival (gritl.c), never chosen by `engine`
