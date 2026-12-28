"""The engine of the harness: problems, counted access to the data, one run, many runs in parallel.

A method is a Python file with a function run(prob, knobs, seed, rec) and, if it has settings, a dictionary KNOBS of their values (README.md). It sees the
data only through `Door`, which charges every row that is read, and it hands its weights to `rec` after every update. The counts are those of the final test
of the study (adam/recognized/suite.py): one read = one row whose gradient (or residual) is computed at one point; the unit is the pass, n reads.
The method files of adam/bench/methods (SPEC, run) run here unchanged: they receive the problem itself, as in the study."""
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # before numpy: one thread per process, the harness runs the processes in parallel
import numpy as np                          # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT / "adam" / "bench", ROOT / "adam" / "recognized"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import core                                 # noqa: E402
import problems                             # noqa: E402
import suite                                # noqa: E402

DATA, REFS = ROOT / "adam" / "data" / "recognized", ROOT / "adam" / "results" / "recognized" / "ref"
METHOD_DIRS = (HERE / "methods", HERE / "ideas", ROOT / "adam" / "bench" / "methods", ROOT / "adam" / "recognized")
GAPS = (1e-2, 1e-3, 1e-6)
BUDGET = 100.0                              # passes
FLOOR = 1e-9                                # a run stops there: nothing below is ever compared
COLUMNS = ("reads", "seconds", "gap", "updates", "strict", "arithmetic")
INF = float("inf")


# ------------------------------------------------------------------ problems
class Linear(suite.CountingProblem):
    """Ridge multinomial logistic regression on a stored data set, with the counted primitives of the study."""
    kind = "linear"


def linear(name, X, y, lam, lam_name="main", b=128):
    p = core.Problem(name, X, y, lam, lam_name=lam_name)
    p.__class__ = Linear
    p.b, p.X_test, p.y_test = min(b, p.n), None, None
    p.reset()
    return p


def load(task, lam="main"):
    """A task of the main suite ("cc18_11"), a made-up one ("made:n=2000,d=30,K=4,cond=1e4", see made.py) or a small network ("net:...", see nets.py)."""
    if task.startswith("made:"):
        import made
        return made.problem(task)
    if task.startswith("net:"):
        import nets
        return nets.problem(task)
    f = DATA / f"{task}.npz"
    if not f.exists():
        raise FileNotFoundError(f"the data of {task} are not here: python3 adam/recognized/problems.py fetch {task}")
    with np.load(f, allow_pickle=False) as z:
        X, y = problems._unpack(z, "X"), z["y"].astype(np.int64)
        X_test, y_test = (problems._unpack(z, "Xtest"), z["y_test"].astype(np.int64)) if "y_test" in z.files else (None, None)
    r = json.loads((REFS / f"{task}__{lam}.json").read_text())
    p = linear(task, X, y, r["lam"], lam)
    if (p.n, p.d, p.K) != (r["n"], r["d"], r["K"]) or abs(p.f0 - r["f0"]) > 1e-12 * max(1.0, abs(p.f0)):
        raise RuntimeError(f"{task}: the reference value was made for other data")
    p.X_test, p.y_test = X_test, y_test
    p.set_reference(r["fref"], r["cert"])
    return p


def optimum(task, lam="main"):
    """The minimizer of a task (for the diagnosis only), computed again when its file is not here."""
    f = REFS / f"{task}__{lam}.npz"
    if f.exists():
        with np.load(f) as z:
            return z[z.files[0]]
    p = load(task, lam)
    return problems.full_newton(p, np.zeros((p.K, p.d)), log=lambda *a: None)[0]


# ------------------------------------------------------------------ what a method sees
PRIMITIVES = ("residuals", "backproject", "full_residuals", "full_backproject", "probabilities", "hess_vec_residuals", "weighted_gram", "gram_matvec", "project", "feature_stats")      # of adam/bench/core.py


class Door:
    """Counted access to a problem. The data, the optimal value and the objective are not reachable from here by accident."""
    __slots__ = ("n", "d", "K", "lam", "b", "sparse", "kind", "shape", "start", "batches", "grad", "loss", "loss_grad", "matrices", "factors", "hvp", "rows", "labels", *PRIMITIVES)

    def __init__(self, p):
        self.n, self.lam, self.b, self.kind = p.n, p.lam, p.b, p.kind
        if p.kind == "linear":
            _linear_door(self, p)
        else:
            p.open(self)

    def __getattr__(self, name):                       # only called for a name that is not set
        raise AttributeError(f"a method has no access to prob.{name} here. Allowed: {', '.join(Door.__slots__)}")


def _linear_door(o, p):
    o.d, o.K, o.sparse, o.shape = p.d, p.K, p.sparse, (p.K, p.d)
    for k in PRIMITIVES:
        setattr(o, k, getattr(p, k))
    everyone = np.arange(p.n)

    def loss_grad(w, idx=None):
        X, y = (p._X, p._y) if idx is None else (p._block(idx), p._y[idx])
        p.grads += len(y)
        Z = X @ w.T
        p.mults += 2 * p._entries(idx) * p.K
        top = Z.max(axis=1)
        E = np.exp(Z - top[:, None])
        s, at = E.sum(axis=1), everyone[:len(y)]
        value = float((np.log(s) + top - Z[at, y]).mean() + 0.5 * p.lam * np.vdot(w, w))
        E /= s[:, None]
        E[at, y] -= 1.0
        p._in_batches += 0 if idx is None else len(idx)
        if idx is None:
            p._used = p.grads - p._in_batches
        return value, (E.T @ X) / len(y) + p.lam * w

    def grad(w, idx=None):
        """Gradient of the mean loss of the rows idx (all rows by default) plus the ridge. Charges one read per row."""
        if idx is None:
            return p.full_backproject(p.full_residuals(w)) / p.n + p.lam * w
        return p.backproject(p.residuals(w, idx), idx) / len(idx) + p.lam * w

    def loss(w, idx=None):
        """Value on the rows idx, ridge included. Charges one read per row, as a gradient: use loss_grad when both are wanted at the same point."""
        X, y = (p._X, p._y) if idx is None else (p._block(idx), p._y[idx])
        p.grads += len(y)
        p._in_batches += len(y)
        p.mults += p._entries(idx) * p.K
        Z = X @ w.T
        top = Z.max(axis=1)
        return float((np.log(np.exp(Z - top[:, None]).sum(axis=1)) + top - Z[everyone[:len(y)], y]).mean() + 0.5 * p.lam * np.vdot(w, w))

    def hvp(w, v, idx=None, R=None):
        """Hessian of the rows idx at w, applied to v. Charges one read per row."""
        B = p.hess_vec_residuals(w, v, idx, R)
        return (p.full_backproject(B) / p.n if idx is None else p.backproject(B, idx) / len(idx)) + p.lam * v

    def rows(idx):
        """The rows themselves. Free when the last primitive read the same rows; otherwise charged one read each."""
        p.other += p._new(idx)
        return p._block(idx)

    def labels(idx=None):
        return p._y if idx is None else p._y[idx]

    o.start = lambda seed=None: np.zeros((p.K, p.d))
    o.batches = lambda seed, b=None, order="iid": core.batches(p, seed, min(int(b or p.b), p.n), order)
    o.matrices = lambda w: [w]
    o.factors = lambda w, idx: [(p.residuals(w, idx), p._block(idx))]
    o.grad, o.loss, o.loss_grad, o.hvp, o.rows, o.labels = grad, loss, loss_grad, hvp, rows, labels


# ------------------------------------------------------------------ the recorder
class Stop(BaseException):
    """A run that does not come back to the recorder within three times its limit of time."""


class Recorder:
    """Called with the weights after every update: rec(w) is True when the run is over. The gap is measured, outside the clock, at the first update after
    0.05, 0.1, 0.15, 0.2, 0.25, 0.5, ... passes (the grid of the final test). rec.log(step=..., ...) keeps figures of the method for `lab.py why`."""

    def __init__(self, p, budget=BUDGET, floor=FLOOR, limit=60.0, keep=None):
        self._p, self._budget, self._floor, self._seconds, self._keep = p, budget, floor, limit, keep
        self._limit = budget * p.n                      # name used by the compiled programs of the study, as _grid
        self._grid = [c * p.n for c in (p.grid if hasattr(p, "grid") else suite.fine_grid)(budget)]
        self._k, self._last, self._seen = 0, None, 0
        self.updates, self.memory, self.status, self.stop = 0, 0, "complete", False
        self.points, self.notes, self._now, self.held, self.kept = [[0.0, 0.0, 1.0, 0, 0.0, 0.0]], [], {}, [], []
        self.elapsed, self._t0 = 0.0, time.perf_counter()

    # --- for the method
    def __call__(self, w):
        self.after_update(w)
        return self.stop

    def room(self, c):
        """True if c more reads fit in the budget."""
        return self._p.grads + c <= self._limit

    def passes(self):
        return self._p.grads / self._p.n

    def note_memory(self, numbers):
        self.memory = max(self.memory, int(numbers))

    def log(self, **figures):
        self._now.update({k: float(v) for k, v in figures.items()})

    # --- the harness
    def reads(self):
        p = self._p
        return p.grads / p.n + p.matrix + p.other

    def _record(self, w):
        p = self._p
        gap = (p.objective(w) - p.fref) / (p.f0 - p.fref)
        self.points.append([self.reads(), self.elapsed, gap, self.updates, self.reads() + p.formed, p.mults])
        self._seen = self.updates
        if self._now:
            self.notes.append([self.reads(), dict(self._now)])
        if self._keep:
            self.kept.append([self.reads(), self._keep(w)])
        return gap

    def after_update(self, w):
        self.updates += 1
        self._last = w
        g, end = self._p.grads, self._limit
        due = self._k < len(self._grid) and g >= self._grid[self._k]
        now = time.perf_counter()
        late = self.elapsed + now - self._t0 > self._seconds
        if not due and g < end and not late:
            return
        self.elapsed += now - self._t0
        if due:
            gap = self._record(w)
            while self._k < len(self._grid) and g >= self._grid[self._k]:
                self._k += 1
            if not math.isfinite(gap) or (gap > 10.0 and self.passes() > suite.EXCURSION):
                self.status, self.stop = "diverged", True
            elif gap <= self._floor:
                self.status, self.stop = "arrived", True
        if g >= end:
            self.stop = True
        if late and not self.stop:
            self.status, self.stop = "limit of time", True
        self._t0 = time.perf_counter()

    def finish(self):
        self.elapsed += time.perf_counter() - self._t0
        w = self._last
        if self.status in ("complete", "limit of time") and w is not None and self._seen != self.updates:
            if not math.isfinite(self._record(w)):
                self.status = "diverged"
        if self.status == "complete" and self.passes() < 0.98 * self._budget:
            self.status = "gave up"                     # the method returned before the end of the budget
        if w is not None and np.isfinite(w).all():
            self.held = self._p.held_out(w) if hasattr(self._p, "held_out") else held_out(self._p, w)
        self._last, self.stop = None, True


class _Rec:
    """What the method holds of the recorder: no gap can be read from it."""
    __slots__ = ("_call", "room", "passes", "note_memory", "log", "budget", "_r")

    def __init__(self, r):
        self._call, self.room, self.passes, self.note_memory, self.log, self._r = r.__call__, r.room, r.passes, r.note_memory, r.log, r
        self.budget = r._budget                         # in passes: a method that uses it is tied to it, say so in the file

    def __call__(self, w):
        return self._call(w)

    def after_update(self, w):
        self._call(w)

    stop = property(lambda self: self._r.stop)
    updates = property(lambda self: self._r.updates)


def held_out(p, w):
    """[error, loss] on the held-out rows of a linear task, [] when it has none."""
    if getattr(p, "X_test", None) is None:
        return []
    Z = np.asarray(p.X_test @ w.T)
    m = Z.max(axis=1)
    return [float((Z.argmax(axis=1) != p.y_test).mean()), float((np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m - Z[np.arange(len(Z)), p.y_test]).mean())]


# ------------------------------------------------------------------ methods
class Method:
    """A method file. `old`: a file of the study, which receives the problem itself and counts what it reads by its own means."""

    def __init__(self, path, knobs=None):
        self.path = Path(path).resolve()
        self.source = self.path.read_text()
        spec = importlib.util.spec_from_file_location("method_" + self.path.stem, self.path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        if not hasattr(self.module, "run"):
            raise ValueError(f"{self.path.name} has no function run(prob, knobs, seed, rec)")
        self.old = hasattr(self.module, "SPEC")
        if self.path.parent == ROOT / "adam" / "recognized" and callable(getattr(self.module, "lib", None)):
            self.module.lib()                               # compiled here, before the processes start: ten to thirty seconds
        self.name, self.given = self.path.stem, dict(knobs or {})
        known = getattr(self.module, "KNOBS", {})
        if not self.old and (wrong := set(self.given) - set(known)):
            raise ValueError(f"{self.name} has no setting {', '.join(sorted(wrong))}; it has {', '.join(known) or 'none'}")
        self.knobs = dict(known, **self.given)
        self.sha = hashlib.sha256((self.source + json.dumps(self.given, sort_keys=True)).encode()).hexdigest()[:8]
        self.about = (self.module.__doc__ or "").strip().split("\n")[0]

    @property
    def label(self):
        return self.name + ("[" + ",".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.given.items()) + "]" if self.given else "")

    def settings(self, p):
        """The settings of a run. Old files: the default rule of the file, whose reads are charged; without one, the centres of its search."""
        if not self.old:
            return {k: v(p) if callable(v) else v for k, v in self.knobs.items()}
        spec = self.module.SPEC
        cfg = spec["default"](p) if spec.get("default") else None
        if cfg is None:
            cfg = dict(spec.get("fixed", {}), **{k: h["center"](p) if callable(h["center"]) else h["center"] for k, h in spec.get("hypers", {}).items()})
        return dict(cfg, **self.given)


ALIAS = {"ramp": "grit", "ct_adam": "ct_adam12c"}          # the two methods of the study: adam/recognized/


def find(name, knobs=None):
    """A method by its name (methods/, ideas/, then the files of the study) or by the path of its file."""
    name = ALIAS.get(name, name)
    if name.endswith(".py") and Path(name).exists():
        return Method(name, knobs)
    for d in METHOD_DIRS:
        f = d / f"{name}.py"
        if f.exists() and not name.startswith("_"):
            return Method(f, knobs)
    near = sorted({f.stem for d in METHOD_DIRS[:3] for f in d.glob("*.py") if not f.stem.startswith("_") and (name[:4] in f.stem)})
    raise FileNotFoundError(f"no method named {name}" + (f"; close names: {', '.join(near[:8])}" if near else "") + ". To start one: python3 harness/lab.py new " + name)


# ------------------------------------------------------------------ one run
def _alarm(*_):
    raise Stop


def clean(text):
    """An error message without the folders of this account: records are shared."""
    return text.replace(str(ROOT) + "/", "").replace(str(Path.home()), "~")


def run_one(method, p, seed, budget=BUDGET, limit=60.0, floor=FLOOR, keep=None):
    """One run of a method on a loaded problem: {"seed", "status", "points" (columns COLUMNS), "held", "memory", "notes", "error"}."""
    p.reset()
    p._is_ours, p._seconds, p._held_now = True, limit, False
    error, rec = None, None
    old = signal.signal(signal.SIGALRM, _alarm) if limit < INF else None
    if limit < INF:
        signal.setitimer(signal.ITIMER_REAL, 3 * limit + 5)
    try:
        t0 = time.perf_counter()
        door = p if method.old else Door(p)
        knobs = method.settings(door)
        rec = Recorder(p, budget, floor, limit, keep)
        rec.elapsed += time.perf_counter() - t0         # the reads of a default rule are already in the counters
        rec.points[0] = [rec.reads(), rec.elapsed, 1.0, 0, rec.reads() + p.formed, p.mults]
        rec._t0 = time.perf_counter()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            method.module.run(door, knobs, seed, rec if method.old else _Rec(rec))
    except Stop:
        if rec:
            rec.status, rec._last = "limit of time", None
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as e:
        rec.status, error = "diverged", f"{type(e).__name__}: {e}"
    except Exception as e:                               # noqa: BLE001  (a bug of the method: reported with its line)
        where = [f for f in traceback.extract_tb(e.__traceback__) if Path(f.filename).resolve() == method.path]
        error = clean(f"{type(e).__name__}: {e}") + (f"\n    {method.path.name}, line {where[-1].lineno}: {where[-1].line}" if where else "\n" + clean(traceback.format_exc(limit=-3)))
        bad = isinstance(e, ValueError) and any(w in str(e).lower() for w in ("nan", "inf", "finite"))
        if rec is None or not bad:
            return {"seed": seed, "status": "error", "error": error, "points": rec.points if rec else [[0.0, 0.0, 1.0, 0, 0.0, 0.0]], "held": [], "memory": 0, "notes": []}
        rec.status = "diverged"
    finally:
        if limit < INF:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rec.finish()
    out = {"seed": seed, "status": rec.status, "points": rec.points, "held": rec.held, "memory": rec.memory, "notes": rec.notes}
    if rec.kept:
        out["kept"] = rec.kept
    if error:
        out["error"] = error
    return out


def cost(run, gap, unit="reads", budget=BUDGET):
    """What the run had spent at the first measured point with this gap, infinite if it does not get there within the budget."""
    j = COLUMNS.index(unit)
    if run["status"] == "error":
        return INF
    for q in run["points"]:
        if q[0] > budget + 1e-9:
            break
        if q[2] <= gap:
            return q[j]
    return INF


# ------------------------------------------------------------------ many runs
def _child(pipe, method, task, lam, seeds, budget, limit, pace, floor, keep):
    try:
        os.nice(10)
        p = load(task, lam)
        runs = [run_one(method, p, s, budget, limit, floor, np.array if keep else None) for s in seeds]
        speed = None
        if pace and p.kind == "linear" and any(r["status"] != "error" for r in runs):            # time of a pass of plain Adam, here and now: the yardstick of the seconds
            speed = run_one(_ADAM, p, 0, 5.0 if p.n > 5000 else 30.0, limit)["points"][-1]
            speed = speed[1] / speed[0]
        pipe.send((runs, speed))
    except BaseException as e:                           # noqa: BLE001
        pipe.send(([{"seed": s, "status": "error", "error": clean(f"{type(e).__name__}: {e}"), "points": [[0.0, 0.0, 1.0, 0, 0.0, 0.0]], "held": [], "memory": 0, "notes": []} for s in seeds], None))
    finally:
        pipe.close()


_ADAM = None


def run_jobs(jobs, budget=BUDGET, limit=60.0, workers=0, pace=False, floor=FLOOR, tell=None, keep=False):
    """[(runs, seconds of a pass of plain Adam or None)] for a list of jobs (method, task, ridge, seeds), in their order. Each job has a process of its own: a crash or a lack of memory loses this job
    only and is reported. tell(done, total): progress. keep: the runs carry their iterates at the checkpoints."""
    global _ADAM
    if pace and _ADAM is None:
        _ADAM = Method(HERE / "methods" / "adam.py")
    workers, ctx, out, live = workers or free_cores(), mp.get_context("fork"), [None] * len(jobs), []
    todo = sorted(range(len(jobs)), key=lambda i: -seconds(jobs[i][1]) * len(jobs[i][3]))             # the longest first
    while todo or live:
        while todo and len(live) < workers:
            i = todo.pop(0)
            here, there = ctx.Pipe(duplex=False)
            q = ctx.Process(target=_child, args=(there, *jobs[i], budget, limit, pace, floor, keep), daemon=True)
            q.start()
            there.close()
            live.append((q, here, i, time.time()))
        for item in list(live):
            q, here, i, born = item
            s = jobs[i][3]
            got = None
            if here.poll(0.02 if len(live) < 20 else 0.002):
                try:
                    got = here.recv()
                except EOFError:                        # the process died without a word
                    pass
            elif q.is_alive() and time.time() - born < 60 + (4 * limit + 10) * len(s):
                continue
            if got is None:
                q.kill()
                got = [{"seed": x, "status": "error", "error": "its process was killed (memory?) or never came back", "points": [[0.0, 0.0, 1.0, 0, 0.0, 0.0]], "held": [], "memory": 0, "notes": []} for x in s], None
            q.join()
            here.close()
            live.remove(item)
            out[i] = got
            if tell:
                tell(sum(x is not None for x in out), len(jobs))
    return out


def share(task, seeds, few=1, budget=BUDGET):
    """The seeds of a task in parts of about five seconds; at least `few` parts."""
    k = max(1, min(len(seeds), max(few, math.ceil(seconds(task) * budget / 100 * len(seeds) / 5))))
    return [seeds[i::k] for i in range(k)]


def gather(parts):
    """{"runs", "adam_pass"} of one method on one task, from its jobs."""
    return {"runs": sorted((r for runs, _ in parts for r in runs), key=lambda r: r["seed"]), "adam_pass": min((p for _, p in parts if p), default=None)}


def evaluate(method, tasks, seeds, lam="main", workers=0, budget=BUDGET, pace=True, **k):
    """{task: {"runs": [...], "adam_pass": seconds}}: one method on several tasks; the options of run_jobs."""
    workers = workers or free_cores()
    few = math.ceil(workers / max(1, len(tasks)))                      # more cores than tasks: the seeds of a task are shared out, as those of a long task
    jobs = [(method, t, lam, s) for t in tasks for s in share(t, seeds, few, budget)]
    got = run_jobs(jobs, budget=budget, workers=workers, pace=pace, **k)
    return {t: gather([g for g, j in zip(got, jobs) if j[1] == t]) for t in tasks}


def seconds(task):
    """Rough time of a numpy run of 100 passes, measurements included: to share out the work, never a result."""
    if task.startswith("net:"):
        return 40.0
    f = REFS / f"{task}__main.json"
    if not f.exists():
        return 1.0
    r = json.loads(f.read_text())
    n, dK = r["n"], r["d"] * r["K"]
    return 100 * n / 128 * (2e-4 + 256 * dK / 1.5e9) + 138 * n * (dK / 2e9 + r["K"] * 2e-8)


def free_cores():
    """Processes to use: machine.py decides when it exists, else all the cores but two."""
    m = machine()
    return m.workers() if m else max(1, (os.cpu_count() or 2) - 2)


def machine():
    """The optional file machine.py (never versioned): allow(minutes) -> (bool, message), workers() -> int, submit(command, cores, minutes) -> str. For machines with rules of use or a queue."""
    f = HERE / "machine.py"
    if not f.exists():
        return None
    spec = importlib.util.spec_from_file_location("harness_machine", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
