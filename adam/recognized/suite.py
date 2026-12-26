#!/usr/bin/env python3
"""Runs methods on the problems of adam/recognized/problems.py with the tuning procedure of the harness. (The order of the jobs and their submission: blocks.py.)

  python3 adam/recognized/suite.py run --suite S --methods m1,m2 [--lam main] [--part k/m] [--names a,b] [--tracks tuned,default]
                                       [--methods-dir DIR ...] [--retry REASON]
  python3 adam/recognized/suite.py accuracy NAMES [--schedules cuts,linear]      suite G without a ridge: tuned Adam, final training accuracy
  python3 adam/recognized/suite.py merge --suite S [--gzip]         one file per method instead of one per job (no job running)
  python3 adam/recognized/suite.py compare NAMES --methods m1,m2    result lines against the stored cells of the study (problems lib_*)

A cell is (problem, ridge, method); its result is one JSON line per track in adam/results/recognized/<suite>/<method>.jsonl, or _job-<name>.jsonl for the jobs of
blocks.py: "tuned" (selected configuration, tuning runs in short form, ten reporting runs) and "default" (the default rule, ten runs). The two registered methods
(REGISTERED: grit, the row method, which leads; ct_adam12, the matrix method; their printed names are in stats.py) have the track "default" only, on every task. Where one run may take an hour and one process
fills a machine, the ten seeds are cells of their own (field "seeds"): readers put them together. A cell that is already in the files of the suite is skipped; an error
is written as a line with the field "error" and does not stop the others (--retry runs such cells again; readers must take the last line of a key).

Both come from ONE COMPILED CODE EACH, for the reads and for the seconds: adam/recognized/grit.py and adam/recognized/ct_adam12c.py (METHOD_FILES; adam/bench/methods/ct_adam12.py is an
earlier engine and is not run here). They read prob._X themselves, so nothing that they do is seen by the counters below: their reads (rows read for a gradient, in prob.grads), their
other looks at the rows (in prob.matrix), their multiplications (in prob.mults) and their memory come from THEIR OWN CODE. The counts are checked by the agents who
wrote them and by an outside reader, not here. REFERENCE: a second, slow program of each method, written from its rules, is one more method, run with the default rule on the three seeds
REFERENCE_SEEDS: stats.py prints the ratio of the reads (a check of the implementation, never a result). VARIANT: grit_ramp is grit held to its first form, for the tasks where the
sizes give it to another engine (`engine` of grit.py); described, never tested; everywhere else its cell is "not applicable". `laplace`, in the same list as soon as grit.py has that engine
(sizes.grit_forms), is NOT OURS: Laplace propagation (2003) with one row per factor, a published rival that shares the code of the second form; default rule, nothing to tune, no stop at a large gap, run
where sizes.laplace_refused allows it. A run of grit takes 1 to 50 ms on most tasks: the ten seeds share one process unless the sizes say more than a minute (`processes`). The loop seconds of these files are not used: the seconds are those of timing.py.

What comes from where:
  * procedure: `cmd_tune` of adam/bench/run.py, called as it is: grids of 24 configurations, one extension, seeds 0 and 1, stall rule,
    selection at 1e-6 (at the smallest target of a method restricted by SPEC["targets"]), then seeds 10 to 19 for the selected
    configuration and for the default rule, stop at the smallest reportable target, 100 passes over the rows (BENCH_PROTOCOL.md, Section 5
    and A1.5). Only the loading of the problem and of the method and the place of the result file are replaced, in this process;
  * checkpoints: 0.05, 0.1, 0.15, 0.2 pass, every quarter of a pass up to 8 passes, every half pass up to 20, then every pass (design,
    Section 5). `--grid bench` gives the grid of the harness (checks only);
  * budget: 100 passes over the rows, 200 for PROMISE (design, Section 3, B). Matrix passes and other reads do not end a run: the reader of
    the files applies the limit of its unit;
  * other reads (design, Section 5: "every other full read, one each"), counted by CountingProblem: the column statistics and row norms
    (`feature_stats`) are one read; a back-projection of all the rows is one read (a recomputed mean) unless a gradient or a
    Hessian-vector product of all the rows was charged since the previous one, outside the primitives for batches; `gram_matvec` and `project`, which the harness charges less than one gradient per row, are completed to
    one read of the rows they use, unless the previous primitive used the same rows;
  * F at every recorded point, in full precision, so that gaps can be recomputed if a lower value is ever found (design, Section 5);
  * multiplications of the data primitives (products with rows, back-projections, matrices of products of columns): a LOWER BOUND of the
    arithmetic of Section 5, since the work of a method on its own arrays, or on prob._X read directly, is not seen from here. For the two registered methods the
    last column "arithmetic" is complete (`arithmetic_of`; absent for ct_adam12 on wide sparse data, where it runs in numpy);
  * a run is stopped as "diverged" when a value is not finite; for the published methods also when a gap above 10 is recorded after two passes. The harness stops
    every run at the first gap above 10: here an early excursion ends nothing, and the two registered methods are never stopped by the size of their gap (a rule in their
    favour, without effect on a run that converges: Adam has the same one, adam_star.py);
  * limit on the time of one run (loop seconds): 300 s, and 3,600 s on the problems where one read of ct_adam12 costs more than 2 s (sizes.py: from n, d, K
    alone, the same for every method; tuning runs keep 300 s). The run stops and keeps its points, status "stopped: time limit". A run whose method does not
    come back to the recorder is interrupted after three times the limit (the two registered codes come back at every checkpoint);
  * one process at a time for ct_adam12 on the problems where its matrices exceed 2 GB (sizes.alone);
  * suite G: accuracy on the training rows at the last iterate (field "train_accuracy" of a run);
  * held-out rows: loss and error rate at the checkpoints of the reporting runs of HELD_SEEDS (design, Section 9), outside the clock.
"""
import problems                                                       # first: one BLAS thread, paths, targets

import argparse
import contextlib
import gzip
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import core
import hostlabel
import scipy
import run as harness                                                 # adam/bench/run.py
import sizes

ROOT, HERE = problems.ROOT, problems.HERE
RES = Path(os.environ["ADAM_REC_OUT"]) if os.environ.get("ADAM_REC_OUT") else ROOT / "adam" / "results" / "recognized"
STUDY = Path.home() / "adam-study-v2" / "evaluator" / "adam"          # stored cells of the second round (cost estimates only)
METHOD_DIRS = [ROOT / "adam" / "bench" / "methods"]
RUN_SECONDS = sizes.RUN_SECONDS                                       # of a tuning run; of a reporting run: sizes.run_limit
HARD = 3.0                                                            # a run that does not come back to the recorder is interrupted after HARD times its limit
EXCURSION = 2.0                                                       # passes during which a gap above 10 stops nothing
HELD_SEEDS = (10, 11, 12)
TRACKS = ("tuned", "default")
SAME_AS_MAIN = {"promise": {"r2"}, "senteval": {"r5"}}               # second names of the main ridge
BUDGETS = {"promise": 200}                                            # passes, by suite; core.BUDGET (100) for the others
POINT_COLUMNS = ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates", "other_reads", "objective",
                 "primitive_multiplications", "formed"]              # formed: rows / n whose products of columns entered a matrix during their visit (second form of grit; 0 for the others): no read by the
                                                                      # rule of Section 5, counted once more in the unit "strict" of stats.py

VERSIONS = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}

REGISTERED = ("grit", "ct_adam12")                                    # the frozen methods: the row method, which leads, and the matrix method
OURS = REGISTERED[0]
REFERENCE, REFERENCE_SEEDS = {"grit": "grit_ref", "ct_adam12": "ct_adam12r"}, (10, 11, 12)      # reference program of each compiled method, and its seeds
VARIANT = {"grit_ramp": ("grit", {"engine": "ramp"}),                    # described only: the first form of grit alone, on the tasks where grit.py takes its other engine
           **({"laplace": ("grit", {"engine": "laplace"})} if "laplace" in sizes.grit_forms() else {})}      # a published rival in the code of grit.py: nothing else switches it on
OWN = (*REGISTERED, *VARIANT, *REFERENCE.values())                       # our programs: the default rule only; no run of theirs is stopped because of a large gap
METHOD_FILES = {"grit": HERE / "grit.py", **{m: HERE / "grit.py" for m in VARIANT}, "grit_ref": HERE / "grit_ref.py", "ct_adam12": HERE / "ct_adam12c.py"}      # looked at first; every other method: the folders of METHOD_DIRS
LOADED = {}                                                           # {(name, file): module} of METHOD_FILES, with their compiled code
# design, Section 8, item 4, in its order; where the study has several files of one method, the choice is made here
PUBLISHED = ("lbfgs", "newton_exact", "newton_cg_sub", "bp_ssn_unit", "bp_tron", "saga", "sag_ls", "lkatyusha", "bp_dcd_me", "bp_nim",
             "sketchysaga_nys", "sketchysaga_ssn", "zp_soap", "zp_shampoo", "zp_sophia", "zp_adahessian", "sf_sfadam", "sf_prodigy",
             "zm_adan2", "zv_mars")
TWO_CLASSES = {"bp_dcd_me": "bp_dcd_lr"}                              # dual coordinate ascent: one published method per number of classes
SAFETY = 1.5


# ------------------------------------------------------------------ patches of the harness, in this process only
def fine_grid(budget):
    g = [0.05, 0.1, 0.15, 0.2] + [i / 4 for i in range(1, 33)] + [8 + i / 2 for i in range(1, 25)] + list(range(21, int(budget) + 1))
    return [c for c in g if c <= budget]


GRIDS = {"fine": fine_grid, "bench": core.checkpoint_grid}


class CountingProblem(core.Problem):
    """The problem of the harness, which also counts the reads that it does not charge (`other`, in full reads) and the multiplications
    of the primitives (`mults`). The arithmetic is untouched. A loaded problem is turned into one by changing its class.
    Some methods (L-BFGS, TRON) charge prob.grads themselves for a full gradient and read prob._X: a full back-projection is therefore
    recognized as the second half of a gradient by the gradients charged outside the batch primitives, not by the calls."""

    def reset(self):
        self.grads, self.other, self.mults, self.formed, self._in_batches, self._used = 0, 0.0, 0.0, 0.0, 0.0, 0.0

    def _entries(self, idx=None):
        if self.sparse:
            return (self._X if idx is None else self._block(idx)).nnz
        return (self.n if idx is None else len(idx)) * self.d

    def _new(self, idx):
        """Rows to read, as a part of n: 0 for the rows that the last primitive used (they are in memory)."""
        c = self._cache_idx
        return 1.0 if idx is None else 0.0 if c is not None and np.array_equal(c, idx) else len(idx) / self.n

    def residuals(self, W, idx):
        out = super().residuals(W, idx)
        self.mults += self._entries(idx) * self.K
        self._in_batches += len(idx)
        return out

    def backproject(self, Rb, idx, squared=False):
        self.mults += self._entries(idx) * Rb.shape[1]
        return super().backproject(Rb, idx, squared)

    def full_residuals(self, W):
        self.mults += self._entries() * self.K
        return super().full_residuals(W)

    def full_backproject(self, R, squared=False):
        full = self.grads - self._in_batches                          # gradients charged for all the rows at once
        if full - self._used >= self.n * (1 - 1e-9):
            self._used = full
        else:
            self.other += 1.0
        self.mults += self._entries() * R.shape[1]
        return super().full_backproject(R, squared)

    def hess_vec_residuals(self, W, V, idx=None, R=None):
        self._in_batches += 0 if idx is None else len(idx)
        self.mults += self._entries(idx) * self.K * (2 if R is None else 1)
        return super().hess_vec_residuals(W, V, idx, R)

    def weighted_gram(self, idx=None, w=None):
        self.mults += self._entries(idx) * self.d
        return super().weighted_gram(idx, w)

    def gram_matvec(self, v, idx=None):
        self.other += (1 - 1 / self.K) * self._new(idx)
        self.mults += 2 * self._entries(idx)
        self._in_batches += (self.n if idx is None else len(idx)) / self.K
        return super().gram_matvec(v, idx)

    def project(self, V, idx=None):
        r = 1 if np.ndim(V) == 1 else np.shape(V)[1]
        self.other += max(0.0, 1 - r / (2 * self.K)) * self._new(idx)
        self.mults += self._entries(idx) * r
        self._in_batches += (self.n if idx is None else len(idx)) * r / (2 * self.K)
        return super().project(V, idx)

    def feature_stats(self):
        self.other += 1.0
        self.mults += self._entries()
        return super().feature_stats()


class HardLimit(BaseException):
    pass


class Recorder(core.Recorder):
    """The recorder of the harness, with the time limit and the held-out figures."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.cut, self.held = False, []
        self.extra = [[self.prob.other, self.prob.mults, self.prob.formed]]             # parallel to self.points and self.values

    def _excursion(self):
        """Undoes the stop of the harness at a finite gap above 10, for our method and before EXCURSION passes."""
        if self.status == "diverged" and np.isfinite(self.points[-1][2]) and (self.prob._is_ours or self.passes() <= EXCURSION):
            self.status = "complete"
            return True
        return False

    def after_update(self, W):
        super().after_update(W)
        if self.stop and self._excursion():
            self.stop = self.prob.grads >= self._limit
        if not self.stop and self.elapsed + time.perf_counter() - self._t0 > self.prob._seconds:
            self.cut = self.stop = True

    def _record(self, W):
        X = self.prob.X_test
        if getattr(self.prob, "_held_now", False) and X is not None and np.isfinite(W).all():
            y = self.prob.y_test
            Z = np.asarray(X @ W.T)
            m = Z.max(axis=1)
            loss = (np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m - Z[np.arange(len(y)), y]).mean()
            self.held.append([round(self.passes(), 5), harness.sig(loss, 5), harness.sig((Z.argmax(axis=1) != y).mean(), 5)])
        self.extra.append([self.prob.other, self.prob.mults, self.prob.formed])
        return super()._record(W)

    def finish(self):
        W = self._last_W
        super().finish()
        self._excursion()
        if self.prob.suite == "dad" and W is not None and np.isfinite(W).all():
            self.accuracy = float(np.mean(np.asarray(self.prob._X @ W.T).argmax(axis=1) == self.prob._y))
        if self.cut and self.status == "complete":
            self.status = "stopped: time limit"
        return self


def _alarm(*_):
    raise HardLimit


def guarded(fn):
    """run(...) of a method, interrupted after HARD times its limit."""
    def run(prob, cfg, seed, rec):
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, HARD * getattr(prob, "_seconds", RUN_SECONDS))
        try:
            return fn(prob, cfg, seed, rec)
        except HardLimit:
            rec.cut, rec._last_W = True, None                         # the iterate may be half updated: not recorded
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
    return run


_execute = harness.execute


def budget_of(prob):
    return BUDGETS.get(getattr(prob, "suite", None), 100)


def limit_of(prob):
    return sizes.run_limit(prob.n, prob.d, prob.K, prob.b, prob._X.nnz if prob.sparse else None)


def execute(prob, mod, cfg, seed, budget=None, **k):
    prob.__class__ = CountingProblem
    prob.reset()
    prob._held_now = seed in HELD_SEEDS
    name = method_name(mod)
    prob._is_ours = name in OWN or mod.SPEC.get("role") == "candidate"
    prob._seconds = limit_of(prob) if seed in harness.SEEDS else RUN_SECONDS
    r = _execute(prob, mod, cfg, seed, budget=budget or budget_of(prob), **k)
    for p, F, (other, mults, formed) in zip(r["points"], r["_rec"].values, r["_rec"].extra):
        p += [harness.sig(other), float(F) if np.isfinite(F) else str(F), harness.sig(mults), harness.sig(formed)]
    nnz, how = prob._X.nnz if prob.sparse else None, arithmetic_of(prob, name, mod)
    for p in r["points"] if how else []:                              # the arithmetic of Section 5, complete
        p.append(p[7] if how == "counted" else harness.sig(mod.work(prob.n, prob.d, prob.K, p[0] + p[3], nnz)))
    if how == "formula":
        r["memory_floats"] = int(mod.memory(prob.n, prob.d, prob.K, nnz) / 8)
    if how:
        r["arithmetic"] = how                                         # moved to the line by run_cell
    if r["_rec"].held:
        r["held"] = r["_rec"].held
    if hasattr(r["_rec"], "accuracy"):
        r["train_accuracy"] = harness.sig(r["_rec"].accuracy, 6)
    return r


def arithmetic_of(prob, name, mod):
    """Where all the multiplications of the run that has just ended come from: "counted" by the compiled code of a registered method, in prob.mults; "formula" (its functions work and memory) if it
    does not count; None: only those of the primitives are known (every other method, and ct_adam12 on wide sparse data)."""
    if name not in (*REGISTERED, *VARIANT) or getattr(mod, "in_numpy", lambda p: False)(prob):
        return None
    return "counted" if prob.mults > 0 else "formula"


def patch(grid="fine"):
    core.checkpoint_grid, core.Recorder, harness.execute = GRIDS[grid], Recorder, execute


# ------------------------------------------------------------------ methods
def method_name(mod):
    """The name under which load_method was asked for the module (the stand-ins of the tests have others in their SPEC)."""
    return getattr(mod, "ASKED", mod.SPEC.get("name"))


def _in_method_dir(path, dirs):
    return path and Path(path).resolve().parent in dirs


def load_method(name, extra=()):
    """Module of a method and the hashes of the files it uses. The registered methods: METHOD_FILES, in this folder, which name their other files themselves, in SOURCES. The others, folders in
    order: adam/bench/methods, --methods-dir. The helper modules of an earlier method are forgotten first: two folders may hold different files of the same name; the programs of this
    folder are never forgotten, and those of METHOD_FILES are loaded once (they have nothing to tune, hence nothing that a cell changes)."""
    if (name, METHOD_FILES.get(name)) in LOADED:
        return LOADED[name, METHOD_FILES[name]]
    dirs = [Path(d).expanduser().resolve() for d in (METHOD_DIRS[0], *extra, *METHOD_DIRS[1:])]
    f = METHOD_FILES.get(name) or next((d / f"{name}.py" for d in dirs if (d / f"{name}.py").exists()), None)
    if f is None or not f.exists():
        raise FileNotFoundError(f"no method {name} in the folders of methods" + (f" ({f.name} is not in this folder)" if f else ""))
    for k in [k for k, m in sys.modules.items() if _in_method_dir(getattr(m, "__file__", None), dirs)]:
        del sys.modules[k]
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() not in dirs]
    sys.path.append(str(dirs[0]))                                     # last: bp_tron.py imports newton_cg.py of the harness
    spec = importlib.util.spec_from_file_location(f"bench_method_{name}", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    assert mod.__dict__.get("core", core) is core, f"{name} uses another copy of core.py"
    assert len(mod.SPEC.get("hypers", {})) <= 2, "at most two tuned hyperparameters (protocol, Section 5)"
    files = {f} | {Path(m.__file__).resolve() for m in list(sys.modules.values()) if _in_method_dir(getattr(m, "__file__", None), dirs)} | {(f.parent / s).resolve() for s in getattr(mod, "SOURCES", ())}
    mod.SHA = {g.name: hashlib.sha256(g.read_bytes()).hexdigest()[:16] for g in sorted(files)}
    mod.run, mod.ASKED = guarded(mod.run), name
    if name in VARIANT:                                               # a module of its own, with a fixed configuration
        mod.SPEC = dict(mod.SPEC, default=lambda prob: dict(VARIANT[name][1]), role="published" if name == "laplace" else mod.SPEC.get("role"))
    if name in METHOD_FILES:
        LOADED[name, f] = mod
    return mod


def build(mod):
    """Compiles the code of a method of this folder in the present process, before a pool starts: its processes inherit it (gcc takes more than ten seconds for grit)."""
    if getattr(mod, "ASKED", None) in METHOD_FILES and callable(getattr(mod, "lib", None)):
        mod.lib()


# ------------------------------------------------------------------ results
def key_of(r):
    """(problem, ridge, method, track, seeds or None)"""
    return r["problem"], r["lam_name"], r["method"], r["track"], tuple(r["seeds"]) if r.get("seeds") else None


def read_lines(suite):
    """Last line of each key in the files of a suite (a truncated last line is ignored). Lines of adam_star.py (one per choice) are left out."""
    out = {}
    for r in every_line(suite):
        if r.get("choice") or "track" not in r:
            continue
        k = key_of(r)
        if "error" not in r or k not in out:                          # an error never hides a result
            out[k] = r
    return out


def every_line(suite):
    """All the lines of a suite, those of adam_star.py included, in the order of the files."""
    out = []
    for f in sorted((RES / suite).glob("*.jsonl*")):
        for t in (gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()).splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(t))
    return out


def append(f, lines):
    f.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in lines)
    if f.exists() and f.stat().st_size:
        with open(f, "rb") as h:
            h.seek(-1, 2)
            text = text if h.read(1) == b"\n" else "\n" + text        # after a job killed in the middle of a line
    with open(f, "a") as h:
        h.write(text)
        h.flush()
        os.fsync(h.fileno())


# ------------------------------------------------------------------ one cell
def default_only(prob, mod, workers, seeds=None):
    if mod.SPEC.get("default") is None:
        return {}
    build(mod)
    harness.G.update(prob=prob, mod=mod, stall=True, override={})
    with mp.Pool(workers) as pool:
        runs = harness.run_tasks(pool, [(None, s, "report") for s in seeds or harness.SEEDS])
    ts = harness.allowed_targets(prob, mod.SPEC)
    return {"default": {"cfg": runs[0]["cfg"], "runs": runs, "summary": harness.summarize(runs, ts, budget_of(prob))}}


def full_cell(prob, mod, method, workers, with_default):
    """cmd_tune of the harness; its result file goes to a temporary folder and is read back."""
    with tempfile.TemporaryDirectory(prefix="suite_") as tmp:
        harness.setup_problem = lambda args, need_ref=True: prob
        harness.load_method = lambda name: mod
        harness.out_dir = lambda p: Path(tmp)
        if not with_default:
            mod.SPEC = {k: v for k, v in mod.SPEC.items() if k != "default"}
        harness.cmd_tune(argparse.Namespace(dataset=prob.name, method=method, lam=prob.lam_name, track=prob.track, b=prob.b,
                                            workers=workers, override=None, no_stall=False))
        return json.loads(next(Path(tmp).glob("*.json")).read_text())


def run_cell(prob, method, tracks, grid, extra, workers, reason=None, seeds=None):
    """The lines of one cell."""
    t0 = time.time()
    head = {"suite": prob.suite, "problem": prob.name, "lam_name": prob.lam_name, "lam": prob.lam, "method": method}
    if seeds:
        head["seeds"] = list(seeds)
    try:
        mod = load_method(method, extra)
        spec = mod.SPEC
        if spec.get("needs_dense") and prob.sparse:
            return [dict(head, track=t, error="not applicable: needs dense data") for t in tracks]
        if method in VARIANT and sizes.grit_engine(prob.n, prob.d, prob.K, prob._X.nnz if prob.sparse else None) == VARIANT[method][1]["engine"]:
            return [dict(head, track=t, error=f"not applicable: {VARIANT[method][0]} runs this form itself on these sizes") for t in tracks]
        if method == "laplace" and (why := sizes.laplace_refused(prob.d, prob.K)):
            return [dict(head, track=t, error=why) for t in tracks]
        need = harness.selection_target(spec) if "tuned" in tracks else max(core.TARGETS)      # a default rule has nothing to select: it runs down to the smallest reportable gap
        if need not in prob.targets:
            raise RuntimeError(f"the target {need:g} is not reportable: the reference value is not good enough")
        core.BUDGET = budget_of(prob)                                 # read by cmd_tune when it starts
        out = (full_cell(prob, mod, method, workers, "default" in tracks) if "tuned" in tracks else
               default_only(prob, mod, workers, seeds))
        head.update(family=prob.family, role=spec.get("role", "published"), n=prob.n, d=prob.d, K=prob.K, b=prob.b, sparse=prob.sparse,
                    f0=prob.f0, fref=prob.fref, cert=prob.cert, reportable_targets=list(prob.targets), abs_target=prob.abs_target,
                    budget_passes=core.BUDGET, run_seconds_limit=limit_of(prob), checkpoint_grid=grid, files=mod.SHA,
                    data_sha=prob.data_sha,
                    held_columns=["passes", "loss", "error_rate"], workers=workers, node=hostlabel.label(), cpu=hostlabel.cpu(),
                    versions=VERSIONS, date=time.strftime("%Y-%m-%d %H:%M"))
        if reason:
            head["rerun_reason"] = reason
        lines = []
        for t in tracks:
            blk = out.get(t)
            if blk is None:
                lines.append(dict(head, track=t, error="not applicable: no default rule"))
                continue
            blk["summary"] = harness.summarize(blk["runs"], harness.allowed_targets(prob, spec), core.BUDGET)
            how = {x.pop("arithmetic", None) for x in blk["runs"]}
            how = next((k for k in ("counted", "formula") if k in how), None)
            r = dict(head, track=t, cfg=blk["selected"] if t == "tuned" else blk["cfg"], point_columns=POINT_COLUMNS + ["arithmetic"] * bool(how), arithmetic=how, summary=blk["summary"], runs=blk["runs"],
                     runs_below_reference=sum(min(harness.num(p[2]) for p in x["points"]) < -1e-11 for x in blk["runs"]),
                     cut_runs=sum(x["status"] == "stopped: time limit" for x in blk["runs"]), wall_seconds=round(time.time() - t0, 1))
            if t == "tuned":
                r["hypers"] = out["hypers"]
                r["selection"] = {k: v for k, v in blk.items() if k not in ("runs", "summary", "tuning", "selected")}
                r["tuning"] = [[c["stage"], c["cfg"], c["score"], [[x["seed"], x["status"], x["passes"], x["final_gap"],
                                x["passes_to_target"]] for x in c["runs"]]] for c in blk.get("tuning", [])]
            lines.append(r)
        return lines
    except (Exception, SystemExit) as e:
        for p in mp.active_children():                                # the pool of a failed cell
            p.terminate()
        print(f"ERROR {prob.name} {method}: {type(e).__name__}: {e}", flush=True)
        return [dict(head, track=t, error=f"{type(e).__name__}: {e}"[:400]) for t in tracks]


def run_cells(cells, args, part=None):
    """cells: list of (problem, lam, method, tracks[, seeds]), in the order to run. part: name of a job (its own result file). A reference code runs REFERENCE_SEEDS."""
    patch(args.grid)
    workers = args.workers or len(os.sched_getaffinity(0))
    end = time.time() + 60 * args.minutes if args.minutes else None
    done, prob, failed, spent, planned = {}, None, 0, 0.0, 0.0
    for name, lam, method, tracks, *seeds in cells:
        seeds = tuple(seeds[0]) if seeds and seeds[0] else REFERENCE_SEEDS if method in REFERENCE.values() else None
        suite = problems.meta(name)["suite"]
        if suite not in done:
            done[suite] = {k for k, r in read_lines(suite).items() if "error" not in r or r["error"].startswith("not applicable")
                           or not args.retry}
        todo = [t for t in tracks if (name, lam, method, t, seeds) not in done[suite]]
        if not todo:
            print(f"{name} {lam} {method}: already there", flush=True)
            continue
        base = wall(name, lam, method, todo, seeds, workers)
        guess = base * max(1.0, spent / planned if planned > 60 else 1.0)          # a slow machine takes up to four times the estimate
        if end and time.time() + guess > end:
            print(f"{name} {lam} {method}: not started, about {guess / 60:.0f} minutes needed and the job is near its end", flush=True)
            failed += 1
            continue
        print(f"==== {name} {lam} {method} {','.join(todo)} (estimate {guess:.0f} s)", flush=True)
        t0 = time.time()
        try:
            if prob is None or (prob.name, prob.lam_name) != (name, lam):
                prob = problems.load(name, lam)
            lines = run_cell(prob, method, todo, args.grid, args.methods_dir, processes(name, lam, method, seeds, workers), args.retry, seeds)
        except Exception as e:                                        # no data, no reference value, lock
            print(f"ERROR {name}: {type(e).__name__}: {e}", flush=True)
            lines, prob = [{"suite": suite, "problem": name, "lam_name": lam, "method": method, "track": t,
                            "error": f"{type(e).__name__}: {e}"[:400], **({"seeds": list(seeds)} if seeds else {})} for t in todo], None
        spent, planned = spent + time.time() - t0, planned + base
        append(RES / suite / (f"{method}.jsonl" if part is None else f"_job-{part}.jsonl"), lines)
        failed += any("error" in r and not r["error"].startswith("not applicable") for r in lines)
        for r in lines:
            if "summary" in r:
                print(f"  {r['track']:7s} {r['cfg']}: " + "; ".join(f"{t}: {v['passes_median']} [{v['reached']}/{v['seeds']}]"
                                                                   for t, v in r["summary"].items()), flush=True)
        print(f"  {time.time() - t0:.1f} s", flush=True)
    return failed


# ------------------------------------------------------------------ cost
_COST = {}


def features(n, d, K, b, row):
    """Per pass: 1, updates, multiplications of the gradients, writes of dense iterates, dense matrices of order D <= 1024."""
    u, D = n / b, (K - 1) * d
    return np.array([1.0, u, n * row * K * 1e-9, u * K * d * 1e-6, (u * min(D, 1024) ** 2 * 1e-9 if row == d else 0.0)])


def coefficients(method):
    """Core seconds of a stored cell = features . c, c >= 0, fitted in relative error on the stored cells of the study (ridge 1/n)."""
    if method not in _COST:
        from scipy.optimize import nnls
        rows = []
        for base in (ROOT / "adam" / "results" / "bench", STUDY / "results" / "bench"):
            for f in (base / "scaled" / "main").glob(f"*/{method}.json"):
                try:
                    j = json.loads(f.read_text())
                    row = {"rcv1": 74, "realsim": 51, "news20": 80}.get(j["dataset"], j["d"])
                    cores = float(j["note"].split("pool of ")[1].split()[0]) * j["wall_seconds"]
                    if cores >= 4:                                    # shorter: the method gave up at once (memory, number of classes)
                        rows.append(features(j["n"], j["d"], j["K"], j["b"], row) / cores)
                except (KeyError, IndexError, ValueError):
                    continue
        _COST[method] = nnls(np.array(rows), np.ones(len(rows)))[0] if len(rows) >= 6 else None
    if _COST[method] is None and method != "saga":                    # never run in the study: three times SAGA
        c = coefficients("saga")
        return None if c is None else 3 * c
    return _COST[method]


def public_sizes(name):
    """(n, d, K, b, nonzero numbers or None) from public metadata; None when the source does not give the sizes."""
    m = problems.meta(name)
    e = m["expected"]
    if not e.get("n"):
        return None
    sparse = e["d"] > 5000 and not m["suite"].startswith("cc18")
    return e["n"], e["d"], e["K"], m["b"], e["n"] * (e.get("nnz_row") or 150) if sparse else None


SMALL_RIDGES = ("ill", "l01")


def estimate(name, lam, method, tracks=TRACKS, seeds=None):
    """Core seconds of a cell, SAFETY included; 1,200 when nothing is known. Registered methods, to the gap 1e-9: reads of a run at the ridge 1/n and at a smaller one, 25 and 60 for grit,
    12 and 25 for ct_adam12 (laplace: as grit), and the objective at 70 and 100 checkpoints, which costs more than the run on small problems. Their reference programs: the same reads, in numpy."""
    z = public_sizes(name)
    if z is None:
        return 1200.0
    n, d, K, b, nnz = z
    small = lam in SMALL_RIDGES
    if method in OWN:
        reads = (60 if small else 25) if method.startswith(("grit", "laplace")) else (25 if small else 12)
        look = 2 * (n * d if nnz is None else 4 * nnz) * K / 1e10 + 2e-8 * n * K
        one = SAFETY * (reads * sizes.pass_seconds(n, d, K, b, nnz, method) + (100 if small else 70) * look) + 0.2
        return max(4.0, len(seeds or harness.SEEDS) * min(sizes.run_limit(n, d, K, b, nnz) + 60, one))
    c = coefficients(method)
    if c is None:
        return 1200.0
    s = SAFETY * float(features(n, d, K, b, d if nnz is None else nnz / n) @ c)
    s = min(s, 88 * RUN_SECONDS) * BUDGETS.get(problems.meta(name)["suite"], 100) / 100
    return max(8.0, s * (("tuned" in tracks) * 0.8 + ("default" in tracks) * 0.2))


def processes(name, lam, method, seeds, workers):
    """How many processes share the runs of a cell of a registered method or of its reference program: one where the matrices of ct_adam12 exceed 2 GB, one when all the seeds take less than a
    minute; never more than there are seeds."""
    z = public_sizes(name)
    if z is None or method not in OWN:
        return workers
    if method.startswith("ct_adam12") and sizes.alone(z[1], z[2], z[4] is not None):
        return 1
    return 1 if estimate(name, lam, method, ("default",), seeds) < 60 else min(workers, len(seeds or harness.SEEDS))


def wall(name, lam, method, tracks, seeds, workers):
    """Seconds on `workers` cores."""
    return estimate(name, lam, method, tracks, seeds) / processes(name, lam, method, seeds, workers)


# ------------------------------------------------------------------ other commands
def cmd_run(args):
    args.methods_dir = args.methods_dir or []
    names = args.names.split(",") if args.names else problems.names(args.suite, args.status)
    if not names or not args.methods:
        sys.exit("run: --suite or --names, and --methods")
    cells = [(n, args.lam, m, ("default",) if m in OWN else args.tracks.split(",")) for n in names for m in args.methods.split(",")
             if args.lam in problems.meta(n)["lams"]]
    k = None
    if args.part:                                                     # problems dealt out by decreasing cost: k, k + m, ...
        k, m = map(int, args.part.split("/"))
        assert 1 <= k <= m
        cost = {n: sum(estimate(*c) for c in cells if c[0] == n) for n in names}
        order = sorted(names, key=lambda n: (-cost[n], n))
        cells = [c for c in cells if order.index(c[0]) % m == k - 1]
    return run_cells(cells, args, part=k and f"part{k}of{m}-{args.lam}")


# ------------------------------------------------------------------ suite G without a ridge: accuracy, as its source judges
ACC_STEPS = tuple(2.0 ** k for k in range(-14, 3))                    # optsuites.py: "powers of two"; three more beyond an edge, at most twice
ACC_SEEDS = tuple(range(10))


def _accuracy_run(job):
    import optsuites
    schedule, lr, seed = job
    p = harness.G["prob"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        W = optsuites.train_adam(p, lr, seed, schedule=schedule, beta2=0.95 if schedule == "linear" else 0.999)
        ok = np.isfinite(W).all()
        return [schedule, lr, seed, round(optsuites.accuracy(p, W), 6) if ok else None]


def accuracy_cell(name, schedule, workers):
    """Adam as D-Adaptation ("cuts") or Schedule-Free ("linear") tune it: final training accuracy, mean of ten seeds, the best step chosen on the same seeds."""
    t0, p = time.time(), problems.load(name, "none", need_ref=False)
    harness.G["prob"] = p
    runs, steps = [], list(ACC_STEPS)
    mean = lambda lr: float(np.mean([-1.0 if r[3] is None else r[3] for r in runs if r[1] == lr]))  # noqa: E731
    with mp.Pool(workers) as pool:
        for turn in range(3):
            runs += pool.map(_accuracy_run, [(schedule, lr, s) for lr in steps for s in ACC_SEEDS], chunksize=1)
            tried = sorted({r[1] for r in runs})
            best = max(tried, key=mean)
            if best not in (tried[0], tried[-1]) or turn == 2:
                break
            steps = [best * 2.0 ** (k if best == tried[-1] else -k) for k in (1, 2, 3)]
    return {"suite": p.suite, "problem": name, "lam_name": "none", "lam": 0.0, "method": "adam_accuracy", "track": schedule, "n": p.n, "d": p.d, "K": p.K, "b": 16,
            "cfg": {"lr": best}, "at_edge": best in (tried[0], tried[-1]), "accuracy": round(mean(best), 6), "accuracy_runs": [r[1:] for r in runs],
            "data_sha": p.data_sha, "node": hostlabel.label(), "cpu": hostlabel.cpu(), "wall_seconds": round(time.time() - t0, 1),
            "date": time.strftime("%Y-%m-%d %H:%M")}


def run_accuracy(names, schedules, workers=None, part=None):
    bad, have = 0, read_lines("dad")
    for name in names:
        for s in schedules:
            if (name, "none", "adam_accuracy", s, None) in have:
                print(f"{name} {s}: already there", flush=True)
                continue
            try:
                r = accuracy_cell(name, s, workers or len(os.sched_getaffinity(0)))
            except Exception as e:                                    # lock, no data
                print(f"ERROR {name} {s}: {type(e).__name__}: {e}", flush=True)
                bad += 1
                continue
            append(RES / "dad" / ("adam_accuracy.jsonl" if part is None else f"_job-{part}.jsonl"), [r])
            print(f"{name} {s}: accuracy {r['accuracy']:.4f} at step {r['cfg']['lr']:g}{' (edge)' if r['at_edge'] else ''}, {r['wall_seconds']} s", flush=True)
    return bad


def cmd_merge(args):
    """The lines of the jobs, once each, in one file per method; with --gzip the file is <method>.jsonl.gz (about a fifth of the size)."""
    d = RES / args.suite
    parts = sorted(f for f in d.glob("*.jsonl") if f.name.startswith("_job-") or args.gzip)
    if any(time.time() - f.stat().st_mtime < 1800 for f in parts) and not args.force:
        sys.exit("merge: a file was written less than half an hour ago; when no job is running, use --force")
    new = {}
    for f in parts:
        for s in f.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):           # a line cut by the end of a job
                new.setdefault(json.loads(s)["method"], {})[s] = None
    for method, lines in new.items():
        whole = d / (method + (".jsonl.gz" if args.gzip else ".jsonl"))
        old = "" if not whole.exists() else gzip.decompress(whole.read_bytes()).decode() if args.gzip else whole.read_text()
        text = "".join(s + "\n" for s in dict.fromkeys([*old.splitlines(), *lines])).encode()
        tmp = whole.with_name(f".{whole.name}.{os.getpid()}")
        tmp.write_bytes(gzip.compress(text) if args.gzip else text)
        os.replace(tmp, whole)
    for f in parts:
        if f.name.startswith("_job-") or args.gzip:
            f.unlink()
    print(f"{len(parts)} files merged into {len(new)}")
    return 0


def cmd_compare(args):
    """Against the cells of the study: same selected configuration, same passes to each target (the runs of the harness see fewer
    checkpoints: with the fine grid the passes here may be smaller by at most one step of its grid)."""
    bad = 0
    for name in args.names:
        got = read_lines(problems.meta(name)["suite"])
        for m in args.methods.split(","):
            f = next((b / "results" / "bench" / "scaled" / args.lam / name[4:] / f"{m}.json" for b in (ROOT / "adam", STUDY)
                      if (b / "results" / "bench" / "scaled" / args.lam / name[4:] / f"{m}.json").exists()), None)
            for t in TRACKS:
                r = got.get((name, args.lam, m, t, None))
                if f is None or r is None or "error" in r:
                    print(f"{name} {m} {t}: " + ("no stored cell" if f is None else "no line" if r is None else r["error"]))
                    bad += 1
                    continue
                old = json.loads(f.read_text())[t]
                a, b = r["cfg"], old["selected"] if t == "tuned" else old["cfg"]
                same = a.keys() == b.keys() and all(a[k] == b[k] or np.isclose(a[k], b[k], rtol=1e-12, atol=0) for k in a)
                print(f"{name} {m} {t} ({r['checkpoint_grid']} grid): configuration " + ("equal" if same else f"DIFFERENT {a} / {b}") + "; "
                      + "; ".join(f"{k}: {v['passes_median']} [{v['reached']}] / {old['summary'][k]['passes_median']} "
                                  f"[{old['summary'][k]['reached']}]" for k, v in r["summary"].items() if k in old["summary"]))
                bad += not same
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    r, x, g, c = (sub.add_parser(k) for k in ("run", "accuracy", "merge", "compare"))
    r.add_argument("--methods", help="names separated by commas")
    r.add_argument("--names", help="problems, separated by commas")
    r.add_argument("--status", choices=("opened", "fresh"))
    r.add_argument("--methods-dir", action="append")
    r.add_argument("--suite")
    r.add_argument("--lam", default="main")
    r.add_argument("--part", help="k/m, k from 1 to m")
    r.add_argument("--tracks", default=",".join(TRACKS))
    r.add_argument("--grid", choices=tuple(GRIDS), default="fine")
    r.add_argument("--workers", type=int)
    r.add_argument("--minutes", type=float, help="do not start a cell that is expected to end later")
    r.add_argument("--retry", metavar="REASON", help="run the cells that ended with an error again; the reason is written in the lines")
    x.add_argument("names", nargs="+")
    x.add_argument("--schedules", default="cuts,linear")
    x.add_argument("--workers", type=int)
    g.add_argument("--suite", required=True)
    g.add_argument("--force", action="store_true")
    g.add_argument("--gzip", action="store_true")
    c.add_argument("names", nargs="+")
    c.add_argument("--methods", required=True)
    c.add_argument("--lam", default="main")
    a = ap.parse_args()
    bad = {"run": cmd_run, "accuracy": lambda a: run_accuracy(a.names, a.schedules.split(","), a.workers), "merge": cmd_merge, "compare": cmd_compare}[a.what](a)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
