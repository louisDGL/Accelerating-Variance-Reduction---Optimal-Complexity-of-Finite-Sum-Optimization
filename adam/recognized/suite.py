#!/usr/bin/env python3
"""Runs methods on the problems of adam/recognized/problems.py with the tuning procedure of the harness.

  python3 adam/recognized/suite.py run --suite S --methods m1,m2 [--lam main] [--part k/m] [--names a,b] [--tracks tuned,default]
                                       [--methods-dir DIR ...] [--retry REASON]
  python3 adam/recognized/suite.py run --plan FILE --job K          the cells of one job of a plan
  python3 adam/recognized/suite.py plan [--suites ..] [--lams ..] [--ours M] [--methods ..] [--status opened|fresh] [--out FILE]
        prints the cells with an estimate of their cost, writes FILE and the commands that submit the jobs (nothing is submitted)
  python3 adam/recognized/suite.py merge --suite S [--gzip]         one file per method instead of one per part (no job running)
  python3 adam/recognized/suite.py compare NAMES --methods m1,m2    result lines against the stored cells of the study (problems lib_*)

A cell is (problem, ridge, method); its result is one JSON line per track in adam/results/recognized/<suite>/<method>[__partK].jsonl:
"tuned" (selected configuration, tuning runs in short form, ten reporting runs) and "default" (the default rule, ten runs). A cell that
is already in the files of the suite is skipped; an error is written as a line with the field "error" and does not stop the others
(--retry runs such cells again; readers must take the last line of a key).

What comes from where:
  * procedure: `cmd_tune` of adam/bench/run.py, called as it is: grids of 24 configurations, one extension, seeds 0 and 1, stall rule,
    selection at 1e-6 (at the smallest target of a method restricted by SPEC["targets"]), then seeds 10 to 19 for the selected
    configuration and for the default rule, stop at the smallest reportable target, 100 passes over the rows (BENCH_PROTOCOL.md, Section 5
    and A1.5). Only the loading of the problem and of the method and the place of the result file are replaced, in this process;
  * checkpoints: 0.05, 0.1, 0.15, 0.2 pass, every quarter of a pass up to 8 passes, every half pass up to 20, then every pass (design,
    draft 2, Section 5). `--grid bench` gives the grid of the harness (checks only);
  * budget: 100 passes over the rows, 200 for PROMISE (design, Section 3, B). Matrix passes and other reads do not end a run: the reader of
    the files applies the limit of its unit;
  * other reads (design, Section 5: "every other full read, one each"), counted by CountingProblem: the column statistics and row norms
    (`feature_stats`) are one read; a back-projection of all the rows is one read (a recomputed mean) unless a gradient or a
    Hessian-vector product of all the rows was charged since the previous one, outside the primitives for batches; `gram_matvec` and `project`, which the harness charges less than one gradient per row, are completed to
    one read of the rows they use, unless the previous primitive used the same rows;
  * F at every recorded point, in full precision, so that gaps can be recomputed if a lower value is ever found (design, Section 5);
  * multiplications of the data primitives (products with rows, back-projections, matrices of products of columns): a LOWER BOUND of the
    arithmetic of Section 5, since the work of a method on its own arrays, or on prob._X read directly, is not seen from here;
  * limit on the time of one run (RUN_SECONDS, loop seconds): the run stops and keeps its points, status "stopped: time limit". A run
    whose method does not come back to the recorder is interrupted after HARD_SECONDS;
  * held-out rows: loss and error rate at the checkpoints of the reporting runs of HELD_SEEDS (design, Section 7), outside the clock.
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
import shlex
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

ROOT, HERE = problems.ROOT, problems.HERE
RES = Path(os.environ["ADAM_REC_OUT"]) if os.environ.get("ADAM_REC_OUT") else ROOT / "adam" / "results" / "recognized"
STUDY = Path.home() / "adam-study-v2" / "evaluator" / "adam"          # stored cells and method files of the second round
METHOD_DIRS = [ROOT / "adam" / "bench" / "methods", ROOT / "adam" / "dev2" / "base_published", STUDY / "bench" / "methods"]
RUN_SECONDS, HARD_SECONDS = 300.0, 900.0
HELD_SEEDS = (10, 11, 12)
TRACKS = ("tuned", "default")
SAME_AS_MAIN = {"promise": {"r2"}, "senteval": {"r5"}}               # second names of the main ridge
BUDGETS = {"promise": 200}                                            # passes, by suite; core.BUDGET (100) for the others
POINT_COLUMNS = ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates", "other_reads", "objective",
                 "primitive_multiplications"]

VERSIONS = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__}

# the plan
OURS = "ct_adam10"                                                    # replaced by the frozen method
# design, draft 2, Section 8, item 4, in its order; where the study has several files of one method, the choice is made here
PUBLISHED = ("lbfgs", "newton_exact", "newton_cg_sub", "bp_ssn_unit", "bp_tron", "saga", "sag_ls", "lkatyusha", "bp_dcd_me", "bp_nim",
             "sketchysaga_nys", "sketchysaga_ssn", "zp_soap", "zp_shampoo", "zp_sophia", "zp_adahessian", "sf_sfadam", "sf_prodigy",
             "zm_adan2", "zv_mars")
JOB_CORES, JOB_MINUTES, JOB_FILL, SAFETY = 8, 110, 60, 1.5            # a job is filled to JOB_FILL estimated minutes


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
        self.grads, self.other, self.mults, self._in_batches, self._used = 0, 0.0, 0.0, 0.0, 0.0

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
        self.extra = [[self.prob.other, self.prob.mults]]             # parallel to self.points and self.values

    def after_update(self, W):
        super().after_update(W)
        if not self.stop and self.elapsed + time.perf_counter() - self._t0 > RUN_SECONDS:
            self.cut = self.stop = True

    def _record(self, W):
        X = self.prob.X_test
        if getattr(self.prob, "_held_now", False) and X is not None and np.isfinite(W).all():
            y = self.prob.y_test
            Z = np.asarray(X @ W.T)
            m = Z.max(axis=1)
            loss = (np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m - Z[np.arange(len(y)), y]).mean()
            self.held.append([round(self.passes(), 5), harness.sig(loss, 5), harness.sig((Z.argmax(axis=1) != y).mean(), 5)])
        self.extra.append([self.prob.other, self.prob.mults])
        return super()._record(W)

    def finish(self):
        super().finish()
        if self.cut and self.status == "complete":
            self.status = "stopped: time limit"
        return self


def _alarm(*_):
    raise HardLimit


def guarded(fn):
    """run(...) of a method, interrupted after HARD_SECONDS."""
    def run(prob, cfg, seed, rec):
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, HARD_SECONDS)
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


def execute(prob, mod, cfg, seed, budget=None, **k):
    prob.__class__ = CountingProblem
    prob.reset()
    prob._held_now = seed in HELD_SEEDS
    r = _execute(prob, mod, cfg, seed, budget=budget or budget_of(prob), **k)
    for p, F, (other, mults) in zip(r["points"], r["_rec"].values, r["_rec"].extra):
        p += [harness.sig(other), float(F) if np.isfinite(F) else str(F), harness.sig(mults)]
    if r["_rec"].held:
        r["held"] = r["_rec"].held
    return r


def patch(grid="fine"):
    core.checkpoint_grid, core.Recorder, harness.execute = GRIDS[grid], Recorder, execute


# ------------------------------------------------------------------ methods
def _in_method_dir(path, dirs):
    return path and Path(path).resolve().parent in dirs


def load_method(name, extra=()):
    """Module of a method and the hashes of the files it uses. Folders in order: adam/bench/methods, --methods-dir, the others of
    METHOD_DIRS. The helper modules of an earlier method are forgotten first: two folders may hold different files of the same name."""
    dirs = [Path(d).expanduser().resolve() for d in (METHOD_DIRS[0], *extra, *METHOD_DIRS[1:])]
    f = next((d / f"{name}.py" for d in dirs if (d / f"{name}.py").exists()), None)
    if f is None:
        raise FileNotFoundError(f"no method {name} in the folders of methods")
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
    files = {f} | {Path(m.__file__).resolve() for m in list(sys.modules.values()) if _in_method_dir(getattr(m, "__file__", None), dirs)}
    mod.SHA = {g.name: hashlib.sha256(g.read_bytes()).hexdigest()[:16] for g in sorted(files)}
    mod.run = guarded(mod.run)
    return mod


# ------------------------------------------------------------------ results
def read_lines(suite):
    """Last line of each key (problem, lam, method, track) in the files of a suite (a truncated last line is ignored)."""
    out = {}
    for f in sorted((RES / suite).glob("*.jsonl*")):
        for s in (gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()).splitlines():
            try:
                r = json.loads(s)
            except json.JSONDecodeError:
                continue
            k = (r["problem"], r["lam_name"], r["method"], r["track"])
            if "error" not in r or k not in out:                      # an error never hides a result
                out[k] = r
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
def default_only(prob, mod, workers):
    if mod.SPEC.get("default") is None:
        return {}
    harness.G.update(prob=prob, mod=mod, stall=True, override={})
    with mp.Pool(workers) as pool:
        runs = harness.run_tasks(pool, [(None, s, "report") for s in harness.SEEDS])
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


def run_cell(prob, method, tracks, grid, extra, workers, reason=None):
    """The lines of one cell."""
    t0 = time.time()
    head = {"suite": prob.suite, "problem": prob.name, "lam_name": prob.lam_name, "lam": prob.lam, "method": method}
    try:
        mod = load_method(method, extra)
        spec = mod.SPEC
        if spec.get("needs_dense") and prob.sparse:
            return [dict(head, track=t, error="not applicable: needs dense data") for t in tracks]
        need = harness.selection_target(spec)
        if need not in prob.targets:
            raise RuntimeError(f"the target {need:g} is not reportable: the reference value is not good enough")
        core.BUDGET = budget_of(prob)                                 # read by cmd_tune when it starts
        out = (full_cell(prob, mod, method, workers, "default" in tracks) if "tuned" in tracks else
               default_only(prob, mod, workers))
        head.update(family=prob.family, role=spec.get("role", "published"), n=prob.n, d=prob.d, K=prob.K, b=prob.b, sparse=prob.sparse,
                    f0=prob.f0, fref=prob.fref, cert=prob.cert, reportable_targets=list(prob.targets), abs_target=prob.abs_target,
                    budget_passes=core.BUDGET, run_seconds_limit=RUN_SECONDS, checkpoint_grid=grid, files=mod.SHA,
                    point_columns=POINT_COLUMNS, data_sha=prob.data_sha,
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
            r = dict(head, track=t, cfg=blk["selected"] if t == "tuned" else blk["cfg"], summary=blk["summary"], runs=blk["runs"],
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
    """cells: list of (problem, lam, method, tracks), in the order to run."""
    patch(args.grid)
    workers = args.workers or len(os.sched_getaffinity(0))
    end = time.time() + 60 * args.minutes if args.minutes else None
    done, prob, failed, spent, planned = {}, None, 0, 0.0, 0.0
    for name, lam, method, tracks in cells:
        suite = problems.meta(name)["suite"]
        if suite not in done:
            done[suite] = {k for k, r in read_lines(suite).items() if "error" not in r or r["error"].startswith("not applicable")
                           or not args.retry}
        todo = [t for t in tracks if (name, lam, method, t) not in done[suite]]
        if not todo:
            print(f"{name} {lam} {method}: already there", flush=True)
            continue
        base = estimate(name, lam, method, todo)[0] / workers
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
            lines = run_cell(prob, method, todo, args.grid, args.methods_dir, workers, args.retry)
        except Exception as e:                                        # no data, no reference value, lock
            print(f"ERROR {name}: {type(e).__name__}: {e}", flush=True)
            lines, prob = [{"suite": suite, "problem": name, "lam_name": lam, "method": method, "track": t,
                            "error": f"{type(e).__name__}: {e}"[:400]} for t in todo], None
        spent, planned = spent + time.time() - t0, planned + base
        tag = "" if part is None else f"__part{part}" + ("" if lam == "main" else f"-{lam}")
        append(RES / suite / f"{method}{tag}.jsonl", lines)
        failed += any("error" in r and not r["error"].startswith("not applicable") for r in lines)
        for r in lines:
            if "summary" in r:
                print(f"  {r['track']:7s} {r['cfg']}: " + "; ".join(f"{t}: {v['passes_median']} [{v['reached']}/{v['seeds']}]"
                                                                   for t, v in r["summary"].items()), flush=True)
        print(f"  {time.time() - t0:.1f} s", flush=True)
    return failed


# ------------------------------------------------------------------ cost, plan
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


def estimate(name, lam, method, tracks=TRACKS):
    """(core seconds, sizes known?) of a cell: finer grid and overheads included through SAFETY."""
    m = problems.meta(name)
    e, c = m["expected"], coefficients(method)
    if c is None or not e.get("n"):
        return 600.0, False
    row = e.get("nnz_row") or (e["d"] if e["d"] <= 5000 or m["suite"].startswith("cc18") else 150)
    s = SAFETY * float(features(e["n"], e["d"], e["K"], m["b"], row) @ c)
    s = min(s, 88 * RUN_SECONDS)                                      # at most 34 configurations on two seeds, and twenty runs
    s *= BUDGETS.get(m["suite"], 100) / 100
    return max(8.0, s if "tuned" in tracks else 0.25 * s), True


def memory_gb(name):
    e = problems.meta(name)["expected"]
    nd = e["n"] * min(e["d"], 5000) * 8e-9 if e.get("n") else 1.0
    return 6 + nd * (3 + JOB_CORES)                                   # the squares of the features may be stored by every worker


def blocks(ours, pub):
    """The order of the design (draft 2, Section 10, item 4), as (label, suite, ridge, methods, statuses). Blocks 1 (reference values),
    3 (timings) and the tuned Adam of block 2 are not run by this file. The rest (block 10): second ridge and second scaling of suite A,
    then the other ridges."""
    out = [("2 A ours", "cc18", "main", ours, ("fresh",)), ("4 E", "libsvm", "main", ours + pub, ("fresh",)),
           ("5 F", "bopt", "main", ours + pub, ("fresh", "opened")), ("5 G", "dad", "main", ours + pub, ("fresh", "opened")),
           ("6 C", "imdb", "main", ours + pub, ("fresh",)), ("7 B", "promise", "main", ours + pub, ("fresh", "opened")),
           ("8 A published", "cc18", "main", pub, ("fresh",)), ("9 D", "senteval", "main", ours + pub, ("fresh",)),
           ("10 A ridge", "cc18", "ill", ours, ("fresh",)), ("10 A scaling", "cc18rms", "main", ours, ("fresh",)),
           ("10 A ridge", "cc18", "ill", pub, ("fresh",)), ("10 A scaling", "cc18rms", "main", pub, ("fresh",)),
           ("10 E ridge", "libsvm", "ill", ours + pub, ("fresh",))]
    for suite, kinds in (("bopt", ("fresh", "opened")), ("promise", ("fresh", "opened")), ("senteval", ("fresh",))):
        lams = sorted({x for n in problems.names(suite) for x in problems.meta(n)["lams"]} - {"main", "none"} - SAME_AS_MAIN.get(suite, set()))
        out += [("10 other ridges", suite, lam, ours + pub, kinds) for lam in lams]
    return out


def make_plan(args):
    """Cells in the order of the blocks; inside a block the fresh problems first, in a random order drawn with seed 0 (design, Section 10),
    all the methods of a problem together. --suites, --lams, --names and --status keep a part of the blocks."""
    pub = args.methods.split(",") if args.methods else list(PUBLISHED)
    seen, cells = set(), []
    for label, s, lam, methods, kinds in blocks([args.ours], [m for m in pub if m != args.ours]):
        if (args.suites and s not in args.suites.split(",")) or (args.lams and lam not in args.lams.split(",")):
            continue
        for kind in (args.status,) if args.status else kinds:
            chosen = sorted(n for n in problems.names(s, kind) if lam in problems.meta(n)["lams"]
                            and (not args.names or n in args.names.split(",")))
            for i in np.random.default_rng(0).permutation(len(chosen)):
                for m in methods:
                    n, tracks = chosen[i], ("default",) if m == args.ours else TRACKS
                    if m == "bp_dcd_me" and problems.meta(n)["expected"].get("K") == 2:
                        m = "bp_dcd_lr"                               # dual coordinate ascent: one published method per number of classes
                    if (n, lam, m) not in seen:
                        seen.add((n, lam, m))
                        cells.append((label, n, lam, m, tracks, estimate(n, lam, m, tracks)[0] / JOB_CORES + 3.0))
    # the jobs are filled in the order of the cells, which is also the order inside a job: the first ones hold what matters most
    jobs = []
    for c in cells:
        if not jobs or jobs[-1]["seconds"] + c[5] > 60 * JOB_FILL:
            jobs.append({"block": c[0], "seconds": 0.0, "mem_gb": 16, "cells": []})
        j = jobs[-1]
        j["cells"].append(c[1:5])
        j["seconds"] += c[5]
        j["mem_gb"] = int(min(48, max(j["mem_gb"], np.ceil(memory_gb(c[1])))))
    return cells, jobs


def cmd_plan(args):
    cells, jobs = make_plan(args)
    out = Path(args.out)
    print(f"{'block':15s} {'problem':22s} {'lam':5s} {'method':18s} {'tracks':14s} minutes on {JOB_CORES} cores (estimate, safety {SAFETY:g})")
    for k, n, lam, m, tr, s in cells:
        print(f"{k:15s} {n:22s} {lam:5s} {m:18s} {'+'.join(tr):14s} {s / 60:7.1f}")
    for k, j in enumerate(jobs, 1):
        # cells near the estimate's end are not started late: the job gets half as much again as its estimate, at most JOB_MINUTES
        j.update(job=k, minutes=int(min(JOB_MINUTES, max(10, np.ceil(1.5 * j["seconds"] / 60 + 5)))), seconds=round(j["seconds"], 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"methods_dir": args.methods_dir, "jobs": jobs}, indent=0) + "\n")
    print(f"\n{len(cells)} cells, {len(jobs)} jobs, {sum(j['seconds'] for j in jobs) / 3600:.1f} job-hours of {JOB_CORES} cores; {out}")
    try:
        shown = out.resolve().relative_to(ROOT)
    except ValueError:
        shown = out
    print("Submit from the repository root, in this order:")
    for j in jobs:
        print(f"python3 adam/tools/cluster.py submit -c {JOB_CORES} -t {j['minutes']} --mem-gb {j['mem_gb']} -n bench-rec-{j['job']} -- "
              f"python3 adam/recognized/suite.py run --plan {shlex.quote(str(shown))} --job {j['job']}")


# ------------------------------------------------------------------ other commands
def cmd_run(args):
    args.methods_dir = args.methods_dir or []
    if args.plan:
        P = json.loads(Path(args.plan).read_text())
        j = next(j for j in P["jobs"] if j["job"] == args.job)
        args.methods_dir = args.methods_dir or P["methods_dir"] or []
        args.minutes = args.minutes or j["minutes"] - 2
        return run_cells([tuple(c) for c in j["cells"]], args, part=args.job)
    names = args.names.split(",") if args.names else problems.names(args.suite, args.status)
    if not names or not args.methods:
        sys.exit("run: --suite or --names, and --methods")
    cells = [(n, args.lam, m, args.tracks.split(",")) for n in names for m in args.methods.split(",")
             if args.lam in problems.meta(n)["lams"]]
    k = None
    if args.part:                                                     # problems dealt out by decreasing cost: k, k + m, ...
        k, m = map(int, args.part.split("/"))
        assert 1 <= k <= m
        cost = {n: sum(estimate(*c)[0] for c in cells if c[0] == n) for n in names}
        order = sorted(names, key=lambda n: (-cost[n], n))
        cells = [c for c in cells if order.index(c[0]) % m == k - 1]
    return run_cells(cells, args, part=k)


def cmd_merge(args):
    """The lines of the parts, once each, in one file per method; with --gzip the file is <method>.jsonl.gz (about a fifth of the size)."""
    d = RES / args.suite
    parts = sorted(f for f in d.glob("*.jsonl") if "__part" in f.name or args.gzip)
    if any(time.time() - f.stat().st_mtime < 1800 for f in parts) and not args.force:
        sys.exit("merge: a file was written less than half an hour ago; when no job is running, use --force")
    for f in parts:
        whole = d / (f.stem.split("__part")[0] + (".jsonl.gz" if args.gzip else ".jsonl"))
        old = "" if not whole.exists() else gzip.decompress(whole.read_bytes()).decode() if args.gzip else whole.read_text()
        lines = dict.fromkeys(old.splitlines())
        for s in f.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):           # a line cut by the end of a job
                json.loads(s)
                lines[s] = None
        text = "".join(s + "\n" for s in lines).encode()
        tmp = whole.with_name(f".{whole.name}.{os.getpid()}")
        tmp.write_bytes(gzip.compress(text) if args.gzip else text)
        os.replace(tmp, whole)
        f.unlink()
    print(f"{len(parts)} files merged")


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
                r = got.get((name, args.lam, m, t))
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
    r, p, g, c = (sub.add_parser(k) for k in ("run", "plan", "merge", "compare"))
    for q in (r, p):
        q.add_argument("--methods", help="names separated by commas")
        q.add_argument("--names", help="problems, separated by commas")
        q.add_argument("--status", choices=("opened", "fresh"))
        q.add_argument("--methods-dir", action="append")
    r.add_argument("--suite")
    r.add_argument("--lam", default="main")
    r.add_argument("--part", help="k/m, k from 1 to m")
    r.add_argument("--tracks", default=",".join(TRACKS))
    r.add_argument("--grid", choices=tuple(GRIDS), default="fine")
    r.add_argument("--workers", type=int)
    r.add_argument("--minutes", type=float, help="do not start a cell that is expected to end later")
    r.add_argument("--retry", metavar="REASON", help="run the cells that ended with an error again; the reason is written in the lines")
    r.add_argument("--plan")
    r.add_argument("--job", type=int)
    p.add_argument("--suites", help="only these suites")
    p.add_argument("--lams", help="only these ridges")
    p.add_argument("--ours", default=OURS)
    p.add_argument("--out", default=str(RES / "plan.json"))
    g.add_argument("--suite", required=True)
    g.add_argument("--force", action="store_true")
    g.add_argument("--gzip", action="store_true")
    c.add_argument("names", nargs="+")
    c.add_argument("--methods", required=True)
    c.add_argument("--lam", default="main")
    a = ap.parse_args()
    bad = {"run": cmd_run, "plan": cmd_plan, "merge": cmd_merge, "compare": cmd_compare}[a.what](a)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
