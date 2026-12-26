#!/usr/bin/env python3
"""The runs of the final test, block by block, in the order of the design (Section 10).

  python3 adam/recognized/blocks.py list                       the blocks: problems, jobs, core-hours
  python3 adam/recognized/blocks.py show BLOCK [--long]        the jobs of a block: time, memory, state, the command of each one
  python3 adam/recognized/blocks.py submit BLOCK [--at-most N] [--count N]     submits the jobs of ONE block that are missing and can start, up to the cap
  python3 adam/recognized/blocks.py status [BLOCK]             what is done, failed, waiting; the errors in full with a BLOCK
  python3 adam/recognized/blocks.py run BLOCK K                job K, inside the cluster
  python3 adam/recognized/blocks.py merge BLOCK                when no job of any block is left: one compressed file per method instead of one per job
  python3 adam/recognized/blocks.py tables [--out DIR]         every table and figure from the result files (export of the timings, stats.py, figures.py)
  --trial a,b,c   the same chain on these opened problems of suite A, results in adam/results/recognized_trial (a rehearsal: never a result)

HOW IT WORKS. A block is a list of units (one problem, one ridge, one method). Kinds of units: "ref" (reference value), "suite" (a method file run by suite.py: the two registered methods, their
reference codes, L-BFGS, the published methods in numpy), "pace" (seconds, alone on a machine, that the tuning of Adam needs), "adam" (all the arms of adam_star.py), "rival" (published row methods, compiled:
rivals.py), "timing" (one line of timing.py), "accuracy". Units are ordered by stage (reference values, registered methods, seconds, Adam, rivals, timings) and, inside a
stage, by a random order of the problems drawn with seed 0 (after the three largest tasks). They are packed in that order into jobs of about TARGET minutes. The packing is written once, by the first `submit`, in
<results>/plan/<block>.json, so that later changes of an estimate move nothing; `show --again` makes it again (only while no result of the block exists).

NOTHING RESUBMITS ITSELF. `submit` makes one pass over the jobs, asks for each at most once, stops at the first refusal of cluster.py and ends. Called again, it submits
what is still missing: jobs that were cut, and jobs that had to wait for others (a unit needs the reference value of its problem; Adam needs the seconds of the registered methods, Section
4.4; a timing needs the chosen configurations). Timings take a whole machine: one per call.

ADAM'S LONGER RUNS: the larger of 100 passes and LONG_TIMES (adam_star.py: 6) times the LARGER of the two registered methods' median seconds to 1e-6 (`ours_seconds`; of a method that does not arrive there, to 1e-3), at most 3,000 passes.
THE ARM adam_metric runs on suite A at the ridge 1/n only, like the rivals and the published methods, and not on the three largest tasks (sizes.UNPLANNED: Devnagari-Script, CIFAR_10 and
Fashion-MNIST, where one search takes 114, 49 and 15 core-hours; it is described only). adam_star, which decides, runs on ALL the tasks. The rivals of the main table (rivals.MAIN) are tuned at the head of block 3, the others in block 8.
THE THREE LARGEST TASKS GO FIRST in every stage of every block, the others in the random order: their tuning runs on MANY cores and is a chain of jobs of 110 minutes, one after the other (a cell runs in one job at a time
and goes on where the job before stopped: `submit` asks for the same job again), four jobs or more on Devnagari-Script, and the main table waits for it.
The published methods in numpy are compared in reads: no timing line (NUMPY_LINES).
TWO FORMS OF GRIT: on the tasks where grit.py chooses its second form by the sizes (sizes.grit_engine), one more method, grit_ramp (the first form alone, suite.VARIANT), is run and timed: described only. A rival made of the same program, laplace (Laplace propagation, 2003, one row per factor; no tuning), is run and timed in the same way where (K - 1) d <= timing.LAPLACE; elsewhere
its line gives the reason. It is switched on by its entry in suite.VARIANT.

A UNIT THAT HAS ITS RESULT IS NEVER RUN AGAIN: the state is read from the result files, by `submit`, by `status` and by the job itself. An error is written as a result
line and counts as done; `run BLOCK K --retry "reason"` (or submit ... --retry) runs again the cells that ended with an error, and records the reason.

TIMES are estimates from the public sizes n, d, K alone: suite.estimate (fitted on the cells of the study), adam_star.estimate, rivals.estimate, the functions below."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")                 # as adam_star.py and timing.py

import argparse            # noqa: E402
import contextlib          # noqa: E402
import gzip                # noqa: E402
import json                # noqa: E402
import math                # noqa: E402
import random              # noqa: E402
import shlex               # noqa: E402
import statistics          # noqa: E402
import subprocess          # noqa: E402
import sys                 # noqa: E402
import time                # noqa: E402
from pathlib import Path   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if "--trial" in sys.argv:                                             # before suite.py reads it
    os.environ["ADAM_REC_OUT"] = str(ROOT / "adam" / "results" / "recognized_trial")
sys.path.insert(0, str(ROOT / "adam" / "recognized"))
import problems            # noqa: E402
import sizes               # noqa: E402
import suite               # noqa: E402

RES = suite.RES
if "--trial" in sys.argv:                                             # a rehearsal computes its own reference values
    problems.REFDIR = RES / "ref"
TIMES = RES / "timing" / "jobs"
CORES, TARGET, LIMIT = 8, 45.0, 110                                   # cores of a job; minutes of work put in one job; longest time asked
MARGIN = 1.6                                                          # time asked / time estimated, plus 5 minutes
WIDE = 12                                                             # cores where one run may take an hour: ten reporting runs side by side
MANY = 20                                                             # cores of a unit of rivals, or of a tuning of Adam, that does not fit in one job of CORES
GROUP_MEMORY = 20.0                                                   # GB: seeds of ct_adam12 that share a job
MATRIX_MEMORY = 1.15                                                  # bytes of ct_adam12, measured / formula: 0.89 to 1.16 on generated data of the largest sizes
MATRIX = "ct_adam12"                                                  # the registered method whose matrices may fill a machine
ADAM_SLOWER = {1: 3.2}                                                # measured / adam_star.estimate, by version of adam_star.py: 3.0 to 3.7 for version 1 on five opened problems
                                                                      # (one run each, shared machines); from version 2 on, the estimate is fitted on measured cells
ARMS = ("adam_default", "adam_star", "adam_one", "adam_metric")       # of adam_star.py: default step; tuned; one configuration for all the tasks (when its file adam_one.json exists); tuned on the variables of our metric
COMPILED_TOO = ("saga", "sag_ls", "lkatyusha", "bp_dcd_me", "bp_dcd_lr")      # methods of suite.PUBLISHED that rivals.py runs compiled: not run again in numpy
NUMPY_LINES = False                                                   # timing lines of the published methods in numpy
CHECK_SECONDS = 3600.0                                                # a reference program is run where its three seeds take less (not on CIFAR_10, Devnagari-Script, isolet ...): it is a check, no figure needs it
RIVAL_MINUTES = 60.0                                                  # minutes of the rivals of one problem put in one unit
AT_MOST = 40                                                          # jobs of this program queued or running (the cap of the series in cluster.py is 48)
PRE = "bench-rec"                                                     # names of the jobs: the long series of cluster.py
TRIAL = []


# ------------------------------------------------------------------ the blocks
def fresh(s):
    """Problems of a suite: in suite A and in its second scaling only the 64 that decide; elsewhere all of them (the opened ones are printed apart as development data)."""
    if TRIAL:
        return [n for n in problems.names(s) if n.split("_")[-1] in {t.split("_")[-1] for t in TRIAL} and s in ("cc18", "cc18rms") or n in TRIAL]
    return problems.names(s, "fresh" if s in ("cc18", "cc18rms", "libsvm") else None)


def runs(s, lam="main", first=(), timing=True):
    """Reference values, the registered methods (and `first`, default rule only), Adam, timings with the standard solvers (timing = False: none)."""
    import timing as T                                                # not under its own name: it would hide the argument
    P = fresh(s)
    out = [("ref", p, lam, None) for p in P] + [u for p in P for u in [("suite", p, lam, m) for m in suite.REGISTERED] + [("suite", p, lam, m, "default") for m in (*T.variants(p), *T.refused(p), *first)]] + [(k, p, lam, None) for k in ("pace", "adam") for p in P]
    return out + ([("timing", p, lam, k) for p in P for k in (("main", "published0") if slow(p) else ("main",))] if timing else [])


def checks(s, lam="main"):
    """The reference programs of the registered methods, three seeds each (same reads as the compiled codes)."""
    return [("suite", p, lam, m, "default") for p in fresh(s) for m in suite.REFERENCE.values() if suite.wall(p, lam, m, ("default",), None, CORES) < CHECK_SECONDS]


def rival_units(p, names, lam="main"):
    """The names of rivals.py on one problem, in units of at most RIVAL_MINUTES (a name is never cut)."""
    import rivals
    out, t = [], 0.0
    for m in names:
        s = rivals.estimate(*dims(p)[:3], m) / CORES
        if not out or t + s > 60 * RIVAL_MINUTES:
            out, t = out + [[]], 0.0
        out[-1].append(m)
        t += s
    return [("rival", p, lam, ",".join(x)) for x in out]


def main_rivals(s):
    import rivals
    return [u for p in fresh(s) for u in rival_units(p, rivals.MAIN)]


def published(s):
    """The other rivals and their timing line; the published methods that have no compiled version, in numpy."""
    import rivals
    P, out = fresh(s), []
    for p in P:
        two = problems.meta(p)["expected"]["K"] == 2
        ms = [suite.TWO_CLASSES[m] if two and m in suite.TWO_CLASSES else m for m in suite.PUBLISHED if m not in COMPILED_TOO]
        out += rival_units(p, rivals.OTHERS) + [("suite", p, "main", m) for m in ms]
        k = 6 if slow(p) else len(rivals.OTHERS)                      # all in one line, except where a run may take an hour: groups, each with grit
        out += [("timing", p, "main", f"published{i // k + 1}:" + ",".join(rivals.OTHERS[i:i + k])) for i in range(0, len(rivals.OTHERS), k)]
        out += [("timing", p, "main", f"published{20 + i // 5}:" + ",".join(ms[i:i + 5])) for i in range(0, len(ms), 5)] if NUMPY_LINES else []
    return out


BLOCKS = {
    "1-refs-A": ("reference values of suite A", lambda: [u for u in runs("cc18") if u[0] == "ref"]),
    "2-main-A": ("suite A, main setting: grit (the row method), ct_adam12 (the matrix method), Adam (and the reference programs on three seeds; L-BFGS, default rule: the declared difficulty)", lambda: [
        u for u in runs("cc18", first=("lbfgs",)) if u[0] in ("suite", "pace", "adam")] + checks("cc18")),
    "3-time-A": ("the rivals of the main table; timings of block 2 with them and the standard solvers", lambda: main_rivals("cc18") + [u for u in runs("cc18") if u[0] == "timing"]),
    "4-E": ("suite E, the list of Amendment 8", lambda: runs("libsvm")),
    "5-FG": ("suite F (Benchopt, three ridges, raw and scaled) and suite G (D-Adaptation, with the ridge 1/n and without)", lambda: [
        u for lam in ("main", "l01", "l10") for u in runs("bopt", lam)] + runs("dad", timing=False) + [("accuracy", p, "none", s) for p in fresh("dad") for s in ("cuts", "linear")]),
    "6-C": ("suite C, the word counts of Adam's paper", lambda: runs("imdb")),
    "7-B": ("suite B, PROMISE at 1e-2/n", lambda: runs("promise")),
    "8-published-A": ("published methods on suite A: the other row methods, compiled, with their timings; sixteen methods in numpy", lambda: published("cc18")),
    "9-D": ("suite D, SentEval at 1e-5", lambda: runs("senteval", timing=False)),
    "10-second": ("suite A at the ridge 1e-2/n and with the second scaling; PROMISE at 1e-1/n; suite E at 1e-2/n", lambda:
                  runs("cc18", "ill", first=("lbfgs",)) + runs("cc18rms", "main", first=("lbfgs",)) + runs("promise", "r1", timing=False) + runs("libsvm", "ill", timing=False)),
}
STAGES = {"ref": 0, "suite": 1, "accuracy": 1, "pace": 1.7, "adam": 2, "rival": 2.5, "timing": 3}


def stage(u):
    """The order of the kinds in a block. The numpy methods of block 8 come last (they are long and nothing waits for them), and after them its rivals and timings on the two
    tasks where the tuning costs most: half of the core-hours of all the rivals, to be left if the time is short."""
    if u[0] != "suite":
        import rivals
        far = u[0] in ("rival", "timing") and not set(u[3].split(":")[-1].split(",")) & {*rivals.MAIN, "main", "published0"} and rivals.effort(*dims(u[1])[:3])["level"] == 2
        return STAGES[u[0]] + (2 if far else 0)
    return 1.5 if u[3] in (*suite.REFERENCE.values(), "laplace") else 1 if u[3] in (*suite.REGISTERED, *suite.VARIANT) or tuple(u[3:5]) == ("lbfgs", "default") else 4


# ------------------------------------------------------------------ sizes, time, memory
def dims(p):
    return suite.public_sizes(p) or (100000, 2000, 2, 128, 100000 * 100)


def slow(p):
    return sizes.run_limit(*dims(p)) > sizes.RUN_SECONDS


def costly(p):
    """Core-seconds of one tuned arm of Adam on the three largest tasks (sizes.UNPLANNED), else 0."""
    import adam_star
    return 0.0 if sizes.planned("adam_metric", p) else adam_star.estimate(p)


def gigabytes(p):
    n, d, K, b, nnz = dims(p)
    return (n * d * 8 if nnz is None else 24 * nnz) / 1e9


def repeats(r, look):
    """Seconds spent on an entry of a timing line whose run takes r seconds, the objective `look` seconds. For each of ten seeds: a run evaluated at about 30 checkpoints, then the run that is timed; when both take less than QUICK,
    the same again until 0.2 s have been timed (3 to 25 times); fewer seeds when they take more than LONG or HUGE (timing.py)."""
    both = 2 * r + 30 * look
    return both * (10 * (1 + min(25, max(3, 0.2 / max(r, 1e-4)))) if both < 1 else 10 if both < 20 else 3 if both < 100 else 1)


def seconds_of(u):
    """(seconds on the cores of the job, cores, GB, whole machine)"""
    kind, p, lam, what = u[:4]
    n, d, K, b, nnz = z = dims(p)
    cells, data = n * d if nnz is None else nnz, gigabytes(p)
    ours, grit = (min(sizes.run_limit(*z), 12 * sizes.pass_seconds(*z, method=m)) for m in (MATRIX, suite.OURS))       # one run of each registered method
    memory = lambda m: 0.3 + sizes.memory_bytes(m, n, d, K, nnz) / 1e9 * (MATRIX_MEMORY if m == MATRIX else 1.0)
    matrices = memory(MATRIX)
    laplace = (30 if lam in suite.SMALL_RIDGES else 12) * n * (3e-9 * ((K - 1) * d) ** 2 + 1e-7 * K)      # one run to 1e-6: ((K - 1) d)^2 numbers changed per row; twice that to 1e-9
    if kind == "ref":                                                 # one process per problem: about 4,000 gradients, then Newton steps
        t = min(3000.0, 20 + 4000 * (4 * cells * K / 1e10 + n * K * 2e-8) + 30 * min((K - 1) * d, 6000) ** 3 / 1e11)
        return t, 1, 1 + 3 * data + 24 * min((K - 1) * d, 6000) ** 2 / 1e9, False
    if kind == "suite":
        import timing
        if what in timing.refused(p):                                 # one line with the reason
            return 1.0, CORES, 1.0, False
        if what == "laplace":
            return 5 + 10 * min(sizes.run_limit(*z), 2 * laplace) / CORES, CORES, CORES * memory(suite.OURS) + 2 * data, False
        if what in suite.OWN:
            one = memory(what) * (2 if what in suite.REFERENCE.values() else 1)
            if slow(p) and what == MATRIX:
                k = len(u[4]) if len(u) > 4 else 10
                return min(sizes.SLOW_RUN_SECONDS, 2 * ours) + 300, 4 if k == 1 else k, k * one + 2 * data, False
            k = suite.processes(p, lam, what, u[4] if len(u) > 4 and isinstance(u[4], list) else None, CORES)
            return suite.wall(p, lam, what, ("default",), None, CORES) + 5, CORES, k * one + 2 * data, False
        if slow(p):
            c = suite.coefficients(what)                              # core-seconds of a whole cell without any limit: about 88 runs
            whole = math.inf if c is None else suite.SAFETY * float(suite.features(n, d, K, b, d if nnz is None else nnz / n) @ c)
            last = min(sizes.SLOW_RUN_SECONDS, 2 * whole / 88) + 60
            return last + (min(24 * 2 * 1.3 * sizes.RUN_SECONDS, 0.8 * whole) / WIDE if u[4] == "tuned" else 0), WIDE, 4 + 3 * data + WIDE * 0.5, False
        return suite.wall(p, lam, what, tuple(u[4:5]) or suite.TRACKS, None, CORES), CORES, 4 + CORES * 0.5 + 3 * data, False
    if kind == "pace":                                                # five batch sizes and more, then the registered methods, compiled, on three seeds
        return 30 + 60 * sizes.ops_adam(*z) / 1e9 + 4 * min(ours, 900) + 4 * grit, CORES, 4 + 3 * data + matrices, True
    if kind == "rival":
        import rivals
        table = 8 * n * (1 if K == 2 else K) * d / 1e9 if any("point_saga" in rivals.rows.METHODS[m]["algs"] for m in what.split(",")) and n * (1 if K == 2 else K) * d <= rivals.TABLE else 0.0
        t = sum(rivals.estimate(n, d, K, m) for m in what.split(","))
        c = CORES if t / CORES < 60 * LIMIT / MARGIN else MANY            # a unit that does not fit in one job: more cores (it goes on where it stopped if it is cut)
        return t / c + 10, c, 2 + 6 * data + min(20.0, c * table), False
    if kind == "adam":
        import adam_star
        t = ADAM_SLOWER.get(adam_star.VERSION, 1.0) * adam_star.estimate(p) * sum(m in ("adam_star", "adam_metric") for m in arms(p, lam))
        c = CORES if t / CORES < 60 * LIMIT / MARGIN else MANY            # the largest tasks: more cores, a shorter chain
        return t / c + 60, c, 4 + 3 * data, False                         # more than LIMIT minutes: a chain of jobs, one after the other
    if kind == "accuracy":
        return 200 * n * 6.25 * (2.5e-5 + d * K * 1.5e-9) / CORES + 20, CORES, 3 + 2 * data, False
    import rivals
    import timing
    top = min(timing.SLOW_LIMIT if slow(p) else sizes.RUN_SECONDS, timing.LINE_SECONDS / 12)      # the limit of a run in the line
    adam = min(5 * ours, 3000 * sizes.ops_adam(*z) / 1.5e9)           # in its longer runs
    look = 2 * (cells if nnz is None else 4 * cells) * K / 1e10 + 2e-8 * n * K
    many = lambda r: repeats(r, look)
    solvers = 5 * min(180.0, 3 + 2000 * (4 * cells * K / 1e10 + n * K * 2e-8)) + 6 * many(min(top, 100 * cells * (1 if K == 2 else K) / 2e9 + min((K - 1) * d, 1500) ** 2 * n / 4e10))
    row = lambda names: sum(3 * many(min(top, 30 * n * rivals.visit_seconds(n, d, K, rivals.rows.METHODS[m]["algs"][0], rivals.rows.METHODS[m]["metric"]))) for m in names)
    kind = what.split(":")[0]
    t = many(grit)
    if kind == "main":                                                # in numpy: the matrix method and three configurations of Adam
        t += sum(many(min(top, laplace) if m == "laplace" else grit) for m in timing.variants(p))
        t += many(min(top, ours)) + 8 * many(min(top, adam)) + (0 if slow(p) else many(min(top, 12 * sizes.pass_seconds(*z, method=timing.NUMPY_OURS))) + 3 * many(min(top, 5 * adam)))
    if kind == "published0" or (kind == "main" and not slow(p)):
        t += solvers + row(rivals.MAIN if lam == "main" and problems.meta(p)["suite"] == "cc18" else ())
    if kind[:9] == "published" and kind != "published0":
        t += row([m for m in what.split(":")[1].split(",") if m in rivals.rows.METHODS])
    return min(0.7 * t, timing.LINE_SECONDS + 900), CORES, 4 + 3 * data + (2 * matrices if kind == "main" else 4 * data), True


def split(units):
    """Where one run may take an hour: the ten seeds of ct_adam12 in groups that fit in memory (one by one when its matrices exceed 2 GB), the two tracks of a
    published method apart. grit is never cut: its ten seeds take minutes on the largest task."""
    out = []
    for u in units:
        if u[0] != "suite" or len(u) > 4 or not slow(u[1]):
            out.append(u)
        elif u[3] in (suite.OURS, *suite.VARIANT, *suite.REFERENCE.values()):
            out.append(u)
        elif u[3] == MATRIX:
            n, d, K, b, nnz = dims(u[1])
            k = 1 if sizes.alone(d, K, nnz is not None) else max(1, min(10, int(GROUP_MEMORY / (0.3 + sizes.memory_bytes(MATRIX, n, d, K, nnz) / 1e9))))
            k = 5 if 5 <= k < 10 else k
            out += [(*u, list(range(10 + i, min(20, 10 + i + k)))) for i in range(0, 10, k)] if k < 10 else [u]
        else:
            out += [(*u, t) for t in suite.TRACKS]
    return out


def make_plan(block):
    units = BLOCKS[block][1]()
    names = sorted({u[1] for u in units})
    random.Random(0).shuffle(names)                                   # Section 10: a random order drawn with seed 0
    names.sort(key=lambda p: -costly(p))                              # but the three largest tasks first: the longest chains of jobs
    units = sorted(split(units), key=lambda u: (stage(u), names.index(u[1])))
    jobs, now = [], None
    for u in units:
        s, c, gb, alone = seconds_of(u)
        kind = (stage(u), c if u[0] != "ref" else CORES, alone)
        if u[0] == "ref":                                             # one process per problem, eight at a time
            s /= CORES
        apart = u[0] == "timing" and now is not None and (slow(u[1]) or slow(now["units"][-1][1]))      # such a line may need the whole job
        if now is None or now["kind"] != kind or now["seconds"] + s > 60 * TARGET or apart:
            now = {"kind": kind, "units": [], "seconds": 0.0, "gb": 0.0, "longest": 0.0}
            jobs.append(now)
        now["units"].append(list(u))
        now["seconds"] += s
        now["longest"] = max(now["longest"], s * CORES if u[0] == "ref" else s)
        now["gb"] = max(now["gb"], gb) if u[0] != "ref" else now["gb"] + gb
    out = []
    for k, j in enumerate(jobs, 1):
        need = max(j["seconds"], j["longest"]) / 60
        longest = any(u[0] == "timing" and slow(u[1]) for u in j["units"])                # such a line may last timing.LINE_SECONDS, whatever its estimate
        hour = need > 60 and any(u[0] == "suite" and slow(u[1]) for u in j["units"])      # most of it is a limit that the runs cannot exceed
        out.append({"job": k, "units": j["units"], "cores": j["kind"][1], "alone": j["kind"][2], "expected": round(need, 1),
                    "minutes": LIMIT if longest else int(min(LIMIT, math.ceil(need * (1.15 if hour else MARGIN) + 5))), "gb": int(min(48, max(4, math.ceil(j["gb"]))))})
    return {"block": block, "what": BLOCKS[block][0], "target_minutes": TARGET, "jobs": out}


def plan(block, again=False):
    f = RES / "plan" / f"{block}.json"
    if f.exists() and not again:
        return json.loads(f.read_text())
    P = make_plan(block)
    if again and f.exists() and any(state(u, Known())[0] == "done" for j in P["jobs"] for u in j["units"] if u[0] != "ref"):
        sys.exit(f"{block} has results: its plan is not made again")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".{f.name}.{os.getpid()}")
    tmp.write_text(json.dumps(P, separators=(",", ":")) + "\n")
    os.replace(tmp, f)
    return P


# ------------------------------------------------------------------ what exists
class Known:
    """The result lines of the suites, read once."""

    def __init__(self):
        self.raw, self.keys, self.times = {}, {}, None

    def lines(self, s):
        if s not in self.raw:
            self.raw[s] = suite.every_line(s)
        return self.raw[s]

    def results(self, s):
        """{(problem, lam, method, track, seeds or None): error or None}; the lines of Adam under the track "tuned" or "default"."""
        if s not in self.keys:
            d = {}
            for r in self.lines(s):
                k = (r["problem"], r["lam_name"], r["method"], r.get("track"), tuple(r["seeds"]) if r.get("seeds") else None)
                if r.get("error") is None or k not in d:
                    d[k] = r.get("error")
            self.keys[s] = d
        return self.keys[s]

    def paces(self, s):
        """{(problem, lam): the larger of the seconds of the two registered methods, each to its smallest gap among 1e-6 and 1e-3, or None}, measured alone (units "pace")."""
        out = {}
        for f in sorted((RES / s).glob("pace*.jsonl*")) if (RES / s).exists() else []:
            for t in text_of(f).splitlines():
                with contextlib.suppress(json.JSONDecodeError):
                    r = json.loads(t)
                    if r.get("method") == "pace":
                        out[(r["problem"], r["lam_name"])] = r["ours_seconds"]
        return out

    def timed(self):
        if self.times is None:
            self.times = set()
            for f in sorted(TIMES.glob("*.jsonl*")):
                for t in text_of(f).splitlines():
                    with contextlib.suppress(json.JSONDecodeError):
                        r = json.loads(t)
                        self.times.add((r["problem"], r["lam"], r["kind"]))
        return self.times


def text_of(f):
    return gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()


def arms(p, lam):
    import timing
    return [m for m in ARMS if (m != "adam_one" or (ROOT / "adam/recognized/adam_one.json").exists()) and (m != "adam_metric" or timing.metric_arm(p, lam) and sizes.planned(m, p))]


def cells_of(u):
    """[(track, seeds)] of a unit of kind suite."""
    more = u[4] if len(u) > 4 else None
    if u[3] in suite.REFERENCE.values():                              # suite.run_cell writes their seeds in the line
        return [("default", tuple(suite.REFERENCE_SEEDS))]
    if u[3] in suite.REGISTERED:
        return [("default", tuple(more) if isinstance(more, list) else None)]
    return [(t, None) for t in ([more] if more else suite.TRACKS)]


def state(u, known):
    """("done" or "missing", error or None)"""
    kind, p, lam, what = u[:4]
    if kind == "ref":
        return ("done" if problems.ref_file(p, lam).exists() else "missing"), None
    if kind == "timing":
        return ("done" if (p, lam, what.split(":")[0]) in known.timed() else "missing"), None
    have = known.results(problems.meta(p)["suite"])
    if kind == "pace":
        return ("done" if (p, lam) in known.paces(problems.meta(p)["suite"]) else "missing"), None
    keys = [(p, lam, m, "tuned", None) for m in (arms(p, lam) if kind == "adam" else what.split(","))] if kind in ("adam", "rival") else \
        [(p, lam, "adam_accuracy", what, None)] if kind == "accuracy" else [(p, lam, what, t, s) for t, s in cells_of(u)]
    if not all(k in have for k in keys):
        return "missing", None
    return "done", next((have[k] for k in keys if have[k]), None)


def waits_for(u, known):
    """What a unit still needs, in words; empty when it can start."""
    kind, p, lam, what = u[:4]
    if kind in ("ref", "accuracy"):
        return ""
    if not problems.ref_file(p, lam).exists():
        return "reference value"
    import timing
    missing = lambda units: any(state(v, known)[0] != "done" for v in split(units))
    ours, name = [("suite", p, lam, m) for m in suite.REGISTERED], (what or "").split(":")[0]
    if kind in ("pace", "adam") and missing(ours):
        return "the registered methods"
    if kind == "adam" and missing([("pace", p, lam, None)]):
        return "seconds per pass"
    if kind == "timing":
        need = ours + [("adam", p, lam, None)] if name == "main" else []
        if name == "published0" or (name == "main" and not slow(p)):
            import rivals
            need += [("rival", p, lam, ",".join(rivals.MAIN))] if timing.metric_arm(p, lam) else []
        for m in what.split(":")[1].split(",") if ":" in what else ():
            need.append(("rival" if m.startswith("pub_") else "suite", p, lam, m))
        if missing(need):
            return "the configurations"
    return ""


# ------------------------------------------------------------------ submission
def job_name(block, k):
    return f"{PRE}{'t' if TRIAL else ''}-{block}-{k:03d}"


def command(block, j, retry=None, longest=LIMIT):
    inner = ["python3", "adam/recognized/blocks.py", "run", block, str(j["job"])] + (["--trial", ",".join(TRIAL)] if TRIAL else []) + (["--retry", retry] if retry else []) + \
        (["--minutes", str(longest)] if longest < j["minutes"] else [])
    return ["python3", "adam/tools/cluster.py", "submit", *(["--alone"] if j["alone"] else []), "-c", str(j["cores"]), "-t", str(min(longest, j["minutes"])), "--mem-gb", str(j["gb"]),
            "--max-wait", "0", "-n", job_name(block, j["job"]), "--", *inner]


def queued():
    """Names of the jobs of this program that are queued or running."""
    sys.path.insert(0, str(ROOT / "adam" / "tools"))
    import cluster
    return {j[1][5:] for j in cluster.my_jobs() if j[1].startswith("adam-" + PRE)}


def look(j, known, retry=False):
    """(units done, units that can start, units that wait, errors)"""
    done = go = wait = bad = 0
    for u in j["units"]:
        s, e = state(u, known)
        again = retry and e and not e.startswith("not applicable")
        if s == "done" and not again:
            done, bad = done + 1, bad + bool(e and not e.startswith("not applicable"))
        elif waits_for(u, known):
            wait += 1
        else:
            go += 1
    return done, go, wait, bad


def cmd_submit(a):
    known, q, sent, P = Known(), queued(), 0, plan(a.block)
    for j in P["jobs"]:
        name = job_name(a.block, j["job"])
        done, go, wait, _ = look(j, known, a.retry)
        if name in q or not go:
            continue
        if wait and j["units"][0][0] != "ref" and not a.part_ready:
            continue                                                  # wait until the whole job can start: fewer jobs, no job half used
        if len(q) >= a.at_most or a.count and sent >= a.count:
            print(f"stop: {len(q)} jobs of this program queued or running (at most {a.at_most}), {sent} submitted now")
            break
        r = subprocess.run(command(a.block, j, a.retry, a.minutes), cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(name, f"({go} units, {j['cores']} cores, {min(a.minutes, j['minutes'])} min, {j['gb']} GB):", r.stdout.strip(), flush=True)
        if r.returncode:                                              # refused: never asked again here
            return 1
        q.add(name)
        sent += 1
        if j["alone"]:                                                # a whole machine: one request per call
            break
    print(f"{sent} jobs submitted")
    return 0


# ------------------------------------------------------------------ one job
def ours_seconds(p, lam, known):
    """Seconds for the longer runs of Adam (Section 4, point 4): the larger of the two registered methods' median times to 1e-6; of a method that does not arrive there, to 1e-3, since it can
    then win at 1e-3 only; None when both miss both gaps. Compiled and alone when they were measured (unit "pace"), else those of the result files."""
    if (v := known.paces(problems.meta(p)["suite"]).get((p, lam))) is not None:
        return v
    out = []
    for m in suite.REGISTERED:
        runs = [x["points"] for r in known.lines(problems.meta(p)["suite"]) if (r["problem"], r["lam_name"], r["method"]) == (p, lam, m) for x in r.get("runs", ())]
        out.append(to_gap(runs))
    return max([x for x in out if x is not None], default=None)


def to_gap(runs):
    """Median seconds of the runs to 1e-6, else to 1e-3, else None (at least six in ten arrive)."""
    for t in (1e-6, 1e-3):
        v = [next((q[1] for q in x if q[2] is not None and float(q[2]) <= t), math.inf) for x in runs]
        if v and sum(x < math.inf for x in v) >= 0.6 * len(v):
            return float(statistics.median(v))
    return None


def run_refs(units):
    import multiprocessing as mp
    with mp.Pool(min(len(units), len(os.sched_getaffinity(0)))) as pool:
        pool.map(_ref, [u[1:3] for u in units], chunksize=1)


def _ref(x):
    try:
        problems.make_ref(*x, max_seconds=3000.0, log=lambda s: print(f"{x[0]}: {s}", flush=True))
    except Exception as e:
        print(f"ERROR reference of {x[0]} {x[1]}: {type(e).__name__}: {e}", flush=True)


def run_paces(units, tag):
    """Before Adam is tuned, alone on a machine: the seconds per pass of its batch sizes (adam_star.py measure) and the seconds of the two registered methods, compiled
    (median of three seeds after one discarded run)."""
    import adam_star
    import timing
    timing.pin()
    for _, p, lam, _ in units:
        try:
            adam_star.cmd_measure(argparse.Namespace(names=[p], lam=lam, out=str(RES), alone=True))
            prob, sec = timing.load(p, lam), {}
            for m in suite.REGISTERED:
                e = {"stack": "compiled", "label": m, "entry": timing.COMPILED[m], "cfg": None}
                sec[m] = to_gap([timing.run_entry(prob, e, [1e-3, 1e-6], seed)[0] for seed in (10, 10, 11, 12)][1:])
            one = max([x for x in sec.values() if x is not None], default=None)
            suite.append(RES / problems.meta(p)["suite"] / f"pace__job-{tag}.jsonl",
                         [{"problem": p, "lam_name": lam, "method": "pace", "seconds": sec, "ours_seconds": one, "node": suite.hostlabel.label(), "cpu": suite.hostlabel.cpu()}])
            print(f"{p} {lam}: seconds of the registered methods, compiled: {sec}", flush=True)
        except Exception as e:
            print(f"ERROR pace of {p}: {type(e).__name__}: {e}", flush=True)


def run_adam(u, tag, known):
    """The one place that calls adam_star.py: the arms of a problem, in a file of this job; a cut cell continues where it stopped when the job is submitted again."""
    import adam_star
    _, p, lam, _ = u[:4]
    prob, s = adam_star.get_problem(p, lam), problems.meta(p)["suite"]
    for arm in arms(p, lam):
        if (p, lam, arm, "tuned", None) not in known.results(s):
            out = RES / s / f"{arm}__job-{tag}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            adam_star.cell(prob, lam, arm, out, len(os.sched_getaffinity(0)), ours_seconds(p, lam, known))


def run_rival(u, tag):
    """The rivals of one problem, in one pool of processes; a cut unit continues where it stopped when its job is submitted again."""
    import adam_star
    import rivals
    _, p, lam, names = u
    rivals.cell(adam_star.get_problem(p, lam), lam, names.split(","), RES / problems.meta(p)["suite"], len(os.sched_getaffinity(0)), f"__job-{tag}")


def run_timing(units, tag, known, minutes):
    """One line per unit, one after the other. No line is cut by the end of the job: it stops after the last seed that fits, and a line (but the first) that has less time left than its estimate is not begun."""
    import timing
    end = time.time() + 60 * minutes
    box = {**timing.machine(), **timing.pin()}
    print(json.dumps(box), flush=True)
    TIMES.mkdir(parents=True, exist_ok=True)
    for u in units:
        (_, p, lam, what), left = u, end - time.time()
        if u is not units[0] and left < seconds_of(u)[0]:
            print(f"{p} {lam} {what[:20]}: not started, {left / 60:.0f} minutes left", flush=True)
            continue
        kind, _, ms = what.partition(":")
        known = Known()                                               # another unit of this job may have written since
        item, missing = timing.make_item(p, lam, kind, methods=ms.split(",") if ms else (), lines=known.lines(problems.meta(p)["suite"]))
        print(f"{p} {lam} {kind}: {len(item['entries'])} entries" + (f", WITHOUT {', '.join(missing)}" if missing else ""), flush=True)
        try:
            timing.write_line(TIMES / f"{tag}.jsonl", timing.time_problem(item, box, end - time.time()))
        except Exception as e:                                        # the others must not be lost; nothing is written: the unit stays missing
            print(f"ERROR timing of {p}: {type(e).__name__}: {e}", flush=True)


def run_units(kind, units, tag, known, minutes, retry):
    """The units of one kind of a job."""
    if kind == "ref":
        run_refs(units)
    elif kind == "suite":
        import timing
        no = [u for u in units if u[3] in timing.refused(u[1])]
        for _, p, lam, m in (u[:4] for u in no):
            s = problems.meta(p)["suite"]
            suite.append(RES / s / f"_job-{tag}.jsonl", [{"suite": s, "problem": p, "lam_name": lam, "method": m, "track": "default", "error": timing.refused(p)[m]}])
        units = [u for u in units if u not in no]
        cells = [(p, lam, m, tuple(t for t, _ in cells_of(u)), cells_of(u)[0][1]) for u in units for _, p, lam, m in [u[:4]]]
        cells.sort(key=lambda c: [u[1] for u in units].index(c[0]))
        if cells:
            suite.run_cells(cells, argparse.Namespace(grid="fine", workers=None, minutes=minutes, retry=retry, methods_dir=[]), part=tag)
    elif kind == "pace":
        run_paces(units, tag)
    elif kind == "accuracy":
        for u in units:
            suite.run_accuracy([u[1]], [u[3]], part=tag)
    elif kind in ("adam", "rival"):
        for u in units:
            try:
                run_adam(u, tag, known) if kind == "adam" else run_rival(u, tag)
            except Exception as e:
                import traceback
                print(f"ERROR {kind} on {u[1]}: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
    else:
        run_timing(units, tag, known, minutes)


def cmd_run(a):
    known, t0 = Known(), time.time()
    j = plan(a.block)["jobs"][a.job - 1]
    tag = f"{a.block}-{a.job:03d}"
    todo = []
    for u in j["units"]:
        s, e = state(u, known)
        why = "its result exists" if s == "done" and not (a.retry and e and not e.startswith("not applicable")) else ("waits for " + w) if (w := waits_for(u, known)) else ""
        print(" ".join(map(str, u)) + (f": {why}, nothing done" if why else ""), flush=True)
        todo += [] if why else [u]
    if not todo:
        return 0
    for kind in dict.fromkeys(u[0] for u in todo):
        run_units(kind, [u for u in todo if u[0] == kind], tag, known, min(a.minutes, j["minutes"]) - (time.time() - t0) / 60 - 2, a.retry)
    print(f"job {tag}: {(time.time() - t0) / 60:.1f} minutes", flush=True)
    return 0


# ------------------------------------------------------------------ reading
def cmd_show(a):
    fixed = (RES / "plan" / f"{a.block}.json").exists()                # looking at a block does not fix its packing
    P, known, q = plan(a.block, a.again) if fixed else make_plan(a.block), Known(), queued()
    print(f"# {a.block}: {P['what']}{'' if fixed else ' (provisional packing: the first `submit` writes it)'}\n# job  units (done/ready/waiting, errors)  cores  minutes (expected)  GB")
    for j in P["jobs"]:
        done, go, wait, bad = look(j, known)
        name = job_name(a.block, j["job"])
        us = [" ".join([u[0], u[1]] + [str(x) for x in u[3:] if x]) for u in j["units"]]
        print(f"# {j['job']:3d}  {done}/{go}/{wait}{f', {bad} errors' if bad else ''}{', in the queue' if name in q else ''}  {j['cores']}{' ALONE' if j['alone'] else ''}  {j['minutes']} ({j['expected']:g})"
              f"{' MORE THAN ONE JOB' if j['expected'] > LIMIT else ''}  {j['gb']}  " + ("; ".join(us) if a.long or len(us) < 4 else "; ".join(us[:3]) + f"; ... {len(us)} units"))
        print(shlex.join(command(a.block, j)))
    print("# " + total(P) + left_out(P))


def hours(P):
    """Core-hours expected (a whole machine counts for 28 cores)."""
    return sum(j["expected"] / 60 * (28 if j["alone"] else j["cores"]) for j in P["jobs"])


def total(P):
    h, js = hours(P), P["jobs"]
    alone = sum(j["expected"] for j in js if j["alone"]) / 60
    return (f"{len(js)} jobs ({sum(j['alone'] for j in js)} alone), {h:.0f} core-hours expected = {h / 8:.0f} job-hours of 8 cores = {h / 240:.1f} h on ten machines of 28 cores "
            f"(30 jobs of 8 cores at a time)" + (f"; timings alone: {alone:.1f} machine-hours" if alone else ""))


def left_out(P):
    """What the design asks for and the plan leaves out, with the reason."""
    import timing
    ps = [u[1] for j in P["jobs"] for u in j["units"] if u[0] == "adam" and timing.metric_arm(*u[1:3]) and not sizes.planned("adam_metric", u[1])]
    return f"; adam_metric on {', '.join(ps)}: {sizes.UNPLANNED_WHY}" if ps else ""


def cmd_list(a):
    tot = alone = 0.0
    for b in BLOCKS:
        P = plan(b) if (RES / "plan" / f"{b}.json").exists() else make_plan(b)
        tot += hours(P)
        alone += sum(j["expected"] for j in P["jobs"] if j["alone"]) / 60
        print(f"{b:14s} {len({u[1] for j in P['jobs'] for u in j['units']}):3d} problems  {total(P)}{left_out(P)}\n{'':14s} {P['what']}")
    print(f"total {tot:.0f} core-hours, {tot / 240:.0f} h on ten machines. Of these, {alone:.0f} machine-hours are timings (a machine alone) and {tot - 28 * alone:.0f} core-hours are other jobs. Blocks side by side, q machines of the ten kept "
          "for the timings (cluster.py quiet q), three jobs of 8 cores on each of the others: " + ", ".join(f"q = {q}: {max(alone / q, (tot - 28 * alone) / (24 * (10 - q))):.0f} h" for q in range(1, 6)))


def cmd_status(a):
    known, q = Known(), queued()
    for b in [a.block] if a.block else BLOCKS:
        if not (RES / "plan" / f"{b}.json").exists():
            print(f"{b}: not started")
            continue
        P, n, errors = plan(b), {}, []
        for u in (u for j in P["jobs"] for u in j["units"]):
            s, e = state(u, known)
            w = "done" if s == "done" else ("waits for " + x) if (x := waits_for(u, known)) else "missing"
            n.setdefault(u[0], {}).setdefault(w, 0)
            n[u[0]][w] += 1
            errors += [f"{' '.join(map(str, u))}: {e}"] if e else []
        mine = sum(x.startswith(job_name(b, 0)[:-3]) for x in q)
        print(f"{b}: {mine} jobs queued or running; " + "; ".join(f"{k} " + ", ".join(f"{v} {w}" for w, v in d.items()) for k, d in n.items()) + f"; {len(errors)} error lines")
        if a.block:
            print("\n".join("  " + e for e in errors))


def cmd_merge(a):
    """Compresses what a finished block has written (the account has a limit on the number of files)."""
    if queued():                                     # of ANY block: the files of a suite are shared between blocks
        sys.exit("merge: jobs of this program are queued or running: " + " ".join(sorted(queued())))
    done = 0
    for s in sorted({problems.meta(u[1])["suite"] for j in plan(a.block)["jobs"] for u in j["units"]}):
        if (RES / s).exists():
            suite.cmd_merge(argparse.Namespace(suite=s, gzip=True, force=True))
            for f in sorted((RES / s).glob("*__job-*.tuning.gz")):    # gzip files can be put end to end
                with open(f.with_name(f.name.split("__job-")[0] + ".tuning.gz"), "ab") as h:
                    h.write(f.read_bytes())
                f.unlink()
                done += 1
    new = sorted(TIMES.glob("*.jsonl")) if TIMES.exists() else []
    if new:
        with open(TIMES / "all.jsonl.gz", "ab") as h:
            h.write(gzip.compress("".join(t if t.endswith("\n") else t + "\n" for t in map(text_of, new)).encode()))
        for f in new:
            f.unlink()
    print(f"{done} files of tuning runs and {len(new)} files of timings merged")


def cmd_tables(a):
    """Everything that the report prints, from the result files only."""
    out = Path(a.out or RES / "tables")
    out.mkdir(parents=True, exist_ok=True)
    more = ["--problems", ",".join(TRIAL)] if TRIAL else []
    bad = 0
    files = [str(f) for f in sorted(TIMES.glob("*.jsonl*"))] if TIMES.exists() else []
    if files:
        bad |= subprocess.run([sys.executable, str(ROOT / "adam/recognized/timing.py"), "export", *files, "--to", str(RES / "timing" / "timing.jsonl")]).returncode
    for prog, args, to in (("stats.py", ["report", *more], out / "report.txt"), ("figures.py", ["--out", str(out), *more], None)):
        r = subprocess.run([sys.executable, str(ROOT / "adam/recognized" / prog), *args, "--results", str(RES)], stdout=subprocess.PIPE, text=True)
        print(r.stdout)
        if to:
            to.write_text(r.stdout)
        bad |= r.returncode
    return bad


def main():
    global TRIAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for w in ("list", "show", "submit", "status", "run", "merge", "tables"):
        p = sub.add_parser(w)
        p.add_argument("--trial", default="", help="opened problems, separated by commas")
        if w not in ("list", "tables"):
            p.add_argument("block", nargs="?" if w == "status" else None, choices=list(BLOCKS))
        if w == "show":
            p.add_argument("--long", action="store_true"); p.add_argument("--again", action="store_true")
        if w == "submit":
            p.add_argument("--at-most", type=int, default=AT_MOST); p.add_argument("--count", type=int, default=0)
            p.add_argument("--part-ready", action="store_true", help="also the jobs of which some units still wait")
        if w == "run":
            p.add_argument("job", type=int)
        if w in ("submit", "run"):
            p.add_argument("--minutes", type=int, default=LIMIT, help="longest time asked for a job")
            p.add_argument("--retry", default=None, help="reason: run again the cells that ended with an error")
        if w == "tables":
            p.add_argument("--out", default="")
    a = ap.parse_args()
    TRIAL = [x for x in a.trial.split(",") if x]
    for x in TRIAL:
        assert problems.meta(x)["status"] == "opened", f"{x} is not an opened problem"
    return {"list": cmd_list, "show": cmd_show, "submit": cmd_submit, "status": cmd_status, "run": cmd_run, "merge": cmd_merge, "tables": cmd_tables}[a.what](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
