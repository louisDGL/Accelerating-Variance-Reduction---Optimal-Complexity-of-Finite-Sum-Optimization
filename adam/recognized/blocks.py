#!/usr/bin/env python3
"""The runs of the final test, block by block, in the order of the design (paper/adam/notes/v3_recognized_benchmarks.md, Section 10).

  python3 adam/recognized/blocks.py list                       the blocks: problems, jobs, core-hours
  python3 adam/recognized/blocks.py show BLOCK [--long]        the jobs of a block: time, memory, state, the command of each one
  python3 adam/recognized/blocks.py submit BLOCK [--at-most N] [--count N]     submits the jobs of ONE block that are missing and can start, up to the cap
  python3 adam/recognized/blocks.py status [BLOCK]             what is done, failed, waiting; the errors in full with a BLOCK
  python3 adam/recognized/blocks.py run BLOCK K                job K, inside the cluster
  python3 adam/recognized/blocks.py merge BLOCK                when no job of any block is left: one compressed file per method instead of one per job
  python3 adam/recognized/blocks.py tables [--out DIR]         every table and figure from the result files (export of the timings, stats.py, figures.py)
  --trial a,b,c   the same chain on these opened problems of suite A, results in adam/results/recognized_trial (a rehearsal: never a result)

HOW IT WORKS. A block is a list of units (one problem, one ridge, one method). Units are ordered by stage (reference values, our method, seconds per pass, Adam, timings) and, inside a
stage, by a random order of the problems drawn with seed 0. They are packed in that order into jobs of about TARGET minutes. The packing is written once, in
<results>/plan/<block>.json, so that later changes of an estimate move nothing; `show --again` makes it again (only while no result of the block exists).

NOTHING RESUBMITS ITSELF. `submit` makes one pass over the jobs, asks for each at most once, stops at the first refusal of cluster.py and ends. Called again, it submits
what is still missing: jobs that were cut, and jobs that had to wait for others (a unit needs the reference value of its problem; Adam needs the time of our method, Section
4.4; a timing needs the chosen configurations). Timings take a whole machine: one per call.

A UNIT THAT HAS ITS RESULT IS NEVER RUN AGAIN: the state is read from the result files, by `submit`, by `status` and by the job itself. An error is written as a result
line and counts as done; `run BLOCK K --retry "reason"` (or submit ... --retry) runs again the cells that ended with an error, and records the reason.

TIMES are estimates from the public sizes n, d, K alone: suite.estimate (fitted on the cells of the study), adam_star.estimate, the functions below."""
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
TIMES = RES / "timing" / "jobs"
CORES, TARGET, LIMIT = 8, 45.0, 110                                   # cores of a job; minutes of work put in one job; longest time asked
MARGIN = 1.6                                                          # time asked / time estimated, plus 5 minutes
WIDE = 12                                                             # cores where one run may take an hour: ten reporting runs side by side
MANY = 20                                                             # cores of the tuning of Adam on the largest problems
GROUP_MEMORY = 20.0                                                   # GB: seeds of our method that share a job
ADAM_SLOWER = {1: 3.2}                                                # measured / adam_star.estimate, by version of adam_star.py: 3.0 to 3.7 for version 1 on five opened problems
                                                                      # (one run each, shared machines); from version 2 on, the estimate is fitted on measured cells
ARMS = ("adam_default", "adam_star", "adam_one")                      # of adam_star.py: default step; tuned; one configuration for all the tasks (when its file adam_one.json exists)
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
    """Reference values, our method (and `first`, default rule only), Adam, timings with the standard solvers."""
    P = fresh(s)
    out = [("ref", p, lam, None) for p in P] + [u for p in P for u in [("suite", p, lam, suite.OURS)] + [("suite", p, lam, m, "default") for m in first]] + [(k, p, lam, None) for k in ("pace", "adam") for p in P]
    return out + ([("timing", p, lam, "main") for p in P] if timing else [])


def published(s):
    P, out = fresh(s), []
    for p in P:
        two = problems.meta(p)["expected"]["K"] == 2
        ms = [suite.TWO_CLASSES[m] if two and m in suite.TWO_CLASSES else m for m in suite.PUBLISHED]
        out += [("suite", p, "main", m) for m in ms]
        k = 5 if slow(p) else len(ms)                                 # all in one line, except where a run may take an hour: groups, each with our method
        out += [("timing", p, "main", f"published{i // k + 1}:" + ",".join(ms[i:i + k])) for i in range(0, len(ms), k)]
    return out


BLOCKS = {
    "1-refs-A": ("reference values of suite A", lambda: [u for u in runs("cc18") if u[0] == "ref"]),
    "2-main-A": ("suite A, main setting: our method, Adam (and L-BFGS, default rule: the declared difficulty)", lambda: [u for u in runs("cc18", first=("lbfgs",)) if u[0] in ("suite", "pace", "adam")]),
    "3-time-A": ("timings of block 2 with the standard solvers", lambda: [u for u in runs("cc18") if u[0] == "timing"]),
    "4-E": ("suite E, the list of Amendment 8", lambda: runs("libsvm")),
    "5-FG": ("suite F (Benchopt, three ridges, raw and scaled) and suite G (D-Adaptation, with the ridge 1/n and without)", lambda: [
        u for lam in ("main", "l01", "l10") for u in runs("bopt", lam)] + runs("dad", timing=False) + [("accuracy", p, "none", s) for p in fresh("dad") for s in ("cuts", "linear")]),
    "6-C": ("suite C, the word counts of Adam's paper", lambda: runs("imdb")),
    "7-B": ("suite B, PROMISE at 1e-2/n", lambda: runs("promise")),
    "8-published-A": ("published methods on suite A", lambda: published("cc18")),
    "9-D": ("suite D, SentEval at 1e-5", lambda: runs("senteval", timing=False)),
    "10-second": ("suite A at the ridge 1e-2/n and with the second scaling; PROMISE at 1e-1/n; suite E at 1e-2/n", lambda:
                  runs("cc18", "ill", first=("lbfgs",)) + runs("cc18rms", "main", first=("lbfgs",)) + runs("promise", "r1", timing=False) + runs("libsvm", "ill", timing=False)),
}
STAGES = {"ref": 0, "suite": 1, "accuracy": 1, "pace": 1.7, "adam": 2, "timing": 3}


def stage(u):
    return 1 if u[0] == "suite" and (u[3] == suite.OURS or u[3:5] in (("lbfgs", "default"), ["lbfgs", "default"])) else 1.5 if u[0] == "suite" else STAGES[u[0]]


# ------------------------------------------------------------------ sizes, time, memory
def dims(p):
    return suite.public_sizes(p) or (100000, 2000, 2, 128, 100000 * 100)


def slow(p):
    return sizes.run_limit(*dims(p)) > sizes.RUN_SECONDS


def gigabytes(p):
    n, d, K, b, nnz = dims(p)
    return (n * d * 8 if nnz is None else 24 * nnz) / 1e9


def repeats(r):
    """Total seconds of the timed runs of an entry whose run takes r seconds (timing.py: QUICK, LONG, HUGE)."""
    return r * (40 if r < 1 else 10 if r < 20 else 3 if r < 100 else 1) + 4.0


def seconds_of(u):
    """(seconds on the cores of the job, cores, GB, whole machine)"""
    kind, p, lam, what = u[:4]
    n, d, K, b, nnz = z = dims(p)
    cells, data = n * d if nnz is None else nnz, gigabytes(p)
    ours = min(sizes.run_limit(*z), 12 * sizes.pass_seconds(*z))
    if kind == "ref":                                                 # one process per problem: about 4,000 gradients, then Newton steps
        t = min(3000.0, 20 + 4000 * (4 * cells * K / 1e10 + n * K * 2e-8) + 30 * min((K - 1) * d, 6000) ** 3 / 1e11)
        return t, 1, 1 + 3 * data + 24 * min((K - 1) * d, 6000) ** 2 / 1e9, False
    if kind == "suite":
        if what == suite.OURS:
            one = 0.3 + data + 3 * sizes.matrix_bytes(d, K, nnz is not None) / 1e9
            if slow(p):
                k = len(u[4]) if len(u) > 4 else 10
                return sizes.SLOW_RUN_SECONDS + 300, 4 if k == 1 else k, k * (one - data) + data, False
            return suite.wall(p, lam, what, ("default",), None, CORES), CORES, CORES * (one - data) + 2 * data, False
        if slow(p):
            c = suite.coefficients(what)                              # core-seconds of a whole cell without any limit: about 88 runs
            whole = math.inf if c is None else suite.SAFETY * float(suite.features(n, d, K, b, d if nnz is None else nnz / n) @ c)
            last = min(sizes.SLOW_RUN_SECONDS, 2 * whole / 88) + 60
            return last + (min(24 * 2 * 1.3 * sizes.RUN_SECONDS, 0.8 * whole) / WIDE if u[4] == "tuned" else 0), WIDE, 4 + 3 * data + WIDE * 0.5, False
        return suite.wall(p, lam, what, tuple(u[4:5]) or suite.TRACKS, None, CORES), CORES, 4 + CORES * 0.5 + 3 * data, False
    if kind == "pace":                                                # five batch sizes and more, then our compiled method on three seeds
        return 30 + 40 * sizes.ops_adam(*z) / 1e9 + 4 * min(ours / 5, 900), CORES, 4 + 3 * data + 3 * sizes.matrix_bytes(d, K, nnz is not None) / 1e9, True
    if kind == "adam":
        import adam_star
        t = ADAM_SLOWER.get(adam_star.VERSION, 1.0) * adam_star.estimate(p)
        c = CORES if t / CORES < 180 * LIMIT else MANY                # a cell of more than three jobs: more cores
        return t / c + 60, c, 4 + 3 * data, False
    if kind == "accuracy":
        return 200 * n * 6.25 * (2.5e-5 + d * K * 1.5e-9) / CORES + 20, CORES, 3 + 2 * data, False
    fast = ours / 5                                                   # compiled code, ours; then Adam, compiled, in its longer runs
    adam = min(5 * fast, 3000 * sizes.ops_adam(*z) / 1.5e9)
    if what == "main":
        lib = 5 * min(180.0, 3 + 2000 * (4 * cells * K / 1e10 + n * K * 2e-8))
        t = 1.3 * (repeats(ours) + repeats(fast) + 7 * repeats(adam) + 3 * repeats(min(300, 5 * adam)) + lib)
    else:
        t = 1.3 * (repeats(ours) + (what.count(",") + 1) * repeats(min(60 if not slow(p) else 600, 100 * sizes.ops_adam(*z) / 5e8 + 2)))
    return min(t, 6000), CORES, 4 + 3 * data + 3 * sizes.matrix_bytes(d, K, nnz is not None) / 1e9, True


def split(units):
    """Where one run may take an hour: the ten seeds of our method in groups that fit in memory (one by one when its matrices exceed 2 GB), the two tracks of a
    published method apart."""
    out = []
    for u in units:
        if u[0] != "suite" or len(u) > 4 or not slow(u[1]):
            out.append(u)
        elif u[3] == suite.OURS:
            n, d, K, b, nnz = dims(u[1])
            k = 1 if sizes.alone(d, K, nnz is not None) else max(1, min(10, int(GROUP_MEMORY / (0.3 + 3 * sizes.matrix_bytes(d, K, nnz is not None) / 1e9))))
            k = 5 if 5 <= k < 10 else k
            out += [(*u, list(range(10 + i, min(20, 10 + i + k)))) for i in range(0, 10, k)] if k < 10 else [u]
        else:
            out += [(*u, t) for t in suite.TRACKS]
    return out


def make_plan(block):
    units = BLOCKS[block][1]()
    names = sorted({u[1] for u in units})
    random.Random(0).shuffle(names)                                   # Section 10: a random order drawn with seed 0
    units = sorted(split(units), key=lambda u: (stage(u), names.index(u[1])))
    jobs, now = [], None
    for u in units:
        s, c, gb, alone = seconds_of(u)
        kind = (stage(u), c if u[0] != "ref" else CORES, alone)
        if u[0] == "ref":                                             # one process per problem, eight at a time
            s /= CORES
        if now is None or now["kind"] != kind or now["seconds"] + s > 60 * TARGET:
            now = {"kind": kind, "units": [], "seconds": 0.0, "gb": 0.0, "longest": 0.0}
            jobs.append(now)
        now["units"].append(list(u))
        now["seconds"] += s
        now["longest"] = max(now["longest"], s * CORES if u[0] == "ref" else s)
        now["gb"] = max(now["gb"], gb) if u[0] != "ref" else now["gb"] + gb
    out = []
    for k, j in enumerate(jobs, 1):
        need = max(j["seconds"], j["longest"]) / 60
        hour = need > 60 and any(u[0] == "suite" and slow(u[1]) for u in j["units"])      # most of it is a limit that the runs cannot exceed
        out.append({"job": k, "units": j["units"], "cores": j["kind"][1], "alone": j["kind"][2], "expected": round(need, 1),
                    "minutes": int(min(LIMIT, math.ceil(need * (1.15 if hour else MARGIN) + 5))), "gb": int(min(48, max(4, math.ceil(j["gb"]))))})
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
        """{(problem, lam): seconds of our compiled method to its smallest gap among 1e-6 and 1e-3, or None}, measured alone (units "pace")."""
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


def arms():
    return [m for m in ARMS if m != "adam_one" or (ROOT / "adam/recognized/adam_one.json").exists()]


def cells_of(u):
    """[(track, seeds)] of a unit of kind suite."""
    more = u[4] if len(u) > 4 else None
    if u[3] == suite.OURS:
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
    keys = [(p, lam, m, "tuned", None) for m in arms()] if kind == "adam" else \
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
    ours = split([("suite", p, lam, suite.OURS)])
    if kind in ("pace", "adam") and any(state(v, known)[0] != "done" for v in ours):
        return "our method"
    if kind == "adam" and state(("pace", p, lam, None), known)[0] != "done":
        return "seconds per pass"
    if kind == "timing" and any(state(v, known)[0] != "done" for v in (ours + [("adam", p, lam, None)] if what == "main" else
                                                                       split([("suite", p, lam, m) for m in what.split(":")[1].split(",")]))):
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
    """Seconds of our method (compiled and alone when they were measured, else numpy) for the longer runs of Adam (Section 4, point 4): median time to 1e-6; when it does not arrive there, to 1e-3, since it can
    then win at 1e-3 only; None when it reaches neither."""
    if (v := known.paces(problems.meta(p)["suite"]).get((p, lam))) is not None:
        return v
    runs = [x for r in known.lines(problems.meta(p)["suite"]) if (r["problem"], r["lam_name"], r["method"]) == (p, lam, suite.OURS) for x in r.get("runs", ())]
    for t in (1e-6, 1e-3):
        v = [next((q[1] for q in x["points"] if q[2] is not None and float(q[2]) <= t), math.inf) for x in runs]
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
    """Before Adam is tuned, alone on a machine: the seconds per pass of its batch sizes (adam_star.py measure, when this version has it) and the seconds of our compiled
    method (median of three seeds after one discarded run)."""
    import adam_star
    import timing
    timing.pin()
    fn = None
    if (ROOT / timing.COMPILED[suite.OURS].split(":")[0]).exists():
        fn = getattr(timing.module(ROOT / timing.COMPILED[suite.OURS].split(":")[0]), "timing_entry")
    for _, p, lam, _ in units:
        try:
            s = problems.meta(p)["suite"]
            if hasattr(adam_star, "cmd_measure"):
                adam_star.cmd_measure(argparse.Namespace(names=[p], lam=lam, out=str(RES), alone=True))
            sec = None
            if fn:
                prob, runs = timing.load(p, lam), []
                e = {"stack": "compiled", "label": suite.OURS, "entry": timing.COMPILED[suite.OURS], "cfg": None}
                for seed in (10, 10, 11, 12):
                    runs.append(timing.run_entry(prob, e, [1e-3, 1e-6], seed)[0])
                for t in (1e-6, 1e-3):
                    v = [timing.reach(r, t)[0] for r in runs[1:]]
                    if sec is None and sum(x is not None for x in v) >= 2:
                        sec = float(statistics.median([math.inf if x is None else x for x in v]))
            suite.append(RES / s / f"pace__job-{tag}.jsonl", [{"problem": p, "lam_name": lam, "method": "pace", "ours_seconds": sec, "node": suite.hostlabel.label(), "cpu": suite.hostlabel.cpu()}])
            print(f"{p} {lam}: our compiled method {sec} s", flush=True)
        except Exception as e:
            print(f"ERROR pace of {p}: {type(e).__name__}: {e}", flush=True)


def run_adam(u, tag, known):
    """The one place that calls adam_star.py: the arms of a problem, in a file of this job; a cut cell continues where it stopped when the job is submitted again."""
    import adam_star
    kind, p, lam, _ = u[:4]
    prob, s = adam_star.get_problem(p, lam), problems.meta(p)["suite"]
    for arm in arms():
        if (p, lam, arm, "tuned", None) not in known.results(s):
            out = RES / s / f"{arm}__job-{tag}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            adam_star.cell(prob, lam, arm, out, len(os.sched_getaffinity(0)), ours_seconds(p, lam, known))


def run_timing(units, tag, known):
    import timing
    box = {**timing.machine(), **timing.pin()}
    print(json.dumps(box), flush=True)
    TIMES.mkdir(parents=True, exist_ok=True)
    for _, p, lam, what in units:
        kind, _, ms = what.partition(":")
        item, missing = timing.make_item(p, lam, kind, methods=ms.split(",") if ms else (), lines=known.lines(problems.meta(p)["suite"]))
        print(f"{p} {lam} {kind}: {len(item['entries'])} entries" + (f", WITHOUT {', '.join(missing)}" if missing else ""), flush=True)
        try:
            timing.write_line(TIMES / f"{tag}.jsonl", timing.time_problem(item, box))
        except Exception as e:                                        # the others must not be lost; nothing is written: the unit stays missing
            print(f"ERROR timing of {p}: {type(e).__name__}: {e}", flush=True)


def run_units(kind, units, tag, known, minutes, retry):
    """The units of one kind of a job."""
    if kind == "ref":
        run_refs(units)
    elif kind == "suite":
        cells = [(p, lam, m, tuple(t for t, _ in cells_of(u)), cells_of(u)[0][1]) for u in units for _, p, lam, m in [u[:4]]]
        cells.sort(key=lambda c: [u[1] for u in units].index(c[0]))
        suite.run_cells(cells, argparse.Namespace(grid="fine", workers=None, minutes=minutes, retry=retry, methods_dir=[]), part=tag)
    elif kind == "pace":
        run_paces(units, tag)
    elif kind == "accuracy":
        for u in units:
            suite.run_accuracy([u[1]], [u[3]], part=tag)
    elif kind == "adam":
        for u in units:
            try:
                run_adam(u, tag, known)
            except Exception as e:
                print(f"ERROR Adam on {u[1]}: {type(e).__name__}: {e}", flush=True)
    else:
        run_timing(units, tag, known)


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
    P, known, q = plan(a.block, a.again), Known(), queued()
    print(f"# {a.block}: {P['what']}\n# job  units (done/ready/waiting, errors)  cores  minutes (expected)  GB")
    for j in P["jobs"]:
        done, go, wait, bad = look(j, known)
        name = job_name(a.block, j["job"])
        us = [" ".join([u[0], u[1]] + [str(x) for x in u[3:] if x]) for u in j["units"]]
        print(f"# {j['job']:3d}  {done}/{go}/{wait}{f', {bad} errors' if bad else ''}{', in the queue' if name in q else ''}  {j['cores']}{' ALONE' if j['alone'] else ''}  {j['minutes']} ({j['expected']:g})"
              f"{' MORE THAN ONE JOB' if j['expected'] > LIMIT else ''}  {j['gb']}  " + ("; ".join(us) if a.long or len(us) < 4 else "; ".join(us[:3]) + f"; ... {len(us)} units"))
        print(shlex.join(command(a.block, j)))
    print("# " + total(P))


def hours(P):
    """Core-hours expected (a whole machine counts for 28 cores)."""
    return sum(j["expected"] / 60 * (28 if j["alone"] else j["cores"]) for j in P["jobs"])


def total(P):
    h, js = hours(P), P["jobs"]
    alone = sum(j["expected"] for j in js if j["alone"]) / 60
    return (f"{len(js)} jobs ({sum(j['alone'] for j in js)} alone), {h:.0f} core-hours expected = {h / 8:.0f} job-hours of 8 cores = {h / 240:.1f} h on ten machines of 28 cores "
            f"(30 jobs of 8 cores at a time)" + (f"; timings alone: {alone:.1f} machine-hours" if alone else ""))


def cmd_list(a):
    tot = 0.0
    for b in BLOCKS:
        P = plan(b) if (RES / "plan" / f"{b}.json").exists() else make_plan(b)
        tot += hours(P)
        print(f"{b:14s} {len({u[1] for j in P['jobs'] for u in j['units']}):3d} problems  {total(P)}\n{'':14s} {P['what']}")
    print(f"total {tot:.0f} core-hours, {tot / 240:.0f} h on ten machines")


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
