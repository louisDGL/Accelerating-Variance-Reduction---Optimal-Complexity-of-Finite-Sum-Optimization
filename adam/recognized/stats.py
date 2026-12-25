#!/usr/bin/env python3
"""The figures of the test on recognized benchmarks: from the result files to counts, tests, intervals and the sentences that may be written.
It runs no optimizer. It was written before any fresh problem was opened; figures.py turns its output into the tables and figures of the report.

  python3 adam/recognized/stats.py verdict [SOURCE] [--ours M] [--adam M1,M2]      the four tests and the sentences that are allowed
  python3 adam/recognized/stats.py pair A B [SOURCE] [--gaps 1e-3,1e-6] [--lam main]      A against B, every statistic
  python3 adam/recognized/stats.py seeds A B PROBLEM [SOURCE]      paired information over the seeds of one problem
  python3 adam/recognized/stats.py price [SOURCE]      number of random trials of Adam that are worth one run of ours (design, 8.2)
  python3 adam/recognized/stats.py report [SOURCE]      everything the design asks for, in one text: verdict, the same without D > 1024 and in the second settings, every
                                                         suite, the published methods, untuned against untuned, price of tuning, memory, accuracy of suite G
  python3 adam/recognized/stats.py list [SOURCE]
  SOURCE: --results DIR (default adam/results/recognized; the lines described in adam/recognized/README.md, Section 4), or
          --problems a,b,c: these problems in the place of suite A (a rehearsal on opened problems: nothing may be concluded);
          --bench [--stage A]: the cells of the study (development data), from the repository and from the trees --evaluator DIR1,DIR2.
  A method is written name, or name:default for the runs of its default rule; "x,y,z" is the best of several, problem by problem.

RULES (design = paper/adam/notes/v3_recognized_benchmarks.md, draft 2; protocol = paper/adam/process/BENCH_PROTOCOL.md)
  cost        first recorded point whose relative gap is at or below the target (design, 6); at most 100 passes (200 for PROMISE: its source), except in seconds (4.4, 5); in
              "reads" the limit is in reads, for both methods, so that matrix passes count against it. Units:
              "reads" = rows / n + matrix passes + other full reads (5), "rows" = rows / n alone, "arithmetic" = multiplications (5), "seconds" = those
              of the compiled code when it exists (5), "seconds_numpy"
  seconds     a ratio is formed inside one line of timing.py only (one process, one core). Our method is timed in every line of a problem: the seconds of a line other
              than the main one are multiplied by (seconds of our method in the main line / in that line, same seeds, same updates, same code), so that a
              ratio to our method is the one of its own line (`one_clock`). Compiled code meets compiled code or scikit-learn; else numpy on both sides
  targets     a relative gap, or "opt:x" (x times the optimal value, suite F), or "abs" (the absolute gap of PROMISE): turned into a relative gap problem by problem
  problem     median over the ten reporting seeds, a seed that does not arrive is infinite, at least 6 of 10 must arrive (6)
  win         strictly smaller; in seconds by more than 10 %; only one arrives: it wins; both infinite, equal, or "undecided" (4.4): tie (6). In reads,
              costs that agree to TIE are equal: the files keep four digits. A problem of FORFEIT without a run of ours is lost (1)
  decision    the four conditions of Section 6, in `judge`. Family = median of the log ratios of its tasks, won or lost by the same margin as a task
  Wilcoxon    signed ranks of the log ratios of the families, zeros removed, mid-ranks for equal values, exact distribution given the ranks
              (Wilcoxon 1945; Pratt and Gibbons 1981). Two conventions: "extreme", a failure of one side has the largest rank (the one that decides,
              6.3); "budget", the failing side is charged what it had spent at the end of its runs, never less than the other side (printed)
  Holm        S. Holm, A simple sequentially rejective multiple test procedure, Scand. J. Statist. 6 (1979) 65-70: over the 24 combinations of group,
              gap and cost (7); printed also for the sign probabilities of the four tests, where the registered rule is the division by four
  interval    percentile bootstrap of the geometric mean of the ratios where both arrive, over problems, then over families (a family is drawn whole)

FIELDS READ in a result line: problem, lam_name (or lam as a string), method, track, choice {"target", "unit"}, timed, runs [{seed, status, points, held}], n, d, K;
optional: point_columns (names of the columns of a point; known here: passes, loop_seconds, relative_gap, matrix_passes, updates, other_reads,
arithmetic), arithmetic_per_pass (multiplications of one pass, for a method whose passes all cost the same, as Adam), undecided (true: 4.4). The line of the compiled code of method X is named X_compiled, with timed: true.
"""
import argparse, bisect, gzip, json, math, statistics, sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "adam" / "recognized"), str(ROOT / "adam" / "tools"), str(ROOT / "adam" / "bench")]
INF = math.inf

# ------------------------------------------------------------------ constants of the design
OURS = "ct_adam12:default"                            # the frozen method, with its default rule
ADAM = "adam_star"                                    # Adam of Section 4 ("adam_star,adam_star_random" when the draws are a separate arm)
PRIMARY_SUITE, PRIMARY_LAM, PRIMARY_N, PRIMARY_FAMILIES = "cc18", "main", 64, 53
PRIMARY = ((1e-3, "reads"), (1e-3, "seconds"), (1e-6, "reads"), (1e-6, "seconds"))
SECOND = (("cc18rms", "main", "with centred columns"), ("cc18", "ill", "with ridge 1/n"))      # Section 2: words added if a verdict changes there
FORFEIT = ("cc18_167121", "cc18_167124")              # Devnagari-Script, CIFAR_10: lost if our method is not run there (Section 1)
LEVEL = 0.05 / len(PRIMARY)
BUDGETS = {"promise": 200.0}                          # passes, by suite; BUDGET for the others
RATIO = 0.80                                          # largest median ratio (condition 4)
GAPS = (1e-2, 1e-3, 1e-6, 1e-9)
UNITS = ("reads", "rows", "arithmetic", "seconds", "seconds_numpy")
BUDGET, NEED = 100.0, 0.6
TIE, TIE_SECONDS = 1e-3, math.log(1.1)
BOOT, BOOT_SEED = 10000, 20261225
B_GROUPS = 128                                        # the batches per pass of the groups are counted at this size
LAWFUL = ("mnist", "digits", "invented")              # problems outside every suite, never fresh (with those of adam/bench/drive.py); "invented": tests
COLUMNS = {"passes": 0, "loop_seconds": 1, "seconds": 1, "relative_gap": 2, "matrix_passes": 3, "updates": 4}


# ------------------------------------------------------------------ one run, one cell
def num(x):
    return INF if x is None else float(x)


def spent(point, unit, col=COLUMNS):
    def at(name):                                      # 0 for a column that the file does not have (compiled code: no matrix passes)
        i = col.get(name)
        return num(point[i]) if i is not None and i < len(point) else 0.0
    if unit == "arithmetic":
        return at("arithmetic") if "arithmetic" in col else num(point[0]) * col["per_pass"] if "per_pass" in col else math.nan
    return at("passes") + at("matrix_passes") + at("other_reads") if unit == "reads" else at("passes") if unit == "rows" else num(point[1])


def cost(run, target, unit, budget=BUDGET):
    """Cost of a run at the first point within the budget whose gap is at or below the target; infinite if there is none."""
    for q in run["points"]:
        if (spent(q, "reads", run.get("columns", COLUMNS)) if unit == "reads" and budget < INF else q[0]) > budget + 1e-9:
            break
        if q[2] is not None and num(q[2]) <= target:
            return spent(q, unit, run.get("columns", COLUMNS))
    return INF


def cut_short(run, target):
    """True for a run that was stopped, by design, at a larger gap than the target: it says nothing on this target (not run, never a failure)."""
    return str(run.get("status", "")).startswith("stopped: reached") and cost(run, target, "rows", INF) == INF


def budget_cost(run, unit, budget=BUDGET):
    """What a run would have spent at the end of the budget: its last point, extended in proportion if it stopped before."""
    q = run["points"][-1]
    if unit == "rows":
        return budget
    return spent(q, unit, run.get("columns", COLUMNS)) * (budget / q[0] if 0 < q[0] < budget else 1.0)


def by_seed(runs, value):
    """One value per seed: the median over the repetitions of a seed (timed runs)."""
    d = defaultdict(list)
    for r in runs:
        d[r["seed"]].append(value(r))
    return {s: statistics.median(v) for s, v in sorted(d.items())}


def middle(v):
    """Median, infinite unless six values of ten are finite."""
    v = list(v)
    return statistics.median(v) if v and sum(x < INF for x in v) >= NEED * len(v) - 1e-9 else INF


class Cell:
    """The runs of one method on one problem. `runs` serve every target and unit, unless `chosen[(target, unit)]` exists (tuned Adam has one
    configuration for each target and each cost). `timed`, `timed_chosen`: the same, made alone on a machine (timing.py)."""

    def __init__(self):
        self.runs, self.chosen, self.timed, self.timed_chosen, self.info, self.undecided = None, {}, None, {}, {}, set()

    def reporting(self, target, unit):
        units = ("seconds", "passes") if unit.startswith("seconds") else ("passes",)      # the choices are made for passes or for seconds (adam_star.py, UNITS)
        return next((r for f in (near, tighter) for u in units if (r := f(self.chosen, target, u))), None) or self.runs

    def alone(self, target):
        return near(self.timed_chosen, target, "seconds") or tighter(self.timed_chosen, target, "seconds") or self.timed


def near(d, target, unit):
    return next((r for (t, u), r in d.items() if u == unit and math.isclose(t, target, rel_tol=1e-6)), None)


def tighter(d, target, unit):
    """A gap for which no configuration was chosen (those of the sources): the one chosen for the nearest smaller gap."""
    t = max([t for t, u in d if u == unit and t < target], default=None)
    return d[(t, unit)] if t is not None else None


def figure(cell, target, unit, compiled=None, budget=BUDGET):
    """{"v": median cost, "k": seeds that arrive, "n": seeds, "end": cost at the end of the runs, "how": where the seconds come from ("compiled",
    "numpy", "library", "pool"), "rows": median rows / n, "seeds": cost of each seed, "undecided"}; None: not run, or not run down to this target.
    compiled: the cell of the compiled code of the method, used for the unit "seconds"."""
    if unit.startswith("seconds"):
        for c, how in ((compiled if unit == "seconds" else None, "compiled"), (cell, "numpy")):
            if c is not None and c.alone(target):
                return timed_figure(c, cell, target, how)
    if cell is None:
        return None
    runs = cell.reporting(target, unit)
    if not runs or any(cut_short(r, target) for r in runs):
        return None
    limit = INF if unit.startswith("seconds") else budget
    c = by_seed(runs, lambda r: cost(r, target, unit, limit))
    if any(v != v for v in c.values()):                # arithmetic not recorded
        return None
    return {"v": middle(c.values()), "k": sum(x < INF for x in c.values()), "n": len(c), "how": "pool", "seeds": c,
            "end": statistics.median([budget_cost(r, unit, budget) for r in runs]), "rows": middle(by_seed(runs, lambda r: cost(r, target, "rows", limit)).values()),
            "undecided": near(dict.fromkeys(cell.undecided, True), target, "seconds") is not None and unit.startswith("seconds")}


def timed_figure(cell, base, target, how):
    """Seconds measured alone: median of the repetitions, then of the seeds. When fewer than six seeds were timed, the ten reporting seeds of the
    same method decide whether it arrives; if they do and the timed ones do not, the figure is (their median passes) x (seconds per pass)."""
    timed = cell.alone(target)
    if any(cut_short(r, target) for r in timed):
        return None
    c = by_seed(timed, lambda r: cost(r, target, "seconds", INF))
    out = {"v": middle(c.values()), "k": sum(x < INF for x in c.values()), "n": len(c), "how": how, "seeds": c,
           "end": statistics.median([budget_cost(r, "seconds") for r in timed]), "rows": middle(by_seed(timed, lambda r: cost(r, target, "rows", INF)).values()),
           "undecided": near(dict.fromkeys(cell.undecided | (base.undecided if base else set()), True), target, "seconds") is not None}
    runs = base.reporting(target, "seconds") if base else None
    if len(c) >= 6 or not runs or any(cut_short(r, target) for r in runs) or max(r["points"][-1][0] for r in timed) > BUDGET + 1:
        return out                                     # last case: timed with a longer limit than the reporting runs (L-BFGS, in its favour)
    d = by_seed(runs, lambda r: cost(r, target, "rows", INF))
    out["k"], out["n"], m = sum(x < INF for x in d.values()), len(d), middle(d.values())
    if m == INF:
        out["v"] = INF
    elif out["v"] == INF:
        pace = [num(q[1]) / q[0] for q in (r["points"][-1] for r in timed) if q[0] > 0]
        out["v"], out["rows"], out["scaled"] = m * statistics.median(pace) if pace else INF, m, True
    return out


# ------------------------------------------------------------------ all the cells
class Data:
    def __init__(self, label):
        self.label, self.cells, self.meta, self.tuning, self.known, self.accuracy, self.no_clock = label, {}, {}, [], {}, {}, []

    def cell(self, problem, lam, method):
        return self.cells.setdefault((problem, lam, method), Cell())

    def methods(self, lam=None):
        return sorted({m for _, l, m in self.cells if lam in (None, l) and not m.partition(":")[0].endswith("_compiled")})

    def problems(self, suite=None, lam=None):
        return sorted({p for p, l, _ in self.cells if lam in (None, l) and suite in (None, suite_of(p))})

    def one(self, *key):
        """Figure of one method: (problem, lam, method, target, unit). Computed once."""
        if key not in self.known:
            self.known[key] = self._one(*key)
        return self.known[key]

    def _one(self, problem, lam, method, target, unit):
        base, _, track = method.partition(":")
        c, comp = self.cells.get((problem, lam, method)), self.cells.get((problem, lam, base + "_compiled" + (":" + track if track else "")))
        target = self.gap(problem, lam, target)
        if target is None:
            return None
        f = figure(c, target, unit, comp, BUDGETS.get(suite_of(problem), BUDGET))
        if f and f["how"] == "numpy" and base.startswith("sklearn_"):
            f["how"] = "library"
        return f

    def gap(self, problem, lam, target):
        """The relative gap of a target written "opt:x" or "abs"; None when the problem does not have it."""
        if not isinstance(target, str):
            return target
        f0, fref, a = self.meta.get(problem, {}).get(("f", lam), (None,) * 3)
        if f0 is None or target == "abs" and not a:
            return None
        return (a if target == "abs" else float(target[4:]) * fref) / (f0 - fref)

    def two(self, problem, lam, ours, other, target, unit):
        """The figures of a pair: in seconds, compiled code never meets numpy code (then numpy on both sides); scikit-learn has its own."""
        a, b = self.value(problem, lam, ours, target, unit), self.value(problem, lam, other, target, unit)
        if unit == "seconds" and a and b and "compiled" in (how := {a["how"], b["how"]}) and not how <= {"compiled", "library"}:
            a, b = (self.value(problem, lam, m, target, "seconds_numpy") for m in (ours, other))
        return a, b

    def value(self, problem, lam, method, target, unit):
        """Figure of a method, or of the best of several ("x,y"): the smallest median cost among those that were run."""
        got = [g for m in method.split(",") if (g := self.one(problem, lam, m, target, unit))]
        return min(got, key=lambda g: (g["v"], g["end"])) if got else None


def ridge(r):
    return r.get("lam_name") or (r["lam"] if isinstance(r.get("lam"), str) else "main")


def add_line(D, name, r, timed):
    c = D.cell(name, ridge(r), r["method"] + (":default" if r.get("track") == "default" else ""))
    runs = [x for x in r.get("runs") or [] if x.get("points")]
    if r.get("point_columns") or r.get("arithmetic_per_pass"):
        col = {k: i for i, k in enumerate(r["point_columns"])} if r.get("point_columns") else dict(COLUMNS)
        if r.get("arithmetic_per_pass"):
            col["per_pass"] = float(r["arithmetic_per_pass"])
        for x in runs:
            x["columns"] = col
    choice = r.get("choice")                           # None: the runs serve every target
    if choice:
        key = (float(choice["target"]), choice["unit"])
        (c.timed_chosen if timed else c.chosen)[key] = runs
        if r.get("undecided"):
            c.undecided.add(key)
    elif timed:
        c.timed = runs
    elif runs or c.runs is None:                       # an error line never hides runs
        c.runs = runs
    c.info.update({k: r[k] for k in ("role", "error", "seconds_per_pass", "cfg") if r.get(k)})
    if any(x.get("memory_floats") for x in runs):
        c.info["memory"] = max([x["memory_floats"] for x in runs if x.get("memory_floats")] + [c.info.get("memory", 0)])
    c.info["limited"] = c.info.get("limited", False) or any(str(x.get("status", "")).startswith("stopped: time") for x in runs)
    D.meta.setdefault(name, {}).update({k: r[k] for k in ("n", "d", "K", "disturbed", "sparse") if r.get(k)})
    if r.get("fref") is not None and r.get("f0") is not None:
        D.meta[name][("f", ridge(r))] = (r["f0"], r["fref"], r.get("abs_target"))


def suite_of(problem):
    return problem.split("_")[0]                       # cc18, cc18rms, promise, ...: a setting is a suite of its own here


def locked():
    """None when results on fresh problems may be read, else the reason (the lock of the design, Section 10; adam/tools/get_data.py)."""
    import get_data
    return get_data.frozen_problem()


class Lock:
    """Refuses a fresh problem while the method is not frozen. A problem whose status is unknown is fresh."""

    def __init__(self):
        import drive
        self.status, self.open = {k: v["status"] for k, v in tasks().items()}, None
        self.opened = set(drive.HELD_OUT + drive.SEEN)

    def check(self, name):
        s = self.status.get(name) or ("opened" if name in self.opened or suite_of(name) in LAWFUL else "fresh")
        if s != "opened" and not self.open:
            why = locked()
            if why:
                raise PermissionError(f"{name}: result of a fresh problem, not read: {why}")
            self.open = True


def lines_of(f):
    """The JSON lines of a file, compressed or not; a line cut by the end of a job is skipped."""
    for t in (gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()).splitlines():
        try:
            yield json.loads(t)
        except json.JSONDecodeError:
            continue


def one_clock(lines):
    """The timed lines of one problem and ridge, put on the clock of its main line. Returns (lines to use, numbers of the lines left out: our method is not in them)."""
    ours, base = OURS.partition(":")[0], min(lines, key=lambda r: (r.get("kind", "main") != "main", r.get("line", 0))).get("line", 0)

    def clock(number, method):
        """{(seed, passes): seconds} of our method in a line."""
        return {(x["seed"], round(q[0], 6)): num(q[1]) for r in lines if r.get("line", 0) == number and r["method"] == method for x in r["runs"] for q in x["points"] if q[0] > 0}
    out, lost = [r for r in lines if r.get("line", 0) == base], []
    for k in sorted({r.get("line", 0) for r in lines} - {base}):
        for method in (ours, ours + "_compiled"):
            a, b = clock(base, method), clock(k, method)
            f = [a[x] / b[x] for x in a if x in b and 0 < b[x] < INF]
            if f:
                break
        if not f:
            lost.append(k)
            continue
        f = statistics.median(f)
        for r in lines:
            if r.get("line", 0) == k and r["method"].replace("_compiled", "") != ours:
                out.append(dict(r, runs=[dict(x, points=[[q[0], num(q[1]) * f, *q[2:]] for q in x["points"]]) for x in r["runs"]]))
    return out, lost


def read_results(folder):
    """The JSON lines of adam/recognized/README.md, Section 4, and the tuning runs of adam_star.py (kept as they are)."""
    where = Path(folder).resolve()
    D, L, timed, last = Data(str(where.relative_to(ROOT)) if ROOT in where.parents else where.name), Lock(), defaultdict(list), {}
    for f in sorted(Path(folder).glob("*/*.jsonl*")):
        if f.parent.name in ("ref", "plan"):
            continue
        for r in lines_of(f):
            L.check(r["problem"])
            if r.get("method") == "pace":              # seconds measured before the tuning (blocks.py)
                continue
            if bool(r.get("timed")) or f.parent.name == "timing":
                timed[(r["problem"], ridge(r))].append(r)
            else:                                      # the last line of a key counts, an error never hides a result
                c = r.get("choice")
                k = (r["problem"], ridge(r), r["method"], r.get("track"), tuple(r.get("seeds") or ()), (c["target"], c["unit"]) if c else None)
                if k not in last or "error" not in r:
                    last[k] = r
    whole = {}
    for (p, lam, m, track, seeds_, choice), r in last.items():
        if m == "adam_accuracy":                       # suite G without a ridge: no curve
            if "error" not in r:
                D.accuracy.setdefault(p, {})[track] = (r["accuracy"], r.get("at_edge"))
            continue
        if seeds_:                                     # seeds run in several jobs: one line again
            old = whole.get((p, lam, m, track, choice))
            r = dict(r, runs=(old["runs"] if old else []) + (r.get("runs") or []))
        whole[(p, lam, m, track, choice)] = r
    for r in whole.values():
        add_line(D, r["problem"], r, timed=False)
        a = [x["train_accuracy"] for x in r.get("runs") or [] if x.get("train_accuracy") is not None]
        if a and r["method"] == OURS.partition(":")[0]:
            D.accuracy.setdefault(r["problem"], {})["ours"] = (statistics.mean(a), None)
    for (p, lam), v in timed.items():
        use, lost = one_clock(v)
        D.no_clock += [f"{p} {lam} line {k}" for k in lost]
        for r in use:
            add_line(D, p, r, timed=True)
    for f in sorted(Path(folder).glob("*/adam_star_random*.tuning.gz")):
        for r in map(json.loads, gzip.open(f, "rt")):
            L.check(r["problem"])
            D.tuning.append(r)
    return D


def read_bench(evaluator=None, stage="A", root=ROOT):
    """The cells of the study (adam/bench/README.md, Section 5): development data, used to test this file. Their seconds come from pools."""
    import drive
    global _TASKS
    _TASKS = {}                                        # these problems belong to no recognized suite
    D = Data(f"development data, stage {stage}")
    for tree in [root] + [Path(t).expanduser() for t in str(evaluator or "").split(",") if t]:
        for ds, lam in drive.STAGES[stage]:
            if ds in drive.APART or ds in drive.FRESH:
                continue
            for f in sorted((Path(tree) / "adam/results/bench/scaled" / lam / ds).glob("*.json")):
                if f.name.startswith("_") or "__b" in f.name:
                    continue
                j = json.loads(f.read_text())
                for track in ("tuned", "default"):
                    if j.get(track) and len(j[track].get("runs", [])) == 10:
                        add_line(D, ds, dict(j, runs=j[track]["runs"], track=track, lam=lam), timed=False)
    return D


# ------------------------------------------------------------------ problems, families, groups
_TASKS = None


def tasks():
    """{name: task} of all the suite modules that can be read (problems.py, registry)."""
    global _TASKS
    if _TASKS is None:
        import problems
        _TASKS = {k: t for k, (_, t) in problems.registry().items()}
    return _TASKS


def expected():
    """The problems that decide: every task of the suite but those whose raw data the study had opened (design, Section 1)."""
    return sorted(p for p, t in tasks().items() if suite_of(p) == "cc18" and t["status"] == "fresh")


def family(problem):
    return (tasks().get(problem) or {}).get("family") or problem


def title(problem):
    return (tasks().get(problem) or {}).get("title") or problem


def size(D, problem):
    m = dict((tasks().get(problem) or {}).get("expected") or {})
    m.update(D.meta.get(problem, {}))
    return m.get("n"), m.get("d"), m.get("K")


DECIDED = {"cost ratio": ("low", "middle", "high"), "difficulty": ("up to 20", "21 to 60", "more than 60")}      # Section 7: the two groupings that decide
DESCRIBED = {"n/D": ("below 10", "10 to 100", "above 100"), "batches per pass": ("fewer than 10", "10 to 78", "more than 78"), "classes": ("two", "more than two"),
             "D": ("up to 1024", "above 1024"), "data": ("dense", "sparse")}


def groups(D, problem, lam="main"):
    """{grouping: class} of a problem. Cost ratio: sizes.cost_ratio, from n, d, K and the batch of the source. Difficulty: updates of the default L-BFGS run to 1e-6; more than
    60 when it does not arrive in its 100 passes. For suite A, the described groups come from the table of the suite (cc18.groups)."""
    import sizes
    out, t = {}, tasks().get(problem) or {}
    c = D.cells.get((problem, lam, "lbfgs:default")) or D.cells.get((problem, lam, "lbfgs"))
    if c and c.runs:
        k = middle(next((q[4] for q in r["points"] if num(q[2]) <= 1e-6), INF) for r in c.runs)
        out["difficulty"] = DECIDED["difficulty"][(k > 20) + (k > 60)]
    e = t.get("expected") or {}
    n, d, K = (e["n"], e["d"], e["K"]) if e.get("n") and e.get("d") and e.get("K") else size(D, problem)
    sparse = D.meta.get(problem, {}).get("sparse")
    if n and d and K:
        D_, m = (K - 1) * d, -(-n // B_GROUPS)
        out["cost ratio"] = sizes.cost_ratio(n, d, K, t.get("b") or B_GROUPS, n * (e.get("nnz_row") or 150) if sparse else None)[1]
        out.update({"n/D": DESCRIBED["n/D"][(n / D_ >= 10) + (n / D_ > 100)], "batches per pass": DESCRIBED["batches per pass"][(m >= 10) + (m > 78)],
                    "classes": DESCRIBED["classes"][K > 2], "D": DESCRIBED["D"][D_ > 1024]})
    if suite_of(problem) in ("cc18", "cc18rms") and t:
        import cc18
        out.update(cc18.groups(problem))
    out["data"] = "sparse" if sparse else "dense"
    return out


# ------------------------------------------------------------------ tests
def sign_p(w, l):
    """Exact two-sided sign test (ties left out)."""
    n = w + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(w, l), n + 1)) / 2 ** n) if n else 1.0


def threshold(n, level=LEVEL):
    """Smallest number of wins out of n whose exact two-sided probability is below the level; None if there is none."""
    return next((w for w in range(n // 2 + 1, n + 1) if sign_p(w, n - w) < level), None)


def signed_ranks(x):
    """(exact two-sided p, side): x = log ratios, infinite allowed. Side -1: mostly negative (ours smaller)."""
    x = np.array([v for v in x if v != 0.0])
    if not len(x):
        return 1.0, 0
    r = np.rint(2 * rankdata(np.abs(x))).astype(int)   # twice the mid-ranks: integers
    law = np.zeros(r.sum() + 1)
    law[0] = 1.0
    for k in r:                                        # law of the sum of the ranks of the positive values under random signs
        law[k:] = (law[k:] + law[:-k]) / 2
        law[:k] /= 2
    w = r[x > 0].sum()
    low, high = law[:w + 1].sum(), law[w:].sum()
    return float(min(1.0, 2 * min(low, high))), int(np.sign(2 * w - r.sum()))


def holm(ps):
    """Adjusted probabilities (Holm 1979), in the order given."""
    order, out, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        out[i] = run
    return out


def interval(parts):
    """Geometric mean of ratios and its bootstrap interval; parts: lists of log ratios, each list drawn as a whole."""
    parts = [p for p in parts if p]
    if not parts:
        return None, None, None
    s, k = np.array([sum(p) for p in parts]), np.array([len(p) for p in parts])
    i = np.random.default_rng(BOOT_SEED).integers(len(parts), size=(BOOT, len(parts)))
    lo, hi = np.percentile(s[i].sum(1) / k[i].sum(1), [2.5, 97.5])
    return tuple(float(math.exp(v)) for v in (s.sum() / k.sum(), lo, hi))


def between(v, share):
    """Quantile by linear interpolation of a list that may hold infinite values."""
    v = sorted(v)
    h = share * (len(v) - 1)
    a, b = v[int(h)], v[min(int(h) + 1, len(v) - 1)]
    return a if a == b or h == int(h) else 0.0 if a == -b else a if a == -INF else b if b == INF else a + (h - int(h)) * (b - a)


def exp(x):
    return 0.0 if x == -INF else INF if x == INF else math.exp(x)


# ------------------------------------------------------------------ comparison of two methods
def log_ratio(a, b):
    """log(a / b); 0 when both fail or when the two agree to the digits that are stored."""
    if a == INF or b == INF:
        return 0.0 if a == b else INF if a == INF else -INF
    r = math.log(a / b)
    return 0.0 if abs(r) <= TIE else r


def charged(r):
    """The log ratio when the side that fails is charged the end of its runs (convention "budget")."""
    if r["a"] == INF and r["b"] < INF and 0 < r["a_end"] < INF and not r.get("forfeit"):
        return max(0.0, math.log(r["a_end"] / r["b"]))
    if r["b"] == INF and r["a"] < INF and r["b_end"] > 0:                # end 0: diverged at once, nothing to charge: stays infinite
        return min(0.0, math.log(r["a"] / r["b_end"]))
    return r["x"]


def summary(rows, margin=0.0):
    """Counts and tests of a list of rows {"problem", "family", "a", "b", "a_end", "b_end", "x" (log ratio)}. margin: smaller log ratios are ties."""
    x = [r["x"] for r in rows]
    raw = [math.log(r["a"] / r["b"]) if r["a"] < INF and r["b"] < INF else None for r in rows]
    fam = defaultdict(list)
    for r, g in zip(rows, raw):
        fam[r["family"]].append((r["x"], g, charged(r)))
    fx, fb = ([between([p[i] for p in v], 0.5) for v in fam.values()] for i in (0, 2))
    win, loss = (lambda v: v < -margin), (lambda v: v > margin)
    w, l = sum(map(win, x)), sum(map(loss, x))
    both = [v for v in raw if v is not None]
    worst = sorted((r for r in rows if r["x"] > 0), key=lambda r: -r["x"])[:5]
    return {"n": len(rows), "win": w, "loss": l, "tie": len(rows) - w - l, "both_fail": sum(r["a"] == INF == r["b"] for r in rows),
            "win_alone": sum(win(v) and r["b"] == INF for r, v in zip(rows, x)), "a_arrives": sum(r["a"] < INF for r in rows),
            "b_arrives": sum(r["b"] < INF for r in rows), "both_arrive": len(both), "undecided": sum(bool(r.get("undecided")) for r in rows),
            "lost25": sum(v > math.log(1.25) for v in x), "lost2": sum(v > math.log(2) for v in x), "worst": [(r["problem"], exp(r["x"])) for r in worst],
            "quartiles": tuple(exp(between(x, q)) for q in (0.25, 0.5, 0.75)) if x else None, "sign_p": sign_p(w, l),
            "families": len(fam), "family_win": sum(map(win, fx)), "family_loss": sum(map(loss, fx)),
            "wilcoxon": {"extreme": signed_ranks(fx), "budget": signed_ranks(fb)}, "wilcoxon_tasks": signed_ranks(x),
            "mean": interval([[v] for v in both]), "mean_family": interval([[g for _, g, _ in p if g is not None] for p in fam.values()]),
            "range": (math.exp(min(both)), math.exp(max(both))) if both else None}


def compare(D, ours, other, target, unit, problems, lam="main"):
    """Every figure of a pair of methods at a target and in a unit, with the groups."""
    rows, missing, how, notes = [], [], set(), defaultdict(list)
    margin = TIE_SECONDS if unit.startswith("seconds") else 0.0
    every = (ours + "," + other).split(",")
    for p in problems:
        a, b = D.two(p, lam, ours, other, target, unit)
        forfeit = a is None and p in FORFEIT
        if (a is None and not forfeit) or (b is None and not forfeit):
            missing.append(p)
            continue
        a, b = a or {"v": INF, "end": INF, "k": 0, "n": 10, "rows": INF}, b or {"v": INF, "end": INF, "k": 0, "n": 10, "rows": INF}
        how |= {g["how"] for g in (a, b) if "how" in g}
        notes["lost without a run"] += [p] if forfeit else []
        notes["an arm is missing"] += [p] if not forfeit and len(every) > 2 and any(D.one(p, lam, m, target, unit) is None for m in every) else []
        notes["time limit of suite.py"] += [p] if any(D.cells[(p, lam, m)].info.get("limited") for m in every if (p, lam, m) in D.cells) else []
        notes["machine disturbed"] += [p] if margin and D.meta.get(p, {}).get("disturbed") else []
        notes["seconds = passes x pace"] += [p] if a.get("scaled") or b.get("scaled") else []
        u = bool(b.get("undecided")) and b["v"] == INF and a["v"] < INF
        rows.append({"problem": p, "family": family(p), "groups": groups(D, p, lam), "a": a["v"], "b": b["v"], "a_end": a["end"], "b_end": b["end"], "forfeit": forfeit,
                     "ka": (a["k"], a["n"]), "kb": (b["k"], b["n"]), "undecided": u, "x": INF if forfeit else 0.0 if u else log_ratio(a["v"], b["v"]),
                     "break_even": break_even(a, b, size(D, p)[0]) if margin else None})
    out = summary(rows, margin)
    out.update(target=target, unit=unit, rows=rows, missing=missing, how=how, notes={k: v for k, v in notes.items() if v}, without=summary([r for r in rows if r["groups"].get("D") != "above 1024"], margin),
               groups={(g, c): summary([r for r in rows if r["groups"].get(g) == c], margin) for s in (DECIDED, DESCRIBED) for g, cs in s.items() for c in cs},
               fail_seeds=tuple(sum(r[k][1] - r[k][0] for r in rows) for k in ("ka", "kb")))
    return out


def break_even(a, b, n):
    """Cost of fetching a row, in microseconds, above which ours is the faster one (Section 7): 0 if it already is, infinite if it never is."""
    if n is None or a["v"] == INF:
        return INF
    if b["v"] == INF or a["v"] <= b["v"]:
        return 0.0
    rows = (b["rows"] - a["rows"]) * n
    return 1e6 * (a["v"] - b["v"]) / rows if rows > 0 else INF


def seeds(D, ours, other, problem, target, unit, lam="main"):
    """Paired information over the seeds of one problem: the same seed on both sides. Ten seeds: the sign probability is at least 0.002."""
    a, b = (D.value(problem, lam, m, target, unit) for m in (ours, other))
    x = [log_ratio(a["seeds"][s], b["seeds"][s]) for s in a["seeds"] if s in b["seeds"]] if a and b else []
    w, l = sum(v < 0 for v in x), sum(v > 0 for v in x)
    ok = sorted(math.exp(v) for v in x if abs(v) < INF)
    return {"pairs": len(x), "win": w, "loss": l, "tie": len(x) - w - l, "sign_p": sign_p(w, l), "wilcoxon": signed_ranks(x)[0],
            "ratio": (statistics.median(ok), ok[0], ok[-1]) if ok else None}


def first_of_all(D, ours, others, target, unit, problems, lam="main"):
    """(problems where ours is the first, median ratio to the best other method, problems compared): an oracle, no single method does it (8.4)."""
    r = compare(D, ours, ",".join(others), target, unit, problems, lam)
    return r["win"], r["quartiles"][1] if r["quartiles"] else None, r["n"]


# ------------------------------------------------------------------ profiles
def costs(D, methods, target, unit, problems, lam="main"):
    """Array problems x methods of costs (infinite: does not arrive or not run)."""
    v = [[D.value(p, lam, m, target, unit) for m in methods] for p in problems]
    return np.array([[c["v"] if c else INF for c in r] for r in v]).reshape(len(problems), len(methods))


def performance(T):
    """Dolan and More, Benchmarking optimization software with performance profiles, Math. Program. 91 (2002) 201-213: ratio of each cost to the
    smallest one of the problem (infinite for a failure; a problem that no method solves stays in the denominator)."""
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(T), T / T.min(1, keepdims=True), INF)


def share(values, at):
    """Share of the problems whose value is at most each of `at` (More and Wild, SIAM J. Optim. 20 (2009) 172-191, for costs)."""
    v = sorted(x for x in values if x < INF)
    return [bisect.bisect_right(v, t * (1 + 1e-12)) / len(values) for t in at]


# ------------------------------------------------------------------ price of tuning (8.2)
def price(trials, ours):
    """trials: [(cost at which a trial reaches the gap or infinite, cost spent by the trial)]. Smallest number k of trials drawn without replacement whose
    expected best is at most `ours`, a set of trials that all fail being charged the largest cost spent; and the expected total cost of k trials."""
    v = sorted(c if c < INF else max(s for _, s in trials) for c, s in trials)
    n = len(v)
    for k in range(1, n + 1):                          # P(best = v[i]) = C(n-1-i, k-1) / C(n, k)
        if sum(comb(n - 1 - i, k - 1) * v[i] for i in range(n - k + 1)) / comb(n, k) <= ours:
            return k, k * sum(s for _, s in trials) / n
    return None, sum(s for _, s in trials)


def tuning_prices(D, ours, target, problems, lam="main", unit="reads"):
    """{problem: (k, total cost of the k trials, cost of ours)} from the draws of adam_star_random (hits = passes to each target: [average][seed][target]; adam_star.py). Unit "reads",
    or "seconds": passes x the seconds per pass of the batch size of the trial, plus the preparation of the data, by the same kind of code as ours (compiled when the file of tuning
    runs gives compiled seconds, numpy otherwise). k None: more than all the draws."""
    out = {}
    for r in D.tuning:
        if r["problem"] not in problems or r["lam_name"] != lam or r["arm"] != "random":
            continue
        compiled = isinstance(next(iter(r["spp"].values())), dict)            # {precision: [seconds per pass, seconds of preparation]}; before: seconds per pass, numpy
        a = D.value(r["problem"], lam, ours, target, unit if unit == "reads" else "seconds" if compiled else "seconds_numpy")
        if not a or unit != "reads" and compiled != (a["how"] == "compiled"):
            continue
        t = next(i for i, x in enumerate(r["targets"]) if math.isclose(x, target, rel_tol=1e-6))

        def cost(i, passes):
            if unit == "reads" or passes == INF:
                return passes
            v = r["spp"][f"{r['cfgs'][i]['b']}:{r['cfgs'][i]['lazy']}"]
            return min(x * passes + z for x, z in (v.values() if compiled else [(v, 0.0)]))
        hits = [(i, min(statistics.median([num(s[t]) for s in avg[:2]]) for avg in h)) for i, h, _ in r["runs"]]              # the two seeds of the first stage
        out[r["problem"]] = (*price([(cost(i, h), cost(i, min(h, BUDGET))) for i, h in hits], a["v"]), a["v"])
    return out


def memory(D, ours, adam, problems, lam="main"):
    """[(problem, numbers kept by ours, by Adam, numbers of the data)] beyond the data and the iterate: ours as recorded by its run, Adam 2 K d, 3 K d with an average."""
    out = []
    for p in problems:
        c, (n, d, K) = D.cells.get((p, lam, ours)), size(D, p)
        cs = [D.cells.get((p, lam, m)) for m in adam.split(",")]
        if c and c.info.get("memory") and any(cs) and n:
            out.append((p, c.info["memory"], 3 * K * d if any((x.info.get("cfg") or {}).get("avg", "none") != "none" for x in cs if x) else 2 * K * d, n * d))
    return out


# ------------------------------------------------------------------ held-out rows (design, Section 9)
HELD_TOL = 0.005                                       # half a point of accuracy


def held_runs(D, problem, lam, methods):
    """{method: [[reads, passes, gap, error rate], ...] per run} for the runs that carry held-out figures (suite.py, field "held": passes, loss, error)."""
    out = {}
    for m in methods:
        c = D.cells.get((problem, lam, m)) or Cell()
        for r in (c.runs or []) + [x for v in c.chosen.values() for x in v]:
            at = {round(q[0], 4): q for q in r["points"]}
            h = [[spent(q, "reads", r.get("columns", COLUMNS)), q[0], num(q[2]), num(e[2])] for e in r.get("held") or [] if (q := at.get(round(e[0], 4)))]
            if h:
                out.setdefault(m, []).append(h)
    return out


def settled(runs):
    """{method: (reads, passes, gap)} from which the error rate on the held-out rows stays within HELD_TOL of its final value: the median error at the
    last point of the method that ends with the smallest gap. Median over the runs; infinite reads and gap 0 if it never settles."""
    if not runs:
        return {}
    end = min(runs, key=lambda m: statistics.median([h[-1][2] for h in runs[m]]))
    final, out = statistics.median([h[-1][3] for h in runs[end]]), {}
    for m, hs in runs.items():
        at = []
        for h in hs:
            i = len(h)
            while i and abs(h[i - 1][3] - final) <= HELD_TOL + 1e-12:
                i -= 1
            at.append(h[i][:3] if i < len(h) else (INF, INF, 0.0))
        out[m] = tuple(statistics.median(v) for v in zip(*at))
    return out


def pace(D, problem, lam, method):
    """Seconds per pass of a method, measured alone (compiled first), else None."""
    base, _, track = method.partition(":")
    for m in (base + "_compiled" + (":" + track if track else ""), method):
        c = D.cells.get((problem, lam, m))
        runs = c and (c.timed or next(iter(c.timed_chosen.values()), None))
        if runs:
            return statistics.median([num(r["points"][-1][1]) / r["points"][-1][0] for r in runs if r["points"][-1][0] > 0] or [INF])
    return None


# ------------------------------------------------------------------ verdict
def judge(rs):
    """Section 6. Adds "conditions" (four booleans, for ours) and "state": "better" (all four), "worse" (all four with the roles exchanged) or "open"."""
    s = holm([r["sign_p"] for r in rs])
    for r, h in zip(rs, s):
        p, side = r["wilcoxon"]["extreme"]
        m = r["quartiles"][1] if r["quartiles"] else 1.0
        r["sign_holm"], r["need"], r["family_need"] = h, threshold(r["n"]), threshold(r["families"])

        def four(win, family_win, sign, ratio):
            return (r["need"] is not None and win >= r["need"], r["family_need"] is not None and family_win >= r["family_need"],
                    p < LEVEL and side == sign, ratio <= RATIO)
        r["conditions"] = four(r["win"], r["family_win"], -1, m)
        other = four(r["loss"], r["family_loss"], 1, 1 / m if m else INF)
        r["state"] = "better" if all(r["conditions"]) else "worse" if all(other) else "open"
    cells = [r["groups"][(g, c)] for r in rs for g in DECIDED for c in DECIDED[g]]       # 24 combinations, empty groups included (probability 1)
    for v, q in zip(cells, holm([v["sign_p"] for v in cells])):
        v["holm"], v["state"] = q, "open" if q >= 0.05 else "better" if v["win"] > v["loss"] else "worse"
    return rs


def primary(D, ours=OURS, adam=ADAM, problems=None, lam=PRIMARY_LAM, unit="seconds"):
    """The four tests; unit="seconds_numpy": the same with the numpy seconds."""
    return judge([compare(D, ours, adam, t, unit if u == "seconds" else u, problems, lam) for t, u in PRIMARY])


def g_(x):
    return x if isinstance(x, str) else f"{x:g}"


def join(gaps):
    return " and ".join(map(g_, gaps))


def sentences(rs, numpy_rs=None, arithmetic=None, standard=None, second=(), count=PRIMARY_N, families=PRIMARY_FAMILIES, scope="ridge 1/n, centred columns"):
    """(sentences allowed by Section 6, remarks that go with them, "what is missing").
    rs: the four tests; numpy_rs: the same in numpy seconds; arithmetic: {gap: comparison in arithmetic}; standard: {gap: comparison of ours with the best
    standard solver, in seconds}; second: [(words, four tests)] of the second scaling and of the second ridge."""
    missing, remarks, S = [], [], {(r["target"], r["unit"]): r for r in rs}
    for r in rs:
        w = f"gap {g_(r['target'])}, {r['unit']}"
        if r["n"] != count or r["missing"]:
            missing.append(f"{w}: {r['n']} problems of {count}")
        if r["families"] != families and r["n"] == count:
            missing.append(f"{w}: {r['families']} families, {families} registered")
        if r["unit"] == "seconds" and r["how"] != {"compiled"}:
            missing.append(f"{w}: seconds from {', '.join(sorted(r['how'])) or 'nowhere'}, not from the compiled code measured alone")
        for k, v in r["notes"].items():
            (missing if k == "an arm is missing" else remarks).append(f"{w}: {k}: {', '.join(v)}")
        remarks.append(f"{w}: {r['win']} won, {r['loss']} lost, {r['tie']} tied of {r['n']}: {r['state']}; without the tasks with D > 1024: {r['without']['win']} of {r['without']['n']}")
    if missing:
        return ["No sentence is allowed: the test is not complete."], remarks, missing
    good = {u: [t for t in (1e-3, 1e-6) if S[(t, u)]["state"] == "better"] for u in ("reads", "seconds")}
    bad = {u: [t for t in (1e-3, 1e-6) if S[(t, u)]["state"] == "worse"] for u in ("reads", "seconds")}
    out = []
    prefix = ""
    if numpy_rs and good["seconds"]:
        other = [r for r in numpy_rs if r["unit"] == "seconds_numpy" and r["target"] in good["seconds"] and r["state"] != "better"]
        if other:
            prefix = "in compiled code (in numpy: " + ", ".join(f"{r['win']} won and {r['loss']} lost of {r['n']} at {g_(r['target'])}" for r in other) + ") "
    if len(good["reads"]) == len(good["seconds"]) == 2:
        out.append(prefix + "more efficient than tuned Adam on this suite")
    else:
        if good["reads"]:
            t = "reads the data fewer times than tuned Adam to a gap of " + join(good["reads"])
            for g in good["reads"]:
                q = (arithmetic or {}).get(g)
                if q and q["n"] == count:
                    more = q["loss"] >= q["win"]
                    t += f", with {'more' if more else 'less'} arithmetic on {q['loss'] if more else q['win']} of {q['n']} tasks at {g_(g)}"
                else:
                    missing.append(f"arithmetic at {g_(g)}: needed by the sentence on reads")
            out.append(t + (", and is not faster" if not good["seconds"] else ""))
        if good["seconds"]:
            t = prefix + "faster than tuned Adam to a gap of " + join(good["seconds"])
            for g in good["seconds"]:
                q = (standard or {}).get(g)
                if q and q["n"] == count:
                    t += f"; at {g_(g)} a standard solver (L-BFGS, Newton, SAGA) is faster than our method on {q['loss']} of {q['n']} tasks"
                else:
                    missing.append(f"standard solvers at {g_(g)}: needed by the sentence on seconds")
            out.append(t)
    for u, w in (("reads", "in reads of the data"), ("seconds", "in seconds")):
        if bad[u]:
            out.append(f"tuned Adam is better {w} to a gap of {join(bad[u])}")
        rest = [t for t in (1e-3, 1e-6) if t not in good[u] + bad[u]]
        if rest and (len(rest) == 2 or not good[u]):
            out.append(f"no difference shown {w} at a gap of {join(rest)}")
        elif rest:
            out.append(f"{w}, no difference shown at {join(rest)}")
    words = [w for w, q in second if any(a["n"] == b["n"] and a["state"] != b["state"] for a, b in zip(rs, q))]
    tail = " [softmax regression, linear in its parameters; " + scope + "]" + "".join(f" ({w} only: a verdict changes in the second setting)" for w in words)
    if missing:
        return ["No sentence is allowed yet: a figure that it must contain is missing."], remarks, missing
    out = [s[0].upper() + s[1:] + tail + "." for s in out]
    for r in rs:
        for (g, c), v in r["groups"].items():
            if v.get("state", "open") != "open" and v["state"] != r["state"]:
                out.append(f"Gap {g_(r['target'])}, {r['unit']}: {'our method' if v['state'] == 'better' else 'tuned Adam'} is better in the declared group "
                           f"{g} {c} ({v['win']} won, {v['loss']} lost of {v['n']}).")
    return out, remarks, missing


def everything(D, ours, adam, problems, lam, count=PRIMARY_N, families=PRIMARY_FAMILIES, decides=True):
    """All that the verdict needs: {"rs", "numpy", "arithmetic", "standard", "sentences", "remarks", "missing"}."""
    rs, npy = primary(D, ours, adam, problems, lam), primary(D, ours, adam, problems, lam, "seconds_numpy")
    ar = {t: compare(D, ours, adam, t, "arithmetic", problems, lam) for t in (1e-3, 1e-6)}
    lib = [m for m in D.methods(lam) if m.startswith("sklearn_")]
    st = {t: compare(D, ours, ",".join(lib), t, "seconds", problems, lam) for t in (1e-3, 1e-6)} if lib else {}
    for q in st.values():
        q["notes"].pop("an arm is missing", None)      # the best of those that exist for the problem
    second = [(w, primary(D, ours, adam, P, l)) for s, l, w in SECOND if decides and (P := [q for q in (f"{s}_{p.partition('_')[2]}" for p in problems) if q in set(D.problems(s, l))])]
    text, remarks, missing = sentences(rs, npy, ar, st, second, count, families)
    small = [p for p in problems if groups(D, p, lam).get("D") != "above 1024"]
    return {"rs": rs, "small": primary(D, ours, adam, small, lam), "numpy": npy, "arithmetic": ar, "standard": st, "second": second, "sentences": text, "remarks": remarks, "missing": missing}


# ------------------------------------------------------------------ text output
def fmt(x):
    return "--" if x is None else "inf" if x == INF else f"{x:.3g}"


def brief(r):
    """One line."""
    q = r["quartiles"] or (None,) * 3
    return (f"gap {g_(r['target'])}, {r['unit']}: {r['win']} won ({r['win_alone']} where the other fails), {r['loss']} lost, {r['tie']} tied of {r['n']}; families {r['family_win']} of {r['families']}; "
            f"Wilcoxon p {r['wilcoxon']['extreme'][0]:.2g}; quartiles of the ratio {', '.join(map(fmt, q))}" + (f" -> {r['state']}" if "state" in r else "")
            + (f"; seconds: {', '.join(sorted(r['how']))}" if r["unit"].startswith("seconds") else "") + (f"; NOT RUN: {len(r['missing'])}" if r["missing"] else ""))


def show(r):
    w, q = r["wilcoxon"], r["quartiles"] or (None,) * 3
    L = [f"gap {g_(r['target'])}, {r['unit']}: {r['win']} won ({r['win_alone']} where the other fails), {r['loss']} lost, {r['tie']} tied ({r['both_fail']} both failing, "
         f"{r['undecided']} undecided) of {r['n']}; lost by more than 1.25: {r['lost25']}, by more than 2: {r['lost2']}; sign p {r['sign_p']:.3g}",
         f"   families: {r['family_win']} won, {r['family_loss']} lost of {r['families']}; Wilcoxon on them p {w['extreme'][0]:.3g} (failure = largest rank), "
         f"{w['budget'][0]:.3g} (failure = budget)",
         f"   ratio ours / other: quartiles {', '.join(map(fmt, q))}; where both arrive ({r['both_arrive']}): geometric mean {fmt(r['mean'][0])} [{fmt(r['mean'][1])}, "
         f"{fmt(r['mean'][2])}], by families [{fmt(r['mean_family'][1])}, {fmt(r['mean_family'][2])}]" + (f", range {fmt(r['range'][0])} to {fmt(r['range'][1])}" if r["range"] else ""),
         f"   worst: {', '.join(f'{title(p)} {fmt(v)}' for p, v in r['worst']) or 'none lost'}; failing seeds {r['fail_seeds'][0]} / {r['fail_seeds'][1]}"
         + (f"; seconds: {', '.join(sorted(r['how']))}" if r["unit"].startswith("seconds") else "") + (f"; NOT RUN: {', '.join(r['missing'])}" if r["missing"] else "")]
    if "state" in r:
        L.append(f"   conditions: {r['need']} tasks, {r['family_need']} families, Wilcoxon, median ratio at most {RATIO}: {', '.join('yes' if c else 'no' for c in r['conditions'])}"
                 f" -> {r['state'].upper()} (Holm-corrected sign p {r['sign_holm']:.3g})")
    L.append("   groups (won-lost-tied): " + "; ".join(
        f"{g} {c} {v['win']}-{v['loss']}-{v['tie']}" + (f" {v['state']}" if v.get("state", "open") != "open" else "") for (g, c), v in r["groups"].items() if v["n"]))
    if r["unit"].startswith("seconds") and r["rows"]:
        L.append("   break-even cost of a row below 1, 10, 100 microseconds: " + ", ".join(f"{s:.0%}" for s in share([x["break_even"] for x in r["rows"]], (1, 10, 100))))
    return "\n".join(L)


SUITE_NAMES = {"cc18": "A. OpenML-CC18", "cc18rms": "A. OpenML-CC18, second scaling", "promise": "B. PROMISE", "imdb": "C. IMDB word counts (Adam's paper)", "senteval": "D. SentEval",
               "libsvm": "E. list of Amendment 8", "bopt": "F. Benchopt, raw columns", "bopts": "F. Benchopt, scaled columns", "dad": "G. problems of D-Adaptation, with a ridge"}
SUITE_TARGETS = {"promise": ("abs",), "bopt": ("opt:0.0001", "opt:1e-06", "opt:1e-10"), "bopts": ("opt:0.0001", "opt:1e-06", "opt:1e-10")}      # those of the sources, added to 1e-3 and 1e-6


def report(D, ours, adam, P, lam, count, families, rehearsal):
    """Every figure of the design in one text."""
    def title_(t):
        print("\n" + t + "\n" + "-" * len(t))
    V = everything(D, ours, adam, P, lam, count, families)
    title_("What decides (Section 6)" + (": REHEARSAL on opened problems, nothing may be concluded" if rehearsal else ""))
    print(*[show(r) for r in V["rs"]], sep="\n")
    print("\nWhat Section 6 of the design allows" + (" (rehearsal: the program chooses a sentence, it means nothing)" if rehearsal else "") + ":",
          *["  " + s for s in V["sentences"]], *["  missing: " + s for s in V["missing"]], *["  remark: " + s for s in V["remarks"]], sep="\n")
    title_("Printed with it: gap 1e-2, arithmetic, seconds in numpy")
    for t, u in ((1e-2, "reads"), (1e-2, "seconds")):
        print(brief(compare(D, ours, adam, t, u, P, lam)))
    print(*[brief(r) for r in V["arithmetic"].values()], *[brief(r) for r in V["numpy"] if r["unit"] == "seconds_numpy"], sep="\n")
    title_("The four tests without the tasks with D > 1024")
    print(*[brief(r) for r in V["small"]], sep="\n")
    for (s, l, w), (_, rs) in zip([x for x in SECOND if any(x[2] == v[0] for v in V["second"])], V["second"]):
        title_(f"The four tests on {s}, ridge {l} (a change of verdict adds the words: {w})")
        print(*[brief(r) for r in rs], sep="\n")
    title_("Standard solvers, best of those that exist for the task (8.3)")
    print(*[brief(r) for r in V["standard"].values()] or ["not timed"], sep="\n")
    every = [m for m in D.methods(lam) if not m.startswith(("sklearn_", "adam_")) and m.partition(":")[0] != ours.partition(":")[0]]
    title_("Published methods (8.4), numpy on both sides")
    for t, u in ((t, u) for t in (1e-3, 1e-6) for u in ("reads", "seconds_numpy")):
        if every:
            win, med, n = first_of_all(D, ours, every, t, u, P, lam)
            print(f"gap {g_(t)}, {u}: ours is the first on {win} of {n} tasks; median ratio to the best of the {len(every)} others {fmt(med)}")
        for m in every:
            r = compare(D, ours, m, t, u, P, lam)
            if r["n"]:
                print(f"    {m:28s} arrives on {r['b_arrives']:2d} of {r['n']:2d}; ours {r['win']}-{r['loss']}-{r['tie']}, median ratio {fmt(r['quartiles'][1])}")
    title_("Untuned against untuned (8.1)")
    for m in ("adam_one", "adam_default"):
        for t, u in PRIMARY:
            r = compare(D, ours, m, t, u, P, lam)
            print(f"{m}: " + (brief(r) if r["n"] else f"gap {g_(t)}, {u}: not run"))
    title_("Price of tuning (8.2): random trials that Adam needs before its expected best equals our default run")
    for t, u in ((t, u) for t in (1e-3, 1e-6) for u in ("reads", "seconds")):
        v = tuning_prices(D, ours, t, P, lam, u)
        k, tot = sorted(x[0] or INF for x in v.values()), sorted(x[1] / x[2] for x in v.values() if 0 < x[2] < INF)
        print(f"gap {g_(t)}, {u}: " + (f"{len(v)} tasks, quartiles of the number of trials {', '.join(fmt(between(k, q)) for q in (0.25, 0.5, 0.75))} (inf: more than all the draws); cost of these "
                                       f"trials over the cost of our run, median {fmt(between(tot, 0.5)) if tot else '--'}" if k else "no tuning file"))
    M = memory(D, ours, adam, P, lam)
    title_("Memory beyond the data and the iterate, in numbers of 8 bytes")
    for p, a, b, data in M:
        print(f"    {title(p):28s} ours {a:.3g}, Adam {b:.3g}; ours / data {a / data:.2g}")
    if M:
        print(f"median of ours / Adam {statistics.median(a / b for _, a, b, _ in M):.3g}, of ours / data {statistics.median(a / x for _, a, _, x in M):.2g}")
    for s, l in sorted({(suite_of(p), l) for p, l, _ in D.cells}):
        if (s, l) == (PRIMARY_SUITE, lam) or (s, l) in {x[:2] for x in SECOND} or l == "none":
            continue
        title_(f"Suite {SUITE_NAMES.get(s, s)}, ridge {l}: described, nothing is decided")
        every_ = D.problems(s, l)
        for st in ("fresh", "opened"):
            Q = [p for p in every_ if ((tasks().get(p) or {}).get("status") or "opened") == st]
            for t, u in ((t, u) for t in (1e-3, 1e-6, *SUITE_TARGETS.get(s, ())) for u in ("reads", "seconds")):
                r = compare(D, ours, adam, t, u, Q, l) if Q else {"n": 0}
                if r["n"]:
                    print(f"{st if st == 'fresh' else 'opened (development data)'}: {brief(r)}; solved {r['a_arrives']} / {r['b_arrives']}")
                    if u == "seconds" and (lib := [m for m in D.methods(l) if m.startswith("sklearn_")]) and (q := compare(D, ours, ",".join(lib), t, u, Q, l))["n"]:
                        print(f"        against the best standard solver: {q['win']}-{q['loss']}-{q['tie']}, median ratio {fmt(q['quartiles'][1])}")
    if D.accuracy:
        title_("Suite G as its sources judge: final training accuracy (Adam without a ridge, step chosen on the same ten seeds; ours with the ridge 1/n)")
        for p, v in sorted(D.accuracy.items()):
            print(f"    {title(p):20s} " + ", ".join(f"{w} {v[k][0]:.4f}{' (edge of the grid)' if v[k][1] else ''}" for k, w in (("cuts", "Adam, step cut (D-Adaptation)"), ("linear", "Adam, linear decay (Schedule-Free)"), ("ours", "ours")) if k in v))
    if D.no_clock:
        print("\nTimed lines left out because our method is not in them:", ", ".join(D.no_clock))


def arguments(ap):
    ap.add_argument("--results", default=str(ROOT / "adam/results/recognized")); ap.add_argument("--bench", action="store_true")
    ap.add_argument("--stage", default="A"); ap.add_argument("--evaluator", default="~/adam-study-v2/evaluator")
    ap.add_argument("--ours", default=OURS); ap.add_argument("--adam", default=None); ap.add_argument("--lam", default="main")
    ap.add_argument("--suite", default=PRIMARY_SUITE); ap.add_argument("--problems", default="")


def source(a):
    """(data, problems that decide, method, Adam, their number, number of families)"""
    if a.bench:
        D = read_bench(a.evaluator, a.stage)
        P = D.problems(lam=a.lam)
        return D, P, a.ours, a.adam or "adam", len(P), len({family(p) for p in P})
    D = read_results(a.results)
    if not D.cells:
        sys.exit(f"no result file in {a.results}")
    if a.problems:
        P = a.problems.split(",")
        return D, P, a.ours, a.adam or ADAM, len(P), len({family(p) for p in P})
    if (a.suite, a.lam) == (PRIMARY_SUITE, PRIMARY_LAM):
        return D, expected(), a.ours, a.adam or ADAM, PRIMARY_N, PRIMARY_FAMILIES
    P = D.problems(a.suite, a.lam)
    return D, P, a.ours, a.adam or ADAM, len(P), len({family(p) for p in P})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("verdict", "report", "pair", "seeds", "price", "list")); ap.add_argument("names", nargs="*")
    ap.add_argument("--gaps", default="1e-3,1e-6"); arguments(ap)
    a = ap.parse_args()
    D, P, ours, adam, count, fams = source(a)
    gaps = [float(x) for x in a.gaps.split(",")]
    print(f"# {D.label}, lam {a.lam}: {len(P)} problems")
    if a.command == "list":
        print("problems:", " ".join(D.problems()), "\nmethods:", " ".join(D.methods()))
    elif a.command == "report":
        report(D, ours, adam, P, a.lam, count, fams, bool(a.problems))
    elif a.command == "verdict":
        V = everything(D, ours, adam, P, a.lam, count, fams, not a.bench)
        print(*[show(r) for r in V["rs"]], sep="\n")
        print("\nWhat Section 6 of the design allows:", *["  " + s for s in V["sentences"]], *["  missing: " + s for s in V["missing"]], *["  remark: " + s for s in V["remarks"]], sep="\n")
    elif a.command == "pair":
        for t in gaps:
            for u in UNITS:
                r = compare(D, a.names[0], a.names[1], t, u, P, a.lam)
                if r["n"]:
                    print(show(r))
    elif a.command == "price":
        for t in gaps:
            v = tuning_prices(D, ours, t, P, a.lam)
            k = sorted(x[0] or INF for x in v.values())
            print(f"gap {g_(t)}: trials needed on {len(v)} problems: " + (f"quartiles {', '.join(fmt(between(k, q)) for q in (0.25, 0.5, 0.75))}" if k else "no tuning file"))
    else:
        for t in gaps:
            for u in UNITS:
                r = seeds(D, a.names[0], a.names[1], a.names[2], t, u, a.lam)
                if r["pairs"]:
                    print(f"{a.names[2]}, gap {g_(t)}, {u}: {r['win']}-{r['loss']}-{r['tie']} over {r['pairs']} seeds, sign p {r['sign_p']:.3g}, Wilcoxon p "
                          f"{r['wilcoxon']:.3g}, ratio " + ("--" if not r["ratio"] else "%.3g [%.3g, %.3g]" % r["ratio"]))


if __name__ == "__main__":
    main()
