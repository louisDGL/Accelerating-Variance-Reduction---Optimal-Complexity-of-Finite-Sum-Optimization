#!/usr/bin/env python3
"""The figures of the test on recognized benchmarks: from the result files to counts, tests, intervals and the sentences that may be written, for each of the two registered
methods under its own name. It runs no optimizer. It was written before any fresh problem was opened; figures.py turns its output into the tables and figures of the report.

  python3 adam/recognized/stats.py verdict [SOURCE] [--ours M1,M2] [--adam M] [--provisional]      the four tests of each method and the sentences that are allowed
  python3 adam/recognized/stats.py report [SOURCE]      everything the design asks for, in one text: verdicts, the same in the three other settings and without D > 1024, standard
                                                         solvers, the two methods against each other, published methods, oracle, untuned Adam, price of tuning, memory, checks, holes, suites
  python3 adam/recognized/stats.py table [SOURCE] [--gaps 1e-3,1e-6]      the main table, one line per task
  python3 adam/recognized/stats.py pair A B [SOURCE] [--gaps 1e-3,1e-6] [--lam main]      A against B, every statistic
  python3 adam/recognized/stats.py seeds A B PROBLEM [SOURCE]      paired information over the seeds of one problem
  python3 adam/recognized/stats.py price [SOURCE]      number of random trials of Adam that are worth one run of ours (design, 8.2)
  python3 adam/recognized/stats.py list [SOURCE]
  SOURCE: --results DIR (default adam/results/recognized; the lines described in adam/recognized/README.md, Section 4), or
          --problems a,b,c: these problems in the place of suite A (a rehearsal on opened problems: nothing may be concluded);
          --bench [--stage A]: the cells of the study (development data), from the repository and from the trees --evaluator DIR1,DIR2.
  A method is written name, or name:default for the runs of its default rule; "x,y,z" is the best of several, problem by problem (for --ours: several methods, each judged alone).

RULES (design = paper/adam/notes/v3_recognized_benchmarks.md, draft 3; protocol = paper/adam/process/BENCH_PROTOCOL.md)
  methods     REGISTERED: grit, the row method, which leads, in two forms (linear or quadratic models of the rows) between which the sizes of the task choose (`engine` of grit.py), and ct_adam12,
              the matrix method. Their printed names: the constants ROW, LINEAR, QUADRATIC, MATRIX. Each method takes the four tests under its own name; neither rescues the other (0, 6)
  cost        first recorded point whose relative gap is at or below the target (design, 6); at most 100 passes (200 for PROMISE: its source), except in seconds (4.4, 5); in
              "reads" and "arithmetic" the limit is in reads, for both methods, so that matrix passes and other looks at the rows count against it. Units:
              "reads" = rows / n + matrix passes + other full reads (5), "rows" = rows / n alone, "strict" = reads + the rows whose products of columns entered the matrix of the second form of
              grit during their visit (5: free by the rule, counted here once more), "arithmetic" = multiplications (5), "seconds" = those
              of the compiled code when it exists (5), "seconds_numpy" (Adam, and ct_adam12 by its reference program; COMPILED_ONLY has no numpy version). Seconds come from
              timing.py alone; the loop seconds of the other files serve for the development cells only (--bench)
  seconds     a ratio is formed inside one line of timing.py only (one process, one core). grit is timed in every line of a problem: the seconds of a line other
              than the main one are multiplied by (seconds of grit in the main line / in that line, same seeds, same updates, same code), so that a
              ratio to grit is the one of its own line (`one_clock`). Compiled code meets compiled code or scikit-learn; else numpy on both sides
  targets     a relative gap, or "opt:x" (x times the optimal value, suite F), or "abs" (the absolute gap of PROMISE): turned into a relative gap problem by problem
  problem     median over the ten reporting seeds, a seed that does not arrive is infinite, at least 6 of 10 must arrive (6)
  win         strictly smaller; in seconds by more than 10 %; only one arrives: it wins; both infinite, or equal: tie (6). In reads, costs that agree to TIE are equal: the
              files keep four digits
  decision    the four conditions of Section 6, in `judge`, at the level 0.05 / 8 (eight tests); the numbers of tasks and families that this level needs are computed
              (`threshold`). Family = median of the log ratios of its tasks, won or lost by the same margin as a task; between a failure and a finite ratio the median is the failure
              (families of two, four or six tasks; the same for both sides, and for the median ratio of condition 4)
  sentences   those of Section 6, one method at a time, only when the four tests, the three other SETTINGS and the counts that the sentence contains are complete. A verdict that
              changes in a setting adds its words. The setting with Adam in the metric is counted on the 61 tasks where this arm is planned (sizes.UNPLANNED: not on the three largest).
              --provisional: a setting that is not complete is treated as one where the verdict changes, and the sentence says so
  refused     no sentence rests on a comparison where a task or an arm is missing, where a method does not have exactly the ten reporting seeds (SEEDS), where the reference value is in
              doubt (`Data.doubt`: two values of F* in the lines of a task, or a run below F* by more than BELOW), or where a declared group of a task is unknown. Not refused, said in
              a remark: timed runs that do not arrive after the reads of the counted runs (`same_runs` gives every seed)
  Wilcoxon    signed ranks of the log ratios of the families, zeros removed, mid-ranks for equal values, exact distribution given the ranks
              (Wilcoxon 1945; Pratt and Gibbons 1981). Two conventions: "extreme", a failure of one side has the largest rank (the one that decides,
              6.3); "budget", the failing side is charged what it had spent at the end of its runs (`budget_cost`), never less than the other side (printed)
  Holm        S. Holm, A simple sequentially rejective multiple test procedure, Scand. J. Statist. 6 (1979) 65-70: over the 24 combinations of group, gap and cost of one method (7)
  interval    percentile bootstrap of the geometric mean of the ratios where both arrive, over problems, then over families (a family is drawn whole)

CHOICES THAT HELP A SIDE. Fixed by the design unless said otherwise.
  Adam:       chosen for every task, gap and cost, on other seeds; ties are not wins; "undecided in seconds" (4.4: its runs ended, for whatever reason, before 5 times the
              median seconds of the method in question to 1e-6, to 1e-3 when that one misses 1e-6) is a tie; a method of ours that misses a gap because
              of a limit of TIME has lost, even if Adam misses it as well; ct_adam12 has lost the two largest tasks if it was not run there (FORFEIT) and, in the table of
              numpy seconds, those with the longer limit of time (`slow`: not timed in numpy); a missing run of grit stops the program. Its memory: the state alone, while the figure of grit
              contains its copy of the data
  ours:       the correction of Holm is made for each registered method apart (24 combinations, not 48); a run of Adam cut by the limit of time of suite.py has failed (the tasks are
              listed); "best published method" means the methods as published, on the data as given: their forms in the metric of grit stand in the second table and in the oracle;
              Laplace propagation (LAPLACE), which our compiled code runs with one row per factor and which is close to the second form of grit, is one of them, on the tasks where it is run;
              the seconds of ct_adam12 against a method timed in another line pass through the clock of grit; the best standard solver, the best published method and the oracle are taken
              among the methods that have a figure on the task (`holes` lists the tasks where one has none)
  nobody:     a task whose reference value is not good enough at a gap (certificate above gap / 100) is a tie (5); a cost is read at the first checkpoint after the arrival

FIELDS READ in a result line: problem, lam_name (or lam as a string), method, track, choice {"target", "unit"}, timed, runs [{seed, status, points, held}], n, d, K, f0, fref, cert;
optional: point_columns (names of the columns of a point; known here: passes, loop_seconds, relative_gap, matrix_passes, updates, other_reads,
arithmetic, formed), arithmetic_per_pass (multiplications of one pass, for a method whose passes all cost the same, as Adam), undecided (true: 4.4), best_of_five, edge, cfg (Adam: 4.2, 4.3).
The line of the compiled code of method X is named X_compiled, with timed: true; a method may exist only so (own_*, our compiled standard solvers).
"""
import argparse, bisect, functools, gzip, json, math, statistics, sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "adam" / "recognized"), str(ROOT / "adam" / "tools"), str(ROOT / "adam" / "bench")]
INF = math.inf

# ------------------------------------------------------------------ constants of the design
REGISTERED = ("grit:default", "ct_adam12:default")    # the two frozen methods with their default rule; the first one leads. The same names as suite.REGISTERED
OURS = REGISTERED[0]
REFERENCE = {"grit:default": "grit_ref:default", "ct_adam12:default": "ct_adam12r:default"}      # a second program of the same method, in numpy, run on three seeds to check its reads (5)
NUMPY = {"ct_adam12:default": "ct_adam12r:default"}   # the program that gives the numpy seconds of a method whose registered code is compiled
ADAM, METRIC = "adam_star", "adam_metric"             # Adam of Section 4; the same tuning on the variables of the metric of grit (of its first form), statistics not charged (8.5)
# THE PRINTED NAMES, one line each, here only (and in the table of README.md); the files, functions and result lines keep the keys grit and ct_adam12
ROW = "Ramp"                                          # the registered row method, key grit, whichever of its two forms the sizes choose
LINEAR = "RampSAGA"                                   # its first form, one linear model per row (engine "ramp"); held to it on the tasks of the second form: key grit_ramp
QUADRATIC = "RampNewton"                              # its second form, one quadratic model per row (engine "quad")
MATRIX = "CT-Adam"                                    # the registered matrix method, key ct_adam12
VARIANT = "grit_ramp:default"                         # grit held to its first form (suite.VARIANT), on the tasks where the sizes choose the second one: described only, in no list of rivals
LAPLACE = "laplace:default"                           # not ours: Laplace propagation, run by the code of grit.py (suite.VARIANT). A PUBLISHED ROW METHOD in every list: it can only help the other side
RELATIVES = ("laplace", "bp_nim")                     # one quadratic model per row, as the second form of grit has: next to each other in the table of the published methods
ENGINES = {"ramp": f"{LINEAR} (linear models)", "quad": f"{QUADRATIC} (quadratic models)"}      # what `engine` of grit.py answers (sizes.grit_engine)
NAMES = {"grit": ROW, "grit_ramp": f"{LINEAR} alone", "ct_adam12": MATRIX, "adam_star": "tuned Adam", "laplace": "Laplace propagation (2003), one row per factor", "adam_metric": f"Adam in the metric of {LINEAR}", "adam_one": "Adam, one configuration for all",
         "adam_default": "Adam, default step"}
COMPILED_ONLY = ("grit", "laplace", "pub_", "own_")   # beginnings of the names of the methods that have no numpy version
PRIMARY_SUITE, PRIMARY_LAM, PRIMARY_N, PRIMARY_FAMILIES = "cc18", "main", 64, 53
PRIMARY = ((1e-3, "reads"), (1e-3, "seconds"), (1e-6, "reads"), (1e-6, "seconds"))
LEVEL = 0.05 / (len(PRIMARY) * len(REGISTERED))       # eight tests
SETTINGS = (("cc18", "ill", ADAM, "ridge 1e-2/n", "with ridge 1/n"), ("cc18rms", "main", ADAM, "second scaling (no centring)", "with centred columns"),
            ("cc18", "main", METRIC, NAMES[METRIC], "against Adam on the columns as given"))      # suite, ridge, Adam, label, words if a verdict changes there
FORFEIT = {"ct_adam12": ("167121", "167124")}         # Devnagari-Script, CIFAR_10 (tasks of suite A): lost if ct_adam12 is not run there (Section 1)
BUDGETS = {"promise": 200.0}                          # passes, by suite; BUDGET for the others
RATIO = 0.80                                          # largest median ratio (condition 4)
GAPS = (1e-2, 1e-3, 1e-6, 1e-9)
UNITS = ("reads", "rows", "strict", "arithmetic", "seconds", "seconds_numpy")
BUDGET, NEED = 100.0, 0.6
SEEDS = tuple(range(10, 20))                          # the reporting seeds of the harness: a cell that decides has all of them and no other
BELOW = 1e-11                                         # a run below the reference value by more than this share of F(0) - F* shows that F* is wrong (suite.py, runs_below_reference)
REFUSE = ("an arm is missing", "not the ten reporting seeds", "reference value in doubt")      # notes of a comparison that make it incomplete: no sentence rests on it
TIE, TIE_SECONDS = 1e-3, math.log(1.1)
PATIENCE = 5.0                                        # Adam's runs for the seconds last at least so many times ours (4.4)
EASED = (0.9, 0.8)                                    # Adam's costs times these factors: how far the counts depend on the quality of its tuning (4)
CERT_FACTOR = 100.0                                   # that of adam/bench/core.py: a gap is reportable when the certificate is a hundred times smaller
BOOT, BOOT_SEED = 10000, 20261225
LAWFUL = ("mnist", "digits", "invented")              # problems outside every suite, never fresh (with those of adam/bench/drive.py); "invented": tests
COLUMNS = {"passes": 0, "loop_seconds": 1, "seconds": 1, "relative_gap": 2, "matrix_passes": 3, "updates": 4}


# ------------------------------------------------------------------ one run, one cell
def num(x):
    return INF if x is None else float(x)


def stem(method):
    """grit:default -> grit"""
    return method.partition(":")[0]


def name_of(method):
    return NAMES.get(stem(method), stem(method))


def compiled_of(method):
    """grit:default -> grit_compiled:default, the name of its compiled code in the timed lines."""
    base, colon, track = method.partition(":")
    return base + "_compiled" + colon + track


def spent(point, unit, col=COLUMNS):
    def at(name):                                      # 0 for a column that the file does not have (compiled code: no matrix passes)
        i = col.get(name)
        return num(point[i]) if i is not None and i < len(point) else 0.0
    if unit == "arithmetic":
        return at("arithmetic") if "arithmetic" in col else num(point[0]) * col["per_pass"] if "per_pass" in col else math.nan
    if unit in ("reads", "strict"):
        return at("passes") + at("matrix_passes") + at("other_reads") + (at("formed") if unit == "strict" else 0.0)
    return at("passes") if unit == "rows" else num(point[1])


def cost(run, target, unit, budget=BUDGET):
    """Cost of a run at the first point within the budget whose gap is at or below the target; infinite if there is none."""
    whole = unit in ("reads", "strict", "arithmetic") and budget < INF
    for q in run["points"]:
        if (spent(q, "reads", run.get("columns", COLUMNS)) if whole else q[0]) > budget + 1e-9:
            break
        if q[2] is not None and num(q[2]) <= target:
            return spent(q, unit, run.get("columns", COLUMNS))
    return INF


def cut_short(run, target):
    """True for a run that was stopped, by design, at a larger gap than the target: it says nothing on this target (not run, never a failure)."""
    return str(run.get("status", "")).startswith("stopped: reached") and cost(run, target, "rows", INF) == INF


def budget_cost(run, unit, budget=BUDGET):
    """What a run that misses a gap has spent. In seconds: at its last point. In the other units, and for a run that diverged (it never arrives), its last point extended in
    proportion to the whole budget."""
    q = run["points"][-1]
    if unit == "rows":
        return budget
    whole = not unit.startswith("seconds") or str(run.get("status", "")).startswith("diverged")
    return spent(q, unit, run.get("columns", COLUMNS)) * (budget / q[0] if whole and 0 < q[0] < budget else 1.0)


def end_of(runs, target, unit, budget=BUDGET):
    """The same for the runs that do not arrive (median); for all the runs when every one arrives."""
    late = [r for r in runs if cost(r, target, unit, INF if unit.startswith("seconds") else budget) == INF]
    return statistics.median([budget_cost(r, unit, budget) for r in late or runs])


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
    """The runs of one method on one problem. `runs` serve every target and unit, unless `chosen[(target, unit)]` exists (tuned Adam and the tuned rivals have one
    configuration for each target and each cost). `timed`, `timed_chosen`: the same, made alone on a machine (timing.py). `picked`: what is known of a choice."""

    def __init__(self):
        self.runs, self.chosen, self.timed, self.timed_chosen, self.info, self.undecided, self.picked = None, {}, None, {}, {}, set(), {}

    def reporting(self, target, unit):
        units = ("seconds", "passes") if unit.startswith("seconds") else ("passes",)      # the choices are made for passes or for seconds (adam_star.py, UNITS)
        return next((r for f in (near, tighter) for u in units if (r := f(self.chosen, target, u))), None) or self.runs

    def alone(self, target):
        return near(self.timed_chosen, target, "seconds") or tighter(self.timed_chosen, target, "seconds") or self.timed


def near(d, target, unit):
    return next((r for (t, u), r in d.items() if u == unit and math.isclose(t, target, rel_tol=1e-6)), None)


def tighter(d, target, unit):
    """A gap for which no configuration was chosen (those of the sources): the one chosen for the nearest smaller gap. Never for a gap of GAPS: each has its own choice, and a line that is
    missing there is a hole, not a failure."""
    if any(math.isclose(target, g, rel_tol=1e-6) for g in GAPS):
        return None
    t = max([t for t, u in d if u == unit and t < target], default=None)
    return d[(t, unit)] if t is not None else None


def figure(cell, target, unit, compiled=None, budget=BUDGET):
    """{"v": median cost, "k": seeds that arrive, "n": seeds, "end": what the runs that do not arrive had spent, "how": where the seconds come from ("compiled",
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
            "end": end_of(runs, target, unit, budget), "rows": middle(by_seed(runs, lambda r: cost(r, target, "rows", limit)).values()),
            "undecided": near(dict.fromkeys(cell.undecided, True), target, "seconds") is not None and unit.startswith("seconds")}


def timed_figure(cell, base, target, how):
    """Seconds measured alone: median of the repetitions, then of the seeds. When fewer than six seeds were timed, the ten reporting seeds of the
    same method decide whether it arrives; if they do and the timed ones do not, the figure is (their median passes) x (seconds per pass)."""
    timed = cell.alone(target)
    if any(cut_short(r, target) for r in timed):
        return None
    c = by_seed(timed, lambda r: cost(r, target, "seconds", INF))
    out = {"v": middle(c.values()), "k": sum(x < INF for x in c.values()), "n": len(c), "how": how, "seeds": c,
           "end": end_of(timed, target, "seconds"), "rows": middle(by_seed(timed, lambda r: cost(r, target, "rows", INF)).values()),
           "undecided": near(dict.fromkeys(cell.undecided | (base.undecided if base else set()), True), target, "seconds") is not None}
    runs = base.reporting(target, "seconds") if base else None
    if runs and not any(cut_short(r, target) for r in runs):                    # the same runs, counted elsewhere: `compare` says where the two do not agree
        out["counted"] = middle(by_seed([r for r in runs if r["seed"] in c], lambda r: cost(r, target, "reads", INF)).values())
    if len(c) >= 6 or not runs or any(cut_short(r, target) for r in runs) or max(r["points"][-1][0] for r in timed) > BUDGET + 1:
        return out                                     # last case: timed with a longer limit than the reporting runs (L-BFGS, in its favour)
    d = by_seed(runs, lambda r: cost(r, target, "rows", INF))
    out["arrivals"] = d
    out["k"], out["n"], m = sum(x < INF for x in d.values()), len(d), middle(d.values())
    if m == INF:
        out["v"] = INF
    elif out["v"] == INF:
        pace = [num(q[1]) / q[0] for q in (r["points"][-1] for r in timed) if q[0] > 0]
        out["v"], out["rows"], out["scaled"] = m * statistics.median(pace) if pace else INF, m, True
    return out


# ------------------------------------------------------------------ all the cells
class Data:
    def __init__(self, label, pool=False):
        """pool: seconds of runs that shared their machine are used where there is nothing else (development data)."""
        self.label, self.pool, self.cells, self.meta, self.tuning, self.known, self.grouped, self.accuracy, self.no_clock = label, pool, {}, {}, [], {}, {}, {}, []
        self.versions = defaultdict(set)               # {(problem, method): versions of its program in the result lines: the hashes of its files (suite.py) or its number (adam_star.py, rivals.py)}
        self.fref, self.below = {}, {}                 # {(problem, ridge): reference values of the lines}, {(problem, ridge): {method: lowest gap}} for the runs below F*

    def cell(self, problem, lam, method):
        return self.cells.setdefault((problem, lam, method), Cell())

    def methods(self, lam=None):
        """Every method; the compiled code of X is X, also when it exists in the timings only."""
        return sorted({m.replace("_compiled", "", 1) for _, l, m in self.cells if lam in (None, l)})

    def problems(self, suite=None, lam=None):
        return sorted({p for p, l, _ in self.cells if lam in (None, l) and suite in (None, suite_of(p))})

    def one(self, *key):
        """Figure of one method: (problem, lam, method, target, unit). Computed once."""
        if key not in self.known:
            f = self._one(*key)
            self.known[key] = f and dict(f, method=key[2])
        return self.known[key]

    def _one(self, problem, lam, method, target, unit):
        comp = self.cells.get((problem, lam, compiled_of(method)))
        c = unit == "seconds_numpy" and self.cells.get((problem, lam, NUMPY.get(method, method))) or self.cells.get((problem, lam, method))
        target = self.gap(problem, lam, target)
        if target is None:
            return None
        if unit.startswith("seconds") and method.startswith(COMPILED_ONLY) and (unit != "seconds" or comp is None or not comp.alone(target)):
            return None
        f = figure(c, target, unit, comp, BUDGETS.get(suite_of(problem), BUDGET))
        if f and f["how"] == "pool" and unit.startswith("seconds") and not self.pool:
            return None
        if f and f["how"] == "numpy" and method.startswith("sklearn_"):
            f["how"] = "library"
        return f

    def gap(self, problem, lam, target):
        """The relative gap of a target written "opt:x" or "abs"; None when the problem does not have it."""
        if not isinstance(target, str):
            return target
        f0, fref, a, _ = self.meta.get(problem, {}).get(("f", lam), (None,) * 4)
        if f0 is None or target == "abs" and not a:
            return None
        return (a if target == "abs" else float(target[4:]) * fref) / (f0 - fref)

    def valid(self, problem, lam, target):
        """False when the reference value of the problem is not good enough for this gap (5)."""
        f0, fref, _, cert = self.meta.get(problem, {}).get(("f", lam), (None,) * 4)
        t = self.gap(problem, lam, target)
        return cert is None or t is None or CERT_FACTOR * cert <= t * (f0 - fref) * (1 + 1e-12)

    def doubt(self, problem, lam):
        """Why the reference value of a problem cannot be trusted, or "" (5): its lines were made with two values, or a run went below it. Remedy: compute it again
        (problems.py ref), then make the lines of the problem again, or their gaps, from the values of F that they hold."""
        f = self.fref.get((problem, lam)) or {(0.0, 0.0)}
        wide = max(x for _, x in f) - min(x for _, x in f) > BELOW * min(a - x for a, x in f) or max(a for a, _ in f) - min(a for a, _ in f) > BELOW * min(a - x for a, x in f)
        low = self.below.get((problem, lam))
        return "; ".join([f"{len(f)} values of F* in its lines"] * wide + [f"{m} is below F* by {-v:.1e} of F(0) - F*" for m, v in (low or {}).items()])

    def two(self, problem, lam, ours, other, target, unit):
        """The figures of a pair: in seconds, compiled code never meets numpy code (then numpy on both sides); scikit-learn has its own."""
        a, b = self.value(problem, lam, ours, target, unit), self.value(problem, lam, other, target, unit)
        if unit == "seconds" and a and b and "compiled" in (how := {a["how"], b["how"]}) and not how <= {"compiled", "library"}:
            a, b = (self.value(problem, lam, m, target, "seconds_numpy") for m in (ours, other))
        return a, b

    def value(self, problem, lam, method, target, unit):
        """Figure of a method, or of the best of several ("x,y"): the smallest median cost among those that were run."""
        got = [g for m in method.split(",") if m and (g := self.one(problem, lam, m, target, unit))]
        return min(got, key=lambda g: (g["v"], g["end"])) if got else None


def ridge(r):
    return r.get("lam_name") or (r["lam"] if isinstance(r.get("lam"), str) else "main")


def add_line(D, name, r, timed):
    c = D.cell(name, ridge(r), r["method"] + (":default" if r.get("track") == "default" or r["method"].replace("_compiled", "") in (stem(VARIANT), stem(LAPLACE)) else ""))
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
        kept = c.timed_chosen if timed else c.chosen
        kept[key] = runs or kept.get(key, runs)
        if r.get("undecided"):
            c.undecided.add(key)
        if not timed:
            c.picked[key] = {k: r.get(k) for k in ("cfg", "edge", "best_of_five", "summary", "seconds_per_pass")}
    elif timed:
        c.timed = runs or c.timed or runs
    elif runs or c.runs is None:                       # an error line never hides runs, here and in the three lines above
        c.runs = runs
    c.info.update({k: r[k] for k in ("role", "error", "seconds_per_pass", "cfg") if r.get(k)})
    if any(x.get("memory_floats") for x in runs):
        c.info["memory"] = max([x["memory_floats"] for x in runs if x.get("memory_floats")] + [c.info.get("memory", 0)])
    c.info["limited"] = c.info.get("limited", False) or any(str(x.get("status", "")).startswith("stopped: time") for x in runs)
    D.meta.setdefault(name, {}).update({k: r[k] for k in ("n", "d", "K", "disturbed", "sparse", "times") if r.get(k)})
    if runs and not timed and (v := r.get("files") or r.get("version")):
        D.versions[name, stem(r["method"])].add(json.dumps(v, sort_keys=True))
    low = min((v for x in runs for q in x["points"] if (v := num(q[2])) == v), default=0.0)
    if low < -BELOW:
        D.below.setdefault((name, ridge(r)), {})[r["method"]] = low
    if r.get("fref") is not None and r.get("f0") is not None:
        D.fref.setdefault((name, ridge(r)), set()).add((r["f0"], r["fref"]))
        old = D.meta[name].get(("f", ridge(r)), (None,) * 4)
        D.meta[name][("f", ridge(r))] = (r["f0"], r["fref"], r.get("abs_target", old[2]), r.get("cert", old[3]))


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


YARDSTICKS = ("grit_compiled", "ct_adam12_compiled", "ct_adam12")      # in every line there is grit; the two others for the files made before it


def one_clock(lines):
    """The timed lines of one problem and ridge, put on the clock of its main line. Returns (lines to use, numbers of the lines left out: no yardstick is in them). A method that
    stands in several lines keeps the figures of the first one that has some, the main one if it is there. A line may hold only the reason why a program gave no point."""
    base = min(lines, key=lambda r: (r.get("kind", "main") != "main", r.get("line", 0))).get("line", 0)

    def clock(number, method):
        """{(seed, passes): seconds} of a yardstick in a line."""
        return {(x["seed"], round(q[0], 6)): num(q[1]) for r in lines if r.get("line", 0) == number and r["method"] == method for x in r["runs"] for q in x["points"] if q[0] > 0}

    def key(r):
        return r["method"], r.get("track"), json.dumps(r.get("choice"), sort_keys=True)
    out, lost = [r for r in lines if r.get("line", 0) == base], []
    for k in sorted({r.get("line", 0) for r in lines} - {base}):
        for m in YARDSTICKS:
            x, y = clock(base, m), clock(k, m)
            f = [x[i] / y[i] for i in x if i in y and 0 < y[i] < INF]
            if f:
                break
        if not f:
            lost.append(k)
            continue
        f, have = statistics.median(f), {key(r) for r in out if r["runs"]}
        for r in lines:
            if r.get("line", 0) == k and key(r) not in have:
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
                timed[(r["problem"], ridge(r))].append(dict(r, runs=r.get("runs") or []))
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
        if a and r["method"] in map(stem, REGISTERED):
            D.accuracy.setdefault(r["problem"], {})[r["method"]] = (statistics.mean(a), None)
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
    D = Data(f"development data, stage {stage}", pool=True)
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


DECIDED = {"rows per unknown": ("below 10", "10 to 100", "above 100"), "difficulty": ("up to 20", "21 to 60", "more than 60")}      # Section 7: the two groupings that decide
DESCRIBED = {"rows": ("fewer than 700", "700 to 4,999", "5,000 or more"), "classes": ("two", "more than two"), "D": ("up to 1024", "above 1024"),
             "columns": ("numeric", "numeric and 0/1", "0/1 only"), "data": ("dense", "sparse")}


def groups(D, problem, lam="main"):
    """{grouping: class} of a problem, computed once. Rows per unknown: n / D, D = (K - 1) d (sizes.rows_per_unknown; for suite A from its public table, cc18.groups). Difficulty: updates
    of the default L-BFGS run to 1e-6; more than 60 when it does not arrive in its 100 passes. Described: training rows, classes, D, kinds of columns (suite A), sparse or dense."""
    if (problem, lam) in D.grouped:
        return D.grouped[(problem, lam)]
    import sizes
    out, t = {}, tasks().get(problem) or {}
    c = D.cells.get((problem, lam, "lbfgs:default")) or D.cells.get((problem, lam, "lbfgs"))
    if c and c.runs:
        k = middle(next((q[4] for q in r["points"] if num(q[2]) <= 1e-6), INF) for r in c.runs)
        out["difficulty"] = DECIDED["difficulty"][(k > 20) + (k > 60)]
    e = t.get("expected") or {}
    n, d, K = (e["n"], e["d"], e["K"]) if e.get("n") and e.get("d") and e.get("K") else size(D, problem)
    if n and d and K:
        out.update({"rows per unknown": sizes.rows_per_unknown(n, d, K)[1], "rows": DESCRIBED["rows"][(n >= 700) + (n >= 5000)], "classes": DESCRIBED["classes"][K > 2],
                    "D": DESCRIBED["D"][(K - 1) * d > 1024]})
    import cc18
    if suite_of(problem) in ("cc18", "cc18rms") and problem.partition("_")[2] in cc18.META:
        g, m = cc18.groups(problem), cc18.META[problem.partition("_")[2]]
        out.update({"rows per unknown": g["n/D"], "classes": g["classes"], "D": g["D"], "columns": DESCRIBED["columns"][(int(m["symbolic"]) > 0) + (int(m["numeric"]) == 0)]})
    out["data"] = "sparse" if D.meta.get(problem, {}).get("sparse") else "dense"
    return D.grouped.setdefault((problem, lam), out)


def engine_of(D, problem):
    """Which form of grit runs on a problem: "ramp" (linear models) or "quad" (quadratic models), by the sizes alone."""
    import sizes
    n, d, K = size(D, problem)
    return sizes.grit_engine(n, d, K, 1 if D.meta.get(problem, {}).get("sparse") else None) if n and d and K else None


def kinds(D, lam="main", adam=ADAM):
    """{kind: the other methods}, by their names, without the registered methods, the reference code and `adam`: the other arms of Adam; standard solvers (scikit-learn, and ours in
    compiled code); published row methods, compiled (rivals.py, and LAPLACE), as published and in the metric of grit; the published methods that exist in numpy only."""
    skip, out = {stem(m) for m in (*REGISTERED, VARIANT, *REFERENCE.values(), *adam.split(","))}, {k: [] for k in ("adam", "standard", "rows", "metric", "numpy")}
    for m in D.methods(lam):
        b = stem(m)
        if b not in skip:
            out["adam" if b.startswith("adam_") else "standard" if b.startswith(("sklearn_", "own_")) else "rows" if m == LAPLACE else "numpy" if not b.startswith("pub_") else "metric" if b.endswith("P") else "rows"].append(m)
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


@functools.lru_cache(None)
def draws(k):
    return np.random.default_rng(BOOT_SEED).integers(k, size=(BOOT, k))


def interval(parts):
    """Geometric mean of ratios and its bootstrap interval; parts: lists of log ratios, each list drawn as a whole."""
    parts = [p for p in parts if p]
    if not parts:
        return None, None, None
    s, k, i = np.array([sum(p) for p in parts]), np.array([len(p) for p in parts]), draws(len(parts))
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


def plural(k, word="task"):
    return f"{k} {word}" + "s" * (k != 1)


def spread(v):
    """(number, median, smallest, largest) of a list of costs."""
    return (len(v), statistics.median(v), min(v), max(v)) if v else (0, None, None, None)


def summary(rows, margin=0.0, boot=True):
    """Counts and tests of a list of rows {"problem", "family", "a", "b", "a_end", "b_end", "x" (log ratio)}. margin: smaller log ratios are ties. boot: with the intervals.
    "alone": the costs of ours where only ours arrives (the design prints them in the place of a ratio); "other_alone": the costs of the other where only the other arrives."""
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
    out = {"n": len(rows), "win": w, "loss": l, "tie": len(rows) - w - l, "both_fail": sum(r["a"] == INF == r["b"] and not r.get("invalid") for r in rows),
           "win_alone": sum(win(v) and r["b"] == INF for r, v in zip(rows, x)), "a_arrives": sum(r["a"] < INF for r in rows),
           "b_arrives": sum(r["b"] < INF for r in rows), "fails": tuple(sum(r[k] == INF and not r.get("invalid") for r in rows) for k in "ab"), "both_arrive": len(both), "undecided": sum(bool(r.get("undecided")) for r in rows),
           "invalid": sum(bool(r.get("invalid")) for r in rows), "alone": spread([r["a"] for r in rows if r["x"] == -INF]), "other_alone": spread([r["b"] for r in rows if r["x"] == INF and r["b"] < INF]),
           "lost25": sum(v > math.log(1.25) for v in x), "lost2": sum(v > math.log(2) for v in x), "worst": [(r["problem"], exp(r["x"])) for r in worst],
           "quartiles": tuple(exp(between(x, q)) for q in (0.25, 0.5, 0.75)) if x else None, "sign_p": sign_p(w, l),
           "families": len(fam), "family_win": sum(map(win, fx)), "family_loss": sum(map(loss, fx)),
           "wilcoxon": {"extreme": signed_ranks(fx), "budget": signed_ranks(fb)}, "wilcoxon_tasks": signed_ranks(x),
           "range": (math.exp(min(both)), math.exp(max(both))) if both else None}
    if boot:
        out.update(mean=interval([[v] for v in both]), mean_family=interval([[g for _, g, _ in p if g is not None] for p in fam.values()]))
    return out


def patience(D, problem, lam, ours, unit):
    """What Adam's runs must have lasted before its failure in seconds counts (4.4): five times the median of ours to 1e-6, to 1e-3 when ours misses 1e-6."""
    f = (D.value(problem, lam, ours, t, unit) for t in (1e-6, 1e-3))
    return next((PATIENCE * g["v"] for g in f if g and g["v"] < INF), INF)


def limited(D, problem, lam, method, seconds):
    """Whether a run of a method was cut by a limit of time: in the timings for the compiled seconds, else in the runs of suite.py."""
    comp, cell = D.cells.get((problem, lam, compiled_of(method))), D.cells.get((problem, lam, method))
    c = comp if seconds and comp else cell
    return bool(c and c.info.get("limited"))


def wide(D, problem):
    n, d, K = size(D, problem)
    return bool(d and K and (K - 1) * d > 1024)


def slow(D, problem):
    """The tasks with the longer limit of time (sizes.run_limit: one read of ct_adam12 costs more than 2 s compiled). timing.py does not time numpy programs there."""
    import sizes
    n, d, K = size(D, problem)
    return bool(n and d and K) and sizes.run_limit(n, d, K) > sizes.RUN_SECONDS


def other_seeds(g):
    """True for a figure that does not rest on the ten reporting seeds: all of them, and no other, in the runs that are counted; in the timings some of them (timing.py repeats a long
    run on fewer seeds). For instance when a job that held a group of seeds was cut."""
    whole = g.get("arrivals", g.get("seeds") if g.get("how") == "pool" else None)
    return whole is not None and set(whole) != set(SEEDS) or not set(g.get("seeds", ())) <= set(SEEDS)


def apart(g):
    """True when the timed runs do not arrive after the reads of the counted runs of the same seeds, to 10 %: another program or another configuration was timed."""
    x, y = g["rows"], g.get("counted", INF)
    return not g.get("scaled") and x < INF and y < INF and abs(math.log(x / y)) > math.log(1.1)


NOTHING = {"v": INF, "end": INF, "k": 0, "n": 10, "rows": INF}


def compare(D, ours, other, target, unit, problems, lam="main"):
    """Every figure of a pair of methods at a target and in a unit, with the groups."""
    rows, missing, how, notes = [], [], set(), defaultdict(list)
    seconds = unit.startswith("seconds")
    margin = TIE_SECONDS if seconds else 0.0
    every = [m for m in (ours + "," + other).split(",") if m]
    for p in problems:
        a, b = D.two(p, lam, ours, other, target, unit)
        invalid = not D.valid(p, lam, target)          # a tie, whatever the runs say (5)
        forfeit = a is None and suite_of(p) in ("cc18", "cc18rms") and (p.partition("_")[2] in FORFEIT.get(stem(ours), ()) or unit == "seconds_numpy" and ours in NUMPY and slow(D, p))
        if not invalid and not forfeit and (a is None or b is None):
            missing.append(p)
            continue
        absent = forfeit and not invalid and b is None and unit != "seconds_numpy"        # the task is lost all the same, but a missing run of the other side is not a failure of it
        if invalid:
            a, b = NOTHING, NOTHING
        a, b = a or NOTHING, b or NOTHING
        cut = a["v"] == INF and not forfeit and not invalid and any(limited(D, p, lam, m, seconds) for m in ours.split(","))
        stopped = b["v"] == INF and any(limited(D, p, lam, m, seconds) for m in other.split(","))
        early = seconds and b["v"] == INF and a["v"] < INF and b["end"] < patience(D, p, lam, ours, unit)      # whatever ended its runs
        how |= {g["how"] for g in (a, b) if "how" in g}
        for k, yes in (("lost without a run", forfeit), ("lost: our run met its limit of time", cut), ("tie: no valid reference value at this gap", invalid), ("tie: undecided in seconds", early),
                       ("an arm is missing", absent or not forfeit and not invalid and len(every) > 2 and any(D.one(p, lam, m, target, unit) is None for m in every)),
                       ("the other side met a limit of time", stopped), ("not the ten reporting seeds", other_seeds(a) or other_seeds(b)), ("reference value in doubt", D.doubt(p, lam)),
                       ("the timed runs do not arrive after the reads of the counted runs", seconds and (apart(a) or apart(b))),
                       ("machine disturbed", margin and D.meta.get(p, {}).get("disturbed")), ("seconds = passes x pace", a.get("scaled") or b.get("scaled")),
                       (f"{MATRIX} ran in numpy (sparse data, D > 1024)", seconds and "ct_adam12:default" in every and D.meta.get(p, {}).get("sparse") and wide(D, p))):
            notes[k] += [p] if yes else []
        rows.append({"problem": p, "family": family(p), "groups": groups(D, p, lam), "a": a["v"], "b": b["v"], "a_end": a["end"], "b_end": b["end"], "forfeit": forfeit, "invalid": invalid,
                     "ka": (a["k"], a["n"]), "kb": (b["k"], b["n"]), "undecided": early, "x": INF if forfeit or cut else 0.0 if early else log_ratio(a["v"], b["v"]),
                     "best": b.get("method"), "break_even": break_even(a, b, size(D, p)[0]) if margin else None})
    out = summary(rows, margin)
    out.update(target=target, unit=unit, rows=rows, missing=missing, how=how, notes={k: v for k, v in notes.items() if v},
               without=summary([r for r in rows if r["groups"].get("D") != "above 1024"], margin, False),
               groups={(g, c): summary([r for r in rows if r["groups"].get(g) == c], margin, False) for s in (DECIDED, DESCRIBED) for g, cs in s.items() for c in cs},
               fail_seeds=tuple(sum(r[k][1] - r[k][0] for r in rows if not r["invalid"]) for k in ("ka", "kb")))
    return out


def best_of(D, ours, others, target, unit, problems, lam="main"):
    """Ours against the best, on each task, of the methods that exist for it (the standard solvers: some need dense data, or few unknowns). "holes": {method: tasks without a figure of it, though it
    has one on others}: each one can only help ours."""
    r = compare(D, ours, ",".join(others), target, unit, problems, lam)
    r["notes"].pop("an arm is missing", None)
    k = {m: sum(D.one(p, lam, m, target, unit) is None for p in problems) for m in others}
    r["holes"] = {m: v for m, v in k.items() if 0 < v < len(problems)}
    return r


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


def oracle(D, ours, others, target, unit, problems, lam="main"):
    """Ours against the best of all the others on each task, which no single method achieves (8.6): {"first": tasks where ours is the first (in seconds by more than 10 %), "n",
    "median": of the ratios to the best other one, "of": number of others, "absent": {method: tasks without a figure of it}} (each absence can only help ours)."""
    others = [m for m in others if m]
    r = best_of(D, ours, others, target, unit, problems, lam)
    absent = {m: k for m in others if (k := sum(D.one(p, lam, m, target, unit) is None for p in problems))}
    return {"first": r["win"], "n": r["n"], "median": r["quartiles"][1] if r["quartiles"] else None, "of": len(others), "absent": absent, "missing": r["missing"]}


def everyone(D, ours, unit, lam="main", adam=ADAM, wide=False):
    """The others of the oracle in a unit: tuned Adam, its untuned arms, the published methods and, in seconds, the standard solvers. wide: also the other registered method
    and Adam in the metric of grit (whose statistics are not charged). The methods that exist in numpy only are compared in reads."""
    k = kinds(D, lam, adam)
    out = [adam] + [m for m in k["adam"] if stem(m) != METRIC] + k["rows"] + k["metric"] + (k["standard"] if unit == "seconds" else k["numpy"] if unit != "seconds_numpy" else [])
    return out + ([m for m in REGISTERED if m != ours] + [m for m in k["adam"] if stem(m) == METRIC] if wide else [])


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


# ------------------------------------------------------------------ Adam: price of the tuning (8.2), choices and bound (4)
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
    or "seconds": passes x the seconds per pass of the configuration of the trial, plus the preparation of the data, by the same kind of code as ours (compiled when the file of tuning
    runs gives compiled seconds, numpy otherwise). k None: more than all the draws."""
    out = {}
    for r in D.tuning:
        if r["problem"] not in problems or r["lam_name"] != lam or r["arm"] != "random":
            continue
        compiled = isinstance(next(iter(r["spp"].values())), dict)            # {precision: [seconds per pass, seconds of preparation]}; before: seconds per pass, numpy
        a = D.value(r["problem"], lam, ours, target, unit if unit == "reads" else "seconds" if compiled else "seconds_numpy")
        if not a or unit != "reads" and compiled != (a["how"] == "compiled"):
            continue
        t, n = next(i for i, x in enumerate(r["targets"]) if math.isclose(x, target, rel_tol=1e-6)), size(D, r["problem"])[0]

        def cost(i, passes):
            if unit == "reads" or passes == INF:
                return passes
            if not compiled:
                return passes * r["spp"][f"{r['cfgs'][i]['b']}:{r['cfgs'][i]['lazy']}"]
            import adam_star                           # the rule of the tuning itself, also for a batch between two measured ones
            return float(adam_star.to_seconds(adam_star.pace(r["spp"], r["cfgs"][i], n), passes))
        hits = [(i, min(statistics.median([num(s[t]) for s in avg[:2]]) for avg in h)) for i, h, _ in r["runs"]]              # the two seeds of the first stage
        out[r["problem"]] = (*price([(cost(i, h), cost(i, min(h, BUDGET))) for i, h in hits], a["v"]), a["v"])
    return out


def favoured(D, adam=ADAM):
    """A copy of the data where the figure of Adam is the bound of 4.3: the best, on the reporting seeds themselves, of the five best configurations of its tuning. In reads, that
    number; in seconds, Adam's seconds measured alone times (bound / Adam's own figure in the same file), or the bound itself where the chosen configuration does not arrive."""
    E = Data(D.label + ", Adam at its bound", D.pool)
    E.cells, E.meta, E.tuning, E.known, E.grouped, E.fref, E.below, E.versions = D.cells, D.meta, D.tuning, {}, D.grouped, D.fref, D.below, D.versions
    one = E._one

    def _one(problem, lam, method, target, unit):
        f = one(problem, lam, method, target, unit)
        x = near(D.cells[(problem, lam, method)].picked, target, "seconds" if unit.startswith("seconds") else "passes") if f and method in adam.split(",") else None
        if not x or x.get("best_of_five") is None or unit not in ("reads", "seconds"):
            return f
        own = num((x["summary"] or {}).get("seconds" if unit == "seconds" else "passes"))
        v = num(x["best_of_five"])
        return dict(f, v=min(f["v"], v if unit == "reads" or own == INF or f["v"] == INF else f["v"] * v / own))
    E._one = _one
    return E


def eased(D, factor, adam=ADAM):
    """A copy of the data where every cost of Adam is multiplied by `factor` < 1: what would remain of the counts if a better tuning of Adam were found."""
    E = Data(f"{D.label}, Adam's costs times {factor:g}", D.pool)
    E.cells, E.meta, E.tuning, E.known, E.grouped, E.fref, E.below, E.versions = D.cells, D.meta, D.tuning, {}, D.grouped, D.fref, D.below, D.versions
    one = E._one

    def _one(problem, lam, method, target, unit):
        f = one(problem, lam, method, target, unit)
        return dict(f, v=f["v"] * factor) if f and method in adam.split(",") else f
    E._one = _one
    return E


def choices(D, problems, lam="main", adam=ADAM):
    """{(target, unit): (choices, with the Nesterov form, {edge: number of tasks})}: what the tuning of Adam chose (4.2)."""
    out = {}
    for p in problems:
        for key, x in (D.cells[(p, lam, adam)].picked if (p, lam, adam) in D.cells else {}).items():
            n, nest, edge = out.setdefault(key, (0, 0, {}))
            for e in x.get("edge") or []:
                edge[e] = edge.get(e, 0) + 1
            out[key] = (n + 1, nest + bool((x.get("cfg") or {}).get("nest")), edge)
    return dict(sorted(out.items(), reverse=True))


def memory(D, ours, adam, problems, lam="main"):
    """[(problem, bytes kept by ours, by Adam, bytes of the data)] beyond the data and the iterate: ours as given by its own code (grit: with its copy of the data in single precision);
    Adam 2 k d numbers, 3 k d with an average, k = K, or 1 for two classes, without the copy that its compiled code makes: the smallest that Adam can keep."""
    out = []
    for p in problems:
        c, (n, d, K) = D.cells.get((p, lam, ours)), size(D, p)
        cs = [D.cells.get((p, lam, m)) for m in adam.split(",")]
        if c and c.info.get("memory") and any(cs) and n:
            average = any((x.get("cfg") or {}).get("avg", "none") != "none" for y in cs if y for x in y.picked.values())
            out.append((p, 8.0 * c.info["memory"], 8.0 * (3 if average else 2) * (1 if K == 2 else K) * d, 8.0 * n * d))
    return out


def implementation(D, ours, problems, lam="main"):
    """[(problem, seed, gap, reads of ours / reads of the reference code)] on the seeds of the reference (5): a check of the program, not a result."""
    out, ref = [], REFERENCE.get(ours)
    for p in problems:
        for t in GAPS:
            a, b = D.one(p, lam, ours, t, "reads"), D.one(p, lam, ref, t, "reads") if ref else None
            if a and b:
                out += [(p, s, t, exp(log_ratio(a["seeds"][s], v))) for s, v in b["seeds"].items() if s in a["seeds"] and min(a["seeds"][s], v) < INF]
    return out


def same_runs(D, method, problems, lam="main"):
    """[(problem, gap, seed, reads of the timed run / reads of the counted run)] at the arrival: 1 when the run that is timed is the run that is counted (same seed, same configuration)."""
    out = []
    for p in problems:
        comp, cell = D.cells.get((p, lam, compiled_of(method))), D.cells.get((p, lam, method))
        for t in (1e-3, 1e-6):
            timed, runs = comp and comp.alone(t), cell and cell.reporting(t, "seconds")
            if timed and runs:
                a, b = by_seed(timed, lambda r: cost(r, t, "rows", INF)), by_seed(runs, lambda r: cost(r, t, "reads", INF))
                out += [(p, t, s, exp(log_ratio(a[s], b[s]))) for s in a if s in b]
    return out


# ------------------------------------------------------------------ held-out rows (design, Section 9)
HELD_TOL = 0.005                                       # half a point of accuracy


def held_runs(D, problem, lam, methods):
    """{method: [[reads, passes, gap, error rate], ...] per run} for the runs that carry held-out figures (suite.py, field "held": passes, loss, error). A method with one configuration
    for each gap and cost has one entry for each of them: (method, gap, unit)."""
    out = {}
    for m in methods:
        c = D.cells.get((problem, lam, m)) or Cell()
        for key, runs in [(m, c.runs or [])] + [((m, *k), v) for k, v in c.chosen.items()]:
            for r in runs:
                at = {round(q[0], 4): q for q in r["points"]}
                h = [[spent(q, "reads", r.get("columns", COLUMNS)), q[0], num(q[2]), num(e[2])] for e in r.get("held") or [] if (q := at.get(round(e[0], 4)))]
                if h:
                    out.setdefault(key, []).append(h)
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
    """Seconds per pass of a method, measured alone (compiled first), else None. (method, gap, unit): one configuration of tuned Adam, by the measure that its tuning used."""
    if isinstance(method, tuple):
        return D.cells[(problem, lam, method[0])].picked[method[1:]].get("seconds_per_pass")
    for m in (compiled_of(method), method):
        c = D.cells.get((problem, lam, m))
        runs = c and (c.timed or next(iter(c.timed_chosen.values()), None))
        if runs:
            return statistics.median([num(r["points"][-1][1]) / r["points"][-1][0] for r in runs if r["points"][-1][0] > 0] or [INF])
    return None


def usefulness(D, problems, lam="main", methods=REGISTERED, adam=ADAM):
    """{name: [(reads, seconds, gap) or None, one per problem]}: where the accuracy on the held-out rows is within half a point of its final value for good (Section 9), for the registered
    methods, tuned Adam, Adam with its default step and L-BFGS; the problems where the first method has these figures. Tuned Adam has one configuration for each gap and cost: the
    first of them to settle, in reads, then in seconds (this favours Adam). Seconds = passes x the seconds per pass measured alone."""
    names = {m: [m] for m in methods}
    names.update({"adam_star": adam.split(","), "adam_default": ["adam_default", "adam_default:default"], "lbfgs": ["lbfgs:default", "lbfgs"]})
    got = {k: [] for k in names}
    for p in problems:
        g = settled(held_runs(D, p, lam, sum(names.values(), [])))
        if methods[0] in g:
            for k, ms in names.items():
                v = [(g[m][0], g[m][1] * (pace(D, p, lam, m) or k == "lbfgs" and pace(D, p, lam, "own_lbfgs:default") or INF), g[m][2]) for m in g if (m[0] if isinstance(m, tuple) else m) in ms]
                got[k].append((min(v)[0], min(x[1] for x in v), min(v)[2]) if v else None)
    return got


# ------------------------------------------------------------------ verdict
def judge(rs):
    """Section 6, for the four tests of one method. Adds "conditions" (four booleans, for ours) and "state": "better" (all four), "worse" (all four with the roles exchanged) or
    "open"; "need", "family_need": the wins that the level requires; and the state of the declared groups."""
    for r in rs:
        p, side = r["wilcoxon"]["extreme"]
        m = r["quartiles"][1] if r["quartiles"] else 1.0
        r["need"], r["family_need"] = threshold(r["n"]), threshold(r["families"])

        def four(win, family_win, sign, ratio):
            return (r["need"] is not None and win >= r["need"], r["family_need"] is not None and family_win >= r["family_need"],
                    p < LEVEL and side == sign, ratio <= RATIO * (1 + 1e-12))
        r["conditions"] = four(r["win"], r["family_win"], -1, m)
        other = four(r["loss"], r["family_loss"], 1, 1 / m if m else INF)
        r["state"] = "better" if all(r["conditions"]) else "worse" if all(other) else "open"
    cells = [r["groups"][(g, c)] for r in rs for g in DECIDED for c in DECIDED[g]]       # 24 combinations, empty groups included (probability 1)
    for v, q in zip(cells, holm([v["sign_p"] for v in cells])):
        v["holm"], v["state"] = q, "open" if q >= 0.05 else "better" if v["win"] > v["loss"] else "worse"
    return rs


def primary(D, ours=OURS, adam=ADAM, problems=None, lam=PRIMARY_LAM, unit="seconds"):
    """The four tests of a method; unit="seconds_numpy": the same with the numpy seconds."""
    return judge([compare(D, ours, adam, t, unit if u == "seconds" else u, problems, lam) for t, u in PRIMARY])


def g_(x):
    """1e-3, 1e-6: a gap in a sentence (a target of a source stays as it is written)."""
    if isinstance(x, str):
        return x
    m, e = f"{x:.0e}".split("e")
    return f"{m}e{int(e)}" if math.isclose(float(f"{m}e{e}"), x, rel_tol=1e-9) else f"{x:g}"


def join(gaps):
    return " and ".join(map(g_, gaps))


def unfinished(rs, count):
    """What a set of comparisons lacks: problems, one of the arms of a "best of several", reporting seeds, a reference value that can be trusted."""
    out = []
    for r in rs:
        lack = [f"{r['n']} problems of {count}"] if r["n"] != count or r["missing"] else []
        lack += [f"{k}: {', '.join(r['notes'][k])}" for k in REFUSE if k in r["notes"]]
        out += [f"gap {g_(r['target'])}, {r['unit']}: " + "; ".join(lack)] if lack else []
    return out


def ready(q, count):
    return bool(q) and q["n"] == count and not q["missing"] and not any(k in q["notes"] for k in REFUSE)


def sentences(rs, name=ROW, numpy_rs=None, arithmetic=None, standard=None, settings=None, count=PRIMARY_N, families=PRIMARY_FAMILIES, scope="ridge 1/n, centred columns",
              provisional=False):
    """(the sentences that Section 6 allows for one method, the facts that stand next to them, remarks, what is missing).
    rs: its four tests; numpy_rs: the same in numpy seconds, None for a method that has compiled code only. Every sentence on seconds begins with "In compiled code";
    arithmetic: {gap: comparison in arithmetic}; standard: {gap: comparison of ours with the best standard solver, in seconds}; settings: [(label, words, four tests,
    number of tasks planned)] of the other settings, None where none is asked (another suite, development data)."""
    import sizes
    missing, remarks, S = unfinished(rs, count), [], {(r["target"], r["unit"]): r for r in rs}
    for r in rs:
        w = f"gap {g_(r['target'])}, {r['unit']}"
        if r["families"] != families and r["n"] == count:
            missing.append(f"{w}: {r['families']} families, {families} registered")
        if r["unit"] == "seconds" and r["how"] - {"compiled"} or r["unit"] == "seconds" and not r["how"]:
            missing.append(f"{w}: seconds from {', '.join(sorted(r['how'])) or 'nowhere'}, not from the compiled code measured alone")
        remarks += [f"{w}: {r['win']} won, {r['loss']} lost, {r['tie']} tied of {r['n']}: {r['state']}; without the tasks with D > 1024: {r['without']['win']} of {r['without']['n']}"]
        remarks += [f"{w}: {k}: {', '.join(v)}" for k, v in r["notes"].items() if k not in REFUSE]
    for g in DECIDED:                                  # Section 7 speaks of all the tasks: the difficulty needs the run of L-BFGS
        lack = [x["problem"] for x in rs[0]["rows"] if g not in x["groups"]]
        missing += [f"declared grouping \"{g}\": unknown on {plural(len(lack))} ({', '.join(lack[:5])}{', ...' if len(lack) > 5 else ''})"] if lack else []
    if missing:
        return ["No sentence is allowed: the test is not complete."], [], remarks, missing
    pick = lambda state: {u: [t for t in (1e-3, 1e-6) if S[(t, u)]["state"] == state] for u in ("reads", "seconds")}  # noqa: E731
    good, bad = pick("better"), pick("worse")

    def begin(gaps):
        """How a sentence on seconds begins (5, 6); the numpy counts are added where they give another verdict. They are compulsory where one side is said to be faster."""
        q = {r["target"]: r for r in numpy_rs or [] if r["unit"] == "seconds_numpy"}
        lack = [t for t in gaps if not ready(q.get(t), count)]
        if numpy_rs is None or lack and all(S[(t, "seconds")]["state"] == "open" for t in gaps):
            return "in compiled code, "
        missing.extend(f"numpy seconds at {g_(t)}: needed by the sentence on seconds" for t in lack)
        other = [q[t] for t in gaps if t in q and q[t]["state"] != S[(t, "seconds")]["state"]]
        return "in compiled code" + (" (in numpy: " + ", ".join(f"{r['win']} won and {r['loss']} lost of {r['n']} at {g_(r['target'])}" for r in other) + ")" if other else "") + ", "
    out = []
    if len(good["reads"]) == len(good["seconds"]) == 2:
        out.append(begin(good["seconds"]) + f"{name} is more efficient than tuned Adam on this suite, in reads of the data and in seconds, to a gap of {join(good['reads'])}")
    else:
        if good["reads"]:
            t = f"{name} reads the data fewer times than tuned Adam to a gap of {join(good['reads'])}"
            for g in good["reads"]:
                q = (arithmetic or {}).get(g)
                if ready(q, count):
                    more = q["loss"] >= q["win"]
                    t += f", with {'more' if more else 'less'} arithmetic on {q['loss'] if more else q['win']} of {q['n']} tasks at {g_(g)}"
                else:
                    missing.append(f"arithmetic at {g_(g)}: needed by the sentence on reads")
            out.append(t + (", and is not faster" if not good["seconds"] else ""))
        if good["seconds"]:
            t = begin(good["seconds"]) + f"{name} is faster than tuned Adam to a gap of {join(good['seconds'])}"
            for g in good["seconds"]:
                q = (standard or {}).get(g)
                if ready(q, count):
                    t += f"; at {'this gap' if len(good['seconds']) == 1 else g_(g)} a standard solver (L-BFGS, Newton, SAGA) is faster than {name} on {q['loss']} of {q['n']} tasks"
                else:
                    missing.append(f"standard solvers at {g_(g)}: needed by the sentence on seconds")
            out.append(t)
    for u, w in (("reads", "in reads of the data"), ("seconds", "in seconds")):
        if bad[u]:
            out.append((begin(bad[u]) if u == "seconds" else "") + f"tuned Adam is better than {name} {w} to a gap of {join(bad[u])}")
        rest = [t for t in (1e-3, 1e-6) if t not in good[u] + bad[u]]
        if rest:
            out.append((begin(rest) if u == "seconds" else "") + f"no difference shown between {name} and tuned Adam {w} at a gap of {join(rest)}")
    words, unknown = [], []
    for label, w, q, n in settings or []:
        lack = unfinished(q, n)
        remarks += [f"setting \"{label}\": counted on {n} tasks of {count} (the others are {sizes.UNPLANNED_WHY})"] if n != count else []
        changed = [(a, b) for a, b in zip(rs, q) if a["state"] != b["state"]]
        if lack:
            unknown.append(w)
            missing += [f"setting \"{label}\": " + "; ".join(lack)] if not provisional else []
        else:
            remarks += [f"setting \"{label}\": the test (gap {g_(a['target'])}, {a['unit']}) goes from {a['state']} to {b['state']}" for a, b in changed]
            words += [w] if changed else []
    if missing:
        return ["No sentence is allowed yet: a figure that it must contain, or a setting that may change its words, is missing."], [], remarks, missing
    tail = f" [softmax regression, linear in its parameters; {scope}]" + (f" ({', '.join(words)}: a verdict changes in the other setting)" if words else "")
    tail += f" PROVISIONAL: {', '.join(unknown)}, the other setting is not complete" if unknown else ""
    for r in rs:
        for (g, c), v in r["groups"].items():
            if v.get("state", "open") != "open" and v["state"] != r["state"]:
                out.append(("in compiled code, " if r["unit"] == "seconds" else "") + f"{name if v['state'] == 'better' else 'tuned Adam'} is better in the declared group "
                           f"\"{g}: {c}\", {'in seconds' if r['unit'] == 'seconds' else 'in reads of the data'} to a gap of {g_(r['target'])} ({v['win']} won, {v['loss']} lost of {v['n']} by {name})")
    facts = []
    for r in rs:
        k, m, lo, hi = r["alone"]
        w = f"gap {g_(r['target'])}, {r['unit']}"
        if k:
            facts.append(f"{w}: tuned Adam does not arrive on {plural(k)}; {name} needs {fmt(m)} {r['unit']} there (median; from {fmt(lo)} to {fmt(hi)})")
        if r["other_alone"][0]:
            facts.append(f"{w}: {name} does not arrive on {plural(r['other_alone'][0])} where tuned Adam does")
    for t, q in (standard or {}).items():
        gone = ", ".join(f"{stem(m)} on {k}" for m, k in (q.get("holes") or {}).items())
        facts.append(f"gap {g_(t)}: the best standard solver is faster than {name} on {q['loss']} of {q['n']} tasks, slower on {q['win']}, within 10 % on {q['tie']}"
                     + (f"; tasks where a solver has no seconds, which can only help {name}: {gone}" if gone else "") if ready(q, count)
                     else f"gap {g_(t)}: the standard solvers are not complete ({q['n']} of {count} tasks)")
    return [s[0].upper() + s[1:] + tail + "." for s in out], facts, remarks, missing


def by_engine(D, ours, adam, problems, lam="main"):
    """The four tests of grit again for the tasks of each of its two forms (a choice of the sizes alone), described only: [(title, four comparisons)]; empty when the first form runs on all of them. On
    the tasks of the second form, the first one alone (VARIANT, when it was run) stands next to it: against Adam, then the method against it, which tells what the choice brings."""
    of = {p: engine_of(D, p) for p in problems}
    if stem(ours) != "grit" or not set(of.values()) - {"ramp", None}:
        return []
    out = []
    for e in sorted(set(of.values()) - {None}, key=lambda e: (e != "ramp", e)):
        Q = [p for p in problems if of[p] == e]
        out.append((f"{name_of(ours)} on the {plural(len(Q))} where the sizes choose {ENGINES.get(e, e)}, against {name_of(adam)}", ours, adam, Q))
        if e != "ramp":
            out += [(f"{name_of(VARIANT)} on the same {plural(len(Q))}, against {name_of(adam)}", VARIANT, adam, Q),
                    (f"{name_of(ours)} as registered against {name_of(VARIANT)} on the same {plural(len(Q))}", ours, VARIANT, Q)]
    out = [(w, [compare(D, a, b, t, u, Q, lam) for t, u in PRIMARY]) for w, a, b, Q in out]
    return [(w, rs) for w, rs in out if any(r["n"] for r in rs)]


def forms(D, problems):
    """One line: on how many tasks each form of grit runs."""
    of = [engine_of(D, p) for p in problems]
    return ", ".join(f"{ENGINES.get(e, e)} on {plural(of.count(e))}" for e in sorted(set(of) - {None}, key=lambda e: (e != "ramp", e)))


def mixed(D, methods, problems):
    """One text for each method whose result lines on these problems come from more than one version of its program: after the freeze there must be one."""
    out = []
    for m in methods:
        k = defaultdict(int)
        for p in problems:
            for v in D.versions.get((p, stem(m)), ()):
                k[v] += 1
        out += [f"{name_of(m)}: {len(k)} versions of its program in these lines (on {', '.join(map(str, sorted(k.values(), reverse=True)))} tasks); a frozen program has one"] if len(k) > 1 else []
    return out


def holes(D, problems, lam="main"):
    """[(method, "runs" or "seconds", reason, problems)]: where a method that has such figures on other problems has none here, with the text of its error line if there is one. In a "best of several"
    a hole can only help ours. Some are by nature: a solver for dense data or for few unknowns. A method that was run tuned and with its default rule counts as two (name, name:default)."""
    import sizes
    out = defaultdict(list)
    for m in D.methods(lam):
        cells = {p: [c for k in (m, compiled_of(m)) if (c := D.cells.get((p, lam, k)))] for p in problems if m != VARIANT}      # VARIANT: where it is not run, grit runs this form itself
        for what, have in (("runs", lambda c: c.runs or any(c.chosen.values())), ("seconds", lambda c: c.timed or any(c.timed_chosen.values()))):
            there = {p for p, cs in cells.items() if any(map(have, cs))}
            for p in cells if there else ():
                if p not in there:
                    out[m, what, next((c.info["error"] for c in cells[p] if c.info.get("error")), "" if sizes.planned(m, p) else sizes.UNPLANNED_WHY)].append(p)
    return [(*k, v) for k, v in sorted(out.items())]


def everything(D, ours, adam, problems, lam, count=PRIMARY_N, families=PRIMARY_FAMILIES, decides=True, provisional=False):
    """All that the verdict of one method needs: {"ours", "name", "rs", "small" (without D > 1024), "numpy" (None: compiled code only), "arithmetic", "strict", "eased" (Adam's costs times 0.9, 0.8), "standard", "settings", "engines"
    (by_engine), "sentences", "facts", "remarks", "missing"}. decides: the three other settings are asked for."""
    import sizes
    rs = primary(D, ours, adam, problems, lam)
    npy = None if ours.startswith(COMPILED_ONLY) else primary(D, ours, adam, problems, lam, "seconds_numpy")
    ar = {t: compare(D, ours, adam, t, "arithmetic", problems, lam) for t in (1e-3, 1e-6)}
    strict = {t: compare(D, ours, adam, t, "strict", problems, lam) for t in (1e-2, 1e-3, 1e-6)}
    ease = {f: [compare(eased(D, f, adam), ours, adam, t, u, problems, lam) for t, u in PRIMARY] for f in EASED}
    st = {t: best_of(D, ours, kinds(D, lam, adam)["standard"], t, "seconds", problems, lam) for t in (1e-3, 1e-6)}
    settings, plan = [] if decides else None, lambda A: [p.partition("_")[2] for p in problems if sizes.planned(A, p)]
    for s, l, A, label, w in SETTINGS if decides else ():
        settings.append((label, w, primary(D, ours, A, [f"{s}_{p}" for p in plan(A)], l), count - len(problems) + len(plan(A))))
    text, facts, remarks, missing = sentences(rs, name_of(ours), npy, ar, st, settings, count, families, provisional=provisional)
    remarks += mixed(D, (ours, *adam.split(",")), problems)
    small = [p for p in problems if groups(D, p, lam).get("D") != "above 1024"]
    return {"ours": ours, "name": name_of(ours), "rs": rs, "small": primary(D, ours, adam, small, lam), "numpy": npy, "arithmetic": ar, "strict": strict, "eased": ease, "standard": st, "settings": settings or [],
            "engines": by_engine(D, ours, adam, problems, lam), "sentences": text, "facts": facts, "remarks": remarks, "missing": missing}


# ------------------------------------------------------------------ the main table
def main_table(D, target, problems, lam="main", adam=ADAM, ours=REGISTERED):
    """(columns, lines) of the table with one line per task (contract of the study): columns = [(block, head, method, unit)]; line = {"problem", "size": (n, d, K), "cells": [figure or None],
    "memory": (bytes of the first method, bytes of Adam) or None, "break_even": cost of fetching a row, in microseconds, above which the first method is faster than Adam (7),
    "engine": the form of the first method there}. The best standard solver and the best published method are the best ones of the task; their names are in the figure ("method").
    Point-SAGA, dual coordinate ascent and SAGA: the design (8.4). SPDHG was added on 25 December, before the freeze: on development problems it was the strongest published method at 1e-6."""
    k = kinds(D, lam, adam)
    cols = [("reads", name_of(m), m, "reads") for m in ours] + [("reads", "Adam", adam, "reads")]
    cols += [("reads", h, m, "reads") for h, m in (("Point-SAGA", "pub_point_saga"), ("SPDHG", "pub_spdhg"), ("dual asc.", "pub_sdca"), ("SAGA", "pub_saga"))]
    cols += [("seconds", name_of(m), m, "seconds") for m in ours] + [("seconds", "Adam", adam, "seconds")]
    cols += [("seconds", "standard", ",".join(k["standard"]), "seconds"), ("seconds", "published", ",".join(k["rows"]), "seconds")]
    cols += [("arithmetic", name_of(ours[0]), ours[0], "arithmetic"), ("arithmetic", "Adam", adam, "arithmetic")]
    kept = {p: (a, b) for p, a, b, _ in memory(D, ours[0], adam, problems, lam)}

    def even(p):
        a, b = D.two(p, lam, ours[0], adam, target, "seconds")
        return break_even(a, b, size(D, p)[0]) if a and b else None
    return cols, [{"problem": p, "size": size(D, p), "memory": kept.get(p), "break_even": even(p), "engine": engine_of(D, p), "cells": [D.value(p, lam, m, target, u) for _, _, m, u in cols]}
                  for p in sorted(problems, key=lambda p: title(p).lower())]


# ------------------------------------------------------------------ text output
def fmt(x):
    return "--" if x is None else "inf" if x == INF else f"{x:.3g}"


def fr(x):
    """A quantile of the ratios ours / other: never a number where one side fails."""
    return "--" if x is None else "[only ours arrives]" if x == 0 else "[only the other arrives]" if x == INF else f"{x:.3g}"


def brief(r):
    """One line."""
    if not r["n"]:
        return f"gap {g_(r['target'])}, {r['unit']}: not run"
    q = r["quartiles"] or (None,) * 3
    return (f"gap {g_(r['target'])}, {r['unit']}: {r['win']} won ({r['win_alone']} where the other fails), {r['loss']} lost, {r['tie']} tied of {r['n']}; families {r['family_win']} of {r['families']}; "
            f"Wilcoxon p {r['wilcoxon']['extreme'][0]:.2g}; quartiles of the ratio {', '.join(map(fr, q))}" + (f" -> {r['state']}" if "state" in r else "")
            + f"; ours / the other: {r['fails'][0]} / {r['fails'][1]} tasks not solved, {r['fail_seeds'][0]} / {r['fail_seeds'][1]} seeds fail"
            + (f"; seconds: {', '.join(sorted(r['how'])) or 'none'}" if r["unit"].startswith("seconds") else "") + (f"; NOT RUN: {len(r['missing'])}" if r["missing"] else "")
            + "".join(f"; {k} on {len(v)}" for k, v in r["notes"].items() if k in REFUSE or k.startswith(f"{MATRIX} ran")))


def show(r):
    w, q = r["wilcoxon"], r["quartiles"] or (None,) * 3
    L = [f"gap {g_(r['target'])}, {r['unit']}: {r['win']} won ({r['win_alone']} where the other fails), {r['loss']} lost, {r['tie']} tied ({r['both_fail']} both failing, "
         f"{r['undecided']} undecided, {r['invalid']} without a valid reference) of {r['n']}; lost by more than 1.25: {r['lost25']}, by more than 2: {r['lost2']}; sign p {r['sign_p']:.3g}",
         f"   families: {r['family_win']} won, {r['family_loss']} lost of {r['families']}; Wilcoxon on them p {w['extreme'][0]:.3g} (failure = largest rank), "
         f"{w['budget'][0]:.3g} (failure = budget)",
         f"   ratio ours / other: quartiles {', '.join(map(fr, q))}; where both arrive ({r['both_arrive']}): geometric mean {fmt(r['mean'][0])} [{fmt(r['mean'][1])}, "
         f"{fmt(r['mean'][2])}], by families [{fmt(r['mean_family'][1])}, {fmt(r['mean_family'][2])}]" + (f", range {fmt(r['range'][0])} to {fmt(r['range'][1])}" if r["range"] else ""),
         f"   worst: {', '.join(f'{title(p)} {fr(v)}' for p, v in r['worst']) or 'none lost'}; failing seeds {r['fail_seeds'][0]} / {r['fail_seeds'][1]}"
         + (f"; seconds: {', '.join(sorted(r['how'])) or 'none'}" if r["unit"].startswith("seconds") else "") + (f"; NOT RUN: {', '.join(r['missing'])}" if r["missing"] else "")]
    for k, (a, b) in (("alone", ("the other", "ours")), ("other_alone", ("ours", "the other"))):
        if r[k][0]:
            L.append(f"   {a} does not arrive on {plural(r[k][0])} where {b} needs {fmt(r[k][1])} (median; {fmt(r[k][2])} to {fmt(r[k][3])})")
    if "state" in r:
        L.append(f"   conditions: {r['need'] or 'too few'} tasks, {r['family_need'] or 'too few'} families, Wilcoxon below {LEVEL:g}, median ratio at most {RATIO}: {', '.join('yes' if c else 'no' for c in r['conditions'])}"
                 f" -> {r['state'].upper()}")
    L.append("   groups (won-lost-tied): " + "; ".join(
        f"{g} {c} {v['win']}-{v['loss']}-{v['tie']}" + (f" {v['state']}" if v.get("state", "open") != "open" else "") for (g, c), v in r["groups"].items() if v["n"]))
    if r["unit"].startswith("seconds") and r["rows"]:
        L.append("   break-even cost of a row below 1, 10, 100 microseconds: " + ", ".join(f"{s:.0%}" for s in share([x["break_even"] for x in r["rows"]], (1, 10, 100))))
    return "\n".join(L)


def cell_text(f, scale=1.0):
    """A dash where a method does not arrive, a point where it was not run; in brackets the seeds that arrive when some do not."""
    return "." if f is None else "-" if f["v"] == INF else fmt(f["v"] * scale) + (f"({f['k']})" if f["n"] == 10 and f["k"] < 10 else "")


def show_table(D, target, problems, lam="main", adam=ADAM, ours=REGISTERED):
    cols, lines = main_table(D, target, problems, lam, adam, ours)
    scale = {"reads": 1.0, "seconds": 1e3, "arithmetic": 1e-6}
    head = ["task", "n", "d", "K"] + [{"reads": "", "seconds": "ms ", "arithmetic": "Mmul "}[u] + h for _, h, _, u in cols] + ["kB " + name_of(ours[0]), "kB Adam", "us/row"]
    other = {x["engine"] for x in lines} - {"ramp", None}
    rows = [[title(x["problem"])[:24] + " *" * (x["engine"] in other), *map(str, x["size"])] + [cell_text(f, scale[c[3]]) for f, c in zip(x["cells"], cols)] + [fmt(v / 1e3) for v in x["memory"] or ()] + ["."] * (0 if x["memory"] else 2)
            + ["." if x["break_even"] is None else "never" if x["break_even"] == INF else fmt(x["break_even"])] for x in lines]
    wide = [max(map(len, c)) for c in zip(head, *rows)]
    return "\n".join([f"gap {g_(target)}: reads of the data, milliseconds, millions of multiplications (all of them), memory beyond the data; median over the seeds; -: does not arrive; .: not run; "
                      f"us/row: {name_of(ours[0])} is faster than Adam as soon as fetching a row costs more microseconds than this (0: it already is; never: it reads no fewer rows)"
                      + (f"; *: {ROW} runs as {', '.join(ENGINES.get(e, e) for e in sorted(other))}; elsewhere as {ENGINES['ramp']}" if other else "")]
                     + ["  ".join(v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(r, wide))) for r in [head] + rows])


SUITE_NAMES = {"cc18": "A. OpenML-CC18", "cc18rms": "A. OpenML-CC18, second scaling", "promise": "B. PROMISE", "imdb": "C. IMDB word counts (Adam's paper)", "senteval": "D. SentEval",
               "lib": "E. list of Amendment 8", "bopt": "F. Benchopt, raw columns", "bopts": "F. Benchopt, scaled columns", "dad": "G. problems of D-Adaptation, with a ridge"}
SUITE_TARGETS = {"promise": ("abs",), "bopt": ("opt:0.0001", "opt:1e-06", "opt:1e-10"), "bopts": ("opt:0.0001", "opt:1e-06", "opt:1e-10")}      # those of the sources, added to 1e-3 and 1e-6


def verdict(V, other=""):
    """The text of what decides, for one method. other: see not_the_test."""
    note = f" (NOT THE TEST but {other}: the program chooses a sentence, it means nothing)" if other else ""
    return "\n".join([*map(show, V["rs"]), f"\nWhat Section 6 of the design allows for {V['name']}{note}:", *["  " + s for s in V["sentences"]], *["  next to it: " + s for s in V["facts"]],
                      *["  missing: " + s for s in V["missing"]], *["  remark: " + s for s in V["remarks"]]])


def report(D, methods, adam, P, lam, count, families, other, decides=True, provisional=False):
    """Every figure of the design in one text: the methods of `methods` one after the other, the first one leading, then what concerns them all. other: see not_the_test."""
    def title_(t):
        print("\n" + t + "\n" + "-" * len(t))
    K = kinds(D, lam, adam)
    for i, ours in enumerate(methods):
        V = everything(D, ours, adam, P, lam, count, families, decides, provisional)
        N = V["name"]
        print(f"\n{'=' * 100}\n{N} ({ours}) against {name_of(adam)}: " + ("the leading method" if i == 0 else "the same tests under its own name; they rescue nothing") + f"\n{'=' * 100}"
              + (f"\nIts form, chosen by the sizes of the task alone: {forms(D, P)}" if stem(ours) == "grit" else ""))
        title_("What decides (Section 6)" + (f": NOT THE TEST but {other}, nothing may be concluded" if other else ""))
        print(verdict(V, other))
        title_("Printed with it: gap 1e-2, arithmetic, seconds in numpy")
        for t, u in ((1e-2, "reads"), (1e-2, "seconds")):
            print(brief(compare(D, ours, adam, t, u, P, lam)))
        print(*[brief(r) for r in V["arithmetic"].values()], *([brief(r) for r in V["numpy"] if r["unit"] == "seconds_numpy"] if V["numpy"] else [f"{N} has no numpy version"]), sep="\n")
        title_("Reads, when a row that enters a matrix during its visit is counted once more (5)")
        print(*[brief(r) for r in V["strict"].values()], sep="\n")
        for f, rs in V["eased"].items():
            title_(f"The four tests if every cost of Adam were {100 * (1 - f):.0f} % lower (4)")
            print(*[brief(r) for r in rs], sep="\n")
        title_("The four tests without the tasks with D > 1024")
        print(*[brief(r) for r in V["small"]], sep="\n")
        for w, rs in V["engines"]:
            title_(w + ": described, nothing is decided")
            print(*[brief(r) for r in rs], sep="\n")
        for label, w, rs, n in V["settings"]:
            title_(f"The four tests in the setting: {label} ({n} tasks; a change of verdict adds the words: {w})")
            print(*[brief(r) for r in rs], sep="\n")
        title_("The four tests against the best, on the reporting seeds, of the five best configurations of the tuning (4.3: a bound that favours Adam)")
        print(*[brief(r) for r in primary(favoured(D, adam), ours, adam, P, lam)], sep="\n")
        title_("Standard solvers, best of those that exist for the task (8.3)")
        print(*[brief(r) for r in V["standard"].values()] if K["standard"] else ["not timed"], sep="\n")
        for m in K["standard"]:
            q = [compare(D, ours, m, t, "seconds", P, lam) for t in (1e-3, 1e-6)]
            print(f"    {m:28s} " + "; ".join(f"{g_(r['target'])}: {r['win']}-{r['loss']}-{r['tie']} of {r['n']}, median ratio {fr((r['quartiles'] or (None,) * 3)[1])}" for r in q))
        title_(f"Published methods (8.4): arrives on; ours won-lost-tied; median ratio. Those with the suffix P: in the metric of {LINEAR}. In seconds: those that have compiled code")
        for m in K["rows"] + K["metric"] + K["numpy"]:
            q = [compare(D, ours, m, t, u, P, lam) for t, u in PRIMARY]
            print(f"    {m:26s} " + "; ".join(f"{g_(r['target'])} {r['unit']}: {r['b_arrives']}/{r['n']}, {r['win']}-{r['loss']}-{r['tie']}, {fr(r['quartiles'][1])}" for r in q if r["n"]))
        title_("Oracle: ours against the best of all the others on each task, which no single method achieves (8.6)")
        low = []
        for t, u in PRIMARY:
            for wide in (False, True):
                o = oracle(D, ours, everyone(D, ours, u, lam, adam, wide), t, u, P, lam)
                low += [o["median"] is not None and o["median"] < 1 and o["n"] == count] if u == "seconds" and not wide else []
                hole = ", ".join(f"{m} on {k}" for m, k in o["absent"].items() if stem(m).startswith(("pub_", "laplace", "adam_")))
                print(f"gap {g_(t)}, {u}{f', with the other registered method and {NAMES[METRIC]}' if wide else ''}: first on {o['first']} of {o['n']} tasks, median ratio to the best of the "
                      f"{o['of']} others {fr(o['median'])}" + (f"; INCOMPLETE, absent (which can only help ours): {hole}" if hole else ""))
        print("\"State of the art\" " + ("may be written: this median is below 1 in seconds at both gaps" if low and all(low) else "is not written: this median is not below 1 in seconds at both gaps, on all the tasks"))
        title_("Untuned against untuned (8.1)")
        for m in [x for x in K["adam"] if stem(x) != METRIC] or ["adam_one", "adam_default"]:
            for t, u in PRIMARY:
                r = compare(D, ours, m, t, u, P, lam)
                print(f"{m}: " + (brief(r) if r["n"] else f"gap {g_(t)}, {u}: not run"))
        title_("Price of tuning (8.2): random trials that Adam needs before its expected best equals our default run")
        for t, u in ((t, u) for t in (1e-3, 1e-6) for u in ("reads", "seconds")):
            v = tuning_prices(D, ours, t, P, lam, u)
            k, tot = sorted(x[0] or INF for x in v.values()), sorted(x[1] / x[2] for x in v.values() if 0 < x[2] < INF)
            print(f"gap {g_(t)}, {u}: " + (f"{plural(len(v))}, quartiles of the number of trials {', '.join(fmt(between(k, q)) for q in (0.25, 0.5, 0.75))} (inf: all the draws are not enough); cost of these "
                                           f"trials (of all the draws where they are not enough) over the cost of our run, median {fmt(between(tot, 0.5)) if tot else '--'}"
                                           if k else "not available (no file of the random trials" + (", or no seconds)" if u == "seconds" else ")")))
        M = memory(D, ours, adam, P, lam)
        title_("Memory beyond the data and the iterate" + (f" ({ROW}: with its copy of the data in single precision)" if stem(ours) == "grit" else ""))
        if M:
            print(f"{plural(len(M))}; ours / smallest state of Adam: median {fmt(statistics.median(a / b for _, a, b, _ in M))}, largest {fmt(max(a / b for _, a, b, _ in M))}; ours / data: median "
                  f"{fmt(statistics.median(a / x for _, a, _, x in M))}, largest {fmt(max(a / x for _, a, _, x in M))}; largest {fmt(max(a for _, a, _, _ in M) / 1e6)} MB")
        C = implementation(D, ours, P, lam)
        if ours in REFERENCE:
            title_("Check of the program: reads of the compiled code / reads of its reference program, three seeds (5). The two draw different random numbers: the median counts, not each ratio")
            x = sorted(c[3] for c in C)
            print(f"{len(x)} pairs on {plural(len({c[0] for c in C}))}: median {fmt(between(x, 0.5))}, from {fmt(x[0])} to {fmt(x[-1])}; equal to 1 % on {sum(abs(v - 1) <= 0.01 for v in x)}" if x else "not run")
            far = [c for c in C if not 0.9 <= c[3] <= 1.1]
            print(*[f"    differs by more than 10 %: {p} seed {s} gap {g_(t)}: {fmt(v)}" for p, s, t, v in far[:20]], *([f"    and {len(far) - 20} more"] if len(far) > 20 else []), sep="\n") if far else None
    print(f"\n{'=' * 100}\nAll the methods\n{'=' * 100}")
    title_("Check of the timings: reads at the arrival, timed run / counted run of the same seed and configuration (1: the run that is timed is the run that is counted; 0: only the timed one arrives; inf: only the counted one)")
    for m in (*methods, *adam.split(",")):
        x = same_runs(D, m, P, lam)
        far = sorted({(p, g_(t)) for p, t, _, v in x if v != 1.0})
        print(f"{name_of(m)}: " + (f"equal on {sum(v == 1.0 for *_, v in x)} of {len(x)} pairs ({plural(len({v[0] for v in x}))}, gaps 1e-3 and 1e-6), from {fmt(min(v[3] for v in x))} to {fmt(max(v[3] for v in x))}"
                                   + (f"; not equal: {', '.join(f'{p} at {t}' for p, t in far[:8])}" + (f" and {len(far) - 8} more" if len(far) > 8 else "") if far else "") if x else "not timed"))
    again = {p: D.meta[p]["times"] for p in P if D.meta.get(p, {}).get("times", 1) > 1}
    print("Timed more than once (the last undisturbed line counts, else the last one): " + (", ".join(f"{p} {k} times" for p, k in again.items()) or "none"))
    doubts = {(p, l): w for p, l in sorted(set(D.fref) | set(D.below)) if (w := D.doubt(p, l))}
    print("Reference values: " + ("; ".join(f"{p}, ridge {l}: {w}" for (p, l), w in doubts.items()) or "one for each problem and ridge, and no run is below it"))
    title_("Not run: methods that have figures on other tasks and none on these (in a best of several, a hole can only help ours; some are by nature: a solver for dense data or few unknowns)")
    print(*[f"{m}: no {what} on {plural(len(v))} of {len(P)}: {', '.join(v[:8])}{f' and {len(v) - 8} more' if len(v) > 8 else ''}" + (f" ({why[:200]})" if why else "")
            for m, what, why, v in holes(D, P, lam)] or ["nothing"], sep="\n")
    title_("Held-out rows (9): where the accuracy is within half a point of its final value for good; medians over the tasks")
    U = usefulness(D, P, lam, methods, adam)
    for m, v in U.items():
        w = [x for x in v if x]
        a, b, c = (between([x[i] for x in w], 0.5) for i in range(3)) if w else (None,) * 3
        print(f"{'L-BFGS' if m == 'lbfgs' else name_of(m)}: " + (f"{plural(len(w))}, reads {fmt(a)}, seconds {'not timed' if a < INF == b else fmt(b)}, relative gap there {fmt(c)}; never settled on "
                                                                 f"{sum(x[0] == INF for x in w)}" if w else "no held-out figures"))
    if len(methods) == 2:
        title_(f"{name_of(methods[0])} against {name_of(methods[1])} (8.6): described, nothing is decided")
        for t, u in ((1e-2, "reads"), *PRIMARY, (1e-3, "arithmetic"), (1e-6, "arithmetic")):
            print(show(compare(D, methods[0], methods[1], t, u, P, lam)))
    for t in (1e-3, 1e-6):
        title_(f"Main table, gap {g_(t)}")
        print(show_table(D, t, P, lam, adam, tuple(methods)))
    title_("What the tuning of Adam chose (4.2)")
    for (t, u), (n, nest, edge) in choices(D, P, lam, adam).items():
        print(f"gap {g_(t)}, chosen for {u}: {plural(n)}; the Nesterov form on {nest}; at an edge: " + (", ".join(f"{e} {k}" for e, k in sorted(edge.items(), key=lambda x: -x[1])) or "none"))
    for s, l in sorted({(suite_of(p), l) for p, l, _ in D.cells}):
        if (s, l) == (PRIMARY_SUITE, lam) or (s, l) in {x[:2] for x in SETTINGS} or l == "none":
            continue
        title_(f"Suite {SUITE_NAMES.get(s, s)}, ridge {l}: described, nothing is decided")
        every_ = D.problems(s, l)
        for st, ours in ((st, ours) for ours in methods for st in ("fresh", "opened")):
            Q = [p for p in every_ if ((tasks().get(p) or {}).get("status") or "opened") == st]
            for t, u in ((t, u) for t in (1e-3, 1e-6, *SUITE_TARGETS.get(s, ())) for u in ("reads", "seconds")):
                r = compare(D, ours, adam, t, u, Q, l) if Q else {"n": 0}
                if r["n"]:
                    print(f"{name_of(ours)}, {st if st == 'fresh' else 'opened (development data)'}: {brief(r)}; solved {r['a_arrives']} / {r['b_arrives']}")
                    for w, q in (("Adam with its default step", compare(D, ours, "adam_default", t, u, Q, l)), ("the best standard solver", best_of(D, ours, kinds(D, l, adam)["standard"], t, u, Q, l) if u == "seconds" else None)):
                        if q and q["n"]:
                            print(f"        against {w}: {q['win']}-{q['loss']}-{q['tie']} of {q['n']}, median ratio {fr(q['quartiles'][1])}, solved {q['a_arrives']} / {q['b_arrives']}")
    title_(f"Sparse or dense data, all the suites together at the ridge {lam} (7): described, nothing is decided. A family: the same raw data, in whatever suite")
    every_ = defaultdict(list)
    for p in D.problems(lam=lam):
        if suite_of(p) != "cc18rms":                   # the same tasks as cc18
            every_[groups(D, p, lam)["data"], ((tasks().get(p) or {}).get("status") or "opened")].append(p)
    for ours, ((w, st), Q), (t, u) in ((m, x, y) for m in methods for x in sorted(every_.items(), reverse=True) for y in PRIMARY):
        r = compare(D, ours, adam, t, u, Q, lam)
        print(f"{name_of(ours)}, {w}, {st if st == 'fresh' else 'opened (development data)'}: {brief(r)}") if r["n"] else None
    if D.accuracy:
        title_("Suite G as its sources judge: final training accuracy (Adam without a ridge, step chosen on the same ten seeds; ours with the ridge 1/n)")
        for p, v in sorted(D.accuracy.items()):
            print(f"    {title(p):20s} " + ", ".join(f"{w} {v[k][0]:.4f}{' (edge of the grid)' if v[k][1] else ''}" for k, w in
                                                     (("cuts", "Adam, step cut (D-Adaptation)"), ("linear", "Adam, linear decay (Schedule-Free)"), *((stem(m), name_of(m)) for m in REGISTERED)) if k in v))
    if D.no_clock:
        print("\nTimed lines left out because no method of ours is in them:", ", ".join(D.no_clock))


def arguments(ap):
    ap.add_argument("--results", default=str(ROOT / "adam/results/recognized")); ap.add_argument("--bench", action="store_true")
    ap.add_argument("--stage", default="A"); ap.add_argument("--evaluator", default="~/adam-study-v2/evaluator")
    ap.add_argument("--ours", default=",".join(REGISTERED)); ap.add_argument("--adam", default=None); ap.add_argument("--lam", default="main")
    ap.add_argument("--suite", default=PRIMARY_SUITE); ap.add_argument("--problems", default=""); ap.add_argument("--provisional", action="store_true")


def source(a):
    """(data, problems that decide, methods, Adam, number of problems, number of families)"""
    methods = [m for m in a.ours.split(",") if m]
    if a.bench:
        D = read_bench(a.evaluator, a.stage)
        P = D.problems(lam=a.lam)
        return D, P, methods, a.adam or "adam", len(P), len({family(p) for p in P})
    D = read_results(a.results)
    if not D.cells:
        sys.exit(f"no result file in {a.results}")
    if a.problems:
        P = a.problems.split(",")
        return D, P, methods, a.adam or ADAM, len(P), len({family(p) for p in P})
    if (a.suite, a.lam) == (PRIMARY_SUITE, PRIMARY_LAM):
        return D, expected(), methods, a.adam or ADAM, PRIMARY_N, PRIMARY_FAMILIES
    P = D.problems(a.suite, a.lam)
    return D, P, methods, a.adam or ADAM, len(P), len({family(p) for p in P})


def not_the_test(a):
    """What the figures are when they are not those of the test (suite A, ridge 1/n, the 64 fresh tasks); "" when they are."""
    return ("development data" if a.bench else "a rehearsal on opened problems" if a.problems else "" if (a.suite, a.lam) == (PRIMARY_SUITE, PRIMARY_LAM) else f"suite {a.suite} at the ridge {a.lam}")


def asks_settings(a, problems):
    """The three other settings belong to the test on suite A at the ridge 1/n (or to its rehearsal on opened tasks of the same suite)."""
    return not a.bench and a.lam == PRIMARY_LAM and all(suite_of(p) == PRIMARY_SUITE for p in problems)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("verdict", "report", "table", "pair", "seeds", "price", "list")); ap.add_argument("names", nargs="*")
    ap.add_argument("--gaps", default="1e-3,1e-6"); arguments(ap)
    a = ap.parse_args()
    D, P, methods, adam, count, fams = source(a)
    gaps, ask = [float(x) for x in a.gaps.split(",")], asks_settings(a, P)
    print(f"# {D.label}, lam {a.lam}: {len(P)} problems")
    if a.command == "list":
        print("problems:", " ".join(D.problems()), "\nmethods:", " ".join(D.methods()))
    elif a.command == "report":
        report(D, methods, adam, P, a.lam, count, fams, not_the_test(a), ask, a.provisional)
    elif a.command == "verdict":
        for m in methods:
            print(f"\n{name_of(m)} ({m})" + (", the leading method" if m == OURS else "") + "\n" + verdict(everything(D, m, adam, P, a.lam, count, fams, ask, a.provisional), not_the_test(a)))
    elif a.command == "table":
        print(*[show_table(D, t, P, a.lam, adam, tuple(methods)) for t in gaps], sep="\n\n")
    elif a.command == "pair":
        for t in gaps:
            for u in UNITS:
                r = compare(D, a.names[0], a.names[1], t, u, P, a.lam)
                if r["n"]:
                    print(show(r))
    elif a.command == "price":
        for m, t in ((m, t) for m in methods for t in gaps):
            v = tuning_prices(D, m, t, P, a.lam)
            k = sorted(x[0] or INF for x in v.values())
            print(f"{name_of(m)}, gap {g_(t)}: trials needed on {len(v)} problems: " + (f"quartiles {', '.join(fmt(between(k, q)) for q in (0.25, 0.5, 0.75))}" if k else "no tuning file"))
    else:
        for t in gaps:
            for u in UNITS:
                r = seeds(D, a.names[0], a.names[1], a.names[2], t, u, a.lam)
                if r["pairs"]:
                    print(f"{a.names[2]}, gap {g_(t)}, {u}: {r['win']}-{r['loss']}-{r['tie']} over {r['pairs']} seeds, sign p {r['sign_p']:.3g}, Wilcoxon p "
                          f"{r['wilcoxon']:.3g}, ratio " + ("--" if not r["ratio"] else "%.3g [%.3g, %.3g]" % r["ratio"]))


if __name__ == "__main__":
    main()
