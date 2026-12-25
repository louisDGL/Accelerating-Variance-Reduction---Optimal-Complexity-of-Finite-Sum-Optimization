#!/usr/bin/env python3
"""The figures of the test on recognized benchmarks: from the result files to counts, tests, intervals and the sentence that may be written.
It runs no optimizer. It was written before any fresh problem was opened; figures.py turns its output into the tables and figures of the report.

  python3 adam/recognized/stats.py verdict [SOURCE] [--ours M] [--adam M1,M2]      the sentences of Section 6 of the design that are allowed
  python3 adam/recognized/stats.py pair A B [SOURCE] [--gaps 1e-3,1e-6] [--lam main]      A against B, every statistic
  python3 adam/recognized/stats.py seeds A B PROBLEM [SOURCE]      paired information over the seeds of one problem
  python3 adam/recognized/stats.py list [SOURCE]
  SOURCE: --results DIR (default adam/results/recognized; the lines described in adam/recognized/README.md, Section 4), or
          --bench [--stage A]: the cells of the study (development data), from the repository and from --evaluator DIR.
  A method is written name, or name:default for the runs of its default rule; "x,y,z" is the best of several, problem by problem.

Rules and where they come from (design = paper/adam/notes/v3_recognized_benchmarks.md, protocol = paper/adam/process/BENCH_PROTOCOL.md)
  cost        first checkpoint, within 100 passes, whose relative gap is at or below the target (design, Section 5; protocol, Section 4);
              units: "passes" = rows read / n + matrix passes, "rows" = rows read / n alone, "seconds" (design, Section 5)
  problem     median over the ten reporting seeds, a seed that does not arrive is infinite, at least 6 of 10 must arrive (protocol, A1.5)
  win         design, Section 6: the method needs less, or it arrives and the other does not; both failing is a tie. Costs closer than
              TIE (relative) are a tie: the files keep four digits, a smaller difference is rounding
  criterion   design, Section 6: wins >= threshold, the smallest count whose exact two-sided sign probability is below 5 % / 4 (42 of 62),
              ties counted in the 62, hence against the method; and the Wilcoxon test agrees: probability below 5 % after the correction of
              Holm over the four primary tests, in favour of the method, under BOTH conventions for failures
  Wilcoxon    signed ranks of log(cost of ours / cost of the other), zeros left out, mid-ranks for equal values, exact distribution given the
              ranks (Wilcoxon 1945; Pratt and Gibbons 1981). Convention "extreme": a problem where one side fails has the largest rank;
              convention "budget": the failing side is charged what it had spent at the end of its budget (never less than the other side)
  seconds     those of timing.py, alone on a machine; whether a method arrives is decided by its ten seeds (see timed_figure)
  Holm        S. Holm, A simple sequentially rejective multiple test procedure, Scand. J. Statist. 6 (1979) 65-70
  interval    percentile bootstrap of the geometric mean of the ratios, over problems, then over raw-data families (a family is drawn whole)
  family      one value per family: the median of the log ratios of its problems (a win over a failure is minus infinity)
"""
import argparse, bisect, csv, json, math, os, statistics, sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "adam" / "recognized"), str(ROOT / "adam" / "tools"), str(ROOT / "adam" / "bench")]

# ------------------------------------------------------------------ constants of the design
OURS = "ct_adam10:default"                            # the frozen method, with its default rule (design, Section 0, item 3)
ADAM = "adam_star,adam_star_random"                   # tuned Adam: the better of the two arms (Section 4)
BEST = ()                                             # the closed list of published methods (Section 6), when it is fixed
PRIMARY_SUITE, PRIMARY_LAM, PRIMARY_N = "cc18", "main", 62
PRIMARY = ((1e-3, "passes"), (1e-3, "seconds"), (1e-6, "passes"), (1e-6, "seconds"))
GAPS = (1e-2, 1e-3, 1e-6, 1e-9)
SUITES = ("cc18", "cc18rms", "promise", "imdb", "senteval")
UNITS = ("passes", "rows", "seconds")
LEVEL = 0.05
BUDGET, NEED = 100.0, 0.6
TIE = 1e-3
BOOT, BOOT_SEED = 10000, 20261225
B_GROUPS = 128                                        # the batches per pass of the declared groups are counted at this size
INF = math.inf


# ------------------------------------------------------------------ reading
def num(x):
    return INF if x is None else float(x)


class Cell:
    """The runs of one method on one problem. `runs` serve every target and unit, unless `chosen[(target, unit)]` exists (tuned Adam has one
    configuration for each target and each unit of work, design, Section 4). `timed`: runs made alone on a machine (timing.py)."""

    def __init__(self):
        self.runs, self.chosen, self.timed, self.timed_chosen, self.info = None, {}, None, {}, {}

    def pick(self, target, unit):
        """(runs that decide, are the seconds those of a machine that runs nothing else?)"""
        if unit == "seconds" and (self.timed or self.timed_chosen):
            return near(self.timed_chosen, target, unit) or self.timed, True
        return near(self.chosen, target, unit) or near(self.chosen, target, "passes") or self.runs, False


def near(d, target, unit):
    return next((r for (t, u), r in d.items() if u == unit and math.isclose(t, target, rel_tol=1e-6)), None)


def spent(point, unit):
    p, s, _, m = (list(point) + [0.0])[:4]             # compiled and PyTorch runs have no matrix passes
    return num(p) + num(m or 0) if unit == "passes" else num(p) if unit == "rows" else num(s)


def cost(run, target, unit, budget=BUDGET):
    """Cost of a run at the first checkpoint within the budget whose gap is at or below the target; infinite if there is none."""
    for q in run["points"]:
        if q[0] > budget + 1e-9:
            break
        if q[2] is not None and num(q[2]) <= target:
            return spent(q, unit)
    return INF


def cut_short(run, target):
    """True for a run that was stopped, by design, at a larger gap than the target: it says nothing on this target (not run, never a failure)."""
    return str(run.get("status", "")).startswith("stopped: reached") and run["points"][-1][0] < BUDGET and cost(run, target, "rows") == INF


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


def figure(cell, target, unit):
    """{"v": median cost, "k": seeds that arrive, "n": seeds, "end": what was spent at the end of the budget, "alone": seconds measured alone,
    "scaled": the timed seed did not arrive}; None: not run, or not run down to this target."""
    runs, alone = cell.pick(target, unit)
    if not runs or any(cut_short(r, target) for r in runs):
        return None
    if alone:
        return timed_figure(cell, runs, target)
    c = by_seed(runs, lambda r: cost(r, target, unit))
    return {"v": middle(c.values()), "k": sum(x < INF for x in c.values()), "n": len(c), "alone": False, "scaled": False,
            "end": statistics.median([budget_cost(r, unit) for r in runs])}


def timed_figure(cell, timed, target):
    """Seconds measured alone: median of the repetitions. The ten reporting seeds, not the timed one, decide whether the method arrives; when they
    arrive and the timed seed does not, the figure is (their median passes) x (seconds per pass of the timed runs). A method timed with a longer
    budget (L-BFGS, in its favour; timing.py, BUDGET_OF) or without reporting runs (scikit-learn) is judged on the timed runs."""
    v = statistics.median([cost(r, target, "seconds", INF) for r in timed])
    out = {"v": v, "k": int(v < INF), "n": 1, "alone": True, "scaled": False, "end": statistics.median([budget_cost(r, "seconds") for r in timed])}
    runs = near(cell.chosen, target, "seconds") or near(cell.chosen, target, "passes") or cell.runs
    if runs and not any(cut_short(r, target) for r in runs) and max(r["points"][-1][0] for r in timed) <= BUDGET + 1:
        d = by_seed(runs, lambda r: cost(r, target, "rows"))
        out["k"], out["n"], m = sum(x < INF for x in d.values()), len(d), middle(d.values())
        if m == INF:
            out["v"] = INF
        elif v == INF:
            pace = [num(q[1]) / q[0] for q in (r["points"][-1] for r in timed) if q[0] > 0]
            out["v"], out["scaled"] = (m * statistics.median(pace), True) if pace else (INF, False)
    return out


def budget_cost(run, unit):
    """What a run would have spent at the end of the budget: its last point, extended in proportion if it stopped before."""
    q = run["points"][-1]
    if unit == "rows":
        return BUDGET
    grow = BUDGET / q[0] if 0 < q[0] < BUDGET else 1.0
    return BUDGET + grow * num(q[3] or 0) if unit == "passes" else grow * num(q[1])


class Data:
    """cells[(problem, lam, method)] and what is known of the problems."""

    def __init__(self, label):
        self.label, self.cells, self.meta = label, {}, {}

    def cell(self, problem, lam, method):
        return self.cells.setdefault((problem, lam, method), Cell())

    def methods(self, lam=None):
        return sorted({m for _, l, m in self.cells if lam in (None, l)})

    def problems(self, suite=None, lam=None):
        return sorted({p for p, l, _ in self.cells if lam in (None, l) and suite in (None, suite_of(p))})

    def value(self, problem, lam, method, target, unit):
        """Figure of a method, or of the best of several ("x,y"): the smallest median cost among those that were run."""
        got = [figure(self.cells[k], target, unit) for m in method.split(",") if (k := (problem, lam, m)) in self.cells]
        got = [g for g in got if g]
        return min(got, key=lambda g: (g["v"], g["end"])) if got else None


def suite_of(problem):
    return problem.split("_")[0]                      # cc18, cc18rms, promise, imdb, senteval: a setting is a suite of its own here


def locked():
    """None when results on fresh problems may be read, else the reason (adam/tools/get_data.py; the lock of the design, Section 8)."""
    import get_data
    return get_data.frozen_problem()


def read_results(folder):
    """The JSON lines of adam/recognized/README.md, Section 4. A line of a fresh problem is refused while the method is not frozen."""
    D, reason = Data(str(folder)), None
    status = problem_status()
    for f in sorted(Path(folder).glob("*/*.jsonl")):
        if f.parent.name == "ref":
            continue
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            name = r.get("problem") or r.get("dataset") or r.get("name")
            if is_fresh(status, name):
                reason = reason or locked() or "open"
                if reason != "open":
                    raise PermissionError(f"{name}: result of a fresh problem, not read: {reason}")
            add_line(D, name, r, timed=bool(r.get("timed")) or f.parent.name == "timing" or f.stem.startswith("timing"))
    return D


def add_line(D, name, r, timed):
    method = r["method"] + (":default" if r.get("track") == "default" else "")
    c = D.cell(name, r.get("lam_name") or (r["lam"] if isinstance(r.get("lam"), str) else "main"), method)
    runs = [x for x in r.get("runs") or [] if x.get("points")]
    choice = r.get("choice")                           # {"target": 1e-3, "unit": "passes"} or None: the runs serve this target and this unit only
    if choice:
        (c.timed_chosen if timed else c.chosen)[(float(choice["target"]), choice["unit"])] = runs
    elif timed:
        c.timed = runs
    else:
        c.runs = runs
    c.info = {k: r.get(k) for k in ("source", "node", "note", "role", "error")}
    c.info["limited"] = bool(c.info.get("limited")) or any(str(x.get("status", "")).startswith("stopped: time") for x in runs)
    D.meta.setdefault(name, {}).update({k: r[k] for k in ("n", "d", "K", "disturbed") if r.get(k)})


def read_bench(evaluator=None, stage="A", root=ROOT):
    """The cells of the study (adam/bench/README.md, Section 5): development data, used to test this file. Their seconds come from pools."""
    import drive
    global _REG
    _REG = {}                                          # these problems belong to no recognized suite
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
def registry():
    """TASKS of the suite modules that exist."""
    out = {}
    for m in ("cc18", "promise", "text"):
        if (ROOT / "adam" / "recognized" / (m + ".py")).exists():
            try:
                out.update(getattr(__import__(m), "TASKS", {}))
            except Exception as e:                     # its problems have then no status: they are treated as fresh (is_fresh)
                print(f"stats.py: {m}.py cannot be read ({type(e).__name__}: {e})", file=sys.stderr)
    return out


_REG = None


def tasks():
    global _REG
    if _REG is None:
        _REG = registry()
    return _REG


def problem_status():
    s = {k: v["status"] for k, v in tasks().items()}
    for r in cc18_csv():                               # also when the suite module is absent
        for p in ("cc18_", "cc18rms_"):
            s.setdefault(p + r["task_id"], "opened" if r["status"] == "opened" else "fresh")
    return s


def is_fresh(status, problem):
    """A problem of a recognized suite whose status is unknown counts as fresh."""
    return status.get(problem, "fresh" if suite_of(problem) in SUITES else "opened") == "fresh"


def cc18_csv():
    f = ROOT / "adam" / "dev2" / "recognized" / "cc18_tasks.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def expected():
    """The problems of the primary test: every task of the suite but those opened before and those with n d K > 1e9 (design, Section 1)."""
    return sorted(f"cc18_{r['task_id']}" for r in cc18_csv() if r["status"] != "opened" and float(r["n_d_K"]) <= 1e9)


def family(problem):
    return (tasks().get(problem) or {}).get("family") or problem


def title(problem):
    return (tasks().get(problem) or {}).get("title") or problem


def size(D, problem):
    m = dict((tasks().get(problem) or {}).get("expected") or {})
    m.update(D.meta.get(problem, {}))
    return m.get("n"), m.get("d"), m.get("K")


def groups(D, problem):
    """The groups declared in the design, Section 6 (sizes only)."""
    n, d, K = size(D, problem)
    if not (n and d and K):
        return ()
    cc = sys.modules.get("cc18")
    if hasattr(cc, "groups") and problem in cc.TASKS:
        return tuple(cc.groups(problem))
    m, D_ = math.ceil(n / B_GROUPS), (K - 1) * d
    return ("fewer than 10 batches" if m < 10 else "10 to 78 batches" if m <= 78 else "more than 78 batches",
            "D up to 100" if D_ <= 100 else "D from 101 to 1024" if D_ <= 1024 else "D above 1024",
            "two classes" if K == 2 else "more than two classes")


GROUPS = ("fewer than 10 batches", "10 to 78 batches", "more than 78 batches", "D up to 100", "D from 101 to 1024", "D above 1024",
          "two classes", "more than two classes")


# ------------------------------------------------------------------ tests
def sign_p(w, l):
    """Exact two-sided sign test (ties left out)."""
    n = w + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(max(w, l), n + 1)) / 2 ** n) if n else 1.0


def threshold(n, level=LEVEL / len(PRIMARY)):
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


def log_ratio(a, b):
    """log(a / b); 0 when both fail or when they differ by less than TIE."""
    if a == INF and b == INF:
        return 0.0
    if a == INF or b == INF:
        return INF if a == INF else -INF
    r = math.log(a / b)
    return 0.0 if abs(r) <= TIE else r


def summary(rows):
    """Counts and tests of a list of rows {"problem", "family", "a", "b", "a_end", "b_end"}."""
    x = [log_ratio(r["a"], r["b"]) for r in rows]
    arrive = [r["a"] < INF and r["b"] < INF for r in rows]
    charged = []
    for r, v in zip(rows, x):                          # convention "budget"
        if r["a"] == INF and r["b"] < INF and r["a_end"] > 0:
            v = max(0.0, math.log(r["a_end"] / r["b"]))
        elif r["b"] == INF and r["a"] < INF and r["b_end"] > 0:       # end 0: diverged at once, nothing to charge: stays infinite
            v = min(0.0, math.log(r["a"] / r["b_end"]))
        charged.append(v)
    w, l = sum(v < 0 for v in x), sum(v > 0 for v in x)
    raw = [math.log(r["a"] / r["b"]) if ok else None for r, ok in zip(rows, arrive)]
    fam = defaultdict(list)
    for r, v, g in zip(rows, x, raw):
        fam[r["family"]].append((v, g))
    fx = [family_value([v for v, _ in p]) for p in fam.values()]
    p1, s1 = signed_ranks(x)
    p2, s2 = signed_ranks(charged)
    both = [v for v in raw if v is not None]
    return {"n": len(rows), "win": w, "loss": l, "tie": len(rows) - w - l, "both_fail": sum(r["a"] == INF == r["b"] for r in rows),
            "a_arrives": sum(r["a"] < INF for r in rows), "b_arrives": sum(r["b"] < INF for r in rows), "both_arrive": len(both),
            "win10": sum(v < math.log(0.9) for v in x), "loss10": sum(v > -math.log(0.9) for v in x),
            "sign_p": sign_p(w, l), "wilcoxon": {"extreme": (p1, s1), "budget": (p2, s2)},
            "mean": interval([[v] for v in both]), "mean_family": interval([[g for _, g in p if g is not None] for p in fam.values()]),
            "families": len(fam), "family_win": sum(v < 0 for v in fx), "family_loss": sum(v > 0 for v in fx),
            "range": (math.exp(min(both)), math.exp(max(both))) if both else None}


def family_value(v):
    v = sorted(v)
    a, b = v[(len(v) - 1) // 2], v[len(v) // 2]
    return 0.0 if a == -b else (a + b) / 2             # -inf and +inf: a tie


def compare(D, ours, other, target, unit, problems, lam="main"):
    """Every figure of a pair of methods at a target and in a unit, with the declared groups."""
    rows, missing, alone, scaled, partial, limited = [], [], True, [], [], []
    for p in problems:
        a, b = D.value(p, lam, ours, target, unit), D.value(p, lam, other, target, unit)
        if a is None or b is None:
            missing.append(p)
            continue
        alone = alone and (unit != "seconds" or (a["alone"] and b["alone"]))
        partial += [p] if any(D.value(p, lam, m, target, unit) is None for m in (ours + "," + other).split(",")) else []
        limited += [p] if any(D.cells[(p, lam, m)].info["limited"] for m in (ours + "," + other).split(",") if (p, lam, m) in D.cells) else []
        scaled += [p] if a["scaled"] or b["scaled"] else []
        rows.append({"problem": p, "family": family(p), "groups": groups(D, p), "a": a["v"], "b": b["v"], "a_end": a["end"], "b_end": b["end"],
                     "ka": (a["k"], a["n"]), "kb": (b["k"], b["n"])})
    out = summary(rows)
    out.update(target=target, unit=unit, rows=rows, missing=missing, alone=alone, scaled=scaled, partial=partial, limited=limited,
               disturbed=[p for p in problems if unit == "seconds" and D.meta.get(p, {}).get("disturbed")],
               groups={g: summary([r for r in rows if g in r["groups"]]) for g in GROUPS})
    return out


def seeds(D, ours, other, problem, target, unit, lam="main"):
    """Paired information over the seeds of one problem: the same seed on both sides. Ten seeds: the sign probability is at least 0.002."""
    c = []
    for m in (ours, other):
        got = [(figure(D.cells[k], target, unit)["v"], k) for x in m.split(",") if (k := (problem, lam, x)) in D.cells and D.cells[k].pick(target, unit)[0]]
        c.append(by_seed(D.cells[min(got)[1]].pick(target, unit)[0], lambda r: cost(r, target, unit)) if got else {})
    x = [log_ratio(c[0][s], c[1][s]) for s in c[0] if s in c[1]]
    w, l = sum(v < 0 for v in x), sum(v > 0 for v in x)
    ok = sorted(math.exp(v) for v in x if abs(v) < INF)
    return {"pairs": len(x), "win": w, "loss": l, "tie": len(x) - w - l, "sign_p": sign_p(w, l), "wilcoxon": signed_ranks(x)[0],
            "ratio": (statistics.median(ok), ok[0], ok[-1]) if ok else None}


# ------------------------------------------------------------------ profiles
def costs(D, methods, target, unit, problems, lam="main"):
    """Array problems x methods of costs (infinite: does not arrive; nan: not run)."""
    T = np.full((len(problems), len(methods)), np.nan)
    for i, p in enumerate(problems):
        for j, m in enumerate(methods):
            v = D.value(p, lam, m, target, unit)
            if v:
                T[i, j] = v["v"]
    return T


def performance(T):
    """Dolan and More, Benchmarking optimization software with performance profiles, Math. Program. 91 (2002) 201-213: ratio of each cost to the
    smallest one of the problem (infinite for a failure; a problem that no method solves stays in the denominator)."""
    T = np.where(np.isnan(T), INF, T)
    best = T.min(1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(T), T / best, INF)


def share(values, at):
    """Share of the problems whose value is at most each of `at` (More and Wild, SIAM J. Optim. 20 (2009) 172-191, for costs)."""
    v = sorted(x for x in values if x < INF)
    return [bisect.bisect_right(v, t * (1 + 1e-12)) / len(values) for t in at]


# ------------------------------------------------------------------ held-out rows (design, Section 7)
HELD_TOL = 0.005                                      # half a point of accuracy


def held_runs(D, problem, lam, methods):
    """{method: [[passes, matrix passes, gap, loss, error rate], ...] per run} for the runs that carry held-out figures (suite.py, field "held")."""
    out = {}
    for m in methods:
        c = D.cells.get((problem, lam, m)) or Cell()
        for r in (c.runs or []) + [x for v in c.chosen.values() for x in v]:
            at = {round(q[0], 4): q for q in r["points"]}
            h = [[q[0], num(q[3]), num(q[2]), num(e[1]), num(e[2])] for e in r.get("held") or [] if (q := at.get(round(e[0], 4)))]
            if h:
                out.setdefault(m, []).append(h)
    return out


def settled(runs):
    """{method: (passes, gap)} from which the error rate on the held-out rows stays within HELD_TOL of its final value: the median error at the last
    point of the runs of the method that ends with the smallest gap. Median over the runs; infinite passes and gap 0 if it never settles."""
    if not runs:
        return {}
    end = min(runs, key=lambda m: statistics.median([h[-1][2] for h in runs[m]]))
    final = statistics.median([h[-1][4] for h in runs[end]])
    out = {}
    for m, hs in runs.items():
        at = []
        for h in hs:
            i = len(h)
            while i and abs(h[i - 1][4] - final) <= HELD_TOL + 1e-12:
                i -= 1
            at.append((h[i][0] + h[i][1], h[i][2]) if i < len(h) else (INF, 0.0))
        out[m] = (statistics.median([a for a, _ in at]), statistics.median([g for _, g in at]))
    return out


# ------------------------------------------------------------------ verdict
def judge(rs):
    """Adds to each primary comparison: Holm probabilities and "better" / "worse" / "open" (rule in the header)."""
    s = holm([r["sign_p"] for r in rs])
    wx = {c: holm([r["wilcoxon"][c][0] for r in rs]) for c in ("extreme", "budget")}
    for i, r in enumerate(rs):
        r["sign_holm"], r["wilcoxon_holm"], r["need"] = s[i], {c: wx[c][i] for c in wx}, threshold(r["n"])
        r["family_need"] = threshold(r["families"])

        def holds(count, side):
            return r["need"] is not None and count >= r["need"] and all(
                wx[c][i] < LEVEL and r["wilcoxon"][c][1] == side for c in wx)
        r["state"] = "better" if holds(r["win"], -1) else "worse" if holds(r["loss"], 1) else "open"
        r["family_better"] = r["family_need"] is not None and r["family_win"] >= r["family_need"]
        # groups: sign test, Holm over the groups of this primary test at 5 % / 4, so that all the groups together stay below 5 %
        g = {k: v for k, v in r["groups"].items() if v["n"]}
        for (k, v), p in zip(g.items(), holm([v["sign_p"] for v in g.values()])):
            v["state"] = "open" if p >= LEVEL / len(rs) else "better" if v["win"] > v["loss"] else "worse"
    return rs


def primary(D, ours=OURS, adam=ADAM, problems=None, lam=PRIMARY_LAM):
    return judge([compare(D, ours, adam, t, u, problems, lam) for t, u in PRIMARY])


def sentences(rs, count=PRIMARY_N):
    """(sentences allowed by Section 6 of the design, remarks that must accompany them), from the four primary comparisons alone."""
    S = {(r["target"], r["unit"]): r["state"] for r in rs}
    remarks = []
    for r in rs:
        w = f"gap {r['target']:g}, {r['unit']}"
        if r["missing"] or r["n"] != count:
            remarks.append(f"INCOMPLETE: {w}: {r['n']} problems of {count}")
        if not r["alone"]:
            remarks.append(f"NOT VALID: {w}: seconds that were not measured alone on a machine")
        if r["partial"]:
            remarks.append(f"INCOMPLETE: {w}: one arm of a side was not run on {', '.join(r['partial'])}")
        if r["limited"]:
            remarks.append(f"{w}: some runs met the time limit of suite.py before 100 passes (counted as they stand) on {', '.join(r['limited'])}")
        if r["disturbed"]:
            remarks.append(f"{w}: the machine was disturbed during the timing of {', '.join(r['disturbed'])}")
        if r["scaled"]:
            remarks.append(f"{w}: the timed seed of one side did not arrive, its ten seeds did: seconds = passes x seconds per pass on {', '.join(r['scaled'])}")
        if r["state"] == "better" and not r["family_better"]:
            remarks.append(f"{w}: the count by raw-data family ({r['family_win']} of {r['families']}, {r['family_need']} needed) does not confirm it")
    if any(m.startswith(("INCOMPLETE", "NOT VALID")) for m in remarks):
        return ["No sentence of Section 6 is allowed: the test is not complete."], remarks
    out = []
    if all(v == "better" for v in S.values()):
        out.append("More efficient than Adam on this suite.")
    elif all(v == "worse" for v in S.values()):
        out.append("Worse than Adam everywhere on this suite.")
    else:
        for t in (1e-3, 1e-6):
            p, s = S[(t, "passes")], S[(t, "seconds")]
            at = f"At a gap of {t:g}: "
            if p == s == "better":
                out.append(at + "more efficient than Adam on this suite, at this gap.")
            elif p == "better":
                out.append(at + "reads less data than Adam, and is " + ("slower." if s == "worse" else "not faster (no difference in seconds is established)."))
            elif s == "better":
                out.append(at + "faster than Adam" + (", and reads more data." if p == "worse" else "; no difference in passes is established."))
            elif p == s == "worse":
                out.append(at + "worse than Adam, in passes and in seconds.")
            else:
                out.append(at + "no advantage over Adam is established (passes: %s, seconds: %s)." % tuple(
                    {"open": "no difference established", "worse": "worse"}[v] for v in (p, s)))
        if S[(1e-6, "seconds")] == "better" and S[(1e-3, "seconds")] != "better":
            out.append("Faster when high precision is wanted.")
    for r in rs:
        if r["state"] != "better":
            names = {s: [g for g, v in r["groups"].items() if v.get("state") == s] for s in ("better", "worse", "open")}
            if names["better"]:
                out.append(f"Gap {r['target']:g}, {r['unit']}: better in the declared groups {'; '.join(names['better'])}; not in the others "
                           f"({'; '.join(g + (' (worse)' if g in names['worse'] else '') for g in names['worse'] + names['open']) or 'none'}).")
    return out, remarks


# ------------------------------------------------------------------ text output
def fmt(x):
    return "--" if x is None else "inf" if x == INF else f"{x:.3g}"


def show(r):
    w = r["wilcoxon"]
    L = [f"gap {r['target']:g}, {r['unit']}: {r['win']} wins, {r['loss']} losses, {r['tie']} ties ({r['both_fail']} both failing) of {r['n']}; by 10 % or "
         f"more: {r['win10']} / {r['loss10']}; arrive: {r['a_arrives']} / {r['b_arrives']}",
         f"   sign p {r['sign_p']:.3g}, Wilcoxon p {w['extreme'][0]:.3g} (failure = largest rank), {w['budget'][0]:.3g} (failure = budget)"
         + (f"; Holm: sign {r['sign_holm']:.3g}, Wilcoxon {r['wilcoxon_holm']['extreme']:.3g} / {r['wilcoxon_holm']['budget']:.3g}; "
            f"{r['need']} wins needed: {r['state'].upper()}" if "state" in r else ""),
         f"   ratio ours / other where both arrive ({r['both_arrive']}): geometric mean {fmt(r['mean'][0])} [{fmt(r['mean'][1])}, {fmt(r['mean'][2])}]"
         f", by families [{fmt(r['mean_family'][1])}, {fmt(r['mean_family'][2])}]" + (f", range {fmt(r['range'][0])} to {fmt(r['range'][1])}" if r["range"] else ""),
         f"   families: {r['family_win']} wins, {r['family_loss']} losses of {r['families']}"
         + ("" if r["alone"] else "   (seconds measured in pools: indicative)") + (f"   NOT RUN: {', '.join(r['missing'])}" if r["missing"] else "")]
    L.append("   groups (wins-losses-ties): " + "; ".join(
        f"{g} {v['win']}-{v['loss']}-{v['tie']}" + (f" {v['state']}" if v.get("state", "open") != "open" else "") for g, v in r["groups"].items() if v["n"]))
    return "\n".join(L)


def arguments(ap):
    ap.add_argument("--results", default=str(ROOT / "adam/results/recognized")); ap.add_argument("--bench", action="store_true")
    ap.add_argument("--stage", default="A"); ap.add_argument("--evaluator", default="~/adam-study-v2/evaluator")
    ap.add_argument("--ours", default=OURS); ap.add_argument("--adam", default=None); ap.add_argument("--lam", default="main")
    ap.add_argument("--suite", default=PRIMARY_SUITE)


def source(a):
    """(data, problems of the primary test, method, Adam)"""
    if a.bench:
        D = read_bench(a.evaluator, a.stage)
        return D, D.problems(), a.ours, a.adam or "adam"
    D = read_results(a.results)
    return D, expected() if (a.suite, a.lam) == (PRIMARY_SUITE, PRIMARY_LAM) else D.problems(a.suite, a.lam), a.ours, a.adam or ADAM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("verdict", "pair", "seeds", "list")); ap.add_argument("names", nargs="*")
    ap.add_argument("--gaps", default="1e-3,1e-6"); arguments(ap)
    a = ap.parse_args()
    D, P, ours, adam = source(a)
    gaps = [float(x) for x in a.gaps.split(",")]
    print(f"# {D.label}, lam {a.lam}: {len(P)} problems")
    if a.command == "list":
        print("problems:", " ".join(D.problems()), "\nmethods:", " ".join(D.methods()))
    elif a.command == "verdict":
        rs = primary(D, ours, adam, P, a.lam)
        for r in rs:
            print(show(r))
        ok, remarks = sentences(rs, len(P) if a.bench else PRIMARY_N)
        print("\nWhat Section 6 of the design allows:", *["  " + s for s in ok], *["  remark: " + s for s in remarks], sep="\n")
    elif a.command == "pair":
        for t in gaps:
            for u in UNITS:
                print(show(compare(D, a.names[0], a.names[1], t, u, P, a.lam)))
    else:
        for t in gaps:
            for u in UNITS:
                r = seeds(D, a.names[0], a.names[1], a.names[2], t, u, a.lam)
                print(f"{a.names[2]}, gap {t:g}, {u}: {r['win']}-{r['loss']}-{r['tie']} over {r['pairs']} seeds, sign p {r['sign_p']:.3g}, Wilcoxon p "
                      f"{r['wilcoxon']:.3g}, ratio " + ("--" if not r["ratio"] else "%.3g [%.3g, %.3g]" % r["ratio"]))


if __name__ == "__main__":
    main()
