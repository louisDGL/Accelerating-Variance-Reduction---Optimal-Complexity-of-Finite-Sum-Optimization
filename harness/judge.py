"""Comparisons of a method with the stored costs of the others, by the rules of the final test (adam/recognized/stats.py).

The figures: a cost is the median over the seeds of what a run had spent when it first reached the gap; a method arrives on a task when six seeds of ten do.
A task is won when the cost is smaller; tasks of one family count once in the tests. Reads: rows whose gradient was computed at one point, divided by n, plus
every other reading of the rows. Strict: the rows that enter a matrix are counted once more."""
import functools
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT / "adam" / "bench", ROOT / "adam" / "recognized"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
INF = float("inf")
GAPS = (1e-2, 1e-3, 1e-6)
UNITS = ("reads", "strict", "arithmetic")
OURS = ("ramp", "ct_adam", "rampsaga", "ct_adam12r:default", "grit_ref:default")          # programs of the study
AT = [0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 48, 58, 70, 85, 100]


NAMES = {"adam": "Adam, tuned on each task", "adam_one": "Adam, one setting for all the tasks", "adam_default": "Adam, step 0.001", "adam_metric": "Adam in the column scales of Ramp, tuned",
         "ramp": "Ramp", "rampsaga": "RampSAGA alone", "ct_adam": "CT-Adam", "laplace": "Laplace propagation (2003)", "pub_point_saga": "Point-SAGA (2016)", "pub_bs_point_saga": "BS-Point-SAGA (2020)",
         "pub_spdhg": "SPDHG, one row (2017)", "pub_da_spdhg": "SPDHG, growing step (2017)", "pub_saga": "SAGA (2014)", "pub_sag": "SAG (2013)", "pub_sag_ls": "SAG with line search (2013)", "pub_svrg": "SVRG (2013)",
         "pub_katyusha": "Katyusha (2016)", "pub_sdca": "dual coordinate ascent (2012)", "pub_isgd": "implicit SGD", "lbfgs": "L-BFGS", "newton_exact": "Newton", "newton_cg_sub": "Newton-CG on a sample", "bp_tron": "trust-region Newton",
         "bp_ssn_unit": "subsampled Newton", "bp_nim": "NIM, incremental Newton", "sketchysaga_nys": "SketchySAGA (Nystrom)", "sketchysaga_ssn": "SketchySAGA (sampled Newton)", "sf_prodigy": "Prodigy", "sf_sfadam": "schedule-free Adam",
         "zm_adan2": "Adan", "zp_adahessian": "AdaHessian", "zp_shampoo": "Shampoo", "zp_soap": "SOAP", "zp_sophia": "Sophia", "zv_mars": "MARS"}
TWINS = ("ct_adam12r:default", "grit_ref:default")          # other programs of the same two methods: not shown


def name(m):
    """Readable name of a stored method."""
    base, _, track = m.partition(":")
    scaled = base.startswith("pub_") and base.endswith("P")
    out = NAMES.get(m) or NAMES.get(base[:-1] if scaled else base, base)
    return out + (", in Ramp's scales" if scaled else "") + (", published settings" if track else "")


@functools.lru_cache(None)
def opponents():
    """{task: {"title", "family", "n", "d", "K", ridge: {"difficulty", "cost", "curve"}}}, made by collect.py."""
    return json.load(gzip.open(HERE / "opponents.json.gz", "rt"))["tasks"]


@functools.lru_cache(None)
def lp_big():
    """Laplace propagation on the tasks of more than 300 unknowns, where the study did not run it (harness/ideas/lpstore_run.py, code adam/recognized/gritl_big.c, records
    adam/results/recognized_lp_big/): {task: {ridge: {"cost": {"laplace": {gap: [reads, strict, arithmetic, seconds]}}}}}, the format of opponents.json.gz; {} without the file."""
    f = HERE / "opponents_lp_big.json.gz"
    try:
        return json.load(gzip.open(f, "rt"))["tasks"] if f.exists() else {}
    except (OSError, ValueError, KeyError):
        return {}


def best_names():
    """The stored rivals that the tables print: best* alone, and best* with the records of lp_big() when they exist ("published_lp")."""
    return ("adam", "ramp", "published") + (("published_lp",) if lp_big() else ())


@functools.lru_cache(None)
def sets():
    return json.loads((HERE / "sets.json").read_text())


def key(gap):
    return f"{gap:g}"


@functools.lru_cache(None)
def reference(task, lam="main"):
    """(F(0), F*, certificate) of the reference value against which the runs of a task are measured (adam/results/recognized/ref, the file that engine.load reads);
    None for a task without such a file (made-up problems, networks): those are not filtered by covered()."""
    f = ROOT / "adam" / "results" / "recognized" / "ref" / f"{task}__{lam}.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    return r["f0"], r["fref"], r.get("cert")


_DROPPED = set()


def covered(task, gap, lam="main"):
    """The study's rule (CERT_FACTOR of adam/bench/core.py, also Data.valid of stats.py): a cost at a gap is scored only if the certificate of the reference value is at most
    gap x (F(0) - F*) / CERT_FACTOR; a reference value without certificate covers no gap. Each gap dropped is said once, on stderr. Guard added on 1 January 2027."""
    ref = reference(task, lam)
    if ref is None:
        return True
    from core import CERT_FACTOR
    f0, fref, cert = ref
    ok = cert is not None and CERT_FACTOR * cert <= gap * (f0 - fref) * (1 + 1e-12)
    if not ok and (task, gap, lam) not in _DROPPED:
        _DROPPED.add((task, gap, lam))
        have = "no certificate" if cert is None else f"certificate {cert / (f0 - fref):.1e} of F(0) - F*"
        print(f"note: {task}, ridge {lam}: the gap {gap:g} is not scored, the reference value has {have} (at most {gap / CERT_FACTOR:.0e} is needed)", file=sys.stderr)
    return ok


def published(task, lam="main"):
    """Every method of the study's roster that is neither ours nor an Adam."""
    return [m for m in opponents()[task][lam]["cost"] if m not in OURS and not m.startswith("adam")]


def stored(task, method, gap, unit="reads", lam="main"):
    """Stored cost; None when the method was not run there, infinite when it does not arrive. method "published": the best of all the published ones on this task."""
    if method == "published":
        v = [c for m in published(task, lam) if (c := stored(task, m, gap, unit, lam)) is not None]
        return min(v) if v else None
    if method in ("published_lp", "laplace_big"):       # best* with Laplace propagation beyond 300 unknowns (lp_big); laplace_big: those records alone
        c = lp_big().get(task, {}).get(lam, {}).get("cost", {}).get("laplace", {}).get(key(gap))
        e = None if c is None else INF if c[UNITS.index(unit)] is None else None if c[UNITS.index(unit)] == 0 else c[UNITS.index(unit)]
        if e is not None and not covered(task, gap, lam):
            e = None
        if method == "laplace_big":
            return e
        v = [x for x in (stored(task, "published", gap, unit, lam), e) if x is not None]
        return min(v) if v else None
    c = opponents().get(task, {}).get(lam, {}).get("cost", {}).get(method, {}).get(key(gap))
    if c is None or not covered(task, gap, lam):
        return None
    v = c[UNITS.index(unit)]
    return INF if v is None else None if v == 0 else v


def middle(v):
    v = list(v)
    return statistics.median(v) if v and sum(x < INF for x in v) >= 0.6 * len(v) - 1e-9 else INF


# ------------------------------------------------------------------ the record of a method on a set
def digest(results, gaps=GAPS):
    """What is kept of the runs of `engine.evaluate`: {task: {"cost": {gap: {unit: [one figure a seed]}}, "status", "pace", "curve", "held", "error"}}."""
    import engine
    out = {}
    for t, r in results.items():
        runs = r["runs"]
        d = out[t] = {"cost": {key(g): {u: [_short(engine.cost(x, g, u)) for x in runs] for u in UNITS} for g in gaps}}
        d["status"] = {s: sum(x["status"] == s for x in runs) for s in sorted({x["status"] for x in runs})}
        last = [x["points"][-1] for x in runs if x["points"][-1][0] > 0]
        if last:                                        # multiplications of a pass, for the runs that do not arrive
            d["work"] = _short(statistics.median(q[5] / q[0] for q in last))
        if r.get("adam_pass") and last:                 # time of a pass, in passes of plain Adam in numpy on the same machine at the same moment
            d["pace"] = _short(statistics.median(q[1] / q[0] for q in last) / r["adam_pass"])
        d["curve"] = curve(runs)
        if any(x["held"] for x in runs):
            d["held"] = _short(statistics.median(x["held"][0] for x in runs if x["held"]))
        if any(x.get("memory") for x in runs):
            d["memory"] = max(x["memory"] for x in runs)
        if e := next((x["error"] for x in runs if x.get("error")), None):
            d["error"] = e
    return out


def _short(x):
    return None if not math.isfinite(x) else float(f"{x:.4g}")


def curve(runs):
    """Median over the seeds of the smallest gap so far, at the reads of AT."""
    out = []
    for at in AT:
        got = [min(q[2] for q in r["points"] if q[0] <= at + 1e-9) for r in runs if r["points"][0][0] <= at and (r["status"] == "arrived" or r["points"][-1][0] >= at - 1)]
        if got and len(got) >= 0.6 * len(runs):
            out.append([at, float(f"{statistics.median(got):.3g}")])
    return out


def shown(points, method=""):
    """{reads: gap} of a stored curve, without what comes after the end of the runs: the runs of tuned Adam stop at the gap 1e-6 that they were tuned for, all the others at 1e-9."""
    out, end = {}, 1e-6 if method == "adam" else 1e-9
    for at, gap in points:
        out[at] = gap
        if gap <= end:
            break
    return out


def mine(record, task, gap, unit="reads"):
    """Median cost of a record on a task (None: not run at this gap)."""
    c = record["tasks"].get(task, {}).get("cost", {}).get(key(gap))
    if c is None or not covered(task, gap, record.get("lam", "main")):
        return None
    return middle(INF if x is None else x for x in c[unit])


# ------------------------------------------------------------------ comparison
def against(record, other, gap, unit="reads", tasks=None):
    """The figures of the final test for a record against a stored method, or against another record. rows: the tasks one by one."""
    import stats
    rows, lam = [], record["lam"]
    for t in tasks or record["tasks"]:
        a = mine(record, t, gap, unit)
        b = mine(other, t, gap, unit) if isinstance(other, dict) else stored(t, other, gap, unit, lam)
        if a is None or b is None:
            continue
        z = opponents().get(t, {})
        most = 100.0
        if unit == "arithmetic":                        # what 100 passes cost: of ours, and of a gradient method
            most = 200.0 * z["n"] * z["d"] * z["K"] if z else INF
        rows.append({"most": (record["tasks"][t].get("work", 1.0) * 100 if unit == "arithmetic" else 100.0, most), "problem": t, "family": z.get("family", t), "a": a, "b": b, "a_end": 100.0, "b_end": 100.0, "x": stats.log_ratio(a, b), "difficulty": z.get(lam, {}).get("difficulty"), "two": z.get("K") == 2})
    if not rows:
        return None
    s = stats.summary(rows, 0.0, False)
    s["rows"], s["ratio"] = rows, ratio(rows)
    s["p"], s["side"] = s["wilcoxon"]["extreme"]
    return s


def number(x, digits=3):
    return "-" if x is None else "never" if x == INF else f"{x:.{digits}g}" if x < 1000 else f"{x:.0f}"


class Ratio(float):
    """A median ratio of costs. Where one of the two does not arrive, the 100 passes of the budget stand for its cost: the true ratio of this task is larger (ours is missing) or smaller (the other is).
    more, less: with infinite costs in their place the median would be larger, or smaller: it is a bound, written ">5.6", "<0.4", or "~1.2" when it could move both ways.
    neither: on the task in the middle none of the two arrives; the ratio is 1 for the count. never: ours arrives on none of these tasks."""
    more = less = neither = never = False

    def __str__(self):
        return "never" if self.never else "neither" if self.neither else ("~" if self.more and self.less else ">" if self.more else "<" if self.less else "") + number(float(self))


def ratio(rows):
    x = sorted((_charged(r), r["a"] == INF, r["b"] == INF) for r in rows)
    k, mid = len(x), statistics.median(v for v, _, _ in x)
    out = Ratio(math.exp(mid))
    out.more = statistics.median(INF if a and not b else v for v, a, b in x) > mid
    out.less = statistics.median(-INF if b and not a else v for v, a, b in x) < mid
    out.neither = all(a and b for _, a, b in (x[(k - 1) // 2], x[k // 2]))
    out.never = k > 1 and all(a for _, a, _ in x)
    return out


def _charged(r):
    a, b = (min(v, m) for v, m in zip((r["a"], r["b"]), r.get("most", (100.0, 100.0))))
    return 0.0 if abs(math.log(a / b)) < 1e-3 else math.log(a / b)


def words(s):
    """"31 won, 9 lost, 1 tied, median ratio 0.62" """
    if s is None:
        return "not comparable"
    tie = f", {s['tie']} tied" if s["tie"] else ""
    if s["n"] > 1 and s["a_arrives"] == 0:
        return f"{s['win']} won, {s['loss']} lost{tie}; it arrives on none of the {s['n']} tasks, the other on {s['b_arrives']}"
    lost = f"; it does not arrive on {s['n'] - s['a_arrives']} of {s['n']}, the other on {s['n'] - s['b_arrives']}" if s["a_arrives"] < s["n"] else ""
    return f"{s['win']} won, {s['loss']} lost{tie}, median ratio {s['ratio']}{lost}"


def chance(p, side):
    if side == 0 or p >= 0.05:
        return "could be chance"
    return ("better" if side < 0 else "worse") + (f", p = {p:.2g}" if p >= 1e-4 else ", p < 0.0001")


def state(r):
    """What went wrong on a task, in a few words: "" when nothing did."""
    n = sum(r["status"].values())
    for k, text in (("error", "ERROR"), ("diverged", "diverged"), ("limit of time", "out of time"), ("gave up", "came back early")):
        if m := r["status"].get(k):
            return text + (f" ({m} of {n} runs)" if m < n else "")
    return ""


def table(record, tasks=None, gaps=(1e-3, 1e-6), others=None):
    """One line per task: reads to each gap, for this method and for the others (by default best_names(): best*+LP is added when opponents_lp_big.json.gz exists)."""
    others = best_names() if others is None else others
    names = {"adam": "Adam", "ramp": "Ramp", "published": "best*", "published_lp": "best+LP"}
    out = [" " * 45 + "".join(f"| reads to gap {g:g}".ljust(9 + 8 * len(others)) for g in gaps), f"{'task':12} {'':15} {'n':>6} {'d':>4} {'K':>3} " + "".join("|" + f"{'mine':>7}" + "".join(f"{names.get(o, o):>8}" for o in others) for _ in gaps) + "|  time"]
    for t in tasks or record["tasks"]:
        z, r = opponents().get(t, {}), record["tasks"][t]
        cells = "".join("|" + f"{number(mine(record, t, g)):>7}" + "".join(f"{number(stored(t, o, g, lam=record['lam'])):>8}" for o in others) for g in gaps)
        out.append(f"{t:12} {z.get('title', '')[:15]:15} {z.get('n', 0):>6} {z.get('d', 0):>4} {z.get('K', 0):>3} {cells}|{number(r.get('pace'), 2):>6}  {state(r)}".rstrip())
    return "\n".join(out)


def groups(record, other, gap, unit="reads"):
    """The comparison by difficulty and by number of classes: where does the method win?"""
    s = against(record, other, gap, unit)
    out = []
    for name, f in (("easy", lambda r: r["difficulty"] == "up to 20"), ("middle", lambda r: r["difficulty"] == "21 to 60"), ("hard", lambda r: r["difficulty"] == "more than 60"),
                    ("two classes", lambda r: r["two"]), ("more classes", lambda r: not r["two"])):
        rows = [r for r in s["rows"] if f(r)]
        if rows:
            out.append((name, len(rows), sum(r["x"] < 0 for r in rows), sum(r["x"] > 0 for r in rows), ratio(rows)))
    return out
