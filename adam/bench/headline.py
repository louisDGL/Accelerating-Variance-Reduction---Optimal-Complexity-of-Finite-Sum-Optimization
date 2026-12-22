#!/usr/bin/env python3
"""Analysis tool of the benchmark of the Adam study: from the stored result files to the tables, the headline
ratios and the registered verdict. It applies paper/adam/process/BENCH_PROTOCOL.md (Sections 1 to 8 and
Amendment 1) literally and was written BEFORE the results existed. It runs no optimizer: it only reads
adam/results/bench/<track>/<lam>/<dataset>/<method>.json (or <method>__b<b>.json), _timing.json and
_sklearn_ref.json. Python 3.9, numpy only (matplotlib only inside `profiles`). Run from the repository root:

  python3 adam/bench/headline.py status   [--lam main] [--track scaled] [--b 128]
        which cells exist, are stale or missing, per dataset and role
  python3 adam/bench/headline.py table    --lam main [--group heldout] [--latex FILE]
        per dataset: every method with its role, selected configuration, "edge" flag, passes to 1e-6 and to 1e-9 as
        median [min, max] with k/10, updates to 1e-6, matrix passes, protocol seconds, memory; tuned then default
  python3 adam/bench/headline.py headline --candidate NAME [--lam main] [--b 128] [--json FILE]
        headline ratios in passes and in seconds per group and denominator, win criteria at this lam, default
        track, scikit-learn (indicative)
  python3 adam/bench/headline.py criteria --candidate NAME
        the win criteria over lam main and ill together
  python3 adam/bench/headline.py profiles --candidate NAME --out FILE.pdf [--group heldout] [--lams main,ill]
        performance profiles (Dolan and More) over the (dataset, lam) pairs of a group, passes and seconds, 1e-6
  python3 adam/bench/headline.py selftest
        constructed result trees in a temporary folder, one case per rule: PASS or FAIL per case, non-zero exit on
        a failure

Every command takes --root DIR (default adam/results/bench). The expected methods (to tell a missing cell from a
method that does not exist) come from, in this order: DIR/_roster.json if present; for the default root, the SPEC
of the files of adam/bench/methods read statically (nothing is executed) together with the stored files; for
another root, every method that has a result file anywhere under DIR/<track>.

Where the protocol is silent or ambiguous the reading least favourable to the candidate is implemented and a note
is printed (list: NOTES below). --allow-stale exists on `status` and `table` only, for checking that files written
before Amendment 1 are read correctly: it never produces a headline.
"""
import argparse
import ast
import contextlib
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[1]
sys.path.insert(0, str(BENCH))
import drive  # noqa: E402  (standard library only; gives HELD_OUT, SEEN, SPARSE)

DEFAULT_ROOT = "adam/results/bench"
INF = float("inf")

# Section 4: "Budget: 100 passes. A run that does not reach a target within the budget counts as a failure for
# that target."
BUDGET = 100.0
# Section 3: "Targets are relative gaps ... of 1e-3, 1e-6 (headline, the paper's precision) and 1e-9."
HEAD, DEEP, LOW = "1e-06", "1e-09", "0.001"
# A1.5: "The selected configuration of every method runs on seeds 10 to 19 (ten, instead of five)."
N_SEEDS, NEED = 10, 6
SEEDS_A15 = list(range(10, 20))

# Section 2: "Held-out data (16 public datasets of the LIBSVM collection ...): dense: a9a, w8a, ijcnn1, phishing,
# mushrooms, covtype_bin, covtype, sensorless, shuttle, letter, pendigits, satimage, usps; sparse text: rcv1,
# realsim, news20." These 16 are the group "registered".
REGISTERED = ["a9a", "w8a", "ijcnn1", "phishing", "mushrooms", "covtype_bin", "covtype", "sensorless", "shuttle",
              "letter", "pendigits", "satimage", "usps", "rcv1", "realsim", "news20"]
# A1.2: "The held-out set is now the 13 untouched datasets (the nine of A1.1 and these four)."
HELD_OUT = list(drive.HELD_OUT)
# A1.1: "These seven are no longer called held-out: they form the group 'seen during design'".
SEEN = list(drive.SEEN)
SPARSE = set(drive.SPARSE)
assert len(HELD_OUT) == 13 and len(REGISTERED) == 16 and len(SEEN) == 7 and set(SEEN) < set(REGISTERED)
assert set(HELD_OUT) == (set(REGISTERED) - set(SEEN)) | {"connect4", "protein", "seismic", "codrna"}
assert SPARSE < set(REGISTERED) and SPARSE < set(HELD_OUT)
# A1.9: "A headline restricted to the dense datasets is printed next to it and labelled as restricted."
GROUPS = {
    "heldout": HELD_OUT,
    "registered": REGISTERED,
    "dense-heldout": [d for d in HELD_OUT if d not in SPARSE],
    "dense-registered": [d for d in REGISTERED if d not in SPARSE],
    "seen": SEEN,
}
RESTRICTED = {"dense-heldout", "dense-registered"}
GROUP_TEXT = {
    "heldout": "13 held-out datasets (A1.2, primary)",
    "registered": "16 registered datasets (Section 2, as registered)",
    "dense-heldout": "RESTRICTED to the 10 dense held-out datasets (A1.9; no registered criterion)",
    "dense-registered": "RESTRICTED to the 13 dense registered datasets (A1.9; no registered criterion)",
    "seen": "7 datasets seen during design (A1.1; reported separately, no registered criterion)",
    "b-sensitivity": "3 datasets of the batch-size sensitivity (A1.8; not the registered headline)",
}
# A1.8: "Datasets: mushrooms, w8a, sensorless (all untouched), with MNIST as a development control".
B_SENS = ["mushrooms", "w8a", "sensorless"]
# Section 6, item 12: "Minibatch Adam and SGD with tuned schedules, for the 1e-3 target only (they do not reach
# 1e-6)." The only methods whose result files may lack the 1e-6 target (method files adam.py and sgd.py).
ONLY_1E3 = {"adam", "sgd"}
# A1.3: "Each method has a role: published ..., study baseline ..., candidate (one primary candidate, frozen by
# Amendment 2), arm (the secondary candidate and the other corners of the merged design: same tables, outside
# the headline)."
ROLES = ("published", "study-baseline", "candidate", "arm")
# A1.3: "The headline ratio of Section 7 is computed against (i) the best published method per dataset, as
# registered, and (ii) the best of the published methods and the study baselines."
DENOMS = {"i": ("published",), "ii": ("published", "study-baseline")}
DENOM_TEXT = {"i": "(i) the published methods", "ii": "(ii) the published methods and the study baselines"}
UNIT = {"passes": "passes", "seconds": "s"}

NOTES = [
    "N1 reach (A1.5): a method reaches 1e-6 on a dataset when at least 6 of its 10 seeds do; its passes are the "
    "median over the ten seeds with a failure counted as infinite. Recomputed here from the per-seed values and "
    "from the checkpoints, and compared with the stored summary.",
    "N2 ties (protocol silent): 'the method to beat with the smallest median' is, among tied methods, the one that "
    "reaches on the most seeds; the candidate is 'the best' only with a strictly smaller median (ties are counted "
    "separately). Least favourable to the candidate.",
    "N3 neither reaches (A1.6 d, e; protocol silent on e in that case): the dataset is left out of the geometric "
    "mean, and it still counts as above 1.25 if the candidate reaches on fewer seeds than the method to beat "
    "that reaches on the most seeds. Least favourable to the candidate.",
    "N4 seconds (Section 4; choice of the specification of this tool): protocol seconds are those of _timing.json "
    "(one process, median of three repetitions of seed 10). Whether a method reaches is decided by the ten "
    "reporting seeds (A1.5), not by the timed seed. The budget of 100 passes is replaced by the seconds of the "
    "full run of the method concerned (median of the three 'seconds_total'): candidate fails -> (seconds of the "
    "candidate's full run)/(smallest seconds among the methods to beat), 'at least'; only the candidate reaches "
    "-> (its seconds)/(smallest full-run seconds among the methods to beat), 'at most'.",
    "N5 seconds, cases the protocol does not cover (least favourable reading): (a) a candidate that reaches on "
    "the ten seeds but whose timed seed does not is counted as failing in seconds; (b) a method to beat in the "
    "same situation has no protocol seconds: the seconds headline of the group is 'not available'; (c) a "
    "candidate that cannot run on a dataset has no full run: the largest full-run seconds among the methods to "
    "beat stands in for it; (d) a candidate whose timed run stopped before the budget (divergence) is charged "
    "seconds-per-pass times 100 if that is larger; (e) a timing entry whose configuration differs from the "
    "selected one, or that is absent, makes the seconds headline 'not available'.",
    "N6 methods restricted to the 1e-3 target (Section 6, item 12: 'they do not reach 1e-6') are treated as not "
    "reaching 1e-6; their result file is still required (a missing one makes the headline incomplete). Only adam "
    "and sgd may lack the 1e-6 target; any other file without it, or without a 1e-6 summary where 1e-6 is a "
    "target and reportable, is unusable (a missing cell), never a silent failure that would leave a denominator.",
    "N7 criteria from bounds: a mean flagged 'at least' is NOT MET when the bound is on the wrong side of the "
    "threshold (the bound decides) and NOT MET (not established) otherwise; a mean flagged 'at most' is MET only "
    "when the bound itself is below the threshold; a mean with both flags is neither a bound nor an estimate and "
    "establishes nothing.",
    "N8 no-tuning rule (Section 7, A1.2; protocol silent on the denominators, on lam and on seconds): evaluated "
    "against denominators (i) and (ii), at lam main and ill, in passes and in seconds, all required. A dataset "
    "where the candidate has no default configuration stored counts as not reached. Least favourable to the "
    "candidate.",
    "N9 result files count only with ten reporting seeds (A1.5); others are listed as stale and ignored. A stale "
    "or unreadable file of the candidate or of a method to beat is a missing cell. So is a file whose reporting "
    "seeds or runs are not the seeds 10 to 19 (A1.5; Section 8: tuning and reporting seeds disjoint), or whose "
    "per-seed passes are contradicted by its own checkpoints.",
    "N10 roles (A1.3; protocol silent on inconsistent roles): a method whose role differs between its method file, "
    "the roster and its result files (any dataset, any lam) enters every denominator that one of its roles enters; "
    "the named candidate must have the role 'candidate' or 'arm' in every source. Least favourable to the "
    "candidate.",
]


# ------------------------------------------------------------------ small helpers
def num(x):
    """Result files store non-finite numbers as strings (JSON has no inf)."""
    return float(x) if isinstance(x, str) else x


def rel(path):
    """Path printed relative to the repository root when it is inside it (never an absolute home path)."""
    try:
        return os.path.relpath(Path(path).resolve(), ROOT) if ROOT in Path(path).resolve().parents \
            or Path(path).resolve() == ROOT else str(path)
    except (OSError, ValueError):
        return str(path)


def g4(x):
    if x is None:
        return "-"
    return "inf" if not math.isfinite(x) else f"{x:.4g}"


def gmean(v):
    return float(np.exp(np.mean(np.log(np.asarray(v, dtype=float))))) if len(v) else float("nan")


def same_cfg(a, b):
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if abs(x - y) > 1e-9 * max(abs(x), abs(y), 1e-300):
                return False
        elif x != y:
            return False
    return True


def cfg_text(cfg):
    if not cfg:
        return "(none)"
    return ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in cfg.items())


# ------------------------------------------------------------------ reading one result file
def target_stats(summary, runs, key, where, warn):
    """A1.5: "A method reaches a target on a dataset when at least six of its ten seeds do; its passes (or
    seconds) to the target are the median over the ten seeds with a failure counted as infinite, so the median is
    finite exactly when at least six seeds reach the target. Tables print median [min, max] and k/10."
    Recomputed from "passes_per_seed" and compared with what run.summarize stored and with the checkpoints."""
    s = summary.get(key)
    if s is None:
        return None                               # not a target of this method, or not reportable on this dataset
    target = float(key)
    ps = [None if p is None else float(p) for p in s["passes_per_seed"]]
    n = len(ps)
    need = NEED if n == N_SEEDS else n // 2 + 1   # n != 10 only under --allow-stale (format check)
    hit = sorted(p for p in ps if p is not None)
    k = len(hit)
    med = float(np.median(sorted(hit + [INF] * (n - k)))) if n else INF
    reach = k >= need
    if reach != math.isfinite(med):
        warn(f"{where} {key}: internal disagreement between the six-of-ten rule and the median")
    if not reach:
        med = INF
    stored = s.get("passes_median")
    # run.summarize stores the median rounded to 6 significant digits: relative rounding error at most 5e-6
    if (stored is None) != (not reach) or (reach and abs(stored - med) > 6e-6 * abs(med)):
        warn(f"{where} {key}: stored passes_median {stored} disagrees with the value recomputed from "
             f"passes_per_seed ({med:.8g}, {k}/{n}); the recomputed value is used")
    if s.get("reached") != k or s.get("seeds") != n:
        warn(f"{where} {key}: stored reached/seeds {s.get('reached')}/{s.get('seeds')} disagree with "
             f"passes_per_seed ({k}/{n})")
    upd = []
    # per-seed values contradicted by the file's own checkpoints: the cell is unusable (read_cell), never used as is
    corrupt = not runs or not all("points" in r for r in runs) or len(runs) != n
    if corrupt:
        warn(f"{where} {key}: {len(runs)} runs with checkpoints for {n} per-seed values; the cell is not used")
    else:
        for i, r in enumerate(runs[:n]):
            first = None
            for p in r["points"]:
                if p[0] > BUDGET + 1e-9:
                    break
                gap = num(p[2])
                if gap is not None and gap <= target:
                    first = p
                    break
            if (first is None) != (ps[i] is None) or (first is not None and abs(first[0] - ps[i]) > 1e-6):
                warn(f"{where} {key}: seed index {i}: passes_per_seed {ps[i]} disagrees with the checkpoints "
                     f"({None if first is None else first[0]}); the cell is not used")
                corrupt = True
            upd.append(INF if first is None else float(first[4]))
    updates = float(np.median(upd)) if upd and reach else None      # median over the seeds, failures infinite
    if updates is not None and not math.isfinite(updates):
        updates = None
    return {"k": k, "n": n, "reach": reach, "med": med, "lo": hit[0] if hit else None,
            "hi": hit[-1] if hit else None, "updates": updates, "pool_seconds": s.get("seconds_median"),
            "corrupt": corrupt}


def parse_track(blk, which, where, warn):
    runs = blk.get("runs") or []
    summ = blk.get("summary") or {}
    out = {"cfg": (blk.get("selected") if which == "tuned" else blk.get("cfg")) or {}, "n_runs": len(runs),
           HEAD: target_stats(summ, runs, HEAD, where, warn), DEEP: target_stats(summ, runs, DEEP, where, warn),
           LOW: target_stats(summ, runs, LOW, where, warn),       # Section 5: "passes ... to each target"
           "matrix": max((num(r.get("matrix_passes", 0.0)) or 0.0 for r in runs), default=None),
           "memory": max((r.get("memory_floats", 0) or 0 for r in runs), default=None),
           "edge": False, "configs": None, "ext": None}
    if which == "tuned":
        edge = blk.get("selected_at_edge_of_tried_values") or {}
        out.update(edge=any(edge.values()), configs=blk.get("configurations"),
                   ext=blk.get("extension_configurations"))
    return out


def read_cell(path, dataset, lam, track, b, warn):
    where = f"{dataset}/{path.name}"
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        warn(f"{where}: unreadable ({type(e).__name__}); ignored")
        return {"status": "bad", "why": "unreadable file", "method": path.stem.split("__b")[0]}
    stem = path.stem.split("__b")[0]
    cell = {"status": "ok", "method": d.get("method", stem), "role": d.get("role", "published"),
            "needs_dense": bool(d.get("needs_dense")), "n_seeds": len(d.get("reporting_seeds", [])),
            "info": {k: d.get(k) for k in ("n", "d", "K", "lam", "cert")}, "why": ""}
    bad = [f"{k} = {d.get(k)!r} (expected {v!r})" for k, v in
           (("method", stem), ("dataset", dataset), ("lam_name", lam), ("track", track)) if d.get(k) != v]
    if d.get("b", 128) != b:
        bad.append(f"b = {d.get('b')!r} (expected {b})")
    if bad:
        warn(f"{where}: the content does not match its path: {'; '.join(bad)}; ignored")
        cell.update(status="bad", why="content does not match the path")
        return cell
    if d.get("budget_passes", BUDGET) != BUDGET:
        warn(f"{where}: budget_passes = {d.get('budget_passes')} (the protocol says 100)")
    cell["has_head"] = HEAD in [f"{t:g}" for t in d.get("targets_of_method", [])]
    reportable = [f"{t:g}" for t in d.get("reportable_targets", [])]
    cell["tuned"] = parse_track(d["tuned"], "tuned", where + " tuned", warn)
    cell["default"] = parse_track(d["default"], "default", where + " default", warn) if d.get("default") else None
    # A1.5 / specification: "A result file counts only if it has ten reporting seeds"
    if cell["n_seeds"] != N_SEEDS:
        cell.update(status="stale", why=f"{cell['n_seeds']} reporting seeds instead of ten")
        return cell
    for trk in ("tuned", "default"):
        t = cell[trk]
        if t is not None and (t["n_runs"] != N_SEEDS or any(t[key] is not None and t[key]["n"] != N_SEEDS
                                                           for key in (LOW, HEAD, DEEP))):
            warn(f"{where} {trk}: ten reporting seeds declared but the runs or summaries do not have ten; ignored")
            cell.update(status="bad", why="runs or summaries do not have ten seeds")
        elif t is not None and any(t[key] is not None and t[key]["corrupt"] for key in (LOW, HEAD, DEEP)):
            cell.update(status="bad", why=f"{trk} track: per-seed passes contradicted by the checkpoints")
        elif t is not None and sorted(r.get("seed", -1) for r in (d.get(trk) or {}).get("runs", [])) != SEEDS_A15:
            warn(f"{where} {trk}: the runs are not the seeds 10 to 19 of A1.5; ignored")
            cell.update(status="bad", why=f"{trk} track: runs not on the seeds 10 to 19 (A1.5)")
        elif t is not None and cell["has_head"] and HEAD in reportable and t[HEAD] is None:
            # 1e-6 is a target of the method and reportable here, but the summary has no 1e-6 entry: without this
            # rule the method would silently count as not reaching 1e-6 and leave the denominators
            warn(f"{where} {trk}: 1e-6 is a target of the method and reportable, but the summary has no '{HEAD}' "
                 f"entry; ignored")
            cell.update(status="bad", why=f"{trk} track: no 1e-6 summary")
    if not cell["has_head"] and cell["method"] not in ONLY_1E3:
        # Section 6, item 12: only minibatch Adam and SGD are compared at 1e-3 only
        warn(f"{where}: 1e-6 is not a target of this method, which is not one of the methods of Section 6, item 12 "
             f"({', '.join(sorted(ONLY_1E3))}); ignored")
        cell.update(status="bad", why="1e-6 not among its targets (Section 6, item 12)")
    if sorted(d.get("reporting_seeds") or []) != SEEDS_A15:
        # A1.5: "seeds 10 to 19"; Section 8: "The seeds of tuning and of reporting are disjoint"
        warn(f"{where}: ten reporting seeds, but not the seeds 10 to 19 of A1.5: {d.get('reporting_seeds')}; ignored")
        cell.update(status="bad", why="reporting seeds are not 10 to 19 (A1.5)")
    return cell


# ------------------------------------------------------------------ roster (expected methods)
def spec_static(path):
    """role / needs_dense of a method file, read from the literal SPEC dictionary without executing the file."""
    out = {"role": "published", "needs_dense": False}
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict) and any(
                isinstance(t, ast.Name) and t.id == "SPEC" for t in node.targets):
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and k.value in ("role", "needs_dense"):
                    try:
                        out[k.value] = ast.literal_eval(v)
                    except ValueError:
                        return None
            return out
    return None


def build_roster(root, track, warn):
    """Expected methods. Sources, all of them together (a later source never removes a method): DIR/_roster.json
    if present; for the default root the SPEC of every file of adam/bench/methods (read statically); every result
    file under DIR/<track> (all lam). Every role met for a method in any source is kept in "roles" (note N10), and
    "needs_dense" holds only if every source says so (a missing file is then a missing cell, never 'not
    applicable', unless all sources agree)."""
    root = Path(root)
    explicit = root / "_roster.json"
    roster, src = {}, []

    def add(m, role, dense, where):
        if m not in roster:
            roster[m] = {"role": role, "needs_dense": dense, "roles": {role}}
            return
        e = roster[m]
        if role != e["role"] or dense != e["needs_dense"]:
            warn(f"{where}: role/needs_dense ({role!r}, {dense}) differ from ({e['role']!r}, {e['needs_dense']}) "
                 f"seen before for {m}; least favourable reading: every denominator that one of its roles enters "
                 f"(note N10), and 'not applicable' only if every source says needs_dense")
        e["roles"].add(role)
        e["needs_dense"] = e["needs_dense"] and dense

    if explicit.exists():
        src.append(rel(explicit))
        for m, v in json.loads(explicit.read_text()).items():
            add(m, v.get("role", "published"), bool(v.get("needs_dense")), rel(explicit))
    if root.resolve() == (ROOT / DEFAULT_ROOT).resolve():
        src.append("the SPEC of the files of adam/bench/methods (read statically)")
        for f in sorted((BENCH / "methods").glob("*.py")):
            if f.name.startswith("_"):
                continue
            sp = spec_static(f)
            if sp is None:
                # a method whose role cannot be read could be a method to beat: no headline until it is readable
                warn(f"methods/{f.name}: SPEC not readable statically; its role is unknown, which stops headline, "
                     f"criteria and profiles")
                sp = {"role": "unreadable SPEC", "needs_dense": False}
            add(f.stem, sp["role"], bool(sp["needs_dense"]), f"methods/{f.name}")
    src.append("the methods that have a result file under " + rel(root / track))
    for f in sorted((root / track).glob("*/*/*.json")):
        if f.name.startswith("_"):
            continue
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        m = d.get("method", f.stem.split("__b")[0])
        add(m, d.get("role", "published"), bool(d.get("needs_dense")),
            f"{f.parent.parent.name}/{f.parent.name}/{f.name}")
    return roster, ", ".join(src)


# ------------------------------------------------------------------ one (track, lam, b) of a result tree
class Tree:
    def __init__(self, root, track="scaled", lam="main", b=128, roster=None):
        self.root, self.track, self.lam, self.b = Path(root), track, lam, b
        self.warnings, self.cells, self.timing, self.sklearn, self.folders = [], {}, {}, {}, []
        self.roster, self.roster_source = roster if roster is not None else build_roster(root, track, self.warn)
        base = self.root / track / lam
        for dd in (sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []):
            ds = dd.name
            self.folders.append(ds)
            for f in sorted(dd.glob("*.json")):
                if f.name.startswith("_"):
                    continue
                tail = f.stem.split("__b")[1] if "__b" in f.stem else "128"
                if not tail.isdigit() or int(tail) != b:
                    continue
                c = read_cell(f, ds, lam, track, b, self.warn)
                self.cells[(ds, c["method"])] = c
                if c["status"] == "ok" and c["method"] in self.roster \
                        and c["role"] != self.roster[c["method"]]["role"]:
                    self.warn(f"{ds}/{f.name}: role '{c['role']}' in the file, '{self.roster[c['method']]['role']}' "
                              f"in the roster; the method enters every denominator that one of its roles enters "
                              f"(note N10, A1.3)")
                if c["method"] not in self.roster:
                    self.roster[c["method"]] = {"role": c.get("role", "published"),
                                                "needs_dense": c.get("needs_dense", False),
                                                "roles": {c.get("role", "published")}}
                elif c.get("role") is not None:
                    self.roster[c["method"]].setdefault("roles", {self.roster[c["method"]]["role"]}).add(c["role"])
            tf = dd / ("_timing.json" if b == 128 else f"_timing__b{b}.json")
            tm = self.read_side(tf, ds)
            if tm is not None:
                # a timing file whose content names another cell (copied or moved) is not used: a method without
                # tuned hyperparameter has the configuration {} everywhere, so the check of the configuration
                # would not catch it (checker)
                wrong = [f"{k} = {tm.get(k)!r}" for k, v in (("dataset", ds), ("lam_name", lam), ("track", track),
                                                              ("b", b)) if k in tm and tm[k] != v]
                if wrong:
                    self.warn(f"{ds}/{tf.name}: its content does not match its path ({'; '.join(wrong)}); treated "
                              f"as absent")
                    tm = None
            if tm is not None:
                if tm.get("repetitions") != 3 or tm.get("seed") != SEEDS_A15[0]:
                    self.warn(f"{ds}/{tf.name}: repetitions {tm.get('repetitions')}, seed {tm.get('seed')} "
                              f"(expected 3 repetitions of seed 10)")
                newer = [f.name for f in dd.glob("*.json") if not f.name.startswith("_")
                         and f.stat().st_mtime > tf.stat().st_mtime]
                if newer:
                    self.warn(f"{ds}/{tf.name} is older than {len(newer)} result file(s) of its folder (file "
                              f"dates): check that the timing was made after them")
                self.timing[ds] = tm
            sk = self.read_side(dd / "_sklearn_ref.json", ds)
            if sk is not None:
                self.sklearn[ds] = sk
        unknown = sorted({c["role"] for c in self.cells.values() if c.get("role") not in ROLES + (None,)})
        if unknown:
            self.warn(f"unknown role(s) {unknown}: such methods enter no denominator")

    def warn(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)

    def read_side(self, path, ds):
        """A timing or scikit-learn file; an unreadable one is reported and treated as absent."""
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError) as e:
            self.warn(f"{ds}/{path.name}: unreadable ({type(e).__name__}); treated as absent")
            return None

    def stale(self):
        return sorted((ds, m, c["why"]) for (ds, m), c in self.cells.items() if c["status"] in ("stale", "bad"))

    def cell(self, ds, m):
        """A1.6 (f): "A method that cannot be run on a dataset (for instance a dense metric on sparse data) is
        treated on that dataset as not reaching any target." -> status "na". Any other absent file -> "missing"."""
        c = self.cells.get((ds, m))
        if c is not None:
            return c
        if self.roster.get(m, {}).get("needs_dense") and ds in SPARSE:
            return {"status": "na", "method": m, "role": self.roster[m]["role"], "why": "dense-only method, "
                    "sparse dataset (A1.6 f)"}
        return {"status": "missing", "method": m, "role": self.roster.get(m, {}).get("role"), "why": "no file"}

    def role(self, ds, m):
        c = self.cells.get((ds, m))
        if c is not None and c["status"] == "ok":
            return c["role"]
        return self.roster.get(m, {}).get("role")

    def methods(self, ds, roles, exclude=()):
        return [m for m in sorted(self.roster) if m not in exclude and self.role(ds, m) in roles]

    def roles_of(self, m):
        e = self.roster.get(m, {})
        return set(e.get("roles", {e.get("role")}))

    def beat_methods(self, roles, cand):
        """A1.3 with note N10: the methods of a denominator are those for which one of the roles met in any source
        (roster, method file, any result file of the track, any lam) is one of `roles`; never the candidate."""
        return [m for m in sorted(self.roster) if m != cand and self.roles_of(m) & set(roles)]

    def timing_entry(self, ds, m, trk, cfg):
        tm = self.timing.get(ds)
        if tm is None:
            return "no timing file", None
        e = tm.get("methods", {}).get(m, {}).get(trk)
        if e is None:
            return f"no entry for {m} ({trk}) in the timing file", None
        if not same_cfg(e.get("cfg"), cfg):
            return f"the timed configuration of {m} ({trk}) is not the stored one", None
        return "ok", e


# ------------------------------------------------------------------ value of a method on a dataset
def value(tree, ds, m, trk, metric):
    """Returns status "ok" (the method has a run: `reach`, `v`), "na" (cannot run there: not reaching),
    "notrack" (no default configuration stored: not reaching), "missing" (missing cell), "unavailable" (seconds
    asked and no usable timing entry)."""
    c = tree.cell(ds, m)
    if c["status"] == "na":
        return {"status": "na", "reach": False, "v": INF, "k": 0, "n": N_SEEDS, "full": None, "why": c["why"]}
    if c["status"] != "ok":
        return {"status": "missing", "why": "no file" if c["status"] == "missing" else "stale or unusable file"}
    t = c[trk]
    if t is None:
        return {"status": "notrack", "reach": False, "v": INF, "k": 0, "n": N_SEEDS, "full": None,
                "why": "no default configuration stored"}
    h = t[HEAD]
    if h is None:                                 # Section 6, item 12 (note N6)
        h = {"k": 0, "n": N_SEEDS, "reach": False, "med": INF, "lo": None, "hi": None}
    out = {"status": "ok", "reach": h["reach"], "v": h["med"] if h["reach"] else INF, "k": h["k"], "n": h["n"],
           "lo": h["lo"], "hi": h["hi"], "full": None, "why": ""}
    if metric == "passes":
        # A1.6 (b): "the passes to 1e-9 and the number of seeds reaching it are printed next to every 1e-6 figure"
        out["deep"] = cell_text(t[DEEP], not c.get("has_head", True))
        return out
    # Section 4: "Time: wall-clock seconds of the optimization loop including all setup ..., on one core with
    # single-threaded BLAS, all methods of a table on the same node; median of three repetitions for the selected
    # configurations."
    state, e = tree.timing_entry(ds, m, trk, t["cfg"])
    if state != "ok":
        return {"status": "unavailable", "why": state}
    s6 = e.get("seconds_to_1e-06_median")
    raw = e.get("seconds_to_1e-06") or []
    # run.py time: the median of the three repetitions if all three reach, else null; checked like passes_median
    if h["reach"] or s6 is not None:
        ok3 = len(raw) == 3 and all(x is not None for x in raw)
        if (s6 is None) == ok3 or (ok3 and abs(float(np.median([num(x) for x in raw])) - num(s6))
                                   > 1e-6 * abs(num(s6))):
            return {"status": "unavailable", "why": f"the timing entry of {m} ({trk}) is inconsistent: median "
                                                    f"{s6} for the repetitions {raw}"}
    reps = [num(x) for x in raw if x is not None]
    full = float(np.median([num(x) for x in e["seconds_total"]]))
    full_c = full
    if e.get("passes_total", BUDGET) < BUDGET - 1.0 and e.get("seconds_per_pass_median") is not None:
        full_c = max(full, num(e["seconds_per_pass_median"]) * BUDGET)          # note N5 (d)
    out.update(full=full, full_c=full_c, lo=min(reps) if reps else None, hi=max(reps) if reps else None,
               untimed=bool(h["reach"] and s6 is None), timed_only=bool(not h["reach"] and s6 is not None),
               reach=bool(h["reach"] and s6 is not None), v=float(num(s6)) if h["reach"] and s6 is not None else INF)
    return out


def show(v, metric):
    if v["status"] == "na":
        return "not applicable (A1.6 f): not reached"
    if v["status"] == "notrack":
        return "no default configuration: not reached"
    if v["status"] in ("missing", "unavailable"):
        return f"{v['status']} ({v['why']})"
    kn = f"{v['k']}/{v['n']}"
    deep = f" (1e-9: {v['deep']})" if metric == "passes" and v.get("deep") else ""
    if not v["reach"]:
        extra = "; reaches on the ten seeds but not in the timed run" if v.get("untimed") else ""
        return f"not reached ({kn}{extra}){deep}"
    if metric == "seconds":
        return (f"{g4(v['v'])} s (median of three timed repetitions of seed 10, range [{g4(v['lo'])}, "
                f"{g4(v['hi'])}]; seeds reaching 1e-6 in passes {kn})")
    return f"{g4(v['v'])} [{g4(v['lo'])}, {g4(v['hi'])}] {UNIT[metric]} {kn}{deep}"


# ------------------------------------------------------------------ ratio of one dataset, and of a group
def dataset_row(tree, ds, cand, denom, metric, cand_trk="tuned"):
    """Section 7: "the geometric mean of the ratio (passes of the candidate)/(passes of the best published method
    on that dataset), and the same ratio in seconds; with the number of datasets on which the candidate is the
    best, and the worst ratio."
    A1.6 (d): "if the candidate does not reach 1e-6 on a dataset where the best method to beat does, the ratio is
    recorded as 'above 100/(passes of that method)', enters the geometric mean at that lower bound (the mean is
    then printed as 'at least'), and the dataset counts as above 1.25. If the candidate reaches it and no method
    to beat does, the ratio enters at (its passes)/100 (the mean is then 'at most'). If neither does, the dataset
    is left out of the geometric mean and the number of such datasets is printed next to it."
    A1.6 (e): "For the criterion 'no dataset above 1.25', a dataset where the candidate reaches 1e-6 on fewer
    seeds than the method to beat with the smallest median also counts as above 1.25." """
    row = {"dataset": ds, "missing": [], "unavailable": [], "notes": [], "ratio": None, "flag": "", "kind": "undefined",
           "above": False, "above_why": "", "best": None, "best_text": "", "win": False, "tie": False,
           "win_all": False}
    cv = value(tree, ds, cand, cand_trk, metric)
    row["cand_text"] = show(cv, metric)
    if cv["status"] == "missing":
        row["missing"].append((ds, cand, cv["why"]))
    elif cv["status"] == "unavailable":
        row["unavailable"].append(f"{ds}: {cv['why']}")
    beats = {}
    for m in tree.beat_methods(DENOMS[denom], cand):
        v = value(tree, ds, m, "tuned", metric)
        if v["status"] == "missing":
            row["missing"].append((ds, m, v["why"]))
        elif v["status"] == "unavailable":
            row["unavailable"].append(f"{ds}: {v['why']}")
        else:
            beats[m] = v
            if v.get("untimed"):                  # note N5 (b)
                row["unavailable"].append(f"{ds}: {m} reaches 1e-6 on {v['k']}/{v['n']} seeds but its timed run "
                                          f"does not: it has no protocol seconds")
            if v.get("timed_only"):
                row["notes"].append(f"{m}: its timed seed reaches 1e-6 but it does not reach on the ten seeds "
                                    f"({v['k']}/{v['n']}): not counted as reaching (A1.5)")
    if cv["status"] in ("missing", "unavailable") or row["unavailable"]:
        return row
    if cv.get("untimed"):                         # note N5 (a)
        row["notes"].append("the candidate reaches on the ten seeds but not in the timed run: counted as failing "
                            "in seconds")
    reachers = {m: v for m, v in beats.items() if v["reach"]}
    if reachers:
        best_v = min(v["v"] for v in reachers.values())
        tied = [m for m in reachers if reachers[m]["v"] == best_v]
    else:
        best_v, tied = INF, list(beats)           # all medians infinite: note N3
    best_k = max((beats[m]["k"] for m in tied), default=0)
    best_m = min((m for m in tied if beats[m]["k"] == best_k), default=None)   # note N2
    row["best"] = best_m if reachers else None
    row["best_text"] = f"{best_m}: {show(beats[best_m], metric)}" if reachers else "no method to beat reaches 1e-6"
    if cv["reach"] and reachers:
        row.update(kind="both", ratio=cv["v"] / best_v)
        row["win"], row["tie"] = cv["v"] < best_v, cv["v"] == best_v
    elif reachers:
        budget = BUDGET
        if metric == "seconds":
            budget = cv.get("full_c")
            if budget is None:                    # note N5 (c)
                budget = max(v["full"] for v in beats.values() if v.get("full") is not None)
                row["notes"].append("the candidate has no run here: the largest full-run seconds among the "
                                    "methods to beat stands in for its full run")
        row.update(kind="cand-fails", ratio=budget / best_v, flag=">=")
    elif cv["reach"]:
        budget = BUDGET
        if metric == "seconds":
            fulls = [v["full"] for v in beats.values() if v.get("full") is not None]
            if not fulls:
                row["unavailable"].append(f"{ds}: no full-run seconds of a method to beat")
                return row
            budget = min(fulls)
        row.update(kind="only-cand", ratio=cv["v"] / budget, flag="<=", win=True)
    else:
        row["kind"] = "neither"
    if metric == "passes":
        why = []
        if row["kind"] == "cand-fails":
            why.append("the candidate does not reach 1e-6 where a method to beat does (A1.6 d)")
        if row["kind"] == "both" and row["ratio"] > 1.25:
            why.append(f"ratio {row['ratio']:.4g}")
        if cv["k"] < best_k and beats and row["kind"] != "cand-fails":
            why.append(f"the candidate reaches on {cv['k']}/{cv['n']} seeds, {best_m} on {best_k}/"
                       f"{beats[best_m]['n']} (A1.6 e)")
        row.update(above=bool(why), above_why="; ".join(why))
    # "the number of datasets where the candidate has the smallest median of all methods": every role, strictly
    others = []
    for m in tree.methods(ds, ROLES, exclude=(cand,)):
        v = value(tree, ds, m, "tuned", metric)
        if v["status"] == "ok" and v["reach"]:
            others.append(v["v"])
    row["win_all"] = bool(cv["reach"] and (not others or cv["v"] < min(others)))
    return row


def aggregate(tree, cand, group, datasets, denom, metric, cand_trk="tuned"):
    rows = [dataset_row(tree, ds, cand, denom, metric, cand_trk) for ds in datasets]
    ent = [r for r in rows if r["ratio"] is not None]
    missing = [x for r in rows for x in r["missing"]]
    unavailable = [x for r in rows for x in r["unavailable"]]
    lower, upper = any(r["flag"] == ">=" for r in ent), any(r["flag"] == "<=" for r in ent)
    worst = max(ent, key=lambda r: r["ratio"]) if ent else None
    # specification: "the headline of a group with a missing cell for the primary candidate or for any method to
    # beat is printed as 'incomplete' with the list of missing cells, never as a number without that warning";
    # "If a _timing.json is absent, the seconds headline of the group is 'not available'".
    status = "incomplete" if missing else ("not available" if unavailable else ("empty" if not ent else "ok"))
    return {"group": group, "denominator": denom, "metric": metric, "candidate_track": cand_trk,
            "restricted": group in RESTRICTED, "status": status, "n_datasets": len(datasets), "n_in_mean": len(ent),
            "gmean": gmean([r["ratio"] for r in ent]) if ent else None,
            "flag": "both" if lower and upper else ("at least" if lower else ("at most" if upper else "exact")),
            "left_out": [r["dataset"] for r in rows if r["kind"] == "neither"],
            "candidate_fails": [r["dataset"] for r in rows if r["kind"] in ("cand-fails", "neither")],
            "wins": sum(r["win"] for r in rows), "ties": sum(r["tie"] for r in rows),
            "wins_all": sum(r["win_all"] for r in rows),
            "worst": None if worst is None else {"dataset": worst["dataset"], "ratio": worst["ratio"],
                                                 "flag": worst["flag"]},
            "above": [(r["dataset"], r["above_why"]) for r in rows if r["above"]],
            "missing": missing, "unavailable": unavailable, "rows": rows}


def mean_text(a):
    if a["gmean"] is None:
        return "no dataset enters the mean"
    x = f"{a['gmean']:.4f}"
    over = f"over {a['n_in_mean']} of {a['n_datasets']} datasets"
    if a["flag"] == "exact":
        return f"{x} {over}"
    if a["flag"] == "both":
        return (f"{x} {over}, FLAGGED BOTH 'at least' and 'at most': with both kinds of failure in one group this "
                f"number is neither a bound nor an estimate")
    return f"{a['flag'].upper()} {x} {over}"


def missing_text(missing, limit=6):
    by = {}
    for ds, m, why in missing:
        by.setdefault(ds, []).append(m + ("" if why == "no file" else " [stale/unusable]"))
    return "; ".join(f"{ds}: {', '.join(ms[:limit])}" + (f" and {len(ms) - limit} more" if len(ms) > limit else "")
                     for ds, ms in by.items())


def print_block(a, cand):
    unit = "passes" if a["metric"] == "passes" else "seconds"
    what = "tuned" if a["candidate_track"] == "tuned" else "DEFAULT (no tuning)"
    print(f"  -- ratio in {unit.upper()} at 1e-6: ({unit} of {cand}, {what} configuration)/(smallest {unit} among "
          f"{DENOM_TEXT[a['denominator']]}, tuned)" + ("  [RESTRICTED GROUP]" if a["restricted"] else ""))
    if a["status"] == "incomplete":
        print(f"     geometric mean: INCOMPLETE, {len(a['missing'])} missing cell(s): {missing_text(a['missing'])}")
        if a["gmean"] is not None and not a["unavailable"]:
            print(f"       provisional value over the cells that exist, NOT a headline: {mean_text(a)}")
    elif a["status"] == "not available":
        print("     geometric mean: NOT AVAILABLE: " + "; ".join(a["unavailable"][:8])
              + (f"; and {len(a['unavailable']) - 8} more" if len(a["unavailable"]) > 8 else ""))
    else:
        print(f"     geometric mean of the ratio: {mean_text(a)}")
    print(f"     datasets left out of the mean because neither the candidate nor a method to beat reaches 1e-6: "
          f"{len(a['left_out'])}" + (f" ({', '.join(a['left_out'])})" if a["left_out"] else "")
          + (" (provisional: cells are missing)" if a["status"] == "incomplete" else ""))
    for r in a["rows"]:
        if r["ratio"] is None:
            rt = "left out (neither reaches)" if r["kind"] == "neither" else "undefined (missing or unavailable)"
        else:
            rt = {"": "", ">=": "at least ", "<=": "at most "}[r["flag"]] + f"{r['ratio']:.4f}"
        line = f"     {r['dataset']:12s} candidate {r['cand_text']} | best to beat {r['best_text'] or '-'} | ratio {rt}"
        if r["above"]:
            line += "  [counts above 1.25: " + r["above_why"] + "]"
        if r["missing"]:
            line += f"  [PROVISIONAL: {len(r['missing'])} missing cell(s) on this dataset]"
        print(line)
        for n in r["notes"]:
            print(f"       note: {n}")
    print(f"     datasets where the candidate is strictly better than every method of this denominator: "
          f"{a['wins']} of {a['n_datasets']} (ties, not counted: {a['ties']}); strictly the smallest median of all "
          f"stored methods, arms included: {a['wins_all']} of {a['n_datasets']}")
    if a["worst"] is not None:
        w = a["worst"]
        print(f"     worst ratio: {'at least ' if w['flag'] == '>=' else ('at most ' if w['flag'] == '<=' else '')}"
              f"{w['ratio']:.4f} ({w['dataset']})"
              + (f"; the candidate does not reach 1e-6 on {len(a['candidate_fails'])} dataset(s) "
                 f"({', '.join(a['candidate_fails'])}): its true ratio there has no upper bound"
                 if a["candidate_fails"] else ""))
    if a["metric"] == "passes":
        print(f"     datasets counted above 1.25 (ratio above 1.25, or candidate failing where a method to beat "
              f"reaches, or candidate reaching on fewer seeds, A1.6 d, e): {len(a['above'])}"
              + (f" ({', '.join(d for d, _ in a['above'])})" if a["above"] else ""))


# ------------------------------------------------------------------ verdicts
def verdict_mean(a, threshold):
    """Section 7: "ratio in passes below 0.80 and ratio in seconds below 1.00 in geometric mean in the tuned
    track". Note N7 for means that are bounds."""
    if a["status"] == "incomplete":
        return "NOT EVALUABLE", f"{len(a['missing'])} missing cell(s): {missing_text(a['missing'], 3)}"
    if a["status"] == "not available":
        return "NOT EVALUABLE", "protocol seconds not available: " + "; ".join(a["unavailable"][:3])
    if a["gmean"] is None:
        return "NOT EVALUABLE", "no dataset enters the mean"
    g, tail = a["gmean"], f" (threshold: below {threshold:.2f}; {mean_text(a)})"
    # "below": strictly, with a margin of 1e-12 relative against the rounding of exp(mean(log)): a mean equal to
    # the threshold in exact arithmetic can come out one unit in the last place below it (checker, case L4)
    below = g < threshold * (1.0 - 1e-12)
    if a["flag"] == "exact":
        return ("MET" if below else "NOT MET"), f"geometric mean {g:.4f}" + tail
    if a["flag"] == "at least":
        if not below:
            return "NOT MET", "the lower bound itself decides" + tail
        return "NOT MET", "not established: the mean is only a lower bound, which does not decide" + tail
    if a["flag"] == "at most":
        if below:
            return "MET", "the upper bound itself decides" + tail
        return "NOT MET", "not established: the mean is only an upper bound, which does not decide" + tail
    return "NOT MET", "not established: the mean is neither a bound nor an estimate" + tail


def verdict_above(a):
    """Section 7: "no dataset with a ratio above 1.25 in passes" (with A1.6 d, e)."""
    if a["status"] == "incomplete":
        return "NOT EVALUABLE", (f"{len(a['missing'])} missing cell(s); datasets already counted above 1.25 over "
                                 f"the cells that exist: {len(a['above'])}")
    if a["above"]:
        return "NOT MET", f"{len(a['above'])} dataset(s) above 1.25: " + "; ".join(f"{d} ({w})" for d, w in a["above"])
    if a["n_in_mean"] == 0:                       # no ratio defined on any dataset: not a vacuous MET
        return "NOT EVALUABLE", "no dataset has a defined ratio"
    return "MET", (f"0 of {a['n_datasets']} datasets above 1.25 (ratios defined on {a['n_in_mean']}; left out because "
                   f"neither reaches: {len(a['left_out'])})")


def win_criteria(tree, cand):
    """Section 7: "A claim of improvement over the state of the art requires all of: ratio in passes below 0.80
    and ratio in seconds below 1.00 in geometric mean in the tuned track; no dataset with a ratio above 1.25 in
    passes; the same conclusion at lam = 1e-2/n; survival of an independent rerun by a reviewing agent."
    A1.2: "Every headline number of Section 7 is reported twice: on the 13 held-out datasets (primary) and on the
    16 registered ones (as registered). A claim must hold on both."
    A1.3: "A claim of improvement requires the thresholds of Section 7 against both." """
    out = []
    for group in ("heldout", "registered"):
        for denom in ("i", "ii"):
            ap = aggregate(tree, cand, group, GROUPS[group], denom, "passes")
            asec = aggregate(tree, cand, group, GROUPS[group], denom, "seconds")
            lab = f"lam {tree.lam}, {group}, denominator ({denom})"
            out.append((f"{lab}: geometric-mean ratio in passes below 0.80",) + verdict_mean(ap, 0.80))
            out.append((f"{lab}: geometric-mean ratio in seconds below 1.00",) + verdict_mean(asec, 1.00))
            out.append((f"{lab}: no dataset above 1.25 in passes",) + verdict_above(ap))
    return out


def default_criteria(tree, cand):
    """Section 7: "A claim of no tuning requires the default track: the candidate's default reaches 1e-6 within
    the budget on at least 15 of the 16 datasets and its geometric-mean ratio to the tuned best published method
    is below 1.25." A1.2: "The 'no tuning' rule of Section 7 reads: at least 12 of the 13 and at least 15 of the
    16." Note N8 for what the protocol leaves open."""
    out = []
    for group, need in (("heldout", 12), ("registered", 15)):
        ds_all = GROUPS[group]
        vals = {ds: value(tree, ds, cand, "default", "passes") for ds in ds_all}
        lab = f"lam {tree.lam}, {group}"
        miss = [ds for ds, v in vals.items() if v["status"] == "missing"]
        has = [ds for ds, v in vals.items() if v["status"] == "ok"]
        name = f"{lab}: the default configuration reaches 1e-6 on at least {need} of the {len(ds_all)} datasets"
        if not has:
            why = "the candidate has no default track" + (f" ({len(miss)} missing cell(s))" if miss else "")
            out.append((name, "NOT EVALUABLE", why))
            for denom in ("i", "ii"):
                for metric in ("passes", "seconds"):
                    out.append((f"{lab}, denominator ({denom}): geometric mean of ({metric} of the default)/"
                                f"({metric} of the best tuned method to beat) below 1.25", "NOT EVALUABLE", why))
            continue
        k = sum(v["status"] == "ok" and v["reach"] for v in vals.values())
        detail = f"{k} of {len(ds_all)} reached"
        nd = [ds for ds, v in vals.items() if v["status"] == "notrack"]
        na = [ds for ds, v in vals.items() if v["status"] == "na"]
        if nd:
            detail += f"; no default configuration stored, counted as not reached: {', '.join(nd)}"
        if na:
            detail += f"; not applicable, counted as not reached (A1.6 f): {', '.join(na)}"
        if miss and k < need <= k + len(miss):
            out.append((name, "NOT EVALUABLE", f"{detail}; missing cell(s) of the candidate: {', '.join(miss)}"))
        else:
            out.append((name, "MET" if k >= need else "NOT MET", detail))
        for denom in ("i", "ii"):
            for metric in ("passes", "seconds"):
                a = aggregate(tree, cand, group, ds_all, denom, metric, cand_trk="default")
                out.append((f"{lab}, denominator ({denom}): geometric mean of ({metric} of the default)/({metric} "
                            f"of the best tuned method to beat) below 1.25",) + verdict_mean(a, 1.25))
    return out


def print_verdicts(lines):
    for name, verdict, why in lines:
        print(f"  [{verdict:13s}] {name} -- {why}")


# ------------------------------------------------------------------ shared printing
def check_candidate(tree, cand):
    roles = {c["role"] for (ds, m), c in tree.cells.items() if m == cand and c["status"] == "ok"}
    if cand in tree.roster:
        roles |= tree.roles_of(cand)          # every role met for it in any source, any lam (note N10)
    if not roles:
        sys.exit(f"headline.py: no method '{cand}' in the roster or in the result files under {rel(tree.root)}")
    unknown = sorted({str(x) for m in tree.roster for x in tree.roles_of(m) if x not in ROLES}
                     | {str(c["role"]) for c in tree.cells.values() if c.get("role") not in ROLES + (None,)})
    if unknown:
        sys.exit(f"headline.py: unknown role(s) {unknown} in the result files or the roster: no headline is "
                 f"computed until every method has one of the roles {', '.join(ROLES)} (A1.3)")
    if not roles <= {"candidate", "arm"}:
        sys.exit(f"headline.py: '{cand}' has role {sorted(roles)}: the primary candidate must have the role "
                 f"'candidate' (or 'arm') in its result files (A1.3)")
    return sorted(roles)


def preamble(tree, command, cand=None):
    print(f"Printed by: {command}")
    print(f"Result tree {rel(tree.root)}, track {tree.track}, lam {tree.lam}, b = {tree.b}; target 1e-6 (relative "
          f"gap), budget 100 passes, ten reporting seeds (A1.5). Expected methods: {tree.roster_source}.")
    if tree.track != "scaled" or tree.b != 128:
        print("NOT THE REGISTERED HEADLINE SETTING (Section 7: main track 'scaled', b = 128): robustness or "
              "sensitivity output only.")
    if cand is not None:
        roles = check_candidate(tree, cand)
        arms = sorted(m for m in tree.roster if tree.roles_of(m) <= {"candidate", "arm"} and m != cand)
        print(f"Primary candidate (named on the command line): {cand}, role {'/'.join(roles)} in its files. Every "
              f"other method with the role 'candidate' or 'arm' is an arm, printed in the tables and never in a "
              f"denominator (A1.3): {', '.join(arms) or 'none'}.")
        if roles != ["candidate"]:
            print(f"WARNING: '{cand}' has the role 'arm': this output is not the registered headline, which is "
                  f"that of the primary candidate (A1.3).")
        others = sorted(m for m in tree.roster if m != cand and "candidate" in tree.roles_of(m))
        if others:
            print(f"WARNING: {len(others)} other method(s) also carry the role 'candidate' ({', '.join(others)}). "
                  f"A1.3 allows one primary candidate, frozen by Amendment 2 before its first run on data other than "
                  f"development data: the headline is that of the method frozen there, and reporting the better of "
                  f"several candidates is not allowed.")
    st = tree.stale()
    if st:
        print(f"STALE OR UNUSABLE FILES, IGNORED ({len(st)}; a result file counts only with ten reporting seeds, "
              f"A1.5): " + "; ".join(f"{ds}/{m} ({why})" for ds, m, why in st))
    for w in tree.warnings:
        print(f"INTEGRITY WARNING: {w}")


def print_notes():
    print("Conventions and choices of this tool (where the protocol is silent, the reading least favourable to the "
          "candidate):")
    for n in NOTES:
        print(f"  {n}")


def sklearn_block(tree, cand, datasets):
    """Section 6, item 11: "scikit-learn's LogisticRegression (solvers saga, sag, lbfgs, newton-cg) on the same
    objective, in seconds and epochs, as the reference of what practitioners run (compiled code: time comparison
    indicative only)." Never in a denominator."""
    print("scikit-learn (Section 6, item 11): INDICATIVE ONLY, never in a denominator. Per solver: the smallest "
          "max_iter of the stored sweep at which its gap is at or below 1e-6 (an upper bound of its epochs on a "
          "coarse grid, at its own batch size; for lbfgs and newton-cg iterations, not passes), with the seconds "
          "of that fit (compiled code).")
    found = False
    for ds in datasets:
        sk = tree.sklearn.get(ds)
        if sk is None:
            continue
        found = True
        cv = value(tree, ds, cand, "tuned", "passes") if cand else None
        parts = []
        keys = sorted({(r["loss"], r["solver"]) for r in sk["rows"] if r.get("sweep") == "max_iter"})
        for loss, solver in keys:
            ok = [r for r in sk["rows"] if r.get("sweep") == "max_iter" and r["loss"] == loss
                  and r["solver"] == solver and num(r["gap"]) is not None and num(r["gap"]) <= 1e-6]
            if ok:
                r = min(ok, key=lambda r: r["max_iter"])
                parts.append(f"{solver} ({loss} loss): max_iter {r['max_iter']}, {g4(num(r['seconds']))} s")
            else:
                parts.append(f"{solver} ({loss} loss): not reached in the sweep")
        print(f"  {ds:12s} " + ("" if cv is None else f"candidate {cand}: {show(cv, 'passes')} | ") + "; ".join(parts))
    if not found:
        print("  no _sklearn_ref.json stored for these datasets")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else str(float(x))
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


# ------------------------------------------------------------------ commands
def cmd_headline(a):
    tree = Tree(a.root, a.track, a.lam, a.b)
    preamble(tree, f"python3 adam/bench/headline.py headline --candidate {a.candidate} --lam {a.lam} --track "
                   f"{a.track} --b {a.b}" + ("" if a.root == DEFAULT_ROOT else f" --root {a.root}"), a.candidate)
    print_notes()
    groups = dict(GROUPS) if a.b == 128 else {"b-sensitivity": B_SENS}
    blocks = []
    for group, datasets in groups.items():
        print(f"\n=== Group '{group}': {GROUP_TEXT[group]}; lam {a.lam}, track {a.track}, b = {a.b}")
        for metric in ("passes", "seconds"):
            for denom in ("i", "ii"):
                blk = aggregate(tree, a.candidate, group, datasets, denom, metric)
                print_block(blk, a.candidate)
                blocks.append(blk)
    crit, dflt = [], []
    if a.b == 128:
        print(f"\n=== Win criteria at lam {a.lam} (Section 7, A1.2, A1.3), one by one. A claim of improvement needs "
              f"all of them at lam main AND at lam ill (command `criteria`), and an independent rerun.")
        crit = win_criteria(tree, a.candidate)
        print_verdicts(crit)
        print(f"\n=== Default track, 'no tuning' (Section 7, A1.2; note N8), lam {a.lam}")
        dflt = default_criteria(tree, a.candidate)
        print_verdicts(dflt)
        for group in ("heldout", "registered", "dense-heldout", "dense-registered"):
            print(f"  Group '{group}': {GROUP_TEXT[group]}")
            for denom in ("i", "ii"):
                blk = aggregate(tree, a.candidate, group, GROUPS[group], denom, "passes", cand_trk="default")
                print_block(blk, a.candidate)
                blocks.append(blk)
    else:
        # A1.8: "Any sentence about robustness to the batch size requires a ratio of at most 1.25 at b = 16 on
        # the three datasets."
        print("\n=== Batch-size sensitivity (A1.8): a sentence about robustness to the batch size requires a ratio "
              "of at most 1.25 at b = 16 on the three datasets (protocol silent on the denominator: both).")
        for denom in ("i", "ii"):
            blk = [b for b in blocks if b["metric"] == "passes" and b["denominator"] == denom][0]
            name = f"b = {a.b}, denominator ({denom}): no dataset above 1.25 in passes"
            print_verdicts([(name,) + verdict_above(blk)])
        if a.b != 16:
            print("  (the registered requirement is at b = 16)")
    print()
    sklearn_block(tree, a.candidate, HELD_OUT + SEEN if a.b == 128 else B_SENS)
    if a.json:
        out = {"command": "headline", "candidate": a.candidate, "track": a.track, "lam": a.lam, "b": a.b,
               "stale": tree.stale(), "warnings": tree.warnings, "notes": NOTES, "blocks": blocks,
               "win_criteria": crit, "default_criteria": dflt}
        Path(a.json).write_text(json.dumps(jsonable(out), indent=1) + "\n")
        print(f"\nmachine-readable copy written to {rel(a.json)}")


def cmd_criteria(a):
    roster = None
    trees = {}
    for lam in ("main", "ill"):
        trees[lam] = Tree(a.root, a.track, lam, 128, roster=roster)
        roster = (trees[lam].roster, trees[lam].roster_source)
    cmd = f"python3 adam/bench/headline.py criteria --candidate {a.candidate}" \
          + ("" if a.root == DEFAULT_ROOT else f" --root {a.root}")
    alll, dall = [], []
    for lam in ("main", "ill"):
        print(f"\n##### lam {lam}" + (" (Section 7: 'the same conclusion at lam = 1e-2/n')" if lam == "ill" else ""))
        preamble(trees[lam], cmd, a.candidate)
        lines = win_criteria(trees[lam], a.candidate)
        print("Win criteria (Section 7, A1.2, A1.3):")
        print_verdicts(lines)
        alll += lines
        d = default_criteria(trees[lam], a.candidate)
        print("Default track, 'no tuning' (Section 7, A1.2; note N8):")
        print_verdicts(d)
        dall += d
    print("\n##### Summary")
    print("  [NOT EVALUABLE] survival of an independent rerun by a reviewing agent (Section 7, Section 8) -- required "
          "for any claim; this tool cannot evaluate it")
    for title, lines in (("improvement over the state of the art", alll), ("no tuning", dall)):
        c = {v: sum(x[1] == v for x in lines) for v in ("MET", "NOT MET", "NOT EVALUABLE")}
        print(f"  Criteria of a claim of '{title}' evaluated by this tool: {len(lines)}; MET {c['MET']}, NOT MET "
              f"{c['NOT MET']}, NOT EVALUABLE {c['NOT EVALUABLE']}. "
              + ("All are met: the claim still requires the independent rerun."
                 if c["MET"] == len(lines) else "Not all are met: the registered criteria do not support this "
                 "claim (Section 7: 'Anything short of this is reported as what it is')."))
    print_notes()
    if a.json:
        Path(a.json).write_text(json.dumps(jsonable({"command": "criteria", "candidate": a.candidate,
                                                     "win_criteria": alll, "default_criteria": dall}), indent=1) + "\n")
        print(f"machine-readable copy written to {rel(a.json)}")


def dataset_order(tree, group):
    if group != "all":
        return list(GROUPS[group])
    known = HELD_OUT + SEEN + ["mnist"]
    return known + [d for d in tree.folders if d not in known]


def group_of(ds):
    if ds == "mnist":
        return "development control (no group)"
    tags = [g for g in ("heldout", "registered", "seen") if ds in GROUPS[g]]
    return ", ".join(tags) + (", sparse" if ds in SPARSE else "") if tags else "not a dataset of the protocol"


def cmd_status(a):
    tree = Tree(a.root, a.track, a.lam, a.b)
    preamble(tree, f"python3 adam/bench/headline.py status --lam {a.lam} --track {a.track} --b {a.b}"
             + (" --allow-stale" if a.allow_stale else ""))
    if a.allow_stale:
        print("--allow-stale: FORMAT CHECK ONLY. Stale files are listed with their number of seeds; they are not "
              "results under Amendment 1.")
    print(f"Roster: {len(tree.roster)} methods: " + "; ".join(
        f"{r}: {sum(v['role'] == r for v in tree.roster.values())}" for r in ROLES))
    print("Per dataset and role: cells that count (ten seeds), stale or unusable, missing, not applicable "
          "(dense-only method on sparse data, A1.6 f).")
    tot = {"ok": 0, "stale": 0, "missing": 0, "na": 0}
    for ds in dataset_order(tree, "all"):
        tm = "yes" if ds in tree.timing else "NO"
        sk = "yes" if ds in tree.sklearn else "no"
        print(f"== {ds} ({group_of(ds)}): folder {'present' if ds in tree.folders else 'ABSENT'}; protocol timing "
              f"file: {tm}; scikit-learn file: {sk}")
        for role in ROLES:
            ms = tree.methods(ds, (role,))
            by = {"ok": [], "stale": [], "missing": [], "na": []}
            for m in ms:
                c = tree.cell(ds, m)
                key = "stale" if c["status"] in ("stale", "bad") else c["status"]
                by[key].append(m + (f" [{c['why']}]" if key == "stale" and a.allow_stale else ""))
                tot[key] += 1
            if not ms:
                continue
            line = f"   {role:15s} counts {len(by['ok']):2d}, stale {len(by['stale']):2d}, missing " \
                   f"{len(by['missing']):2d}, not applicable {len(by['na']):2d}"
            for key, lab in (("stale", "STALE"), ("missing", "MISSING"), ("na", "n/a")):
                if by[key]:
                    line += f" | {lab}: {', '.join(by[key])}"
            print(line)
        if ds in tree.timing:
            untimed = [m for m in sorted(tree.roster) if tree.cell(ds, m)["status"] == "ok"
                       and m not in tree.timing[ds].get("methods", {})]
            if untimed:
                print(f"   timing file without an entry for: {', '.join(untimed)}")
    print(f"Total over these datasets: cells that count {tot['ok']}, stale or unusable {tot['stale']}, missing "
          f"{tot['missing']}, not applicable {tot['na']}.")


def table_rows(tree, ds, allow_stale):
    rows = []
    for m in sorted(tree.roster, key=lambda m: (ROLES.index(tree.role(ds, m)) if tree.role(ds, m) in ROLES else 9, m)):
        c = tree.cell(ds, m)
        usable = c["status"] == "ok" or (allow_stale and c["status"] == "stale")
        if not usable:
            rows.append({"method": m, "role": tree.role(ds, m) or "?", "track": "-", "state": c["status"],
                         "why": c.get("why", "")})
            continue
        for trk in ("tuned", "default"):
            t = c[trk]
            if t is None:
                continue
            state, e = tree.timing_entry(ds, m, trk, t["cfg"])
            rows.append({"method": m, "role": c["role"], "track": trk, "state": c["status"], "t": t,
                         "restricted": not c.get("has_head", True),
                         "seconds": None if e is None else e.get("seconds_to_1e-06_median"), "timing": state})
    return rows


def cell_text(h, restricted=False):
    if h is None:
        return "not a target of the method" if restricted else "not reportable"
    if not h["reach"]:
        return f"not reached {h['k']}/{h['n']}" + (f" (those reaching: [{g4(h['lo'])}, {g4(h['hi'])}])"
                                                   if h["k"] else "")
    return f"{g4(h['med'])} [{g4(h['lo'])}, {g4(h['hi'])}] {h['k']}/{h['n']}"


def cmd_table(a):
    tree = Tree(a.root, a.track, a.lam, a.b)
    cmd = f"python3 adam/bench/headline.py table --lam {a.lam} --track {a.track} --b {a.b} --group {a.group}" \
          + (" --allow-stale" if a.allow_stale else "") + ("" if a.root == DEFAULT_ROOT else f" --root {a.root}")
    preamble(tree, cmd)
    if a.allow_stale:
        print("--allow-stale: FORMAT CHECK ONLY. Rows marked STALE come from files written before Amendment 1 "
              "(other than ten seeds): they are NOT results of the benchmark and support no conclusion.")
    print("Columns: passes to the relative gap 1e-3, 1e-6 and 1e-9 as median [min, max] over the reporting seeds and "
          "seeds reaching it (k/10; a method reaches with at least 6 of 10, A1.5; [min, max] over the seeds that "
          "reach); updates to 1e-6 (median over the seeds); matrix passes of the full run (largest over the "
          "seeds); seconds to 1e-6: protocol (_timing.json: one process, median of three repetitions of seed 10) "
          "and pool (median over the seeds inside the tuning pool: INDICATIVE only); memory in floats beyond the "
          "data and one iterate (largest over the seeds); configuration; 'EDGE' if the selected value sits at an "
          "edge of the tried values, with the numbers of tuning configurations and of the extension.")
    tex = []
    for ds in dataset_order(tree, a.group):
        if ds not in tree.folders and a.group == "all" and ds not in HELD_OUT + SEEN:
            continue
        rows = table_rows(tree, ds, a.allow_stale)
        info = next((c["info"] for (d, m), c in tree.cells.items() if d == ds and "info" in c), None)
        head = f"== {ds} ({group_of(ds)})"
        if info:
            head += f": n = {info['n']}, d = {info['d']}, K = {info['K']}, lam = {info['lam']:.3g}"
        print("\n" + head)
        tex.append((ds, info, rows))
        for trk_name in ("tuned", "default"):
            sel = [r for r in rows if r["track"] == trk_name]
            if not sel:
                continue
            print(f"  {trk_name.upper()} track" + (" (one documented default rule, no tuning)" if trk_name == "default"
                                                 else " (selected configuration)"))
            print(f"  {'method':18s} {'role':14s} {'passes to 1e-3':>30s} {'passes to 1e-6':>30s} "
                  f"{'passes to 1e-9':>30s} {'updates':>9s} "
                  f"{'matrix':>7s} {'s protocol':>10s} {'s pool(ind.)':>12s} {'memory':>10s}  configuration")
            for r in sel:
                t = r["t"]
                h = t[HEAD]
                note = ""
                if trk_name == "tuned" and t["configs"]:
                    note = f"  [{t['configs']} configurations, extension {t['ext']}" \
                           + (", EDGE" if t["edge"] else "") + "]"
                if r["state"] == "stale":
                    note += "  STALE (format check only)"
                print(f"  {r['method']:18s} {r['role']:14s} {cell_text(t[LOW]):>30s} "
                      f"{cell_text(h, r['restricted']):>30s} "
                      f"{cell_text(t[DEEP], r['restricted']):>30s} "
                      f"{g4(h['updates']) if h else '-':>9s} {g4(t['matrix']):>7s} {g4(r['seconds']):>10s} "
                      f"{g4(h['pool_seconds']) if h else '-':>12s} "
                      f"{t['memory'] if t['memory'] is not None else '-':>10} "
                      f" {cfg_text(t['cfg'])}{note}")
        other = [r for r in rows if r["track"] == "-"]
        for state, lab in (("na", "not applicable here (dense-only method, sparse data, A1.6 f): not reaching any "
                                  "target"), ("missing", "MISSING cells"), ("stale", "STALE files, ignored"),
                           ("bad", "UNUSABLE files, ignored")):
            ms = [f"{r['method']} ({r['role']})" for r in other if r["state"] == state]
            if ms:
                print(f"  {lab}: {', '.join(ms)}")
        if ds not in tree.timing:
            print("  no protocol timing file for this dataset: the column 's protocol' is empty")
    if a.latex:
        write_latex(Path(a.latex), tex, cmd, a)
        print(f"\nbooktabs table written to {rel(a.latex)}")


def write_latex(path, tex, cmd, a):
    esc = lambda s: str(s).replace("_", r"\_")   # noqa: E731

    def cell(h, restricted):
        if h is None:
            return "--"
        if not h["reach"]:
            return f"fail ({h['k']}/{h['n']})"
        return f"{g4(h['med'])} [{g4(h['lo'])}, {g4(h['hi'])}] ({h['k']}/{h['n']})"
    out = [f"% Printed by: {cmd}", "% Requires \\usepackage{booktabs}. Passes to the relative gap as median [min, "
           "max] (seeds reaching / seeds); a method reaches with at least 6 of 10 seeds (A1.5).",
           "% s: protocol seconds to 1e-6 (one process, median of three repetitions); mem.: floats; E: selection at "
           "an edge of the tried values."]
    if a.allow_stale:
        out.append("% FORMAT CHECK ONLY (--allow-stale): contains files written before Amendment 1; NOT results.")
    for ds, info, rows in tex:
        rows = [r for r in rows if r["track"] != "-"]
        if not rows:
            continue
        title = esc(ds) + (f" ($n={info['n']}$, $d={info['d']}$, $K={info['K']}$)" if info else "")
        out += [r"\begin{tabular}{llllllrrrr}", r"\toprule", rf"\multicolumn{{10}}{{l}}{{\textbf{{{title}}}, "
                rf"$\lambda$ {esc(a.lam)}, track {esc(a.track)}, $b={a.b}$}}\\", r"\midrule",
                r"method & role & track & passes to $10^{-3}$ & passes to $10^{-6}$ & passes to $10^{-9}$ & updates & "
                r"matrix & s & mem.\\",
                r"\midrule"]
        for r in rows:
            t, h = r["t"], r["t"][HEAD]
            out.append(" & ".join([esc(r["method"]) + (" (E)" if t["edge"] else "")
                                   + (" (STALE)" if r["state"] == "stale" else ""), esc(r["role"]), r["track"],
                                   cell(t[LOW], False), cell(h, r["restricted"]), cell(t[DEEP], r["restricted"]),
                                   g4(h["updates"]) if h else "--", g4(t["matrix"]), g4(r["seconds"]),
                                   str(t["memory"])]).replace(" - ", " -- ") + r"\\")
        out += [r"\bottomrule", r"\end{tabular}", r"\par\medskip", ""]
    path.write_text("\n".join(out) + "\n")


def profile_data(trees, datasets, metric):
    """Section 7: "Performance profiles over (dataset, lam) pairs are drawn for passes and for seconds."
    Dolan and More: for each method, the fraction of pairs solved within a factor tau of the best method on that
    pair. The best is taken over all stored methods of every role; a failure, a method that cannot run and a
    missing cell are never 'solved'. In seconds a pair without usable protocol timing is left out and counted."""
    methods = sorted(set().union(*[set(t.roster) for t in trees]))
    ratios = {m: [] for m in methods}
    pairs, excluded, missing, unsolved = [], [], [], []
    for t in trees:
        for ds in datasets:
            vals = {m: value(t, ds, m, "tuned", metric) for m in methods}
            bad = [m for m, v in vals.items() if v["status"] == "unavailable" or v.get("untimed")]
            if metric == "seconds" and (ds not in t.timing or bad):
                excluded.append((ds, t.lam))
                continue
            missing += [(ds, t.lam, m) for m, v in vals.items() if v["status"] == "missing"]
            reach = {m: v["v"] for m, v in vals.items() if v["status"] == "ok" and v["reach"]}
            pairs.append((ds, t.lam))
            if not reach:
                unsolved.append((ds, t.lam))
            best = min(reach.values()) if reach else INF
            for m in methods:
                ratios[m].append(reach[m] / best if m in reach else INF)
    return {"methods": methods, "ratios": ratios, "pairs": pairs, "excluded": excluded, "missing": missing,
            "unsolved": unsolved}


def profile_fraction(r, tau):
    return float(np.mean(np.asarray(r, dtype=float) <= tau * (1 + 1e-12))) if len(r) else 0.0


def cmd_profiles(a):
    lams = a.lams.split(",")
    roster, trees = None, []
    for lam in lams:
        trees.append(Tree(a.root, a.track, lam, a.b, roster=roster))
        roster = (trees[-1].roster, trees[-1].roster_source)
    preamble(trees[0], f"python3 adam/bench/headline.py profiles --candidate {a.candidate} --out {a.out} --group "
                       f"{a.group} --lams {a.lams}", a.candidate)
    for t in trees[1:]:
        for ds, m, why in t.stale():
            print(f"STALE OR UNUSABLE FILE, IGNORED (lam {t.lam}): {ds}/{m} ({why})")
        for w in t.warnings:
            print(f"INTEGRITY WARNING (lam {t.lam}): {w}")
    datasets = GROUPS[a.group]
    role = {m: trees[0].roster[m]["role"] for m in trees[0].roster}
    data = {metric: profile_data(trees, datasets, metric) for metric in ("passes", "seconds")}
    print(f"Performance profiles (Dolan and More) at the target 1e-6, tuned track, group '{a.group}' "
          f"({GROUP_TEXT[a.group]}), lam {', '.join(lams)}: for each method, the fraction of (dataset, lam) pairs on "
          f"which its median is within a factor tau of the best stored method of any role on that pair, tau from 1 "
          f"to 8. A failure, a method that cannot run on a dataset (A1.6 f) and a missing cell are never solved.")
    for metric, d in data.items():
        print(f"  {metric}: {len(d['pairs'])} pairs of {len(datasets) * len(lams)}; pairs on which no method reaches "
              f"1e-6 (kept, solved by nobody): {len(d['unsolved'])}; pairs left out for lack of usable protocol "
              f"timing: {len(d['excluded'])}"
              + (f" ({', '.join(f'{x}/{y}' for x, y in d['excluded'][:10])}{' ...' if len(d['excluded']) > 10 else ''})"
                 if d["excluded"] else ""))
        if d["missing"]:
            print(f"  {metric}: INCOMPLETE, {len(d['missing'])} missing cell(s) counted as not solved: "
                  + ", ".join(f"{x}/{y}/{m}" for x, y, m in d["missing"][:12])
                  + (" ..." if len(d["missing"]) > 12 else ""))
        for m in d["methods"]:
            print(f"    {m:18s} {role.get(m, '?'):14s} fraction of pairs within tau = 1: "
                  f"{profile_fraction(d['ratios'][m], 1):.3f}, 2: {profile_fraction(d['ratios'][m], 2):.3f}, 8: "
                  f"{profile_fraction(d['ratios'][m], 8):.3f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style = {"published": ("#257de0", "-"), "study-baseline": ("#f47230", "--"), "arm": ("#00b894", ":"),
             "candidate": ("#00b894", ":")}          # a 'candidate' that is not the primary one is an arm (A1.3)
    ink = "#191919"
    taus = np.geomspace(1.0, 8.0, 600)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (metric, d) in zip(axes, data.items()):
        for m in d["methods"]:
            if m == a.candidate:
                continue
            col, ls = style.get(role.get(m), ("#888888", "-."))
            ax.step(taus, [profile_fraction(d["ratios"][m], t) for t in taus], where="post", color=col, ls=ls,
                    lw=1.1, alpha=0.8)
        y = [profile_fraction(d["ratios"].get(a.candidate, []), t) for t in taus]
        ax.step(taus, y, where="post", color=ink, lw=2.6)
        ax.annotate(a.candidate, (taus[-1], y[-1]), xytext=(-4, 6), textcoords="offset points", ha="right",
                    color=ink, fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(["1", "2", "4", "8"])
        ax.minorticks_off()
        ax.set_xlim(0.97, 8)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f"tau: factor of the best method in {metric}")
        ax.set_title(f"{metric} to 1e-6: {len(d['pairs'])} (dataset, lam) pairs", fontsize=10, color=ink)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("fraction of pairs solved within tau")
    handles = [Line2D([], [], color=ink, lw=2.6, label=f"candidate ({a.candidate})"),
               Line2D([], [], color="#257de0", ls="-", lw=1.4, label="published"),
               Line2D([], [], color="#f47230", ls="--", lw=1.4, label="study baseline"),
               Line2D([], [], color="#00b894", ls=":", lw=1.4, label="arm")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out)
    print(f"figure written to {rel(a.out)}")


# ------------------------------------------------------------------ self-test
def _mk_summary(runs, key):
    """Independent copy of what run.summarize stores (written here from its description, for the constructed
    trees): passes at the first checkpoint at or below the target; median with failures infinite, null if not
    finite."""
    t = float(key)
    ps, ss = [], []
    for r in runs:
        hit = next((p for p in r["points"] if p[2] <= t), None)
        ps.append(None if hit is None else hit[0])
        ss.append(None if hit is None else hit[1])
    hit = sorted(p for p in ps if p is not None)
    hs = sorted(s for s in ss if s is not None)

    def med(v):
        m = float(np.median(sorted(v + [INF] * (len(runs) - len(v)))))
        return float(f"{m:.6g}") if math.isfinite(m) else None
    return {"reached": len(hit), "seeds": len(runs), "passes_median": med(hit),
            "passes_range": [hit[0], hit[-1]] if hit else None, "seconds_median": med(hs),
            "seconds_range": [hs[0], hs[-1]] if hs else None, "passes_per_seed": ps}


def _mk_block(passes, cfg, which):
    runs = []
    for i, p in enumerate(passes):
        pts = [[0.0, 0.0, 1.0, 0.0, 0]]
        if p is None:
            pts.append([100.0, 1.0, 1e-4, 0.0, 1000])
        else:
            pts.append([float(p), 0.01 * p, 5e-7, 0.0, int(10 * p)])
            pts.append([100.0, 1.0, 5e-8, 0.0, 1000])
        runs.append({"cfg": cfg, "seed": 10 + i, "status": "complete", "points": pts, "memory_floats": 1000,
                     "updates": 1000, "passes": 100.0, "seconds": 1.0, "matrix_passes": 0.0})
    blk = {"runs": runs, "summary": {k: _mk_summary(runs, k) for k in ("0.001", HEAD, DEEP)}}
    if which == "tuned":
        blk.update(selection_target=1e-6, configurations=24, extension_configurations=0, selected=cfg,
                   selected_at_edge_of_tried_values={k: False for k in cfg})
    else:
        blk["cfg"] = cfg
    return blk


def _mk(root, ds, method, passes, role="published", lam="main", needs_dense=False, default=None, seeds=10,
        track="scaled"):
    """Writes one constructed result file. `passes`: a number (every seed reaches at it) or a list with None for a
    failed seed."""
    full = lambda p: [p] * seeds if not isinstance(p, list) else p   # noqa: E731
    cfg = {"lr": 0.5}
    d = {"dataset": ds, "track": track, "lam_name": lam, "lam": 1e-4, "n": 1000, "d": 10, "K": 2, "b": 128,
         "budget_passes": 100, "f0": 0.69, "fref": 0.1, "cert": 1e-30, "reportable_targets": [1e-3, 1e-6, 1e-9],
         "targets_of_method": [1e-3, 1e-6, 1e-9], "method": method, "role": role, "needs_dense": needs_dense,
         "reporting_seeds": list(range(10, 10 + seeds)), "tuned": _mk_block(full(passes), cfg, "tuned"),
         "default": None if default is None else _mk_block(full(default), {"lr": 0.1}, "default")}
    f = Path(root) / track / lam / ds / f"{method}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))


def _mk_timing(root, ds, entries, lam="main", track="scaled"):
    """entries: {method: (seconds to 1e-6 or None, seconds of the full run)} for the tuned configuration."""
    ms = {}
    for m, (s6, full) in entries.items():
        ms[m] = {"tuned": {"cfg": {"lr": 0.5}, "seconds_total": [full, full * 1.01, full * 0.99],
                           "passes_total": 100.0, "seconds_per_pass_median": full / 100.0,
                           "seconds_to_1e-06": [s6, s6, s6], "seconds_to_1e-06_median": s6}}
    f = Path(root) / track / lam / ds / "_timing.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"dataset": ds, "seed": 10, "repetitions": 3, "methods": ms}))


def _base(root, datasets=HELD_OUT, cand=10, a=20, b=40, lam="main", cand_dense=False, cand_role="candidate"):
    """Candidate C, published A and B on `datasets` (C absent from the sparse ones if cand_dense)."""
    for ds in datasets:
        if not (cand_dense and ds in SPARSE):
            _mk(root, ds, "C", cand, role=cand_role, needs_dense=cand_dense, lam=lam)
        _mk(root, ds, "A", a, lam=lam)
        _mk(root, ds, "B", b, lam=lam)


def cmd_selftest(args):
    results = []

    def case(name, fn):
        with tempfile.TemporaryDirectory(prefix="headline_selftest_") as tmp:
            try:
                fn(Path(tmp))
                results.append(True)
                print(f"PASS  {name}")
            except Exception as e:  # noqa: BLE001  (a failed assertion or any error fails the case)
                results.append(False)
                print(f"FAIL  {name}: {type(e).__name__}: {e}")

    def agg(root, group="heldout", denom="i", metric="passes", lam="main", trk="tuned"):
        return aggregate(Tree(root, "scaled", lam, 128), "C", group, GROUPS[group], denom, metric, trk)

    def near(x, y, tol=1e-9):
        assert abs(x - y) <= tol * max(1.0, abs(y)), f"{x} != {y}"

    def printed(a):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_block(a, "C")
        return buf.getvalue()

    def c1(root):
        _base(root, cand=[8, 9, 10, 10, 10, 10, 11, 12, 13, 14])
        _mk(root, "mushrooms", "A", 5)                      # candidate 10 against 5: ratio 2 on one dataset
        a = agg(root)
        near(a["gmean"], 2.0 ** (-11.0 / 13.0))             # twelve ratios 1/2 and one ratio 2
        assert a["status"] == "ok" and a["flag"] == "exact" and a["n_in_mean"] == 13
        assert a["wins"] == 12 and a["worst"]["dataset"] == "mushrooms" and near(a["worst"]["ratio"], 2.0) is None
        assert [d for d, _ in a["above"]] == ["mushrooms"]
        assert verdict_mean(a, 0.80)[0] == "MET" and verdict_above(a)[0] == "NOT MET"
        r = [r for r in a["rows"] if r["dataset"] == "phishing"][0]
        assert "10 [8, 14] passes 10/10" in r["cand_text"], r["cand_text"]

    def c2(root):
        _base(root)
        _mk(root, "phishing", "C", [None] * 10, role="candidate")
        _mk(root, "phishing", "A", 25)
        _mk(root, "codrna", "C", [None] * 10, role="candidate")
        _mk(root, "codrna", "A", 90)                        # bound 100/90 < 1.25: still counted above 1.25
        _mk(root, "codrna", "B", [None] * 10)
        a = agg(root)
        near(a["gmean"], math.exp((11 * math.log(0.5) + math.log(4.0) + math.log(100.0 / 90.0)) / 13.0))
        assert a["flag"] == "at least" and sorted(d for d, _ in a["above"]) == ["codrna", "phishing"]
        v = verdict_mean(a, 0.80)
        assert v[0] == "NOT MET" and "not established" in v[1], v
        assert "AT LEAST" in printed(a) and "at least 4.0000" in printed(a)
        _base(root, a=[None] * 10, b=[None] * 10, datasets=["shuttle"])   # with an 'at most' dataset: both flags
        a = agg(root)
        assert a["flag"] == "both" and "neither a bound nor an estimate" in printed(a)
        assert verdict_mean(a, 0.80)[0] == "NOT MET"

    def c3(root):
        _base(root)
        _mk(root, "codrna", "C", 30, role="candidate")
        _mk(root, "codrna", "A", [None] * 10)
        _mk(root, "codrna", "B", [20] * 5 + [None] * 5)     # five of ten: B does not reach
        a = agg(root)
        near(a["gmean"], math.exp((12 * math.log(0.5) + math.log(0.3)) / 13.0))
        assert a["flag"] == "at most" and not a["above"] and a["wins"] == 13
        v = verdict_mean(a, 0.80)
        assert v[0] == "MET" and "upper bound itself decides" in v[1], v
        assert "AT MOST" in printed(a)
        assert verdict_mean(a, 0.10)[0] == "NOT MET"        # an upper bound above the threshold does not decide

    def c4(root):
        _base(root)
        _base(root, cand=[None] * 10, a=[None] * 10, b=[None] * 10, datasets=["shuttle"])
        a = agg(root)
        near(a["gmean"], 0.5)
        assert a["left_out"] == ["shuttle"] and a["n_in_mean"] == 12 and a["flag"] == "exact" and not a["above"]
        assert "reaches 1e-6: 1 (shuttle)" in printed(a)

    def c5(root):
        _base(root)
        _mk(root, "w8a", "C", [10] * 7 + [None] * 3, role="candidate")
        a = agg(root)
        near(a["gmean"], 0.5)                               # the ratio on w8a is still 10/20
        assert [d for d, _ in a["above"]] == ["w8a"] and "A1.6 e" in a["above"][0][1]
        assert verdict_above(a)[0] == "NOT MET" and verdict_mean(a, 0.80)[0] == "MET"

    def c6(root):
        _base(root)
        _mk(root, "w8a", "C", [10] * 5 + [None] * 5, role="candidate")
        _mk(root, "seismic", "C", [10] * 6 + [None] * 4, role="candidate")
        t = Tree(root)
        five, six = value(t, "w8a", "C", "tuned", "passes"), value(t, "seismic", "C", "tuned", "passes")
        assert not five["reach"] and five["v"] == INF and five["k"] == 5
        assert six["reach"] and six["v"] == 10 and six["k"] == 6
        assert not t.warnings, t.warnings                   # recomputed medians agree with the stored ones
        a = agg(root)
        r = {r["dataset"]: r for r in a["rows"]}
        assert r["w8a"]["kind"] == "cand-fails" and r["seismic"]["kind"] == "both"

    def c7(root):
        _base(root)
        for ds in HELD_OUT:
            _mk(root, ds, "S", 8, role="study-baseline")
        near(agg(root, denom="i")["gmean"], 0.5)
        a = agg(root, denom="ii")
        near(a["gmean"], 1.25)
        assert a["wins"] == 0 and not a["above"]            # 1.25 is not above 1.25
        assert a["rows"][0]["best"] == "S" and agg(root, denom="i")["rows"][0]["best"] == "A"

    def c8(root):
        _base(root)
        for ds in HELD_OUT:
            _mk(root, ds, "R", 2, role="arm")
            _mk(root, ds, "C2", 3, role="candidate")        # a second 'candidate' is an arm of the named one
        for denom in ("i", "ii"):
            a = agg(root, denom=denom)
            near(a["gmean"], 0.5)
            assert a["wins"] == 13 and a["wins_all"] == 0 and a["rows"][0]["best"] == "A"

    def c9(root):
        _base(root, cand_dense=True)
        for ds in HELD_OUT:
            if ds not in SPARSE:
                _mk(root, ds, "D", 30, needs_dense=True)    # a dense-only published method: no missing cell either
        a = agg(root)
        assert a["status"] == "ok" and not a["missing"], a["missing"]
        near(a["gmean"], math.exp((10 * math.log(0.5) + 3 * math.log(5.0)) / 13.0))
        assert a["flag"] == "at least" and sorted(d for d, _ in a["above"]) == sorted(SPARSE)
        assert "not applicable (A1.6 f)" in printed(a)
        d = agg(root, group="dense-heldout")
        near(d["gmean"], 0.5)
        assert d["restricted"] and d["n_datasets"] == 10 and d["flag"] == "exact" and not d["above"]
        assert not set(r["dataset"] for r in d["rows"]) & SPARSE and "RESTRICTED" in printed(d)

    def c10(root):
        _base(root)
        (root / "scaled" / "main" / "phishing" / "B.json").unlink()
        a = agg(root)
        assert a["status"] == "incomplete" and a["missing"] == [("phishing", "B", "no file")]
        out = printed(a)
        assert "INCOMPLETE" in out and "phishing: B" in out and "NOT a headline" in out
        assert verdict_mean(a, 0.80)[0] == "NOT EVALUABLE" and verdict_above(a)[0] == "NOT EVALUABLE"
        (root / "scaled" / "main" / "seismic" / "C.json").unlink()
        a = agg(root)
        assert ("seismic", "C", "no file") in a["missing"] and a["n_in_mean"] == 12

    def c11(root):
        _base(root)
        _mk(root, "phishing", "B", 1, seeds=5)              # would give the ratio 10 if it were used
        t = Tree(root)
        assert [(ds, m) for ds, m, _ in t.stale()] == [("phishing", "B")]
        a = aggregate(t, "C", "heldout", HELD_OUT, "i", "passes")
        r = [r for r in a["rows"] if r["dataset"] == "phishing"][0]
        assert r["best"] == "A" and abs(r["ratio"] - 0.5) < 1e-12
        assert a["status"] == "incomplete" and a["missing"][0][:2] == ("phishing", "B")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            preamble(t, "selftest")
        assert "STALE OR UNUSABLE FILES, IGNORED (1" in buf.getvalue() and "phishing/B" in buf.getvalue()

    def c12(root):
        _base(root)
        for ds in HELD_OUT:
            if ds != "mushrooms":
                _mk_timing(root, ds, {"C": (3.0, 20.0), "A": (4.0, 10.0), "B": (2.0, 5.0)})
        a = agg(root, metric="seconds")
        assert a["status"] == "not available" and "no timing file" in a["unavailable"][0]
        assert "NOT AVAILABLE" in printed(a) and verdict_mean(a, 1.00)[0] == "NOT EVALUABLE"
        assert agg(root)["status"] == "ok"                  # the passes headline does not need the timing
        _mk_timing(root, "mushrooms", {"C": (3.0, 20.0), "A": (4.0, 10.0), "B": (2.0, 5.0)})
        a = agg(root, metric="seconds")
        near(a["gmean"], 1.5)                               # 3 s against the smallest seconds, 2 s (B, not A)
        assert a["status"] == "ok" and a["rows"][0]["best"] == "B" and verdict_mean(a, 1.00)[0] == "NOT MET"

    def c12b(root):
        _base(root)
        _mk(root, "phishing", "C", [None] * 10, role="candidate")       # fails: full run 20 s against 2 s
        _base(root, a=[None] * 10, b=[None] * 10, datasets=["codrna"])   # only C reaches: 3 s against 5 s
        for ds in HELD_OUT:
            _mk_timing(root, ds, {"C": (None if ds == "phishing" else 3.0, 20.0),
                                  "A": (None if ds == "codrna" else 4.0, 10.0),
                                  "B": (None if ds == "codrna" else 2.0, 5.0)})
        a = agg(root, metric="seconds")
        r = {r["dataset"]: r for r in a["rows"]}
        near(r["phishing"]["ratio"], 10.0)
        near(r["codrna"]["ratio"], 0.6)
        assert r["phishing"]["flag"] == ">=" and r["codrna"]["flag"] == "<=" and a["flag"] == "both"
        t = json.loads((root / "scaled/main/w8a/_timing.json").read_text())
        t["methods"]["A"]["tuned"]["cfg"] = {"lr": 0.25}    # timing of another configuration: not usable
        (root / "scaled/main/w8a/_timing.json").write_text(json.dumps(t))
        assert agg(root, metric="seconds")["status"] == "not available"

    def c12c(root):
        _base(root)
        for ds in HELD_OUT:                                 # B reaches on ten seeds but its timed run does not
            _mk_timing(root, ds, {"C": (3.0, 20.0), "A": (4.0, 10.0), "B": (None if ds == "w8a" else 2.0, 5.0)})
        a = agg(root, metric="seconds")
        assert a["status"] == "not available" and "no protocol seconds" in a["unavailable"][0]
        _mk_timing(root, "w8a", {"C": (None, 20.0), "A": (4.0, 10.0), "B": (2.0, 5.0)})   # the same for C
        a = agg(root, metric="seconds")
        r = [r for r in a["rows"] if r["dataset"] == "w8a"][0]
        assert a["status"] == "ok" and r["flag"] == ">=" and abs(r["ratio"] - 10.0) < 1e-9

    def c13(root):
        everything = HELD_OUT + SEEN
        fail12 = {"news20"}                                 # 12 of 13 held-out, 15 of 16 registered
        for lam in ("main",):
            for ds in everything:
                _mk(root, ds, "C", 10, role="candidate", lam=lam, default=[None] * 10 if ds in fail12 else 22)
                _mk(root, ds, "A", 20, lam=lam)
        lines = default_criteria(Tree(root), "C")
        by = {x[0]: x for x in lines}
        k1 = "lam main, heldout: the default configuration reaches 1e-6 on at least 12 of the 13 datasets"
        k2 = "lam main, registered: the default configuration reaches 1e-6 on at least 15 of the 16 datasets"
        assert by[k1][1] == "MET" and "12 of 13" in by[k1][2], by[k1]
        assert by[k2][1] == "MET" and "15 of 16" in by[k2][2], by[k2]
        a = agg(root, trk="default")
        near(a["gmean"], math.exp((12 * math.log(1.1) + math.log(5.0)) / 13.0))
        g = [x for x in lines if "heldout, denominator (i): geometric mean of (passes" in x[0]][0]
        assert g[1] == "NOT MET" and a["flag"] == "at least"
        _mk(root, "rcv1", "C", 10, role="candidate", default=[22] * 5 + [None] * 5)   # 11 of 13, 14 of 16
        by = {x[0]: x for x in default_criteria(Tree(root), "C")}
        assert by[k1][1] == "NOT MET" and "11 of 13" in by[k1][2] and by[k2][1] == "NOT MET"
        for ds in everything:
            _mk(root, ds, "C", 10, role="candidate")        # no default track at all
        assert all(x[1] == "NOT EVALUABLE" for x in default_criteria(Tree(root), "C"))

    def c14(root):
        _base(root)
        f = root / "scaled/main/phishing/C.json"
        d = json.loads(f.read_text())
        d["tuned"]["summary"][HEAD]["passes_median"] = 3.0  # a stored median that its per-seed values contradict
        f.write_text(json.dumps(d))
        t = Tree(root)
        assert any("disagrees with the value recomputed" in w for w in t.warnings), t.warnings
        assert value(t, "phishing", "C", "tuned", "passes")["v"] == 10

    def c15(root):
        for lam in ("main", "ill"):
            _base(root, datasets=HELD_OUT + SEEN, lam=lam)
            for ds in HELD_OUT + SEEN:
                _mk_timing(root, ds, {"C": (1.0, 20.0), "A": (4.0, 10.0), "B": (2.0, 5.0)}, lam=lam)
        every = HELD_OUT + SEEN

        def all_met(lam):
            lines = win_criteria(Tree(root, lam=lam), "C")
            assert len(lines) == 12 and all(x[1] == "MET" for x in lines), [x for x in lines if x[1] != "MET"]

        def sgd(ds, lam):                                   # a method restricted to the 1e-3 target (note N6)
            _mk(root, ds, "sgd", 50, lam=lam)
            f = root / "scaled" / lam / ds / "sgd.json"
            d = json.loads(f.read_text())
            d["targets_of_method"] = [1e-3]
            del d["tuned"]["summary"][HEAD], d["tuned"]["summary"][DEEP]
            f.write_text(json.dumps(d))
            _mk_timing(root, ds, {"C": (1.0, 20.0), "A": (4.0, 10.0), "B": (2.0, 5.0), "sgd": (None, 1.0)}, lam=lam)
        all_met("main"), all_met("ill")
        sgd("satimage", "main")                             # its file is then required on every dataset
        assert all(x[1] == "NOT EVALUABLE" for x in win_criteria(Tree(root), "C"))
        for lam in ("main", "ill"):
            for ds in every:
                sgd(ds, lam)
        all_met("main"), all_met("ill")                     # present everywhere, never reaching 1e-6: no effect
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["criteria", "--candidate", "C", "--root", str(root)])
            main(["headline", "--candidate", "C", "--root", str(root), "--json", str(root / "h.json")])
            main(["status", "--root", str(root)])
            main(["table", "--root", str(root), "--lam", "main", "--group", "heldout", "--latex",
                  str(root / "t.tex")])
        out = buf.getvalue()
        assert "independent rerun" in out and "[MET" in out and "\\toprule" in (root / "t.tex").read_text()
        js = json.loads((root / "h.json").read_text())
        b0 = [b for b in js["blocks"] if b["group"] == "heldout" and b["denominator"] == "i"
              and b["metric"] == "passes" and b["candidate_track"] == "tuned"][0]
        assert abs(b0["gmean"] - 0.5) < 1e-12
        p = profile_data([Tree(root, lam="main"), Tree(root, lam="ill")], HELD_OUT, "passes")
        assert len(p["pairs"]) == 26 and profile_fraction(p["ratios"]["C"], 1) == 1.0
        assert profile_fraction(p["ratios"]["A"], 1.99) == 0.0 and profile_fraction(p["ratios"]["A"], 2) == 1.0
        assert profile_fraction(p["ratios"]["B"], 4) == 1.0 and profile_fraction(p["ratios"]["B"], 3.9) == 0.0

    def c16(root):
        _base(root, cand_role="published")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                check_candidate(Tree(root), "C")
        except SystemExit as e:
            assert "primary candidate must have the role" in str(e)
            return
        raise AssertionError("a published method was accepted as the candidate")

    case("1 all reach: hand-computed geometric mean 2^(-11/13), median [min, max], wins, worst", c1)
    case("2 candidate fails where the best reaches: 'at least', counted above 1.25 (also with a bound below 1.25); "
         "both flags together", c2)
    case("3 candidate reaches where no method to beat does: 'at most', enters at passes/100", c3)
    case("4 neither reaches: left out of the mean and counted", c4)
    case("5 candidate with fewer seeds reaching than the best counts above 1.25 with a ratio below 1 (A1.6 e)", c5)
    case("6 five of ten seeds is 'not reached', six of ten is reached (A1.5)", c6)
    case("7 a study baseline better than every published method changes denominator (ii) only", c7)
    case("8 an arm (or a second 'candidate') better than everything changes no denominator", c8)
    case("9 dense-only candidate on sparse data is a failure, not a missing cell; restricted group excludes it", c9)
    case("10 a missing cell makes the headline 'incomplete' and the criteria NOT EVALUABLE", c10)
    case("11 a stale file (five seeds) is ignored and reported", c11)
    case("12 seconds headline not available when a timing file is missing; hand-computed when all are there", c12)
    case("12b seconds conventions with failures (full-run seconds); timing of another configuration", c12b)
    case("12c a method reaching on ten seeds whose timed run does not (note N5 a, b)", c12c)
    case("13 default-track rule: 12 of 13 and 15 of 16 MET, 11 of 13 NOT MET, no default NOT EVALUABLE", c13)
    case("14 a stored median contradicted by its per-seed values is reported; the recomputed value is used", c14)
    case("15 criteria over lam main and ill, restricted-target method, command lines, JSON, LaTeX, profiles", c15)
    case("16 a method whose role is not 'candidate' or 'arm' is refused as the candidate", c16)
    print(f"{sum(results)} of {len(results)} cases passed")
    if not all(results):
        sys.exit(1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, lam=True, b=True):
        p.add_argument("--root", default=DEFAULT_ROOT, help="result tree (default adam/results/bench)")
        p.add_argument("--track", default="scaled", choices=("scaled", "raw"))
        if lam:
            p.add_argument("--lam", default="main", choices=("main", "ill"))
        if b:
            p.add_argument("--b", type=int, default=128)

    stale_help = "FORMAT CHECK ONLY: also read files that do not have ten reporting seeds (not results)"
    p = sub.add_parser("status"); common(p); p.add_argument("--allow-stale", action="store_true", help=stale_help)
    p = sub.add_parser("table"); common(p)
    p.add_argument("--group", default="all", choices=["all"] + list(GROUPS))
    p.add_argument("--latex", default=None); p.add_argument("--allow-stale", action="store_true", help=stale_help)
    p = sub.add_parser("headline"); common(p)
    p.add_argument("--candidate", required=True); p.add_argument("--json", default=None)
    p = sub.add_parser("criteria"); common(p, lam=False, b=False)
    p.add_argument("--candidate", required=True); p.add_argument("--json", default=None)
    p = sub.add_parser("profiles"); common(p, lam=False)
    p.add_argument("--candidate", required=True); p.add_argument("--out", required=True)
    p.add_argument("--group", default="heldout", choices=list(GROUPS)); p.add_argument("--lams", default="main,ill")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    {"status": cmd_status, "table": cmd_table, "headline": cmd_headline, "criteria": cmd_criteria,
     "profiles": cmd_profiles, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
