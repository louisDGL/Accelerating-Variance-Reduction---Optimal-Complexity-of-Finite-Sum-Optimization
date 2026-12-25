#!/usr/bin/env python3
"""Suite A of the final test: the tasks of OpenML-CC18 (design: paper/adam/notes/v3_recognized_benchmarks.md, Section 2): 64 fresh ones, 8 opened ones.

    python3 adam/recognized/cc18.py meta     # read the PUBLIC METADATA again, compare with the survey, write cc18_table.csv
    python3 adam/recognized/cc18.py table    # print the tables of the report (Markdown), made from cc18_table.csv only
    python3 adam/recognized/cc18.py check NAME...    # build problems and print sizes and sanity figures (opened ones only
                                                     # before the freeze: lock() of problems.py refuses the others)
    python3 adam/recognized/cc18.py copies NAME...   # the two copies of OpenML of the same version, entry by entry (opened ones only, too)

Interface (README.md, Section 2): TASKS, EXCLUDED, build(name), groups(name). Names: cc18_<task id> (standardized columns
and a column of ones), cc18rms_<task id> (columns divided by their root mean square: the registered scaling of the study).

Sources of the rules
- List of the 72 tasks: https://www.openml.org/api/v1/json/study/99 (Bischl et al., arXiv:1708.03731).
- Target, official split, columns to leave out, types of the columns, MD5 sums: OpenML API (task/, data/, data/features/).
  A column is left out if data/ names it in ignore_attribute or row_id_attribute, or if data/features/ flags it.
- Mean imputation of numeric columns, one-hot coding of symbolic ones: example pipeline of Bischl et al., page 5
  (SimpleImputer() and OneHotEncoder(handle_unknown="ignore") of scikit-learn, defaults: mean, no category dropped).
- Standardization, column of ones, a missing symbolic entry as a category, rows of repeat 0 and fold 0: design, Section 2.
- Second scaling: core.load_problem of adam/bench, track "scaled" (all-zero columns dropped, no centring).
Every statistic (means, deviations, categories, constant columns) is computed on the training rows only.

Two sources. The file is the ARFF of the dataset version, checked by its MD5. When it cannot be read (address dead, wrong MD5, file that the parser refuses,
column of another type), the second copy that OpenML keeps of the SAME version is read instead (Parquet; parquet.py): it has no published checksum, so it
must have the columns of the metadata (names, order, types), their number of rows, of missing entries and of classes. Same coding, same split. The source used
and the reason are in "info", hence in the stored file, and are printed. If both fail, the build stops with the two reasons: the task is then listed as not run.
"""
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE / "cc18_table.csv"                       # metadata fixed before the test, one line per task (72)
SURVEY = HERE.parent / "dev2" / "recognized" / "cc18_tasks.csv"      # list of the survey: status, raw-data families
API = "https://www.openml.org/api/v1/json/"
SPLITS = "https://openml.org/api_splits/get/{0}/Task_{0}_splits.arff"
SECOND = "https://data.openml.org/datasets/{1:04d}/{0:04d}/dataset_{0}.pq"      # second copy, by number of the dataset version

# ------------------------------------------------------------------ constants of the design
B = 128                                               # batch size
REPEAT, FOLD = "0", "0"                               # official split used; the test rows of the fold are held out
# groups that are described (design, Section 7): labels in increasing order; batches of 128 per pass, the last one may be shorter; D = (K - 1) d
GROUPS = {"n/D": ("below 10", "10 to 100", "above 100"), "batches per pass": ("fewer than 10", "10 to 78", "more than 78"),
          "classes": ("two", "more than two"), "D": ("up to 1024", "above 1024")}
# raw-data family where the survey gives none and another suite holds the same raw data under another name
FAMILY = {"mnist_784": "mnist", "PhishingWebsites": "phishing", "connect-4": "connect4", "credit-g": "german credit"}


def lam_main(n):
    return 1.0 / n


def lam_ill(n):
    return 1e-2 / n


LAMS = {"main": lam_main, "ill": lam_ill}             # names of adam/bench/core.py


# ------------------------------------------------------------------ list of the tasks, from the metadata
def _rows():
    with open(TABLE, newline="") as f:
        return list(csv.DictReader(f))


def _train_rows(n):
    """Expected number of training rows. Fold 0 holds ceil(n / 10) rows in the eight opened tasks."""
    return 9 * n // 10


META, TASKS, EXCLUDED = {}, {}, {}
for _r in (_rows() if TABLE.exists() else []):
    META[_r["task_id"]] = _r
    _n, _d, _K = int(_r["n_rows"]), int(_r["d_coded"]), int(_r["K"])
    if _r["status"] == "opened":
        EXCLUDED[_r["task_id"]] = (_r["name"], "raw data already opened by the study: " + _r["overlap"])
    for _s, _note in (("cc18", "standardized columns, column of ones"), ("cc18rms", "columns divided by their root mean square")):
        TASKS["%s_%s" % (_s, _r["task_id"])] = {
            "suite": _s, "status": _r["status"], "family": _r["family"], "title": _r["name"], "b": B, "lams": dict(LAMS),
            "expected": {"n": _train_rows(_n), "d": _d + (_s == "cc18"), "K": _K, "n_all": _n}, "abs_target": None,
            "note": _note + "; expected d before constant columns are dropped"}


def groups(problem, d=None, K=None):
    """{grouping: class} of the design, Section 7: groups(name), from the public metadata (training rows, coded columns without the column of ones), hence
    fixed before any fresh file is read; or groups(n, d, K) for a problem of another suite."""
    n = problem
    if d is None:
        m = META[problem.split("_")[1]]
        n, d, K = _train_rows(int(m["n_rows"])), int(m["d_coded"]), int(m["K"])
    D, m = (K - 1) * d, -(-n // B)
    at = {"n/D": (n >= 10 * D) + (n > 100 * D), "batches per pass": (m >= 10) + (m > 78), "classes": K > 2, "D": D > 1024}
    return {g: GROUPS[g][int(i)] for g, i in at.items()}


# ------------------------------------------------------------------ download (kept in memory, nothing written) and parsing
def _get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except OSError:                               # URLError, HTTPError and time-outs are OSErrors
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def _unlock(name):
    """Refuse a fresh problem until the method is frozen."""
    if TASKS[name]["status"] != "opened":
        sys.path.insert(0, str(HERE))
        from problems import lock                     # imported here: problems.py imports this module
        lock(name)


def _kinds(code):
    """'n16 t1' -> ['n'] * 16 + ['t']: n numeric, s symbolic, t target, i ignored, in the order of the file."""
    return [w[0] for w in code.split() for _ in range(int(w[1:]))]


def parse_arff(raw, kinds):
    """(numeric block with nan for missing, {column: object array with None for missing}, target) of a dense ARFF file.
    The parser is liac-arff (the one of OpenML's own client), in the copy shipped with scikit-learn."""
    from sklearn.externals import _arff
    a = _arff.load(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="replace"), return_type=_arff.DENSE_GEN)
    if len(a["attributes"]) != len(kinds):
        raise ValueError("%d columns in the file, %d in the metadata" % (len(a["attributes"]), len(kinds)))
    for (nm, t), k in zip(a["attributes"], kinds):
        if (k == "n" and t not in ("NUMERIC", "REAL", "INTEGER")) or (k == "s" and not isinstance(t, list)):
            raise ValueError("column %r: type of the file and of the metadata differ" % nm)
    num = [j for j, k in enumerate(kinds) if k == "n"]
    sym = [j for j, k in enumerate(kinds) if k == "s"]
    tgt = kinds.index("t")
    A, S, y = [], [], []
    for row in a["data"]:
        A.append(np.array([row[j] for j in num], dtype=np.float64))    # None becomes nan
        S.append([row[j] for j in sym])
        y.append(row[tgt])
    if any(v is None for v in y):
        raise ValueError("missing target")
    names = [a["attributes"][j][0] for j in range(len(kinds))]
    cols = {j: np.array([r[i] for r in S], dtype=object) for i, j in enumerate(sym)}
    return np.array(A).reshape(len(y), len(num)), cols, np.array([str(v) for v in y]), names


def read_split(raw, n):
    """Row numbers (training, held out) of the official split, repeat 0 and fold 0, in the order of the file of data."""
    text = raw.decode("ascii")
    part = {"TRAIN": [], "TEST": []}
    for line in text[re.search(r"@data", text, re.I).end():].split("\n"):
        w = line.strip().split(",")
        if len(w) == 4 and w[2] == REPEAT and w[3] == FOLD:
            part[w[0]].append(int(w[1]))
    tr, te = np.sort(part["TRAIN"]), np.sort(part["TEST"])
    if not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(n)):
        raise ValueError("the split is not a partition of the rows")
    return tr, te


# ------------------------------------------------------------------ preprocessing (statistics of the training rows only)
def code(A, cols, kinds, tr):
    """Matrix of all the rows, in the order of the columns of the file: numeric columns imputed by the training mean;
    symbolic columns one-hot (training categories in sorted order, then "missing" if a training entry is missing; a
    category absent from the training rows gives zeros). Returns (Z, info)."""
    out, i, info = [], 0, {"imputed": 0, "all_missing": 0, "unseen": 0}
    held = np.ones(len(A), dtype=bool)
    held[tr] = False
    for j, k in enumerate(kinds):
        if k == "n":
            v = A[:, i].copy()
            i += 1
            miss = np.isnan(v)
            if miss[tr].all():                        # nothing to impute from: the column is dropped
                info["all_missing"] += 1
                continue
            if miss.any():
                v[miss] = v[tr][~miss[tr]].mean()
                info["imputed"] += int(miss.sum())
            out.append(v[:, None])
        elif k == "s":
            miss = np.array([x is None for x in cols[j]])
            v = np.array(["" if m else str(x) for x, m in zip(cols[j], miss)])
            cats = np.unique(v[tr][~miss[tr]])
            H = (v[:, None] == cats) & ~miss[:, None]
            if miss[tr].any():
                H = np.column_stack([H, miss])
            info["unseen"] += int((held & ~H.any(axis=1)).sum())
            out.append(H.astype(np.float64))
    return np.concatenate(out, axis=1), info


def scale(Z, tr, scaling):
    """Scaled matrix of all the rows (scaling "cc18" or "cc18rms") and the number of columns dropped."""
    T = Z[tr]
    if scaling == "cc18":
        keep = T.max(axis=0) > T.min(axis=0)
        T = T[:, keep]
        mean = T.mean(axis=0)
        mean += (T - mean).mean(axis=0)               # second pass: columns with a mean far larger than their deviation
        Z = Z[:, keep] - mean
        sd = np.sqrt((Z[tr] ** 2).mean(axis=0))
        Z /= sd
        Z = np.column_stack([Z, np.ones(len(Z))])
    else:
        rms = np.sqrt((T * T).mean(axis=0))
        keep = rms > 0
        Z = Z[:, keep] / rms[keep]
    return np.ascontiguousarray(Z), int((~keep).sum())


def _same(a, b):
    """Quotes and spaces of a column name may differ between the file and the metadata."""
    return re.sub(r"\W", "", a).lower() == re.sub(r"\W", "", b).lower()


def from_arff(m, kinds):
    raw = _get(m["url"])
    if hashlib.md5(raw).hexdigest() != m["md5"]:
        raise ValueError("the file is not the one of the metadata (MD5)")
    return parse_arff(raw, kinds)


def from_parquet(m, kinds):
    """The same four things as parse_arff, from the second copy."""
    import parquet
    k = int(m["data_id"])
    names, cols, declared = parquet.read(_get(SECOND.format(k, k // 10000)))
    if len(names) != len(kinds):
        raise ValueError("%d columns in the second copy, %d in the metadata" % (len(names), len(kinds)))
    for nm, c, t, w in zip(names, cols, declared, kinds):
        number = c.dtype != object
        if (w == "n" and not number) or (w == "s" and number and t != "categorical"):
            raise ValueError("column %r: type of the second copy and of the metadata differ" % nm)
    y = cols[kinds.index("t")]
    if y.dtype != object:                             # numbers as class names: written as ARFF writes them
        y = np.array([None if v != v else "%d" % v if v == int(v) else repr(float(v)) for v in y], dtype=object)
    A = np.column_stack([c for c, w in zip(cols, kinds) if w == "n"]) if "n" in kinds else np.zeros((len(y), 0))
    S = {j: c for j, (c, w) in enumerate(zip(cols, kinds)) if w == "s"}
    missing = int(np.isnan(A).sum()) + sum(int(sum(v is None for v in c)) for c in S.values())
    if any(v is None for v in y) or missing != int(m["missing"]) or len(set(y)) != int(m["K"]):
        raise ValueError("missing entries or classes of the second copy differ from the metadata")
    return A, S, np.array([str(v) for v in y]), names


def read_raw(name, source=None):
    """Download the file and the split of a task: (numeric block, symbolic columns, target, kinds, training, held-out, {"source", "source_note"}).
    source: "arff" or "parquet" to ask for one copy (test); None: the first one, then the other."""
    if name not in TASKS:
        raise KeyError(name)
    _unlock(name)
    m = META[name.split("_")[1]]
    kinds, why = _kinds(m["columns"]), []
    for kind, fn, url in (("arff", from_arff, m["url"]), ("parquet", from_parquet, SECOND.format(int(m["data_id"]), int(m["data_id"]) // 10000))):
        if source not in (None, kind):
            continue
        try:
            A, cols, y, names = fn(m, kinds)
            if not _same(names[kinds.index("t")], m["target"]) or len(y) != int(m["n_rows"]):
                raise ValueError("target or number of rows differ from the metadata")
            break
        except Exception as e:                        # any failure of the first copy leads to the second one, with its reason on record
            why.append("%s: %s: %s" % (kind, type(e).__name__, str(e)[:200]))
            print("%s: %s" % (name, why[-1]), file=sys.stderr, flush=True)
    else:
        raise ValueError("%s: no copy can be read (%s)" % (name, "; ".join(why)))
    tr, te = read_split(_get(SPLITS.format(m["task_id"])), len(y))
    return A, cols, y, kinds, tr, te, {"source": url, "source_note": "; ".join(why)}


def copies(name):
    """Every entry of the two copies: prints whether they are equal."""
    a, b = read_raw(name, "arff"), read_raw(name, "parquet")
    same = {"numbers": np.array_equal(a[0], b[0], equal_nan=True), "symbols": all(
        all((u is None) == (v is None) and (u is None or str(u) == str(v)) for u, v in zip(a[1][j], b[1][j])) for j in a[1]), "target": np.array_equal(a[2], b[2])}
    pa, pb = build(name, a), build(name, b)
    same["problem"] = all(np.array_equal(pa[k], pb[k]) for k in ("X", "y", "X_test", "y_test"))
    far = float(np.nanmax(np.abs(a[0] - b[0]), initial=0.0)) if a[0].size else 0.0
    print("%s %s: %s; largest difference of a number %.3g" % (name, TASKS[name]["title"], ", ".join("%s %s" % (k, "equal" if v else "DIFFERENT") for k, v in same.items()), far), flush=True)
    return all(same.values())


def build(name, raw=None):
    """The problem, ready for problems.fetch. raw: result of read_raw (to build the two scalings from one download)."""
    A, cols, y, kinds, tr, te, source = read_raw(name) if raw is None else raw
    Z, info = code(A, cols, kinds, tr)
    coded = Z.shape[1]
    Z, dropped = scale(Z, tr, name.split("_")[0])
    labels = np.unique(y[tr])
    if len(labels) != TASKS[name]["expected"]["K"] or not np.isin(y[te], labels).all():
        raise ValueError("%s: a class is absent from the training rows" % name)
    yi = np.searchsorted(labels, y).astype(np.int64)
    if not np.isfinite(Z).all():
        raise ValueError("%s: a value is not finite" % name)
    info.update(columns_coded=coded, columns_dropped=dropped, labels=[str(s) for s in labels],
                split="official split, repeat 0, fold 0", **source)
    return {"X": Z[tr], "y": yi[tr], "X_test": Z[te], "y_test": yi[te], "info": info}


# ------------------------------------------------------------------ metadata and tables
def make_table():
    """Read the public metadata of the 72 tasks (sizes, types, identifiers: no data file, no split, no result), stop on any
    difference with the survey, write cc18_table.csv."""
    api = lambda u: json.loads(_get(API + u))
    as_list = lambda v: [] if not v else [v] if isinstance(v, str) else list(v)
    survey = {r["task_id"]: r for r in csv.DictReader(open(SURVEY, newline=""))}
    ids = [str(t) for t in api("study/99")["study"]["tasks"]["task_id"]]
    assert set(ids) == set(survey) and len(ids) == 72, "list of tasks"
    out = []
    for tid in sorted(ids, key=int):
        s = survey[tid]
        t = {x["name"]: x for x in api("task/" + tid)["task"]["input"]}
        src, proc = t["source_data"]["data_set"], t["estimation_procedure"]["estimation_procedure"]
        par = {p["name"]: p.get("value") for p in proc["parameter"]}
        assert proc["type"] == "crossvalidation" and par["number_folds"] == "10" and par["number_repeats"] == "1", tid
        assert src["data_set_id"] == s["data_id"], tid
        d = api("data/" + s["data_id"])["data_set_description"]
        feats = sorted(api("data/features/" + s["data_id"])["data_features"]["feature"], key=lambda x: int(x["index"]))
        left_out = set(as_list(d.get("ignore_attribute")) + as_list(d.get("row_id_attribute")))
        kinds, dc, missing = "", 0, 0
        for x in feats:
            nv, mv = len(x.get("nominal_value") or []), int(x["number_of_missing_values"])
            if x["name"] == src["target_feature"]:
                kinds, K = kinds + "t", nv
            elif x["name"] in left_out or "true" in (x["is_ignore"], x["is_row_identifier"]):
                kinds += "i"
            else:
                assert x["data_type"] in ("numeric", "nominal"), (tid, x["name"])
                kinds += "n" if x["data_type"] == "numeric" else "s"
                dc += 1 if x["data_type"] == "numeric" else nv + (mv > 0)
                missing += mv
        got = (d["name"], kinds.count("n"), kinds.count("s"), K, dc, missing)
        want = (s["name"],) + tuple(int(s[k]) for k in ("n_numeric", "n_symbolic", "n_classes", "d_onehot", "n_missing_values"))
        assert got == want and kinds.count("t") == 1 and d["status"] == "active", (tid, got, want)
        status = "opened" if s["status"] == "opened" else "fresh"        # "planned_fresh" of the survey: not opened either
        fam = s["raw_data_family"] or FAMILY.get(s["name"], s["name"])
        out.append({"task_id": tid, "data_id": s["data_id"], "name": s["name"], "status": status, "family": fam, "n_rows": s["n_rows"],
                    "numeric": got[1], "symbolic": got[2], "missing": missing, "d_coded": dc, "K": K, "target": src["target_feature"],
                    "columns": " ".join(g.group()[0] + str(len(g.group())) for g in re.finditer(r"(.)\1*", kinds)),
                    "url": d["url"], "md5": d["md5_checksum"], "overlap": s["overlap"]})
    with open(TABLE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print("%d tasks agree with the survey; %s written" % (len(out), TABLE.name))


def table():
    """Markdown tables of the report: the tasks run, the size of the groups, the tasks left out."""
    fresh = [m for m in META.values() if m["task_id"] not in EXCLUDED]
    lines = ["Rows: training rows (nine tenths). d: columns after coding, before constant columns are dropped and without "
             "the column of ones. D = (K - 1) d. Batches: training rows / 128, rounded up.", "",
             "| task | name | rows | d | K | D | batches per pass | raw-data family |", "|---|---|---|---|---|---|---|---|"]
    count = {}
    for m in fresh:
        n, d, K = _train_rows(int(m["n_rows"])), int(m["d_coded"]), int(m["K"])
        lines.append("| %s | %s | %d | %d | %d | %d | %d | %s |" % (m["task_id"], m["name"], n, d, K, (K - 1) * d, -(-n // B), m["family"]))
        for i, (g, v) in enumerate(groups(n, d, K).items()):
            count.setdefault((i, GROUPS[g].index(v), g + ": " + v), set()).add((m["task_id"], m["family"]))
    lines += ["", "%d tasks, %d raw-data families." % (len(fresh), len({m["family"] for m in fresh})), "",
              "| group | tasks | families |", "|---|---|---|"]
    lines += ["| %s | %d | %d |" % (v, len(s), len({f for _, f in s})) for (_, _, v), s in sorted(count.items())]
    lines += ["", "| task left out | name | reason |", "|---|---|---|"] + ["| %s | %s | %s |" % (t, a, r) for t, (a, r) in EXCLUDED.items()]
    return "\n".join(lines)


def check(name, raw=None):
    """One line of sanity figures of a problem."""
    p = build(name, raw)
    X, y, e = p["X"], p["y"], TASKS[name]["expected"]
    r2 = (X * X).sum(axis=1)
    rank = np.linalg.matrix_rank(X.T @ X, hermitian=True) if X.shape[1] <= 1000 else -1
    print(json.dumps({"name": name, "title": TASKS[name]["title"], "n": len(y), "n_expected": e["n"], "n_test": len(p["y_test"]),
                      "d": X.shape[1], "d_expected": e["d"], "K": int(y.max()) + 1, "rank": int(rank), "classes": np.bincount(y).tolist(),
                      "max_row_over_mean": round(float(r2.max() / r2.mean()), 1), "max_abs_test": round(float(np.abs(p["X_test"]).max()), 1),
                      **{k: v for k, v in p["info"].items() if k in ("imputed", "all_missing", "unseen", "columns_coded", "columns_dropped")}}))
    return p


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "meta":
        make_table()
    elif cmd == "table":
        print(table())
    elif cmd == "check":
        for nm in sys.argv[2:]:
            check(nm)
    elif cmd == "copies":
        sys.exit(0 if all([copies(nm) for nm in sys.argv[2:]]) else 1)
    else:
        sys.exit(__doc__)
