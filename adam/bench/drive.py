#!/usr/bin/env python3
"""Driver of the benchmark runs (orchestrator's tool): which cells of a stage are done, the two kinds of work that a
cluster job does, and the submission of ONE bounded batch of such jobs per call (`submit`; it never waits, never
loops and no job submits a job).

When a cell counts as done (function `problems`, the single rule used by `plan`, `work`, `submit` and `stale`;
adam/bench/headline.py does not apply it by itself on 23 Dec 2026, which is why `stale` must list nothing before a
headline is computed): its result file exists and is readable; its content names the cell of its path (dataset,
lam, track, b, method), carries the reporting seeds 10 to 19, no diagnostic override and the stall rule of the
tuning; a stamp exists; the stamp matches the present method file, the method files it loads and its engine; the
stamp holds the hash of this very result (SHA-256 of its canonical JSON text); the result's reference value is the
one stored now. A change of core.py or run.py does not make a cell stale by itself (these files also change for
reasons that leave a method untouched): `stale` lists such cells for a decision by hand, and it must list nothing
before a headline is computed. Versions of run.py compared by hand and found equivalent are in EQUIVALENT_RUN.

Stages (Amendment 1, A1.11, of paper/adam/process/BENCH_PROTOCOL.md), all on the scaled track at b = 128:
  A: lam = 1/n ("main"), the 13 held-out datasets and mnist (development control)
  B: the same datasets at lam = 1e-2/n ("ill")
  C: the seven datasets seen during the design, both values of lam

Commands (from the repository root):
  python3 adam/bench/drive.py plan  --stage A [--roles published,study-baseline] [--methods a,b]
        prints, per dataset, the methods whose cell is not done (no result, another code version, no stamp, ...)
  python3 adam/bench/drive.py refs  --stage A [--workers 16]
        inside a cluster job: computes the missing reference values of the stage, `workers` at a time
  python3 adam/bench/drive.py work  --dataset D --lam main [--track scaled] [--b 128] --methods a,b,c [--minutes 100]
        inside a cluster job: runs `run.py tune` for each method in turn (each tune uses every core of the job),
        skips the cells already done, and stops starting new ones when the time left is short
  python3 adam/bench/drive.py stale --stage A
        lists the cells that have a result file but do not count as done, with the reason (another version of the
        method file, of a method file it loads, of its engine, of core.py or of run.py; no stamp; a result changed
        after its stamp; a content that does not match the path; another reference value), and the result files
        whose method file no longer exists
  python3 adam/bench/drive.py backfill
        transition tool (23 Dec 2026), safe to run again: completes the stamps written by earlier versions of this
        driver, (a) with the hashes of the method files that a method file loads, when those files were last
        modified before the cell began, (b) with the hash of the result, when the result file was last modified no
        later than five seconds after the end of the minute recorded in the stamp
  python3 adam/bench/drive.py submit --stage A [--roles ..] [--methods ..] [--max-jobs 4] [--minutes 100] [--chunk 40]
        submits ONE bounded batch of `work` jobs through adam/tools/cluster.py and prints their ids; it does not wait
        and does not loop. One job per dataset and chunk of methods, small datasets first; a dataset of HEAVY, or any
        dataset with --chunk below the number of its missing methods, gets several jobs that run at the same time on
        different methods (a method is never given to two live jobs: see the claims)
`work`, `submit` and `refs` refuse to run when ADAM_BENCH_OUT is set (run.py would then write the results elsewhere).
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
RES = ROOT / "adam" / "results" / "bench"

HELD_OUT = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "news20"]                       # 13 untouched datasets (A1.2)
SEEN = ["pendigits", "satimage", "letter", "a9a", "usps", "covtype_bin", "covtype"]   # seen during the design (A1.1)
SPARSE = {"rcv1", "realsim", "news20"}
FRESH = ["svmguide1", "dna", "segment", "poker", "madelon", "skin_nonskin", "gisette", "smallnorb",
         "webspam"]                             # opened after the freeze of the second round only (A4.5, A4.7, A8.1)
PROXIES = ["px_codrna3k", "px_shuttle2k", "px_sensorless2k", "px_connect2k", "px_protein2k", "px_w8a2k",
           "px_highd"]                          # validation problems made from development data (make_proxies.py)
APART = {"news20": "published cells lack", "gisette": "built from MNIST (A8.1)"}      # run, printed, never counted
STAGES = {
    "A": [(d, "main") for d in HELD_OUT + ["mnist"]],
    "B": [(d, "ill") for d in HELD_OUT],
    "C": [(d, lam) for lam in ("main", "ill") for d in SEEN],
    "F": [(d, lam) for lam in ("main", "ill") for d in FRESH],
    "P": [(d, "main") for d in PROXIES],
}
REPORT_SEEDS = 10                                                           # Amendment 1, A1.5


def spec_of(name):
    s = importlib.util.spec_from_file_location("m_" + name, BENCH / "methods" / (name + ".py"))
    m = importlib.util.module_from_spec(s)
    sys.path.insert(0, str(BENCH))
    s.loader.exec_module(m)
    return m.SPEC


def all_methods(roles=None):
    out = []
    for f in sorted((BENCH / "methods").glob("*.py")):
        if f.name.startswith("_"):
            continue
        sp = spec_of(f.stem)
        role = sp.get("role", "published")
        if roles is None or role in roles:
            out.append((f.stem, role, bool(sp.get("needs_dense"))))
    return out


def result_file(dataset, lam, method, track="scaled", b=128):
    name = method + ("" if b == 128 else f"__b{b}") + ".json"
    return RES / track / lam / dataset / name


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _loads(src, names):
    """Names of the method files that a source text loads: by an import statement, by a file name ("saga.py") given
    to importlib, or, in a file that calls spec_from_file_location, by a bare string equal to the name of a method
    file (the helper `_load("lkatyusha")` of lkatyusha_sr1.py). Docstrings and comments do not count."""
    tree = ast.parse(src)
    doc = {id(n.body[0].value) for n in ast.walk(tree)
           if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
           and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    by_file = "spec_from_file_location" in src
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[0])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc:
            v = n.value
            if v.endswith(".py"):
                out.add(os.path.basename(v)[:-3])
            elif by_file:
                out.add(v)
    return out & names


def deps_of(method):
    """The method files and engines that the file of `method` loads, directly or through another method file
    (a wrapper such as cov_saga_box2.py calls the `run` of its parent: a change of the parent changes the cell)."""
    names = {f.stem for f in (BENCH / "methods").glob("*.py")}
    seen, todo = set(), [method]
    while todo:
        m = todo.pop()
        for d in _loads((BENCH / "methods" / (m + ".py")).read_text(), names) - seen - {method}:
            seen.add(d)
            todo.append(d)
    return sorted(seen)


def code_hashes(method):
    """SHA-256 of the files a cell depends on: its method file ("method"), the engines it loads, directly or through
    another method file ("engine:<name>", a file of methods/ whose name starts with an underscore), the other method
    files it loads ("dep:<name>") and the two files of the harness ("core", "run")."""
    out = {"method": sha(BENCH / "methods" / (method + ".py")), "core": sha(BENCH / "core.py"),
           "run": sha(BENCH / "run.py")}
    for d in deps_of(method):
        out[("engine:" if d.startswith("_") else "dep:") + d] = sha(BENCH / "methods" / (d + ".py"))
    return out


def stamp_file(dataset, lam, method, track="scaled", b=128):
    name = method + ("" if b == 128 else f"__b{b}") + ".json"
    return RES / "_stamps" / track / lam / dataset / name


def read_stamp(dataset, lam, method, track="scaled", b=128):
    try:
        st = json.loads(stamp_file(dataset, lam, method, track, b).read_text())
    except (OSError, ValueError):
        return None
    return st if isinstance(st, dict) else None       # valid JSON that is not an object is not a stamp


def canon_hash(obj):
    """SHA-256 of the canonical JSON text of a result (keys sorted, no spaces). The bundles of adam/bench/bundle.py
    keep the JSON of a result and not its bytes: this hash is unchanged by packing and unpacking."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stamp(dataset, lam, method, hashes, track="scaled", b=128):
    """Records the hashes of the code that produced a cell and the hash of its result, one small file per cell
    (several jobs may work on the same dataset at once, on different methods)."""
    res = json.loads(result_file(dataset, lam, method, track, b).read_text())
    f = stamp_file(dataset, lam, method, track, b)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(hashes, result=canon_hash(res), when=time.strftime("%Y-%m-%d %H:%M")), indent=1,
                              sort_keys=True))
    os.replace(tmp, f)


# Versions of run.py that the orchestrator compared by hand with the present one and found equivalent for the
# benchmark (decision recorded in Amendment 2, A2.4, of the protocol): `stale` does not list a cell for them alone.
EQUIVALENT_RUN = {
    "ee8dccb5fd47e2955e06d5511388ac21eab89b679178f1907df0d5554304ae0f":
        "before the two lines of 22 Dec 23:33 that pass the diagnostic key --override to the default track "
        "(the key needs ADAM_BENCH_OUT and is never given by this driver)",
}
KEYS = ("method", "engine:", "dep:")      # a difference in one of these makes a cell stale without a decision by hand


def differences(stamp_rec, now):
    """Keys of `now` (present hashes) that the stamp does not match, the accepted versions of run.py excepted."""
    out = []
    for k, v in now.items():
        if stamp_rec.get(k) == v or (k == "run" and stamp_rec.get(k) in EQUIVALENT_RUN):
            continue
        out.append(k)
    return out


def ref_file(dataset, lam, track="scaled"):
    if dataset == "mnist":
        return RES / "ref" / "mnist.json"
    return RES / "ref" / f"{dataset}__{track}__{lam}.json"


def read_ref(dataset, lam, track="scaled"):
    """The stored reference of a cell, or None when the file is absent, unreadable or without a reference value."""
    try:
        r = json.loads(ref_file(dataset, lam, track).read_text())
    except (OSError, ValueError):
        return None
    return r if isinstance(r, dict) and isinstance(r.get("fref"), float) else None


def problems(dataset, lam, method, track="scaled", b=128):
    """Reasons why a cell does not count as done; an empty list means done. The conditions are those of the module
    docstring; the hashes of core.py and run.py are NOT among them (see `stale`)."""
    f = result_file(dataset, lam, method, track, b)
    if not f.exists():
        return ["no result"]
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return ["unreadable result"]
    if not isinstance(d, dict):                    # valid JSON that is not an object
        return ["unreadable result"]
    out = []
    for k, v in (("dataset", dataset), ("lam_name", lam), ("track", track), ("b", b), ("method", method)):
        if d.get(k) != v:
            out.append("content: " + k)
    if d.get("reporting_seeds") != list(range(10, 10 + REPORT_SEEDS)):
        out.append("content: reporting seeds")
    if d.get("override") != {}:                    # every ten-seed file stored on 23 Dec 2026 has this key
        out.append("content: override")
    if d.get("stall_rule_in_tuning") is not True:
        out.append("content: stall rule")
    st = read_stamp(dataset, lam, method, track, b)
    if st is None:
        return out + ["no stamp"]
    if not (BENCH / "methods" / (method + ".py")).exists():
        return out + ["no method file"]
    out += [k for k in differences(st, code_hashes(method)) if k.startswith(KEYS)]
    if "result" not in st:
        out.append("stamp without the hash of the result")
    elif st["result"] != canon_hash(d):
        out.append("result changed after its stamp")
    ref = read_ref(dataset, lam, track)
    if ref is None or d.get("fref") != ref["fref"]:
        out.append("reference")
    return out


def done(dataset, lam, method, track="scaled", b=128):
    """True if the cell counts: see `problems` and the module docstring."""
    return not problems(dataset, lam, method, track, b)


def missing(stage, methods, track="scaled", b=128):
    rows = []
    for dataset, lam in STAGES[stage]:
        todo = [m for m, _, dense in methods if not (dense and dataset in SPARSE) and not done(dataset, lam, m, track, b)]
        rows.append((dataset, lam, todo))
    return rows


ROLES = ("published", "study-baseline", "candidate", "arm")


def parse_roles(text):
    roles = set(text.split(",")) if text else None
    if roles and roles - set(ROLES):
        sys.exit(f"drive.py: unknown role(s) {sorted(roles - set(ROLES))}; the roles are {', '.join(ROLES)}")
    return roles


def refuse_redirect(what):
    if os.environ.get("ADAM_BENCH_OUT"):
        sys.exit(f"drive.py {what}: ADAM_BENCH_OUT is set, so run.py would write the results outside the benchmark "
                 f"tree while this driver stamps and reads the tree itself: unset it")


def cmd_plan(a):
    roles = parse_roles(a.roles)
    methods = all_methods(roles)
    if a.methods:
        keep = set(a.methods.split(","))
        methods = [m for m in methods if m[0] in keep]
    print(f"stage {a.stage}: {len(methods)} methods ({', '.join(sorted({r for _, r, _ in methods}))})")
    total = 0
    for dataset, lam, todo in missing(a.stage, methods, a.track, a.b):
        ref = "ref ok" if read_ref(dataset, lam, a.track) else "NO REF"
        total += len(todo)
        print(f"  {dataset:12s} {lam:5s} {ref:7s} missing {len(todo):2d}: {','.join(todo)}")
    print(f"missing cells: {total}")


def cmd_refs(a):
    refuse_redirect("refs")
    jobs = [(d, lam) for d, lam in STAGES[a.stage] if not ref_file(d, lam, a.track).exists()]
    print(f"{len(jobs)} reference values to compute, {a.workers} at a time", flush=True)

    def one(job):
        d, lam = job
        t0 = time.time()
        r = subprocess.run([sys.executable, str(BENCH / "run.py"), "ref", "--dataset", d, "--lam", lam, "--track",
                            a.track, "--max-seconds", str(a.max_seconds)], cwd=str(ROOT), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        tail = " | ".join(r.stdout.strip().splitlines()[-2:])
        print(f"ref {d} {lam}: exit {r.returncode}, {time.time() - t0:.0f} s; {tail}", flush=True)
        return r.returncode

    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(one, jobs))
    print(f"done: {sum(c == 0 for c in codes)} of {len(jobs)} succeeded", flush=True)


def cmd_work(a):
    refuse_redirect("work")
    t_end = time.time() + 60 * a.minutes
    methods = a.methods.split(",")
    longest, failed = 0.0, []
    for m in methods:
        try:
            if done(a.dataset, a.lam, m, a.track, a.b):
                print(f"work {a.dataset} {a.lam} {m}: already done", flush=True)
                continue
            left = t_end - time.time()
            if left < max(240.0, 1.5 * longest):
                print(f"work {a.dataset} {a.lam} {m}: NOT STARTED, {left:.0f} s left (longest so far {longest:.0f} s)",
                      flush=True)
                continue
            t0 = time.time()
            before = code_hashes(m)
            cmd = [sys.executable, str(BENCH / "run.py"), "tune", "--dataset", a.dataset, "--method", m, "--lam",
                   a.lam, "--track", a.track, "--b", str(a.b)]
            try:
                r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   timeout=max(60.0, left - 60.0))
                code, tail = r.returncode, " | ".join(r.stdout.strip().splitlines()[-3:])
            except subprocess.TimeoutExpired:
                code, tail = "timeout", ""
            dt = time.time() - t0
            longest = max(longest, dt)
            if code == 0 and code_hashes(m) == before:
                stamp(a.dataset, a.lam, m, before, a.track, a.b)
            elif code == 0:
                print(f"work {a.dataset} {a.lam} {m}: a code file changed during the run, the cell is NOT stamped: it "
                      f"does not count and will be run again by a later job", flush=True)
            if code != 0:
                failed.append(m)
            print(f"work {a.dataset} {a.lam} {m}: exit {code}, {dt:.0f} s; {tail}", flush=True)
        except Exception as e:                      # one method must not stop the others of the job
            failed.append(m)
            print(f"work {a.dataset} {a.lam} {m}: ERROR in the driver, {type(e).__name__}: {e}", flush=True)
    if failed:
        sys.exit(f"work {a.dataset} {a.lam}: {len(failed)} method(s) failed or timed out: {','.join(failed)}")


def cmd_stale(a):
    """Lists, for a stage, the cells that have a result file and do not count as done, with the reasons, then the
    cells that count but were produced by another version of core.py or run.py (decision by hand), then the result
    files whose method file no longer exists."""
    methods = all_methods(None)
    names = {m for m, _, _ in methods}
    n_ok = n_bad = 0
    for dataset, lam in STAGES[a.stage]:
        for m, _, dense in methods:
            if not result_file(dataset, lam, m, a.track, a.b).exists():
                continue
            why = problems(dataset, lam, m, a.track, a.b)
            rec = read_stamp(dataset, lam, m, a.track, a.b)
            if not why and rec is not None:
                why = [k for k in differences(rec, code_hashes(m)) if not k.startswith(KEYS)]
            if why:
                n_bad += 1
                print(f"  {dataset:12s} {lam:5s} {m:20s} differs: {', '.join(why)}"
                      + ("" if rec is None else f" (run {rec.get('when')})"))
            else:
                n_ok += 1
        folder = RES / a.track / lam / dataset
        for f in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            m = f.stem.split("__b")[0]
            if not f.name.startswith("_") and m not in names:
                n_bad += 1
                print(f"  {dataset:12s} {lam:5s} {f.stem:20s} differs: no method file of this name")
    print(f"stage {a.stage}: {n_ok} cells produced by the present code, {n_bad} listed above")


def cmd_freeze(a):
    """Prints the list of the methods with their roles and the SHA-256 of every file a result depends on (for the
    amendments of the protocol)."""
    print("| method | role | dense only | tuned (centre) | SHA-256 of the file (first 16 hex) |")
    print("|---|---|---|---|---|")
    for f in sorted((BENCH / "methods").glob("*.py")):
        if f.name.startswith("_"):
            continue
        sp = spec_of(f.stem)
        hyp = []
        for k, h in sp.get("hypers", {}).items():
            c = h["center"]
            hyp.append(f"{k} ({'rule' if callable(c) else format(c, 'g')})")
        print(f"| `{f.stem}` | {sp.get('role', 'published')} | {'yes' if sp.get('needs_dense') else 'no'} | "
              f"{', '.join(hyp) or 'none'} | `{sha(f)[:16]}` |")
    print()
    for f in sorted((BENCH / "methods").glob("_*.py")) + [BENCH / "core.py", BENCH / "run.py", BENCH / "drive.py",
                                                           BENCH / "headline.py"]:
        print(f"- `{f.relative_to(ROOT)}`: `{sha(f)}`")
    tools = ROOT / "adam" / "tools"
    for f in [BENCH / "sklearn_ref.py", BENCH / "bundle.py", BENCH / "timing_jobs.py", tools / "cluster.py",
              tools / "compute_window.py", tools / "calc.sh", tools / "hostlabel.py", tools / "dev_copy.sh",
              tools / "dev_score.py"]:
        if f.exists():
            print(f"- `{f.relative_to(ROOT)}`: `{sha(f)}`")
    refs = []
    for f in sorted((RES / "ref").glob("*.json")):
        try:
            refs.append(f"{f.name}: {json.loads(f.read_text())['fref']!r}")
        except (OSError, ValueError, KeyError):
            refs.append(f"{f.name}: unreadable")
    print(f"- reference values, {len(refs)} files of `adam/results/bench/ref/` (SHA-256 of the sorted lines "
          f"\"file: fref\"): `{hashlib.sha256(chr(10).join(refs).encode()).hexdigest()}`")
    print("- the data files are not pinned by this command (they are downloaded copies outside the repository; a "
          "change of the data would show only if the reference value were computed again, and `refs` computes the "
          "missing ones only)")
    print()
    print("Method files loaded by another method file (a cell is stale when one of them changes): "
          + "; ".join(f"`{f.stem}` <- {', '.join(deps_of(f.stem))}" for f in sorted((BENCH / "methods").glob("*.py"))
                      if not f.name.startswith("_") and deps_of(f.stem)))


def cmd_migrate(a):
    """One-time conversion of the stamps written in the first format (<dataset>/_drive.json, one file per dataset)
    into one file per cell; the old file is removed once converted. Run only when no job of the old format is left."""
    n = 0
    for f in sorted(RES.glob("*/*/*/_drive.json")):
        track, lam, dataset = f.parts[-4], f.parts[-3], f.parts[-2]
        for key, rec in json.loads(f.read_text()).items():
            method, b = (key.split("__b")[0], int(key.split("__b")[1])) if "__b" in key else (key, 128)
            g = stamp_file(dataset, lam, method, track, b)
            if not g.exists():
                g.parent.mkdir(parents=True, exist_ok=True)
                g.write_text(json.dumps(rec, indent=1, sort_keys=True))
                n += 1
        f.unlink()
    print(f"{n} stamps converted")


def cmd_backfill(a):
    """Adds the keys "dep:<name>" to the stamps written before the driver recorded them. A key is added only if the
    file it names was last modified before the cell began (modification time of the result file minus the wall time
    it records, with a margin of two minutes); otherwise the stamp is left as it is and the cell is rerun."""
    n_add = n_ok = n_refused = n_res = 0
    for f in sorted((RES / "_stamps").glob("*/*/*/*.json")):
        track, lam, dataset = f.parts[-4], f.parts[-3], f.parts[-2]
        method, b = (f.stem.split("__b")[0], int(f.stem.split("__b")[1])) if "__b" in f.stem else (f.stem, 128)
        if not (BENCH / "methods" / (method + ".py")).exists():
            continue
        rec = json.loads(f.read_text())
        res = result_file(dataset, lam, method, track, b)
        if "result" not in rec:                     # (b) hash of the result, for the stamps of earlier versions
            try:
                end = time.mktime(time.strptime(rec["when"], "%Y-%m-%d %H:%M")) + 60.0
                if res.stat().st_mtime > end + 5.0:
                    raise ValueError("result written after its stamp")
                rec["result"] = canon_hash(json.loads(res.read_text()))
                rec["backfilled_result"] = (time.strftime("%Y-%m-%d %H:%M") + ": hash of the result added; the "
                                            "result file was last modified before the end of the stamp's minute")
                tmp = f.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
                os.replace(tmp, f)
                n_res += 1
            except (OSError, ValueError, KeyError) as e:
                print(f"  NOT repaired: {dataset} {lam} {method}: no hash of the result added ({e})")
        now = code_hashes(method)
        lacking = [k for k in now if k.startswith(("dep:", "engine:")) and k not in rec]
        if not lacking:
            n_ok += 1
            continue
        try:
            began = res.stat().st_mtime - float(json.loads(res.read_text()).get("wall_seconds", 0.0))
        except (OSError, ValueError):
            began = None
        late = [k for k in lacking
                if began is None or (BENCH / "methods" / (k.split(":")[1] + ".py")).stat().st_mtime > began - 120.0]
        if late:
            n_refused += 1
            print(f"  NOT repaired: {dataset} {lam} {method}: {', '.join(late)} modified after the cell began")
            continue
        for k in lacking:
            rec[k] = now[k]
        rec["backfilled"] = (time.strftime("%Y-%m-%d %H:%M") + ": " + ", ".join(lacking)
                             + " added; the files were last modified before this cell began")
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
        os.replace(tmp, f)
        n_add += 1
    print(f"{n_add} stamps completed with dependencies, {n_ok} needed none, {n_refused} not repaired; "
          f"{n_res} stamps completed with the hash of their result")


HEAVY = {"mnist": 4, "news20": 2, "realsim": 3, "rcv1": 4, "covtype": 4, "covtype_bin": 4, "usps": 8, "webspam": 4,
         "smallnorb": 4, "gisette": 4, "px_highd": 2}                                                                 # methods per job
CLAIMS = RES / "_claims"                # one file per submitted job: the methods it was given


def claimed(dataset, lam, b, queued, track="scaled"):
    """Methods of this cell family already given to a job that is still queued or running. A claim written before
    23 Dec 2026 has no track: it is a claim of the scaled track."""
    out = set()
    for f in CLAIMS.glob("*.json"):
        try:
            c = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if ((c["dataset"], c["lam"], c["b"], c.get("track", "scaled")) == (dataset, lam, b, track)
                and ("adam-" + c["name"]) in queued):
            out.update(c["methods"])
    return out


def live_jobs():
    """Names of this account's queued or running jobs; stops if the scheduler cannot be asked (an empty answer
    would free every claim and let two jobs work on the same cell)."""
    r = subprocess.run(["squeue", "-h", "-u", str(os.getuid()), "-o", "%j"], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"drive.py submit: squeue failed ({r.stderr.strip()[:200]}): nothing is submitted")
    return {l.strip() for l in r.stdout.splitlines() if l.strip()}


def cmd_submit(a):
    """One bounded batch of jobs. A dataset of HEAVY is split into several jobs that run at the same time on
    different methods; the others get one job with every missing method."""
    refuse_redirect("submit")
    sys.path.insert(0, str(ROOT / "adam" / "tools"))
    import cluster
    roles = parse_roles(a.roles)
    methods = all_methods(roles)
    if a.methods:
        keep = set(a.methods.split(","))
        methods = [m for m in methods if m[0] in keep]
    only = set(a.only.split(",")) if a.only else None
    skip = set(a.skip.split(",")) if a.skip else set()
    queued = live_jobs()
    CLAIMS.mkdir(parents=True, exist_ok=True)
    granted = min(120, int(a.minutes) + 8, cluster.minutes_left() - 10)     # what cluster.py will grant
    if granted < 20:
        print("less than 30 minutes of the allowed time are left, or --minutes is below 12: nothing is submitted")
        return
    work_minutes = granted - 8
    sent = 0
    for dataset, lam, todo in missing(a.stage, methods, a.track, a.b):
        if not todo or (only and dataset not in only) or dataset in skip:
            continue
        if read_ref(dataset, lam, a.track) is None:
            print(f"{dataset} {lam}: no readable reference value, skipped")
            continue
        busy = claimed(dataset, lam, a.b, queued, a.track)
        todo = [m for m in todo if m not in busy]
        if busy:
            print(f"{dataset} {lam}: {len(busy)} methods already in queued or running jobs")
        size = HEAVY.get(dataset, a.chunk)
        while todo and sent < a.max_jobs:
            chunk, todo = todo[:size], todo[size:]
            k = 0
            base = (f"bench-{a.stage}-{dataset}-{lam}" + ("" if a.track == "scaled" else f"-{a.track}")
                    + ("" if a.b == 128 else f"-b{a.b}"))
            while (CLAIMS / f"{base}-{k}.json").exists():       # never reuse a name: the log of a job is kept
                k += 1
            name = f"{base}-{k}"
            mem = a.mem_gb or (16 if dataset in HEAVY else 8)      # the data are shared by the workers of a pool
            alln = cluster.nodes()
            ok = [n for n in alln if n["ok"]]
            c = a.cores or (min(28, max(n["cpus"] for n in ok)) if ok else 16)
            if not ok and not cluster.shared_fit(alln, c, 1000 * mem):
                print(f"no idle node with room for {c} cores now: nothing more is submitted")
                print(f"submitted {sent} job(s)")
                return
            cmd = [sys.executable, str(ROOT / "adam" / "tools" / "cluster.py"), "submit", "-c", str(c), "-t",
                   str(granted), "-n", name, "--mem-gb", str(mem), "--max-wait", "1", "--", "python3",
                   "adam/bench/drive.py",
                   "work", "--dataset", dataset, "--lam", lam, "--track", a.track, "--b", str(a.b), "--methods",
                   ",".join(chunk), "--minutes", str(work_minutes)]
            r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            out = r.stdout.strip().splitlines()
            print(f"{dataset} {lam}: {len(chunk)} methods ({','.join(chunk)}), {c} cores -> job "
                  f"{out[-1] if out else '?'} ({name})")
            if r.returncode == 0:
                (CLAIMS / f"{name}.json").write_text(json.dumps(
                    {"name": name, "dataset": dataset, "lam": lam, "b": a.b, "track": a.track, "methods": chunk,
                     "when": time.strftime("%Y-%m-%d %H:%M")}))
                queued.add("adam-" + name)
                sent += 1
            else:
                todo = []
        if sent >= a.max_jobs:
            break
    print(f"submitted {sent} job(s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--stage", required=True, choices=sorted(STAGES)); p.add_argument("--roles", default="")
    p.add_argument("--methods", default=""); p.add_argument("--track", default="scaled")
    p.add_argument("--b", type=int, default=128)
    p = sub.add_parser("refs")
    p.add_argument("--stage", required=True, choices=sorted(STAGES)); p.add_argument("--track", default="scaled")
    p.add_argument("--workers", type=int, default=8); p.add_argument("--max-seconds", type=float, default=1500.0)
    p = sub.add_parser("work")
    p.add_argument("--dataset", required=True); p.add_argument("--lam", default="main")
    p.add_argument("--track", default="scaled"); p.add_argument("--b", type=int, default=128)
    p.add_argument("--methods", required=True); p.add_argument("--minutes", type=float, default=100.0)
    p = sub.add_parser("stale")
    p.add_argument("--stage", required=True, choices=sorted(STAGES)); p.add_argument("--track", default="scaled")
    p.add_argument("--b", type=int, default=128)
    sub.add_parser("migrate")
    sub.add_parser("backfill")
    sub.add_parser("freeze")
    p = sub.add_parser("submit")
    p.add_argument("--stage", required=True, choices=sorted(STAGES)); p.add_argument("--roles", default="")
    p.add_argument("--methods", default=""); p.add_argument("--track", default="scaled")
    p.add_argument("--b", type=int, default=128); p.add_argument("--max-jobs", type=int, default=4)
    p.add_argument("--minutes", type=float, default=100.0); p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--only", default=""); p.add_argument("--skip", default="")
    p.add_argument("--cores", type=int, default=0, help="cores per job (default: the largest usable class, at most 28)")
    p.add_argument("--mem-gb", type=int, default=0, help="memory per job (default: 16 GB for the heavy datasets, else 8)")
    a = ap.parse_args()
    {"plan": cmd_plan, "refs": cmd_refs, "work": cmd_work, "submit": cmd_submit, "stale": cmd_stale,
     "migrate": cmd_migrate, "backfill": cmd_backfill, "freeze": cmd_freeze}[a.what](a)


if __name__ == "__main__":
    main()
