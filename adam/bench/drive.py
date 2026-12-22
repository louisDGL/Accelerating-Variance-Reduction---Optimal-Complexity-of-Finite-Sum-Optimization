#!/usr/bin/env python3
"""Driver of the benchmark runs (orchestrator's tool): which cells of a stage are done, and the two kinds of work
that a cluster job does. It submits nothing by itself: jobs are submitted by hand or by an agent with
adam/tools/cluster.py, one bounded batch at a time.

Stages (Amendment 1, A1.11, of paper/adam/process/BENCH_PROTOCOL.md), all on the scaled track at b = 128:
  A: lam = 1/n ("main"), the 13 held-out datasets and mnist (development control)
  B: the same datasets at lam = 1e-2/n ("ill")
  C: the seven datasets seen during the design, both values of lam

Commands (from the repository root):
  python3 adam/bench/drive.py plan  --stage A [--roles published,study-baseline] [--methods a,b]
        prints, per dataset, the methods whose result file is missing or older than Amendment 1 (five seeds)
  python3 adam/bench/drive.py refs  --stage A [--workers 16]
        inside a cluster job: computes the missing reference values of the stage, `workers` at a time
  python3 adam/bench/drive.py work  --dataset D --lam main [--track scaled] [--b 128] --methods a,b,c [--minutes 100]
        inside a cluster job: runs `run.py tune` for each method in turn (each tune uses every core of the job),
        skips the cells already done, and stops starting new ones when the time left is short
  python3 adam/bench/drive.py stale --stage A
        lists the cells whose result was produced by another version of the code than the present one (SHA-256 of the
        method file, of its engine, of core.py and of run.py, recorded per cell under adam/results/bench/_stamps/)
  python3 adam/bench/drive.py submit --stage A [--roles ..] [--methods ..] [--max-jobs 4] [--minutes 100] [--chunk 8]
        submits ONE bounded batch of `work` jobs through adam/tools/cluster.py (one job per dataset and chunk of
        methods, small datasets first, never two jobs for the same dataset and lam) and prints their ids; it does not
        wait and does not loop
"""
import argparse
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
STAGES = {
    "A": [(d, "main") for d in HELD_OUT + ["mnist"]],
    "B": [(d, "ill") for d in HELD_OUT],
    "C": [(d, lam) for lam in ("main", "ill") for d in SEEN],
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


def code_hashes(method):
    """SHA-256 of the files a cell depends on: its method file, the engine a method file imports (a file of
    methods/ whose name starts with an underscore) and the two files of the harness."""
    src = (BENCH / "methods" / (method + ".py")).read_text()
    out = {"method": sha(BENCH / "methods" / (method + ".py")), "core": sha(BENCH / "core.py"),
           "run": sha(BENCH / "run.py")}
    for f in sorted((BENCH / "methods").glob("_*.py")):
        if f.stem in src:
            out["engine:" + f.stem] = sha(f)
    return out


def stamp_file(dataset, lam, method, track="scaled", b=128):
    name = method + ("" if b == 128 else f"__b{b}") + ".json"
    return RES / "_stamps" / track / lam / dataset / name


def read_stamp(dataset, lam, method, track="scaled", b=128):
    try:
        return json.loads(stamp_file(dataset, lam, method, track, b).read_text())
    except (OSError, ValueError):
        return None


def stamp(dataset, lam, method, hashes, track="scaled", b=128):
    """Records the hashes of the code that produced a cell, one small file per cell (several jobs may work on the
    same dataset at once, on different methods)."""
    f = stamp_file(dataset, lam, method, track, b)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(dict(hashes, when=time.strftime("%Y-%m-%d %H:%M")), indent=1, sort_keys=True))
    os.replace(tmp, f)


def done(dataset, lam, method, track="scaled", b=128):
    """True if the cell has a result produced under Amendment 1 (ten reporting seeds) by the present version of its
    method file and of its engine. A change of core.py or run.py does not make a cell stale by itself (these files
    also change for reasons that leave a method untouched): `stale` lists such cells for a decision by hand."""
    f = result_file(dataset, lam, method, track, b)
    if not f.exists():
        return False
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        return False
    if len(d.get("reporting_seeds", [])) != REPORT_SEEDS:
        return False
    st = read_stamp(dataset, lam, method, track, b)
    if st is None:
        return True                      # cells written before the stamps existed: checked by hand (see `stale`)
    now = code_hashes(method)
    return all(st.get(k) == v for k, v in now.items() if k == "method" or k.startswith("engine:"))


def ref_file(dataset, lam, track="scaled"):
    if dataset == "mnist":
        return RES / "ref" / "mnist.json"
    return RES / "ref" / f"{dataset}__{track}__{lam}.json"


def missing(stage, methods, track="scaled", b=128):
    rows = []
    for dataset, lam in STAGES[stage]:
        todo = [m for m, _, dense in methods if not (dense and dataset in SPARSE) and not done(dataset, lam, m, track, b)]
        rows.append((dataset, lam, todo))
    return rows


def cmd_plan(a):
    roles = set(a.roles.split(",")) if a.roles else None
    methods = all_methods(roles)
    if a.methods:
        keep = set(a.methods.split(","))
        methods = [m for m in methods if m[0] in keep]
    print(f"stage {a.stage}: {len(methods)} methods ({', '.join(sorted({r for _, r, _ in methods}))})")
    total = 0
    for dataset, lam, todo in missing(a.stage, methods, a.track, a.b):
        ref = "ref ok" if ref_file(dataset, lam, a.track).exists() else "NO REF"
        total += len(todo)
        print(f"  {dataset:12s} {lam:5s} {ref:7s} missing {len(todo):2d}: {','.join(todo)}")
    print(f"missing cells: {total}")


def cmd_refs(a):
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
    t_end = time.time() + 60 * a.minutes
    methods = a.methods.split(",")
    longest = 0.0
    for m in methods:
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
        cmd = [sys.executable, str(BENCH / "run.py"), "tune", "--dataset", a.dataset, "--method", m, "--lam", a.lam,
               "--track", a.track, "--b", str(a.b)]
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
            print(f"work {a.dataset} {a.lam} {m}: a code file changed during the run, the cell is NOT stamped "
                  f"(it will be listed by `stale`)", flush=True)
        print(f"work {a.dataset} {a.lam} {m}: exit {code}, {dt:.0f} s; {tail}", flush=True)


def cmd_stale(a):
    """Lists, for a stage, the cells whose result exists but whose stamp is absent or differs from the present code,
    file by file."""
    methods = all_methods(None)
    n_ok = n_bad = 0
    for dataset, lam in STAGES[a.stage]:
        for m, _, dense in methods:
            if not result_file(dataset, lam, m, a.track, a.b).exists():
                continue
            now = code_hashes(m)
            rec = read_stamp(dataset, lam, m, a.track, a.b)
            diff = ["no stamp"] if rec is None else [k for k, v in now.items() if rec.get(k) != v]
            if diff:
                n_bad += 1
                print(f"  {dataset:12s} {lam:5s} {m:20s} differs: {', '.join(diff)}"
                      + ("" if rec is None else f" (run {rec.get('when')})"))
            else:
                n_ok += 1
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


HEAVY = {"mnist": 4, "news20": 2, "realsim": 3, "rcv1": 4, "covtype": 4, "covtype_bin": 4, "usps": 8}   # methods per job
CLAIMS = RES / "_claims"                # one file per submitted job: the methods it was given


def claimed(dataset, lam, b, queued):
    """Methods of this dataset already given to a job that is still queued or running."""
    out = set()
    for f in CLAIMS.glob("*.json"):
        try:
            c = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if (c["dataset"], c["lam"], c["b"]) == (dataset, lam, b) and ("adam-" + c["name"]) in queued:
            out.update(c["methods"])
    return out


def cmd_submit(a):
    """One bounded batch of jobs. A dataset of HEAVY is split into several jobs that run at the same time on
    different methods; the others get one job with every missing method."""
    sys.path.insert(0, str(ROOT / "adam" / "tools"))
    import cluster
    roles = set(a.roles.split(",")) if a.roles else None
    methods = all_methods(roles)
    if a.methods:
        keep = set(a.methods.split(","))
        methods = [m for m in methods if m[0] in keep]
    only = set(a.only.split(",")) if a.only else None
    skip = set(a.skip.split(",")) if a.skip else set()
    queued = {j[1] for j in cluster.my_jobs()}
    CLAIMS.mkdir(parents=True, exist_ok=True)
    sent = 0
    for dataset, lam, todo in missing(a.stage, methods, a.track, a.b):
        if not todo or (only and dataset not in only) or dataset in skip:
            continue
        if not ref_file(dataset, lam, a.track).exists():
            print(f"{dataset} {lam}: no reference value, skipped")
            continue
        busy = claimed(dataset, lam, a.b, queued)
        todo = [m for m in todo if m not in busy]
        if busy:
            print(f"{dataset} {lam}: {len(busy)} methods already in queued or running jobs")
        size = HEAVY.get(dataset, a.chunk)
        while todo and sent < a.max_jobs:
            chunk, todo = todo[:size], todo[size:]
            k = 0
            base = f"bench-{a.stage}-{dataset}-{lam}" + ("" if a.b == 128 else f"-b{a.b}")
            while (CLAIMS / f"{base}-{k}.json").exists():       # never reuse a name: the log of a job is kept
                k += 1
            name = f"{base}-{k}"
            ok = [n for n in cluster.nodes() if n["ok"]]
            if not ok:
                print("no idle unloaded node now: nothing more is submitted")
                print(f"submitted {sent} job(s)")
                return
            c = a.cores or min(28, max(n["cpus"] for n in ok))
            mem = a.mem_gb or (16 if dataset in HEAVY else 8)      # the data are shared by the workers of a pool
            cmd = [sys.executable, str(ROOT / "adam" / "tools" / "cluster.py"), "submit", "-c", str(c), "-t",
                   str(int(a.minutes) + 8), "-n", name, "--mem-gb", str(mem), "--max-wait", "1", "--", "python3",
                   "adam/bench/drive.py",
                   "work", "--dataset", dataset, "--lam", lam, "--track", a.track, "--b", str(a.b), "--methods",
                   ",".join(chunk), "--minutes", str(a.minutes)]
            r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            out = r.stdout.strip().splitlines()
            print(f"{dataset} {lam}: {len(chunk)} methods ({','.join(chunk)}), {c} cores -> job "
                  f"{out[-1] if out else '?'} ({name})")
            if r.returncode == 0:
                (CLAIMS / f"{name}.json").write_text(json.dumps(
                    {"name": name, "dataset": dataset, "lam": lam, "b": a.b, "methods": chunk,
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
     "migrate": cmd_migrate, "freeze": cmd_freeze}[a.what](a)


if __name__ == "__main__":
    main()
