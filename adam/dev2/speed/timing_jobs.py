#!/usr/bin/env python3
"""Timing jobs of the benchmark (protocol, Section 4 and Amendment 2, A2.9; Amendment 7, A7.1): one job per dataset and
lam, on a whole machine that runs nothing else (adam/tools/cluster.py submit --alone), one process at a time, one BLAS
thread, three repetitions of seed 10, all the methods of a dataset on the same machine.

  python3 adam/bench/timing_jobs.py submit --lam main --datasets mushrooms,phishing [--methods m1,m2] [--b 128]
        [--minutes 115] [--chunk 6]
        one bounded batch: at most one job per dataset; it does not wait and does not loop. A dataset for which no
        machine of the pool is free of any load is reported and NOT submitted: call again later for these datasets.
        --methods: the stored cells to time (default: all the cells of the dataset that `run.py time` finds).
  python3 adam/bench/timing_jobs.py work --dataset D ...      what the job runs (never on the session machine): it reads
        the load of the machine before and after, calls `run.py time` on the methods, `--chunk` at a time (run.py
        writes its file only at the end of a call, so a job cut by its time limit loses one chunk, not everything),
        starts no new chunk when less than a fifth of the time limit is left, and writes the record below itself.
  python3 adam/bench/timing_jobs.py show                      the record, one line per job; LOADED marks what must be redone

Record: adam/results/bench/_timing_nodes.json: per cell group, a list of jobs with the pseudonym of the machine
(adam/tools/hostlabel.py), its processor, its cores, the load one minute average before and after, the largest number of
processes of other origin seen running, and the methods timed. No machine name is written. `run.py time --method` keeps
the entries of the methods timed earlier, possibly on another machine: ratios may only be formed between methods that
stand in the same job of the record (`show` warns when a cell group has several jobs)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adam" / "tools"))
sys.path.insert(0, str(ROOT / "adam" / "bench"))
import hostlabel  # noqa: E402

REC = ROOT / "adam" / "results" / "bench" / "_timing_nodes.json"
MAX_LOAD = 0.6                       # above this one-minute load before the start the machine counts as loaded


def load(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def running():
    """Processes in state R on this machine, this one excluded (all users)."""
    k = 0
    for q in Path("/proc").iterdir():
        if q.name.isdigit() and int(q.name) != os.getpid():
            try:
                k += (q / "stat").read_text().rsplit(")", 1)[1].split()[0] == "R"
            except (OSError, IndexError):
                pass
    return k


def cmd_submit(a):
    for d in a.datasets.split(","):
        name = f"bench-time-{a.tag}-{d}-{a.lam}" + ("" if a.b == 128 else f"-b{a.b}")
        cmd = [sys.executable, str(ROOT / "adam" / "tools" / "cluster.py"), "submit", "--alone", "-c", "2", "-t",
               str(a.minutes), "-n", name, "--mem-gb", str(a.mem_gb), "--max-wait", "1", "--", "python3",
               "adam/bench/timing_jobs.py", "work", "--dataset", d, "--lam", a.lam, "--track", a.track, "--b", str(a.b),
               "--minutes", str(a.minutes), "--chunk", str(a.chunk)] + (["--methods", a.methods] if a.methods else [])
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        job = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if r.returncode == 0 and job.isdigit():
            print(f"{d} {a.lam}: job {job} ({name})")
        else:
            print(f"{d} {a.lam}: NOT submitted: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'no reason given'}")


def cells(track, lam, dataset, b):
    out = []
    for f in sorted((ROOT / "adam" / "results" / "bench" / track / lam / dataset).glob("*.json")):
        nm, suffix = f.stem, f"__b{b}"
        if f.name.startswith("_") or (b == 128 and "__b" in nm) or (b != 128 and not nm.endswith(suffix)):
            continue
        out.append(nm if b == 128 else nm[: -len(suffix)])
    return out


def record(key, entry):
    lock = REC.with_suffix(".lock")
    REC.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(200):
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(0.1)
    try:
        rec = load(REC)
        rec.setdefault(key, []).append(entry)
        tmp = REC.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, REC)
    finally:
        try:
            lock.rmdir()
        except OSError:
            pass


def cmd_work(a):
    if not os.environ.get("SLURM_JOB_ID"):
        sys.exit("timing_jobs.py work: only inside a job (use submit)")
    t0 = time.time()
    names = a.methods.split(",") if a.methods else cells(a.track, a.lam, a.dataset, a.b)
    before, proc_before = os.getloadavg()[0], running()
    done, slowest, others = [], 0.0, proc_before
    for i in range(0, len(names), a.chunk):
        left = 60.0 * a.minutes - (time.time() - t0)
        if done and left < max(12.0 * a.minutes, 1.5 * slowest):
            print(f"time left {left / 60:.0f} min: {len(names) - i} methods not timed: {','.join(names[i:])}", flush=True)
            break
        t1, part = time.time(), names[i:i + a.chunk]
        r = subprocess.run([sys.executable, "adam/bench/run.py", "time", "--dataset", a.dataset, "--lam", a.lam, "--track",
                            a.track, "--b", str(a.b), "--method", ",".join(part)], cwd=str(ROOT))
        slowest = max(slowest, time.time() - t1)
        others = max(others, running())
        if r.returncode == 0:
            done += part
        else:
            print(f"run.py time failed (code {r.returncode}) on {','.join(part)}", flush=True)
    key = f"{a.track}/{a.lam}/{a.dataset}" + ("" if a.b == 128 else f"/b{a.b}")
    after = os.getloadavg()[0]
    entry = {"node": hostlabel.label(), "processor": hostlabel.cpu(), "cores_of_the_node": os.cpu_count(),
             "load_before": round(before, 2), "load_after": round(after, 2), "running_processes_seen": others,
             "methods": done, "date": time.strftime("%Y-%m-%d %H:%M"), "minutes": round((time.time() - t0) / 60, 1),
             "unloaded": before <= MAX_LOAD and after <= 1.0 + MAX_LOAD}
    record(key, entry)
    print("record: " + json.dumps({k: v for k, v in entry.items() if k != "methods"}))


def cmd_show(a):
    for k, jobs in sorted(load(REC).items()):
        for v in (jobs if isinstance(jobs, list) else []):
            print(f"{k:28s} {v['node']} {v['cores_of_the_node']} cores, load {v['load_before']} -> {v['load_after']}, "
                  f"{len(v['methods'])} methods, {v['date']}: {'unloaded' if v['unloaded'] else 'LOADED'}")
        if isinstance(jobs, list) and len(jobs) > 1:
            print(f"{k:28s} WARNING: {len(jobs)} jobs; compare only methods of one job")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for w in ("submit", "work"):
        p = sub.add_parser(w)
        p.add_argument("--datasets" if w == "submit" else "--dataset", required=True)
        p.add_argument("--methods", default=""); p.add_argument("--lam", default="main")
        p.add_argument("--track", default="scaled"); p.add_argument("--b", type=int, default=128)
        p.add_argument("--minutes", type=int, default=115); p.add_argument("--chunk", type=int, default=6)
        if w == "submit":
            p.add_argument("--mem-gb", type=int, default=8); p.add_argument("--tag", default="A")
    sub.add_parser("show")
    a = ap.parse_args()
    {"submit": cmd_submit, "work": cmd_work, "show": cmd_show}[a.what](a)


if __name__ == "__main__":
    main()
