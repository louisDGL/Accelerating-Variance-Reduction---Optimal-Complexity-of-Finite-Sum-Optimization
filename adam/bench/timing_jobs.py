#!/usr/bin/env python3
"""Submits the timing jobs of the benchmark (protocol, Section 4 and Amendment 2, A2.9: one job per dataset and lam,
one process, one BLAS thread, every stored method timed in the same job on the same node) and records the state of
the node each job was given, so that the tables can say whether a timing was made on an unloaded node.

  python3 adam/bench/timing_jobs.py submit --lam main --datasets mushrooms,phishing [--minutes 115]
        one bounded batch: one job per dataset through adam/tools/cluster.py; it does not wait and does not loop
  python3 adam/bench/timing_jobs.py note
        for the jobs submitted by this tool that have started: records the node label (a pseudonym), its number of
        cores and the load that Slurm reported for it just before the submission
  python3 adam/bench/timing_jobs.py show

Record: adam/results/bench/_timing_nodes.json (no machine name in it: labels of adam/tools/hostlabel.py)."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adam" / "tools"))
import cluster    # noqa: E402
import hostlabel  # noqa: E402
REC = ROOT / "adam" / "results" / "bench" / "_timing_nodes.json"
PENDING = ROOT / "adam" / "results" / "logs" / "_timing_pending.json"      # holds machine names: never versioned


def load(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def cmd_submit(a):
    pend = load(PENDING)
    for d in a.datasets.split(","):
        snap = {n["name"]: (n["cpus"], n["load"], n["state"]) for n in cluster.nodes()}
        name = f"bench-time-{a.tag}-{d}" + ("" if a.b == 128 else f"-b{a.b}")
        cmd = [sys.executable, str(ROOT / "adam" / "tools" / "cluster.py"), "submit", "-c", "2", "-t", str(a.minutes),
               "-n", name, "--mem-gb", str(a.mem_gb), "--max-wait", "1", "--", "python3", "adam/bench/run.py", "time",
               "--dataset", d, "--lam", a.lam, "--track", a.track, "--b", str(a.b)]
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        job = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "?"
        fallback = "no unloaded node" in r.stderr
        print(f"{d} {a.lam}: job {job} ({name})" + ("  [placed on a node that other processes load]" if fallback else ""))
        if r.returncode == 0 and job.isdigit():
            pend[job] = {"dataset": d, "lam": a.lam, "track": a.track, "b": a.b, "name": name, "snapshot": snap,
                         "fallback": fallback, "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}
    PENDING.parent.mkdir(parents=True, exist_ok=True)
    PENDING.write_text(json.dumps(pend))


def cmd_note(a):
    pend, rec = load(PENDING), load(REC)
    where = {j[0]: j[6] for j in cluster.my_jobs() if j[6]}
    for job, p in list(pend.items()):
        node = where.get(job) or p.get("node")
        if not node:
            continue
        p["node"] = node
        cpus, ld, state = p["snapshot"].get(node, (None, None, None))
        key = f"{p['track']}/{p['lam']}/{p['dataset']}" + ("" if p["b"] == 128 else f"/b{p['b']}")
        rec[key] = {"job_name": p["name"], "node": hostlabel.pseudonym(node), "cores_of_the_node": cpus,
                    "load_reported_before_submission": ld, "state_before_submission": state,
                    "placed_by_the_fallback_rule": p["fallback"], "submitted": p["submitted"],
                    "unloaded": (ld is not None and ld <= cluster.MAX_LOAD and not p["fallback"])}
    PENDING.write_text(json.dumps(pend))
    REC.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"{len(rec)} timing jobs recorded in {REC.relative_to(ROOT)}")


def cmd_show(a):
    for k, v in sorted(load(REC).items()):
        state = {True: "unloaded", False: "LOADED", None: "not recorded at submission"}[v["unloaded"]]
        extra = (f", load one minute after the start {v['load_one_minute_after_the_start']}"
                 if "load_one_minute_after_the_start" in v else "")
        print(f"{k:28s} {v['node']} {v['cores_of_the_node']} cores, load before {v['load_reported_before_submission']}"
              f"{extra}: {state}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("submit")
    p.add_argument("--datasets", required=True); p.add_argument("--lam", default="main")
    p.add_argument("--track", default="scaled"); p.add_argument("--b", type=int, default=128)
    p.add_argument("--minutes", type=int, default=115); p.add_argument("--mem-gb", type=int, default=8)
    p.add_argument("--tag", default="A")
    sub.add_parser("note"); sub.add_parser("show")
    a = ap.parse_args()
    {"submit": cmd_submit, "note": cmd_note, "show": cmd_show}[a.what](a)


if __name__ == "__main__":
    main()
