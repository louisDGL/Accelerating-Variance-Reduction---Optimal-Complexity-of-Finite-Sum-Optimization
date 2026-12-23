#!/usr/bin/env python3
"""Run a command on a lightly loaded node of the Slurm cluster, one node per job, at low priority.

The nodes are shared workstations of unequal size that other people use, with or without Slurm. This helper
  * reads the live state of every node (cores, load, free memory) and keeps the idle, unloaded ones;
  * gives a job the smallest class of node that fits its core request, so that large nodes stay free for large jobs;
  * when no idle node is unloaded (people also run programs on these workstations outside Slurm), falls back on an
    idle node that still has, beyond its present load, the cores of the job plus two and its memory plus 8 GB: the
    job then runs under `nice -n 19` on cores nobody uses (added 22 Dec 2026, 23:40; times measured on such a node
    are not protocol timings);
  * submits jobs only when remote computing is allowed (adam/tools/compute_window.py: nights from 18:00 to 08:00,
    weekends, public holidays and the school's closure days; the cluster limits jobs during teaching hours), with
    a time limit that ends ten minutes before the allowed time ends and a Slurm deadline (read in the time of
    Paris) that removes a job which could no longer end by then, and caps the number of simultaneous jobs of this
    account;
  * always passes a memory request, runs the command under `nice -n 19` with single-threaded BLAS, and never asks for
    more than one node per job.

Usage (from the repository root):
  python3 adam/tools/cluster.py nodes                         # table of usable nodes right now
  python3 adam/tools/cluster.py status                        # jobs of this account
  python3 adam/tools/cluster.py run    -c 16 -t 8  -- python3 adam/checks/x.py --workers 16
        blocking (srun): the output of the command comes back on stdout; use for jobs of at most ~9 minutes
  python3 adam/tools/cluster.py submit -c 24 -t 90 -n NAME -- python3 adam/experiments/y.py --workers 24
        detached (sbatch): prints the job id; log in adam/results/logs/NAME.log (overwritten by a job of the same name)
  python3 adam/tools/cluster.py wait JOBID [JOBID ...]         # block until these jobs have left the queue

Inside a job, size a worker pool with len(os.sched_getaffinity(0)).
Environment: ADAM_CLUSTER_CAP overrides the cap on simultaneous jobs.
"""
import argparse, datetime, math, os, random, re, shlex, socket, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compute_window

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGDIR = os.path.join(ROOT, "adam", "results", "logs")
NIGHT_CAP = 72                        # simultaneous jobs of the account (26 until 23 Dec 2026, 22:40; raised at the
                                      # request of the owner of the study: about 130 idle nodes keep ten spare cores)
EVAL_RESERVE = 28                     # more room for the jobs of the evaluator's copy (names dev-evaluator-...), so
                                      # that the designers' sweeps cannot starve the measurements they wait for
MAX_LOAD = 0.6                        # a node with a higher 1-minute load is considered in use
SHARED_MARGIN = 2                     # cores left free beyond the job's on a node that other processes already load
SHARED_MEM_MB = 8000                  # memory left free beyond the job's request on such a node
ENV = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1"


def sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout


def minutes_left(now=None):
    """Whole minutes before the allowed time ends (compute_window.py); 0 when remote computing is not allowed."""
    return compute_window.minutes_left(now)


def cap(name=None):
    if minutes_left() == 0:
        return 0
    if os.environ.get("ADAM_CLUSTER_CAP"):
        return int(os.environ["ADAM_CLUSTER_CAP"])
    return NIGHT_CAP + (EVAL_RESERVE if (name or "").startswith("dev-evaluator-") else 0)


def my_jobs():
    out = sh(f"squeue -h -u {os.getuid()} -o '%i|%j|%T|%M|%l|%C|%N'")
    return [l.split("|") for l in out.splitlines() if l.strip()]


def pending_targets(names):
    """Nodes on which a pending job of this account may still be placed (the candidates it was given when it was
    submitted). A new job avoids them: several jobs submitted within seconds otherwise all see the same free node
    and queue on it one behind the other (four jobs on 22 Dec 2026, 23:49)."""
    out = set()
    for j in my_jobs():
        if j[2] != "PENDING":
            continue
        m = re.search(r"ExcNodeList=(\S+)", sh(f"scontrol show job {j[0]}"))
        if not m or m.group(1) == "(null)":
            continue
        excl = set(sh(f"scontrol show hostnames {shlex.quote(m.group(1))}").split())
        cand = set(names) - excl
        if len(cand) <= 8:
            out |= cand
    return out


def nodes():
    """All nodes as dicts; `ok` marks the idle, responding, unloaded ones that are not this machine and that neither
    run one of my jobs nor are the target of one of my pending jobs."""
    here = socket.gethostname().split(".")[0]
    lines = [l.split("|") for l in sh("sinfo -h -N -o '%N|%c|%O|%e|%T'").splitlines()]
    mine = {j[6] for j in my_jobs()} | pending_targets([p[0] for p in lines if len(p) == 5])
    res = []
    for p in lines:
        if len(p) != 5:
            continue
        name, state = p[0], p[4]
        try:
            cpus, load, free = int(p[1]), float(p[2]), float(p[3])
        except ValueError:
            cpus, load, free = int(p[1]) if p[1].isdigit() else 0, 99.0, 0.0
        ok = state == "idle" and load <= MAX_LOAD and name != here and name not in mine and free >= 8000
        spare = cpus - math.ceil(load) if (state == "idle" and name != here and name not in mine) else 0
        res.append(dict(name=name, cpus=cpus, load=load, free_mb=free, state=state, ok=ok, spare=spare))
    return res


def shared_fit(alln, c, mem_mb):
    """Idle nodes (for Slurm) that other processes load but that keep the job's cores and memory free, with a margin."""
    return [n for n in alln if not n["ok"] and n["spare"] >= c + SHARED_MARGIN
            and n["free_mb"] >= mem_mb + SHARED_MEM_MB]


def choose(c, mem_mb):
    """Names to exclude so that Slurm places the job on the smallest suitable class of unloaded idle nodes."""
    alln = nodes()
    fit = [n for n in alln if n["ok"] and n["cpus"] >= c and n["free_mb"] >= mem_mb]
    if not fit:
        shared = sorted(shared_fit(alln, c, mem_mb), key=lambda n: (n["load"] / max(1, n["cpus"]), n["cpus"]))[:4]
        if not shared:
            return None, alln
        print(f"cluster.py: no unloaded node; the job goes to an idle node that other processes load "
              f"({shared[0]['spare']} to {shared[-1]['spare']} spare cores among the {len(shared)} candidates)",
              file=sys.stderr)
        keep = {n["name"] for n in shared}
        return [n["name"] for n in alln if n["name"] not in keep], alln
    classes = sorted({n["cpus"] for n in fit})
    pool = []
    for k in classes:                      # smallest class first; widen until a few candidates exist
        pool += [n for n in fit if n["cpus"] == k]
        if len(pool) >= 4:
            break
    keep = {n["name"] for n in pool}
    return [n["name"] for n in alln if n["name"] not in keep], alln


def choose_relay(c, mem_mb):
    """For a job that starts later (--after): every idle node that now keeps the job's cores and memory free (the
    unloaded ones and the loaded ones with the margin), this machine excluded. Slurm picks among them when the job
    starts; a short list chosen now could be busy hours later and leave the job waiting past its deadline."""
    alln = nodes()
    keep = {n["name"] for n in alln if n["ok"] and n["cpus"] >= c and n["free_mb"] >= mem_mb}
    keep |= {n["name"] for n in shared_fit(alln, c, mem_mb)}
    if not keep:
        return None, alln
    return [n["name"] for n in alln if n["name"] not in keep], alln


def counted_jobs():
    """Jobs that count against the cap: all but the few jobs of the relay that hosts the detached session
    (names adam-orch-*: one runs at a time, the others wait for it)."""
    return [j for j in my_jobs() if not j[1].startswith("adam-orch-")]


def is_relay(args):
    """True for one of the five jobs of the relay that hosts the detached session: name orch-K and the command
    `bash paper/adam/process/ops/night/host.sh K`, K from 1 to 5. Nothing else gets the relay's treatment."""
    name, cmd = args.name or "", [a for a in (args.cmd or []) if a != "--"]
    return bool(re.fullmatch(r"orch-[1-5]", name)) and cmd == ["bash", "paper/adam/process/ops/night/host.sh", name[-1]]


def wait_for_slot(max_wait_min, name=None, relay=False):
    t0 = time.time()
    if relay:
        if len([j for j in my_jobs() if j[1].startswith("adam-orch-")]) >= 5:
            sys.exit("cluster.py: five relay jobs already exist; no more is submitted")
        return
    while len(counted_jobs()) >= cap(name):
        if time.time() - t0 > 60 * max_wait_min:
            sys.exit(f"cluster.py: {len(counted_jobs())} jobs of this account are queued or running (cap {cap(name)}); "
                     f"waited {max_wait_min} min. Retry later or run a smaller check locally.")
        time.sleep(15 + 10 * random.random())


def build(args, kind):
    c = max(1, args.cpus)
    mem_gb = args.mem_gb if args.mem_gb else min(48, max(4, 2 * c))
    if args.minutes < 1:
        sys.exit("cluster.py: a time limit below one minute is refused (Slurm reads 0 as no limit)")

    def window():
        now = compute_window.now()
        close = compute_window.closes_at(now)
        left = minutes_left(now) - compute_window.MARGIN   # every job ends ten minutes before the allowed time ends
        if close is None or left < 5:
            opens = compute_window.opens_at(now)
            sys.exit("cluster.py: remote computing is not allowed now, or less than 15 minutes of the allowed time "
                     "are left (nights 18:00-08:00, weekends, public holidays, closure days): no job is submitted, "
                     "and nothing is computed locally either."
                     + (f" It opens again at {opens:%H:%M}." if close is None and opens is not None else ""))
        return close, left

    window()                             # refuse at once when closed; the figures are taken again after the wait
    relay = is_relay(args)
    if (args.name or "").startswith("orch-") and not relay:
        sys.exit("cluster.py: the names orch-* are kept for the five relay jobs (orch-1..5 running night/host.sh)")
    wait_for_slot(args.max_wait, args.name, relay)
    after = getattr(args, "after", None)
    if after is not None and str(after) not in {j[0] for j in my_jobs()}:
        sys.exit(f"cluster.py: --after {after}: no such job of this account in the queue")
    excl, alln = choose_relay(c, 1000 * mem_gb) if after is not None else choose(c, 1000 * mem_gb)
    if excl is None:
        sys.exit(f"cluster.py: no idle unloaded node with {c} cores and {mem_gb} GB free, and no loaded idle node "
                 f"with {c + SHARED_MARGIN} spare cores; lower -c or retry later")
    close, left = window()               # after the wait for a slot, so that the limit and the deadline are current
    minutes = min(120, args.minutes, left)
    if minutes < args.minutes:
        print(f"cluster.py: time limit cut from {args.minutes} to {minutes} min so that the job ends before the "
              f"allowed time does", file=sys.stderr)
    # a job that waits in the queue keeps its time limit: the deadline makes Slurm remove it once it could no
    # longer end ten minutes before the allowed time ends. Slurm reads the string in the time zone of the
    # submitting process, hence TZ below.
    deadline = (close - datetime.timedelta(minutes=compute_window.MARGIN)).strftime("%Y-%m-%dT%H:%M:%S")
    cmd = " ".join(shlex.quote(a) for a in args.cmd)
    inner = f"cd {shlex.quote(ROOT)} && {ENV} nice -n 19 {cmd}"
    if relay:
        # exec: the hosting script itself is the batch process, so that it receives Slurm's SIGTERM (cancel, limit)
        # and can stop what it started before Slurm's SIGKILL
        inner = f"cd {shlex.quote(ROOT)} && exec env {ENV} nice -n 19 {cmd}"
    name = "adam-" + (args.name or "job")
    opts = (f"-N1 -n1 -c {c} --mem={mem_gb}G -t {minutes} --deadline={deadline} --job-name={shlex.quote(name)} "
            f"--exclude={','.join(excl)}")
    if after is not None:
        # a fixed relay: this job starts when job `after` has ended, whatever its end state; it resubmits nothing
        opts += f" --dependency=afterany:{int(after)}"
    if kind == "run":
        return f"TZ=Europe/Paris srun --quiet {opts} bash -c {shlex.quote(inner)}"
    os.makedirs(LOGDIR, exist_ok=True)
    log = os.path.join(LOGDIR, (args.name or "job") + ".log")
    return f"TZ=Europe/Paris sbatch --parsable {opts} -o {shlex.quote(log)} --open-mode=truncate --wrap {shlex.quote(inner)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("nodes"); sub.add_parser("status")
    w = sub.add_parser("wait"); w.add_argument("ids", nargs="+"); w.add_argument("--max-min", type=float, default=115)
    for k in ("run", "submit"):
        p = sub.add_parser(k)
        p.add_argument("-c", "--cpus", type=int, default=8)
        p.add_argument("-t", "--minutes", type=int, default=10 if k == "run" else 60)
        p.add_argument("-n", "--name", default=None)
        p.add_argument("--mem-gb", type=int, default=0)
        p.add_argument("--max-wait", type=float, default=30, help="minutes to wait for a free slot under the cap")
        p.add_argument("--after", type=int, default=None,
                       help="job id of this account: start only when that job has ended (fixed relay of jobs)")
        p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.what == "nodes":
        ns = nodes(); ok = [n for n in ns if n["ok"]]
        print(f"{len(ok)} usable nodes of {len(ns)} (idle, load <= {MAX_LOAD}); cap on simultaneous jobs now: {cap()}; "
              f"minutes left of the allowed time: {minutes_left()}")
        by = {}
        for n in ok:
            by.setdefault(n["cpus"], []).append(n)
        for k in sorted(by):
            print(f"  {k:2d} cores: {len(by[k]):3d} nodes, median free memory {sorted(x['free_mb'] for x in by[k])[len(by[k])//2]/1000:.0f} GB")
        for c in (8, 16, 24):
            print(f"  loaded idle nodes that keep room for a {c}-core job with 16 GB: {len(shared_fit(ns, c, 16000))}")
        return
    if a.what == "status":
        js = my_jobs(); nr = len([j for j in js if j[1].startswith("adam-orch-")])
        print(f"{len(js) - nr} jobs (cap {cap()})" + (f", and {nr} relay jobs that host the detached session" if nr else ""))
        for j in js:
            print("  " + " ".join(j))
        return
    if a.what == "wait":
        t0 = time.time(); ids = set(a.ids)
        while ids & {j[0].split('_')[0] for j in my_jobs()} | (ids & {j[0] for j in my_jobs()}):
            if time.time() - t0 > 60 * a.max_min:
                sys.exit("cluster.py wait: time out")
            time.sleep(20)
        return
    if a.cmd and a.cmd[0] == "--":
        a.cmd = a.cmd[1:]
    if not a.cmd:
        sys.exit("cluster.py: no command given after --")
    line = build(a, a.what)
    r = subprocess.run(line, shell=True)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
