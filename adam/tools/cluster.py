#!/usr/bin/env python3
"""Run a command on one of a few machines of the Slurm cluster, at low priority.

The nodes are shared workstations of unequal size that other people use, with or without Slurm. This helper
  * uses at most POOL_SIZE distinct machines at the same time for the whole account, whatever the number of agents
    that submit (limit asked by the owner of the study): a shared pool, filled with the most powerful machines that
    respond and that other people leave free; jobs share these machines and the others wait in the queue;
  * keeps cores free on a pool machine that other people load (SHARED_MARGIN beyond their use), and replaces such a
    machine, or one that stops responding, as soon as no job of ours runs on it;
  * counts apart, and places apart, the long series (the evaluator's jobs dev-evaluator-... and the official ones
    bench-...) and the jobs of everybody else: FAST machines of the pool are closed to the series, so that an agent's
    small experiment does not wait behind them (Slurm gives all jobs the same priority here, --nice changes nothing);
    a machine of the pool can also be kept empty for the timings (command `quiet`);
  * submits jobs only when remote computing is allowed (adam/tools/compute_window.py: nights from 18:00 to 08:00,
    weekends, public holidays and the school's closure days; the cluster limits jobs during teaching hours), with
    a time limit that ends ten minutes before the allowed time ends and a Slurm deadline (read in the time of
    Paris) that removes a job which could no longer end by then, and caps the number of queued and running jobs;
  * always passes a memory request, runs the command under `nice -n 19` with single-threaded BLAS, and never asks for
    more than one node per job.

Usage (from the repository root):
  python3 adam/tools/cluster.py nodes                         # the machines of the pool right now
  python3 adam/tools/cluster.py status                        # jobs of this account and number of machines in use
  python3 adam/tools/cluster.py run    -c 8 -t 8  -- python3 adam/checks/x.py --workers 8
        blocking (srun): the output of the command comes back on stdout; use for jobs of at most ~9 minutes
  python3 adam/tools/cluster.py submit -c 8 -t 90 -n NAME -- python3 adam/experiments/y.py --workers 8
        detached (sbatch): prints the job id; log in adam/results/logs/NAME.log (overwritten by a job of the same name)
  python3 adam/tools/cluster.py wait JOBID [JOBID ...]         # block until these jobs have left the queue
  python3 adam/tools/cluster.py lane N                        # keep N pool machines for the jobs outside the series
  python3 adam/tools/cluster.py quiet N                       # keep N pool machines for the timings (--alone) only
  --alone (run, submit): a whole machine that nobody loads, for timings; when a machine is kept for them, the job
        waits in the queue until our other jobs have left it

Jobs of 8 cores (the default) pack three to a machine; ask for more only when the program really uses them.
Inside a job, size a worker pool with len(os.sched_getaffinity(0)).
Environment: ADAM_CLUSTER_CAP lowers the cap on queued and running jobs.
"""
import argparse, datetime, json, math, os, random, re, shlex, socket, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compute_window

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGDIR = os.path.join(ROOT, "adam", "results", "logs")
POOL_SIZE = 10                        # distinct machines this account uses at the same time (limit asked by the owner of
                                      # the study: about a dozen on 24 Dec 2026, about ten since 25 Dec, among the most
                                      # powerful); several jobs share a machine, the others wait in the queue
POOL_SPARE = 12                       # a machine is taken into the pool, or kept there while none of our jobs runs on
                                      # it, only if other people leave it at least this many cores
POOL_FILE = os.path.join(os.environ.get("ADAM_DEV_BASE") or os.path.join(os.path.expanduser("~"), "adam-study-v2"),
                         "_eval", "pool.json")          # shared by all copies of the tools; machine names: not versioned
JOB_CORES = 8                         # default size of a job: three of them share a machine of 28 cores
QUEUE_CAP = 40                        # jobs of all agents together, queued or running, without the series
SERIES = ("bench-", "dev-evaluator-", "dev-proxies-")   # names of the long series: official runs, runs of the
                                      # evaluator and of the validation problems
SERIES_CAP = 48                       # jobs of the series, queued or running, counted apart
SHORT_EXTRA = 8                       # more room for the short blocking runs (run, at most 10 minutes)
RELAY_LEGS = 18                       # jobs of at most two hours in the fixed relay that hosts the detached session asked
                                      # by the owner of the study (24 Dec 2026): one runs, the others wait; the list is
                                      # submitted once and nothing resubmits itself
FAST = 4                              # machines of the pool closed to the series (changed by the command `lane`)
                                      # and none kept for the timings (changed by the command `quiet`)
BUSY, BUSY_BACK = 10, 4               # no new job of ours starts on a pool machine on which other people use more than
                                      # BUSY cores, until they use at most BUSY_BACK (more than the 8 cores of one of
                                      # our jobs: the load that Slurm reports still counts it for a minute or two after
                                      # its end)
MAX_LOAD = 0.6                        # a node with a higher 1-minute load is considered in use
SHARED_MARGIN = 2                     # cores left free beyond the job's on a node that other processes already load
SHARED_MEM_MB = 8000                  # memory left free beyond the job's request on such a node
ENV = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1"


def sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout


def minutes_left(now=None):
    """Whole minutes before the allowed time ends (compute_window.py); 0 when remote computing is not allowed."""
    return compute_window.minutes_left(now)


def is_series(name):
    """True for a job of the long series (`name` with or without the prefix adam-)."""
    name = name or ""
    return (name[5:] if name.startswith("adam-") else name).startswith(SERIES)


def cap(name=None, short=False):
    """Number of jobs of the group of `name` (the series, or all the others) that may be queued or running."""
    if minutes_left() == 0:
        return 0
    if is_series(name):
        return SERIES_CAP
    if os.environ.get("ADAM_CLUSTER_CAP"):
        return min(QUEUE_CAP, int(os.environ["ADAM_CLUSTER_CAP"]))
    return QUEUE_CAP + (SHORT_EXTRA if short else 0)


def my_jobs():
    out = sh(f"squeue -h -u {os.getuid()} -o '%i|%j|%T|%M|%l|%C|%N|%k'")
    return [l.split("|") for l in out.splitlines() if l.strip()]


def counted_jobs(name=None):
    """Jobs that count against the cap for a job called `name`: those of the same group (the series, or the others).
    The few jobs of the relay that hosts the detached session (adam-orch-*: one runs, the others wait) never count."""
    return [j for j in my_jobs() if not j[1].startswith("adam-orch-") and is_series(j[1]) == is_series(name)]


def machines(jobs=None):
    """The distinct machines on which jobs of this account run now."""
    return sorted({j[6] for j in (my_jobs() if jobs is None else jobs) if j[2] != "PENDING" and j[6]})


def read_file():
    try:
        with open(POOL_FILE) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def read_pool():
    return [x for x in read_file().get("machines", []) if isinstance(x, str)]


def fast_machines():
    """Machines of the pool closed to the series."""
    names = set(read_pool())
    return [x for x in read_file().get("fast", []) if x in names]


def quiet_machines():
    """Machines of the pool kept for the timings."""
    names = set(read_pool())
    return [x for x in read_file().get("quiet", []) if x in names]


def is_alone(job):
    """True for a job that asked for a whole machine (option --alone), which puts this word in the job's comment."""
    return len(job) > 7 and job[7] == "alone"


def just_ended(seconds=240):
    """{machine: cores of our jobs that ended there during the last `seconds`}: the load that Slurm reports (a mean
    over a minute, refreshed every minute or two) still contains them."""
    out, now = {}, datetime.datetime.now()
    for line in sh(f"squeue -h -u {os.getuid()} -t CD,CA,F,TO,NF,DL,OOM,CG -o '%C|%N|%e'").splitlines():
        c, name, end = (line.split("|") + ["", ""])[:3]
        try:
            old = (now - datetime.datetime.fromisoformat(end.strip())).total_seconds() > seconds
        except ValueError:
            old = False
        if name and c.isdigit() and not old:
            out[name] = out.get(name, 0) + int(c)
    return out


def nodes():
    """All nodes as dicts. `others` is the number of cores that other people use there (their Slurm jobs, or the load
    beyond the cores of our running jobs and of those that have just ended), `own` the cores of our running jobs,
    `spare` what is left; `ok` marks the machines of the pool that respond (this machine is never one of them)."""
    here = socket.gethostname().split(".")[0]
    own, series = {}, {}
    for j in my_jobs():
        if j[2] != "PENDING" and j[6]:
            k = int(j[5]) if j[5].isdigit() else 0
            own[j[6]] = own.get(j[6], 0) + k
            if is_series(j[1]):
                series[j[6]] = series.get(j[6], 0) + k
    res, seen, ended = [], set(), just_ended()
    for line in sh("sinfo -h -N -o '%N|%c|%O|%e|%T|%C'").splitlines():
        p = line.split("|")
        if len(p) != 6 or p[0] in seen:
            continue
        seen.add(p[0])
        name, state = p[0], p[4]
        # a flag after the state means trouble, except "-": the scheduler plans a waiting job (often ours) there
        up = state.rstrip("-") in ("idle", "mixed", "allocated", "completing")
        cpus = int(p[1]) if p[1].isdigit() else 0
        try:
            load, free = float(p[2]), float(p[3])
        except ValueError:
            load, free, up = 99.0, 0.0, False
        mine = own.get(name, 0)
        alloc = int(p[5].split("/")[0]) if p[5].split("/")[0].isdigit() else 0
        others = max(0, alloc - mine - ended.get(name, 0), math.ceil(max(0.0, load - mine - ended.get(name, 0)) - 0.6))
        res.append(dict(name=name, cpus=cpus, load=load, free_mb=free, state=state, up=up and name != here, own=mine,
                        series=series.get(name, 0), others=others, spare=max(0, cpus - mine - others), ok=False))
    names = set(pool(res))
    for n in res:
        n["ok"] = n["up"] and n["name"] in names
    return res


def pool(alln, lane=None, prefer=None, quiet=None):
    """The machines this account may use now: at most POOL_SIZE names. The ones on which our jobs run stay; the others
    stay while they respond, other people use at most BUSY cores there and leave POOL_SPARE; free places go to the
    machines with the most spare cores (the most powerful ones that nobody loads). FAST of them are closed to the
    series; `lane` changes this number and chooses them again, `prefer` names the ones to take first. `quiet` changes
    the number of machines kept for the timings: the ones on which we use the fewest cores, and nobody else any.
    When the pool changes, the exclusion lists of our waiting jobs are changed accordingly, so that no job can start
    outside the pool."""
    lock, t0 = POOL_FILE + ".lock", time.time()
    os.makedirs(os.path.dirname(POOL_FILE), exist_ok=True)
    while True:
        try:
            os.mkdir(lock); break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > 60:
                    os.rmdir(lock); continue
            except OSError:
                pass
            if time.time() - t0 > 45:
                return read_pool()
            time.sleep(0.3 + 0.7 * random.random())
    try:
        by, before = {n["name"]: n for n in alln}, read_file()
        old = [x for x in before.get("machines", []) if isinstance(x, str)]
        held = [n["name"] for n in alln if n["own"] > 0]
        free = lambda n: n["up"] and n["spare"] >= POOL_SPARE and n["others"] <= BUSY
        keep = held + [x for x in old if x not in held and x in by and free(by[x])]
        keep = keep[:max(POOL_SIZE, len(held))]
        cand = sorted((n for n in alln if free(n) and n["name"] not in keep and n["free_mb"] >= 16000),
                      key=lambda n: (-n["spare"], -n["cpus"], -n["free_mb"], n["name"]))
        keep += [n["name"] for n in cand[:max(0, POOL_SIZE - len(keep))]]
        # machines that other people load now: our running jobs end there, no new one starts; the machine leaves the
        # pool when the last one has ended. The limit to come back is lower than the limit to be put aside.
        past = set(before.get("busy", []))
        busy = [x for x in keep if x in by and by[x]["others"] > (BUSY_BACK if x in past else BUSY)]
        # the machines kept for the timings: the same as before while nobody else uses them
        nq = int(before.get("quiet_n", 0)) if quiet is None else quiet
        calm = lambda x: x in by and by[x]["up"] and x not in busy and by[x]["others"] <= 1
        still = [x for x in before.get("quiet", []) if x in keep and calm(x)][:nq]
        more = sorted((x for x in keep if x not in still and calm(x)), key=lambda x: (by[x]["own"], by[x]["cpus"], x))
        still += more[:max(0, nq - len(still))]
        # the machines closed to the series: the same as before while they stay in the pool and nobody loads them,
        # completed with the ones on which the series use the fewest cores
        want = int(before.get("lane", FAST)) if lane is None else lane
        first = (prefer or []) if lane is not None else before.get("fast", [])
        fast = [x for x in first if x in keep and x not in busy and x not in still][:want]
        rest = sorted((x for x in keep if x not in fast and x not in busy and x not in still and x in by),
                      key=lambda x: (by[x]["series"], x))
        fast += rest[:max(0, want - len(fast))]
        new = {"machines": keep, "fast": fast, "busy": busy, "quiet": still, "lane": want, "quiet_n": nq}
        if alln and (lane is not None or quiet is not None
                     or any(set(new[k]) != set(before.get(k, [])) for k in ("machines", "fast", "busy", "quiet"))):
            tmp = f"{POOL_FILE}.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(dict(new, written=time.strftime("%Y-%m-%d %H:%M:%S")), f)
            os.replace(tmp, POOL_FILE)
            place_waiting(alln, set(keep) - set(busy), fast, still)
        return keep
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass


def place_waiting(alln, usable, fast, quiet=()):
    """Gives every waiting job the machines its group may use now: the machines of the pool that other people do not
    load, less the ones closed to the series for a job of the series, less the ones kept for the timings, which are the
    only ones for a timing. Nothing is ever allowed outside the pool; when nothing is left for a job, its list stays
    as it was."""
    for j in my_jobs():
        if j[2] == "PENDING":
            if is_alone(j) and quiet:
                allowed = set(usable) & set(quiet)
            else:
                allowed = set(usable) - set(quiet) - (set(fast) if is_series(j[1]) else set())
            if not allowed:
                continue
            excl = ",".join(n["name"] for n in alln if n["name"] not in allowed)
            sh(f"scontrol update JobId={shlex.quote(j[0])} ExcNodeList={shlex.quote(excl)}")


def shared_fit(alln, c, mem_mb):
    """Machines of the pool on which a job of c cores could run one day beside what other people use there."""
    return [n for n in alln if n["ok"] and n["cpus"] - n["others"] >= c + (SHARED_MARGIN if n["others"] else 0)]


def choose(c, mem_mb, alone=False, name=None):
    """Names to exclude so that Slurm places the job on a machine of the pool, now or when one gets free: any of them,
    less the ones closed to the series for a job of the series and the ones kept for the timings. `alone` (timings):
    the machines kept for them (the job waits there until our other jobs have ended), or, when none is kept, only
    machines that nobody loads and on which none of our jobs runs."""
    alln = nodes()
    quiet, closed = set(quiet_machines()), set(read_file().get("busy", []))
    if alone and quiet:
        fit = [n for n in alln if n["ok"] and n["name"] in quiet and n["others"] <= 1]
    elif alone:
        fit = [n for n in alln if n["ok"] and n["own"] == 0 and n["load"] <= MAX_LOAD]
    else:
        fit = shared_fit(alln, c, mem_mb)
        closed |= quiet
    if is_series(name) and not (alone and quiet):
        closed |= set(fast_machines())
    fit = [n for n in fit if n["name"] not in closed]
    if not fit:
        return None, alln
    keep = {n["name"] for n in fit}
    return [n["name"] for n in alln if n["name"] not in keep], alln


def is_relay(args):
    """True for one of the jobs of the fixed relay that hosts the detached session: name orch-K and the command
    `bash paper/adam/process/ops/night/host.sh K`, K from 1 to RELAY_LEGS. Nothing else gets the relay's treatment."""
    name, cmd = args.name or "", [a for a in (args.cmd or []) if a != "--"]
    m = re.fullmatch(r"orch-([1-9][0-9]?)", name)
    return (bool(m) and int(m.group(1)) <= RELAY_LEGS
            and cmd == ["bash", "paper/adam/process/ops/night/host.sh", m.group(1)])


def wait_for_slot(max_wait_min, name=None, relay=False, short=False):
    t0 = time.time()
    if relay:
        if len([j for j in my_jobs() if j[1].startswith("adam-orch-")]) >= RELAY_LEGS:
            sys.exit(f"cluster.py: {RELAY_LEGS} relay jobs already exist; no more is submitted")
        return
    while len(counted_jobs(name)) >= cap(name, short):
        if time.time() - t0 > 60 * max_wait_min:
            sys.exit(f"cluster.py: {len(counted_jobs(name))} jobs of this group are queued or running (cap {cap(name)}); "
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
        sys.exit(f"cluster.py: the names orch-* are kept for the relay (orch-1..{RELAY_LEGS} running night/host.sh)")
    wait_for_slot(args.max_wait, args.name, relay, short=kind == "run" and args.minutes <= 10)
    after, alone = getattr(args, "after", None), getattr(args, "alone", False)
    if after is not None and str(after) not in {j[0] for j in my_jobs()}:
        sys.exit(f"cluster.py: --after {after}: no such job of this account in the queue")
    excl, alln = choose(c, 1000 * mem_gb, alone, args.name)
    if excl is None:
        sys.exit("cluster.py: no machine of the pool is free of any load now; retry later" if alone else
                 f"cluster.py: no machine of the pool can hold a job of {c} cores; lower -c (default {JOB_CORES}) or "
                 f"retry later")
    if alone and quiet_machines():
        print("cluster.py: a machine of the pool is kept for the timings; this job starts there as soon as our other "
              "jobs have left it", file=sys.stderr)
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
    if alone:
        opts += " --exclusive --comment=alone"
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
    l = sub.add_parser("lane"); l.add_argument("machines", type=int)
    q = sub.add_parser("quiet"); q.add_argument("machines", type=int)
    w = sub.add_parser("wait"); w.add_argument("ids", nargs="+"); w.add_argument("--max-min", type=float, default=115)
    for k in ("run", "submit"):
        p = sub.add_parser(k)
        p.add_argument("-c", "--cpus", type=int, default=JOB_CORES)
        p.add_argument("-t", "--minutes", type=int, default=10 if k == "run" else 60)
        p.add_argument("-n", "--name", default=None)
        p.add_argument("--mem-gb", type=int, default=0)
        p.add_argument("--max-wait", type=float, default=30, help="minutes to wait for a free slot under the cap")
        p.add_argument("--alone", action="store_true",
                       help="timings: a whole machine that nobody loads, with no other job of ours on it")
        p.add_argument("--after", type=int, default=None,
                       help="job id of this account: start only when that job has ended (fixed relay of jobs)")
        p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.what == "lane":
        pool(nodes(), lane=max(0, min(POOL_SIZE - 1, a.machines)))
        a.what = "nodes"
    if a.what == "quiet":
        pool(nodes(), quiet=max(0, min(POOL_SIZE // 2, a.machines)))
        a.what = "nodes"
    if a.what == "nodes":
        ns = nodes(); ok, fast, busy = [n for n in ns if n["ok"]], set(fast_machines()), set(read_file().get("busy", []))
        still = set(quiet_machines())
        print(f"pool: {len(ok)} machines (at most {POOL_SIZE}; {sum(1 for n in ns if n['up'])} of {len(ns)} respond); "
              f"cap on queued and running jobs: {cap()}, series {SERIES_CAP}; minutes left of the allowed time: "
              f"{minutes_left()}")
        for n in sorted(ok, key=lambda n: (n["name"] not in fast, -n["spare"], n["name"])):
            print(f"  {n['cpus']:2d} cores: ours {n['own']:2d} (series {n['series']:2d}), other people {n['others']:2d}, "
                  f"spare {n['spare']:2d}, free memory {n['free_mb'] / 1000:.0f} GB"
                  + ("   closed to the series" if n["name"] in fast else "")
                  + ("   kept for the timings" if n["name"] in still else "")
                  + ("   used by other people: no new job" if n["name"] in busy else ""))
        return
    if a.what == "status":
        js = my_jobs(); nr = len([j for j in js if j[1].startswith("adam-orch-")])
        run = [j for j in js if j[2] != "PENDING"]
        ns = len(counted_jobs("bench-"))
        print(f"{ns} jobs of the series (cap {SERIES_CAP}), {len(js) - nr - ns} others (cap {cap()}), {len(run)} running "
              f"on {len(machines(js))} machines (at most {POOL_SIZE})"
              + (f"; {nr} relay jobs that host the detached session" if nr else ""))
        for j in js:
            print("  " + " ".join(j[:7]))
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
