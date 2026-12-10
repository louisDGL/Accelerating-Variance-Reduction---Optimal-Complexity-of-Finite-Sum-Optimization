"""Task pool shared by the cluster-wide complementary runs of the two-batch study (10 December 2026, evening).

A run "NAME" is a module extra/x_NAME.py that defines

    tasks(smoke=False)  -> list of shards; a shard is a list of tasks (tuples of plain Python values); the list must
                           be the same on every machine (a pure function of the constants of the module)
    run_one(task)       -> a picklable dict (numpy arrays allowed): the result of one task

One pool runs per compute node (one Slurm job per node). Its parent process hands shards to at most W children, one
process per shard, so that no state of a module survives from one shard to the next. A shard is claimed by an atomic
mkdir on the shared file system, so any number of nodes can work on the same runs; its results are written to

    results/bias_law/two_batch/extra/NAME_parts/00042.pkl        (through a temporary file and os.replace)

and a shard whose file exists is never computed again. A shard that raised leaves 00042.pkl.failed (the traceback)
and keeps its claim. A claim older than --stale minutes whose node has gone is taken over.

To drain every pool without killing a job, create the file results/bias_law/two_batch/extra/POOL_STOP: the shards
that run finish and write their results, no new shard is started, and each pool leaves (seen within one refresh).

The parent lists the directory of a run once per refresh instead of testing every shard: the file server sees one
mkdir per shard and one listing per node every few seconds, whatever the number of shards.

Usage (from the study directory):
    python3 extra/x_pool.py pool --names inst,bigb --workers 28      one node of the pool (what the Slurm job runs)
    python3 extra/x_pool.py status --names inst,bigb                 done / claimed / failed / total per run
    add --smoke for the tiny version of every run (directories NAME_parts_smoke)
In a module: `import x_pool as XP`, then XP.load(NAME, smoke) to read the finished shards.
"""
import argparse
import importlib
import os
import pickle
import random
import socket
import sys
import time
import traceback
from multiprocessing import Process

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402

HOST = socket.gethostname().split(".")[0]
JOB = os.environ.get("SLURM_JOB_ID")                         # one pool per node under Slurm (jobs are submitted exclusive)
MARK = f"{HOST}_{JOB or 'pid%d' % os.getpid()}"              # owner of a claim: the node and the job (or the local pool)
STOP = os.path.join(XC.OUT, "POOL_STOP")                     # while this file exists no pool starts a shard


def parts_dir(name, smoke=False):
    return os.path.join(XC.OUT, f"{name}_parts" + ("_smoke" if smoke else ""))


def part_path(name, idx, smoke=False):
    return os.path.join(parts_dir(name, smoke), f"{idx:05d}.pkl")


def module(name):
    return importlib.import_module(f"x_{name}")


def listing(name, smoke=False):
    """Indices of the shards that are done, claimed (not done) and failed, from one listing of the directory."""
    d = parts_dir(name, smoke)
    done, claimed, failed = set(), set(), set()
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.endswith(".pkl"):
                done.add(int(f[:5]))
            elif f.endswith(".pkl.claim"):
                claimed.add(int(f[:5]))
            elif f.endswith(".pkl.failed"):
                failed.add(int(f[:5]))
    return done, claimed - done, failed


def _release(claim):
    try:
        for f in os.listdir(claim):
            os.remove(os.path.join(claim, f))
        os.rmdir(claim)
    except OSError:
        pass


def _child(name, idx, shard, smoke):
    path = part_path(name, idx, smoke)
    claim = path + ".claim"
    t0 = time.time()
    try:
        fn = module(name).run_one
        results = [fn(t) for t in shard]
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            pickle.dump({"name": name, "index": idx, "tasks": shard, "results": results, "host": HOST,
                         "seconds": time.time() - t0}, fh, protocol=4)
        os.replace(tmp, path)
        print(f"[{name} {idx}] {len(shard)} task(s) on {HOST} in {time.time() - t0:.0f} s", flush=True)
    except Exception:
        with open(path + ".failed", "w") as fh:
            fh.write(f"host {HOST}\n" + traceback.format_exc())
        print(f"[{name} {idx}] FAILED on {HOST}\n{traceback.format_exc()}", flush=True)
        return                                               # the claim stays with the traceback
    _release(claim)                                          # the result is written: the claim is no longer needed


def _try_claim(name, idx, smoke, stale_s):
    """Atomic claim of a shard; a claim left by a node that has gone (older than stale_s) is taken over."""
    path = part_path(name, idx, smoke)
    claim = path + ".claim"
    if os.path.exists(path):                                 # finished by another node since the last listing
        return False
    try:
        os.mkdir(claim)
    except FileExistsError:
        try:
            old = time.time() - os.path.getmtime(claim) > stale_s
        except OSError:
            return False
        if not old or os.path.exists(path) or os.path.exists(path + ".failed"):
            return False
        try:                                                 # take over: remove the old marker, keep the directory
            for f in os.listdir(claim):
                os.remove(os.path.join(claim, f))
            os.utime(claim, None)
        except OSError:
            return False
        print(f"[{name} {idx}] stale claim taken over by {HOST}", flush=True)
    try:
        open(os.path.join(claim, MARK), "w").close()
    except OSError:
        return False
    if os.path.exists(path):                                 # finished between the test above and the claim
        _release(claim)
        return False
    return True


def clear_own_claims(names, smoke):
    """Under Slurm only: claims left on this node by an earlier job (requeued, or killed at its time limit) are removed
    at start. Jobs are exclusive, so no other pool of the study runs on the node."""
    n = 0
    if not JOB:
        return n
    for name in names:
        d = parts_dir(name, smoke)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.endswith(".pkl.claim") or os.path.exists(os.path.join(d, f[:-6] + ".failed")):
                continue
            try:
                marks = os.listdir(os.path.join(d, f))
                if marks and all(m.startswith(HOST + "_") and m != MARK for m in marks):
                    for m in marks:
                        os.remove(os.path.join(d, f, m))
                    os.rmdir(os.path.join(d, f)); n += 1
            except OSError:
                pass
    return n


def pool(names, workers, smoke=False, stale_min=40.0, refresh_s=15.0):
    plans = {name: module(name).tasks(smoke=smoke) for name in names}
    for name in names:
        os.makedirs(parts_dir(name, smoke), exist_ok=True)
    rnd = random.Random(HOST)                                # each node walks the shards of a run in its own order
    order = {name: rnd.sample(range(len(plans[name])), len(plans[name])) for name in names}
    print(f"pool on {HOST}: {workers} workers, runs {', '.join(f'{n} ({len(plans[n])} shards)' for n in names)}, "
          f"{clear_own_claims(names, smoke)} own stale claim(s) removed, {time.strftime('%H:%M:%S')}", flush=True)
    running, started = [], 0
    state, last = None, 0.0
    draining = False

    def start(name, idx):
        nonlocal started
        p = Process(target=_child, args=(name, idx, plans[name][idx], smoke))
        p.start(); running.append(p); started += 1

    while True:
        running[:] = [p for p in running if p.is_alive() or p.join() is not None]
        if state is None or time.time() - last > refresh_s:
            state = {name: listing(name, smoke) for name in names}
            last = time.time()
            if not draining and os.path.exists(STOP):
                draining = True
                print(f"pool on {HOST}: {os.path.basename(STOP)} found, {len(running)} running shard(s) finish, none is started", flush=True)
        if draining:
            if not running:
                break
            time.sleep(2.0)
            continue
        free = workers - len(running)
        offered = False                                      # was there a shard nobody had claimed?
        for name in names:
            done, claimed, failed = state[name]
            for idx in order[name]:
                if free <= 0:
                    break
                if idx in done or idx in failed or idx in claimed:
                    continue
                offered = True
                if _try_claim(name, idx, smoke, 60 * stale_min):
                    start(name, idx); free -= 1
                claimed.add(idx)                             # ours or another node's: not offered again
            if free <= 0:
                break
        if free > 0 and not offered:                         # nothing left to start: look once at the old claims, then leave
            state = {name: listing(name, smoke) for name in names}
            last = time.time()
            for name in names:
                done, claimed, failed = state[name]
                for idx in sorted(claimed - failed):
                    if free <= 0:
                        break
                    try:
                        old = time.time() - os.path.getmtime(part_path(name, idx, smoke) + ".claim") > 60 * stale_min
                    except OSError:
                        continue
                    if old and _try_claim(name, idx, smoke, 60 * stale_min):
                        start(name, idx); free -= 1
            if not running:
                break
            time.sleep(5.0)
            continue
        time.sleep(0.2 if free > 0 else 2.0)
    for p in running:
        p.join()
    print(f"pool on {HOST} finished {time.strftime('%H:%M:%S')}: {started} shard(s) started here", flush=True)


def load(name, smoke=False):
    """(tasks, results) of every finished shard in the order of the plan, the missing shard indices, the number of shards."""
    plan = module(name).tasks(smoke=smoke)
    tasks, results, missing = [], [], []
    for i, shard in enumerate(plan):
        p = part_path(name, i, smoke)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                o = pickle.load(fh)
            assert [tuple(t) for t in o["tasks"]] == [tuple(t) for t in shard], f"{name} shard {i}: the plan has changed"
            tasks.extend(o["tasks"]); results.extend(o["results"])
        else:
            missing.append(i)
    return tasks, results, missing, len(plan)


def seconds(name, smoke=False):
    """Total seconds of the finished shards of a run (cost in core-seconds)."""
    s = 0.0
    done, _, _ = listing(name, smoke)
    for i in done:
        with open(part_path(name, i, smoke), "rb") as fh:
            s += pickle.load(fh)["seconds"]
    return s


def status(names, smoke=False):
    for name in names:
        n = len(module(name).tasks(smoke=smoke))
        done, claimed, failed = listing(name, smoke)
        print(f"{name:8s} {len(done):6d}/{n:6d} shards done, {len(claimed):5d} claimed, {len(failed):4d} failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pool", "status"))
    ap.add_argument("--names", required=True, help="comma-separated runs, in priority order")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stale", type=float, default=40.0, help="minutes after which a claim of another node is taken over")
    a = ap.parse_args()
    names = [n for n in a.names.split(",") if n]
    if a.cmd == "pool":
        pool(names, a.workers, a.smoke, a.stale)
    else:
        status(names, a.smoke)
