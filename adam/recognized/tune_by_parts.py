#!/usr/bin/env python3
"""The last two stages of Adam's tuning on a task where one group of runs does not end inside one job.

Written on 28 December 2026, after the freeze, for cc18_167124 (CIFAR_10); it changes no locked file and calls their
functions. In the stages `confirm` and `five` of adam_star.py a group is one configuration on 20 seeds (or 10), one after
the other in one process, and no run is shortened: each seed goes down to the smallest gap wanted or to the limit in
passes, whatever the other seeds give. A run on this task lasts up to 3,000 passes, twenty of them last longer than a job
of the cluster, and a group that is cut starts again from nothing: the tuning would never end.

This program goes through the same stages with the same functions, in the same order, but it cuts each of these groups
into its seeds, which several jobs share, and puts the parts together into the line that the group would have written,
under the same key. The lines are added to the work file of the tuning; the locked program then finds these stages done
and makes the reporting runs. Every job goes through all the stages, since the later ones depend on the earlier ones; it
computes the parts that nobody has taken yet and waits for the others.

    python3 adam/recognized/tune_by_parts.py run cc18_167124 --work COPY_OF_THE_WORK_FILE --folder PARTS      (any number of jobs)
    python3 adam/recognized/tune_by_parts.py add cc18_167124 --work THE_WORK_FILE --folder PARTS              (once, no job may be writing there)

`add` compares the groups that both have computed: they must be equal, or it stops and writes nothing.
"""
import argparse, json, multiprocessing as mp, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench")]
import blocks                                                                 # noqa: E402  (first: it sets the type of processor of the BLAS)
import adam_star as A                                                         # noqa: E402

STALE = 2400.0                                                                # seconds after which a part taken by a job that was stopped is given again


def cut(job, n):
    """The parts of a group: (name, group of one configuration and one seed). With all the rows in a batch every seed gives the same run: one part for all of them."""
    out = []
    for x, c in enumerate(job["cfgs"]):
        for s in ([job["seeds"]] if c["b"] >= n else [[s] for s in job["seeds"]]):
            name = f"{job['key'].split('/')[-1]}-{x}-{s[0]}"
            out.append((name, dict(job, cfgs=[c], seeds=s, aims=job["aims"] and [job["aims"][x]])))
    return out


def join(job, parts, n):
    """The line of the whole group, from the lines of its parts."""
    hits, low = [], []
    for x in range(len(job["cfgs"])):
        mine = [parts[name] for name, _ in cut(job, n) if name.split("-")[1] == str(x)]
        hits.append([sum((p["hits"][0][o] for p in mine), []) for o in range(len(A.AVGS))])
        low.append([sum((p["low"][0][o] for p in mine), []) for o in range(len(A.AVGS))])
    return {"key": job["key"], "hits": hits, "low": low}


def one(a):
    """Computes a part, unless it is there or another process has taken it."""
    name, job, folder = a
    done, taken = Path(folder) / f"{name}.json", Path(folder) / f"{name}.taken"
    if done.exists():
        return
    try:
        os.close(os.open(taken, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        try:
            if time.time() - taken.stat().st_mtime < STALE or done.exists():
                return
            os.utime(taken)
        except FileNotFoundError:
            return
    t0, r = time.time(), A.sweep_compiled(job)
    tmp = done.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(r))
    os.replace(tmp, done)
    print(f"   {name}: {time.time() - t0:.0f} s", flush=True)


def shared(jobs, folder, workers, n):
    """The results of the groups, computed with the other jobs that work in the same folder."""
    if not jobs:
        return []
    if any(j["size"] != 0 or j["prev"] for j in jobs):
        sys.exit("a stage before the confirmation is not complete: run the locked program first")
    parts = [p for j in jobs for p in cut(j, n)]
    print(f"{time.strftime('%T')} {len(jobs)} groups of {len(jobs[0]['seeds'])} seeds, {len(parts)} parts", flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        while True:
            left = [p for p in parts if not (folder / f"{p[0]}.json").exists()]
            if not left:
                break
            for _ in pool.imap_unordered(one, [(name, j, str(folder)) for name, j in left], chunksize=1):
                pass
            time.sleep(5)
            os.listdir(folder)                                                # the list of a network folder is refreshed when it is read
    got = {name: json.loads((folder / f"{name}.json").read_text()) for name, _ in parts}
    return [join(j, got, n) for j in jobs]


def run(a):
    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    prob, method = A.get_problem(a.problem, a.lam), a.method
    ours = blocks.ours_seconds(a.problem, a.lam, blocks.Known())
    work = A.Work(Path(a.work))
    before, work.flush = set(work.done), lambda: None                         # the copy is read, never written
    spp, targets = work.done[f"{a.problem}/{a.lam}/spp"]["spp"], A.targets_of(prob)
    grid, draws = A.grid_configs(prob), A.random_configs(prob)
    cfgs = grid + draws + A.wide_configs(prob, A.effort_of(prob)["wide"]) + A.full_configs(prob, A.effort_of(prob)["full"])
    A.GG.update(prob=prob, targets=targets, spp=spp, best=mp.Array("d", [A.INF] * (2 * len(targets) * A.BEST)))
    T = A.Tuner(prob, cfgs, targets, spp, lambda jobs: shared(jobs, folder, a.workers or len(os.sched_getaffinity(0)), prob.n), work, f"{a.problem}/{a.lam}/{method}")
    T.whole = (len(grid), len(grid) + len(draws))
    final = T.tune()
    limits, undecided = T.longer(final, ours, 0) if ours else ({}, [])
    print(f"{time.strftime('%T')} stages 1 and 2 and the longer runs read again, {len(cfgs)} configurations, limit for the seconds from {ours} s", flush=True)
    changes = T.confirm(final, limits)
    print(f"{time.strftime('%T')} confirmation done, {changes} choices change", flush=True)
    five = T.five(final, limits)
    print(f"{time.strftime('%T')} five best done: {five}", flush=True)
    lines = [json.dumps(work.done[k]) for k in sorted(set(work.done) - before)]
    tmp = folder / f"lines.{os.getpid()}.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, folder / "lines.jsonl")
    print(f"{len(lines)} groups written", flush=True)


def add(a):
    path = Path(a.work)
    have, new = A.Work(path).done, [json.loads(x) for x in (Path(a.folder) / "lines.jsonl").read_text().splitlines()]
    both = [r for r in new if r["key"] in have]
    for r in both:
        if any(r[k] != have[r["key"]][k] for k in ("hits", "low")):
            sys.exit(f"{r['key']}: the parts do not give the line of the whole group, nothing written")
    more = [r for r in new if r["key"] not in have]
    text = path.read_text()
    with open(path, "a") as f:
        f.write(("" if text.endswith("\n") else "\n") + "".join(json.dumps(r) + "\n" for r in more))
    print(f"{len(both)} groups computed twice, equal; {len(more)} groups added")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "add"))
    ap.add_argument("problem")
    ap.add_argument("--lam", default="main")
    ap.add_argument("--method", default="adam_star")
    ap.add_argument("--work", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    {"run": run, "add": add}[a.what](a)
