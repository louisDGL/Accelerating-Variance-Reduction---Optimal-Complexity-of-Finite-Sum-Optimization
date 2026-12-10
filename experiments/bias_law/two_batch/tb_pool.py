"""Worker pool of one compute node for the two-batch study (written 2026-12-10).

W processes walk the common queue of shards (phases in the order below) and claim them one by one with an atomic
mkdir on the shared file system; several nodes can run this script at the same time. A claim left by a previous
incarnation of the pool on the same host (node rebooted, job requeued) is removed at start.

Usage (one Slurm job per node, see process/pool.sbatch): python3 tb_pool.py --workers 28
"""
import argparse
import os
import socket
import sys
import time
import traceback
from multiprocessing import Process

import tb_slurm as T

ORDER = ("Bzeros", "Bruns", "Ccool2", "Aextra", "A2x3_secant", "Dmom", "Bzeros2", "A2x3_direct", "A1x3_direct",
         "A3x3_direct")
HOST = socket.gethostname().split(".")[0]


def queue():
    return [(ph, i) for ph in ORDER for i in range(len(T.PHASES[ph][0]()))]


def clear_stale(q):
    n = 0
    for ph, i in q:
        claim = T.shard_path(ph, i) + ".claim"
        if os.path.isdir(claim) and os.path.exists(os.path.join(claim, HOST)):
            os.remove(os.path.join(claim, HOST)); os.rmdir(claim); n += 1
    return n


def worker(wid, q):
    done = 0
    for ph, i in q:
        path = T.shard_path(ph, i)
        if os.path.exists(path):
            continue
        claim = path + ".claim"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            os.mkdir(claim)
        except FileExistsError:
            continue
        open(os.path.join(claim, HOST), "w").close()
        try:
            T.run(ph, i)
            done += 1
            os.remove(os.path.join(claim, HOST)); os.rmdir(claim)
        except Exception:                                   # the claim stays: the shard is listed as failed
            print(f"[{ph} {i}] FAILED on {HOST}\n{traceback.format_exc()}", flush=True)
            with open(path + ".failed", "w") as fh:
                fh.write(traceback.format_exc())
    print(f"worker {wid} on {HOST}: {done} shard(s), queue exhausted", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    q = queue()
    print(f"pool on {HOST}: {a.workers} workers, {len(q)} shards in the queue, {clear_stale(q)} stale claim(s) removed, "
          f"{time.strftime('%H:%M:%S')}", flush=True)
    procs = [Process(target=worker, args=(w, q)) for w in range(a.workers)]
    for p in procs:
        p.start(); time.sleep(0.05)
    for p in procs:
        p.join()
    print(f"pool on {HOST} finished {time.strftime('%H:%M:%S')}", flush=True)
