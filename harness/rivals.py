"""Run a rival of net_opponents.json with its own settings on each net.  From the root of projetSTATS, on the pool (a job):
    python3 -B harness/rivals.py RIVAL [LEVEL [SEEDS [NETS]]]
RIVAL: a key of 'knobs' in net_opponents.json (muon_v3, muon_v3_seconds: ideas/rivals2_muon.py; adam, muon, sgd: the stored rivals of 28 Dec;
muon_v2, mN8, muon_s1, muon_v2_seconds: ideas/rivals_muon.py; adam_v2, sfadam, adam_best, adam_v2_seconds: ideas/rivals_adam.py).
LEVEL: 5, 15 or 40 (the settings chosen for that level; default 15).  SEEDS default 10,11,12 (those of lab.py nets).  NETS default all five.
Prints, per net and seed, passes and seconds to tuned Adam's level-5/15/40 losses.  Inside a job: workers = len(os.sched_getaffinity(0))."""
import json
import os
import sys
from pathlib import Path

H = Path.cwd() / "harness"
sys.path.insert(0, str(H))
import engine  # noqa: E402
import nets  # noqa: E402

O = json.loads((H / "net_opponents.json").read_text())
STORED = {"adam": "adam", "sgd": "sgd", "muon": "muon"}                  # stored rivals: harness/methods/<name>.py with knobs lr, last


def method(task, rival, P):
    z = O[task]
    stem = z.get("method", {}).get(rival, STORED.get(rival))
    k = z["knobs"][rival][P]
    return engine.find(str(H / "ideas" / f"{stem}.py") if stem.startswith("rivals") else stem, k)


if __name__ == "__main__":
    rival = sys.argv[1]
    P = sys.argv[2] if len(sys.argv) > 2 else "15"
    seeds = tuple(int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "10,11,12").split(","))
    tasks = sys.argv[4].split(",") if len(sys.argv) > 4 else [t for t in O if t.startswith("net:")]
    jobs = [(method(t, rival, P), t, "main", (s,)) for t in tasks for s in seeds]
    got = engine.run_jobs(jobs, budget=nets.BUDGET, limit=400.0, workers=len(os.sched_getaffinity(0)), floor=0.0)
    for (m, t, _, (s,)), (runs, _) in zip(jobs, got):
        z = O[t]["levels"]
        for r in runs:
            print(t, rival, "settings of level", P, "seed", s, " ".join(
                f"L{Q}: {engine.cost(r, z[Q] * (1 + 1e-6), budget=nets.BUDGET):.3g} p {engine.cost(r, z[Q] * (1 + 1e-6), unit='seconds', budget=nets.BUDGET):.3g} s"
                for Q in ("5", "15", "40")))
