#!/usr/bin/env python3
"""Builds sets.json: which tasks serve to develop, which ones are kept to check, and the eight quick ones.

    python3 harness/sets.py          (a few seconds; the result is stored, run it again only to rebuild the sets)

dev    the tasks on which ideas may be tried as often as one likes
guard  twenty tasks of twenty other families, asked for a yes or a no only (lab.py guard)
large  the three largest tasks: apart, a run lasts minutes
quick  eight tasks of dev, chosen so that the median ratio to tuned Adam on them predicts the one on all of dev. The choice uses the stored costs of about
       fifty methods (opponents.json.gz); its error is measured on methods that did not take part in the choice."""
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import engine
import judge

HERE = Path(__file__).resolve().parent
LARGE, GUARD, QUICK, SECONDS, SEED, GAPS = 4e7, 20, 8, 1.5, 20261228, ("0.01", "0.001", "1e-06")


def ratios(tasks, book):
    """{(method, gap): {task: log(cost / cost of tuned Adam)}}, a method that does not arrive being charged the 100 passes of its budget."""
    out = defaultdict(dict)
    for t in tasks:
        c = book[t]["main"]["cost"]
        for m in c:
            for g in GAPS:
                if m != "adam" and g in c[m] and g in c.get("adam", {}):
                    out[m, g][t] = math.log((c[m][g][0] or 100.0) / (c["adam"][g][0] or 100.0))
    return {k: v for k, v in out.items() if len(v) >= 0.9 * len(tasks)}


def error(S, R, methods=None):
    """Root mean square over methods and gaps of (median on S) - (median on all)."""
    e = [(statistics.median([v[t] for t in S if t in v]) - statistics.median(v.values())) ** 2 for (m, g), v in R.items() if (methods is None or m in methods) and sum(t in v for t in S) >= len(S) - 1]
    return math.sqrt(sum(e) / len(e))


def choose(R, pool, methods, rng, starts=6):
    """Exchanges of one task until none helps, from a few random starts."""
    best = None
    for _ in range(starts):
        S = rng.sample(pool, QUICK)
        e = error(S, R, methods)
        while True:
            e2, S2 = min((error(S[:i] + S[i + 1:] + [t], R, methods), S[:i] + S[i + 1:] + [t]) for i in range(QUICK) for t in pool if t not in S)
            if e2 >= e - 1e-9:
                break
            S, e = S2, e2
        best = min(best, (e, S)) if best else (e, S)
    return best


def stem(m):
    m = m.split(":")[0]
    return {"grit_ref": "ramp", "ct_adam12r": "ct_adam"}.get(m, m[:-1] if m.startswith("pub_") and m.endswith("P") else m)


def main():
    book, rng = judge.opponents(), random.Random(SEED)
    large = sorted(t for t, z in book.items() if z["n"] * z["d"] > LARGE)
    rest = [t for t in sorted(book) if t not in large and "adam" in book[t]["main"]["cost"]]
    fam = defaultdict(list)
    for t in rest:
        fam[book[t]["family"]].append(t)
    strata = defaultdict(list)                            # difficulty x (two classes, more): the guard takes its share of each
    for f, ts in sorted(fam.items()):
        if len(ts) == 1:
            strata[book[ts[0]]["main"]["difficulty"], book[ts[0]]["K"] == 2].append(ts[0])
    single = sum(map(len, strata.values()))
    guard, left = [], 0.0
    for k in sorted(strata):
        ts, share = strata[k], GUARD * len(strata[k]) / single + left
        rng.shuffle(ts)
        guard += ts[:round(share)]
        left = share - round(share)
    dev = [t for t in rest if t not in guard]
    R = ratios(dev, book)
    pool = [t for t in dev if engine.seconds(t) < SECONDS]
    names = sorted({stem(m) for m, _ in R})
    rng.shuffle(names)
    held = []
    for k in range(4):                                    # a quarter of the methods is left out of the choice and judges it
        out = {m for m, _ in R if stem(m) in names[k::4]}
        S = choose(R, pool, {m for m, _ in R} - out, rng, 2)[1]
        held += [statistics.median([v[t] for t in S if t in v]) - statistics.median(v.values()) for (m, g), v in R.items() if m in out]
    e, quick = choose(R, pool, None, rng)
    G = ratios(guard, book)
    apart = [statistics.median(G[k].values()) - statistics.median(R[k].values()) for k in R if k in G]
    chance = statistics.mean(error(rng.sample(pool, QUICK), R) for _ in range(200))
    size = lambda ts: sorted(ts, key=lambda t: book[t]["n"] * book[t]["d"] * book[t]["K"])           # noqa: E731
    rms = lambda v: math.sqrt(sum(x * x for x in v) / len(v))                                       # noqa: E731
    out = {"quick": size(quick), "dev": size(dev), "guard": size(guard), "large": size(large),
           "quick_error": round(rms(held), 3), "random_error": round(chance, 3), "guard_error": round(rms(apart), 3)}
    (HERE / "sets.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"dev {len(dev)} tasks of {len({book[t]['family'] for t in dev})} families; guard {len(guard)}; large {len(large)}; {len(names)} methods and variants")
    print(f"log ratio to tuned Adam, typical error of the quick set: {rms(held):.2f} on methods left out of the choice ({e:.2f} on those that chose it); {chance:.2f} for eight tasks at random")
    print(f"typical difference between dev and guard: {rms(apart):.2f}")
    for t in out["quick"]:
        z = book[t]
        print(f"  {t:12} {z['title'][:28]:28} n={z['n']:<6} d={z['d']:<4} K={z['K']:<3} {z['main']['difficulty']:13} about {engine.seconds(t):.1f} s a run")


if __name__ == "__main__":
    main()
