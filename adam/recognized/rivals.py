#!/usr/bin/env python3
"""The published row methods (rows.py) on the tasks of the final test: tuning for each task, gap and unit of cost, then ten reporting runs. As strong as is reasonable: these are the rivals of our row method, grit.

  python3 rivals.py run --names cc18_28 cc18_32 --lam main --methods pub_point_saga,pub_sdca --out adam/results/recognized --workers 8
  python3 rivals.py cost --names suite:cc18 --methods main          (estimates from public sizes only)          python3 rivals.py show FILE...
  cell(prob, lam_name, methods, out, workers)                        the same from blocks.py: one pool of processes for all the methods of a task

A METHOD of the final test is a name of rows.METHODS: one published algorithm, or two when the paper gives two laws of draws; with P at the end: in the metric of our method (statistics of all the rows, one read charged).
Everything else is tuned: the multiplier of the published step (factor 2), the second constant where there is one, the order (draws of the paper, or one fresh permutation per pass), 1 or 8 rows per step (saga, sag,
svrg, katyusha), last iterate or running average, and for the seconds the precision. MAIN: the names of the main table, and SPDHG, the best published method at the gap 1e-6 on the opened problems.
CHOICE: one configuration for each gap (1e-2, 1e-3, 1e-6) and each unit: "passes" = least reads (everything counted: full gradients, norms, metric), "seconds" = set-up + reads x seconds per read, measured here for every
version of the loops before it is needed, in one process while the pool waits (other jobs may run on the machine; the seconds of the report come from timing.py). A configuration costs the median over the seeds 0 to 6
(stage 1: mean over the seeds 0 and 1) and must arrive on all of them; stage 3: twenty other seeds; reporting: seeds 10 to 19, never used before.
 stage 1   the whole grid, seeds 0 and 1. A run is cut when its configuration can no longer be among the KEEP best of any gap and unit (exact rule). While the best of a gap has its step or its second constant at the edge
           of what was tried, the grid is extended there (three more steps, one more constant), at most EXTENSIONS times
 stage 2   the KEEP best of each gap and unit get the seeds 2 to 6, then rounds of neighbours of the best (step x 2^(1/2), 2^-(1/2), 2, 1/2; second constant x 2, 1/2; the other order; 8 rows in place of 1, or the reverse, with
           four steps; for the seconds the other precision) until no best changes, at most `rounds`. A configuration is given up when four seeds of the seven are later than the best median (exact); a run
           later than LATE times the best median counts as not arrived
 stage 3   as for Adam (adam_star.py, `Tuner.confirm`): the AROUND first configurations of each gap and unit are ranked on twenty other seeds (CHECK, 20 to 39), ARRIVALS of them wanted; then the next ones, as
           long as the first of them did better on the seven seeds than the best confirmed one (at most `confirm` times, CONFIRM_MORE times as often while none is confirmed). The choice is the best confirmed
           one; none: the one with most arrivals. The first of hundreds of configurations owes part of its place to its seeds
When no configuration brings the seven seeds to the gap: the one with fewest absent seeds, then the smallest median, then the smallest gap; its line is written like the others and shows that it does not arrive.
EFFORT, by sizes only (`run_seconds`: estimated seconds of 100 reads): whole crossing of all the settings on small tasks; on larger ones stage 1 keeps one row per step and one order for the methods outside
MAIN (the permutations; for SAG the draws, without which it does not reach 1e-6); on the largest, for the methods outside MAIN, steps by a factor 4, every other second constant, fewer rounds. The neighbours still
reach the settings left out; and these methods are not run in our metric there (`left_out`: two tasks of suite A). This can only favour our method, on the largest tasks: it is said in the report.
LIMITS: 100 reads; 300 s of loops for a tuning run; reporting runs: sizes.run_limit, as for every method; a run ends when its gap is not finite or above 10 after two reads. No longer runs for the seconds (Adam has them):
a method that needs more than 100 reads to 1e-6 is not a rival in seconds either. Point-SAGA keeps one point per row (n K d numbers): not run above TABLE numbers (4.8 GB), the line says so.
Adam gets a grid and 3,000 draws in stage 1 (adam_star.py); these methods have one or two constants and get 2 to 240 configurations each, about 1,800 together with both metrics.
FILES: <out>/<suite>/rivals.jsonl, one line for each choice of each method in the format of adam_star.py (README.md, Section 4); rivals.tuning.gz: every tuning run in short form (one JSON line per method and task).
One file per job for all the methods, not one per method: the account has a limit on the number of files. The reporting runs keep all their checkpoints for the names of MAIN; for the others only the
first one at or below each gap, and the last. A job that was cut goes on where it stopped."""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, HERE.parent / "bench", HERE.parent / "tools"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import rows                # noqa: E402  (first: BLAS settings)
import numpy as np         # noqa: E402
import hostlabel           # noqa: E402
import sizes               # noqa: E402

INF = float("inf")
VERSION = 1
TARGETS, UNITS = (1e-2, 1e-3, 1e-6), ("passes", "seconds")
KINDS = [(t, u, o) for t in range(3) for u in range(2) for o in range(2)]               # gap, unit, output (last iterate, average)
TUNE, MORE, CHECK, SEEDS = (0, 1), (2, 3, 4, 5, 6), tuple(range(20, 40)), tuple(range(10, 20))
AROUND, ARRIVALS, CONFIRM_MORE = 5, 16, 4                                              # of stage 3, as in adam_star.py
BUDGET, TUNING_SECONDS, LATE, EXTENSIONS, TABLE = 100.0, 300.0, 3.0, 4, 6e8
MAIN = ("pub_point_saga", "pub_point_sagaP", "pub_sdca", "pub_saga", "pub_sagaP", "pub_spdhg", "pub_spdhgP")
OTHERS = tuple(m for m in rows.METHODS if m not in MAIN)
EFFORT = ((10.0, {"level": 0, "keep": 8, "rounds": 6, "confirm": 3}), (100.0, {"level": 1, "keep": 5, "rounds": 4, "confirm": 2}), (INF, {"level": 2, "keep": 3, "rounds": 2, "confirm": 1}))          # by run_seconds
FIRST_ORDER = {"sag": "draws", "sag_ls": "draws"}                                      # the order kept by the reduced efforts, where it is not the permutations
SMALL_RIDGE = ("point_saga", "bs_point_saga", "spdhg", "spdhg_opt")                    # published step grows like 1/sqrt(ridge)
COLUMNS = ["passes", "loop_seconds", "relative_gap", "matrix_passes", "updates", "other_reads"]
G = {}                                                                                 # problem, copies of the data, shared limits: seen by the workers through fork


# ------------------------------------------------------------------ sizes
def visit_seconds(n, d, K, alg="saga", metric=0):
    """Rough seconds of one read / n (one core, double), for the plan and for EFFORT: overhead, one softmax or a row equation, numbers of W touched, memory traffic when the data leave the cache."""
    k = 1 if K == 2 else K
    c = rows.ops(1, d, K, {"alg": alg, "metric": metric}) / (k * d)
    out = 40.0 + (10.0 if alg in ("saga", "saga_half", "sag", "sag_ls", "svrg", "katyusha") else 60.0) * k ** 0.8 + 0.12 * c * k * d
    return 1e-9 * (out + (0.8 * d * (1 + metric) if 8.0 * n * d > 2e7 else 0.0) + (1.2 * k * d if alg == "point_saga" and 8.0 * n * k * d > 2e7 else 0.0))


def run_seconds(n, d, K):
    return 100 * n * visit_seconds(n, d, K)


def effort(n, d, K, name=None):
    s = run_seconds(n, d, K)
    k = next(i for i, (top, _) in enumerate(EFFORT) if s < top)
    return EFFORT[min(k, 1) if name in MAIN else k][1]


def left_out(n, d, K, name):
    """Why a name is not run on a task of these sizes; empty when it is run."""
    table = n * (1 if K == 2 else K) * d if "point_saga" in rows.METHODS[name]["algs"] else 0
    if table > TABLE:
        return f"not applicable: Point-SAGA keeps one point per row, {8e-9 * table:.0f} GB here (limit {8e-9 * TABLE:.1f} GB)"
    if name not in MAIN and rows.METHODS[name]["metric"] and effort(n, d, K)["level"] == 2:
        return "not applicable: on the largest tasks the methods outside the main table are run as published only, not in the metric of our method (cost)"
    return ""


def grid(name, n, d, K, small_ridge=False):
    m, e = rows.METHODS[name], effort(n, d, K, name)
    whole, out = e["level"] == 0 or (e["level"] == 1 and name in MAIN), []
    for alg in m["algs"]:
        lo, hi = rows.STEPS[alg]
        lo -= 3 if small_ridge and alg in SMALL_RIDGE else 0
        second = rows.SECOND.get(alg, (1.0,))
        for b in (1, 8) if whole and alg in rows.BY_EIGHT else (1,):
            for order in ("draws",) if alg in rows.OWN_LAW else ("passes", "draws") if whole else (FIRST_ORDER.get(alg, "passes"),):
                for k in range(lo - 2 * (b == 8), hi + 1 - 2 * (b == 8), 2 if e["level"] == 2 else 1):
                    out += [cfg(alg, order, b, 2.0 ** k, c, m["metric"]) for c in (second[::2] if e["level"] == 2 and len(second) > 4 else second)]
    return out


def cfg(alg, order, b, step, c2, metric, single=0):
    return {"alg": alg, "order": order, "b": int(b), "step": float(step), "c2": float(c2), "metric": int(metric), "single": int(single)}


def key(c):
    return json.dumps([c["alg"], c["order"], c["b"], round(float(np.log2(c["step"])), 3), round(float(np.log2(c["c2"])), 3), c["metric"], c["single"]])


def tried_steps(c, done):
    """the steps and the second constants tried with the other settings of c"""
    same = lambda x, *free: all(x[k] == c[k] for k in ("alg", "order", "b", "metric", "single", "step", "c2") if k not in free)
    return sorted({x["step"] for x in done if same(x, "step")}), sorted({x["c2"] for x in done if same(x, "c2")})


def beyond(c, done):
    """Extension of the grid from the best configuration c, when it is at the edge of what was tried."""
    out = []
    if c["alg"] == "sdca":
        return out
    steps, second = tried_steps(c, done)
    if c["step"] == steps[-1]:
        out += [dict(c, step=c["step"] * 2.0 ** k) for k in (1, 2, 3)]
    if c["step"] == steps[0]:
        out += [dict(c, step=c["step"] * 2.0 ** -k) for k in (1, 2, 3)]
    if len(second) > 1 and c["c2"] in (second[0], second[-1]):
        f = second[1] / second[0]
        out += [dict(c, c2=c["c2"] * (f if c["c2"] == second[-1] else 1 / f), step=c["step"] * s) for s in (0.5, 1.0, 2.0)]
    return out


def neighbours(c, unit):
    out = []
    if c["alg"] != "sdca":
        out += [dict(c, step=c["step"] * 2.0 ** e) for e in (0.5, -0.5, 1, -1)]
        out += [dict(c, c2=c["c2"] * f) for f in (2.0, 0.5)] if c["alg"] in rows.SECOND else []
    out += [dict(c, order="draws" if c["order"] == "passes" else "passes")] if c["alg"] not in rows.OWN_LAW else []
    if c["alg"] in rows.BY_EIGHT:
        out += [dict(c, b=9 - c["b"], step=c["step"] * (2.0 ** -e if c["b"] == 1 else 2.0 ** e)) for e in range(4)]
    return out + ([dict(c, single=1 - c["single"])] if unit else [])


# ------------------------------------------------------------------ in the workers
def view(c):
    k = (c["metric"], c["single"])
    if k not in G["views"]:
        G["views"][k] = rows.view(G["prob"], *k)
    return G["views"][k]


def charge(c):
    return float(c["metric"] or c["alg"] in rows.OWN_LAW)


def to_reads(value, u, o, c, pace):
    """reads that a cost allows (unit 1: seconds)"""
    return value if u == 0 or value == INF else charge(c) + max(0.0, value - pace[o][0]) / pace[o][1]


def cost(rec, t, u, o, c, pace):
    h = rec["hits"][t][o]
    return INF if h is None or (u == 0 and c["single"]) else h if u == 0 else pace[o][0] + (h - charge(c)) * pace[o][1]


def go(c, seed, caps):
    """One run, for the last iterate and the average together: reads to each gap, cut when every gap is reached (by one output, and a third more reads for the other) or its cap is passed."""
    hits, end = [[None, None] for _ in TARGETS], [0.0]

    def enough(points):
        r, _, one, two, _ = points[-1]
        end[0] = r
        for t, g in enumerate(TARGETS):
            for o, v in enumerate((one, two)):
                if hits[t][o] is None and v <= g:
                    hits[t][o] = round(r, 4)
        first = [min([h for h in H if h is not None], default=None) for H in hits]
        return all(None not in H or (f is not None and r > 4 * f / 3 + 1) or r > cap for H, f, cap in zip(hits, first, caps))
    points = rows.curve(G["prob"], c, seed, stop=TARGETS[-1], limit=G["budget"], view=view(c), memory=memory_of(c), seconds=TUNING_SECONDS, give_up=enough)
    q = points[-1] if points else [0.0, 0.0, INF, INF, 0]
    whole = not points or not np.isfinite(q[2]) or (q[2] > 10 and q[0] >= 2) or q[1] > TUNING_SECONDS or q[0] >= G["budget"] - 1.01
    low = [float(np.nanmin([min(p[k], 1e9) for p in points] + [1e9])) for k in (2, 3)]
    return {"hits": hits, "end": INF if whole else round(q[0], 4), "low": low}


def memory_of(c):
    """The arrays of a run, kept from one run to the next (a large table is not allocated each time)."""
    k = (c["alg"] == "point_saga", c["single"])
    if k not in G["memory"]:
        G["memory"][k] = rows.Memory(G["prob"], dict(rows.DEF, alg=c["alg"], single=c["single"]))
    G["memory"][k].clear()
    return G["memory"][k]


def first(job):
    """Stage 1 of one configuration: the seeds of TUNE one after the other; at each gap, unit and output the sum of the costs must stay below len(TUNE) times the KEEP-th best mean."""
    k, c, pace = job
    recs, spent = {}, {x: 0.0 for x in KINDS}
    for s in TUNE:
        kth, caps = list(G["kth"]), [0.0] * len(TARGETS)
        for (t, u, o), z in spent.items():
            caps[t] = max(caps[t], to_reads(len(TUNE) * kth[2 * t + u] - z, u, o, c, pace) if z < INF and not (u == 0 and c["single"]) else 0.0)
        if max(caps) <= 0:
            break
        recs[s] = go(c, s, caps)
        spent = {x: z + cost(recs[s], *x, c, pace) for x, z in spent.items()}
    return k, recs


def race(job):
    """Stage 2 of one configuration for the gaps of `at`: the seven seeds, against the best medians known so far (shared). Returns the runs."""
    k, c, pace, recs, at = job
    recs = {int(s): r for s, r in recs.items()}
    kinds = [x for x in KINDS if x[0] in at and not (x[1] == 0 and c["single"])]
    late = lambda s, x: s in recs and (cost(recs[s], *x, c, pace) if recs[s]["hits"][x[0]][x[2]] is not None else INF if recs[s]["end"] == INF else
                                       (recs[s]["end"] if x[1] == 0 else pace[x[2]][0] + (recs[s]["end"] - charge(c)) * pace[x[2]][1])) > G["best"][2 * x[0] + x[1]]
    for wide in (1.0, LATE):
        for s in TUNE + MORE:
            alive = [x for x in kinds if sum(late(q, x) for q in TUNE + MORE) < 4]
            if not alive:
                return k, recs
            caps = [0.0] * len(TARGETS)
            for t, u, o in alive:
                if s not in recs or recs[s]["hits"][t][o] is None:
                    caps[t] = max(caps[t], min(G["budget"], to_reads(wide * G["best"][2 * t + u], u, o, c, pace)))
            if max(caps) > (recs[s]["end"] if s in recs else 0.0):
                recs[s] = go(c, s, [max(x, recs[s]["end"] if s in recs and recs[s]["end"] < INF else 0.0) for x in caps])
    for x in kinds:
        v = [cost(recs[s], *x, c, pace) for s in TUNE + MORE]
        if max(v) < INF:
            with G["best"].get_lock():
                G["best"][2 * x[0] + x[1]] = min(G["best"][2 * x[0] + x[1]], float(np.median(v)))
    return k, recs


def again(job):
    """Stage 3 of one configuration: the seeds of CHECK, each run up to `caps` (reads, one for each gap)."""
    k, c, recs, caps = job
    for s in CHECK:
        if s not in recs or any(x > recs[s]["end"] and None in h for x, h in zip(caps, recs[s]["hits"])):
            recs[s] = go(c, s, caps)
    return k, recs


def report(job):
    """One reporting run, down to `stop`."""
    c, seed, stop, seconds = job
    col = 3 if c["out"] else 2
    P = rows.curve(G["prob"], c, seed, stop=0.0, limit=G["budget"], view=view(c), memory=memory_of(c), seconds=seconds, give_up=lambda q: q[-1][col] <= stop)
    z = charge(c)
    snap = {"svrg": c["c2"], "katyusha": 1.0}.get(c["alg"])                               # updates: visits / b; of the gradients counted, the full ones are not visits
    pts = [[round(p[0] - z, 6), float(f"{p[1]:.4g}"), float(f"{p[col]:.6g}"), 0.0, round((p[4] if snap is None else max(0.0, p[4] - G["prob"].n) / (1 + snap)) / c["b"], 1), z] for p in P]
    g, status = P[-1][col], "budget"
    if g <= stop:
        status = f"stopped: reached {stop:g}"
    elif not np.isfinite(g) or g > 10:
        status, pts = "stopped: diverged", [p for p in pts if np.isfinite(p[2])]
    elif P[-1][1] > seconds:
        status = "stopped: time"
    return {"seed": seed, "status": status, "points": pts}


# ------------------------------------------------------------------ in the main process
def measure(prob, c, paces):
    """[(set-up seconds, seconds per read) without and with the running average] of the version of the loops that c uses; median of three; visits only, and one full gradient apart for the loopless methods."""
    k = (c["alg"], c["b"], c["metric"], c["single"])
    if k not in paces:
        paces[k], repeats, clock = [], 1 if prob.n * prob.d * prob.K > 1e8 else 3, time.perf_counter
        for out in (0, 1):
            o, z, v, f = dict(c, out=out, c2=1.0, step=1.0, order="draws" if c["alg"] in rows.OWN_LAW else "passes"), [], [], [0.0]
            M = rows.Memory(prob, dict(rows.DEF, **o), copies=True)
            for q in range(repeats):
                M.clear()
                r = rows.Run(prob, o, q, average=bool(out), memory=M)
                z.append(r.setup)
                if r.a.snap:
                    t = clock()
                    r.lib.start(rows.C.byref(r.a))
                    f.append(clock() - t)
                    z[-1] -= f[-1]
                r.a.snap, at = 0.0, int(r.a.grads)
                probe = max(200, prob.n // 20)
                t = clock()
                e = (r.go([at + probe])[0] - t) / probe
                more = int(np.clip(3e-3 / e, 200, 3 * prob.n))
                t = clock()
                v.append((r.go([int(r.a.grads) + more])[0] - t) / more)
            paces[k].append((float(np.median(z)), float(np.median(v)) * prob.n, float(np.median(f[1:] or f))))
    full = {"svrg": c["c2"], "katyusha": 1.0}.get(c["alg"], 0.0)                          # full gradients per pass of visits
    return [(z, (v + full * f) / (1 + full)) for z, v, f in paces[k]]


class Work:
    """Finished runs of a cell, one JSON line each, so that a job that was cut goes on where it stopped."""

    def __init__(self, path):
        self.path, self.done, self.keep = path, {}, []
        if path.exists():
            for text in path.read_text().splitlines():
                try:
                    k, recs = json.loads(text)
                    self.done[k] = {int(s): r for s, r in recs.items()}
                except ValueError:                                                         # a line cut in the middle
                    pass
        self.last = time.time()

    def add(self, k, recs, now=False):
        self.done[k] = recs
        self.keep.append(json.dumps([k, recs]))
        if now or time.time() - self.last > 20:
            with open(self.path, "a") as f:
                f.write("\n".join(self.keep) + "\n")
            self.keep, self.last = [], time.time()

    def clear(self):
        if self.path.exists():
            self.path.unlink()


def tune(prob, name, small, pool, work, paces):
    """{(gap, unit): (seeds absent and median of the choice, configuration with its output, pace, steps tried)}, what was done, all the runs"""
    e, C, P, R, told = effort(prob.n, prob.d, prob.K, name), {}, {}, {}, {"grid": 0, "extensions": 0, "rounds": 0}
    G["kth"][:], G["best"][:] = [INF] * 6, [INF] * 6

    def add(L):
        new = []
        for c in L:
            k = key(c)
            if k not in C and 2.0 ** -20 < c["step"] < 2.0 ** 24:
                C[k], P[k] = c, measure(prob, c, paces)
                new.append(k)
        return new

    def stage1(keys):
        means = [[] for _ in range(6)]
        for k in [k for k in R if k not in keys] + [None]:
            for i in range(6) if k else ():
                means[i].append(mean(k, i // 2, i % 2))
        jobs = []
        for k in keys:
            old = work.done.get(k)
            if old and all(s in old for s in TUNE):
                R[k] = old
                for i in range(6):
                    means[i].append(mean(k, i // 2, i % 2))
            else:
                jobs.append((k, C[k], P[k]))
        show = lambda: G["kth"].__setitem__(slice(None), [sorted(m)[e["keep"] - 1] if len(m) >= e["keep"] else INF for m in means])
        show()
        for k, recs in pool.imap_unordered(first, jobs, chunksize=1):
            R[k] = recs
            work.add(k, recs)
            for i in range(6):
                means[i].append(mean(k, i // 2, i % 2))
            show()

    def mean(k, t, u):
        v = [np.mean([cost(R[k][s], t, u, o, C[k], P[k]) if s in R[k] else INF for s in TUNE]) for o in (0, 1)]
        return float(min(v))

    def low(k, o):
        return float(np.mean([np.log(max(r["low"][o], 1e-300)) for r in R[k].values()])) if R[k] else INF

    def ranked(t, u):
        return sorted((k for k in R if not (u == 0 and C[k]["single"])), key=lambda k: (mean(k, t, u), min(low(k, 0), low(k, 1))))

    def score(k, t, u, o):
        v = [cost(R[k][s], t, u, o, C[k], P[k]) if s in R[k] else INF for s in TUNE + MORE]
        return sum(x == INF for x in v), float(np.median(v)), low(k, o)

    def winner(t, u):
        return min((score(k, t, u, o), k, o) for k in R for o in (0, 1) if not (u == 0 and C[k]["single"]))

    new = add(grid(name, prob.n, prob.d, prob.K, small))
    told["grid"] = len(new)
    while new:
        stage1(new)
        if told["extensions"] == EXTENSIONS:
            break
        new = add([x for t in range(3) for u in range(2) for x in beyond(C[ranked(t, u)[0]], C.values())])
        told["extensions"] += bool(new)

    def stage2(at):                                                                       # {key: gaps for which it competes}
        order = sorted(at, key=lambda k: min(mean(k, t, 0) for t in at[k]) if k in R else INF)
        for k, recs in pool.imap_unordered(race, [(k, C[k], P[k], R.get(k, {}) or work.done.get(k, {}), at[k]) for k in order], chunksize=1):
            R[k] = recs
            work.add(k, recs)
    at = {}
    for t in range(3):
        for u in range(2):
            for k in ranked(t, u)[:e["keep"]]:
                at.setdefault(k, set()).add(t)
    stage2(at)
    for _ in range(e["rounds"]):
        before, at = {(t, u): winner(t, u)[1:] for t in range(3) for u in range(2)}, {}
        for (t, u), (k, o) in before.items():
            L = neighbours(C[k], u)
            add(L)
            for x in map(key, L):
                if x in C and not (x in R and all(s in R[x] for s in TUNE + MORE)) and (x, t) not in told.setdefault("raced", set()):
                    told["raced"].add((x, t))
                    at.setdefault(x, set()).add(t)
        if not at:
            break
        stage2(at)
        told["rounds"] += 1
        if before == {(t, u): winner(t, u)[1:] for t in range(3) for u in range(2)}:
            break
    told.pop("raced", None)
    early, sure = {(t, u): winner(t, u) for t in range(3) for u in range(2)}, {(t, u): [] for t in range(3) for u in range(2)}
    rest = {(t, u): sorted(x for k in R for o in (0, 1) if not (u == 0 and C[k]["single"]) for x in [(score(k, t, u, o), k, o)] if x[0][0] == 0) for t, u in early}
    for r in range(CONFIRM_MORE * e["confirm"]):                                          # stage 3
        best = {x: L[0][1] if L and L[0][0] == 0 else INF for x, L in sure.items()}       # of the confirmed ones
        now = {x: L[:AROUND] for x, L in rest.items() if L and L[0][0][1] < best[x] and (r < e["confirm"] or best[x] == INF)}
        if not now:
            break
        caps = {}
        for (t, u), L in now.items():
            rest[(t, u)] = rest[(t, u)][AROUND:]
            for (_, m, _), k, o in L:
                v = caps.setdefault(k, [0.0] * len(TARGETS))
                v[t] = max(v[t], min(G["budget"], LATE * to_reads(m, u, o, C[k], P[k])))
        for k, recs in pool.imap_unordered(again, [(k, C[k], R[k], v) for k, v in caps.items()], chunksize=1):
            R[k] = recs
            work.add(k, recs)
        for (t, u), L in now.items():
            for _, k, o in L:
                v = [cost(R[k][s], t, u, o, C[k], P[k]) for s in CHECK]
                absent = sum(x == INF for x in v)
                sure[(t, u)].append((max(0, absent - len(CHECK) + ARRIVALS), float(np.median(v)), absent, k, o))
            sure[(t, u)].sort()
    work.add("", {}, now=True)
    final, told["confirmation_changes"] = {}, sum(bool(L) and L[0][3:] != early[x][1:] for x, L in sure.items())
    for x, (s, k, o) in early.items():                                                    # x: (gap, unit); nobody arrives on the seven seeds: no stage 3
        seven, out = s[1], {"absent": s[0], "median": s[1], "seeds": len(TUNE + MORE)}
        if sure[x]:
            (_, m, absent, k, o), out = sure[x][0], {}
            out = {"absent": absent, "median": m, "seeds": len(CHECK)}
        out = dict(out, median=out["median"] if out["median"] < INF else None, first_median=seven if seven < INF else None)
        final[x] = out, dict(C[k], out=o), P[k][o], tried_steps(C[k], C.values())
    return final, dict(told, configurations=len(C), tuning_runs=sum(len(r) for r in R.values())), [[C[k], {s: [r["hits"], r["end"], [float(f"{x:.3g}") for x in r["low"]]] for s, r in recs.items()}] for k, recs in R.items()]


def head(prob, lam, name):
    return {"problem": prob.name, "suite": prob.suite, "lam_name": lam, "lam": prob.lam, "method": name, "track": "tuned", "n": prob.n, "d": prob.d, "K": prob.K}


def finished(path, name, lam):
    """the methods that have their lines for this problem"""
    return {r["method"] for r in map(json.loads, path.read_text().splitlines()) if r["problem"] == name and r["lam_name"] == lam} if path.exists() else set()


def cell(prob, lam, methods, out, workers, tail=""):
    """All the lines of `methods` on one problem. out: folder of the suite; tail: end of the file names (one per job)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"rivals{tail}.jsonl"
    todo = [m for m in methods if m not in finished(path, prob.name, lam)]
    if not todo:
        return print(f"{prob.name} {lam}: already done", flush=True)
    k = 1 if prob.K == 2 else prob.K
    G.clear()
    G.update(prob=prob, budget=BUDGET, views={(0, 0): rows.view(prob)}, memory={}, kth=mp.Array("d", [INF] * 6), best=mp.Array("d", [INF] * 6))
    if any(rows.METHODS[m]["metric"] for m in todo):
        G["views"][(1, 0)] = rows.view(prob, 1)
    paces, limit = {}, sizes.run_limit(prob.n, prob.d, prob.K, getattr(prob, "b", 128), prob._X.nnz if prob.sparse else None)
    for name in todo:
        t0, table, text = time.time(), prob.n * k * prob.d if "point_saga" in rows.METHODS[name]["algs"] else 0, left_out(prob.n, prob.d, prob.K, name)
        lines = []
        base = dict(head(prob, lam, name), version=VERSION)
        if text:
            lines = [dict(base, choice={"target": g, "unit": u}, error=text) for g in TARGETS for u in UNITS]
            append(path, lines)
            print(f"{prob.name} {lam} {name}: {text}", flush=True)
            continue
        w = max(1, min(workers, int(2.4e9 / max(table, 1))))                               # at most 19 GB of tables
        work = Work(out / f".{name}{tail}.{prob.name}.{lam}.work")
        G["memory"].clear()
        with mp.get_context("fork").Pool(w) as pool:
            final, told, runs = tune(prob, name, lam == "ill" or prob.lam * prob.n < 0.5, pool, work, paces)
            t1, need = time.time(), {}
            for (t, u), (_, c, _, _) in final.items():
                s = json.dumps(c)
                need[s] = min(need.get(s, 1.0), TARGETS[t])
            jobs = [(json.loads(s), seed, stop, limit) for s, stop in need.items() for seed in SEEDS]
            done = {}
            for j, r in zip(jobs, pool.imap(report, jobs, chunksize=1)):
                done.setdefault(json.dumps(j[0]), []).append(r)
        for (t, u), (score, c, pace, tried) in final.items():
            rs = [cut(r, TARGETS[t]) if name in MAIN else short(cut(r, TARGETS[t])) for r in done[json.dumps(c)]]
            edge = [w for w, x, L in (("step", c["step"], tried[0]), ("c2", c["c2"], tried[1])) if len(L) > 1 and x in (L[0], L[-1])]
            lines.append(dict(base, b=c["b"], choice={"target": TARGETS[t], "unit": UNITS[u]}, cfg=c, budget_passes=BUDGET, point_columns=COLUMNS, arithmetic_per_pass=rows.ops(prob.n, prob.d, prob.K, c),
                              seconds_per_pass=float(f"{pace[1]:.4g}"), setup_seconds=float(f"{pace[0]:.4g}"), summary=summary(rs, TARGETS[t]), tuning=dict(told, **score, edge=edge,
                              seconds=round(t1 - t0, 1)), runs=rs, node=hostlabel.label(), cpu=hostlabel.cpu()))
        with open(out / f"rivals{tail}.tuning.gz", "ab") as f:
            f.write(gzip.compress((json.dumps({"problem": prob.name, "lam_name": lam, "method": name, "targets": TARGETS, "runs": runs}, separators=(",", ":")) + "\n").encode()))
        append(path, lines)
        work.clear()
        print(f"{prob.name} {lam} {name}: {told['configurations']} configurations, {told['tuning_runs']} tuning runs, {t1 - t0:.1f} s, reporting {time.time() - t1:.1f} s, {w} processes", flush=True)
        for x in lines:
            print("   ", describe(x), flush=True)


def append(path, lines):
    """One write per method, so that a cut job leaves whole cells or nothing."""
    with open(path, "a") as f:
        f.write("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines))


def cut(r, target):
    """The run up to the first checkpoint at or below the target."""
    k = next((i for i, p in enumerate(r["points"]) if p[2] <= target), None)
    return r if k is None else {"seed": r["seed"], "status": f"stopped: reached {target:g}", "points": r["points"][:k + 1]}


def short(r):
    """The first checkpoint at or below each gap, and the last one"""
    q = r["points"]
    keep = {next((i for i, p in enumerate(q) if p[2] <= g), len(q) - 1) for g in TARGETS} | {len(q) - 1} if q else ()
    return dict(r, points=[q[i] for i in sorted(keep)])


def summary(runs, target):
    h = [next((p[0] + p[5] for p in r["points"] if p[2] <= target), INF) for r in runs]
    k = sum(x < INF for x in h)
    return {"reached": k, "reads": float(np.median(h)) if k >= 6 else None}


def describe(x):
    if "error" in x:
        return f"{x['method']} {x['choice']['target']:g} {x['choice']['unit']}: {x['error']}"
    c, s = x["cfg"], x["summary"]
    return (f"{x['choice']['target']:<6g} {x['choice']['unit']:8s} {s['reached']:2d}/10 " + (f"{s['reads']:6.2f} reads" if s["reads"] is not None else "   -  reads") +
            f"   {c['alg']}, {c['order']}, {c['b']} row(s), step 2^{np.log2(c['step']):g}" + (f", c2 2^{np.log2(c['c2']):g}" if c["alg"] in rows.SECOND else "") + (", average" if c["out"] else "") + (", single" if c["single"] else "") +
            f", {1e3 * x['seconds_per_pass']:.3g} ms per read" + (f"   EDGE {x['tuning']['edge']}" if x["tuning"]["edge"] else ""))


# ------------------------------------------------------------------ estimates and commands
WORK = {"point_saga": 18e3, "sdca": 25e3, "saga": 34e3, "bs_point_saga": 27e3, "sag_ls": 19e3, "sag": 48e3, "svrg": 56e3, "katyusha": 51e3, "spdhg": 22e3, "da_spdhg": 30e3, "isgd": 48e3}
#         tuning and reports of one name, in row steps / n (evaluations counted apart, processes that wait at the end of a round included): measured on cc18_14952 and cc18_2074, 8 processes, the three efforts;
#         times what the loops lose against `visit_seconds` on larger sizes (up to 3,072 columns, 100 classes; at most 1.4)
WORK_LEVEL = {0: 1.0, 1: 0.7, 2: 0.6}


def look_seconds(n, d, K):
    """Rough seconds of the objective at both iterates, divided by n."""
    k = 1 if K == 2 else K
    return 1e-9 * (30 + 12 * k + 0.12 * k * d)


def estimate(n, d, K, name):
    """Core-seconds of one name on a task with 8 processes, from its sizes."""
    m = rows.METHODS[name]
    if left_out(n, d, K, name):
        return 0.0
    reads = WORK[m["algs"][0]] * WORK_LEVEL[effort(n, d, K, name)["level"]]
    return reads * n * (visit_seconds(n, d, K, m["algs"][0], m["metric"]) + 1.5 * look_seconds(n, d, K)) + 8


def expand(text):
    return list({"main": MAIN, "others": OTHERS, "all": MAIN + OTHERS}.get(text) or text.split(","))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("run", "cost", "show"))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--names", nargs="+", default=[])
    ap.add_argument("--lam", default="main")
    ap.add_argument("--methods", default="main", help="main, others, all, or names separated by commas")
    ap.add_argument("--out", default=str(ROOT / "adam" / "results" / "recognized"))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--tail", default="")
    a = ap.parse_args()
    methods = expand(a.methods)
    if a.command == "show":
        for f in a.files:
            for x in map(json.loads, Path(f).read_text().splitlines()):
                print(f"{x['problem']:14s} {x['lam_name']:5s} {x['method']:18s} {describe(x)}")
        return 0
    import adam_star
    names = adam_star.expand(a.names)
    if a.command == "cost":
        total = 0.0
        for x in sorted(names, key=lambda x: -sum(estimate(*adam_star.sizes(x), m) for m in methods)):
            z = [estimate(*adam_star.sizes(x), m) for m in methods]
            total += sum(z)
            print(f"{x:16s} {adam_star.sizes(x)} level {effort(*adam_star.sizes(x))['level']}  {sum(z) / 3600:7.2f} core-hours   largest {methods[int(np.argmax(z))]} {max(z) / 3600:.2f}")
        print(f"total {total / 3600:.1f} core-hours")
        return 0
    for x in names:
        cell(adam_star.get_problem(x, a.lam), a.lam, methods, Path(a.out) / adam_star.suite_name(x), a.workers or len(os.sched_getaffinity(0)), a.tail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
