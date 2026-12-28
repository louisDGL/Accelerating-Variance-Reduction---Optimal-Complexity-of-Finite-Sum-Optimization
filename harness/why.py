"""What limits a method on a task: noise or slow progress, and in which directions?

Five runs with different seeds are followed on one task. Near the minimum the gap is a sum over the directions of the Hessian, 1/2 x curvature x (distance)^2, and
each term splits into what is common to all the seeds (progress that is too slow) and what differs between them (noise). The split is exact for a quadratic
function; the line "the split explains" says how far it holds here."""
import math
import statistics
import sys

import numpy as np

import engine
import judge
from judge import INF, number

SEEDS, MOST, USUAL = (0, 1, 2, 3, 4), 2500, 800             # unknowns: beyond MOST no split, up to USUAL a few seconds
BANDS = ((1e4, "above 10,000 x ridge"), (1e3, "1,000 to 10,000"), (1e2, "100 to 1,000"), (1e1, "10 to 100"), (0.0, "below 10 x ridge"))
SHOWN = (0.5, 1, 2, 4, 8, 15, 33, 58, 100)


def hessian(p, W):
    """Hessian of a linear task at W, in the basis (class, column)."""
    X = p._X if not p.sparse else np.asarray(p._X.todense())
    P = engine.core.softmax_rows(X @ W.T)
    H = np.zeros((p.K, p.d, p.K, p.d))
    for a in range(p.K):
        for c in range(a, p.K):
            w = P[:, a] * (float(a == c) - P[:, c]) / p.n
            H[a, :, c, :] = (X * w[:, None]).T @ X
            H[c, :, a, :] = H[a, :, c, :].T
    H = H.reshape(p.K * p.d, -1)
    H[np.diag_indices(len(H))] += p.lam
    return H


def worst(record):
    """The task of a record on which the method is furthest behind tuned Adam, among those that are small enough for a quick split."""
    small = [t for t in record["tasks"] if judge.opponents()[t]["K"] * judge.opponents()[t]["d"] <= USUAL]
    s = judge.against(record, "adam", 1e-3, tasks=small)
    return max(s["rows"], key=judge._charged)["problem"] if s else "cc18_3902"


def pick(method, lam):
    """The worst quick task of this version of the method, else a usual one."""
    import lab
    got = [r for r in lab.records("quick", lam) if r["sha"] == method.sha]
    return worst(got[-1]) if got else "cc18_3902"


def named(task):
    """A task by its name (cc18_11) or by its title (phoneme). The guard's tasks are not shown."""
    B, title = judge.opponents(), str(task).lower()
    if task not in B:
        task = next((t for t, z in B.items() if z["title"].lower() == title), task)
    if task in judge.sets()["guard"]:
        raise ValueError(f"{task} belongs to the guard: nothing is shown on its tasks (README.md, How not to fool yourself)")
    return task


def at(points, reads):
    """Index of the last checkpoint at or before so many reads."""
    return max((i for i, q in enumerate(points) if q[0] <= reads + 1e-9), default=None)


def frozen(runs, W):
    """The pass after which the weights hardly move any more (a thousandth of what is left to the minimum) in the first half of the runs, far from the minimum: the steps have vanished. None when
    they do move."""
    since = []
    for r in runs:
        last, end = r["kept"][-1][1], r["kept"][-1][0]
        left = np.linalg.norm(last - W)
        still = [x for x, w in r["kept"] if np.linalg.norm(w - last) > 1e-3 * left]
        since.append((still[-1] if still else 0.0) / end if r["status"] != "arrived" else 1.0)
    at = statistics.median(since)
    return at * statistics.median(r["kept"][-1][0] for r in runs) if at < 0.5 else None


def split(p, runs, W):
    """{reads: (gap, share explained, {band: (slow, noise)})} at the reads of SHOWN that all the runs have."""
    e, V = np.linalg.eigh(hessian(p, W))
    out, scale = {}, p.f0 - p.fref
    for reads in SHOWN:
        ws, gaps = [], []
        for r in runs:
            k = [w for x, w in r["kept"] if x <= reads + 1e-9]
            i = at(r["points"], reads)
            if not k or i is None or r["points"][-1][0] < reads - 1 and r["status"] != "arrived":
                break
            ws.append(k[-1])
            gaps.append(r["points"][i][2])
        if len(ws) < len(runs) or not np.isfinite(gaps).all() or min(gaps) <= 0:
            continue
        C = np.array([(w - W).ravel() @ V for w in ws])                       # one line per seed, one column per direction
        m = len(ws)
        noise = C.var(axis=0, ddof=1)
        slow = np.maximum(0.0, C.mean(axis=0) ** 2 - noise / m)                # the square of the common part, without the noise left in the mean
        bands, high = {}, INF
        for low, name in BANDS:
            j = (e / p.lam >= low) & (e / p.lam < high)
            bands[name] = tuple(float((0.5 * e[j] * x[j]).sum() / scale) for x in (slow, noise))
            high = low
        total = sum(map(sum, bands.values()))
        out[reads] = (statistics.mean(gaps), total / statistics.mean(gaps), bands)
    return out, e


def _made(task):
    import made
    z = dict(made.FIELDS)
    z.update({k: type(made.FIELDS[k])(float(v)) for k, _, v in (x.partition("=") for x in task.partition(":")[2].split(","))})
    return made._reference(tuple(sorted(z.items())))[2]


def main(method, task=None, lam="main", picture=""):
    task = named(task or pick(method, lam))
    p = engine.load(task, lam)
    z = judge.opponents().get(task, {})
    print(f"{method.label} on {task} {z.get('title', '')}: n = {p.n}, d = {p.d}, K = {p.K}, {len(SEEDS)} seeds\n")
    big = p.K * p.d > MOST
    runs = engine.evaluate(method, [task], SEEDS, lam, limit=25.0, pace=False, workers=len(SEEDS), keep=not big)[task]["runs"]
    if bad := next((r for r in runs if r["status"] == "error"), None):
        sys.exit("ERROR " + bad["error"])
    mine = judge.shown(judge.curve(runs))
    curves = {"mine": mine, **{name: judge.shown(z.get(lam, {}).get("curve", {}).get(k, []), k) for k, name in (("adam", "tuned Adam"), ("ramp", "Ramp"))}}
    if picture:
        import picture as draw
        draw.curves(method.label, [(draw.title(task, z), curves)], picture)
    reads = [r for r in SHOWN if any(r in c for c in curves.values())]
    print("smallest gap so far, by number of passes (Adam: tuned on this task for the gap 1e-6)\n" + " " * 14 + "".join(f"{r:>9g}" for r in reads))
    for name, c in curves.items():
        if c:                                           # after its end (the target of tuned Adam, the floor of the others) a run has nothing more to show
            print(f"  {name:12}" + "".join(f"{c[r]:>9.1e}" if r in c else f"{'.':>9}" for r in reads))
    notes = {}
    for r in runs[:1]:
        for x, d in r["notes"]:
            for k, v in d.items():
                notes.setdefault(k, []).append((x, v))
    for k, v in notes.items():
        print(f"  {k[:12]:12}" + "".join(f"{next((b for a, b in reversed(v) if a <= r + 1e-9), math.nan):>9.2g}" for r in reads) + "   (rec.log, first seed)")
    diverged = [r for r in runs if r["status"] == "diverged"]
    if diverged:
        q = diverged[0]["points"][-1]
        return print(f"\n{len(diverged)} of {len(runs)} runs diverge, the first at {q[0]:.3g} passes: the steps are too long there. A shorter step, a bound on it, or a check of the progress.")
    if big:
        return print(f"\nMore than {MOST} unknowns: no split by curvature. Choose a smaller task (python3 harness/lab.py tasks).")
    W = engine.optimum(task, lam) if not task.startswith("made:") else _made(task)
    S, e = split(p, runs, W)
    if not S:
        return print("\nThe runs stopped too early for a split.")
    print(f"\nWhat the remaining gap is made of (curvatures of the Hessian at the minimum, from {e[0] / p.lam:.3g} to {e[-1] / p.lam:.3g} times the ridge)")
    print(f"  {'curvature':22}{'directions':>11}" + "".join(f"{'pass ' + format(r, 'g'):>16}" for r in S) + f"\n  {'':33}" + f"{'slow   noise':>16}" * len(S))
    high = INF
    for low, name in BANDS:
        k = int(((e / p.lam >= low) & (e / p.lam < high)).sum())
        high = low
        if k:
            print(f"  {name:22}{k:>11}" + "".join(f"{100 * S[r][2][name][0] / _sum(S[r]):>8.0f}%{100 * S[r][2][name][1] / _sum(S[r]):>6.0f}%" for r in S))
    print(f"  {'the split explains, of the gap':33}" + "".join(f"{100 * S[r][1]:>15.0f}%" for r in S))
    print("  In each column the parts, slow and noise together, add up to 100 % of what the split explains. It explains the whole gap where the function is quadratic: near the minimum.")
    print("\n" + verdict(S, curves, e, frozen(runs, W)))


def _sum(s):
    return max(sum(map(sum, s[2].values())), 1e-300)


def verdict(S, curves, e, still=None):
    """The conclusion in words, from the last split that is trustworthy (the quadratic picture explains 60 to 160 % of the gap; with reservation from 30 to 300 %). still: the pass after which the weights do not move."""
    good = [r for r in S if 0.6 < S[r][1] < 1.6] or [r for r in S if 0.3 < S[r][1] < 3][-1:]
    r = (good or list(S))[-1]
    gap, _, bands = S[r]
    if still is not None:
        return (f"The steps have vanished: after pass {max(still, 0.05):.2g} the weights hardly move, and the gap stays at {min(curves['mine'].values()):.1e}. The seeds have stopped at different places, so the table"
                " shows where they stopped, not what slows them down. Look at the rule that shortens the step: it does so too early, or without an end.")
    if not good:
        return (f"No conclusion: at pass {r:g} the split explains {100 * S[r][1]:.0f} % of the gap, because the runs are still far from the minimum, where the function is not quadratic. "
                "Look at the curves, or at an easier task.")
    total = _sum(S[r])
    slow = sum(b[0] for b in bands.values()) / total
    kind, j = ("slow progress", 0) if slow >= 0.5 else ("noise", 1)
    name, part = max(((k, b[j] / total) for k, b in bands.items()), key=lambda x: x[1])
    lines = [f"With reservation, because the split explains {100 * S[r][1]:.0f} % of the gap: the function is not quadratic that far from the minimum." ] if not 0.6 < S[r][1] < 1.6 else []
    lines += [f"At pass {r:g} the gap is {gap:.1e}: {100 * (slow if j == 0 else 1 - slow):.0f} % of it is {kind}, {'most of it' if part > 0.5 * (slow if j == 0 else 1 - slow) else 'the largest part'} ({100 * part:.0f} % of the gap) in directions of curvature {name}."]
    low = next(x for x, y in BANDS if y == name)                                           # where the band lies between the smallest and the largest curvature, on a logarithmic scale
    high = min([x for x, _ in BANDS if x > low], default=e[-1] / e[0])
    place = math.log(math.sqrt(max(low, 1.0) * min(high, e[-1] / e[0]))) / max(math.log(e[-1] / e[0]), 1e-9)
    if j == 1:
        lines.append("Noise: the seeds end in different places. What removes it: steps that decrease, an average of the iterates, or an estimator whose noise vanishes at the minimum (a table of residuals, "
                     "a snapshot)." + (" It sits in the steep directions, where the step is long for the curvature." if place > 2 / 3 else
                                       " It sits in the flat directions: a metric that enlarges the steps there also enlarges their noise." if place < 1 / 3 else " It sits in the middle of the spectrum."))
    else:
        lines.append("Slow progress: all the seeds lag at the same place, so less noise would not help. " + ("The step does not suit the steep directions themselves: too short (a longer one, a warm-up that ends sooner), or so long that it overshoots them. A sweep of the step tells which." if place > 2 / 3 else
                     f"The {'flat' if place < 1 / 3 else 'middle'} directions need longer steps than the steep ones allow: momentum or acceleration, a metric (column scales, curvature estimates), or the implicit form of the step."))
    m, last = curves["mine"], max(curves["mine"])
    half = [x for x in m if x >= last / 2]
    if len(half) > 1 and last > 20 and m[last] > 0:
        f = (m[half[0]] / m[last]) ** (1 / (last - half[0]))
        lines.append(f"In the second half of the run the gap is divided by {f:.3g} at each pass" + (": it is stuck." if f < 1.01 else "."))
    return "\n".join(lines)
