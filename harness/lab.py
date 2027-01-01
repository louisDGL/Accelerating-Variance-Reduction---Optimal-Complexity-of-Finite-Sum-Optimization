#!/usr/bin/env python3
"""One command to invent, measure and judge a new optimization method. The guide is README.md.

    python3 harness/lab.py new my_idea                 a method file to fill in, ideas/my_idea.py
    python3 harness/lab.py try my_idea                 eight small tasks, three seeds, less than a minute: is it worth going on?
    python3 harness/lab.py why my_idea [TASK]          what limits it on a task: noise, flat directions, steps
    python3 harness/lab.py sweep my_idea lr=0.01,0.1   several values of a setting, with the part that luck plays in the choice
    python3 harness/lab.py score my_idea               the 41 development tasks, ten seeds
    python3 harness/lab.py compare my_idea other       two scored methods, task by task
    python3 harness/lab.py board                       every method scored so far, and the published ones
    python3 harness/lab.py check my_idea               honest counts, same seed same run, difficult data
    python3 harness/lab.py laws my_idea                how its cost grows with the conditioning and with n, on made-up problems
    python3 harness/lab.py nets my_idea                five small neural networks: a first look beyond linear models
    python3 harness/lab.py guard my_idea --why TEXT    yes or no on twenty tasks kept apart; each question costs something
    python3 harness/lab.py journal                     what was run, when, and why"""
import argparse
import datetime
import fcntl
import gzip
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine              # noqa: E402  (first: number of threads)
import judge               # noqa: E402
from judge import INF, number  # noqa: E402

RESULTS = Path(os.environ.get("HARNESS_RESULTS") or HERE / "results")
SEEDS = {"quick": (0, 1, 2), "dev": tuple(range(10, 20)), "guard": tuple(range(10, 20)), "large": (10, 11, 12)}
GUARD_LEVEL = 0.05


# ------------------------------------------------------------------ running and storing
def allowed(minutes):
    m = engine.machine()
    if m:
        ok, message = m.allow(minutes)
        if not ok:
            sys.exit(message)


def progress(done, total, t0=[None]):
    if sys.stderr.isatty():
        t0[0] = t0[0] or time.time()
        print(f"\r  {done}/{total} parts, {time.time() - t0[0]:.0f} s", end="" if done < total else "\r" + " " * 40 + "\r", file=sys.stderr, flush=True)


def measure(method, set_name, lam="main", seeds=None, tasks=None, why="", limit=60.0, save=True, workers=0):
    """Runs a method on a set and stores the record. Every run is stored, the disappointing ones too: the journal counts them."""
    tasks = tasks or judge.sets()[set_name]
    if lam == "ill":
        tasks = [t for t in tasks if lam in judge.opponents()[t]]
    seeds = tuple(seeds or SEEDS[set_name])
    t0 = time.time()
    results = engine.evaluate(method, tasks, seeds, lam, limit=limit, workers=workers, tell=progress)
    record = {"method": method.name, "label": method.label, "sha": method.sha, "about": method.about, "knobs": method.given, "set": set_name, "lam": lam, "seeds": list(seeds), "why": why,
              "date": datetime.date.today().isoformat(), "seconds": round(time.time() - t0, 1), "tasks": judge.digest(results)}
    if save:
        record["source"] = method.source if not method.old else ""
        store(record)
    record["raw"] = results
    return record


def store(record):
    """One file per record; one file per day, to which each record is added, for the quick set, the sweeps on the development set and the looks (nets, laws)."""
    d = RESULTS / f"{record['set']}-{record['lam']}"
    d.mkdir(parents=True, exist_ok=True)
    text = json.dumps({k: v for k, v in record.items() if k != "raw"}, separators=(",", ":")).encode() + b"\n"
    if record["set"] in ("quick", "sweep", "look"):
        with open(d / f"{record['date']}.jsonl.gz", "ab") as h:
            try:
                fcntl.lockf(h, fcntl.LOCK_EX)                # several agents may store at the same moment
            except OSError:
                pass
            h.seek(0, os.SEEK_END)
            h.write(gzip.compress(text, mtime=0))
        return
    name = f"question-{record['question']:02d}" if "question" in record else re.sub(r"[^A-Za-z0-9_.=,-]+", "_", record["label"])
    f = d / f"{name}@{record['sha']}.jsonl.gz"
    tmp = f.with_name(f".{os.getpid()}.{f.name}")
    tmp.write_bytes(gzip.compress(text, mtime=0))
    os.replace(tmp, f)


def records(set_name=None, lam=None, folder=None):
    for f in sorted((folder or RESULTS).glob("*/*.jsonl.gz")):
        if not f.name.startswith(".") and (set_name is None or f.parent.name.rpartition("-")[0] == set_name) and (lam is None or f.parent.name.rpartition("-")[2] == lam):
            try:
                with gzip.open(f, "rt") as h:
                    yield from map(json.loads, h)
            except (OSError, EOFError, ValueError) as e:
                print(f"{f.name} is damaged from some line on, the rest of it is left out ({type(e).__name__})", file=sys.stderr)


def look(m, kind, text, why="", **figures):
    """A line of the journal for what is not a score on tasks: nets, laws."""
    store({"method": m.name, "label": m.label, "sha": m.sha, "about": m.about, "knobs": m.given, "set": "look", "lam": "main", "seeds": [], "why": why, "date": datetime.date.today().isoformat(),
           "seconds": 0.0, "tasks": {}, "source": "" if m.old else m.source, "kind": kind, "said": text, **figures})


def scored(name, set_name="dev", lam="main"):
    """The last record of a method on a set: by its label, or label@version."""
    label, _, sha = name.partition("@")
    got = [r for r in records(set_name, lam) if r["label"] == label and r["sha"].startswith(sha)]
    if not got:
        sys.exit(f"{name} has no stored result on the set {set_name}: python3 harness/lab.py score {name}")
    got.sort(key=lambda r: r["date"])
    try:
        now = engine.find(got[-1]["method"], got[-1]["knobs"]).sha
        got.sort(key=lambda r: r["sha"] == now)              # the version of the file as it is now, when it was scored
    except (FileNotFoundError, ValueError):
        pass
    return got[-1]


def broken(record):
    """{task: error} of the tasks where a run ended with an error."""
    return {t: r["error"] for t, r in record["tasks"].items() if "error" in r["status"]}


def failures(record):
    """Prints the errors, one for each line of the method that fails; True when there are some."""
    seen = {}
    for t, e in broken(record).items():
        what, _, where = e.partition("\n    ")              # the same line may fail with other sizes in its message
        seen.setdefault(where or what, []).append((t, e))
    for got in seen.values():
        print(f"\nERROR on {len(got)} of {len(record['tasks'])} tasks ({', '.join(t for t, _ in got[:4])}{', ...' if len(got) > 4 else ''}):\n    {got[0][1]}")
    return bool(seen)


# ------------------------------------------------------------------ commands
def queue(a):
    """The same command on another machine, through machine.py."""
    m = engine.machine()
    if not m or not hasattr(m, "submit"):
        sys.exit("no machine.py with a function submit here: run without --queue")
    engine.find(a.name)                                      # a wrong name is found now, not in an hour
    slow = {"score": 40, "nets": 30, "laws": 20}.get(a.cmd, 20) if getattr(a, "set", "") != "large" else 110
    cores = {"try": 8, "why": 5}.get(a.cmd, 20)
    print(m.submit([sys.executable or "python3", str(HERE / "lab.py"), *(x for x in sys.argv[1:] if x != "--queue")], cores=cores, minutes=slow, name=f"lab-{a.cmd}-{Path(a.name).stem}-{time.strftime('%d%H%M%S')}"))


def summary(r, warnings=()):
    """The record in one line of JSON: a ratio below 1 is good; null: ours arrives nowhere, or none of the two does on the task in the middle; "bound": the ratio is a lower bound, because ours does not
    arrive on "tasks" - "arrives" of them."""
    out = {"label": r["label"], "sha": r["sha"], "set": r["set"], "lam": r["lam"], "tasks": len(r["tasks"]), "errors": sorted(set(broken(r).values())), "warnings": list(warnings), "against": {}}
    for other in judge.best_names():
        for g in judge.GAPS:
            if s := judge.against(r, other, g):
                out["against"].setdefault(other, {})[judge.key(g)] = {"ratio": None if s["ratio"].neither or s["ratio"].never else round(float(s["ratio"]), 3), "bound": s["ratio"].more, "won": s["win"], "lost": s["loss"], "tied": s["tie"], "arrives": s["a_arrives"], "p": float(f"{s['p']:.2g}")}
    pace = sorted(x["pace"] for x in r["tasks"].values() if x.get("pace"))
    out["time_of_a_pass"] = pace[len(pace) // 2] if pace else None
    return json.dumps(out)


def cmd_new(a):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", a.name):
        sys.exit("a name in small letters, digits and _ (it becomes a file name)")
    f = HERE / "ideas" / f"{a.name}.py"
    if a.name in engine.ALIAS or any((d / f"{a.name}.py").exists() for d in (f.parent, *engine.METHOD_DIRS)):
        sys.exit(f"{a.name} exists already")
    f.parent.mkdir(exist_ok=True)
    f.write_text((HERE / "methods" / "_template.py").read_text().replace("NAME:", a.name + ":", 1))
    print(f"{f.relative_to(HERE.parent)} is ready: it runs as it is (gradient descent with momentum). Change it, then:\n    python3 harness/lab.py try {a.name}")


def knobs(items):
    out = {}
    for x in items:
        k, eq, v = x.partition("=")
        if not eq:
            sys.exit(f"write a setting as name=value, not {x}")
        out[k] = _value(v)
    return out


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def variants(items):
    """[{setting: value}] for "lr=0.01,0.1 beta=0,0.9"."""
    grid = [{}]
    for x in items:
        k, eq, v = x.partition("=")
        if not eq:
            sys.exit(f"write name=v1,v2,..., not {x}")
        grid = [dict(g, **{k: _value(u)}) for g in grid for u in v.split(",")]
    if len(grid) > 40:
        sys.exit(f"{len(grid)} variants: at most 40 at a time")
    return grid


def tuned(name, fixed, items, set_name, lam, why, limit):
    """The record of a method whose settings are chosen on each task and for each gap, as those of tuned Adam: chosen with the seeds 0 and 1, measured with others."""
    grid, tasks, seeds = [dict(fixed, **g) for g in variants(items)], judge.sets()[set_name], (10, 11, 12) if set_name == "quick" else SEEDS[set_name]
    tasks = [t for t in tasks if lam in judge.opponents()[t]]
    ms, t0 = [engine.find(name, g) for g in grid], time.time()
    jobs = [(m, t, lam, (0, 1)) for m in ms for t in tasks]
    got = {(j[0].sha, j[1]): runs for (runs, _), j in zip(engine.run_jobs(jobs, limit=limit, tell=progress), jobs)}
    import statistics as st

    def rank(m, t, g):
        runs = got[m.sha, t]
        return judge.middle(engine.cost(r, g) for r in runs), st.median(min(q[2] for q in r["points"]) if r["status"] not in ("error", "diverged") else INF for r in runs)
    best = {(t, g): min(ms, key=lambda m: rank(m, t, g)) for t in tasks for g in judge.GAPS}
    jobs = [(m, t, lam, s) for t in tasks for m in {best[t, g].sha: best[t, g] for g in judge.GAPS}.values() for s in engine.share(t, seeds)]
    out = engine.run_jobs(jobs, limit=limit, pace=True, tell=progress)
    results = {}
    for t in tasks:
        D = {g: judge.digest({t: engine.gather([x for x, j in zip(out, jobs) if j[1] == t and j[0] is best[t, g]])})[t] for g in judge.GAPS}
        results[t] = dict(D[1e-3], cost={judge.key(g): D[g]["cost"][judge.key(g)] for g in judge.GAPS}, chosen={judge.key(g): best[t, g].given for g in judge.GAPS})
    m = ms[0]
    import hashlib
    sha = hashlib.sha256((m.source + json.dumps(grid, sort_keys=True)).encode()).hexdigest()[:8]
    record = {"method": name, "label": f"{m.name}[{'; '.join([*(f'{k}={v}' for k, v in fixed.items()), *(x.partition('=')[0] + ' tuned' for x in items)])}]", "sha": sha, "about": m.about, "knobs": fixed, "grid": items,
              "set": set_name, "lam": lam, "seeds": list(seeds), "why": why, "date": datetime.date.today().isoformat(), "seconds": round(time.time() - t0, 1), "source": "" if m.old else m.source, "tasks": results}
    store(record)
    return record, len(grid)


def cmd_try(a):
    allowed(2)
    m = engine.find(a.name, knobs(a.knobs))
    import checks
    warnings = checks.quick(m)
    if a.tune:
        r, k = tuned(a.name, m.given, a.tune, "quick", a.lam, a.why, 20.0)
    else:
        r = measure(m, "quick", a.lam, why=a.why, limit=20.0)
    nothing = len(broken(r)) == len(r["tasks"])
    if a.json:
        print(summary(r, warnings))
        sys.exit(1 if nothing else 0)
    if a.tune:
        print(f"{r['label']}: the best of {k} settings for each task and gap, chosen with other seeds, as for Adam (which had thousands)")
    print(f"{r['label']} (version {r['sha']}): eight quick tasks, three seeds, ridge {'1/n' if a.lam == 'main' else '1e-2/n'}, {r['seconds']:.0f} s\n")
    failures(r)
    if nothing:
        sys.exit(1)
    print(judge.table(r))
    print("\nAdam: tuned on each task and for each gap. best*: the best of the published methods of each task, tuned too. never: not within 100 passes."
          f"\ntime: seconds of a pass, in passes of plain Adam in numpy, same machine, same moment" + (" (this method of the study is a compiled program)" if compiled(m) else ""))
    S, best = {}, judge.sets()["quick_error"]
    print()
    for other, name in (("adam", "tuned Adam"), ("ramp", "Ramp"), ("published", published(a.lam)), *LP_BIG):
        for g in (1e-3, 1e-6):
            s = S[other, g] = judge.against(r, other, g)
            if s:
                print(f"against {name} at {g:g}: {judge.words(s)}")
    A = S["adam", 1e-3]["ratio"]
    pace = sorted(x["pace"] for x in r["tasks"].values() if x.get("pace"))
    slow = pace[len(pace) // 2] if pace and not compiled(m) else None
    if work := judge.against(r, "adam", 1e-3, "arithmetic"):
        print(f"\nmultiplications to 0.001, median ratio to tuned Adam: {work['ratio']}" + (f"; time of a pass: {slow:.2g} times a pass of Adam" if slow else ""))
    if not A.more and not A.never and a.lam == "main":          # the error was estimated with the ridge 1/n
        print(f"On the {len(judge.sets()['dev'])} development tasks, expect about {A:.2g} times the reads of tuned Adam at 0.001 (usual error of this forecast: a factor {math.exp(best):.2f}).")
    if slow and slow > 4:
        warnings = [*warnings, f"a pass takes {slow:.2g} times as long as a pass of Adam. If the method works on small groups of rows, numpy is to blame and only a compiled program tells its seconds; "
                    "else it pays for its few reads with arithmetic"]
    for w in warnings:
        print("WARNING:", w)
    print("\n" + advice(m, r, S))


def compiled(m):
    """A program of the study written in C: its time per pass does not compare with plain Adam in numpy."""
    return m.path.parent == engine.ROOT.resolve() / "adam" / "recognized" and callable(getattr(m.module, "lib", None))


LP_BIG = (("published_lp", "best* with Laplace propagation on the tasks of more than 300 unknowns (opponents_lp_big.json.gz)"),) if judge.lp_big() else ()


def published(lam):
    """How to name the best published method: with the small ridge only a few were run."""
    names = sorted({judge.name(x) for t in judge.sets()["dev"] if lam in judge.opponents()[t] for x in judge.published(t, lam)})
    return "the best published method of each task" + (f" ({' or '.join(names)}: the only ones that were run there)" if len(names) < 5 else "")


def again(m, r):
    """What to write after `why` or `score` to have the same method, settings and ridge; for a tuned record, a task and what was chosen there."""
    import why
    task = why.worst(r) if r.get("grid") else None
    given = dict(m.given, **(r["tasks"][task]["chosen"][judge.key(1e-3)] if task else {}))
    end = ["--lam ill"] if r["lam"] == "ill" else []
    return " ".join([m.name, *([task] if task else []), *(f"{k}={v}" for k, v in given.items()), *end]), " ".join([m.name, *(f"{k}={v}" for k, v in m.given.items()), *(["--tune", *r["grid"]] if r.get("grid") else []), *end])


def advice(m, r, S):
    name, full = again(m, r)
    a3, a6, r3, r6, p3 = (S[k]["ratio"] if S.get(k) else INF for k in (("adam", 1e-3), ("adam", 1e-6), ("ramp", 1e-3), ("ramp", 1e-6), ("published", 1e-3)))
    if r3 < 0.9 or r6 < 0.9:
        return f"It reads less than Ramp, the best method of the study, at {'both gaps' if max(r3, r6) < 0.9 else 'one gap'}: measure it on the development set.\n    python3 harness/lab.py score {full}"
    if a3 < 1 or a6 < 1:
        return f"Better than tuned Adam{' at both gaps' if max(a3, a6) < 1 else ' at one gap'}, not better than Ramp{', nor than the published methods' if p3 >= 1 else ''}. To see what limits it:\n    python3 harness/lab.py why {name}"
    return f"Not better than tuned Adam. Before giving up, look at what limits it:\n    python3 harness/lab.py why {name}"


def cmd_score(a):
    m = engine.find(a.name, knobs(a.knobs))
    allowed(20)
    limit = 120.0 if a.set != "large" else 1500.0
    r = tuned(a.name, m.given, a.tune, a.set, a.lam, a.why, limit)[0] if a.tune else measure(m, a.set, a.lam, why=a.why, limit=limit)
    print(summary(r)) if a.json else show_score(r, a.verbose)


def show_score(r, verbose=False):
    print(f"{r['label']} (version {r['sha']}, {r['date']}): {len(r['tasks'])} tasks of the set {r['set']}, {len(r['seeds'])} seeds, ridge {'1/n' if r['lam'] == 'main' else '1e-2/n'}, {r['seconds']:.0f} s\n")
    failures(r)
    if verbose:
        print(judge.table(r) + "\n")
    for other, name in (("adam", "tuned Adam"), ("ramp", "Ramp"), ("published", published(r["lam"])), *LP_BIG):
        print(f"Reads against {name}")
        for g in judge.GAPS:
            s = judge.against(r, other, g)
            if s:
                print(f"  gap {g:<6g} {judge.words(s)}; {judge.chance(s['p'], s['side'])}")
    print("\nWhere, against tuned Adam at 0.001 (tasks, won, lost, median ratio)")
    for name, n, w, l, q in judge.groups(r, "adam", 1e-3):
        print(f"  {name:13} {n:3} {w:4} {l:4}   {q}")
    s = judge.against(r, "adam", 1e-3)
    if s and s["worst"]:
        print("  worst: " + ", ".join(f"{t} {judge.opponents()[t]['title'][:18]} ({number(x)})" for t, x in s["worst"][:4]))
    st = judge.against(r, "adam", 1e-3, "strict")
    ar = judge.against(r, "adam", 1e-3, "arithmetic")
    pace = sorted(x["pace"] for x in r["tasks"].values() if x.get("pace"))
    if st and ar and pace:
        extra = f"reads with the rows of a matrix counted twice {st['ratio']}; " if str(st["ratio"]) != str(s["ratio"]) else ""
        print(f"\nOther costs at 0.001, median ratio to tuned Adam: {extra}multiplications {ar['ratio']}; a pass takes {pace[len(pace) // 2]:.2g} times the time of a pass of Adam in numpy")
    if r["set"] == "dev":
        n = sum(1 for k in ("dev", "sweep") for x in records(k, r["lam"]))
        print(f"\n{n} record{'s' * (n != 1)} on this set so far: the best of many owes part of its place to luck. The guard answers that question.")


def cmd_show(a):
    r = scored(a.name, a.set, a.lam)
    print(summary(r)) if a.json else show_score(r, True)
    if a.picture:
        import picture
        picture.of_record(r, a.picture, a.only.split(",") if a.only else None)


def cmd_compare(a):
    r, q = (scored(x, a.set, a.lam) for x in (a.name, a.other)) if a.other not in ("adam", "ramp", "published", "published_lp") else (scored(a.name, a.set, a.lam), a.other)
    other = q["label"] if isinstance(q, dict) else q
    print(f"{r['label']} against {other}, set {a.set}, {len(r['tasks'])} tasks\n")
    for g in judge.GAPS:
        s = judge.against(r, q, g)
        print(f"  gap {g:<6g} {judge.words(s)}; {judge.chance(s['p'], s['side'])}")
    s = judge.against(r, q, a.gap)
    rows = sorted(s["rows"], key=judge._charged)
    print(f"\nTask by task at {a.gap:g} (reads: {r['label']}, {other}, ratio)")
    for i, x in enumerate(rows):
        z = judge.opponents()[x["problem"]]
        if len(rows) <= 20 or a.all or not 8 <= i < len(rows) - 8:
            print(f"  {x['problem']:12} {z['title'][:24]:24} {number(x['a']):>7} {number(x['b']):>7} {str(judge.ratio([x])):>8}")
        elif i == 8:
            print(f"  ... {len(rows) - 16} tasks between (--all shows them)")


def cmd_sweep(a):
    """Variants of one method on a set; the best one is judged on tasks that did not choose it."""
    allowed(5)
    grid = variants(a.values)
    ms, tasks, got = [engine.find(a.name, g) for g in grid], judge.sets()[a.set], []
    if a.lam == "ill":
        tasks = [t for t in tasks if a.lam in judge.opponents()[t]]
    seeds = (3, 4, 5)                                         # not those of try: its figure for the best variant is then a new measurement (on the same tasks)
    jobs = [(m, t, a.lam, s) for m in ms for t in tasks for s in engine.share(t, seeds)]
    t0, out = time.time(), engine.run_jobs(jobs, limit=20.0, tell=progress)
    print(f"{len(ms)} variants of {a.name}, {len(tasks)} tasks, three seeds, {time.time() - t0:.0f} s. Median ratio of reads to tuned Adam:\n")
    for m in ms:
        r = {"method": m.name, "label": m.label, "sha": m.sha, "about": m.about, "knobs": m.given, "set": "quick" if a.set == "quick" else "sweep", "lam": a.lam, "seeds": list(seeds), "why": a.why or "sweep", "date": datetime.date.today().isoformat(),
             "seconds": round(time.time() - t0, 1), "source": "" if m.old else m.source, "tasks": judge.digest({t: engine.gather([g for g, j in zip(out, jobs) if j[0] is m and j[1] == t]) for t in tasks})}
        store(r)
        s = {x: judge.against(r, "adam", x) for x in (1e-3, 1e-6)}
        got.append((r, s))
        cells = "   ".join(f"at {g:g} {str(s[g]['ratio']):>7} ({s[g]['a_arrives']} of {s[g]['n']} arrive)" for g in (1e-3, 1e-6))
        print(f"{m.label:44} {cells}" + (f"   ERROR on {len(broken(r))} tasks" if broken(r) else ""))
    at = a.gap
    X = [[judge._charged(row) for row in s[at]["rows"]] for _, s in got] if len({len(s[at]["rows"]) for _, s in got}) == 1 else None
    if X and len(X) > 1:
        import statistics as st
        n = len(X[0])
        inside = min(st.median(x) for x in X)
        out = []                                              # leave one task out: the variant chosen on the others, measured on this one
        for j in range(n):
            k = min(range(len(X)), key=lambda i: st.median(X[i][:j] + X[i][j + 1:]))
            out.append(X[k][j])
        best = min(range(len(X)), key=lambda i: st.median(X[i]))
        each = st.median(min(x[j] for x in X) for j in range(n))
        print(f"\nBest at {at:g}: {got[best][0]['label']}, ratio {math.exp(inside):.2g}. Chosen on all tasks but one and measured on that one: {math.exp(st.median(out)):.2g}."
              f"\nThe second figure is the honest one: {len(X)} variants were tried on {n} tasks."
              f"\nWith the best variant of each task, picked afterwards: {math.exp(each):.2g}. " + ("Tuning each task, as is done for Adam, may be worth it: try " + a.name + " --tune " + " ".join(a.values) if each < 0 <= inside else
              "Even that is not below 1: these settings do not save the idea." if each >= 0 else ""))


def _rank(s):
    return INF if s is None or s["ratio"].never else s["ratio"]


def cmd_board(a):
    """Every scored method and the stored ones, by their median ratio to tuned Adam."""
    ref = judge.sets()[a.set] if a.set != "all" else sorted(judge.opponents())
    lines = []
    for r in records(a.set, a.lam):
        lines.append((r["label"], r["sha"], r, r["about"]))
    names = sorted({m for t in ref for m in judge.opponents()[t].get(a.lam, {}).get("cost", {})} - {"adam", *judge.TWINS})
    import stats
    out = []
    for label, sha, r, about in lines:
        s = {g: judge.against(r, "adam", g) for g in judge.GAPS}
        out.append((_rank(s[1e-3]), "> " + label + "@" + sha, [s[g] and s[g]["ratio"] for g in judge.GAPS], s[1e-3], f"ERROR on {len(broken(r))} tasks. {about}" if broken(r) else about))
    for m in names:
        row, keep = [], None
        for g in judge.GAPS:
            rows = [{"problem": t, "family": judge.opponents()[t]["family"], "a": x, "b": y, "a_end": 100.0, "b_end": 100.0, "x": stats.log_ratio(x, y)} for t in ref
                    if (x := judge.stored(t, m, g, lam=a.lam)) is not None and (y := judge.stored(t, "adam", g, lam=a.lam)) is not None]
            s = stats.summary(rows, 0.0, False) if len(rows) >= 0.9 * len(ref) else None
            row.append(judge.ratio(rows) if s else None)
            keep = s if g == 1e-3 else keep
        if keep:
            out.append((INF if row[1].never else row[1], judge.name(m), row, keep, ""))
    out.sort(key=lambda x: x[0])
    print(f"Median ratio of reads to tuned Adam on the set {a.set} ({len(ref)} tasks): below 1, fewer reads than Adam."
          f"\n>: scored with this harness, one setting for all the tasks. The others: stored results, tuned on each task unless the line says otherwise.\n\n{'method':42} {'at 1e-2':>8} {'at 1e-3':>8} {'at 1e-6':>8}  won-lost at 1e-3")
    for _, label, row, s, about in out:
        print(f"{label[:42]:42} " + " ".join(f"{'-' if x is None else str(x):>8}" for x in row) + (f"  {s['win']:>3}-{s['loss']:<3}" if s else " " * 9) + f"  {about[:60]}")


def cmd_journal(a):
    rs = sorted(records(), key=lambda r: (r["date"], r["set"], r["label"]))
    for r in rs[-a.last:]:
        bad = broken(r)
        s = judge.against(r, "adam", 1e-3) if len(bad) < len(r["tasks"]) else None
        said = f"{'ERROR':>6}{'':28}" if bad and s is None else f"question {r['question']} against {r['against']} at {r['gap']:g}: {r['answer'].upper()}" if r.get("answer") else f"{r['kind']}: {r['said']}" if r.get("kind") else f"{str(s['ratio']) if s else '-':>6} times Adam's reads at 1e-3"
        print(f"{r['date']}  {r['set']:6} {r['lam']:4} {r['label'][:36]:36} @{r['sha']}  {said}  {f'(error on {len(bad)} tasks) ' if bad and s else ''}{r['why'][:70]}".rstrip())
    print(f"\n{len(rs)} records: " + ", ".join(f"{sum(r['set'] == k for r in rs)} on {k}" for k in sorted({r["set"] for r in rs})))


def cmd_check(a):
    allowed(3)
    import checks
    sys.exit(0 if checks.full(engine.find(a.name, knobs(a.knobs))) else 1)


def cmd_why(a):
    allowed(3)
    import why
    why.main(engine.find(a.name, knobs(a.knobs)), a.task, a.lam, a.picture)


def cmd_laws(a):
    allowed(8)
    import made
    m = engine.find(a.name, knobs(a.knobs))
    look(m, "laws", made.laws(m, a.json, progress), a.why)


def cmd_nets(a):
    """The five small networks: reads to the training loss that tuned Adam has after 5, 15 and 40 passes."""
    import nets
    import statistics as st
    if not nets.STORE.exists():
        sys.exit("the rivals are not tuned here yet: python3 harness/nets.py (some minutes on twenty cores)")
    allowed(5)
    m, B = engine.find(a.name, knobs(a.knobs)), json.loads(nets.STORE.read_text())
    if m.old:
        sys.exit("the files of the study are made for linear models")
    names, t0 = a.only.split(",") if a.only else list(nets.TASKS), time.time()
    got = engine.evaluate(m, names, (10, 11, 12), budget=nets.BUDGET, limit=150.0, floor=0.0, pace=False, tell=progress)
    errors = {"tasks": {t: next(({"status": ["error"], "error": r["error"]} for r in got[t]["runs"] if r["status"] == "error"), {"status": []}) for t in names}}
    print(f"{m.label} (version {m.sha}): small networks, three seeds, {nets.BUDGET:g} passes, {time.time() - t0:.0f} s\n")
    if len(broken(errors)) == len(names):
        sys.exit(1 if failures(errors) else 0)
    print("reads to the training loss of tuned Adam after 5, 15 and 40 passes: mine (Muon v3, best tuned Adam; README.md, Networks)\n")
    print(f"{'':14}" + "".join(f"{'pass ' + str(P):^26}" for P in nets.LEVELS) + "  final loss (Adam)   held-out error (Adam)")
    rows, vs = {P: [] for P in nets.LEVELS}, {P: [] for P in nets.LEVELS}
    for t in names:
        runs, z, line = got[t]["runs"], B[t], ""
        if t in broken(errors):
            print(f"{t:14} ERROR, see below")
            for P in nets.LEVELS:
                rows[P].append({"a": INF, "b": P, "most": (nets.BUDGET, nets.BUDGET)})
                vs[P].append({"a": INF, "b": z["reads"]["muon_v3"][str(P)] or INF, "most": (nets.BUDGET, nets.BUDGET)})
            continue
        for P in nets.LEVELS:
            c = st.median(engine.cost(r, z["levels"][str(P)] * (1 + 1e-6), budget=nets.BUDGET) for r in runs)
            rows[P].append({"a": c, "b": P, "most": (nets.BUDGET, nets.BUDGET)})
            vs[P].append({"a": c, "b": z["reads"]["muon_v3"][str(P)] or INF, "most": (nets.BUDGET, nets.BUDGET)})
            line += f"{number(c):>8} ({number(z['reads']['muon_v3'][str(P)] or INF):>5}, {number(z['reads']['adam_best'][str(P)] or INF):>5})  "
        end, held = nets.level(runs, nets.BUDGET), st.median(r["held"][0] if r["held"] else INF for r in runs)
        print(f"{t:14}{line}  {number(end)} ({number(z['end']['adam'][0])})   {number(held)} ({number(z['end']['adam'][1])})")
    text = ", ".join(f"{judge.ratio(v)} at the level of pass {P} ({sum(x['a'] < INF for x in v)} of {len(v)} arrive)" for P, v in rows.items())
    print(f"\nreads over those of tuned Adam, middle of the networks: {text}")
    print("reads over those of Muon v3, middle of the networks: " + ", ".join(f"{judge.ratio(v)} at the level of pass {P}" for P, v in vs.items()))
    look(m, "nets", text, a.why)
    failures(errors)
    print("Muon v3 (chosen among 99 to 159 settings per network and level) and the best Adam (Adam or schedule-free AdamW on grids) were tuned for each network and level; "
          "yours has one setting for all. Their reads come from other seeds than yours. Five small networks: a hint, not a result.")


def guard_level(k):
    """Level of the k-th question. The next methods may depend on the earlier answers, which leave 2^(k-1) possible histories: with 0.05 x 2^(1-2k) for the k-th question, the chance that luck gives
    one yes or more, whatever the number of questions, stays below 0.05 (union bound: the sum over k of 2^(k-1) x 0.05 x 2^(1-2k) = 0.05)."""
    return GUARD_LEVEL * 2.0 ** (1 - 2 * k)


def cmd_guard(a):
    allowed(20)
    m = engine.find(a.name, knobs(a.knobs))
    dev = [r for r in records("dev", "main") if r["sha"] == m.sha]
    if not dev:
        sys.exit(f"score this version on the development set first: python3 harness/lab.py score {a.name}")
    if broken(dev[-1]):
        sys.exit("this version ends with an error on some development tasks: repair it first")
    if not a.why.strip():
        sys.exit("say why in one sentence (--why): what do you expect, against whom, at which gap?")
    old = list(records("guard", "main")) + ([] if RESULTS.resolve() == (HERE / "results").resolve() else list(records("guard", "main", HERE / "results")))          # the questions of the project count everywhere
    if any(r["sha"] == m.sha and r["against"] == a.against and r["gap"] == a.gap for r in old):
        sys.exit("this question was asked already: the answer is in the journal")
    k = len(old) + 1
    level = guard_level(k)
    r = measure(m, "guard", why=a.why, limit=120.0, save=False)
    s = judge.against(r, a.against, a.gap)
    yes = s["side"] < 0 and s["p"] < level and s["ratio"] < 1
    store({**{k_: v for k_, v in r.items() if k_ not in ("raw", "tasks")}, "source": m.source if not m.old else "", "tasks": {}, "against": a.against, "gap": a.gap, "answer": "yes" if yes else "no", "level": level, "question": k})
    print(f"Question {k} to the guard, level {level:.2g}: does {m.label} read less than {a.against} at {a.gap:g} on tasks it has never seen?\n\n    {'YES' if yes else 'NO'}\n")
    print("Nothing else is shown, on purpose: figures of these tasks would soon guide the next idea.")
    print(f"The next question will be judged at the level {guard_level(k + 1):.2g}.")


def cmd_tasks(a):
    S, B = judge.sets(), judge.opponents()
    for k in ("quick", "dev", "guard", "large"):
        print(f"\n{k} ({len(S[k])})")
        for t in S[k]:
            z = B[t]
            print(f"  {t:12} {z['title'][:32]:32} n={z['n']:<6} d={z['d']:<4} K={z['K']:<3} {'sparse' if z['sparse'] else 'dense':6} {z['main']['difficulty']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name, fn, *names, tail=None, text=""):
        p = sub.add_parser(name, help=text)
        for x in names:
            p.add_argument(x)
        if tail:
            p.add_argument(tail, nargs="*", default=[], help="settings, as name=value")
        p.add_argument("--lam", choices=("main", "ill"), default="main", help="ridge: main = 1/n, ill = 1e-2/n (harder)")
        p.add_argument("--why", default="", help="one sentence for the journal")
        if name in ("try", "score", "sweep", "laws", "nets", "guard", "why"):
            p.add_argument("--queue", action="store_true", help="send this command to the machines of machine.py")
        if name in ("try", "score", "show", "laws"):
            p.add_argument("--json", action="store_true", help="one line of JSON instead of the text, for a program or an agent")
        p.set_defaults(fn=fn)
        return p
    add("new", cmd_new, "name", text="start a method file")
    p = add("try", cmd_try, "name", tail="knobs", text="eight small tasks, less than a minute")
    p.add_argument("--tune", nargs="+", default=[], metavar="NAME=V1,V2", help="choose these settings on each task and for each gap, as is done for Adam")
    p = add("score", cmd_score, "name", tail="knobs", text="the development set, ten seeds")
    p.add_argument("--set", default="dev", choices=("dev", "large"))
    p.add_argument("--tune", nargs="+", default=[], metavar="NAME=V1,V2", help="choose these settings on each task and for each gap, as is done for Adam")
    p.add_argument("-v", "--verbose", action="store_true", help="with one line per task")
    p = add("show", cmd_show, "name", text="a stored score again, task by task")
    p.add_argument("--set", default="dev")
    p.add_argument("--picture", default="", metavar="FILE", help="draw the curves of up to twelve tasks in this file (.png or .pdf)")
    p.add_argument("--only", default="", help="with --picture: these tasks, separated by commas")
    p = add("compare", cmd_compare, "name", "other", text="two scored methods (or adam, ramp, published)")
    p.add_argument("--set", default="dev")
    p.add_argument("--gap", type=float, default=1e-3)
    p.add_argument("--all", action="store_true", help="every task, not only the eight best and the eight worst")
    p = add("sweep", cmd_sweep, "name", tail="values", text="several values of the settings")
    p.add_argument("--set", default="quick", choices=("quick", "dev"))
    p.add_argument("--gap", type=float, default=1e-3)
    p = add("board", cmd_board, text="all the methods, ranked")
    p.add_argument("--set", default="dev", choices=("quick", "dev", "large"))
    p = add("why", cmd_why, "name", text="what limits a method on a task")
    p.add_argument("task", nargs="?", default=None)
    p.add_argument("knobs", nargs="*", default=[])
    p.add_argument("--picture", default="", metavar="FILE", help="also draw the curves in this file (.png or .pdf)")
    add("check", cmd_check, "name", tail="knobs", text="honest counts, reproducible, difficult data")
    add("laws", cmd_laws, "name", tail="knobs", text="growth of the cost with the conditioning and n")
    p = add("nets", cmd_nets, "name", tail="knobs", text="five small neural networks")
    p.add_argument("--only", default="", help="some of them, separated by commas")
    p = add("guard", cmd_guard, "name", tail="knobs", text="yes or no on tasks kept apart")
    p.add_argument("--against", default="ramp", choices=("adam", "ramp", "published", "published_lp"))
    p.add_argument("--gap", type=float, default=1e-3)
    p = add("journal", cmd_journal, text="what was run, when, and why")
    p.add_argument("--last", type=int, default=40)
    add("tasks", cmd_tasks, text="the tasks of each set")
    a = ap.parse_args()
    if getattr(a, "task", None) and "=" in a.task:                # `why name lr=0.1`: a setting, not a task
        a.knobs, a.task = [a.task, *a.knobs], None
    try:
        if getattr(a, "queue", False):
            queue(a)
        else:
            a.fn(a)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


if __name__ == "__main__":
    main()
