"""The freeze of the final test: the list of the files that decide it, their SHA-256, and the checks around it.

  python3 adam/recognized/freeze.py list                    the files, by group, with the first characters of their SHA-256; what is missing
  python3 adam/recognized/freeze.py trace -- COMMAND ...    runs a python script of the repository (any job of blocks.py on an OPENED problem) and prints every file of the
                                                            repository that it or its children open and that is in no group: such a file must enter the list
  python3 adam/recognized/freeze.py write --amendment N     writes adam/bench/frozen_v2.json. Refused if a file is missing, or if the design page does not have the SHA-256 that
                                                            Amendment N of the protocol gives. Then: commit and push, with every file of the list. The lock on the fresh data
                                                            (adam/tools/get_data.py, function frozen_problem) opens only when the committed file is the one on disk
  python3 adam/recognized/freeze.py write --again "reason"  after an error found later: the new hashes, with the date, the reason and the old and new hash of every file that
                                                            changed, are added to the field "changes". Refused for a file of the groups "methods", "adam" and "decision"
                                                            unless --even-methods is given: the old and the new figures must then both be printed (Amendment 10, A10.10)
  python3 adam/recognized/freeze.py check                   compares the files on disk with frozen_v2.json, and frozen_v2.json with the branch

LOCKED: a change of one of these files closes the lock on the fresh data again. RECORDED: hash written, no lock (tables in LaTeX, submission of the jobs, tests, texts):
these files can change no number of the test; what changes in them stays visible in the history of the branch."""
import argparse, glob, hashlib, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FROZEN = "adam/bench/frozen_v2.json"
PAGE, PROTOCOL = "paper/adam/notes/v3_recognized_benchmarks.md", "paper/adam/process/BENCH_PROTOCOL.md"
R, M = "adam/recognized/", "adam/bench/methods/"
LOCKED = {                                                                  # group: patterns relative to the root of the repository; every pattern must match a file
    "methods": [R + "grit.py", R + "grit.h", R + "grit*.c", R + "grit_ref*.py", R + "grit_rules.md", R + "ct12.py", R + "ct12*.c", R + "ct_adam12c.py", M + "ct_adam12r.py", M + "_ct_*.py"],
    "adam": [R + "adam_star.py", R + "adam_one.json", R + "cadam.py", R + "cadam.c"],
    "published": [R + "rivals.py", R + "rows.py", R + "rows.c", R + "solvers.py", R + "solvers.c", M + "*.py", "adam/bench/sklearn_ref.py"],
    "data": [R + "problems.py", R + "cc18.py", R + "cc18_table.csv", R + "parquet.py", R + "promise.py", R + "promise_published.json", R + "text.py", R + "libsvm.py", R + "optsuites.py", "adam/tools/get_data.py"],
    "runs": [R + "suite.py", R + "timing.py", R + "sizes.py", R + "blocks.py", "adam/bench/core.py", "adam/bench/run.py", "adam/bench/drive.py"],      # blocks.py: the time that Adam gets; drive.py: which problems count as opened
    "decision": [R + "stats.py", PAGE],
}
RECORDED = [R + "figures.py", R + "freeze.py", R + "README.md", R + "cc18_table.md", R + "test_*.py", "adam/tools/hostlabel.py", "adam/tools/cluster.py"]
OPTIONAL = {R + "adam_one.json"}                                             # may be absent


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def files(patterns):
    out, missing = [], []
    for p in patterns:
        g = sorted(os.path.relpath(f, ROOT) for f in glob.glob(os.path.join(ROOT, p)) if os.path.isfile(f))
        if not g and p not in OPTIONAL: missing.append(p)
        out += [f for f in g if f not in out]
    return out, missing


def groups():
    """{group: [files]}, each file in the first group that names it, and the patterns without a file."""
    seen, out, missing = set(), {}, []
    for k, p in LOCKED.items():
        f, m = files(p); out[k] = [x for x in f if x not in seen]; seen |= set(f); missing += m
    f, m = files(RECORDED); return out, [x for x in f if x not in seen], missing + m


def page_hash(n):
    """The SHA-256 that Amendment n of the protocol gives for the design page (the first 64 hexadecimal digits after its title)."""
    s = open(os.path.join(ROOT, PROTOCOL), encoding="utf-8").read(); i = s.find("### Amendment %d " % n)
    if i < 0: return None
    e = s.find("\n### Amendment ", i + 10); m = re.search(r"\b[0-9a-f]{64}\b", s[i:e if e > 0 else None]); return m and m.group(0)


def trace(command):
    """Runs a script with an audit hook on open(): processes made by fork inherit the hook; python processes started anew get it through the environment."""
    import runpy, tempfile
    log = os.environ.get("FREEZE_TRACE") or tempfile.mkstemp(prefix="trace_")[1]; first = "FREEZE_TRACE" not in os.environ
    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = os.path.realpath(os.fsdecode(args[0]))
            if p.startswith(ROOT + os.sep) and p.endswith((".py", ".c", ".h", ".json", ".csv", ".md", ".txt")):
                fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT); os.write(fd, (p + "\n").encode()); os.close(fd)
    sys.addaudithook(hook); os.environ["FREEZE_TRACE"] = log; code = 0
    sys.argv = command; sys.path[0] = os.path.dirname(os.path.abspath(command[0]))
    try: runpy.run_path(command[0], run_name="__main__")
    except SystemExit as e: code = e.code or 0
    if first:
        locked, rec, _ = groups(); known = {x for v in locked.values() for x in v} | set(rec)
        got = sorted({os.path.relpath(l, ROOT) for l in open(log).read().split("\n") if l}); os.remove(log)
        out = [g for g in got if g not in known and not g.startswith(("adam/results/", "adam/data/"))]
        print("\n[freeze] %d files of the repository opened, %d of them in no group%s" % (len(got), len(out), ":" if out else ""))
        for g in out: print("   ", g)
        code = code or bool(out)
    return code


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("list", "write", "check", "trace")); a.add_argument("--amendment", type=int); a.add_argument("--again"); a.add_argument("--even-methods", action="store_true"); a.add_argument("command", nargs="*")
    argv = sys.argv[1:]; rest = argv[argv.index("--") + 1:] if "--" in argv else []; o = a.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if o.what == "trace": return trace(rest)
    locked, recorded, missing = groups(); target = os.path.join(ROOT, FROZEN)
    if o.what == "list":
        for k, v in list(locked.items()) + [("recorded, no lock", recorded)]:
            print("%s (%d)" % (k, len(v)))
            for f in v: print("   ", sha(f)[:12], f)
        for m in missing: print("MISSING", m)
        return bool(missing)
    if o.what == "check":
        old = json.load(open(target)); bad = [f for f, h in old["files"].items() if not os.path.exists(os.path.join(ROOT, f)) or sha(f) != h]
        for f in bad: print("CHANGED", f)
        for f in {x for v in locked.values() for x in v} - set(old["files"]): print("NEW, not frozen", f)
        sys.path.insert(0, os.path.join(ROOT, "adam", "tools")); import get_data
        print("lock:", get_data.frozen_problem() or "open, everything is as frozen"); return bool(bad)
    if missing: print("refused, missing:", *missing); return 2
    if not o.amendment and not o.again: print("refused: --amendment N or --again REASON"); return 2
    new = {f: sha(f) for v in locked.values() for f in v}; now = time.strftime("%Y-%m-%d %H:%M %Z")
    if o.again:
        doc = json.load(open(target)); diff = {f: [doc["files"].get(f), new.get(f)] for f in sorted(set(new) | set(doc["files"])) if doc["files"].get(f) != new.get(f)}
        hard = [f for f in diff if f in locked["methods"] + locked["adam"] + locked["decision"]]
        if not diff: print("nothing changed"); return 0
        if hard and not o.even_methods: print("refused, these files decide the test:", *hard); return 2
        doc["changes"].append({"date": now, "reason": o.again, "files": diff}); doc["files"] = new
    else:
        if os.path.exists(target): print("refused:", FROZEN, "exists; use --again"); return 2
        want = page_hash(o.amendment)
        if want != sha(PAGE): print("refused: Amendment %d gives %s for the design page, the file has %s" % (o.amendment, want, sha(PAGE))); return 2
        doc = {"about": "SHA-256 of the files that decide the final test (adam/recognized/freeze.py). No fresh data file is opened before this file is committed.", "date": now, "amendment": o.amendment, "files": new, "changes": []}
    doc["recorded"] = {f: sha(f) for f in recorded}
    with open(target, "w") as f: json.dump(doc, f, indent=1); f.write("\n")
    print("written: %s, %d files locked, %d recorded. Commit and push it with these files, then: freeze.py check" % (FROZEN, len(new), len(recorded))); return 0


if __name__ == "__main__":
    sys.exit(main())
