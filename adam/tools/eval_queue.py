#!/usr/bin/env python3
"""Submission queue of the second round: designers hand method files to the evaluator, who measures them alone.

The queue is a folder shared by every private copy (the folder `_eval/inbox` next to the private copies). A
submission is one folder that holds the method file, the new files it loads, and a request. Files are immutable once
submitted: a changed method or engine is submitted under a new file name, so that every figure of the scoreboard
stays tied to one content.

Designer, from the root of a private copy:
  python3 adam/tools/eval_queue.py submit --method NAME --lineage MY_NAME [--tier strict|broad|other|published]
                                          [--note "one line: what changed since the last submission"]
        copies adam/bench/methods/NAME.py and the new files it loads; prints the id of the submission
  python3 adam/tools/eval_queue.py wait --id ID [--max-min 9]      # until the evaluator's feedback exists (exit 4: not yet)
  python3 adam/tools/eval_queue.py show --id ID                    # the request and, when it exists, the feedback
  python3 adam/tools/eval_queue.py list                            # every submission and its state
Evaluator, from the root of its private copy:
  python3 adam/tools/eval_queue.py wait [--max-min 9]              # until a submission waits to be claimed
  python3 adam/tools/eval_queue.py claim [--max N]                 # takes the waiting submissions, oldest first
  python3 adam/tools/eval_queue.py feedback --id ID --file F       # publishes the feedback of one submission
`wait` only sleeps between two looks at the folder: it computes nothing.
"""
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_score  # noqa: E402

TIERS = ("strict", "broad", "other", "published")


def inbox():
    d = dev_score.eval_base() / "inbox"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def subs():
    out = []
    for d in sorted(inbox().iterdir()):
        if d.name.startswith(".") or not (d / "request.json").exists():
            continue
        try:
            r = json.loads((d / "request.json").read_text())
        except (OSError, ValueError):
            continue
        r["dir"] = d
        r["state"] = "done" if (d / "feedback.md").exists() else "claimed" if (d / "CLAIMED").exists() else "waiting"
        out.append(r)
    return out


def cmd_submit(a):
    name = a.method
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name):
        sys.exit("eval_queue: a method name is 3 to 41 lower-case letters, digits or underscores, starting with a letter")
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", a.lineage):
        sys.exit("eval_queue: --lineage is your agent or lineage name (lower-case letters, digits, underscores)")
    mdir = ROOT / "adam" / "bench" / "methods"
    if not (mdir / f"{name}.py").exists():
        sys.exit(f"eval_queue: adam/bench/methods/{name}.py does not exist in this copy")
    repo = dev_score.repo_root() / "adam" / "bench" / "methods"
    if repo.resolve() != mdir.resolve() and (repo / f"{name}.py").exists():
        sys.exit(f"eval_queue: {name} is a method of the stored roster; give your file another name")
    sys.path.insert(0, str(ROOT / "adam" / "bench"))
    import drive
    files = {}
    for dep in [name] + drive.deps_of(name):
        f = mdir / f"{dep}.py"
        if repo.resolve() != mdir.resolve() and (repo / f.name).exists():
            if sha(repo / f.name) != sha(f):
                sys.exit(f"eval_queue: {f.name} is a frozen file of the repository and your copy of it differs; "
                         f"restore it and put your changes in a new file")
            continue                                   # frozen file, unchanged: the evaluator has it
        files[f.name] = sha(f)
    for s in subs():
        for fn, h in s.get("files", {}).items():
            if fn in files and files[fn] != h:
                sys.exit(f"eval_queue: a file named {fn} with another content was already submitted ({s['id']}). "
                         f"Submitted files are immutable: rename yours (for example {fn[:-3]}_v2.py, and the import "
                         f"that loads it) and submit again.")
        if s.get("method") == name:
            print(s["id"])
            print(f"eval_queue: {name} was already submitted with the same content ({s['state']})", file=sys.stderr)
            return
    sid = f"{time.strftime('%m%d-%H%M%S')}_{a.lineage}_{name}"
    tmp = inbox() / f".tmp_{sid}_{os.getpid()}"
    tmp.mkdir()
    for fn in files:
        (tmp / fn).write_bytes((mdir / fn).read_bytes())
    (tmp / "request.json").write_text(json.dumps(
        {"id": sid, "method": name, "lineage": a.lineage, "tier": a.tier, "note": a.note, "files": files,
         "submitted": time.strftime("%Y-%m-%d %H:%M:%S"), "copy": ROOT.name}, indent=1))
    os.rename(tmp, inbox() / sid)
    print(sid)


def find(sid):
    for s in subs():
        if s["id"] == sid:
            return s
    sys.exit(f"eval_queue: no submission {sid}")


def cmd_wait(a):
    t0 = time.time()
    while True:
        if a.id:
            if find(a.id)["state"] == "done":
                print(str(find(a.id)["dir"] / "feedback.md"))
                return
        else:
            w = [s["id"] for s in subs() if s["state"] == "waiting"]
            if w:
                print("\n".join(w))
                return
        if time.time() - t0 > 60 * a.max_min:
            sys.exit(4)
        time.sleep(15)


def cmd_claim(a):
    got = 0
    for s in subs():
        if s["state"] != "waiting" or (a.max and got >= a.max):
            continue
        try:
            fd = os.open(str(s["dir"] / "CLAIMED"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, time.strftime("%Y-%m-%d %H:%M:%S\n").encode()); os.close(fd)
        got += 1
        print(f"{s['id']}\t{s['dir']}\t{s['method']}\t{s['lineage']}\t{s.get('tier')}\t{','.join(s.get('files', {}))}")
    if not got:
        print("nothing waits", file=sys.stderr)


def cmd_feedback(a):
    s = find(a.id)
    tmp = s["dir"] / f".feedback_{os.getpid()}"
    tmp.write_bytes(Path(a.file).read_bytes())
    os.replace(tmp, s["dir"] / "feedback.md")
    print(str(s["dir"] / "feedback.md"))


def cmd_list(a):
    for s in subs():
        print(f"{s['id']:<58} {s['state']:<8} tier {str(s.get('tier')):<9} {s.get('note') or ''}"[:200])


def cmd_show(a):
    s = find(a.id)
    print(json.dumps({k: v for k, v in s.items() if k != "dir"}, indent=1))
    print("folder:", s["dir"])
    f = s["dir"] / "feedback.md"
    print(f.read_text() if f.exists() else f"(no feedback yet: {s['state']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("submit")
    p.add_argument("--method", required=True); p.add_argument("--lineage", required=True)
    p.add_argument("--tier", default="broad", choices=TIERS); p.add_argument("--note", default="")
    p = sub.add_parser("wait"); p.add_argument("--id", default=""); p.add_argument("--max-min", type=float, default=9)
    p = sub.add_parser("claim"); p.add_argument("--max", type=int, default=0)
    p = sub.add_parser("feedback"); p.add_argument("--id", required=True); p.add_argument("--file", required=True)
    sub.add_parser("list")
    p = sub.add_parser("show"); p.add_argument("--id", required=True)
    a = ap.parse_args()
    {"submit": cmd_submit, "wait": cmd_wait, "claim": cmd_claim, "feedback": cmd_feedback, "list": cmd_list,
     "show": cmd_show}[a.what](a)


if __name__ == "__main__":
    main()
