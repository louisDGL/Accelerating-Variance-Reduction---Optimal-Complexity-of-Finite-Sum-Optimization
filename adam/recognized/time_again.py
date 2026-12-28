"""Times once more the lines of the main table whose machine was disturbed.

The design page (Section 5, "Seconds") says: "A line of timings is made again only if its machine was disturbed or its job was cut: the last undisturbed line counts, and the
tasks timed more than once are listed." A line carries the flag "disturbed" when the witness computation, made between the seeds, varied by more than 10 %, or when the runs had
less than 0.97 of a core (`timing.py`, DISTURBED). This program applies the rule to ALL the lines of the main table that carry the flag, whatever their result, and once only:

  python3 adam/recognized/time_again.py list            writes the list of these lines in <results>/plan/again.json; a second call adds the lines that were not timed yet at
                                                        the first call and changes nothing to those already listed
  python3 adam/recognized/time_again.py run K N         times part K of N of the list: same program, same configurations, same seeds as the first time; the new lines go to
                                                        <results>/timing/jobs/second-K-of-N.jsonl, which is read after the files of the first timings;
                                                        they carry the field "again"
  python3 adam/recognized/time_again.py show            the two lines side by side: the ratio of the seconds, Ramp / tuned Adam, first time and second time
  python3 adam/recognized/time_again.py macros --work DIR --to FILE      the numbers of the report (LaTeX): how much the ratios move, and the counts of the test with the first
                                                        timings only (stats.py is run a second time in DIR, on a copy of the results without the new lines)

A line that was already timed again is never timed a third time, even if the second machine was disturbed too: then the last of the two counts, as `timing.read` does it.
"""
import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blocks  # noqa: E402
import problems  # noqa: E402
import timing  # noqa: E402

LIST = blocks.RES / "plan" / "again.json"
GAPS = ("0.001", "1e-06")


def lines(again):
    """The lines of the main table, ridge 1/n, of the first timings (again False) or of the second ones."""
    out = {}
    for f in sorted(blocks.TIMES.glob("*.jsonl*")):
        for t in blocks.text_of(f).splitlines():
            r = json.loads(t)
            if (r["lam"], r["kind"], r.get("again", False)) == ("main", "main", again) and problems.meta(r["problem"])["suite"] == "cc18":
                out[r["problem"]] = r
    return out


def published():
    """The lines of the published row methods on the tasks of the main table, ridge 1/n, which are timed once: disturbed or not."""
    rows = (json.loads(t) for f in sorted(blocks.TIMES.glob("*.jsonl*")) for t in blocks.text_of(f).splitlines())
    return [bool(r["disturbed"]) for r in rows if r["lam"] == "main" and r["kind"].startswith("published") and problems.meta(r["problem"])["suite"] == "cc18"]


def entry_key(e):
    return e["stack"], e["label"], json.dumps(e.get("cfg"), sort_keys=True)


def batch(e):
    """The batch size that an entry asks for; None: the one of the problem, which `timing.time_problem` writes in the line."""
    return (e.get("cfg") or {}).get("b") or e.get("b")


def cmd_list(a):
    old = json.loads(LIST.read_text()) if LIST.exists() else {"lines": [], "looked_at": []}
    first = lines(False)
    new = sorted(p for p, r in first.items() if p not in old["looked_at"])
    add = [{"problem": p, "witness_max_over_min": round(max(first[p]["witness"]) / min(first[p]["witness"]), 3), "cpu_share": first[p]["cpu_share"],
            "wall_seconds": first[p]["wall_seconds"], "listed": time.strftime("%Y-%m-%d %H:%M:%S")} for p in new if first[p]["disturbed"]]
    old["lines"] += add
    old["looked_at"] = sorted(old["looked_at"] + new)
    LIST.write_text(json.dumps(old, indent=1) + "\n")
    print(f"{len(old['looked_at'])} lines looked at, {len(old['lines'])} flagged ({len(add)} new), {sum(x['wall_seconds'] for x in old['lines']):.0f} s the first time")


def cmd_run(a):
    begin, L, first, there = time.time(), json.loads(LIST.read_text())["lines"], lines(False), lines(True)
    parts, sums = [[] for _ in range(a.parts)], [0.0] * a.parts
    for x in sorted(L, key=lambda x: (-x["wall_seconds"], x["problem"])):         # the longest first, each to the lightest part
        k = sums.index(min(sums))
        parts[k].append(x); sums[k] += x["wall_seconds"]
    box, known = {**timing.machine(), **timing.pin()}, blocks.Known()
    print(json.dumps(box), flush=True)
    for x in sorted(parts[a.part - 1], key=lambda x: x["wall_seconds"]):
        p, left = x["problem"], 60 * a.minutes - (time.time() - begin)
        if p in there:
            print(p, "already timed again: nothing done", flush=True)
            continue
        if left < (1.5 if x["wall_seconds"] < 2700 else 1.1) * x["wall_seconds"]:          # a job lasts 110 minutes at most, the longest line about 95
            print(f"{p}: not started, {left / 60:.0f} minutes left", flush=True)
            continue
        item, missing = timing.make_item(p, "main", "main", lines=known.lines("cc18"))
        same, now = ({entry_key(e): batch(e) for e in x if e["stack"] != "library"} for x in (first[p]["entries"], item["entries"]))
        differ = [k for k in same if k not in now or now[k] not in (None, same[k])]
        if any(e["stack"] == "library" for e in first[p]["entries"]) != item["library"]:      # scikit-learn: chosen by the sizes, not listed in the plan
            differ.append("scikit-learn")
        if missing or differ:                                                   # the second time must be the first one again
            print(f"{p}: NOT TIMED, the entries are not those of the first time: {missing} {differ[:3]}", flush=True)
            continue
        item["entries"] = [e for e in item["entries"] if entry_key(e) in same]
        if a.dry:
            print(f"{p}: {len(item['entries'])} entries, the same as the first time ({len(first[p]['entries'])}), library {item['library']}", flush=True)
            continue
        timing.write_line(blocks.TIMES / f"second-{a.part}-of-{a.parts}.jsonl", {**timing.time_problem(item, box, left), "again": True})
    print(f"{(time.time() - begin) / 60:.1f} minutes", flush=True)


def ratio(r, gap):
    """Seconds of Ramp over seconds of tuned Adam in one line (compiled), None when one of the two has no time."""
    got = {}
    for e in r["entries"]:
        if e["stack"] == "compiled" and e["label"].split("@")[0] in ("grit", "adam_star"):
            v = e.get("to", {}).get(gap)
            if v is not None and v["seconds"] is not None:
                got[e["label"].split("@")[0]] = v["seconds"]
    return got["grit"] / got["adam_star"] if len(got) == 2 else None


def cmd_show(a):
    first, again = lines(False), lines(True)
    f4 = lambda x: "   -  " if x is None else f"{x:6.3f}"  # noqa: E731
    print(f"{'task':16s} " + "  ".join(f"gap {g:6s} first again" for g in GAPS) + "   witness first again")
    for x in json.loads(LIST.read_text())["lines"]:
        p, r, s = x["problem"], first[x["problem"]], again.get(x["problem"])
        w = [max(q["witness"]) / min(q["witness"]) if q else float("nan") for q in (r, s)]
        print(f"{p:16s} " + "  ".join(f"           {f4(ratio(r, g))} {f4(ratio(s, g) if s else None)}" for g in GAPS) + f"   {w[0]:.2f} {w[1]:.2f}")


def first_counts(work):
    """{gap: (won, lost, tied, better/worse/open)} of the tests in seconds of Ramp with the first timings only, by stats.py itself."""
    work = Path(work)
    (work / "timing").mkdir(parents=True, exist_ok=True)
    for name in ("cc18", "ref"):
        if not (work / name).exists():
            (work / name).symlink_to((blocks.RES / name).resolve())
    raw = work / "first.jsonl"
    raw.write_text("".join(t + "\n" for f in sorted(blocks.TIMES.glob("*.jsonl*")) for t in blocks.text_of(f).splitlines() if not json.loads(t).get("again")))
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "timing.py"), "export", str(raw), "--to", str(work / "timing" / "timing.jsonl")], check=True, stdout=subprocess.DEVNULL)
    text = subprocess.run([sys.executable, str(here / "stats.py"), "report", "--results", str(work)], stdout=subprocess.PIPE, text=True).stdout
    out = {}
    for g in ("1e-3", "1e-6"):
        m = re.search(rf"^gap {g}, seconds: (\d+) won .*?, (\d+) lost, (\d+) tied", text, re.M)          # the first one: Ramp against tuned Adam
        out[g] = *map(int, m.groups()), re.search(r"conditions: .* -> (\w+)", text[m.end():])[1].lower()
    return out


def cmd_macros(a):
    L, first, again = json.loads(LIST.read_text())["lines"], lines(False), lines(True)
    side = lambda x: 0 if x is None or abs(math.log(x)) <= math.log(1.1) else 1 if x > 1 else -1      # the tie rule of stats.py: 10 %  # noqa: E731
    out, both = {}, [x["problem"] for x in L if x["problem"] in again]
    out["RecAgainN"], out["RecAgainOf"] = len(both), len(first)
    out["RecAgainTwice"] = sum(bool(again[p]["disturbed"]) for p in both)
    import report_numbers
    out["RecAgainList"] = ", ".join(report_numbers.title(p) + (r"$^*$" if again[p]["disturbed"] else "") for p in sorted(both, key=lambda p: report_numbers.title(p).lower()))
    rows = published()
    out["RecAgainPublishedOf"], out["RecAgainPublished"] = len(rows), sum(rows)
    for g, word in zip(GAPS, ("Three", "Six")):
        r = [(ratio(first[p], g), ratio(again[p], g)) for p in both]
        r = [x for x in r if None not in x]
        move = sorted(abs(math.log(y / x)) for x, y in r)
        out[f"RecAgainMedian{word}"] = f"{100 * (math.exp(statistics.median(move)) - 1):.0f}"
        out[f"RecAgainMax{word}"] = f"{100 * (math.exp(move[-1]) - 1):.0f}"
        out[f"RecAgainMoved{word}"] = sum(side(x) != side(y) for x, y in r)
        out[f"RecAgainCalm{word}"] = sum(m <= math.log(1.2) for m in move)
    counts = first_counts(a.work)
    for g, word in (("1e-3", "Three"), ("1e-6", "Six")):
        for k, v in zip(("Won", "Lost", "Tied", "State"), counts[g]):
            out[f"RecFirst{k}{word}Seconds"] = v
    text = "% written by adam/recognized/time_again.py macros\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
    Path(a.to).write_text(text) if a.to else None
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("list")
    sub.add_parser("show")
    p = sub.add_parser("macros")
    p.add_argument("--work", required=True); p.add_argument("--to", default="")
    p = sub.add_parser("run")
    p.add_argument("part", type=int); p.add_argument("parts", type=int)
    p.add_argument("--minutes", type=float, default=50)
    p.add_argument("--dry", action="store_true", help="only checks that the entries are those of the first time")
    a = ap.parse_args()
    {"list": cmd_list, "run": cmd_run, "show": cmd_show, "macros": cmd_macros}[a.what](a)


if __name__ == "__main__":
    main()
