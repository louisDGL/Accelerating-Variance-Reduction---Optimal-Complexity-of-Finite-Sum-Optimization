#!/usr/bin/env python3
"""Scoreboard of the second round: every development method measured by the evaluator, in one table.

Run by the evaluator from the root of its private copy, after each sweep of the registered procedure:
  python3 adam/tools/scoreboard.py [--lam main|ill] [--baselines newton_exact,...] [--methods a,b] [--out FILE]

It reads the ten-seed cells of THIS tree with the functions of dev_score.py (same rule: protocol A4.3; a figure is
the median over the seeds of passes + matrix passes to 1e-6; a method reaches with at least 6 seeds of 10) and
the targets from the stored results of the repository.
  --baselines   methods of this tree that are PUBLISHED methods added during the round (protocol A4.6, A5.3). Their
                figures (passes + matrix passes) lower the targets where they are below the stored ones; the lowered
                targets are written to the shared file extra_targets.json, which dev_score.py reads in every private
                copy. They are not ranked. The list is kept from call to call, and every submission of the queue
                whose label is "published" joins it by itself; --drop a,b removes a replaced file for good.
  --methods     the methods to rank (default: every method that has a result in this tree, is not a baseline and
                is not a method of the stored roster).
The table goes to the shared file SCOREBOARD_<lam>.md next to the queue (and to --out), with a machine-readable
copy scoreboard_<lam>.json. Every figure is a development result (A4.2).
"""
import argparse, json, math, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_score as D  # noqa: E402

SHORT = {"mushrooms": "mush", "phishing": "phish", "codrna": "codrna", "shuttle": "shuttle", "ijcnn1": "ijcnn1",
         "protein": "protein", "w8a": "w8a", "seismic": "seismic", "connect4": "conn4", "sensorless": "sensl",
         "rcv1": "rcv1", "realsim": "realsim", "news20": "news20", "mnist": "mnist"}


def write_atomic(path, text):
    tmp = Path(str(path) + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lam", default="main", choices=("main", "ill"))
    ap.add_argument("--baselines", default=None); ap.add_argument("--methods", default="")
    ap.add_argument("--drop", default="", help="added baselines to leave out from now on (a replaced file)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = D.eval_base()
    base.mkdir(parents=True, exist_ok=True)
    repo = D.repo_root()
    datasets = D.HELD_OUT + (["mnist"] if a.lam == "main" else [])

    who = {}
    for d in sorted((base / "inbox").glob("*/request.json")):
        try:
            r = json.loads(d.read_text())
            who[r["method"]] = (r.get("lineage", "?"), r.get("tier", "?"))
        except (OSError, ValueError, KeyError):
            pass
    xf = base / "extra_targets.json"
    try:
        allx = json.loads(xf.read_text())
    except (OSError, ValueError):
        allx = {}
    # the added published baselines: those given now or earlier, and every submission of label "published"
    dropped = sorted(set(allx.get("dropped_" + a.lam, [])) | {b for b in a.drop.split(",") if b})
    bl = sorted((set(allx.get("baselines_" + a.lam, [])) | {b for b in (a.baselines or "").split(",") if b}
                 | {m for m, (_, tier) in who.items() if tier == "published"}) - set(dropped))
    x = {}
    for ds in datasets:
        e = {"v": None, "method": None, "v9": None, "method9": None}
        for b in bl:
            c, _ = D.read_method(ds, a.lam, b)
            if c is None or c["tuned"] is None:
                continue
            r6, r9 = c["tuned"]["1e-6"], c["tuned"]["1e-9"]
            if r6["reach"] and (e["v"] is None or r6["v"] < e["v"]):
                e["v"], e["method"] = r6["v"], b
            if r9["reach"] and (e["v9"] is None or r9["v"] < e["v9"]):
                e["v9"], e["method9"] = r9["v"], b
        if e["v"] is not None or e["v9"] is not None:
            x[ds] = e
    new_all = dict(allx)
    new_all[a.lam], new_all["baselines_" + a.lam], new_all["dropped_" + a.lam] = x, bl, dropped
    if new_all != allx:
        write_atomic(xf, json.dumps(new_all, indent=1))
    tg = D.apply_extra(D.stored_targets(repo, a.lam, datasets)[0], D.load_extra(a.lam))

    roster = {f.stem for f in (repo / "adam" / "bench" / "methods").glob("*.py")}
    if a.methods:
        names = [m for m in a.methods.split(",") if m]
    else:
        names = sorted({f.stem for f in (D.ROOT / "adam" / "results" / "bench" / "scaled" / a.lam).glob("*/*.json")
                        if "__" not in f.stem and not f.stem.startswith("_")} - roster - set(bl))
    try:                                   # verdicts of the auditor: {method: {"verdict": "pass|doubt|fail", "note": ...}}
        audit = json.loads((base / "audit.json").read_text())
    except (OSError, ValueError):
        audit = {}
    counted = [ds for ds in datasets if not tg[ds]["lacking"]]
    rows = []
    for m in names:
        s = D.score(m, a.lam, datasets, tg)
        ratios = [s["per"][ds]["v"] / tg[ds]["t6"] for ds in counted
                  if s["per"][ds].get("v") is not None and math.isfinite(tg[ds]["t6"])]
        s["geo"] = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else None
        s["n_ratio"] = len(ratios)
        s["reached"] = sum(bool(s["per"][ds].get("reach")) for ds in counted)
        s["ran_counted"] = sum(s["per"][ds]["state"] == "run" for ds in counted)
        rows.append(s)
    rows.sort(key=lambda s: (-s["wins"], -s["reached"], s["geo"] if s["geo"] is not None else 9e9))

    def cell(s, ds):
        p = s["per"][ds]
        if p["state"] != "run":
            return "-"
        if not p["reach"]:
            return f"fail {p['k']}/10"
        return f"{D.g(p['v'])}{'*' if p['better'] else ''}" + ("" if p["k"] == 10 else f" ({p['k']}/10)")

    L = [f"# Scoreboard of the second round, lam = {a.lam} (development results, protocol A4.2)", "",
         f"Written {time.strftime('%d %b %Y, %H:%M')} by `adam/tools/scoreboard.py` from the evaluator's own runs of the "
         f"registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over "
         f"the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; "
         f"`fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below "
         f"the target. {len(counted)} datasets are counted ({', '.join(d for d in datasets if d not in counted) or 'none'}"
         f" not counted: published cells lack). The goal of the round is at least 8.", "",
         "## Targets (best published method; `added` = a published method added during the round, counted with its "
         "matrix passes)", ""]
    L.append("| " + " | ".join(SHORT[d] for d in counted) + " |")
    L.append("|" + "---|" * len(counted))
    L.append("| " + " | ".join((f"{D.g(tg[d]['t6'])} ({tg[d]['m6']})" if tg[d]["m6"] else "none reaches")
                               for d in counted) + " |")
    L += ["", f"Added published baselines measured in this tree: {', '.join(bl) or 'none yet'}.", "",
          "## Ranking", "",
          "Columns: better = datasets strictly below the target; +base = the same against published methods and "
          "study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the "
          "tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets "
          "where both reach (below 1 is better; it says how far a method is where the count does not move).", "",
          "Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; "
          "empty = not read yet; reasons in paper/adam/notes/v2_audit.md).", "",
          "| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | "
          + " | ".join(SHORT[d] for d in counted) + " |", "|" + "---|" * (11 + len(counted))]
    for i, s in enumerate(rows, 1):
        lin, tier = who.get(s["method"], ("?", "?"))
        s["audit"] = str((audit.get(s["method"]) or {}).get("verdict", "")) if isinstance(audit, dict) else ""
        L.append(f"| {i} | `{s['method']}` | {lin} ({tier}) | {s['audit']} | **{s['wins']}** | {s['wins2']} | {s['wins9']} | {s['wd']} | "
                 f"{s['reached']} | {s['ran_counted']} | {D.g(s['geo']) if s['geo'] else '-'} ({s['n_ratio']}) | "
                 + " | ".join(cell(s, d) for d in counted) + " |")
    L += ["", "## Frontier: the best development figure on each dataset", "",
          "| dataset | target | best development figure | method | methods below the target |", "|---|---|---|---|---|"]
    for ds in counted:
        best = min((s for s in rows if s["per"][ds].get("v") is not None), key=lambda s: s["per"][ds]["v"], default=None)
        below = [s["method"] for s in rows if s["per"][ds].get("better")]
        L.append(f"| {ds} | {D.g(tg[ds]['t6']) if tg[ds]['m6'] else 'none reaches'} | "
                 f"{D.g(best['per'][ds]['v']) if best else '-'} | {('`' + best['method'] + '`') if best else '-'} | "
                 f"{len(below)}: {', '.join(below[:8])}{' ...' if len(below) > 8 else ''} |")
    L += ["", f"{len(rows)} methods ranked. Every count above was computed on the datasets that were used to design "
          f"the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).", ""]
    text = "\n".join(L)
    write_atomic(base / f"SCOREBOARD_{a.lam}.md", text)
    write_atomic(base / f"scoreboard_{a.lam}.json", json.dumps(
        {"written": time.strftime("%Y-%m-%d %H:%M"), "lam": a.lam, "baselines": bl,
         "targets": {d: {"v": tg[d]["t6"] if math.isfinite(tg[d]["t6"]) else None, "method": tg[d]["m6"]} for d in counted},
         "methods": [{k: s[k] for k in ("method", "audit", "wins", "wins2", "wins9", "wd", "reached", "ran_counted", "geo", "per")}
                     | {"lineage": who.get(s["method"], ("?", "?"))[0], "tier": who.get(s["method"], ("?", "?"))[1]}
                     for s in rows]}, indent=1))
    if a.out:
        write_atomic(Path(a.out), text)
    print(text)


if __name__ == "__main__":
    main()
