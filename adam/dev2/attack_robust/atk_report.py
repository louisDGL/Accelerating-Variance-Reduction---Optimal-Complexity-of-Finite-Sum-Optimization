#!/usr/bin/env python3
"""Reads work/plan.json and work/res/*.json (written by atk_plan.py and atk_run.py) and prints the tables of the
robustness attack. Reads files only. Usage: python3 work/atk_report.py [--detail] [--cands a,b]

Figure of a run: candidates and published methods ADDED in the round: passes + matrix passes at the first checkpoint
at or below the target (within 100 passes); roster methods: passes alone (protocol A4.3, A5.3, A6.2).
A cell reaches when at least 60 % of its seeds reach; median with a failed seed counted as infinite.
"""
import argparse, json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "work" / "res"
INF = float("inf")
DATASETS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4",
            "sensorless", "rcv1", "realsim", "mnist"]
SHORT = {"mushrooms": "mush", "phishing": "phish", "connect4": "conn4", "sensorless": "sensl"}


def med(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return INF
    return (v[n // 2 - 1] + v[n // 2]) / 2 if n % 2 == 0 else v[n // 2]


def g(x):
    return "-" if x is None or not math.isfinite(x) else f"{x:.4g}"


def load(ds, phase):
    """The runs of a dataset and phase: the main file and the supplementary ones (<dataset>__<phase>_<tag>.json);
    a (method, seed) pair present twice is kept once (the first file read)."""
    out, seen = None, set()
    for f in sorted(RES.glob(f"{ds}__{phase}*.json")):
        d = json.loads(f.read_text())
        if out is None:
            out = dict(d, runs=[])
        for r in d["runs"]:
            if (r["method"], r["seed"]) in seen and phase != "time":
                continue
            seen.add((r["method"], r["seed"]))
            out["runs"].append(r)
    return out


def settle(points, target):
    """First checkpoint from which every later recorded gap (within 100 passes) stays at or below the target."""
    last_bad = -1
    pts = [p for p in points if p[0] <= 100 + 1e-9]
    for i, p in enumerate(pts):
        if not (isinstance(p[2], (int, float)) and p[2] <= target):
            last_bad = i
    if last_bad + 1 >= len(pts):
        return None
    p = pts[last_bad + 1]
    return [float(p[0]), float(p[3] or 0.0), float(p[1])]


def figs(runs, method, key, added, sum_budget=False):
    """Per seed {seed: figure or inf} of one method; key = 'hit1e-06', 'hit1e-09' or 'settle' (1e-6)."""
    out = {}
    for r in runs:
        if r["method"] != method:
            continue
        if key == "settle" and "error" not in r:
            r[key] = settle(r["points"], 1e-6)
        if "error" in r or r.get(key) is None:
            out[r["seed"]] = INF
            continue
        p, m, _ = r[key]
        v = p + m if added else p
        if sum_budget and p + m > 100:
            v = INF
        out[r["seed"]] = v
    return out


def cell(per_seed):
    v = list(per_seed.values())
    n = len(v)
    k = sum(math.isfinite(x) for x in v)
    reach = n > 0 and k >= 0.6 * n
    return {"n": n, "k": k, "reach": reach, "v": med(v) if reach else INF,
            "lo": min((x for x in v if math.isfinite(x)), default=None),
            "hi": max((x for x in v if math.isfinite(x)), default=None)}


def stable(c, p, rng, draws=2000, size=10):
    """Share of random subsets of `size` seeds (the same seeds for both sides) on which the candidate's cell reaches
    and its median is strictly below the published cell's (or the published cell does not reach)."""
    seeds = sorted(set(c) & set(p)) if p else sorted(c)
    if len(seeds) < size:
        return None
    w = 0
    for _ in range(draws):
        s = rng.sample(seeds, size)
        cc = cell({x: c[x] for x in s})
        pc = cell({x: p[x] for x in s}) if p else {"reach": False, "v": INF}
        w += bool(cc["reach"] and (not pc["reach"] or cc["v"] < pc["v"]))
    return w / draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--cands", default="adam_curv_psi,cc_curv_edge,tad_floor,table_adam_fisher,adam_visit")
    a = ap.parse_args()
    plan = json.loads((HERE / "work" / "plan.json").read_text())
    cands = a.cands.split(",")
    rng = random.Random(0)
    counts = {m: {} for m in cands}
    cells = {m: {} for m in cands}

    def add(m, key, ds, win, text):
        counts[m][key] = counts[m].get(key, 0) + bool(win)
        cells[m].setdefault(key, {})[ds] = text + ("*" if win else "")

    tline = {}
    for ds in DATASETS:
        P = plan[ds]
        pubs = P["pub"]
        # ---------------- readings of the stored cells (reporting seeds 10 to 19)
        reach6 = [c for c in pubs.values() if c["reach6"] and c["fig6"] is not None]
        t6 = min((c["fig6"] for c in reach6), default=INF)
        h6 = min(reach6, key=lambda c: c["fig6"])["method"] if reach6 else None
        reach9 = [c for c in pubs.values() if c["reach9"] and c["fig9"] is not None]
        t9 = min((c["fig9"] for c in reach9), default=INF)
        tpas = min((c["pas6"] for c in reach6), default=INF)              # every published method by passes alone
        reachs = [c for c in pubs.values() if c["reachset"] and c["figset"] is not None]
        ts = min((c["figset"] for c in reachs), default=INF)
        ne = pubs.get("newton_exact")
        tnew = min(t6, ne["pas6"]) if ne and ne["reach6"] else t6         # exact Newton by its passes alone
        tline[ds] = (t6, h6, t9, tnew, tpas)
        for m in cands:
            c = P["cands"].get(m)
            if c is None:
                for key in ("board", "b9", "bset", "dflt", "newton", "allpas", "sum100"):
                    add(m, key, ds, False, "not run")
                continue
            r6 = c["k6"] >= 6 and c["sum6"] is not None
            v6 = c["sum6"] if r6 else INF
            none = not reach6
            add(m, "board", ds, r6 and (none or v6 < t6), g(v6) if r6 else f"fail {c['k6']}/10")
            r9 = c["k9"] >= 6 and c["sum9"] is not None
            add(m, "b9", ds, r9 and (not reach9 or c["sum9"] < t9), g(c["sum9"]) if r9 else f"fail {c['k9']}/10")
            rd = (c.get("dflt_k") or 0) >= 6 and c.get("dflt_sum") is not None
            add(m, "dflt", ds, rd and (none or c["dflt_sum"] < t6), g(c["dflt_sum"]) if rd else f"fail {c.get('dflt_k')}/10")
            rs = c["kset"] >= 6 and c["sumset"] is not None
            add(m, "bset", ds, rs and (not reachs or c["sumset"] < ts), g(c["sumset"]) if rs else f"fail {c['kset']}/10")
            add(m, "newton", ds, r6 and (none or v6 < tnew), g(v6) if r6 else "fail")
            add(m, "allpas", ds, r6 and (none or v6 < tpas), g(v6) if r6 else "fail")
            add(m, "sum100", ds, r6 and v6 <= 100 and (none or v6 < t6), g(v6) if r6 else "fail")
        # ---------------- reruns
        for phase, key6 in (("fresh", "fresh"), ("b512", "b512"), ("b32", "b32")):
            D = load(ds, phase)
            if D is None:
                for m in cands:
                    add(m, key6, ds, False, "pending")
                    if phase == "fresh":
                        add(m, "fresh9", ds, False, "pending"); add(m, "freshsum", ds, False, "pending")
                        add(m, "freshset", ds, False, "pending")
                continue
            runs = D["runs"]
            for tk, suffix in (("hit1e-06", ""), ("hit1e-09", "9"), ("settle", "set")):
                if suffix and phase != "fresh":
                    continue
                pubcells, pubseeds = {}, {}
                for pm in sorted({r["method"] for r in runs} - set(P["cands"])):
                    ps = figs(runs, pm, tk, pubs[pm]["added"])
                    pubcells[pm], pubseeds[pm] = cell(ps), ps
                reachp = {pm: c for pm, c in pubcells.items() if c["reach"]}
                tp = min((c["v"] for c in reachp.values()), default=INF)
                hp = min(reachp, key=lambda pm: reachp[pm]["v"]) if reachp else None
                if a.detail:
                    print(f"{ds} {phase} {tk.replace('hit', '')}: published " + "; ".join(
                        f"{pm} {g(c['v']) if c['reach'] else 'fail'} [{g(c['lo'])}, {g(c['hi'])}] {c['k']}/{c['n']}"
                        for pm, c in pubcells.items()) + f" -> target {g(tp)} ({hp})")
                for m in cands:
                    if m not in P["cands"]:
                        add(m, key6 + suffix, ds, False, "not run")
                        if phase == "fresh" and not suffix:
                            add(m, "freshsum", ds, False, "not run")
                        continue
                    cs = figs(runs, m, tk, True)
                    if not cs:
                        c0 = P["cands"][m]
                        add(m, key6 + suffix, ds, False,
                            "not rerun (fails at b=128)" if c0["k6"] < 0.6 * c0["n"] else "not rerun")
                        continue
                    cc = cell(cs)
                    win = cc["reach"] and (hp is None or cc["v"] < tp)
                    st = ""
                    if phase == "fresh" and not suffix:
                        s = stable(cs, pubseeds.get(hp), rng)
                        st = f" s={s:.2f}" if s is not None else ""
                        left = sum(r.get("left6", False) for r in runs if r["method"] == m)
                        st += f" left {left}" if left else ""
                    add(m, key6 + suffix, ds, win, (g(cc["v"]) if cc["reach"] else "fail") + f" {cc['k']}/{cc['n']}" + st)
                    if a.detail:
                        print(f"     {m:<18} {g(cc['v']) if cc['reach'] else 'fail'} [{g(cc['lo'])}, {g(cc['hi'])}] "
                              f"{cc['k']}/{cc['n']} better: {'YES' if win else 'no'}{st}")
                    if phase == "fresh" and not suffix:
                        cb = cell(figs(runs, m, tk, True, sum_budget=True))
                        add(m, "freshsum", ds, cb["reach"] and (hp is None or cb["v"] < tp),
                            (g(cb["v"]) if cb["reach"] else "fail") + f" {cb['k']}/{cb['n']}")
        # ---------------- seconds (one process, seed 20, to 1e-6, median of three repetitions)
        fa = RES / f"{ds}__time_all.json"      # every method timed in ONE job (same node); else the first timings
        D = json.loads(fa.read_text()) if fa.exists() else load(ds, "time")
        if D is None:
            for m in cands:
                add(m, "sec", ds, False, "pending")
        else:
            sec = {}
            for r in D["runs"]:
                h = r.get("hit1e-06")
                sec.setdefault(r["method"], []).append(h[2] if h else INF)
            sec = {m: med(v) for m, v in sec.items()}
            F = load(ds, "fresh")
            best = None
            if F:                                   # the published method that sets the fresh-seed target
                pc = {pm: cell(figs(F["runs"], pm, "hit1e-06", pubs[pm]["added"]))
                      for pm in {r["method"] for r in F["runs"]} - set(P["cands"])}
                pc = {pm: c for pm, c in pc.items() if c["reach"]}
                best = min(pc, key=lambda pm: pc[pm]["v"]) if pc else None
            fastest = min((s for pm, s in sec.items() if pm not in P["cands"]), default=INF)
            if a.detail:
                print(f"{ds} seconds to 1e-6 (seed 20, one process): " + "; ".join(f"{m} {g(s)}" for m, s in sec.items())
                      + f" | target holder on fresh seeds: {best}")
            for m in cands:
                if m not in sec:
                    add(m, "sec", ds, False, "-"); add(m, "secany", ds, False, "-")
                    continue
                sb = sec.get(best, INF) if best else INF
                add(m, "sec", ds, math.isfinite(sec[m]) and sec[m] < sb, f"{g(sec[m])} vs {g(sb)}")
                add(m, "secany", ds, math.isfinite(sec[m]) and sec[m] < fastest, f"{g(sec[m])} vs {g(fastest)}")

    print("\nTargets on the reporting seeds (stored cells): " + "; ".join(
        f"{SHORT.get(ds, ds)} {g(t[0])} ({t[1]}), 1e-9 {g(t[2])}, Newton passes alone {g(t[3])}, all by passes {g(t[4])}"
        for ds, t in tline.items()))
    keys = [("board", "scoreboard reading, seeds 10-19"), ("fresh", "fresh seeds 20-39, both sides rerun"),
            ("freshsum", "fresh seeds, sum > 100 is a failure"), ("fresh9", "fresh seeds, gap 1e-9"),
            ("freshset", "fresh seeds, settled below 1e-6 (never above again)"),
            ("bset", "settled below 1e-6, seeds 10-19"),
            ("b512", "b = 512, selected cfg, seeds 20-29"), ("b32", "b = 32, selected cfg, seeds 20-29"),
            ("b9", "gap 1e-9, seeds 10-19"), ("dflt", "default rule vs tuned published, seeds 10-19"),
            ("newton", "exact Newton by passes alone"), ("allpas", "every published method by passes alone"),
            ("sum100", "budget 100 on passes + matrix"), ("sec", "seconds vs the fresh target holder"),
            ("secany", "seconds vs the fastest of the rerun published")]
    print("\n| reading | " + " | ".join(cands) + " |\n|---|" + "---|" * len(cands))
    for k, label in keys:
        print(f"| {label} | " + " | ".join(str(counts[m].get(k, "-")) for m in cands) + " |")
    for m in cands:
        print(f"\n### {m}\n\n| reading | " + " | ".join(SHORT.get(d, d) for d in DATASETS) + " |\n|---|" + "---|" * len(DATASETS))
        for k, label in keys:
            print(f"| {label} ({counts[m].get(k, '-')}) | " + " | ".join(cells[m].get(k, {}).get(d, "-") for d in DATASETS) + " |")


if __name__ == "__main__":
    main()
