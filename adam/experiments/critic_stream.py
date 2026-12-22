"""Critic of the design "stream" (SkewCap, paper/adam/notes/design_stream.md), Adam study, 2026-12-22.

Reuses the designer's code (adam/experiments/proto_stream.py: problems, rules, schedule, runner) WITHOUT changing it,
and adds:
  * tune_fine: the designer's lr protocol (ratio-2 grid of 7, edge extension, +-sqrt 2 refinement; criterion = mean
    final metric on tuning seeds 0, 1), then ONE finer step (+-2^(1/4) around the selected rate), applied to EVERY
    method; both selections are reported on the reporting seeds 10-14 (common random numbers);
  * extra baselines (Adam with other betas) and a placebo (SkewCap with the offset of the opposite sign);
  * an anisotropic, rotated-feature variant of problem S2 (x = A z, A = Q diag(scales)); the model stays well
    specified and the excess population loss is unchanged in meaning.

Parts (run from the repository root; one RESULT line of JSON per task on stdout, and --out collects them):
  python3 adam/experiments/critic_stream.py --part head  --workers 16  # S2 instance 777, b = 128, 256 (headline)
  python3 adam/experiments/critic_stream.py --part inst  --workers 24  # fresh S2 instances 101, 202, 303
  python3 adam/experiments/critic_stream.py --part hard  --workers 20  # rotated anisotropic features, T = 3e4, b = 1024
  python3 adam/experiments/critic_stream.py --part s1    --workers 14  # unigram S1: SkewCap vs published repairs
  python3 adam/experiments/critic_stream.py --part extra --workers 7   # Adam (0.9, 0.995) on the other S2 cells
  python3 adam/experiments/critic_stream.py --part show  --out FILE    # tables from collected RESULT lines
Default --out: /tmp/adam-study/critic-stream/critic_stream.jsonl (outside the repository; on a cluster node this is
the node's local disk, so collect the RESULT lines from stdout).

Results of the run of 2026-12-22, 20:50-21:09 (5 cluster jobs, 81 tasks; excess population loss or KL, mean of seeds
10-14; "fine" = after the extra 2^(1/4) step; margins are paired, against the best FINE-tuned baseline of the cell):
  reproduction: the designer's protocol gives his numbers to all printed digits (S2 777: SkewCap-fast (0.95, 0.95)
    0.0035229 at b = 128, 0.0018976 at b = 256; AMSGrad 0.0035822; Adam (0.9, 0.99) 0.0019642; S1: SGDM 0.0054713).
  S2 instance 777: b = 128 -1.17 % (t = -1.5, 4/5 seeds) and b = 256 -1.97 % (t = -5.3, 5/5) against Adam (0.9, 0.995)
    (designer: -1.7 % and -3.4 %); b = 1024 -0.44 % (t = -2.3); T = 3e4, b = 256 -2.0 % (t = -5.0; Adam (0.9, 0.995)
    is +1.3 % there); placebo with the opposite sign +314 % (b = 128; lr at the end of the edge extension), +169 % (b = 256).
  fresh instances 101 / 202 / 303: b = 256 -1.14 (t = -1.9, 3/5) / -2.25 (5/5) / -3.49 % (5/5) against Adam (0.9, 0.995)
    (part extra; against Adam (0.9, 0.999) -2.56 / -3.44 / -4.26 %); b = 128 +0.37 / +1.38 / -2.28 % against the best of
    Adam (0.9, 0.999), (0.9, 0.99), AMSGrad (Adam (0.9, 0.995) not run at b = 128).
  rotated anisotropic features (scales 0.3-3): +9.65 % (b = 128), +5.93 % (b = 256), 0/5 seeds each.
  flatter class prior s = 0.8, b = 256: -0.31 % (t = -0.7).
  S1 unigram, same betas: Coupled-Adam-type (0.9, 0.95) beats SkewCap (0.95, 0.95) by 8.7 % (b = 64) and 1.9 % (b = 512);
    AMSGrad (0.9, 0.95) beats it by 15 % at b = 512 (loses by 52 % at b = 64); Adam (0.9, 0.95) at b = 512 goes from
    0.00501 (designer's grid) to 0.00160 with the finer step (sharp optimum), so "-78 % vs Adam" becomes -32 %.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "adam", "experiments"))
import proto_stream as ps  # noqa: E402  (designer's prototype, read-only)

TUNE, REP = (0, 1), (10, 11, 12, 13, 14)


class AdamSkewNeg(ps.AdamSkew):
    """Placebo: the SkewCap rule with the offset of the OPPOSITE sign (same magnitude, same cap)."""

    def __init__(self, shape, **hp):
        super().__init__(shape, **hp)
        self.c = -self.c


class CoupledAdam(ps.Rule):
    """Adam whose second moment is shared across the coordinates of a row (the vocabulary of the unigram model): the
    remedy "sharing the second moment across the vocabulary as in Coupled Adam" listed by Kar (arXiv:2609.37535,
    Sec. 7, read on the rendered page 7).  My implementation of that sentence; the original Coupled Adam paper
    (Stollenwerk and Stollenwerk 2025) was NOT opened."""

    def __init__(self, shape, b1=0.9, b2=0.95, eps=1e-8):
        super().__init__(shape, b1=b1, b2=b2, eps=eps)
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m, self.v = np.zeros(shape), np.zeros(shape)

    def direction(self, g, t):
        self.m *= self.b1
        self.m += (1 - self.b1) * g
        self.v *= self.b2
        self.v += (1 - self.b2) * g * g
        vbar = self.v.mean(axis=1, keepdims=True)
        return (self.m / (1 - self.b1 ** t)) / (np.sqrt(vbar / (1 - self.b2 ** t)) + self.eps)


ps.METHODS.update({
    "amsgrad_0.9_0.95": (ps.Adam, dict(b1=0.9, b2=0.95, amsgrad=True), "ada"),
    "coupled_0.9_0.95": (CoupledAdam, dict(b1=0.9, b2=0.95), "ada"),
    "adam_0.95_0.99": (ps.Adam, dict(b1=0.95, b2=0.99), "ada"),
    "adam_0.9_0.995": (ps.Adam, dict(b1=0.9, b2=0.995), "ada"),
    "adam_0.9_0.98": (ps.Adam, dict(b1=0.9, b2=0.98), "ada"),
    "negcapf_0.95_0.95": (AdamSkewNeg, dict(b1=0.95, b2=0.95, bs=0.9999, cap=True, center="fast"), "ada"),
})


class AnisoLogistic(ps.ImbalancedLogistic):
    """Problem S2 seen through x = A z, A = Q diag(geomspace(lo, hi, d)), Q a random rotation (seeded by the
    instance): the Bayes posterior is unchanged (computed from z by the parent), the model softmax(W x + c) stays
    well specified (W = M A^-1), but the features are rotated and anisotropic (condition number (hi/lo)^2)."""

    def __init__(self, lo=0.3, hi=3.0, **kw):
        super().__init__(**kw)
        rng = np.random.default_rng(int(kw.get("inst", 12345)) + 99991)
        Q = np.linalg.qr(rng.normal(size=(self.d, self.d)))[0]
        self.A = Q * np.geomspace(lo, hi, self.d)[None, :]
        self.Xt = self.Xt @ self.A.T

    def stream(self, seeds):
        for X, Y in super().stream(seeds):
            yield X @ self.A.T, Y


def make_problem(cfg):
    cfg = dict(cfg)
    kind = cfg.pop("kind", "s2")
    if kind == "aniso":
        return AnisoLogistic(**cfg)
    if kind == "s1":
        return ps.Unigram(**cfg)
    return ps.ImbalancedLogistic(**cfg)


def tune_fine(problem, method, key="excess"):
    kind = ps.METHODS[method][2]
    tried = {}

    def evaluate(lrs):
        lrs = [x for x in lrs if x not in tried]
        if not lrs:
            return
        met, _, div, _, _ = ps.run(problem, method, lrs, TUNE)
        vals = met[key].reshape(len(lrs), len(TUNE))
        dv = div.reshape(len(lrs), len(TUNE))
        for i, x in enumerate(lrs):
            v = vals[i]
            tried[x] = float(np.inf) if (dv[i].any() or not np.isfinite(v).all()) else float(np.mean(np.abs(v)))

    evaluate(ps.grid_for(kind))                     # designer's protocol, verbatim
    for _ in range(3):
        best = min(tried, key=tried.get)
        lo, hi = min(tried), max(tried)
        if best == lo:
            evaluate([lo / 2])
        elif best == hi:
            evaluate([hi * 2])
        else:
            break
    best = min(tried, key=tried.get)
    evaluate([best * math.sqrt(2), best / math.sqrt(2)])
    lr_d = min(tried, key=tried.get)
    n_d = len(tried)
    evaluate([lr_d * 2 ** 0.25, lr_d / 2 ** 0.25])  # one finer step, same for every method
    lr_f = min(tried, key=tried.get)
    lrs = [lr_d] if lr_f == lr_d else [lr_d, lr_f]
    met, _, div, _, _ = ps.run(problem, method, lrs, REP)
    v = met[key].reshape(len(lrs), len(REP))
    rep_d = [float(x) for x in v[0]]
    rep_f = [float(x) for x in v[-1]]
    edge = lr_f in (min(tried), max(tried))
    return dict(method=method, lr_designer=lr_d, n_designer=n_d, rep_designer=rep_d, lr_fine=lr_f, n_fine=len(tried),
                rep_fine=rep_f, best_at_edge=bool(edge), diverged=int(div.sum()),
                tuning={f"{x:.6g}": tried[x] for x in sorted(tried)})


def _task(args):
    cfg, method = args
    np.seterr(all="ignore")
    t0 = time.time()
    res = tune_fine(make_problem(cfg), method, "kl" if cfg.get("kind") == "s1" else "excess")
    res["cfg"] = cfg
    res["secs"] = time.time() - t0
    return res


HEAD_METHODS = ["skewcapf_0.95_0.95", "skewcapf_0.9_0.99", "amsgrad_0.9_0.999", "adam_0.9_0.999", "adam_0.9_0.99",
                "adam_0.95_0.99", "adam_0.9_0.995", "negcapf_0.95_0.95"]
CORE = ["skewcapf_0.95_0.95", "amsgrad_0.9_0.999", "adam_0.9_0.999", "adam_0.9_0.99", "adam_0.9_0.995"]


def tasks_for(part):
    base = dict(K=100, d=20, s=1.2, r=3.0, T=10000)
    if part == "head":
        return [(dict(base, b=b, inst=777), m) for b in (256, 128) for m in HEAD_METHODS]
    if part == "inst":
        return [(dict(base, b=b, inst=i), m) for i in (101, 202, 303) for b in (256, 128) for m in CORE[:4]]
    if part == "hard":
        t = [(dict(base, b=1024, inst=777), m) for m in CORE[:4]]
        t += [(dict(base, b=256, inst=777, T=30000), m) for m in CORE[:4]]
        t += [(dict(base, b=b, inst=777, kind="aniso"), m) for b in (256, 128) for m in CORE[:4]]
        t += [(dict(base, b=256, inst=777, s=0.8), m) for m in CORE[:4]]
        return t
    if part == "extra":                              # the strongest baseline of instance 777 on the other cells
        t = [(dict(base, b=256, inst=i), "adam_0.9_0.995") for i in (101, 202, 303)]
        t += [(dict(base, b=256, inst=777, T=30000), "adam_0.9_0.995"), (dict(base, b=1024, inst=777), "adam_0.9_0.995")]
        t += [(dict(base, b=b, inst=777, kind="aniso"), "adam_0.9_0.995") for b in (128, 256)]
        return t
    if part == "s1":                                 # rare-token repair against the PUBLISHED repairs at beta2 = 0.95
        ms = ["skewcap_0.9_0.95", "skewcap_0.95_0.95", "adam_0.9_0.95", "amsgrad_0.9_0.95", "coupled_0.9_0.95",
              "adopt_0.999", "sgdm"]
        return [(dict(kind="s1", V=5000, s=1.0, b=b, T=10000), m) for b in (64, 512) for m in ms]
    raise SystemExit("unknown part")


def stats(res, ref):
    """mean, s.e. of the fine-tuned method, and paired relative difference against ref (fine-tuned)."""
    a, r = np.array(res["rep_fine"]), np.array(ref["rep_fine"])
    d = a - r
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if d.std(ddof=1) > 0 else float("nan")
    return a.mean(), a.std(ddof=1) / math.sqrt(len(a)), d.mean() / r.mean(), t, int((d < 0).sum())


def show(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    groups = {}
    for r in rows:
        cfg = dict(r["cfg"])
        groups.setdefault(json.dumps(cfg, sort_keys=True), []).append(r)
    for g, rs in sorted(groups.items()):
        print("\n==", g)
        rs.sort(key=lambda r: np.mean(r["rep_fine"]))
        sk = [r for r in rs if r["method"] == "skewcapf_0.95_0.95"]
        base = [r for r in rs if not r["method"].startswith(("skew", "neg"))]
        bestb = min(base, key=lambda r: np.mean(r["rep_fine"])) if base else None
        for r in rs:
            md, mf = np.mean(r["rep_designer"]), np.mean(r["rep_fine"])
            se = np.std(r["rep_fine"], ddof=1) / math.sqrt(len(r["rep_fine"]))
            line = (f"  {r['method']:<20} designer lr={r['lr_designer']:.4g} ({r['n_designer']}) {md:.7f} | "
                    f"fine lr={r['lr_fine']:.4g} ({r['n_fine']}) {mf:.7f} +- {se:.1e}{' EDGE' if r['best_at_edge'] else ''}")
            if bestb is not None and r is not bestb:
                _, _, rel, t, nwin = stats(r, bestb)
                line += f"  vs best baseline {bestb['method']}: {100 * rel:+.2f} % (t={t:.1f}, better on {nwin}/5)"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="/tmp/adam-study/critic-stream/critic_stream.jsonl")
    args = ap.parse_args()
    if args.part == "show":
        show(args.out)
        return
    tasks = tasks_for(args.part)
    t0 = time.time()
    try:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        fh = open(args.out, "a")
    except OSError:
        fh = None
    from multiprocessing import Pool
    with Pool(max(1, min(args.workers, len(tasks)))) as pool:
        for res in pool.imap_unordered(_task, tasks):
            line = json.dumps(res, separators=(",", ":"))
            print("RESULT " + line, flush=True)
            if fh:
                fh.write(line + "\n")
                fh.flush()
    print(f"done {args.part} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
