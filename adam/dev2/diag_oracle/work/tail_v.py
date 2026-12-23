"""Diagnosis (a): what table_adam's second moment v is in the tail. Runs table_adam (or table_adam_white with --white)
at a given configuration, one seed, and at every whole pass records (diagnostic computations, not charged):
  gap; median over coordinates of |mhat|/sqrt(vhat) (1 = sign-like, about 0.42 = white noise at beta = 0.7);
  median of sqrt(vhat)/|grad F(W)|, of sqrt(vhat)/sqrt(v_tab(W)) (v_tab: second moment of the per-sample gradients at
  W, i.e. the second moment read off a table) and of sqrt(vhat)/sigma_saga (sigma_saga: standard deviation of the
  SAGA estimator at the current table, estimated on 20 batches);
  the Spearman correlation over coordinates of vhat with diag H(W) and with v_tab;
  lr_t and the median length per coordinate of the step.
Usage: python3 tail_v.py <dataset> <lr> <q> [seed] [passes] [--white]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oracle_lib as ol  # noqa: E402

core = ol.core
sys.path.insert(0, os.path.join(ol.BENCH, "methods"))
import table_adam as ta  # noqa: E402


def spearman(a, b):
    ra = np.argsort(np.argsort(a.ravel()))
    rb = np.argsort(np.argsort(b.ravel()))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ds, lr0, q = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else 0
    passes = float(sys.argv[5]) if len(sys.argv) > 5 and not sys.argv[5].startswith("--") else 100
    prob, X, y, Wref = ol.load(ds)
    n, d, K, lam, b = prob.n, prob.d, prob.K, prob.lam, prob.b
    rec = core.Recorder(prob, budget=passes, stop_gap=1e-9)
    out = []
    nextp = [2.0]
    rng = np.random.default_rng(123)

    def diag(W, st, t, info, ratio):
        P = ol.probs(X, W)
        Rr = P.copy()
        Rr[np.arange(n), y] -= 1.0
        g = (Rr.T @ X) / n + lam * W
        vt = ((Rr * Rr).T @ (X * X)) / n
        hd = ((P * (1 - P)).T @ (X * X)) / n + lam
        vh = st["v"] / (1 - ta.BETA2 ** (t + 1))
        sv = np.sqrt(vh)
        # SAGA noise at the current table
        R = info["R"]
        samp = []
        for _ in range(20):
            idx = rng.choice(n, b, replace=False)
            cur = Rr[idx]
            samp.append(((cur - R[idx]).T @ X[idx]) / b - ((Rr - R).T @ X) / n)
        sig = np.sqrt(np.mean(np.square(samp), axis=0))
        f = float((np.log(np.exp(X @ W.T - (X @ W.T).max(1, keepdims=True)).sum(1)) + (X @ W.T).max(1)
                   - (X @ W.T)[np.arange(n), y]).mean() + 0.5 * lam * np.vdot(W, W))
        gap = (f - prob.fref) / (prob.f0 - prob.fref)
        msk = sv > 0
        med = lambda a: float(np.median(a[msk]))
        lr = lr0 * q ** (t * b / n)
        return {"passes": round(info["passes"], 2), "gap": gap, "lr_t": lr,
                "med_|m|/sqrt(v)": med(np.abs(ratio)),
                "med_sqrt(v)/|grad|": med(sv / np.maximum(np.abs(g), 1e-300)),
                "med_sqrt(v)/sqrt(v_tab)": med(sv / np.sqrt(np.maximum(vt, 1e-300))),
                "med_sqrt(v)/sigma_saga": med(sv / np.maximum(sig, 1e-300)),
                "med_|grad|/sigma_saga": med(np.abs(g) / np.maximum(sig, 1e-300)),
                "spearman(v,diagH)": spearman(vh[msk], hd[msk]), "spearman(v,v_tab)": spearman(vh[msk], vt[msk]),
                "med_step_len": float(np.median(np.abs(lr * ratio[msk]))),
                "dist_to_ref_med": float(np.median(np.abs(W - Wref)))}

    def step(state, W, omega, t, info):
        if t == 0:
            state["m"], state["v"] = np.zeros_like(W), np.zeros_like(W)
        lr = lr0 * q ** (t * b / n)
        r = ta.adam_ratio(state, omega, t + 1, ta.BETA1, ta.BETA2, ta.EPS)
        if info["passes"] >= nextp[0]:
            out.append(diag(W, state, t, info, r))
            print(json.dumps(out[-1]), flush=True)
            nextp[0] = np.floor(info["passes"]) + (1 if info["passes"] < 10 else 5)
        return core.gauge(lr * r)

    core.saga_run(prob, {"lr": lr0, "q": q}, seed, rec, step, b=b, order="iid")
    os.makedirs(os.path.join(HERE, "tail"), exist_ok=True)
    with open(os.path.join(HERE, "tail", f"{ds}_table_adam_s{seed}.json"), "w") as f:
        json.dump({"dataset": ds, "lr": lr0, "q": q, "seed": seed, "rows": out}, f, indent=1)


if __name__ == "__main__":
    main()
