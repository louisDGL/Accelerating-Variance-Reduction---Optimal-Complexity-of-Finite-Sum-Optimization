"""Two-batch study on the Slurm cluster: every phase cut in independent shards (written 2026-12-10).

A phase is a list of shards, a shard a short list of tasks; a task is a tuple given to the phase's function (the
functions of phaseA_mean_field.py, phaseB_dynamics.py, phaseC_cooldown.py, phaseD_momentum.py, and three new ones
below). A shard writes results/bias_law/two_batch/shards/<phase>/<index>.pkl through a temporary file and os.replace,
and does nothing if the file exists: a requeued or resubmitted task is harmless.

    python3 tb_slurm.py count  PHASE          number of shards (for sbatch --array=0-(count-1))
    python3 tb_slurm.py run    PHASE INDEX    one shard (what the workers of tb_pool.py call)
    python3 tb_slurm.py status                done / total per phase, and the missing indices
    python3 tb_slurm.py merge  PHASE|all      rebuilds the result files read by analyze.py (tb_merge.py)

TB_SMOKE=1 shrinks every size (a few seconds per shard, written to shards_smoke/): used to test the code paths.
"""
import os
import pickle
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "bias_law", "two_batch")
SM = bool(os.environ.get("TB_SMOKE"))
SH = os.path.join(OUT, "shards_smoke" if SM else "shards")
SEED = 20261210
SQ2 = float(np.sqrt(2.0))
POW2 = lambda bmax: [2 ** k for k in range(0, 12) if 2 ** k <= bmax]


def cut(tasks, per):
    return [tasks[i:i + per] for i in range(0, len(tasks), per)]


# ----------------------------------------------------------------------------------------------------------------------
# new task functions
# ----------------------------------------------------------------------------------------------------------------------
def direct_task(task):
    """Mean fields at G = 0 for i.i.d. Exp(1) - 1 noise (exact Gamma batch means, nested pairs), projected on 11^T
    and divided by K d: h_b(0) (2 S samples per chunk), h_2b(0) (S samples), by blocks of chunks so that the merge
    can form the corrected value sqrt(2) h_2b - h_b per block and its standard error over independent blocks.
    Slopes at 0 by a symmetric difference with common random numbers, on one chunk out of `every`."""
    K, d, b, j, nchunk, S, nblk, every, seed = task
    from phaseA_mean_field import make_proj
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7, K, d, b, j]))
    Kd = K * d
    eps = 0.02 / np.sqrt(b)
    per = nchunk // nblk
    assert per * nblk == nchunk
    blocks = np.zeros((nblk, 2)); slopes = []
    t0 = time.time()
    for i in range(nchunk):
        N1 = rng.gamma(b, 1.0, size=(S, K, d)); N1 /= b; N1 -= 1.0
        N2 = rng.gamma(b, 1.0, size=(S, K, d)); N2 /= b; N2 -= 1.0
        p1, p2, pm = make_proj(N1), make_proj(N2), make_proj(0.5 * (N1 + N2))
        blocks[i // per, 0] += 0.5 * (p1(0.0).mean() + p2(0.0).mean()) / Kd
        blocks[i // per, 1] += pm(0.0).mean() / Kd
        if i % every == 0:
            sb = 0.5 * ((p1(eps).mean() + p2(eps).mean()) - (p1(-eps).mean() + p2(-eps).mean())) / (2 * eps * Kd)
            s2 = (pm(eps).mean() - pm(-eps).mean()) / (2 * eps * Kd)
            slopes.append((sb, s2))
    blocks /= per
    return {"K": K, "d": d, "b": b, "shard": j, "pairs": nchunk * S, "pairs_per_block": per * S, "blocks": blocks,
            "slopes": np.array(slopes), "eps": eps, "seconds": time.time() - t0}


def extra_noise_task(task):
    """2 x 3, G = 0: second moment, mean and cross moments of the directions Muon(b), Muon(2b), R1, R2."""
    b, nchunk, S, seed = task
    from tb_lib import polar2
    rng = np.random.default_rng(np.random.SeedSequence([seed, 11, b]))
    names = ("muon_b", "muon_2b", "R1", "R2")
    sq = {k: 0.0 for k in names}; mean = {k: np.zeros((2, 3)) for k in names}
    cross = {"Pm_P1": 0.0, "P1_P2": 0.0}; opmax = {k: 0.0 for k in names}
    blk = {k: [] for k in names}
    for i in range(nchunk):
        N1 = rng.gamma(b, 1.0, size=(S, 2, 3)) / b - 1.0
        N2 = rng.gamma(b, 1.0, size=(S, 2, 3)) / b - 1.0
        P1, P2, Pm = polar2(N1), polar2(N2), polar2(0.5 * (N1 + N2))
        dirs = {"muon_b": P1, "muon_2b": Pm, "R1": SQ2 * Pm - P1, "R2": SQ2 * Pm - 0.5 * (P1 + P2)}
        for k, O in dirs.items():
            s = float((O * O).sum((1, 2)).mean())
            sq[k] += s / nchunk; mean[k] += O.mean(0) / nchunk; blk[k].append(s)
            if i == 0:
                opmax[k] = float(np.linalg.svd(O[:20000], compute_uv=False)[:, 0].max())
        cross["Pm_P1"] += float((Pm * P1).sum((1, 2)).mean()) / nchunk
        cross["P1_P2"] += float((P1 * P2).sum((1, 2)).mean()) / nchunk
    out = {"kind": "noise", "b": b, "pairs": nchunk * S, "cross": cross}
    for k in names:
        out[k] = {"second_moment": sq[k], "second_moment_se": float(np.std(blk[k], ddof=1) / np.sqrt(nchunk)),
                  "mean": mean[k], "cov_trace": sq[k] - float((mean[k] ** 2).sum()), "max_op_norm": opmax[k]}
    return out


RADII = (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


def extra_radial_task(task):
    """2 x 3: radial component <field(G), U> at G = (r / sqrt(b)) U, |U|_F = 1, for the corrected field and for
    Muon(2b); positive = a step moves G towards 0. Directions: +-11^T/sqrt(6) and random ones (the same for every b)."""
    b, ndir, nchunk, S, seed = task
    from tb_lib import polar2
    rng_dir = np.random.default_rng(np.random.SeedSequence([seed, 12]))
    U = [np.ones((2, 3)) / np.sqrt(6.0), -np.ones((2, 3)) / np.sqrt(6.0)]
    for _ in range(ndir - 2):
        M = rng_dir.standard_normal((2, 3)); U.append(M / np.linalg.norm(M))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 13, b]))
    shape = (len(RADII), len(U))
    s1 = {k: np.zeros(shape) for k in ("corr", "m2b")}; s2 = {k: np.zeros(shape) for k in ("corr", "m2b")}
    for _ in range(nchunk):
        N1 = rng.gamma(b, 1.0, size=(S, 2, 3)) / b - 1.0
        N2 = rng.gamma(b, 1.0, size=(S, 2, 3)) / b - 1.0
        Nm = 0.5 * (N1 + N2)
        for ir, r in enumerate(RADII):
            for iu, u in enumerate(U):
                G = (r / np.sqrt(b)) * u
                pm_ = (polar2(G + Nm) * u).sum((1, 2))
                pb_ = 0.5 * ((polar2(G + N1) * u).sum((1, 2)) + (polar2(G + N2) * u).sum((1, 2)))
                c = SQ2 * pm_ - pb_
                s1["corr"][ir, iu] += c.sum(); s2["corr"][ir, iu] += (c * c).sum()
                s1["m2b"][ir, iu] += pm_.sum(); s2["m2b"][ir, iu] += (pm_ * pm_).sum()
    n = nchunk * S
    out = {"kind": "radial", "b": b, "pairs": n, "radii": list(RADII), "ndir": len(U)}
    for k in ("corr", "m2b"):
        m = s1[k] / n
        out[k] = {"mean": m, "se": np.sqrt(np.maximum(s2[k] / n - m * m, 0.0) / n)}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# phases: plan (list of shards) and runner
# ----------------------------------------------------------------------------------------------------------------------
def _secant_plan(K, d, bmax, reps, S, per):
    if SM:
        bmax, reps, S, per = 4, 2, 20000, 3
    tasks = [(K, d, b, rep, S, SEED) for rep in range(reps) for b in POW2(bmax)]
    return cut(tasks, per)


def _direct_plan(K, d, budget, S, nchunk, nblk, every):
    """budget: {b: number of shards}; each shard = nchunk chunks of S pairs."""
    if SM:
        budget, S, nchunk, nblk = {1: 1, 4: 1}, 20000, 4, 2
    tasks = [(j, b) for b, n in budget.items() for j in range(n)]
    return [[(K, d, b, j, nchunk, S, nblk, every, SEED)] for j, b in sorted(tasks)]      # batch sizes interleaved


def plan_A2x3_secant():
    return _secant_plan(2, 3, 256, 96, 1_000_000, 24)


# Budgets of 2026-12-10 (about 60 core-hours in total on four nodes; see process/DECISIONS.md).
# Number of shards per batch size; one shard = 5e8 pairs (2x3), 1e9 pairs (1x3), 2e7 pairs (3x3, by SVD).
BUDGET_2x3 = {1: 2, 2: 2, 4: 4, 8: 8, 16: 24, 32: 60}
BUDGET_1x3 = {1: 1, 2: 1, 4: 1, 8: 2, 16: 6, 32: 22}
BUDGET_3x3 = {1: 2, 2: 2, 4: 2, 8: 5}


def plan_A2x3_direct():
    return _direct_plan(2, 3, BUDGET_2x3, 250_000, 2000, 20, 16)


def plan_A1x3_direct():
    return _direct_plan(1, 3, BUDGET_1x3, 250_000, 4000, 40, 16)


def plan_A3x3_direct():
    return _direct_plan(3, 3, BUDGET_3x3, 100_000, 200, 20, 16)


def plan_Aextra():
    if SM:
        return [[("noise", (2, 2, 20000, SEED))], [("radial", (4, 4, 1, 20000, SEED))]]
    return ([[("noise", (b, 8, 500_000, SEED))] for b in (1, 2, 4, 8, 16, 32, 64)]
            + [[("radial", (b, 26, 2, 500_000, SEED))] for b in (1, 4, 16, 64)])


B_BATCHES = (1, 2, 4, 8, 16, 32, 64)


def plan_Bzeros2():
    """Second round (2026-12-10): more replications at the large batch sizes, where the corrected zero is small."""
    if SM:
        return [[(4, 16, 16, 20000, SEED)]]
    return cut([(4, b, rep, 500_000, SEED) for rep in range(16, 64) for b in (16, 32, 64)], 1)


def plan_Bzeros():
    if SM:
        return [[(4, 2, 0, 20000, SEED)], [(5, 8, 0, 20000, SEED)]]
    tasks = [(4, b, rep, 500_000, SEED) for rep in range(16) for b in B_BATCHES]
    tasks += [(inst, b, rep, 500_000, SEED) for inst in (5, 6) for rep in range(6) for b in B_BATCHES]
    return cut(tasks, 1)


B_T = 240_000
B_RUN_BATCHES = (1, 2, 4, 8, 16, 32)
B_NTASK = {"muon_b": 2, "muon_2b": 2, "naive": 2, "R1": 8, "R2": 8,          # tasks of 128 chains (64 with a table)
           "saga_muon_fixed": 1, "saga_muon_nuc": 1, "saga_euclid": 1}


def plan_Bruns():
    T = 400 if SM else B_T
    cps = [T // 8, T // 4, T // 2, T]
    tasks = []
    for b in (B_RUN_BATCHES[:2] if SM else B_RUN_BATCHES)[::-1]:      # the longest first
        for m, n in B_NTASK.items():
            C = 64 if m.startswith("saga") else 128
            for j in range(1 if SM else n):
                tasks.append((m, b, T, 4 if SM else C, SEED + j, cps))
    return cut(tasks, 4 if SM else 1)


C_BATCHES = (8, 16, 32)
# Second round (2026-12-10, phase "Ccool2"): the first round (q up to 0.99, ten seeds) put the best cell of R1 and R2 on
# the edge q = 0.99; the grid of q now goes up to the constant step, and each cell has twenty seeds, ten to select the
# cell (C_SELECT) and ten others to report it (C_EVAL).
C_QS = (0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 1.0)
C_LR0S = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
C_CS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)    # first round stopped at 2 (best cell on that edge)
C_SELECT = tuple(range(10, 20))
C_EVAL = tuple(range(20, 30))
C_SEEDS = C_SELECT + C_EVAL
C_PASSES = 300
C_COOL = ("muon_b", "muon_2b", "R1", "R2", "saga_muon")


def plan_Ccool():
    passes = 3 if SM else C_PASSES
    tasks = [(m, b, q, lr0, s, passes) for b in C_BATCHES for m in C_COOL for q in C_QS for lr0 in C_LR0S for s in C_SEEDS]
    tasks += [("saga_euclid", b, 1.0, c, s, passes) for b in C_BATCHES for c in C_CS for s in C_SEEDS]
    order = np.random.default_rng(0).permutation(len(tasks))          # balanced shards
    tasks = [tasks[i] for i in order]
    return cut(tasks[:6] if SM else tasks, 60)


D_BETAS = (0.5, 0.9)
D_BATCHES = (1, 2, 4, 8)
D_T = 120_000
D_NTASK = {"mom_muon_b": 2, "mom_muon_2b": 2, "mom_R1": 8, "mom_R2": 8}


def plan_Dmom():
    tasks = []
    for beta in D_BETAS:
        for b in D_BATCHES[::-1]:
            for m, n in D_NTASK.items():
                for j in range(1 if SM else n):
                    tasks.append((m, b, 300 if SM else D_T, 4 if SM else 128, beta, SEED + j))
    return cut(tasks[:4] if SM else tasks, 4 if SM else 1)


def run_secant(t):
    from phaseA_mean_field import one_replication
    return one_replication(t)


def run_extra(t):
    kind, args = t
    return extra_noise_task(args) if kind == "noise" else extra_radial_task(args)


def run_bzero(t):
    import phaseB_dynamics as PB
    inst, b, rep, S, seed = t
    PB.set_instance(inst)
    r = PB.zero_task((b, rep, S, seed + 1000 * inst))
    r["inst"] = inst
    return r


def run_brun(t):
    import phaseB_dynamics as PB
    PB.set_instance(4)            # a worker process may have computed zeros on another instance just before
    r = PB.run_task(t)
    r["seed"] = t[4]
    return r


def run_cool(t):
    import phaseC_cooldown as PC
    return PC.run(t)


def run_mom(t):
    import phaseD_momentum as PD
    r = PD.run_task(t)
    r["seed"] = t[5]
    return r


PHASES = {
    "A2x3_secant": (plan_A2x3_secant, run_secant), "A2x3_direct": (plan_A2x3_direct, direct_task),
    "A1x3_direct": (plan_A1x3_direct, direct_task), "A3x3_direct": (plan_A3x3_direct, direct_task),
    "Aextra": (plan_Aextra, run_extra), "Bzeros": (plan_Bzeros, run_bzero), "Bzeros2": (plan_Bzeros2, run_bzero),
    "Bruns": (plan_Bruns, run_brun),
    "Ccool2": (plan_Ccool, run_cool), "Dmom": (plan_Dmom, run_mom),
}


def shard_path(phase, idx):
    return os.path.join(SH, phase, f"{idx:04d}.pkl")


def run(phase, idx):
    path = shard_path(phase, idx)
    if os.path.exists(path):
        print(f"[{phase} {idx}] shard exists, nothing to do", flush=True)
        return
    plan, fn = PHASES[phase]
    tasks = plan()[idx]
    t0 = time.time()
    results = [fn(t) for t in tasks]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump({"phase": phase, "idx": idx, "tasks": tasks, "results": results, "host": socket.gethostname(),
                     "seconds": time.time() - t0}, fh, protocol=4)
    os.replace(tmp, path)
    print(f"[{phase} {idx}] {len(tasks)} task(s) on {socket.gethostname()} in {time.time() - t0:.0f} s", flush=True)


def load(phase):
    """All results of a phase (flat list) and the list of missing shard indices."""
    plan, _ = PHASES[phase]
    n = len(plan())
    res, missing = [], []
    for i in range(n):
        p = shard_path(phase, i)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                res.extend(pickle.load(fh)["results"])
        else:
            missing.append(i)
    return res, missing, n


def status():
    for phase, (plan, _) in PHASES.items():
        n = len(plan())
        miss = [i for i in range(n) if not os.path.exists(shard_path(phase, i))]
        head = ",".join(map(str, miss[:12])) + ("..." if len(miss) > 12 else "")
        print(f"{phase:13s} {n - len(miss):4d}/{n:4d} shards" + (f"   missing: {head}" if miss else ""))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "count":
        print(len(PHASES[sys.argv[2]][0]()))
    elif cmd == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif cmd == "status":
        status()
    elif cmd == "merge":
        import tb_merge
        tb_merge.main(sys.argv[2])
    else:
        raise SystemExit(__doc__)
