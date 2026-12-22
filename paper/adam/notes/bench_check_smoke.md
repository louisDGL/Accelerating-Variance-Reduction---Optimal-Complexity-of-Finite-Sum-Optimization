# Benchmark harness: independent check "smoke" (22 Dec 2026, 22:23 to 22:55 CET)

Checker: an agent that wrote none of `adam/bench/`. Scope: `core.py`, `run.py`, the tuner and the report, exercised
with every method to beat that exists (25 files: 17 published, 8 study baselines). Every number below is
*numerical* (measured by the runs listed); nothing here is proved.

**Not run, on purpose.** The five files with role `candidate` or `arm` (`cs_saga`, `wp_saga_muon`, `wcs_*`): the
protocol (A1.12) forbids a candidate on a dataset that is not development data before Amendment 2 is recorded, and
phishing and rcv1 are held-out. The stored cells of `adam/results/bench/` were not touched: my runs wrote to a
node-local directory through the new variable `ADAM_BENCH_OUT`, and each job left one bundle
`adam/results/bench_check_smoke_<dataset>.json.gz` (the per-method files of the cell in one JSON).

## 1. What was run

| what | where | command |
|---|---|---|
| MNIST validation | this host (other processor class than the stored runs), then a 28-core node at 22:50, with the edited `core.py` and `run.py` | `python3 adam/bench/run.py check --what n3` (through `cluster.py run -c 28 -t 9 --mem-gb 16` on the node) |
| full `tune` of the 25 methods, then `report`: phishing, pendigits, a9a (scaled, lam main, b = 128) | one 16-core job per dataset, `adam/tools/cluster.py submit -c 16 -t 30` | loop of `python3 adam/bench/run.py tune --dataset D --method M` with `ADAM_BENCH_OUT` set |
| the same on rcv1 (sparse) | one 16-core job, 30 minutes | same; **incomplete**, see Section 5 |
| hand counts and batch streams | this host, phishing, 20 passes, seed 10 | throwaway script (wraps the primitives of `Problem`) |
| attacks on the tuner | this host, phishing, 2 workers | throwaway script with fake methods injected through `run.load_method` |
| stall rule on/off | this host, 2 workers | `python3 adam/bench/run.py tune ... [--no-stall]` with `ADAM_BENCH_OUT` |

Logs of the jobs: `adam/results/logs/bench-check-smoke-<dataset>.log` (they end with the printed report).

## 2. Checks that passed

- **MNIST reproduction (SAGA).** 72 of 72 checkpoints identical to the six stored digits of
  `adam/results/n3_mnist.json`, with the incremental mean and with the recomputed mean (largest relative difference
  4.6e-6 = the rounding of the stored file; final gap 3.82323e-07 on both sides).
- **MNIST reproduction (SAGA-Muon).** On a 28-core node (the class of the stored runs), after my edits of the
  core: 72 of 72 checkpoints identical to the six stored digits with the arithmetic of n3 (incremental mean),
  largest relative difference 4.88e-6, final gap 6.70852e-13 on both sides. With the mean recomputed every 10
  passes (the harness default since A1.10) the first 30 checkpoints are identical, then the trajectories separate
  at the rounding level (final gap 7.56e-13 against 6.71e-13 stored). On this host (another processor class) the
  n3 arithmetic also separates after 31 checkpoints (final gap 7.3e-13), as the author reports for other classes.
  SAGA on the 28-core node: 72 of 72 in both modes.
- **Reference values.** Over the 75 complete cells (3 datasets x 25 methods, tuned and default tracks, ten seeds)
  no recorded gap is negative: the smallest is 2.8e-10 (runs stop at 1e-9). Certificates: 3.4e-29 (phishing),
  1.1e-29 (pendigits), 1.9e-29 (a9a), 1.0e-32 (rcv1). Methods that reach 1e-9 on at least six seeds, hence agree
  with `F_ref` to 1e-9 of `F(0) - F_ref`: 10 of 25 on phishing, 13 on pendigits, 2 on a9a (lbfgs, cov32_nus), 6 of
  the 6 run on rcv1. The others are consistent with it (they stay above) but do not confirm it to that precision.
- **Passes, counted by hand** (phishing, n = 11055, b = 128, 20 passes, charged = formula, to the unit):
  - saga, fixed step: charged 220975 = n + b x 1640 updates.
  - saga, default rule: first point at 0.92628 pass = 10 x 2048 / (K n) (the power iteration), then n + b x updates.
  - lsvrg, seeds 10 and 11: charged 221001 and 211994 = n + 2b x updates + n x (reference renewals paid), with the
    renewals replayed from the method's coin stream (6 each; on seed 11 the last one is not paid because the
    budget ends).
  - sketchysaga_ssn, default: charged 221029 = rows of the reshuffled batches (216829) + 2 b_H x 20 refreshes
    (b_H = 105); matrix passes 0.3799 = (K(K-1)/2 + 1) x 2 b_H / n x 20.
  - sketchysaga_nys, default: charged 221079 = rows of the batches (188319) + 312 Hessian products on b_H rows
    (17.3 per refresh: 10 for the sketch, the rest for ARPACK).
- **Batches of a seed.** The first 40 batches of seed 10 are identical, index for index, to
  `core.batches(prob, 10, 128, "iid")` for saga, saga_muon, sag_ls, lsvrg, svrg_bb, lkatyusha, adam, sgd, adamsaga,
  table_adam, table_adam_white, cov_saga, cov32_saga, lkatyusha_cov. scaled_lsvrg uses the same stream, interleaved
  with its private batches J (40 of 40 found). nus_saga, cov32_nus, cov32_srg draw from non-uniform laws (not the
  common stream, by design; their batches have 127 or 128 distinct rows). Not checked: that the permutation methods
  (`rr`, and the engine's `perm`) share one stream.
- **Seeds.** Every file has tuning seeds [0, 1] and reporting seeds [10, ..., 19]; batch streams come from
  `SeedSequence(seed).spawn(2)[0]`, private streams from child 1; the only fixed seed in a run path is the
  subsample of the power iteration of `saga.smoothness` (12345, identical for all seeds: deterministic by design).
- **Timings.** A run whose objective evaluations were slowed by 0.05 s each (36 evaluations, 1.8 s) records 2.15 s
  against 2.37 s without the slowdown (wall 4.44 s): the evaluations are excluded. A default rule that sleeps 0.2 s
  and a run that sleeps 0.3 s before its loop are both in the recorded seconds (first point at 0.2007 s, second at
  0.65 s). One leak found and fixed (F5).
- **Tuner under attack** (fake methods): a method that diverges everywhere (NaN iterate, or `LinAlgError` raised at
  once), a method without `default` key, a default rule returning `None`, a method that reaches no target for any
  step (one and two hyperparameters): `tune` ends, writes its file, `report` prints `fail (0/10)`. Three defects
  found there: F3, F6, F7.

## 3. Findings

Severity: *fatal* (a table would be wrong), *gap* (a rule of the protocol is not met or a result can mislead),
*minor*.

| id | severity | where | what | fixed |
|---|---|---|---|---|
| F1 | gap | `run.summarize`, `run.cmd_report`, tuning stop | "Passes to a target" is the first checkpoint at or below it, and nothing showed what happens afterwards. Measured: adamsaga tuned on pendigits is printed "1e-6 in 30 passes, 10/10" while the ten runs end between 6.2e-4 and 5.0e-3 (best gaps 1.6e-8 to 5.6e-7; seed 10: 2.5e-8 at pass 39, 2.5e-2 at pass 56, 3.6e-3 at pass 100). sketchysaga_ssn default on phishing: 7 of 10 seeds go back up by a factor up to 6e5 above 1e-6 (seed 11: 3.7e-9 at pass 28, 5e-2 at pass 38) before reaching 1e-9. sketchysaga_nys tuned on pendigits, seed 12: 4.3e-9 at pass 78, 0.30 at pass 81, 2.6e-5 at pass 100, counted as "1e-6 at 57". svrg_bb: 6 to 10 seeds leave 1e-3 by a factor 1e3 or more. A fake method that reaches 1e-6 at 48 passes and diverges at 70 was printed exactly like the same method without the divergence. | partly: the summaries carry `left_after`, `report` prints `left m` and `div k/10`. The counting rule itself is unchanged: whether a run must stay below the target is a decision of the orchestrator (amendment). |
| F2 | gap | stall rule of the tuning runs (`core.Recorder`, `stall=True`) | The rule (best gap of the last 10 passes not 1 % below the best before) cuts runs that would reach the target, for methods whose gap is not monotone. adam on pendigits: the selected step was cut on tuning seed 0 at 43 passes (gap 1.65e-3, target 1e-3) and counted as not reaching; on the ten reporting seeds it reaches 1e-3 on 10/10 (47 to 62 passes). lkatyusha_cov on phishing: tuning seed 1 cut at 86 passes (3.3e-5), reporting 8/10 reach 1e-6. In both cells no configuration "reached" on both seeds, so the selection fell back on the final gap of truncated runs. Effect on the selection: Section 4. | no (diagnostic flag `--no-stall` added). Changing the rule in the middle of Stage A would mix two tuning procedures: decision of the orchestrator. |
| F3 | gap | `run.cmd_report`, headline | The headline did not follow Amendment 1: it pooled every stored dataset (mnist included), dropped the datasets where the candidate fails instead of entering a lower bound (A1.6 d), ignored A1.6 e and f, had no dataset groups (A1.2, A1.9), and its seconds ratio could divide timed seconds of one method by pool seconds of another. | yes (`run.headline`, tested on synthetic entries only: no candidate cell exists) |
| F4 | gap | `run.extension_grid` | The box is extended once, on the side(s) where the best *coarse* point sits. When the extension of one axis moves the best point to the edge of the other axis, that axis is not extended. Cells selected at an edge after the extension: saga_muon on rcv1 (q = 0.622, q = 0.40 never tried, against A1.6 c), cov32_nus on a9a (lr = 53.8), sketchysaga_nys on a9a (rho, a flat axis: values below lam are clipped). 3 of the 75 tuned cells run. They are flagged `AT EDGE` by `report`. | no: the flag is printed; a second extension changes the tuning procedure (orchestrator) |
| F5 | minor | `core.Problem.feature_stats` | Documented "not cached, its time counts", but it read the cache of the squared features: only the first run of a process paid (about 1/(2K) pass of work), not the repetitions 2 and 3 of `time`, nor the pool workers when a box centre had filled the cache before the fork. | yes |
| F6 | minor | `run.execute` / `cmd_tune` | A default rule that returns a numpy integer made `json.dumps` fail at the end of `tune`: all the runs of the cell lost. | yes (`run.plain`) |
| F7 | minor | `run.final_gap`, selection by final gap | Scores used the 4 stored digits: configurations closer than that tied, the first value of the grid won and the extension went to the wrong side (fake method with tiny steps: selected the smallest step, `at edge` false). With every configuration diverged the selection is arbitrary and nothing said so. | yes (`final_gap_full`; warning and counts `configurations_diverged`, `configurations_reaching_target`) |
| F8 | minor | `run.execute`, `core.Recorder` | Matrix passes spent by a default rule were reset to zero (no current default uses one). | yes |
| F9 | minor | `run.cmd_report` | Header said "seeds 10-14"; no column "updates to the target" (A1.7 b); files written before Amendment 1 (five seeds) are mixed with the others (visible only as `k/5`). | yes for the first two; the third is only stated in the header |
| F10 | minor | `run.cmd_tune` | Wrote only inside the repository (`relative_to` failed elsewhere): a check could not run without overwriting stored cells. | yes (`ADAM_BENCH_OUT`) |
| F11 | minor | deterministic methods | lbfgs and newton_cg run ten identical reporting seeds, and newton_cg's default track repeats its tuned track (about 30 redundant runs per cell). | no |
| F12 | gap (cost and meaning of the seconds) | sparse cells | On rcv1 every update of a table method does dense algebra on the K x d iterate (94,472 floats): 0.38 s per pass and per process in a 16-worker pool, against 0.12 s alone (author's figure): the pool is bound by memory traffic, and one method costs 0.18 to 1.9 core-hours (seven methods measured). scikit-learn's saga uses lazy updates on sparse data; the seconds of the table methods on rcv1, realsim and news20 measure this implementation, not the algorithms. | no (state it next to the sparse tables) |
| F13 | gap | `adam/bench/methods/` (not my files) | Method files changed while the benchmark jobs and this check were running: lkatyusha_cov at 22:39 (its 24 tuning configurations on phishing give different runs before and after), saga at 22:34, sag_ls and table_adam at 22:31, nus_saga and table_adam_white at 22:19. A cell stored today does not say which version of its method produced it. | no: freeze the method files and store their SHA-256 in each result file before Stage A continues (orchestrator) |
| F14 | minor | `run.cmd_report`, lbfgs | The L-BFGS line of the tuned table should be the better of m = 30 (tuned track) and m = 10 (default track), as its author states; `report` prints the two tracks and takes the tuned one (m = 30) in the headline denominator. On the three dense cells m = 30 was never worse (37 against 45 passes to 1e-6 on phishing, 46 against 63 on a9a, neither reaches it on pendigits); lbfgs was not run on rcv1. | no |

## 4. Stall rule: measured effect (F2)

Both cells were tuned twice on this host with the same files, with the rule and with `--no-stall` (the grids
are identical in the two runs).

| cell | tuning runs cut by the rule | configurations reaching the target on both seeds, with / without | selected, with / without | reporting seeds, with / without | tuning passes, with / without |
|---|---|---|---|---|---|
| adam, pendigits (target 1e-3) | 35 of 56 | 0 / 9 of 28 | lr 0.664 (by final gap) / lr 0.512 (46.5 passes) | 53.0 [47.0, 62.0] 10/10 / 53.0 [46.0, 62.0] 10/10 | 3430 / 4843 |
| lkatyusha_cov, phishing (target 1e-6) | 31 of 48 | 4 / 4 of 24 | L 0.01433 / the same | 74.3 [47.0, 97.7] 8/10 / the same | 2382 / 4594 |

So the rule gives a wrong verdict on 9 of 28 configurations of adam on pendigits and changes the selected step, and
the reported median does not move in either cell. Two cells only: this does not show that the rule is harmless
elsewhere. Over the three complete smoke cells (3,832 tuning runs) the rule cut 1,376 runs, 266 of them when
their gap was within a factor 100 of the selection target: adam 61, table_adam 44, sgd 40, saga_muon 26,
adamsaga 26, saga_muon_rr 25, table_adam_white 15, ten other methods 30 together. For the cooled methods such a
cut can be a real freeze of the cooldown; for adam and sgd (noisy gap, target 1e-3) it is the misfire shown above.
Without the rule the tuning passes grow by 41 % (adam) and 93 % (lkatyusha_cov).

Side observation on reproducibility: adam on pendigits, tuned on a cluster node and on this host (another
processor class): 27 of 28 configurations have identical tuning runs, the ten reporting runs are identical, the
selection is the same. The one differing configuration is an unstable step (lr = 32.8). `lkatyusha_cov.py` was
modified by its author at 22:39, between my cluster run (22:25) and my local runs: its two results differ for that
reason and must not be compared.

## 5. Cost of the full benchmark

Measured (16-core jobs, pool of 16 workers, `wall_seconds` of each `tune` x 16 cores; this counts the reserved
cores, idle workers and the objective evaluations included):

| cell | methods | core-hours | per method | passes run per method | all-in core-microseconds per update of 128 samples |
|---|---|---|---|---|---|
| phishing (11055 x 68, K = 2) | 25 | 0.28 | 0.011 | 3,956 | 118 |
| pendigits (7494 x 16, K = 10) | 25 | 0.27 | 0.011 | 4,359 | 153 |
| a9a (32561 x 123, K = 2) | 25 | 1.82 | 0.073 | 4,872 | 212 |
| rcv1 (20242 x 47236 sparse, K = 2), the 7 methods done at 22:51 | 7 | 4.82 | 0.69 (sag_ls 0.18, lsvrg 0.22, svrg_bb 0.28, lkatyusha 0.46, saga 0.71, saga_muon 1.07, adam 1.90) | 3,419 | 4,581 |

A method costs about 4,400 passes per cell (24 to 34 configurations on two seeds with early stopping, ten reporting
seeds, default track).

**Model (heuristic, three dense points).** Core-hours per method and per (dataset, lam) =
4,400 x (n/128) x (110 microseconds + c x 128 K d), with c between 1.5 ns (MNIST loop time of the author, one
process, times the all-in factor 2.4 measured here) and 3.2 ns (a9a in a pool of 16). Sparse cells: the rcv1 mean
scaled by n K d (the dense algebra on the iterate dominates). **The news20 figure is an extrapolation by a factor
10 with no measurement** (K = 20, polar steps on 19 x 62061 matrices): it may be wrong by a factor 2 to 3. The rcv1
mean itself rests on 7 of the 16 sparse-capable methods.

| dataset | group | core-h per method and lam | 18 methods, two lam |
|---|---|---|---|
| mushrooms, phishing, pendigits, satimage | small | 0.006 to 0.017 each | 0.2 to 0.6 each |
| letter, a9a, usps, shuttle, ijcnn1 | medium | 0.03 to 0.08 each | 1 to 3 each |
| w8a, sensorless | held-out | 0.11 to 0.18 each | 4 to 7 each |
| covtype_bin | seen during design | 0.73 to 0.86 | 26 to 31 |
| covtype | seen during design | 1.01 to 1.47 | 36 to 53 |
| rcv1 | held-out, sparse | 0.69 (measured, 7 methods) | 17 (12 sparse-capable methods) |
| realsim | held-out, sparse | 1.09 (scaled) | 26 |
| news20 | held-out, sparse | 7.1 (extrapolated) | 171 |
| codrna, protein, seismic, connect4 (added by A1.2) | held-out | 0.05 to 0.17 each | 2 to 6 each, 12 to 17 together |
| mnist (one lam only) | development control | 0.9 to 1.9 | 17 to 34 for 18 methods |

**Totals for the protocol as registered** (16 datasets, two lam, 18 methods of which 12 run on sparse data): dense
80 to 109 core-hours, sparse 213, **total 294 to 323 core-hours**: about twice 150. With the 25 methods to beat
that exist today (16 sparse-capable): 396 to 436, before the candidates, the four added datasets (+17 to +23 for 25
methods, two lam) and mnist.

**What to cut or shorten to fit about 150 core-hours** (in this order; a cell not run is reported as not run,
A1.11):
1. news20 at lam = 1/n only: saves 85 (18 methods) to 114 (25 methods). It is the single largest cell (more than
   half of everything) and the least certain figure: time one method on it before launching the others.
2. covtype and covtype_bin at lam = 1/n only (both are "seen during design", outside the primary headline): saves
   31 to 42 (18 methods), 43 to 58 (25 methods).
   After 1 and 2: 177 to 195 core-hours for 18 methods, 239 to 264 for 25: still above 150.
3. Then either (a) drop news20 altogether (reported as not run; the candidates are "not applicable" on it anyway,
   A1.9): 92 to 110 core-hours for 18 methods, 125 to 150 for 25; or (b) run rcv1, realsim and news20 with small
   pools (4 to 6 workers per job instead of 16). In the pool of 16 a SAGA pass on rcv1 takes 0.38 s per process
   against 0.12 s alone (author's figure; I could not re-measure it on a quiet node): the workers wait for memory.
   If the per-core speed is recovered (factor 2.5, *heuristic*, not measured), the sparse part falls by about
   60 %: 100 to 119 core-hours for 18 methods, 136 to 162 for 25. The cores left idle on the node are only "saved"
   if another job uses them.
4. Smaller items: lbfgs and newton_cg on one seed instead of ten (F11); adam and sgd on sparse data cost as much
   as two table methods for a 1e-3 target only (adam on rcv1: 1.9 core-hours); sketchysaga_ssn only where K b_H
   stays small (its author measured 119 to 129 s per run on MNIST, about 3 core-hours for that single cell; usps,
   sensorless, letter and covtype are of the same kind and were not measured here).
5. Not recommended: fewer tuning configurations or seeds (registered).

## 6. Methods: ready or not for the benchmark

"Ready" means: runs through `tune` and `report` on the four cells without error, charges checked or plausible,
converges to `F_ref` where it converges. It does not mean that the method was read against its source (another
checker does that).

**Ready** (25 method files run; these ran on every cell they apply to, without error or divergence of the
harness): saga, saga_muon, sag_ls, lsvrg, lkatyusha, adam, sgd, table_adam, cov_saga, newton_cg, newton_cg_sub,
lbfgs, sketchysaga_ssn, sketchysaga_nys, nus_saga, and the study baselines saga_muon_rr, cov32_saga, cov32_saga_rr,
cov32_nus, cov32_srg, table_adam_white. Remarks that the tables must carry:
- sketchysaga_ssn, sketchysaga_nys: their "passes to 1e-6" hide excursions (F1); read the `left` column.
- lbfgs: the tuned track is m = 30 and the default track m = 10; "the better of the two" is not done by `report`.
- newton_cg: resolution of one Newton step (10 to 30 passes) on the passes to a target.
- lsvrg, lkatyusha: reach 1e-6 on rcv1 (21.5 and 28.9 passes) and on pendigits for lkatyusha (83), not on phishing
  or a9a within 100 passes: slow, not broken.

**Ready, but its headline figure misleads without the new flag:** adamsaga. With its constant step it touches
1e-6 on pendigits (30 passes, 10/10) and ends between 6.2e-4 and 5.0e-3 on the ten seeds (F1).

**Not ready:**
- lkatyusha_cov: its file changed at 22:39 during this check (the cells I ran at 22:25 to 22:31 are of the older
  version; old and new differ on all 24 configurations of phishing). Rerun when frozen.
- saga, sag_ls, table_adam: files modified at 22:31 to 22:34, after my phishing, pendigits and a9a cells (and saga
  after its rcv1 cell). I did not check what changed; if it is more than comments, these cells are of an older
  version. Not a reason to hold them back, a reason to freeze the files (SHA-256) before the stage runs.
- scaled_lsvrg: runs, but reaches 1e-3 on phishing only (9/10) and nothing on pendigits and a9a; its author calls
  it approximate (alpha fixed where the paper tunes it). As it stands it is a weak stand-in for item 8 of the
  protocol.
- svrg_bb: runs and oscillates (6 to 10 seeds leave 1e-3 by a factor 1e3 on phishing and a9a; reaches 1e-6 on rcv1
  in 44 passes). Usable only with the `left` column; its author recommends reporting it as "oscillates".
- Not run here, so no opinion: cs_saga, wp_saga_muon, wcs_linear_strat, wcs_polar_strat, wcs_polar_sysq (candidates
  and arms), and on rcv1 everything after adam (sgd, adamsaga, table_adam, scaled_lsvrg, nus_saga, newton_cg,
  newton_cg_sub, lbfgs, sketchysaga_nys).

Smoke tables (passes to 1e-6, median over ten seeds, k/10; tuned track; `fail` = fewer than six seeds):

| method | phishing | pendigits | a9a | rcv1 |
|---|---|---|---|---|
| saga | 46.0 10/10 | 94 10/10 | fail 5/10 | 14 10/10 |
| saga_muon | 32.0 10/10 | 15.0 10/10 | 38 10/10 | 14 10/10 (q at edge) |
| saga_muon_rr | 35 10/10 | 15 10/10 | 53 10/10 | dense only |
| sag_ls | 59.0 10/10 | 32.0 10/10 | 59 7/10 | 13 10/10 |
| lsvrg | fail 1/10 | fail 0/10 | fail 0/10 | 21.5 10/10 |
| svrg_bb | fail 0/10 | fail 0/10 | fail 0/10 | 44.0 10/10 |
| lkatyusha | fail 0/10 | 83.0 10/10 | fail 0/10 | 28.9 10/10 |
| lkatyusha_cov (old file) | 81.6 8/10 | 75.5 8/10 | fail 0/10 | dense only |
| adamsaga | fail 0/10 | 30 10/10 (left 10) | fail 0/10 | not run |
| table_adam | 52 10/10 | 28 10/10 | fail 0/10 | not run |
| table_adam_white | 44 10/10 | 23.0 10/10 | 53 10/10 | dense only |
| scaled_lsvrg | fail 0/10 | fail 0/10 | fail 0/10 | not run |
| nus_saga | 52.5 10/10 | 88.0 10/10 | 19 10/10 | not run |
| cov_saga | 24.5 10/10 | 18.5 10/10 | 79 7/10 | dense only |
| cov32_saga | 23.5 10/10 | 22.0 10/10 | fail 5/10 | dense only |
| cov32_saga_rr | 22 10/10 | 27 10/10 | fail 5/10 | dense only |
| cov32_nus | 25.0 10/10 | 21.5 10/10 | 18.5 10/10 (lr at edge) | dense only |
| cov32_srg | 17 10/10 | 21.0 10/10 | 37 7/10 | dense only |
| newton_cg | 89 10/10 | fail 0/10 | fail 0/10 | not run |
| newton_cg_sub | 29.6 10/10 | 43.5 10/10 | fail 3/10 | not run |
| lbfgs (m = 30) | 37 10/10 | fail 0/10 | 46 10/10 | not run |
| sketchysaga_nys | 20.5 10/10 | 47.0 10/10 (left 2) | 100 6/10 | not run |
| sketchysaga_ssn | 17.0 10/10 (left 2) | 11 10/10 | 81 10/10 | dense only |

adam and sgd (target 1e-3 only): adam 17.5, 53, 62 passes (10/10 each) and 47 on rcv1 (10/10); sgd 13 (10/10),
fail (0/10), 53 (10/10), not run on rcv1.
Default tracks reaching 1e-6: phishing saga_muon 45.0, lbfgs (m = 10) 45, newton_cg 89, newton_cg_sub 27.2,
sketchysaga_nys 38.0, sketchysaga_ssn 22 (left 7); pendigits newton_cg_sub 78.5, sketchysaga_nys 92.6,
sketchysaga_ssn 14.5; a9a nus_saga 64, lbfgs 63; rcv1 saga 27, sag_ls 23, lkatyusha 45.3, svrg_bb 58.0.
These are smoke numbers on moving files, in a pool: they are not benchmark results.

## 7. Changes made, with the reason of each

Files edited: `adam/bench/core.py`, `adam/bench/run.py`, `adam/bench/README.md` (new Section 10). No method file
was touched. After the edits: `run.py check --what fd` gives the same errors as the author's (8.5e-10 and 2.7e-11
on pendigits, 1.3e-8 and 4.5e-9 on rcv1), `check --what n3` passes on a 28-core node (Section 2), and `report` on
the stored cells reproduces the 177 stored summaries exactly on the fields that existed.

| # | file | change | reason |
|---|---|---|---|
| 1 | core.py | `RES` follows the variable `ADAM_BENCH_OUT`; `REFDIR` is fixed | F10: run checks without overwriting stored cells |
| 2 | run.py | `shown(f)` instead of `f.relative_to(core.ROOT)` in two log lines | F10: `tune` and `time` crashed after writing outside the repository |
| 3 | core.py | `feature_stats` recomputes the squares (same arithmetic) | F5: its time was charged to the first run of a process only |
| 4 | core.py, run.py | `Recorder(setup_matrix=)`, set by `execute` | F8: matrix passes of a default rule were dropped |
| 5 | run.py | `plain(cfg)` in the record of a run | F6: numpy integer in a default configuration lost the cell |
| 6 | run.py | `left_after()`, fields `left_after` and `updates_median` in `summarize`; `report` recomputes the summaries from the stored runs and prints `left m`, `upd`, `div k/10` | F1, F9: runs that touch a target and leave it were printed as successes; A1.7 b |
| 7 | run.py | `configurations_reaching_target`, `configurations_diverged`, warning when all diverged | F7: arbitrary selection was silent |
| 8 | run.py | `final_gap_full` stored per run and used by `final_gap` | F7: ties on 4 digits |
| 9 | run.py | `tune --no-stall`, field `stall_rule_in_tuning` | F2: to measure what the stall rule cuts; the default is unchanged |
| 10 | run.py | `headline_rows`, `headline`, groups `HELD_OUT`, `REGISTERED`, `SPARSE`; `head` entries carry the seeds and both kinds of seconds | F3: Amendment 1 (A1.2, A1.3, A1.6 d-f, A1.9) |
| 11 | run.py | header of `report`; message of `check_n3` ("every 10 passes") | F9: stale texts |

Changes 6 to 8 add fields to new result files; old files stay readable. Change 8 can alter a selection only when
two configurations had the same final gap to 4 digits. Cells tuned before and after these edits are otherwise
produced by the same procedure.

## 8. Not checked

- The `time` command on real cells (only the recorder's accounting was attacked); the memory column; the raw track;
  `lam = ill`; `--b 16` and `--b 1024`; mnist and digits through `tune`.
- rcv1 beyond the seven methods listed in Section 5: at about 160 s per method the 30-minute job cannot finish
  the 16 sparse-capable methods. The job was still running when this note was written (it ends by 23:02 at the
  latest and rewrites its bundle after each method), so `adam/results/bench_check_smoke_rcv1.json.gz` may hold
  more methods than analysed here, and its log may lack the final report.
- The candidates and arms (not allowed before Amendment 2), hence the headline on real data.
- The baselines against their sources; the permutation streams of the `rr`/`perm` methods; the line-search counts of
  sag_ls; the non-uniform samplers.
- Whether the reference values are right beyond 1e-9 of `F(0) - F_ref` (no method was run below that).
