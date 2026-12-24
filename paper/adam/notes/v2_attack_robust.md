# Second round, lineage `attack_robust`: how much of each leading count survives outside the scoreboard's setting

Round 1 of the lineage, 23 Dec 2026, 22:55 to about 01:00. This lineage designs nothing and submits nothing. It
reruns the SELECTED configurations of the leading methods, and of the published methods they are compared with,
outside the exact setting of the scoreboard (ten reporting seeds 10 to 19, `b = 128`, `lam = 1/n`, gap 1e-6), with
the same treatment for both sides. Every figure is a **development result** (protocol, Amendment 4, A4.2). Status
of every statement: **numerical** unless said otherwise. This file is written as the work goes; a line marked
PENDING was not finished when the file was last saved.

## 0. Overview

### 0.1 The table (count of datasets, of 13, on which the method is better than the best published method)

Filled in Section 0.4 below (the table is printed by one command and pasted verbatim, so that no figure is copied
by hand).

### 0.2 What the attack found, in plain words

1. **Fresh seeds do not break the counts.** With the selected configuration of every cell rerun on twenty seeds
   that nobody used (20 to 39), for the candidates AND for the three best published methods of each dataset, every
   count of the scoreboard is reproduced exactly: `adam_curv_psi` 9, `cc_curv_edge` 10, `tad_floor` 7,
   `table_adam_fisher` 7, `adam_visit` 6, and the composed methods `mf_merge3` 13, `zm_mf_adan` 13, `ms_adam_one` 12,
   `mf_merge2` 12. The choice of the reporting seeds is not what the counts rest on. (This says nothing about the
   choice of the DATASETS: every constant was fitted on these thirteen; only the fresh datasets of A4.7 test that.)
2. **Several counted cells are first-passage times, not convergence.** A run "reaches 1e-6" at the first checkpoint
   at or below it. On shuttle, `adam_curv_psi` (and `ms_adam_one`, the same engine there) is later seen more than
   ten times above the target on 8 of 20 fresh seeds (up to a gap of 1e-3, a thousand times the target) before it
   comes back; its median goes from 14.6 (first passage) to 30.4 (settled for good). `cc_curv_edge` does it on 4 of
   20 seeds on shuttle and 5 of 20 on sensorless, and one shuttle seed (35) touches 1e-6 at 7.5 passes and ends the
   budget at a gap of 2e-3. `zm_mf_adan` on sensorless: 14 of 20 seeds leave, settled median 337 (passes + matrix
   passes). `adam_visit` on mushrooms: 18 of 20 reach, 18 leave, **0 of 20 settle** (the designer's own caveat,
   confirmed). The published methods rerun never leave (one exception: `saga_muon`, 2 of 20 on mushrooms). The
   counts survive the "settled" reading except for `table_adam_fisher` (7 to 6 on fresh seeds: connect4 7.23 against
   7.085; 7 to 5 on the reporting seeds: mushrooms 28.9 and connect4 7.49).
3. **The batch size is where the counts break.** With the configuration selected at `b = 128` and nothing retuned
   (both sides), at `b = 512` the matrix methods keep most cells (`adam_curv_psi` 8, `cc_curv_edge` 7,
   `table_adam_fisher` 7 of the cells run) and the diagonal ones do not (`tad_floor` 0, `adam_visit` 3); at `b = 32`
   `adam_curv_psi` keeps 3 and fails to reach on mushrooms, phishing, shuttle, protein, w8a, seismic and sensorless
   (0 of 10 seeds each). With the registered tuning redone at the new batch size (both sides, Section 4) most of
   this is recovered, which shows that the selected step does not transfer across `b`, and mushrooms is lost by the
   two curvature methods at both `b = 32` and `b = 512` (13.4 against 13.18).
4. **The harsher readings** (from the evaluator's cells, Section 5): at a gap of 1e-9 `tad_floor` keeps 2 of its 7
   and `adam_visit` 4 of 6; with the default rule `tad_floor` keeps 1, `adam_visit` 3, `table_adam_fisher` 4; with
   exact Newton counted by its passes alone every method loses protein and w8a (and `tad_floor`, `adam_visit` and
   `table_adam_fisher` lose more: 6, 4 and 5); with a budget of 100 on passes + matrix passes `adam_curv_psi`,
   `ms_adam_one` and `zm_mf_adan` lose sensorless.
5. **Seconds** (Section 6): PENDING (same-job timings).
6. **Multiplicity** (Section 7): the four first designers scored 4, about 12, 16 and 5 variants on the reporting
   seeds before submitting; the scoreboard held 49 submissions of 18 lineages at 23:13.

### 0.3 What each author should repair (details per method in Section 8 and in the shared evaluation folder,
`audits/<method>_robust.md`)

- `adam_curv_psi`, `ms_adam_one`: the return above the target on shuttle and sensorless (a step that does not
  settle: 8 of 20 seeds on shuttle); the step selected at `b = 128` fails at `b = 32`; sensorless above the budget.
- `cc_curv_edge`, `mf_merge3`: slow or lost seeds on w8a (one fresh seed at 94, one never settles) and shuttle (one
  seed ends at 2e-3); 5 of 20 seeds leave on sensorless.
- `tad_floor`: nothing at 1e-9 (2), nothing by default (1), nothing at `b = 512` with the selected configuration (0).
- `table_adam_fisher`: mushrooms and connect4 are not settled wins; default rule 4.
- `adam_visit`: mushrooms never settles; phishing is a narrow win (it holds on 68 % of the ten-seed draws).
- `zm_mf_adan`: sensorless (135 on fresh seeds, above the budget; 14 of 20 seeds leave).

### 0.4 The table, verbatim

PENDING: pasted at the end of the round from `adam/dev2/attack_robust/outputs/report_counts.txt`.

## 1. What was run, and how to read it

Commands (from the root of the private copy of `attack_robust`; scripts copied to `adam/dev2/attack_robust/`):

- `python3 work/atk_plan.py <candidates>`: reads the evaluator's cells (candidates and published methods added in
  the round) and the stored cells of the repository (roster) and writes, per dataset, the selected configuration and
  the ten-seed figures of every method (`work/plan.json`).
- `python3 adam/tools/cluster.py submit -c 8 -t 60 -n attack_robust-<x> -- python3 work/atk_run.py --datasets
  <d1,d2> --phases fresh,time,b512,b32` (six jobs, 22:58; four supplementary jobs for the composed methods, 23:10).
  Every run is `run.execute` of the harness: budget 100 passes, stop at a gap of 1e-9.
  `fresh`: `b = 128`, seeds 20 to 39 (seeds 20 to 24 only for a cell that reaches on 0 of its ten reporting seeds).
  `b512`, `b32`: the configuration selected at `b = 128`, another batch size, seeds 20 to 29, the candidates that
  reach at `b = 128` and the two best published methods. `time`: seed 20, stop at 1e-6, three repetitions one after
  the other in one process.
- `python3 work/atk_report.py --detail --cands <candidates>`: every table of this note.
- Registered tuning at another batch size: `python3 adam/bench/drive.py submit --stage A --methods <13 methods>
  --b 512|32 --only <datasets> --max-jobs 3 --cores 8 --minutes 60`, read with `python3 work/atk_btune.py`.

Published side. For each dataset the published methods rerun are the three with the smallest ten-seed figure at
1e-6 (roster and added baselines together) and the best at 1e-9: mushrooms `bp_ssn_bns_c20`, `bp_ssn_bns`,
`saga_muon`; phishing `bp_ssn_bns_c20`, `bp_ssn_bns`, `bp_ssn_uniform`; codrna `sketchysaga_nys`, `sketchysaga_ssn`,
`newton_cg_sub`; shuttle `bp_ssn_bns`, `nus_saga`, `bp_ssn_bns_c20`; ijcnn1 and seismic `sketchysaga_ssn`,
`sketchysaga_nys`, `bp_ssn_bns_c20`; protein and w8a `bp_ssn_bns`, `bp_ssn_uniform`, `newton_exact`; connect4
`bp_ssn_bns_c20`, `cov_saga`, `cov_saga_box2`; rcv1 and realsim `sketchysaga_nys`, `sag_ls`, `saga`; mnist
`sketchysaga_ssn`, `cov_saga`, `cov_saga_box2`; sensorless none (no published method reaches on the reporting
seeds; none was rerun, which favours the candidates there). The fresh-seed target of a dataset is the smallest
figure among these rerun methods: an upper bound of the target that a rerun of all 45 published methods would give
(this favours the candidates; on the reporting seeds the best published method that was NOT rerun is at least 19 %
above the target on every dataset, the closest being protein, 39.1 against 32.75, so a change of holder is
unlikely: heuristic).

Figure of a run: candidates and added baselines passes + matrix passes, roster methods passes alone (A4.3, A5.3,
A6.2). A cell reaches when at least 60 % of its seeds reach (12 of 20; 6 of 10); the median counts a failed seed as
infinite. `s` = share of 2000 random draws of ten of the twenty fresh seeds (the same seeds for both sides) on which
the candidate's cell reaches and is strictly below the published target holder's. `left k` = `k` seeds that reach
1e-6 and are later seen more than ten times above it (the harness's own flag `left_after`). "Settled" = first
checkpoint from which every later recorded gap of the run stays at or below 1e-6 (runs stop at 1e-9 or at 100
passes, so this is observed up to there).

## 2. Fresh seeds (seeds 20 to 39, both sides)

See the per-method tables of Section 8 (rows "fresh seeds"). The published side on fresh seeds: every target of
the scoreboard is reproduced within 3 % except shuttle (`bp_ssn_bns` 69.9 [19.2, 117.9], 19 of 20 seeds, against
74.61 on the reporting seeds; its seeds are spread over a factor 6) and phishing (`bp_ssn_bns_c20` 12.22 [8.9, 18.2]
against 12.54). The cells that are not sure wins on fresh seeds (s below 1): `cc_curv_edge` and `mf_merge3` on w8a
(17.58 against 20.68, s = 0.76 and 0.79; the two files share their code there and differ on one seed: 94.0 passes
+ matrix passes for one, no arrival for the other, in two different jobs), `table_adam_fisher` on connect4 (6.96
against 7.085, s = 0.70), `adam_visit` on phishing (11.5 against 12.22, s = 0.68). The cells lost on fresh seeds
were already lost on the scoreboard: `adam_curv_psi` on w8a (20.78 against 20.68, on every draw), `tad_floor` on
codrna, seismic and connect4, `adam_visit` on mushrooms and codrna.

## 3. First passage against settling

Counts of fresh runs (of 20) that reach 1e-6 and are later more than ten times above it: mushrooms `adam_visit` 18,
`table_adam_fisher` 3, `saga_muon` 2; phishing 1 for each method built on `_curv.py`; shuttle `adam_curv_psi` 8,
`ms_adam_one` 8, `cc_curv_edge` 4, `mf_merge3` 4; w8a `cc_curv_edge` 2; connect4 `table_adam_fisher` 3; sensorless
`zm_mf_adan` 14, `cc_curv_edge` 5, `mf_merge3` 5, `mf_merge2` 5, `adam_curv_psi` 2, `ms_adam_one` 2; none on
codrna (one run of `zm_mf_adan`), ijcnn1, protein, seismic, rcv1, realsim, mnist. Example, shuttle, `adam_curv_psi`,
seed 20: 1e-6 at 6.5 passes, gap 8.6e-4 at 15 passes, 1e-9 at 25 passes; seed 33: 1e-6 at 26 passes, 4.0e-4 at 45,
1e-9 at 55. `cc_curv_edge`, shuttle, seed 35: 1e-6 at 7.5 passes, 5.2e-3 at 91 passes, 2.1e-3 at the end of the
budget (the run is counted as reaching at 7.5). Command: the loop over `work/res/shuttle__fresh.json` printed by
`python3 work/atk_report.py --detail` (rows "fresh settle") and the flag `left6` of each run.

## 4. Other batch sizes

PENDING (Section filled when the registered tunings at `b = 32` and `b = 512` are complete).

## 5. Harsher readings of the evaluator's cells (seeds 10 to 19)

See the rows "gap 1e-9", "default rule", "exact Newton by passes alone", "every published method by passes alone"
and "budget 100 on passes + matrix" of Section 8. "Exact Newton by passes alone" replaces the target by the passes
of `newton_exact` where they are smaller (mushrooms 11, phishing 10, protein 9, w8a 13, seismic 9, connect4 5).

## 6. Seconds

PENDING.

## 7. Multiplicity

What the notes of the lineages say about variants scored on the ten reporting seeds before the submission (read in
the notes on 23 Dec, 23:00 to 23:15):

| lineage | variants scored on the reporting seeds | source |
|---|---|---|
| design_adam_curv (`adam_curv_psi`) | 4 versions, three registered sweeps | `v2_design_adam_curv.md`, Section 0, item 3 |
| design_adam_matrix (`table_adam_fisher`) | 12 variants designed, two registered sweeps read before the last | `v2_design_adam_matrix.md`, Section 8, item 1 |
| design_adam_diag (`tad_floor`) | 16 method files compared through their ten-seed registered medians | `v2_design_adam_diag.md`, Section 8, item 3 |
| design_adam_sparse (`adam_visit`) | 5 variants, B to E compared by their registered counts | `v2_design_adam_sparse.md`, Section 6, item 1 |
| zoo_momentum (`zm_mf_adan`) | 9 submissions; ten-seed sweeps of moment laws on three designs in its own copy | `v2_zoo_momentum.md`, Sections 4 to 6 |
| merge_free, merge_strict, cheapcurv | 3, 2 and 2 submissions; no own ten-seed sweep found in their notes (not stated) | the queue folder |

The queue held 49 submissions of 18 lineages at 23:13 (count of the folders of `inbox/` in the shared evaluation
folder). Reading: the fresh seeds of Section 2 remove the selection on SEEDS from the counts, and nothing changes;
the selection on DATASETS (constants, rules and variants chosen on these thirteen) is not touched by any rerun on
the same datasets and stays the main reason why every count is a development result.

## 8. Per-method tables

PENDING: pasted from `python3 work/atk_report.py`.

## 9. What was not checked

- The published side on fresh seeds is the three best published methods per dataset, not all 45; on sensorless no
  published method was rerun.
- `lam = 1e-2/n` was not attacked (the evaluator's second scoreboard was incomplete at 23:17: two methods, two
  datasets).
- The default rules were not rerun on fresh seeds; the tuning itself (seeds 0 and 1) was not redone with other
  tuning seeds.
- The fixed-configuration runs at `b = 32` and `b = 512` use ten seeds, and a configuration selected at `b = 128`:
  they measure the transfer of the selected step, not what the method can do at that batch size.
- Seconds are indicative: shared workstations, one seed, three repetitions.
- No code of any method was read for this note (the auditor does that); nothing here checks the charging.
