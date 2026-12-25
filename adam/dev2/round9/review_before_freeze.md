# Hostile review of the row method before the freeze

Agent "reviewer", 25 December 2026, 17:13 to 18:45. Subject: rules R1 of the row method and their reference code (`psa_ref.c`, `psa_ref.py`), the four
planned claims (A) reads and seconds against tuned Adam, (B) "Adam's recurrences with another memory", (C) theorems on the growing step, (D) the final test.
Every figure below is a development figure on opened data. "Mine" = measured in this review (scripts and logs in the reviewer's private copy, folder
`r9_reviewer`, `work/` and `adam/results/logs/`); figures of other agents are named as theirs and were not rerun by me.

## 0. Overview

**Verdict.** The method works and my rerun reproduces its headline figures. The claims built on them do not stand as worded.

1. **(A) reads.** A real advantage at a gap of 1e-3 on small problems (median ratio to tuned Adam 0.28, quartiles 0.20 to 0.34, 31 problems, mine). Four
   corrections, each measured today and each against the method, shrink it: looks at the data that are not charged (reads x 1.25 at 1e-3), Adam's
   grid cut at small batches (Adam x 0.81), the Nesterov form of Adam (x 0.84), the metric that the method reads and Adam is not given (x 0.79 to 0.84).
   Measured together on sixteen small problems, one per raw dataset (E4, mine), they do not multiply. **At 1e-3 the advantage stands**: the ratio of
   reads goes from 0.31 against the stored Adam to 0.39 against an Adam with batch 2, the Nesterov form and the metric, and to 0.47 when each side pays one
   read for its look at all the rows: 2.1 to 2.6 times fewer reads (1.0 to 5 by problem; 13 problems, the method ahead on 12 or 13). **At 1e-2 the
   advantage does not survive**: 0.71 (the method ahead on 13 of 16) becomes 0.89 (8 against 8) with that Adam, and 1.06 (the method ahead on 5)
   when each side pays for its look; it stays (0.72 to 0.75, 13 of 16) only while the method's look is free and Adam's is not. On the full sets the
   corrections were not measured together; the look at the end of pass 1 alone brings 0.47 to 0.68 at 1e-3 (13 of 17) and 0.77 to 1.05 at 1e-2. At 1e-6
   the advantage over Adam is safe, and says little: Adam does not arrive within 100 passes on 43 of 49 problems, whatever method is put against it.
2. **(A) seconds.** The seconds on record are those of another program (single precision, earlier rules), timed with four processes on a shared machine:
   faster than Adam to 1e-3 on small problems (0.55), not faster on the full sets (1.03 to 1.24), not faster at 1e-2.
3. **(B)** cannot be written: by the protocol's own definitions (A5.1, A6.1) the method is not an Adam-type method, and the study's prior-art note says so.
4. **(C)** is a known result (Chambolle et al. 2017) in other notation; nothing proved covers the method as it runs.
5. **(D)** needs an amendment that says openly that the registered label and the registered gate (A9.2, A9.3, A9.8) are set aside. Its code still names
   another method.

**Before the freeze, in this order** (costs: measured durations of my jobs on 8 cores, or estimates marked as such):

| # | action | cost |
|---|---|---|
| 1 | freeze the corrected reference (no uncharged look, run independent of the measuring grid, safe solver); charge what remains | the corrections exist (agent "laws"); rerun of SMALL and BIG: under 4 minutes |
| 2 | give Adam the wider grid (batches 1, 2, 4; 8 and 16 above 5,000 rows; horizons 1, 2, 5), the metric (or centred columns), and decide on the Nesterov form | code: half a day (estimate); the 49 development tables took 13.8 minutes with the present grid: under an hour |
| 3 | measure 1 and 2 together, once, in the compiled codes, on cells no designer has measured (new subsamples, covtype, covtype_bin, usps) | one job of 25 minutes (estimate; E4 did it in numpy on 16 development cells in 9 minutes of 8 cores) |
| 4 | Amendment 10 with the wording of Section 3; rewrite Section 11 of the design and the names in `stats.py`, `sizes.py`, `blocks.py` | text, half a day of code, one rehearsal |
| 5 | one compiled code of the frozen rules, tested against the reference, timed alone on a machine | writing in progress (round 8); two timing jobs of 25 minutes |
| 6 | Adam tables at the ridge 1e-2/n; tuned Point-SAGA, SAGA, dual coordinate ascent in the main table | one job of about ten minutes; method files exist (agent "ablation") |

## 1. What I ran

| check | what | kind | result |
|---|---|---|---|
| A | `lab.py psa_ref` SMALL (32 problems, seeds 0-2, 40 reads) and BIG (17, seeds 0-1, 9 reads), ridge 1/n | rerun of the reference | reads / tuned Adam 0.63 / 0.26 / 0.06 (fewer reads on 28 / 31 / 32) and 0.57 / 0.37 / 0.06 (12 / 15 / 15): the figures of RULES.md |
| recount | job A under other conventions (`work/recount.py`) | arithmetic on stored reads | Section 2, objections 1, 6, 18 |
| E1 | tuned Adam with a wider grid, compiled code, procedure of `adamtab.py`, 8 small problems, reported on seeds 10-19 | measured | reads x 0.93 (smaller batches) and x 0.91 (all additions) at 1e-2, x 0.89 and x 0.81 at 1e-3; the base grid gives the stored table exactly |
| E2 | Adam variants in numpy (one code for all), batch 8, 8 steps x 5 schedules, tuned on seeds 0-1, reported on seeds 10-14, 5 small problems | measured, ratios only | objection 4 |
| E3 | plain Adam against Adam in the metric of the row method, same code and grid, 12 small problems | measured, ratios only | objection 3 |
| E4 | the corrections of Adam together: plain / Nesterov form / in the metric / both, batches 2 and 8, 7 steps x 5 schedules, 30 passes, tuned on seeds 0-1, reported on seeds 10-14; 16 small problems, one per raw dataset | measured | objection 3, tables |
| H | same seed, two recording grids, two machines with different processors, 2 problems x 2 seeds | measured | objection 11 |

## 2. Objections, ranked by the damage they can do

**1. The reference code looks at all the rows several times without charge.** With the charge that the design itself prescribes, the advantage at 1e-2
disappears and the one at 1e-3 on the full sets becomes fragile.
- *Evidence (code read).* `psa_ref.py`: the first step uses `x2.mean()`, the mean of `|x|_P^2` over **all** rows, before any row is read; `metric(m)`
  recomputes `|x_i|_P^2` of every row at each renewal and at the end of the first pass, and `L = h * x2` uses the new norm of every row. Charged: 64 rows
  (`prob.matrix += ms / n`) and the visits. The data are read through `prob._X` and the charges are declared by the method itself, not counted by the harness
  (protocol, Section 8). Design, Section 5: "every other full read (norms of the rows, statistics of the columns, recomputed means), one each".
- *Evidence (my recount of job A; wins = problems with fewer reads than tuned Adam).*

  | looks charged | SMALL 1e-2 | SMALL 1e-3 | BIG 1e-2 | BIG 1e-3 |
  |---|---|---|---|---|
  | none (as measured) | 28 of 32, ratio 0.63 | 31 of 32, 0.27 | 12 of 17, 0.77 | 15 of 17, 0.47 |
  | the norms at the end of pass 1 | 17, 0.89 | 31, 0.34 | 7, 1.05 | 13, 0.68 |
  | + the mean norm before the first step | 12, 1.17 | 30, 0.41 | 1, 2.44 | 11, 0.98 |
  | + the norms at the renewals | 11, 1.44 | 30, 0.48 | 1, 3.13 | 6, 1.22 |

  (ratios: geometric mean where both arrive.) The agent "laws" found the same defects and measured that the first and third cost nothing to remove (reads
  x 0.98 to 1.00) but that the second look is needed: charged, it costs x 1.40 / 1.25 / 1.09 on SMALL; without it the method diverges on badly scaled columns (their figures).
- *Before the freeze.* Freeze the corrected code; charge the look at the end of pass 1 as one read, or replace it by a rule that passes the bad-scale tests.
  Rerun SMALL and BIG (under 4 minutes).
- *If not done.* Every count of reads after the first pass carries "+1"; no sentence at 1e-2; on the full sets "13 of 17 at 1e-3".

**2. The protocol forbids what is planned, twice.** A9.2 and A9.8 say that the label `strict` may not change and that A9.3 alone decides what replaces
`ct_adam10`; A6.1 says that a statement about "Adam" may rest only on `strict` methods.
- *Evidence (texts read, recurrences checked by hand).* A5.1 asks for a first-moment accumulator over time, a second-moment accumulator, a step
  `W - eta P(V) m`, and (a) a setting of the switches that gives plain Adam, checked numerically. The row method has: no average over time (J is the mean of
  a table and enters through a drift and a correction); a metric made of second moments of the **data**, at exponent one, frozen after the first pass; an
  implicit step. A5.1 (b) names exactly these cases ("if V is frozen, if beta1 = 0, or if the exponent is not one half"); (a) cannot be met. By A6.1 the
  label is `other` ("a dual method"): it has no exponential average at all, so not even `broad`. The prior-art note of this afternoon lists "an Adam-type
  method" among the sentences that may not be used. `stats.py` still has `OURS = "ct_adam12:default"` and the forfeit of two tasks for matrices.
- *Before the freeze.* Amendment 10 as in Section 3. Cost: text; the code of the final test renamed and rehearsed on the four opened tasks.
- *If not done.* The report says that the registered method was replaced after development figures of both were known, that the gate A9.3 was not applied,
  and that the final test is exploratory for the row method.

**3. The comparison is not at equal information: the method reads a metric from the data, Adam is not given it.**
- *Evidence (E3, mine; 12 small problems, 5 reporting seeds; small grid, so only the ratio counts).* Plain Adam run in the fixed metric of rules R1 (same
  objective, variables `W = V S'`, `S S' = P`, P from all rows) against plain Adam: reads x 0.72 at 1e-2 (range 0.19 to 1.84; fewer on 7, more on 1) and
  x 0.84 at 1e-3 (0.19 to 1.50; fewer on 5, more on 3 of 11); the better of the two: x 0.69 and x 0.79. On codrna@1000: 4 / 10.5 / never becomes
  0.75 / 2 / 46 reads; the row method needs 1.06 / 1.57 / 5.82. At 1e-2 the better Adam of this small grid is below the row method on 6 of 12 problems,
  at 1e-3 on none. The other side of the same fact (agent "ablation", 10 seeds): without the mean direction the row method reads 1.14 / 1.17 / 1.36 times
  more on SMALL and 1.77 / 1.24 / 1.44 on four full sets. The LIBSVM development sets are scaled and not centred; the mean direction of the metric is centring by another name.
- *Evidence (E4, mine; the corrections of objections 1, 3 and 4 together; 16 small problems, one per raw dataset; Adam: median of seeds 10-14; the row
  method: job A, seeds 0-2).* Reads to 1e-2 and to 1e-3 ("-": Adam needs more than the 30 passes of this check):

  | problem | stored Adam | Adam, batch 2 and Nesterov form | + metric, free | + metric, one read charged | row method | row method, one look charged |
  |---|---|---|---|---|---|---|
  | codrna@1000 | 2.75, 6.88 | 2.75, 6.00 | 0.75, 2.00 | 1.75, 3.00 | 1.06, 1.57 | 2.06, 2.57 |
  | mushrooms@1000 | 1.00, 4.50 | 1.00, 3.75 | 1.00, 3.75 | 1.00, 3.75 | 1.32, 2.81 | 2.32, 3.81 |
  | phishing@2000 | 1.75, 7.38 | 1.75, 7.25 | 1.00, 5.75 | 1.75, 6.75 | 1.28, 2.54 | 2.28, 3.54 |
  | cc18_32@1000 | 3.26, 15.0 | 3.00, 12.0 | 3.00, 12.0 | 3.00, 12.0 | 2.31, 3.82 | 3.31, 4.82 |
  | sensorless@1000 | 5.13, 20.0 | 5.00, 20.0 | 4.00, 20.0 | 5.00, 20.0 | 4.56, 6.57 | 5.56, 7.57 |
  | ijcnn1@1500 | 1.75, 6.75 | 1.50, 6.00 | 1.25, 5.25 | 1.50, 6.00 | 1.29, 2.55 | 2.29, 3.55 |
  | w8a@600 | 3.00, 15.0 | 3.00, 13.0 | 3.00, 13.0 | 3.00, 13.0 | 3.61, 4.86 | 4.61, 5.86 |
  | cc18_28@600 | 3.00, 12.0 | 3.00, 12.0 | 3.00, 12.0 | 3.00, 12.0 | 2.86, 4.11 | 3.86, 5.11 |
  | cc18_146195@800 | 8.00, 45.0 | 9.50, - | 8.50, - | 9.50, - | 4.09, 6.34 | 5.09, 7.34 |
  | seismic@1000 | 6.75, 28.0 | 5.75, 28.0 | 5.75, 27.0 | 5.75, 28.0 | 3.57, 5.32 | 4.57, 6.32 |
  | protein@800 | 18.3, 68.0 | 18.0, - | 17.5, - | 18.0, - | 12.6, 17.6 | 13.6, 18.6 |
  | shuttle@2000 | 1.75, 9.50 | 2.00, 6.00 | 1.00, 6.00 | 2.00, 6.00 | 1.53, 2.78 | 2.53, 3.78 |
  | cc18_2074@600 | 6.38, 26.0 | 6.00, 25.0 | 6.00, 25.0 | 6.00, 25.0 | 3.86, 5.87 | 4.86, 6.87 |
  | cc18_7592@1000 | 11.0, 70.0 | 11.0, - | 7.25, - | 8.25, - | 2.81, 5.82 | 3.81, 6.82 |
  | cc18_6@2000 | 3.25, 12.0 | 3.50, 12.0 | 3.50, 12.0 | 3.50, 12.0 | 2.53, 4.03 | 3.53, 5.03 |
  | cc18_3573@1000 | 4.50, 18.0 | 4.26, 19.0 | 4.26, 19.0 | 4.26, 19.0 | 4.57, 6.57 | 5.57, 7.57 |

  Reads of the row method over reads of Adam, geometric mean (range), and the number of problems where the row method reads less:

  | convention | 1e-2, 16 problems | 1e-3, 13 problems |
  |---|---|---|
  | stored Adam, looks free (the convention of RULES.md) | 0.71 (0.26 to 1.32), 13 | 0.31 (0.19 to 0.62), 13 |
  | Adam with batch 2 and the Nesterov form, looks free | 0.72 (0.26 to 1.32), 13 | 0.34 (0.19 to 0.75), 13 |
  | + the metric given to Adam, nobody charged | 0.89 (0.39 to 1.53), 8 | 0.39 (0.20 to 0.78), 13 |
  | + one read charged to each side for its look at all the rows | 1.06 (0.46 to 2.32), 5 | 0.47 (0.23 to 1.02), 12 |
  | Adam pays for the metric, the row method's look stays free | 0.75 (0.34 to 1.32), 13 | 0.36 (0.19 to 0.75), 13 |

  The metric given to Adam is computed from all the rows: it is a full look, which is why the last two lines charge it (then Adam takes it only where it
  pays: 3 of 16 and 2 of 13). Free, it is chosen on 8 of 16 problems at 1e-2 and 4 of 13 at 1e-3; batch 2 on 10 and 7; the Nesterov form on 3 and 6.
  Adam with everything over the stored Adam: 0.79 at 1e-2 and 0.81 at 1e-3 (0.27 to 1.08): less than the product of the separate ratios (about 0.6).
  At 1e-2 the sign of the comparison is decided by the accounting; at 1e-3 it is not. On the three problems marked "-" the stored Adam needs 45 to 70
  reads and the method 6 to 18: the largest ratios of the table are not touched by this check.
- *Before the freeze.* Add the change of variables (or centring where the recipe of a suite allows it) to Adam's menu in `adam_star.py` and `cadam.c`:
  two more products of size K x d per update; charge it as the method's looks are charged, or build it from the first 64 rows as the method does (not
  tested). Rerun the development tables. In suite A numeric columns are centred, so expect less there; one-hot columns, the column of ones and the second
  scaling are not.
- *If not done.* "Adam was run on the columns as given, our method builds a metric from them; giving Adam this metric multiplied its reads by 0.72 at 1e-2 and
  by 0.84 at 1e-3 on twelve development problems (by 0.19 on one dataset), and left no advantage at 1e-2 on sixteen."

**4. Adam is not tuned as well as it could be on small problems: its batch sits at the edge of the grid.**
- *Evidence (stored tables, read).* The chosen batch is the smallest of the grid (8) on 29 of 32 small problems at 1e-2 and 25 of 31 at 1e-3; on the
  full sets the smallest (32) on 16 and 12 of 17. The design extends the grid at an edge for the step only.
- *Evidence (E1, mine; 8 small problems, compiled Adam, 10 reporting seeds).* Batches 1, 2, 4, 16 added: reads x 0.93 at 1e-2 and x 0.89 at 1e-3 (range 0.68
  to 1.00); a batch below 8 is chosen in 12 of 16 cases. With horizons of 1, 2, 5 passes, eps 1e-4 to 1, five pairs (beta1, beta2), warm-up of 0.5 and 2 passes
  as well: x 0.91 and x 0.81 (range 0.53 to 0.95 at 1e-3). At 1e-6 nothing changes: Adam arrives on 2 of 8 with either grid.
- *Evidence (E2, mine; 5 small problems, numpy, batch 8, 5 reporting seeds; ratio to plain Adam).* Nesterov form: x 0.90 at 1e-2 (0.69 to 1.00), x 0.84 at
  1e-3 (0.57 to 0.95). AMSGrad: 1.00, 1.00. Ridge outside the moments as published (AdamW): 0.96 on 4 of 5, then 1.34 on 3 of 5, it has another fixed point.
  Ridge outside and implicit in Adam's metric: 0.99, 1.01. Averages over 0.3 pass or with polynomial weights: 0.87 at 1e-2 (0.50 to 1.00), 1.00 at 1e-3.
  Not tested: restarts, runs beyond 100 passes, first steps above 3 (the chosen steps are never at that edge).
- *Before the freeze.* Batches 1, 2, 4 (8, 16 above 5,000 rows) and an edge rule for the batch; horizons 1, 2, 5; a written decision on the Nesterov form
  (in Adam's menu, or a named arm printed next to it). Cost: stage 1 about twice as large, batch-one runs up to 8 times more updates per pass; the three
  nested grids of E1 took 0.1 to 0.4 minute per small problem.
- *If not done.* "Adam's batch was the smallest of its grid on N of 64 tasks; on development problems a wider grid lowered its reads by 9 % at 1e-2 and
  19 % at 1e-3, the Nesterov form by 10 and 16 %."

**5. What beats Adam here is Point-SAGA (2016); the rules buy freedom from one number.**
- *Evidence (agent "ablation", their figures, 10 seeds, 21 small problems).* Point-SAGA with permutations and its best constant per problem: 0.96 / 1.20 /
  1.84 times the reads of the rules, and fewer reads than tuned Adam on 20 / 21 / 18 of 21. With independent draws 1.23 / 1.56 / 2.47; SAGA 3.2 / 7.1 / 10;
  implicit SGD with distance over gradients 2.7 / 9.9 / 18. Without the table, on four full sets: 1.00 at 1e-2. Explicit row steps with the same rules fail.
- *Before the freeze.* Tuned Point-SAGA (permutations), dual coordinate ascent and SAGA enter the main table of the final test next to Adam (Section 8.4 of
  the design has SAGA and dual ascent; add Point-SAGA). The claim is "no tuning", not "a new fast method".
- *If not done.* "A constant-step Point-SAGA tuned per problem reads as little at 1e-2 and 1.2 times more at 1e-3."

**6. At 1e-6 the ratios are a convention, and "2 to 10 times" is true at one gap only.**
- *Evidence.* Stored tables: tuned Adam never arrives at 1e-6 within 100 passes on 43 of 49 problems. `lab.py` counts an absent method as 200 reads: the
  ".06" and ".07" of RULES.md are mostly "14 reads / 200". Where both arrive (3 + 3 problems, mine): 0.10 and 0.13. Any linearly convergent method wins
  this comparison (plain dual coordinate ascent: 0.46 in the same convention, agent "momentum"). Per problem at 1e-3 (mine): SMALL 0.083 to 1.24, quartiles
  0.20 / 0.28 / 0.34; BIG 0.14 to 1.26, quartiles 0.35 / 0.50 / 0.57, ratio at or above 0.5 on 9 of 16. At 1e-2: medians 0.67 and 0.82. Against the
  corrected Adam of E4 (objection 3) the ratio at 1e-3 is 0.39 to 0.47 on 13 small problems: "2 to 2.6 times", from 1.0 to 5 by problem.
- *Before the freeze.* Nothing to compute. Wording: at 1e-6 "Adam does not arrive on N; our method needs R reads", never a ratio or a mean of a convention;
  the informative comparison at 1e-6 is with the best standard solver.
- *If not done.* It must be done.

**7. "Faster in seconds" rests on another program and on timings that do not follow the design.**
- *Evidence (read).* `race.py` times `acc_f3`: single precision, rules of 16:59, before R1. The reference is double precision. Flags differ
  (`-fassociative-math -fno-signed-zeros` against `-ffp-contract=fast -fno-tree-slp-vectorize`). Four processes ran on eight cores of a shared machine;
  Adam's configuration for seconds was chosen from seconds per pass measured inside a 14-process job. Figures (agent "momentum", seeds 10-16): SMALL 0.98 to
  1.04 of Adam's time at 1e-2, 0.53 to 0.55 at 1e-3 (faster on 30 of 32); BIG 1.21 to 1.81 at 1e-2, 1.03 to 1.24 at 1e-3 (faster on 9 to 11 of 17). Per row:
  38 to 49 ns in later passes against 19 to 26 for Adam, 86 to 150 in the first pass. Objections 1, 3, 4 all move these ratios toward 1.
- *Before the freeze.* One compiled code of the frozen rules; a test that it visits the same rows as the reference for the same seed (double), or gives the
  same reads over ten seeds within 2 % (single); timing with `timing.py` alone on a machine, on SMALL and BIG.
- *If not done.* No sentence on seconds, or: "a single-precision variant of an earlier version was faster to 1e-3 on 30 of 32 small development problems and
  not faster on the 17 full sets".

**8. The development figures are selected on 49 cells from 16 datasets.**
- *Evidence.* `cc18_table.csv`: cc18_14952 is phishing and cc18_146195 is connect4 (same raw data): the 32 small cells come from 16 raw datasets, the 17 full
  sets from the same. The rules were chosen on them (first-pass rule among about twenty variants; "kappa = 1 is sharp on the big sets", agent "firstpass");
  at least thirteen lineages were measured on the same cells. Precedent in this study: the agent "implicit" froze a rule and lost its advantage on 25 unseen
  cells (time ratio 0.61 on the selection cells, 1.23 on the unseen ones). The opened CC18 tasks letter, pendigits, satimage and adult are raw data of stage C:
  the transfer check of A7.4 is no longer clean for four of its seven datasets.
- *Before the freeze.* One validation on cells no designer has measured: 20 to 30 new subsamples (new seed, other sizes), and covtype, covtype_bin, usps
  after checking that rounds 5 to 8 did not use them; Adam tuned there with the wider menu; run once, printed whatever it gives.
- *If not done.* "Selected on these data; an earlier candidate of the study lost a factor two on unseen cells."

**9. At the small ridge the method fails on some problems and has no opponent.**
- *Evidence (agent "ablation", 10 seeds, 60 reads, ridge 1e-2/n).* 270 of 320 runs reach 1e-6; protein@1500 never reaches 1e-2; seismic@1000,
  sensorless@1000, sensorless@3000, cc18_2074@600 never reach 1e-6; reads to 1e-6 up to 58. No tuned Adam table exists at this ridge. The design repeats the
  four counts there.
- *Before the freeze.* Adam tables at 1e-2/n on SMALL (about ten minutes); then either repair or scope.
- *If not done.* Every sentence says "with ridge 1/n", and the limits give the count above.

**10. The theorems are known in essence and do not cover the method as run.**
- *Evidence (prior-art note; code).* Growing primal step and 1/T^2 on the table: DA-SPDHG, Algorithm 3 and Theorem 5.1 (2017), independent draws, known
  smoothness. The visit law has the form of their Example 5. Not covered: permutations; a curvature measured at the last visit, which is not a bound (on
  mushrooms the mean row curvature goes from 56 at the start to 0.066 at the minimizer, agent "firstpass": the step unit moves by a factor 850 along the run);
  visits that change every pass; blocks with a measured factor; the first pass; the renewed metric; the returned average. The stop of the growth uses
  `mu = lam / mean_c(1/M_c)`, larger than the strong convexity of the ridge in the metric (at most `lam min_c M_c`, less in the shrunk direction): a
  heuristic. The derivations of the note were "reviewed by nobody"; the theory agent finds that slope one is critical for the last iterate.
- *Before the freeze.* Nothing in the code. For the paper: a table rule / statement that covers it / status; each proof read by an agent who did not write it
  (two hours, estimate).
- *If not done, and in any case.* (C) reads "a short proof in our notation of a known type of result, extended to ..."; "new theorems" needs at least one
  statement not in print (objective at rate 1/T^2, permutations, measured curvature), and none is proved in the files I read.

**11. A run depends on where it is measured.**
- *Evidence (H, mine).* The method cuts its chunks at the recorder's grid. Same seed, another grid: another returned point on 8 of 8 runs, final gap
  3.1e-11 against 1.1e-10, 12.071 against 12.068 reads (codrna@1000, seed 1). Between two machines with different processors and the same compiler: not bit
  for bit (hash differs on 8 of 8), final gaps equal to 5 to 10 digits, reads to the three gaps equal on 8 of 8. Risks read in the code: `-march=native` and
  `-fassociative-math`; the visit counts come from `floor` of a floating sum, so one rounding can change the length of a pass and then the whole order; G and H
  live on the stack (16 K d bytes: beyond about K d = 500,000 the program stops).
- *Before the freeze.* Chunks independent of the grid (free: x 0.98 to 1.00, agent "laws"); fixed flags; heap memory; visits per pass stored with every run.
- *If not done.* "The timed run is not the run whose reads are reported."

**12. "Without tuned constants" is not what the rules are; "implicit step on eight rows" neither.**
- *Evidence.* RULES.md holds about eighteen numbers fixed on the development data (4 lam, 200, 64, 1/16, doubling, 8, 3, 0.3, 1/2, 1/4, kappa 1, slope
  1/4, 24, 1/8, 1/20, floor 1/2, 50, limit 1). Agent "ablation", SMALL, 10 seeds: kappa halved x 1.35 / 1.21 / 1.10 (fewer reads than Adam on 20 instead of
  28 at 1e-2); slope halved x 1.13 / 1.16 / 1.09; overlap factor 8: x 2.3 / 3.1 / 6.5; the others within 8 %. The block is eight separate row equations
  solved at the same point with a damping factor, not a joint implicit step; blocks of one give 0.99 / 0.99 / 0.96: the block is for speed only.
- *Before the freeze.* Wording only: "no number is tuned per problem; about eighteen were fixed once on development data", with the sensitivity table.

**13. A read is not a unit of work, and the reference keeps two more copies of the data.**
- *Evidence (count on `psa_ref.c`, by hand).* About 5 K d multiplications per row (scores, three accumulations, drift, average) plus the row equation,
  against 2 K d per row and 10 K d per update for Adam (`cadam.ops`): 3.3 K d at batch 8, 2.1 at batch 128. Measured ratio of nanoseconds per row about 2
  (objection 7). Memory beyond the data: two scaled copies (2 n d numbers), the table (n K), 3 n; Adam: 3 K d.
- *Before the freeze.* Counters of multiplications and of memory in the frozen code; the design asks for the column next to every count of reads.
- *If not done.* The words "work", "cheaper", "more efficient" stay out (design, Section 5); "more efficient" is defined as reads and seconds.

**14. Shapes of the final test that can sink it** (public sizes of the 64 fresh tasks in `cc18_table.csv`; no data opened).
- 17 tasks with 5,000 rows or more (8 above 20,000): on the full development sets the seconds at 1e-3 are not better, and reads tie once the looks are charged.
- 12 tasks with n >= 100 D (electricity, bank-marketing, numerai28.6, nomao, jm1, ...): Adam reaches 1e-3 in about one pass there (ijcnn1 1.0, mushrooms
  1.0, codrna 0.75); the method lost ijcnn1 and mushrooms at 1e-3.
- 20 tasks with symbolic columns (6 with nothing else): one-hot, not centred; mushrooms is lost at 1e-2 at its three sizes.
- CIFAR_10, Devnagari-Script, isolet, Fashion-MNIST (K d from 7,840 to 47,104): a read costs seconds in a row-by-row code; the time limits may decide.
- 9 tasks below 700 rows: 64 rows read in advance are 10 to 14 % of a read; a Newton solver costs microseconds there.
- *Before the freeze.* Section 11 of the design ("expected weak points") still describes the matrix method: rewrite it with this list; recompute the groups
  of Section 7 with the arithmetic of the row method.

**15. Published methods that would beat it, and where.** In seconds on small two-class problems: Newton on all rows or on a growing sample (agents "cfast",
"secant", "start": 0.13 to 0.74 of Adam's time to 1e-3 on codrna and ijcnn1 cuts, against 0.55 for the row method's fast variant). In reads at 1e-6: the
study's own matrix method (the row method needs 1.6 to 2 times its reads, agent "momentum"). At 1e-2 on large sets: tuned Adam, and implicit SGD without a
table. At 1e-2 on small problems: tuned Point-SAGA (0.96). With many rows per unknown and two classes: averaged stochastic Newton in one pass (agent "whiten":
2.5 to 7 times fewer reads at 1e-2 on codrna and ijcnn1). At the small ridge: accelerated methods with known constants, L-BFGS, Newton: not measured.
*Action:* these columns in the main table; the sentence rule of the design, Section 6 ("a standard solver is faster on N of 64, in the same sentence"), kept.

**16. Failures already on record that the frozen code must not carry.** A column offset of 1e4: 7 of 10 seeds arrive (agent "ablation"). The Newton solver
for more than two classes is wrong for large steps or margins (error up to 0.3), the weight of the average exceeds 1 for n <= 3, and the 200 virtual rows are
not invariant to the units of the columns (1e-2 at 2.5 to 2.8 reads instead of 1.5 on badly scaled columns) (agent "laws"). *Action:* freeze their corrected
code and rerun the hard set (minutes).

**17. What a user would need and does not get.** Sparse data: the reference is dense (work of size K d per block); the sparse code of round 7 follows older
rules. Streaming: no; a table of n K numbers, fresh permutations ("the same order in every pass is bad", agent "momentum"), rows addressed by number. Sample
weights: not defined. Other losses: any loss of a linear score with a cheap row equation; not models that are not linear in their parameters. Intercept
without penalty: no, the ridge on every weight enters the drift, `mu` and the stop of the growth. Large batches or a GPU: blocks of 32 already cost 1.07 /
1.14 / 1.77. *Action:* say it in the limits.

**18. The development counts overstate their precision.** Two or three seeds; a grid of a quarter read; at 1e-2 on the full sets three "losses" are ties
broken by the 64 rows read in advance (1.2515 against 1.25) and several wins are one grid step; cells share raw data (by raw dataset, as measured: 16 / 18 /
18 of 18 names at the three gaps; 9 / 17 / 18 with one look charged). *Action:* ten seeds, a grid of 0.05 read up to two reads, counts by raw dataset.

## 3. The statistical rule, and how Amendment 10 must be worded

**Is the rule of the design (Section 6) still right?** Its thresholds, yes, and they must not move now that development figures of the new method are known:
43 of 64 tasks, 37 of 53 families, Wilcoxon below 0.0125, median ratio at most 0.80. Four things were written for the matrix method and must be restated:
(i) "reads" must name the looks of objection 1; (ii) "batch 128 for every stochastic method" has no meaning for a method that visits single rows: its block
of 8 is part of its definition, and Adam's menu gets the small batches; (iii) the forfeit of two tasks, the cost-ratio groups and the expected weak points
describe matrices; (iv) the two tests at 1e-6 are near-certain for any linearly convergent method (objection 6): they stay, the text says so, and the
comparison with the best standard solver at 1e-6 is promoted next to them. If `ct_adam12` is run as a second registered method, the level of each test is
5 % / 8: 44 of 64 tasks and 38 of 53 families (exact two-sided sign probabilities 0.0037 and 0.0022, computed here).

**Text proposed.** "A10.1 The frozen method is not an Adam-type method. A9.2 and A9.8 said that the label `strict` may not change and that the rule of A9.3
alone decides what replaces `ct_adam10`. Both are set aside by this amendment, written after the development figures of the row method on opened data were
known (list), following the instruction of A9.7. The row method has no average over time of gradients or of their squares, an implicit step, and no setting
that gives Adam: its label is `other` (A6.1). Consequences. (a) No statement about Adam-type methods rests on it; the title and abstract do not call it a
variant of Adam. (b) The comparison of A9.5 stands: Adam is the opponent. (c) The rule of A9.3 was not applied to it; its count against the best published
method on stage A is N of 13 [to be measured], printed. (d) `ct_adam12`, the method that A9.3 designates, is frozen at the same time, run in the same test,
and its four tests are printed whatever they give; with two methods the thresholds are 44 of 64 and 38 of 53. (e) Suites, tasks, gaps, seeds and thresholds
are unchanged. Changed, all in favour of Adam: batches 1, 2, 4 (8, 16), horizons 1, 2, 5, the metric of the method given to Adam, [the Nesterov form].
(f) Reads of the method: visits / n, the rows read in advance, and one read for every other look at all the rows."

## 4. Wording, title, claim

"Adam's recurrences with another memory" is not defensible: none of the three recurrences survives, the protocol forbids the word (objection 2), and the same
sentence fits any preconditioned table method. "Point-SAGA with rules" is defensible and is what the ablations show (objection 5). A table "what plays the
role of each ingredient of Adam" may be printed as a reading aid, under the sentence "the method is not a variant of Adam": mean over time -> mean over the
rows of the last gradients (the table of SAG); second moment of the gradient at exponent 1/2 -> second moments of the columns times one measured curvature,
at exponent 1, frozen after one pass (a diagonal Gauss-Newton scaling); explicit step -> implicit row step; decreasing schedule -> growing step (the dual
acceleration of SPDHG).

**Title.** "Point-SAGA without tuning: measured curvature, growing steps and square-root visits, against Adam tuned per problem on ridge softmax regression."

**One-sentence claim** (figures to be replaced by those of the final test). "On ridge softmax regression, Point-SAGA run with one fixed set of rules and no
tuning reaches a relative gap of 1e-3 with fewer reads of the data than Adam tuned for each problem on N of 64 recognized tasks (median ratio r), reaches 1e-6
where Adam does not arrive within 100 passes on M tasks, is [faster / not faster] in compiled seconds on N' tasks, and shows no advantage at 1e-2 nor over
Newton-type solvers on small problems."

## 5. Limits section (text for the paper, 280 words)

**Limits.** (1) *Class.* Ridge softmax regression, linear in its parameters, dense data, penalty on every weight, ridge 1/n. Nothing is shown for networks,
sparse data, sample weights or an intercept without penalty. (2) *Small ridge.* At 1e-2/n the method did not reach a gap of 1e-6 within 60 reads on 5 of 32
development problems. (3) *Opponent.* The comparison is with Adam. A constant-step Point-SAGA tuned per problem reads about as little at 1e-2 and 1.2 times
more at 1e-3; Newton-type solvers are faster in seconds on small two-class problems. (4) *Gaps.* No advantage is shown at 1e-2. At 1e-6 the advantage
means that Adam does not arrive within 100 passes, which standard solvers also achieve. (5) *Cost.* A read of the method costs about twice the arithmetic of a
read of Adam, and the method stores K numbers per row; it cannot process a stream. (6) *Adam.* It was tuned over a grid of steps, schedules, batches and
averages for every problem and gap; smaller batches, its Nesterov form and columns rescaled as our metric does lower its reads by about 20 % on
development problems. (7) *Theory.* The statements assume independent draws and a known smoothness bound, and bound the error of the table. The method uses permutations,
measured curvatures, blocks, a metric read from the data and an averaged point: none is covered. (8) *Constants.* The rules hold about eighteen numbers,
fixed once on 49 development problems drawn from 16 datasets; they are not tuned per problem, and the development figures are selected on those data.
(9) *Reproduction.* Runs agree between processors to rounding, not bit for bit; seconds are those of one compiler and one machine.

## 6. The three figures I would want

1. **Every task, not a mean.** Reads of the method against reads of tuned Adam, one point per task, logarithmic axes, one panel per gap (1e-3, 1e-6) and the
   same two panels in seconds; lines at ratios 1 and 0.5; tasks where one method does not arrive on the border; symbols by shape (rows below 1,000, above
   5,000, one-hot, many classes). It shows the losers and the size of the effect.
2. **Who is beaten by what.** Performance profiles (Dolan and More) of reads to 1e-3 for: Adam as first tuned; Adam with the wider menu and the metric; tuned
   Point-SAGA; SAGA; L-BFGS; the method with every look charged; the method without each rule (growth, visits, metric, first pass). One picture for the
   fairness of the opponent and for the worth of each rule.
3. **Inside the runs.** Gap against reads and against seconds on six tasks, one per shape, with one failing case (small ridge), every seed as a thin line;
   under each, the step in units of 1 / mean curvature and the visits per pass: the first pass, the growing step, where Adam's best configurations stop.

## 7. Not checked, failed, and caveats on my own figures

- The corrections were measured together (E4) on sixteen small problems only (600 to 2,000 rows), in numpy, with a small grid (batches 2 and 8, 7 steps, 5
  schedules, 30 passes, 2 tuning seeds, 5 reporting seeds; every entry of the table is a median of five seeds that all arrive); batch 1, the short horizons and the
  other additions of E1 are not in it. The row method's reads there are those of job A on other seeds (0-2), and its look is charged by arithmetic (one read
  added after the first pass), not by running a corrected code. Three problems are outside the 30 passes at 1e-3. Nothing was measured together on the
  full sets.
- E2 and E3 use a small numpy grid (batch 8, 8 steps, 5 schedules, 2 tuning seeds): only their ratios are meaningful, and with five reporting seeds a ratio
  between 0.9 and 1.1 decides nothing. Adam in the metric was not run with the full grid nor in compiled code; its metric was computed from all rows, never
  from the first rows read.
- E1 was run on small problems only: the gain of small batches on the full sets is not measured.
- I did not rerun the figures quoted from other agents (ablation, laws, momentum, firstpass, implicit, cfast, secant, start, whiten), nor the seconds.
- Not read: the proofs of the theory agent, `ct12.py`, `timing.py` beyond its interface, the papers cited by the prior-art note.
- No comparison with Adam exists at the ridge 1e-2/n. The cross-machine check has 8 runs on two processors of the same family.
- One of my local tests ran about 18 seconds with one process, above the ten seconds allowed for the session machine; a script of mine was edited while
  its job was running (the job had loaded the earlier version; it is the version reported for E2).
