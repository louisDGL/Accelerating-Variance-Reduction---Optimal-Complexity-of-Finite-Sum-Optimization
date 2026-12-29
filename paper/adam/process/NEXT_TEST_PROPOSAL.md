# Proposal, for the user to decide: a final test of ramp_v2 against Ramp as tested, and tuned Adam

**Status.** Written on 29 December 2026 (night session) for the user to decide; revised after an independent audit. Nothing in it has been run and no fresh data were opened. The figures that motivate it are *dev* figures (41 opened tasks, ten seeds), chosen among about 50 variants of this line (22 of the extra step, 9 with groups, 7 of the floor, 13 of the halving of the extra step), so part of their size is luck.

**The method.** `harness/ideas/ramp_v2.py`: Ramp's own switch, RampNewton verbatim where it picks it. On the RampSAGA part, at the end of each pass from the third on, with D_T the displacement of the pass and the inner product in diag(M)^-1: if <D_T, D_{T-1}> > 0, W += 0.5 D_T; if < 0, the pass count that sets the step's growth is halved, never below half the number of passes before this one (and never below 1).
*Dev* reads against Ramp to 1e-6: 0.959 at ridge 1/n (26 won, 3 lost, 12 tied), 0.958 at 1e-2/n (24 won, 4 lost, 13 tied); one loss at each ridge is a RampNewton task (ilpd, climate-model) where the iterates equal Ramp's and the harness's recorder counts one grid step more. On the 28 dev tasks where the switch picks RampSAGA (the analogue of H1): 26 won, 2 lost, median 0.93 at 1/n; 24 won, 3 lost, 1 where neither arrives, median 0.90 at 1e-2/n.

## 1. Hypotheses, committed before any download

Definitions as in the earlier test: a method arrives when six seeds of ten reach the gap within the budget; its cost is the median over the seeds rounded up to the grid; equal costs, a task where neither arrives, and a task without a valid reference value are ties.

- **H1 (primary).** Ridge 1/n, fresh tasks where Ramp's switch picks RampSAGA: ramp_v2 needs fewer reads than Ramp to reach 1e-6. One-sided sign test over tasks, ties dropped, level 0.05 (17 untied tasks: at least 13 wins, p = 0.0245; 20 tasks: at least 15). Also reported: median ratio, one-run figure, worst task.
- **H2.** The same at the ridge 1e-2/n.
- **H3.** Seconds to 1e-6, compiled, on a machine kept free of other work (repeats, seeds and order as in `timing.py` of the earlier test), on the fresh RampSAGA tasks where both arrive, pooled over the two ridges as one family of task-ridge pairs: holds if the one-sided sign test on the per-pair median ratios ramp_v2 / Ramp is significant at its Holm level and their geometric mean is below 1.
- **Order.** H1 first at 0.05; only if it holds, H2 and H3 with Holm's correction at 0.05.
- **Tuned Adam** (reads and seconds, 1e-3 and 1e-6): descriptive only. *Dev* gives no reason to expect a change at 1e-3 in seconds (the version without the floor, 16 tasks, ridge 1/n: 0.70 of tuned Adam's time against 0.71 for Ramp).
- **What refutes:** H1 not significant or a median ratio at or above 1; more than one task, over the two ridges taken together, where ramp_v2 does not arrive at 1e-6 while Ramp does; in seconds, a geometric mean at or above 1. A refutation is published as it is.
- **Power.** With 17 untied tasks the sign test passes with probability 0.57 if ramp_v2 truly wins on three tasks of four, 0.90 at 0.85.

## 2. Opponents

Ramp with the frozen code of the earlier test (same seeds and grid), run anew on the fresh tasks; Adam tuned per task and gap as before. Other solvers optional and descriptive.

## 3. Fresh data

`harness/closed.json` lists 40 tasks of the OpenML AutoML benchmark not in CC18 (names and sizes only): 3 already opened and 7 too large for numpy (excluded), 16 closed (usable), 14 anonymous challenge sets whose source must be checked first, from the public descriptions and challenge papers only, without downloading the data, before the list is frozen. The routing rule and a size cap are written before the download; two-class tasks with few columns will likely go to RampNewton and tie. Not fresh: the 20 guard tasks and the 64 tasks of the earlier test.

## 4. The guard

If used, it is question 2, judged at 0.05 × 2^(1−4) ≈ 0.0063. It adds little next to question 1 (a yes for ramp_mr, without the floor and with the slope test) and gives no figure; if asked, the rule says beforehand that a "no" stops the final test.

## 5. Risks found during the night (*dev*, made-up problems)

- **Restart tails**: removed by the floor on cylinder-bands and the long-row trap problem; at conditioning 1e8 the floor still reaches 1e-2 in only 7 runs of 10.
- **Long-row failures** (ramp_v2 itself), three groups: at conditioning 1e5 on two data seeds the floor lets Ramp's own step growth back to its cap (run seeds 20-29: 7 runs of 10 reach 1e-6, against 10 without the floor and 0 and 2 for Ramp); on another seed the extra step is the likely cause (Ramp 7 of 10, the extra step alone 2), while the slower 1e3 tail is not separated from the floor (53 passes against 38.5 without the floor and 28 for Ramp on run seeds 40-49; 45.5, 48, 28 on 30-39); on three more seeds at 1e5 nothing tried gets most runs to 1e-6 (Ramp at most 2 of 10). A waiver of the floor after two restarts in a row (`harness/ideas/ramp_v2s.py`, rrun=2) fixes the first group on new run seeds 40-49 (10/10 against 5, 7 and 8) and kc2 at 1e-2/n (9/10, on the harness seeds on which the value 2 was chosen), at no gain on dev (2 won and 1 lost at 1/n, 2 and 4 at 1e-2/n, medians 1.00, worst 1.13); the value 2 was chosen after the dev scores of two values. **Whether to freeze ramp_v2 or ramp_v2s[rrun=2] is a choice to make before the freeze.** Fresh tasks with uneven row lengths (e.g. amazon-commerce-reviews, perhaps anonymous ones with many columns) could show this; max/median of |x|² per task is reported as a declared covariate.
- **kc2 at 1e-2/n**: the floor gives up ramp_mr's rescue (2 runs of 10 against 10; the waiver above: 9, on the seeds where it was chosen).
- **No proof for the method as run**: the descent test was idle and is dropped (against the version with it: 41 tied at 1e-2 and 1e-3, 39 of 41 at 1e-6 at both ridges); the remaining sign filter is close to a coin flip below 1e-3 on long-row problems; convergence is derived only in a linear model of a pass.
- **Small effect**: about 4 % overall at 1e-6, and behind the best published method of each task (*dev* 1.47 at 1/n; 1.35 at 1e-2/n, where only L-BFGS and one other published method were run).

## 6. Rough cost (a guess from the earlier test's plan)

For 25 to 30 fresh tasks, some large (Higgs 1M rows, sf-police 2.2M, dionis 355 classes): H1 and H2 (Ramp and ramp_v2, 10 seeds, two ridges, reference values) about 50 to 150 core-hours, with the risk of failed reference values (three failed after 3,000 s each in the earlier test); tuned Adam about 200 to 600 core-hours (one tuning on news20.binary was estimated at about 57 core-hours; the six it needed were not run); timings 10 to 20 machine-hours. In all about 250 to 750 core-hours plus the timings (280 to 560 core-hours in the count of `blocks.py`): with three or four machines kept for the timings, one or two allowed nights, without the published methods.

**Work before any run:** the choice between ramp_v2 and ramp_v2s[rrun=2]; the chosen program ported into new files of the test's program (copies of `grit.py` and its C files under new names; the files hashed in `adam/bench/frozen_v2.json`, `cc18.py` and `cc18_table.csv` included, stay unchanged so that Ramp runs with the code of the earlier test); on the 41 dev tasks its reads equal those of the numpy file or differ by at most one grid step on at most two tasks (the earlier C port of the change did not match on every task); the coding table extended in a new file; the source check of the anonymous tasks; a new freeze file with the list, the rule, the size cap and the tolerance.
