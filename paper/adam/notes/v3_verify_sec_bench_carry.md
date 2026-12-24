# Check of the sections "Methodology" and "What carries over to Adam" of the report, and of the appendix on the methods

24 December 2026, late evening. Files read and corrected: `report/sec_bench.tex`, `report/sec_carry.tex`, `report/app_roster.tex`.
`tab_roster.tex` is generated and was not edited. "P" is `process/BENCH_PROTOCOL.md`; "STATUS" is `process/STATUS.md`, section "Reviewed results".
No proof was checked again and nothing was run: the text was compared with the protocol, the code and the reviewed notes.

## 0. Overview

- **False or misleading sentences corrected: 9** (B1 to B6, C1 to C3). **Missing hypotheses or disclosures added: 18 entries (10 and 8), listed below.**
- The figures quoted in the two sections agree with their sources. No tag was raised.
- Length, in printed lines: Methodology 100 before, 105 after; "What carries over" 57 before, 61 after. The added lines are disclosures.

## 1. Methodology (`sec_bench.tex`)

False or misleading:
- B1. MNIST was described as run at lambda = 1/n with scaled features. It runs with pixels/255 and lambda = 1e-4, and has no second track (`bench/core.py`, `load_problem`; `drive.py`, STAGES).
- B2. "Registered before the first run of the benchmark" (first list): four variants were added after published results had been seen. Now "closed when the first candidate was frozen" (P, A2.0, A2.4, A2.5).
- B3. The first candidate was "run on the thirteen LIBSVM datasets": it ran on the ten dense ones and cannot run on the three sparse ones (stored cells; P, A1.9, A4.1). The second dataset it wins is named: mushrooms (`v2_targets.md`).
- B4. Its schedule was "fixed": the step shrinks geometrically and both its numbers are tuned (P, A2.1, A2.2).
- B5. "The one published method that uses batches of one row": NIM now also has a one-row form. Now "without dual coordinate descent" (P, A7.2, A8.2; SPEC of `bp_nim_b1`).
- B6. The small problems were "cut from these data": six are, the seventh is synthetic (`tools/make_proxies.py`).

Missing, added:
- Arithmetic that reads no new data is free, so the cost is not a time (harness README; `v2_audit.md`, items 6 and 10).
- The gap is read on a grid (every half pass from 1.5 to 8, then every pass) and the first reading below the target counts, even if the run leaves it (`core.py`, `checkpoint_grid`; P, A2.6; `dev_score.py`).
- The limit of 100 passes does not include the matrix passes (`dev_score.py`; `v2_audit.md`).
- What a matrix pass is: one d x d matrix built from n rows (harness README).
- The setting is selected on passes alone, or on the final gap if none reaches (`run.py`, `score`; `v2_audit.md`, item 8). Tuning runs are cut when they stall (P, A2.7).
- The ten final seeds were often seen during the design on the development data (`v2_audit.md`, item 7).
- news20 counts as not better in the protocol's total of fourteen (P, A4.3).
- The fresh criterion is at the gap 1e-6 (P, A8.2). The sentence "this test has not been run" is printed while the macro `\RanFreshMain` is 0 and disappears by itself.
- The protocol fixes how the final method is chosen (P, A6.4).
- Tag "proved": what a reviewer added was read by a final checker in the first round, by nobody else in the second (STATUS; review logs of T7 and T8).

Wording:
- Readings by a second agent: "when the tables of this report were generated, a reading by a second agent was on record for X of Y". True whether or not the two running readings finish.
- Published methods were added when found missing, not only when stronger (P, A6.2); they lower a target where they are better.
- "The usual choice in the literature" for lambda = 1/n removed: the literature note records other choices (`lit_matrix_family_sota.md`).
- Overview added at the head; long sentences split.

## 2. What carries over to Adam (`sec_carry.tex`)

False or misleading:
- C1. The law for beta2 close to one was written with the noise of one sample but without a batch size: it holds in that form for b = 1 only (`sec_f2.tex`, Theorem fixed law).
- C2. "With beta1 different from beta2 the limit can depend on the start; examples for beta2 <= 1e-4": those examples are laws with several zeros of the mean step; the start was seen to decide in one run example (STATUS, T1). Reworded.
- C3. "On a lattice it never settles" was said of sign and polar steps: it is about sign descent, and about the displacement times the batch size (abstract of paper II).

Missing, added:
- Rows 2 to 5 of the table concern the mean step, not the iterates (STATUS, T2, T3, T5, T6). "Mean step", polar factor and lattice are defined.
- Displacement: how close beta2 must be to one is not explicit; the derived law needs a density (STATUS, T2).
- Rare classes: beta1^2 < beta2 for the proved collapse; Poisson counts for the floor; the thresholds change when all logits are trained (STATUS, T5).
- Matrices: the statement is about Shampoo-type steps, epsilon = 0, beta1^2 < beta2 (`sec_f4.tex`).
- Table: strongly convex sum (`sec_f5.tex`, Theorem table).
- Floor of Adam with exact gradients (note T8, Theorem floor and its review): the usual start m0 = v0 = 0 is not covered; the case beta1 = 0; partly known in print.
- AdamSAGA: one step size (0.002) and 65 passes (`n3_mnist.md`). Whitened Adam: fewer passes but more seconds (STATUS, N3).
- Hoeffding: "displaced" now says what is proved, a nonzero mean step at the minimizer (STATUS, O1).

T9 is not used in this section.

## 3. Appendix on the methods (`app_roster.tex`)

- Added: what the mark of the unread files means; which methods do not use batches of 128; the nine study variants left out (`drive.py`, role study-baseline); scikit-learn's two solvers, registered by P, A3.1 and never run in the benchmark.

## 4. Left for the owner of the other files

- `make_numbers.py`: captions print lambda = 1/n for MNIST too (it is 1e-4). The caption of `tab_roster.tex` says "not read by a second agent": "no reading on record" would be exact.
- The counts asked by A4.3 against the study variants, and in seconds, are not produced by `make_numbers.py`; A3.1 (scikit-learn) has not been carried out.
- The four NIM files are not in the list of added methods at the small lambda (`extra_targets.json`, `baselines_ill`), so its targets do not include NIM yet.
- `app_process.tex` says that T9 has no recorded review: part A now has one (`v3_verify_t9a.md`).
