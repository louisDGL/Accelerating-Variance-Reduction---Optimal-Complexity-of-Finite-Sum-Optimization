# Status of the two-batch study

Updated 2026-12-10 19:10 CET by the VSCode session, which owns the note since the handoff of 10:05 (below). Earlier
entries were written by the detached session "twobatch2" (its host job has ended; nothing of the study is running).

## State: DELIVERED, revised four times after independent audits; an extension over many instances is in progress
- Deliverable: `theory/bias_law/notes/two_batch_correction.pdf` (two pages) and `.tex`; numbers in
  `two_batch_correction_numbers.tex` (1303 macros written by `analyze.py`; provenance of each in
  `results/bias_law/two_batch/report_numbers.json`); figure `figures/bias_law/fig_twobatch_bias.pdf`.
- Content since the third revision (`process/reviews/final4_three_metrics_check.md`): three metrics side by side, and
  what one run achieves next to every ratio pooled over the chains (a pooled ratio measures a bias). The fourth
  revision changes no measured value: it states the scope of the headline, restores a hypothesis, gives uncertainties
  to the ratios of medians and rounds upper limits upwards.
  On the finite sum of the paper's Figure 3, zero of the corrected mean field against that of Muon at batch 2b, at
  b = 8: 11 % of its gradient norm, 5.9 % of its excess loss (24 % on the scale of a norm), 56 % of its distance to the
  minimizer; for 2 <= b <= 64: 4.5 to 24 %, 0.45 to 7.2 %, and 50 to 60 % of the distance below b = 16 (20 % at b = 32,
  10 % at b = 64); on the two other instances at b = 8: 36 and 35 % of the distance. At b = 8 the residual lies along
  the flattest direction of the problem. One averaged run of R2 after 240000 steps: 6.4 % of Muon's excess loss and
  0.56 of its distance at b = 8, 3.2 % and 0.25 at b = 32; last iterate (medians) 56 +- 3 and 102 +- 6 % of the loss.
  With momentum 0.9 at b = 8 (120000 steps) the bias in distance is 13.2 +- 2.4 % of momentum Muon's (at 3.3 noise
  floors), but one run keeps 58 % of its excess loss: the variance dominates.
- Compute: finished. Ten phases, 805 shards, none failed (`python3 tb_slurm.py status`); about 95 core-hours on four
  workstations of the school cluster. Six complementary runs by the VSCode session (`extra/`, sheets in
  `process/reviews/extra/`, synthesis `process/reviews/extra_runs.md`). The last revision needed no new compute (the
  excess loss is computed from the existing shards). No job of the study is left in the queue.
- Reviews: code, mathematics, prior art and its independent check, radial argument, jury read; final review of the text
  in two parts (`final_numbers.md`: no wrong number; `final_claims.md`: six overstated claims, all corrected), then a
  second pass of the same reviewers on the final text (appended to the same files). Then a second, independent audit
  of the delivered text by four fresh reviewers, each finding handed to an adversarial verifier (`final2_*.md`; record
  of the verdicts and of what was changed: `final2_verdicts.md`): 32 findings, none refuted, no wrong number; all are
  wording, scope or missing qualifiers, and all are applied in the current note except one that no result file supports.
  Then a check of that revision (two reviewers, two verifiers; `final3_revision_check.md`): 11 findings, none refuted,
  no wrong number, one of substance (the bias in distance), all applied. Then a third check (three reviewers, three
  verifiers): 14 findings, none refuted, no wrong number, two of substance (the excess loss was missing; with momentum
  the most favourable statistic was put forward); an independent recomputation of the excess loss from the shards (82
  of 82 macros reproduced); and a final check of the three-metric text (four reviewers, four verifiers): 24 findings,
  none refuted, no wrong number, three major on two points (the first sentence of the box did not name its problem nor
  its batch sizes; a cut had removed the hypothesis "zeros within O(1/b)" of a bound), all applied. Record of the four:
  `final4_three_metrics_check.md`.
  Then a check of these corrections before their commit (three reviewers, three verifiers; part E of the same sheet):
  15 findings, none refuted, no wrong number, three minor (a stale slide number, the batch sizes of a range of the box,
  two ranges that overlap through one seed only), all applied except one note that does not fit in the two pages (the
  entries "< 10^-11" of the SAGA rows of Table 1 are a rounding threshold, not a noise-floor limit).
- Git: branch `two-batch-correction`, pushed (delivered version: commit d41eb86, 10:04; first revision: 2ca439d,
  "note revised after the second independent audit"; second revision: 7342d65, "bias in distance to the minimizer";
  third revision: 046cc53, "excess loss as third metric"; fourth revision: the commit that follows it, "corrections
  of the final check").
  Not in git: the raw shards (`results/.../shards/`, ignored),
  two raw files of the complementary runs above 2 MB (`extra/eta_tasks.jsonl`, `extra/cdiag_lines.jsonl`), the
  machine-specific launchers of `process/` (ignored).

## Evening extension (2026-12-10, IN PROGRESS: this section says which steps are done)
Why: the note's recurring limit is "one instance" (the paper's Figure 3 sum for the zeros and the runs, the talk's
8 x 40 instance for the cooldown, least squares only). The user allowed the whole cluster for the evening of 10 December,
so six complementary runs replace these single instances by statistics over many instances. Each run is a module
`extra/x_NAME.py` for the multi-node pool `extra/x_pool.py` (`tasks`, `run_one`, `finalize`; `--plan`, `--validate`,
`--finalize`): `inst` (zeros of the four mean fields on 64 fresh instances), `bigb` (the paper's instance at more and
larger batch sizes, fitted exponents), `momx` (momentum: 16384 chains), `runsx` (runs with decaying lengths on 64
instances), `coolx` (cooldown benchmark on 15 other instances and 100 fresh evaluation seeds), `logit` (a
non-quadratic objective: two-output ridge logistic regression).

Steps:
1. [done] corrections of the final check committed and pushed (fourth revision);
2. [running] the six scripts are written by six agents and each is tested by a second agent;
3. [to do] compute on the cluster (one exclusive node per array task, `nice -n 19`, jobs of 1 h 15 at most);
4. [to do] `--finalize` of each run, independent verification of each from its raw parts, sheets in
   `process/reviews/extra/`;
5. [to do] note updated within its two pages, changed passages reviewed against the sources, records, commit, push.

Nothing of the study may still run on the cluster on the morning of 11 December (`squeue -u <user>` must be empty).

## What is not established (see the note, "Limits and open points")
A gain in distance to the minimizer at small batch sizes comparable to the gain in gradient norm (measured: it is not);
a gain for one run with momentum 0.9 (measured at b = 8: one run of R2 keeps 58 % of the excess loss of momentum Muon
at batch 2b, R1 none); convergence of the iteration; the order b^-2 beyond one law in dimension one; the bias beyond the least-squares
instances tried (so: non-quadratic objectives); lattice noise. Under heavy tails the correction under-corrects; without
replacement the cancelling weight changes and with sqrt(2) the gain is lost when 2b/n reaches about 0.3 (dimension one,
one fixed sample of n = 200 draws);
the variance of the averaged iterate rises (measured standard deviation 1.40 times that of Muon at batch 2b for R2);
on a quadratic plain SGD is unbiased without table and more precise.

## To rebuild (exact commands)
Macros, tables and figure (about 10 s; reads `results/bias_law/two_batch/*.json` and `extra/*.json`, writes
`theory/bias_law/notes/two_batch_correction_numbers.tex`, `results/bias_law/two_batch/report_numbers.json`,
`figures/bias_law/fig_twobatch_bias.{pdf,png}`):

    cd experiments/bias_law/two_batch && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 analyze.py

Only if a result file must be merged again from the shards: `python3 tb_slurm.py merge all` (same folder) before
(about one minute on one core; `merge bzeros`, `merge bruns` and `merge mom` write the distance and excess-loss
statistics). The post-hoc file of the 8 x 40 run is rebuilt with `python3 extra/x_cdiag.py --posthoc --T 200000`
(it reads the raw file `results/bias_law/two_batch/extra/cdiag_lines.jsonl`, which is not in git; `--T 200000` is the
horizon of that run: with another horizon the script finds no line and stops with a message).
`python3 extra/x_sgd.py --finalize` rebuilds `extra/sgd.json` from its lines. The merges and the post hoc need the
whole repository, not the study folder alone: `tb_lib.py` imports `muon/theory_checks/make_paper_figures.py` (the
paper's own problem and step functions), and `phaseC_cooldown.py` imports `muon/experiments/common.py` and `muon/lab`,
which imports `vrlab`.
PDF (run twice for the references; the auxiliary files go to a temporary folder, the PDF is copied next to the
`.tex`; `cp` is aliased to `cp -i` on this machine, hence `command cp -f`):

    cd theory/bias_law/notes && mkdir -p /tmp/tb_tex \
      && pdflatex -interaction=nonstopmode -output-directory /tmp/tb_tex two_batch_correction.tex \
      && pdflatex -interaction=nonstopmode -output-directory /tmp/tb_tex two_batch_correction.tex \
      && command cp -f /tmp/tb_tex/two_batch_correction.pdf ./two_batch_correction.pdf

Check after a build: `pdfinfo two_batch_correction.pdf | grep Pages` must say 2 (the note is full, with
`\linespread{0.97}` and top and bottom margins of 8 and 8.5 mm: 8 pt are free on page 2, less than one line, so every
added line needs a cut), and `grep -c Overfull /tmp/tb_tex/two_batch_correction.log` must say 0 (as must
`grep -c Underfull`).
Text numbers are macros `\tb...`; a number typed by hand in the `.tex` is a constant of the theory (0.2265, 0.453,
-1/1080) or a setting (grids, radii).

HANDOFF: note and analysis files released to the VSCode session at 10:05 (delivered version: commit d41eb86, pushed).
The detached session "twobatch2" does not edit them any more. The second independent audit of the final text was run
by the VSCode session (`process/reviews/final2_*.md`); the confirmed corrections are applied, the note rebuilt (2 pages,
no overfull box), committed and pushed (`process/reviews/final2_verdicts.md`).

## If shards must be recomputed
All compute is finished and no session needs to be kept alive. To recompute missing shards, resubmit a pool on one of the
four nodes (the launchers are machine-specific and not in git):
`sbatch -w <node> -c 28 --mem=40G -o <log> experiments/bias_law/two_batch/process/pool.sbatch`.
Then `python3 tb_slurm.py merge all`, `python3 analyze.py`, and build the note.
