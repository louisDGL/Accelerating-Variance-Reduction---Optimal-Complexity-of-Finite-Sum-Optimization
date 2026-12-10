# Status of the two-batch study

Updated 2026-12-10 21:10 CET by the VSCode session, which owns the note since the handoff of 10:05 (below). Earlier
entries were written by the detached session "twobatch2" (its host job has ended).

## State: DELIVERED; fifth revision (statistics over many instances) committed; its final independent review is running
- Deliverable: `theory/bias_law/notes/two_batch_correction.pdf` (two pages) and `.tex`; numbers in
  `two_batch_correction_numbers.tex` (4291 macros written by `analyze.py`; provenance of each in
  `results/bias_law/two_batch/report_numbers.json`); figure `figures/bias_law/fig_twobatch_bias.pdf`.
- Content of the fifth revision (commit adcc211). The limit of the earlier revisions was "one instance"; six
  complementary runs of the evening of 10 December replace it by statistics over many (section below). Headline:
  the idea removes the first-order bias, not the variance, and does not replace the SAGA table.
  Zero of the corrected mean field against that of Muon at batch 2b (same number of gradients per step), finite sum of
  the paper's Figure 3, 2 <= b <= 64: 2.9 to 24 % of its gradient norm, 0.29 to 7.2 % of its excess loss, 50 to 60 % of
  its distance to the minimizer below b = 16; at b = 8: 10.8 +- 0.2 %, 5.83 +- 0.08 % and 55.6 +- 0.3 %; at b = 256 the
  gradient fraction is below 0.90 %. The decay of the corrected zero follows no single power law (exponent 1.31 between
  b = 8 and 16, 2.14 +- 0.07 over 32 <= b <= 96). On 64 other instances of the same law the medians at b = 8 are 11,
  2.9 and 33 %, and the three fractions are below 100 % by more than two s.e. on each instance at each b <= 64; the
  paper's instance is the third largest of the 65 in distance at b = 8.
  One averaged run of R2 after 240000 steps: 6.4 % of Muon's excess loss and 0.56 of its distance at b = 8, 3.2 % and
  0.25 at b = 32 (medians over 64 and 24 other instances: 3.3 and 3.3 %, 0.36 and 0.32, ahead of Muon at batch 2b on
  each); last iterate 56 +- 3 and 102 +- 6 % of the loss. With momentum 0.9 at b = 8 (120000 steps, 16384 chains) the
  bias in distance is 15.1 +- 0.6 % of momentum Muon's, but one run keeps 62.6 +- 0.6 % of its excess loss.
  Geometric cooldown on the 8 x 40 benchmark, 16 instances: R2 ends at a median 1.35, 0.63, 1.01 times the squared error
  of Muon at batch 2b for b = 8, 16, 32 (ahead on 1, 16, 8 instances): a gain at b = 16 only.
  Beyond least squares (ridge logistic regression, four instances, zeros of the mean fields): at most 8.0, 0.87 and
  7.6 % of the three metrics for b >= 32, but 10 to 84, 1.6 to 108 and 12 to 142 % at b = 8, and at least 2.2 times
  farther than Muon's zero at b = 2: no gain at small batches there.
- Compute: finished. Main phases: 805 shards, about 95 core-hours. Complementary runs of the morning: about 11
  core-hours. Complementary runs of the evening: about 721 core-hours (inst 409, bigb 119, runsx 88, logit 58, coolx 28,
  momx 19), no missing nor failed shard. No compute job of the study is left in the queue.
- Reviews of the earlier revisions: see `process/reviews/` (code, mathematics, prior art and its check, radial argument,
  jury read; `final_*.md`, `final2_*.md`, `final3_revision_check.md`, `final4_three_metrics_check.md`): in all 96
  findings over five rounds of independent reviewers with adversarial verifiers, none refuted, no wrong number; all
  applied except two that no result file supports or that do not fit in two pages (recorded in the sheets).
- Reviews of the evening: each of the six scripts was written by one agent and tested, corrected and judged by another
  ("ready after my fixes", six times; sheets `process/reviews/extra/{inst,bigb,runsx,momx,coolx,logit}.md`). Each run
  was started before its review ended (a process defect, recorded in `DECISIONS.md`, 19:28); the reviews showed that
  nothing had to be computed again. The final review of the fifth revision (six reviewers, one adversarial verifier
  each) is running; its record will be `process/reviews/final5_evening_extension.md`.
- Git: branch `two-batch-correction`, pushed. Delivered version: d41eb86; revisions: 2ca439d, 7342d65, 046cc53,
  eb01767 (fourth), adcc211 (fifth, before its review).
  Not in git: the raw shards and parts (`results/.../shards/`, `extra/*_parts/`), the raw or per-cell files above
  2 MB (`extra/eta_tasks.jsonl`, `extra/cdiag_lines.jsonl`, `extra/inst_cells.json`, `extra/runsx_instances.json`),
  smoke outputs, the machine-specific launchers of `process/` (ignored).

## Evening extension (2026-12-10): compute done, note revised, final review running
Each run is a module `extra/x_NAME.py` for the multi-node pool `extra/x_pool.py` (`--plan`, `--validate`, `--finalize`;
parts in `results/bias_law/two_batch/extra/NAME_parts/`):
`inst` (zeros of the four mean fields on 64 further instances, seeds 100 to 163), `bigb` (the paper's instance with
more replications and batch sizes up to 256), `runsx` (one run of each method on 64 instances at b = 8 and 24 at
b = 32, same minibatch streams), `momx` (momentum, 16384 chains per cell), `coolx` (the cooldown benchmark on 15
further instances; the talk's instance on 100 fresh seeds), `logit` (two-output ridge logistic regression, four
planted instances).

Steps:
1. [done] corrections of the final check of the fourth revision committed and pushed (eb01767);
2. [done] six scripts written, each tested and corrected by a second agent;
3. [done] compute on the cluster, ended at 20:10;
4. [done] `--finalize` of each run with its reviewed script, result files committed;
5. [done] note revised within its two pages (adcc211), compared with the previous revision for lost hypotheses and
   scopes; `analyze.py` ties the new sentences to the data by assertions (`text_checks`);
6. [running] final independent review of the revision; then its confirmed findings applied, records, commit, push;
7. [to do] the raw parts of each verified run packed into one archive (the account is near its file quota).

Nothing of the study may still run on the cluster on the morning of 11 December (`squeue -u <user>` must be empty; the
session's watchdog job is stopped with `touch process/WATCH_STOP`).

## What is not established (see the note, "Limits and open points")
A gain in distance to the minimizer at small batch sizes comparable to the gain in gradient norm (measured: it is not;
median 33 % of Muon's distance at b = 8 over 64 instances); a gain for one run with momentum 0.9 (measured at b = 8: one
run of R2 keeps 63 % of the excess loss of momentum Muon at batch 2b, R1 none); a gain under the geometric cooldown
outside b = 16; a gain at small batch sizes beyond least squares (measured on a logistic regression: none below
b = 32 on every instance; the zeros there are those reached from the minimizer, their uniqueness is not checked);
convergence of the iteration and uniqueness of the zero; the order b^-2 beyond one law in dimension one (on the finite
sum the decay is faster than b^-3/2 for b >= 32 on one instance, with no single power law); lattice noise. Under heavy
tails the correction under-corrects; without replacement the cancelling weight changes and with sqrt(2) the gain is
lost when 2b/n reaches about 0.3 (dimension one, one fixed sample of n = 200 draws); the variance of the averaged
iterate rises (measured standard deviation 1.40 times that of Muon at batch 2b for R2); on a quadratic plain SGD is
unbiased without table and more precise.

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
`\linespread{0.97}`, side margins of 11.5 mm and top and bottom margins of 7 mm: 3 pt are free on page 2, less than
one line, so every added line needs a cut), and `grep -c Overfull /tmp/tb_tex/two_batch_correction.log` must say 0 (as
must `grep -c Underfull`).
`analyze.py` stops when a sentence of the note that it protects (`text_checks`, `logit_summary`) is no longer true of
the data. A complementary run of the evening is aggregated again from its raw parts with
`python3 extra/x_NAME.py --finalize` (`runsx`: `--finalize --workers 4`); the parts are not in git. A task replayed on
another machine agrees to the last bit with a part written by the nodes only under `OPENBLAS_CORETYPE=Prescott`.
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
