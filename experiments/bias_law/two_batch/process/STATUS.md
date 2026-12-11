# Status of the two-batch study

Updated 2026-12-11 19:10 CET by the VSCode session, which owns the note since the handoff of 10 December, 10:05 (end of
this file). Earlier entries were written by the detached session "twobatch2" (its host job has ended).

## State: DELIVERED and merged into `main`; sixth revision (finer cooldown grid) reviewed and read a last time
- Deliverable: `theory/bias_law/notes/two_batch_correction.pdf` (two pages) and `.tex`; numbers in
  `two_batch_correction_numbers.tex` (4462 numbers written by `analyze.py`; provenance of each in
  `results/bias_law/two_batch/report_numbers.json`); figure `figures/bias_law/fig_twobatch_bias.pdf`.
- Headline: the idea removes the first-order bias, not the variance, and does not replace the SAGA table. Zero of the
  corrected mean field against that of Muon at batch 2b (the same number of gradients per step), finite sum of the
  paper's Figure 3:
  - 2 <= b <= 64: 2.9 to 24 % of its gradient norm and 0.29 to 7.2 % of its excess loss; 50 to 60 % of its distance to
    the minimizer for b <= 8; at b = 8: 10.8 +- 0.2 %, 5.83 +- 0.08 % and 55.6 +- 0.3 %; at b = 256 below 0.90 % of the
    gradient norm. No single power law (exponent 1.31 between b = 8 and 16, 2.14 +- 0.07 over 32 <= b <= 96).
  - 64 other instances of the same law: medians 11, 2.9 and 33 % at b = 8, below 100 % by more than two s.e. on each
    instance at each b <= 64. The worst of the 64 does not improve with b in gradient norm and loss (largest values at
    b = 8: 23, 13 and 64 %; at b = 64: 25, 19 and 56 %). The paper's instance is among the four largest of 65 in
    distance at b = 8.
  - One averaged run of R2 after 240000 steps: 6.4 % of Muon's excess loss and 0.56 of its distance at b = 8, 3.2 % and
    0.25 at b = 32 (medians over 64 and 24 other instances: 3.3 and 3.3 %, 0.36 and 0.32, ahead on each). Momentum 0.9
    (b = 8, 120000 steps): bias in distance 15.1 +- 0.6 % of momentum Muon's, but one run keeps 62.6 +- 0.6 % of its
    excess loss.
  - Geometric cooldown on the 8 x 40 benchmark, 16 instances, grid four times finer around each selected cell: R2 ends at
    a median 1.07, 0.51, 1.02 times the squared error of Muon at batch 2b for b = 8, 16, 32 (ahead on 6, 16, 5; R1: 1.12,
    0.78, 1.59; 4, 15, 0). Consistent gain (R1 and R2) at b = 16 only; consistent loss of R1 at b = 32. On the coarse
    grid of Table 2 the R2 medians were 1.35, 0.63, 1.01, with a consistent loss at b = 8. Wider q windows (b = 8, 16;
    post hoc) give the same verdicts, the medians moving by at most 2 %.
  - Beyond least squares (ridge logistic regression, four instances, zeros of the mean fields): at b = 32 and 64 at most
    8.0, 0.87 and 7.6 % of the three metrics; 10 to 84, 1.6 to 108 and 12 to 142 % at b = 8; at b = 2 at least 2.1 times
    farther than Muon's zero (three instances; no zero found on the fourth).
- Compute: finished, no job of the study in the queue (checked on 11 December, 08:23). Main phases: 805 shards, about 95
  core-hours. Complementary runs: about 11 core-hours (morning of the 10th), 721 (evening of the 10th: inst 409, bigb
  119, runsx 88, logit 58, coolx 28, momx 19), 41 (morning of the 11th: coolr 19, coolrx 22). No missing nor failed shard
  in the complementary runs.
- Reviews (`process/reviews/`): up to the fourth revision, 96 findings over five rounds of independent reviewers with
  adversarial verifiers, none refuted, no wrong number. Fifth revision (`final5_evening_extension.md`): six dimensions, 51
  findings, none refuted, no wrong printed number. Integration of the finer grid (same file): 15 findings, none refuted,
  no wrong number; all applied except the ratios of the talk's instance on the finer grid (no room; recorded there). The
  scripts of the evening runs have their sheets in `reviews/extra/`; those runs were started before the end of their
  review (a process defect, `DECISIONS.md`, 19:28), and the reviews showed that nothing had to be computed again. `coolr`
  was reviewed before its launch. Last read of the delivered note (`final6_last_read.md`): the cold read of the two pages
  found nothing of substance; one ambiguous sentence in the text changed after the previous review (applied); the quoted
  Edgeworth theorem (Bhattacharya and Rao, Thm 20.1) was read as restated in two arXiv papers, not in the book: its use is
  covered, and the status label of the note says so.
- `main` holds the delivered note: at the user's request the branch was merged into `main` on 11 December (a merge
  commit on top of the `Paper_cleaning` merge of a co-author; no conflict, since `main` had gained only `paper/` and four
  files of `muon/`; the merged tree rebuilds the note and `analyze.py` writes byte-identical numbers). Before, `main`
  held the study only up to 5209640 (10 December, evening), the fourth revision of the note, whose "50 to 60 % of the
  distance below b = 16" was computed on b = 2, 4, 8 and is superseded: b = 12, run since, keeps 45.5 %.
- Git: branch `two-batch-correction`, pushed. First delivery d41eb86; revisions 2ca439d, 7342d65, 046cc53, eb01767
  (fourth), adcc211 (fifth), 7036c66 and f98377d (fifth, after its review), adfb25a (`coolr`, and `coolrx` specified before
  its run), 5ca8a93 (sixth), 314b2e9 (sixth, after its review), 1e94f31 (last read), 2d1e0f2 (intermediate files archived).
  Not in git: the raw shards and parts (`results/.../shards/`, `extra/*_parts/`), the raw or per-cell files above 2 MB
  (`extra/eta_tasks.jsonl`, `extra/cdiag_lines.jsonl`, `extra/inst_cells.json`, `extra/runsx_instances.json`), smoke
  outputs, the machine-specific launchers of `process/` (ignored).

## Complementary runs (10 December evening, 11 December morning): done
Each run is a module `extra/x_NAME.py` for the multi-node pool `extra/x_pool.py` (`--plan`, `--validate`, `--finalize`;
parts in `results/bias_law/two_batch/extra/NAME_parts/`):
`inst` (zeros of the four mean fields on 64 further instances, seeds 100 to 163), `bigb` (the paper's instance with more
replications and batch sizes up to 256), `runsx` (one run of each method on 64 instances at b = 8 and 24 at b = 32, same
minibatch streams), `momx` (momentum, 16384 chains per cell), `coolx` (the cooldown benchmark on 15 further instances;
the talk's instance on 100 fresh seeds), `logit` (two-output ridge logistic regression, four planted instances), `coolr`
(the cooldown comparison of Muon at batch 2b, R1 and R2 on 16 instances at b = 8, 16, 32, on a grid four times finer
around each coarse selection), `coolrx` (post hoc: the q windows widened up to q = 1, b = 8 and 16).
Scripts written and reviewed, runs finalized, result files committed, note revised within its two pages and compared with
the previous revision for lost hypotheses and scopes; `analyze.py` ties the new sentences to the data by assertions
(`text_checks`).
The raw parts, the smoke outputs and the shards of the main phases are packed (checked file by file) and the originals
removed, to stay under the file quota of the account; see "To rebuild" before a new merge or `--finalize`.

## What is not established (see the note, "Limits and open points")
A gain in distance to the minimizer at small batch sizes comparable to the gain in gradient norm (measured: it is not;
median 33 % of Muon's distance at b = 8 over 64 instances); a gain for one run with momentum 0.9 (measured at b = 8: one
run of R2 keeps 63 % of the excess loss of momentum Muon at batch 2b, R1 none); a gain under the geometric cooldown
outside b = 16 (on the finer grid R2 shows neither a consistent gain nor a consistent loss at b = 8 and 32; the finer
grid covers windows around the coarse selections only; least squares only); a gain at small batch sizes beyond least
squares (measured on a logistic regression: none below b = 32 on every instance; the zeros there are those reached from
the minimizer, their uniqueness is not checked); convergence of the iteration and uniqueness of the zero; the order b^-2
beyond one law in dimension one (on the finite sum the decay is faster than b^-3/2 for b >= 32 on one instance, with no
single power law); lattice noise. Under heavy tails the correction under-corrects; without replacement the cancelling
weight changes and with sqrt(2) the gain is lost when 2b/n reaches about 0.3 (dimension one, one fixed sample of n = 200
draws); the variance of the averaged iterate rises (measured standard deviation 1.40 times that of Muon at batch 2b for R2
at b = 8); on these quadratics plain SGD with a suitable step is unbiased without table and ahead of R2 (Table 1; Table 2
for b <= 16).

## To rebuild (exact commands)
Macros, tables and figure (about 10 s; reads `results/bias_law/two_batch/*.json` and `extra/*.json`, the
`extra/*_macros.json` files included, writes `theory/bias_law/notes/two_batch_correction_numbers.tex`,
`results/bias_law/two_batch/report_numbers.json`, `figures/bias_law/fig_twobatch_bias.{pdf,png}`; the bytes of the figure
PDF change at every run with identical pixels):

    cd experiments/bias_law/two_batch && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 analyze.py

Only if a result file must be merged again from the shards: first `tar -xzf shards.tar.gz` in
`results/bias_law/two_batch/`, then `python3 tb_slurm.py merge all` (in `experiments/bias_law/two_batch/`) before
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
`\linespread{0.97}`, side margins of 11.5 mm and top and bottom margins of 7 mm: every added line needs a cut), and
`grep -c Overfull /tmp/tb_tex/two_batch_correction.log` must say 0 (as must `grep -c Underfull`).
`analyze.py` stops when a sentence of the note that it protects (`text_checks`, `logit_summary`) is no longer true of
the data. A complementary run is aggregated again from its raw parts with `python3 extra/x_NAME.py --finalize`
(`runsx`: `--finalize --workers 4`; `coolr` before `coolrx`, which reads its file), after
`tar -xzf NAME_parts.tar.gz` in `results/bias_law/two_batch/extra/`; parts and archives are not in git. A task
replayed on another machine agrees to the last bit with a part written by the nodes only under
`OPENBLAS_CORETYPE=Prescott`.
Text numbers are macros `\tb...`; a number typed by hand in the `.tex` is a constant of the theory (0.2265, 0.453,
-1/1080) or a setting (grids, radii).

HANDOFF: note and analysis files released to the VSCode session at 10:05 on 10 December (delivered version: commit
d41eb86, pushed). The detached session "twobatch2" does not edit them any more. The second independent audit of the final
text was run by the VSCode session (`process/reviews/final2_*.md`); the confirmed corrections are applied, the note
rebuilt (2 pages, no overfull box), committed and pushed (`process/reviews/final2_verdicts.md`).

## If shards must be recomputed
All compute is finished and no session needs to be kept alive. To recompute missing shards, resubmit a pool on one of the
four nodes (the launchers are machine-specific and not in git):
`sbatch -w <node> -c 28 --mem=40G -o <log> experiments/bias_law/two_batch/process/pool.sbatch`.
Then `python3 tb_slurm.py merge all`, `python3 analyze.py`, and build the note.
