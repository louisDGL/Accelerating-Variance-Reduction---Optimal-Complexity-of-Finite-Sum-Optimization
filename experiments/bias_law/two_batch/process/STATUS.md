# Status of the two-batch study

Updated 2026-12-10 11:50 CET by the VSCode session, which owns the note since the handoff of 10:05 (below). Earlier
entries were written by the detached session "twobatch2" (its host job 96 has ended; nothing of the study is running).

## State: DELIVERED, revised twice after independent audits
- Deliverable: `theory/bias_law/notes/two_batch_correction.pdf` (two pages) and `.tex`; numbers in
  `two_batch_correction_numbers.tex` (1100 macros written by `analyze.py`; provenance of each in
  `results/bias_law/two_batch/report_numbers.json`); figure `figures/bias_law/fig_twobatch_bias.pdf`.
- Main change of the last revision (`process/reviews/final3_revision_check.md`): the bias is now reported in two
  metrics. In gradient norm the corrected zero keeps 11 % of that of Muon at batch 2b at b = 8 (6 % at b = 32); in
  distance to the minimizer it keeps 56 % at b = 8, 20 % at b = 32, 10 % at b = 64, because the residual lies along the
  flattest direction of the problem. The verdict line of the note says so.
- Compute: finished. Ten phases, 805 shards, none failed (`python3 tb_slurm.py status`); about 95 core-hours on
  apophyse, bugatti, tibia, vosges. Six complementary runs by the VSCode session (`extra/`, sheets in
  `process/reviews/extra/`, synthesis `process/reviews/extra_runs.md`). No job of the study is left in the queue except
  the host job 96 (ends by itself at 10:52 at the latest); its successor 112 was cancelled at delivery.
- Reviews: code, mathematics, prior art and its independent check, radial argument, jury read; final review of the text
  in two parts (`final_numbers.md`: no wrong number; `final_claims.md`: six overstated claims, all corrected), then a
  second pass of the same reviewers on the final text (appended to the same files). Then a second, independent audit
  of the delivered text by four fresh reviewers, each finding handed to an adversarial verifier (`final2_*.md`; record
  of the verdicts and of what was changed: `final2_verdicts.md`): 32 findings, none refuted, no wrong number; all are
  wording, scope or missing qualifiers, and all are applied in the current note except one that no result file supports.
  Then a check of that revision (two reviewers, two verifiers; `final3_revision_check.md`): 11 findings, none refuted,
  no wrong number, one of substance (the bias in distance), all applied.
- Git: branch `two-batch-correction`, pushed (delivered version: commit d41eb86, 10:04; first revision: 2ca439d,
  "note revised after the second independent audit"; second revision: the commit "bias in distance to the minimizer").
  Not in git: the raw shards (`results/.../shards/`, ignored),
  two raw files of the complementary runs above 2 MB (`extra/eta_tasks.jsonl`, `extra/cdiag_lines.jsonl`), `process/pool.sbatch`.

## What is not established (see the note, "Limits and open points")
A gain in distance to the minimizer at small batch sizes comparable to the gain in gradient norm (measured: it is not);
convergence of the iteration; the order b^-2 beyond one law in dimension one; the bias beyond the least-squares
instances tried (so: non-quadratic objectives); lattice noise. Under heavy tails the correction under-corrects; without
replacement the cancelling weight changes and with sqrt(2) the gain is lost when 2b/n reaches about 0.3 (dimension one);
the variance of the averaged iterate rises (measured standard deviation 1.40 times that of Muon at batch 2b for R2);
on a quadratic plain SGD is unbiased without table and more precise.

## To rebuild (exact commands)
Macros, tables and figure (about 15 s; reads `results/bias_law/two_batch/*.json` and `extra/*.json`, writes
`theory/bias_law/notes/two_batch_correction_numbers.tex`, `results/bias_law/two_batch/report_numbers.json`,
`figures/bias_law/fig_twobatch_bias.{pdf,png}`):

    cd experiments/bias_law/two_batch && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 analyze.py

Only if a result file must be merged again from the shards: `python3 tb_slurm.py merge all` (same folder) before
(about one minute on one core; `merge bzeros`, `merge bruns` and `merge mom` write the distance statistics).
PDF (run twice for the references; the auxiliary files go to a temporary folder, the PDF is copied next to the
`.tex`; `cp` is aliased to `cp -i` on this machine, hence `command cp -f`):

    cd theory/bias_law/notes && mkdir -p /tmp/tb_tex \
      && pdflatex -interaction=nonstopmode -output-directory /tmp/tb_tex two_batch_correction.tex \
      && pdflatex -interaction=nonstopmode -output-directory /tmp/tb_tex two_batch_correction.tex \
      && command cp -f /tmp/tb_tex/two_batch_correction.pdf ./two_batch_correction.pdf

Check after a build: `pdfinfo two_batch_correction.pdf | grep Pages` must say 2 (the note is full, with
`\linespread{0.97}` and top and bottom margins of 8 and 8.5 mm since the last revision: every added line needs a
cut), and
`grep -c Overfull /tmp/tb_tex/two_batch_correction.log` must say 0.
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
