# Status of the two-batch study

Updated 2026-12-10 10:04 CET by the detached session "twobatch2" (Slurm job 96 on gelinotte, ends 10:52).

## State: DELIVERED (note finished, reviewed twice, committed and pushed)
- Deliverable: `theory/bias_law/notes/two_batch_correction.pdf` (two pages) and `.tex`; numbers in
  `two_batch_correction_numbers.tex` (1014 macros written by `analyze.py`; provenance of each in
  `results/bias_law/two_batch/report_numbers.json`); figure `figures/bias_law/fig_twobatch_bias.pdf`.
- Compute: finished. Ten phases, 805 shards, none failed (`python3 tb_slurm.py status`); about 95 core-hours on
  apophyse, bugatti, tibia, vosges. Six complementary runs by the VSCode session (`extra/`, sheets in
  `process/reviews/extra/`, synthesis `process/reviews/extra_runs.md`). No job of the study is left in the queue except
  the host job 96 (ends by itself at 10:52 at the latest); its successor 112 was cancelled at delivery.
- Reviews: code, mathematics, prior art and its independent check, radial argument, jury read; final review of the text
  in two parts (`final_numbers.md`: no wrong number; `final_claims.md`: six overstated claims, all corrected), then a
  second pass of the same reviewers on the final text (appended to the same files).
- Git: branch `two-batch-correction`, pushed (delivered version: commit d41eb86, 10:04). Not in git: the raw shards (`results/.../shards/`, ignored),
  two raw files of the complementary runs above 2 MB (`extra/eta_tasks.jsonl`, `extra/cdiag_lines.jsonl`), `process/pool.sbatch`.

## What is not established (see the note, "Limits and open points")
Convergence of the iteration; the order b^-2 beyond dimension one; the bias beyond the least-squares instances tried;
non-quadratic objectives; lattice noise. Under heavy tails the correction under-corrects; without replacement the
cancelling weight changes; on a quadratic plain SGD is unbiased without table and more precise.

## To rebuild (exact commands)
Macros, tables and figure (about 15 s; reads `results/bias_law/two_batch/*.json` and `extra/*.json`, writes
`theory/bias_law/notes/two_batch_correction_numbers.tex`, `results/bias_law/two_batch/report_numbers.json`,
`figures/bias_law/fig_twobatch_bias.{pdf,png}`):

    cd experiments/bias_law/two_batch && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 analyze.py

Only if a result file must be merged again from the shards: `python3 tb_slurm.py merge all` (same folder) before.
PDF (run twice for the references; the auxiliary files go to a temporary folder, the PDF is copied next to the
`.tex`; `cp` is aliased to `cp -i` on this machine, hence `command cp -f`):

    cd theory/bias_law/notes && mkdir -p /tmp/tb_tex \
      && pdflatex -interaction=nonstopmode -output-directory /tmp/tb_tex two_batch_correction.tex \
      && pdflatex -interaction=nonstopmode -output-directory /tmp/tb_tex two_batch_correction.tex \
      && command cp -f /tmp/tb_tex/two_batch_correction.pdf ./two_batch_correction.pdf

Check after a build: `pdfinfo two_batch_correction.pdf | grep Pages` must say 2 (the note is full: every added line
needs a cut), and `grep -c Overfull /tmp/tb_tex/two_batch_correction.log` must say 0.
Text numbers are macros `\tb...`; a number typed by hand in the `.tex` is a constant of the theory (0.2265, 0.453,
-1/1080) or a setting (grids, radii).

HANDOFF: note and analysis files released to the VSCode session at 10:05 (delivered version: commit d41eb86, pushed).
The detached session "twobatch2" does not edit them any more. A second independent audit of the final text is run by
the VSCode session (`process/reviews/final2_*.md`); it applies the confirmed corrections, rebuilds, commits and pushes.

## If this session dies
Resubmit the host job: `sbatch experiments/bias_law/two_batch/process/orchestrator.sbatch <session id> twobatch3`.
The compute jobs do not depend on it. To finish missing shards, resubmit a pool on one of the four nodes:
`sbatch -w <node> -c 28 --mem=40G -o <log> experiments/bias_law/two_batch/process/pool.sbatch`.
Then `python3 tb_slurm.py merge all`, `python3 analyze.py`, and build the note.
