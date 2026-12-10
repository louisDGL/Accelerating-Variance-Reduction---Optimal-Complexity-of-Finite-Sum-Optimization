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
- Git: branch `two-batch-correction`, pushed (final commit of 10:04). Not in git: the raw shards (`results/.../shards/`, ignored),
  two raw files of the complementary runs above 2 MB (`extra/eta_tasks.jsonl`, `extra/cdiag_lines.jsonl`), `process/pool.sbatch`.

## What is not established (see the note, "Limits and open points")
Convergence of the iteration; the order b^-2 beyond dimension one; the bias beyond the least-squares instances tried;
non-quadratic objectives; lattice noise. Under heavy tails the correction under-corrects; without replacement the
cancelling weight changes; on a quadratic plain SGD is unbiased without table and more precise.

## To rebuild
`cd experiments/bias_law/two_batch && python3 tb_slurm.py merge all && python3 analyze.py`, then
`cd theory/bias_law/notes && pdflatex two_batch_correction` (twice).

## If this session dies
Resubmit the host job: `sbatch experiments/bias_law/two_batch/process/orchestrator.sbatch <session id> twobatch3`.
The compute jobs do not depend on it. To finish missing shards, resubmit a pool on one of the four nodes:
`sbatch -w <node> -c 28 --mem=40G -o <log> experiments/bias_law/two_batch/process/pool.sbatch`.
Then `python3 tb_slurm.py merge all`, `python3 analyze.py`, and build the note.
