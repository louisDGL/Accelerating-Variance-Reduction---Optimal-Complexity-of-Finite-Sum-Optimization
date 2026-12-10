# Status of the two-batch study

Updated 2026-12-10 09:32 CET by the detached session "twobatch2" (Slurm job 96 on gelinotte, ends 10:52).

## Running
- Compute: four Slurm jobs `tbpool`, one per node, 28 workers each at nice 19: 102 (apophyse), 103 (bugatti),
  104 (tibia), 106 (vosges). Left in the queue: the mean field at G = 0 ("direct") for 2x3 (100 shards, all
  claimed at 09:17-09:25), 1x3 (33) and 3x3 (11). `python3 tb_slurm.py status` lists what is done.
  Logs: `results/bias_law/two_batch/logs/slurm/pool_<node>_<job>.log`.
- The VSCode session runs the complementary experiments of the jury read in `extra/` (its own Slurm jobs,
  queued behind the pools); its macros enter the report through `extra/extra_macros.py` if they exist.

## Done (merged, in `results/bias_law/two_batch/`)
- `phaseA_1x1.json` (exact), `phaseA_1x3.json` (9 December), `phaseA_2x3.json` (secant, 96 x 1e6 pairs),
  `phaseA_extra.json` (step noise, radial scan).
- `phaseB_zeros.json` (three instances), `phaseB_runs.json` (clean rerun), `phaseD_momentum.json`,
  `phaseC_cooldown.json` (second round: wider grids, selection and evaluation seeds).
- Reviews: `process/reviews/code_review.md` (applied), `math_review.md`, `prior_art.md`, `jury.md` (used in the note).
- `analyze.py` rewritten: macros, tables, figure. Draft of the note written (`theory/bias_law/notes/two_batch_correction.tex`).

## Next
1. Merge `direct` when its shards are done; finish the paragraph on the mean field; fit the note on two pages; PDF.
2. Final review of the text by agents (numbers against `report_numbers.json`, status of the claims); corrections.
3. Commit, push, notification.

## If this session dies
Resubmit the host job: `sbatch experiments/bias_law/two_batch/process/orchestrator.sbatch <session id> twobatch3`.
The compute jobs do not depend on it. To finish missing shards, resubmit a pool on one of the four nodes:
`sbatch -w <node> -c 28 --mem=40G -o <log> experiments/bias_law/two_batch/process/pool.sbatch`.
Then `python3 tb_slurm.py merge all`, `python3 analyze.py`, and build the note.
