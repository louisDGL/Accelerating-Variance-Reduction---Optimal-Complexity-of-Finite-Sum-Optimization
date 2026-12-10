# Status of the two-batch study

Updated 2026-12-10 09:08 CET by the detached session "twobatch2" (Slurm job 96 on gelinotte, ends 10:52).

## Running
- Compute: four Slurm jobs `tbpool`, one per node, 28 workers each at nice 19, started 09:03-09:04:
  97 (apophyse), 99 (bugatti), 100 (tibia), 101 (vosges). They share one queue of 805 shards
  (`python3 tb_slurm.py status` lists what is done). Logs: `results/bias_law/two_batch/logs/slurm/pool_<node>_<job>.log`.
  Expected end: about 10:00. Job 98 (ardennes, node not responding) was cancelled.
- Agents: the VSCode session launched the review of the derivation, the prior-art search and the jury read
  (`process/reviews/math_review.md`, `prior_art.md`, `jury.md`); the code review is launched by this session.

## Done
- 9 December: `phaseA_1x1.json` (exact), `phaseA_1x3.json`.
- 10 December: scripts cut in shards (`tb_slurm.py`), worker pool (`tb_pool.py`), smoke tests of every phase.

## Next
1. `tb_merge.py`: shards -> the result files read by `analyze.py`; extend `analyze.py` to the new files.
2. Report `theory/bias_law/notes/two_batch_correction.tex` (section 4 is a TODO), PDF, final review by agents.
3. Commit and push at each step (branch `two-batch-correction`).

## If this session dies
Resubmit the host job: `sbatch experiments/bias_law/two_batch/process/orchestrator.sbatch <session id> twobatch3`.
The compute jobs do not depend on it. To finish missing shards, resubmit a pool on one of the four nodes:
`sbatch -w <node> -c 28 --mem=40G -o <log> experiments/bias_law/two_batch/process/pool.sbatch`.
