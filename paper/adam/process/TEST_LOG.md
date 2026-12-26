# Log of the final test: interruptions, runs made again, measures made otherwise than planned

The method, the tasks, the programs and the rules were frozen on 26 December 2026 at 12:50 (`adam/bench/frozen_v2.json`, Amendment 10 of `BENCH_PROTOCOL.md`). This page
lists everything that did not follow the planned commands since then, with its reason. None of these events changed a locked file, and none was decided from the comparison
with Adam: each one comes from a time limit of the cluster, where a job lasts at most two hours. Times are those of the machine, on 26 December unless a day is given.

| Time | Block, task | What happened | What was done | Effect on the figures |
|---|---|---|---|---|
| 14:09 | 2, Devnagari-Script (`cc18_167121`), matrix method, ten seeds | The ten jobs reached their time limit (43 minutes): one read takes 2.5 times longer than the estimate of `sizes.py`. Nothing of these runs was kept or seen. | Submitted again at 14:12 with the same command and 100 minutes per job. The limit of 3,600 s per run, which is part of the rules, did not change. | None: first complete runs. |
| from 14:01 | 2 and 3, several tasks | Jobs of Adam (jobs 39, 43, 46 of block 2) and of published methods on the three largest tasks reached their time limit. | Submitted again by the program itself. These units keep every finished run in a file and go on from there. | None: only the runs in progress at the cut were lost, and they were made again with the same seeds. |
| 16:38 | 2, Devnagari-Script, seconds of the registered methods before Adam is tuned (unit `pace`) | Time limit (80 minutes). The matrix method does not arrive at the gap 1e-6 there, so each of its four runs would last its 100 passes, about an hour. | `adam/recognized/pace_by_parts.py`, written that afternoon: same functions, same seeds, but the runs of the matrix method stop at 1e-3, and seed 11, which did not arrive at 1e-3 in block 2, is counted as not arrived without being run. | None on the number kept: the rule of `blocks.to_gap` takes the time to 1e-3 when fewer than six runs in ten arrive at 1e-6, which is known from block 2. This number sets how long Adam may run. |

The secondary blocks 4, 5, 6 and 8 were started before the end of blocks 2 and 3, on machines that these did not use; the order of Section 10 of the design page was a choice
of priority, and their tables are computed only when they are complete.
