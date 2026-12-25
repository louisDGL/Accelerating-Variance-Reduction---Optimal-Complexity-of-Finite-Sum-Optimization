# adam/recognized: the final test on recognized benchmarks

This folder holds the whole chain of the final test: the problems, their reference values, the runs of our method, of tuned Adam and of the published
methods, the timings, the statistics and the tables of the report. One program, `blocks.py`, drives everything. The design is
`paper/adam/notes/v3_recognized_benchmarks.md` (fixed by Amendment 10 of `paper/adam/process/BENCH_PROTOCOL.md`); each file says in its docstring
which section it follows. The harness `adam/bench/` (problem class, counted primitives, recorder, tuning procedure) is imported and never edited.
Python 3.9, numpy 1.22, scipy 1.9; for the timings scikit-learn 1.6.1 and gcc. Everything runs from the root of the repository.

**Lock.** A problem whose raw data the study has not opened has the status "fresh". Its files cannot be downloaded, loaded or read by any program here
until the method is frozen (`adam/tools/get_data.py`, function `frozen_problem`). All the tests below use opened problems.

## 1. How to run the test

    python3 adam/recognized/problems.py fetch suite:cc18          # 1. after the freeze: download and prepare a suite (one file per problem)
    python3 adam/recognized/blocks.py list                        # 2. the ten blocks of the design: problems, jobs, core-hours
    python3 adam/recognized/blocks.py show 2-main-A               # 3. the jobs of a block: time, memory, state, and the command of each one
    python3 adam/recognized/blocks.py submit 2-main-A             # 4. submits the missing jobs that can start, up to the cap; call it again until `status` says that all is done
    python3 adam/recognized/blocks.py status 2-main-A             # 5. done, waiting, errors
    python3 adam/recognized/blocks.py merge 2-main-A              # 6. when no job of any block is left: one compressed file per method
    python3 adam/recognized/blocks.py tables                      # 7. every table, figure and allowed sentence, from the result files only

- The blocks run in the order of the design (Section 10), and a block is reported only when complete. `cc18rms`, the second scaling of suite A, is fetched
  like a suite.
- `submit` never repeats a request: it stops at the first refusal and submits nothing later. Timings take a whole machine, and a call asks for one of them.
- A job reads the result files first and does nothing for a cell that is already there. A cut job is submitted again with the same command: the finished
  cells stay, and Adam's tuning continues where it stopped.
- An error is a result line with the field `error`; `status BLOCK` prints it. `submit BLOCK --retry "reason"` runs these cells again and records the reason.
- The plan of a block is written at its first use in `adam/results/recognized/plan/` and does not move afterwards.
- **Rehearsal** on opened tasks of suite A, results in `adam/results/recognized_trial`: add `--trial cc18_28,cc18_32,cc18_2074,cc18_14952` to every command.

## 2. Files

| file | content |
|---|---|
| `problems.py` | registry of all the problems; `load(name, lam)` gives a `core.Problem` ready to run; reference values and their certificates |
| `cc18.py`, `cc18_table.csv`, `.md` | suite A: the 72 tasks (64 fresh), download with checksum, columns, groups of the design |
| `parquet.py` | small reader of the second copy that OpenML keeps of each file, used when the first one does not answer |
| `promise.py`, `text.py`, `libsvm.py`, `optsuites.py` | suites B; C and D; E; F and G |
| `sizes.py` | every rule that depends on the sizes only: limits of time, one process per machine, cost ratio, arithmetic of our method |
| `blocks.py` | the plan of the test, its jobs, their submission, the final tables |
| `suite.py` | runs a method on a problem with the tuning procedure of the harness; accuracy of suite G; merging of result files |
| `adam_star.py`, `adam_one.json` | tuned Adam: the configurations, the choice for each gap and each cost; the one configuration for all the tasks, chosen on the development sets |
| `cadam.c`, `cadam.py`; `ct12.c`, `ct12.py` | compiled Adam; compiled version of our method. Both are called by `timing_entry(problem, cfg, seed, targets, budget)` |
| `timing.py` | seconds, alone on one machine, with scikit-learn |
| `stats.py`, `figures.py` | counts, tests, groups, sentences; tables and figures |
| `test_*.py` | tests of each part (`python3 adam/recognized/test_X.py`; `test_promise.py unit`; `test_cadam.py check`); each docstring gives the time |

## 3. Interface of a suite module

    TASKS = {name: {"suite", "status": "fresh" or "opened", "family": raw data (equal for problems made from the same raw data, with the same word in all the suites),
                    "title": name in the source, "b": batch of the source, "lams": {"main": function(n) -> lam, ...}, "expected": {"n", "d", "K"} from public metadata,
                    "abs_target": absolute gap asked by the source or None, "note"}}
    build(name) -> {"X": float64 array or CSR matrix (training rows, preprocessed), "y": labels 0..K-1, "X_test", "y_test" (or None), "info"}

Names: `cc18_<task>`, `cc18rms_<task>` (second scaling), `promise_<name>`, `imdb_counts`, `imdb_binary`, `senteval_<task>`, `lib_<name>`, `bopt_<name>` and
`bopts_<name>` (raw and scaled columns), `dad_<name>`. In `problems.py`: `names(suite, status)`, `meta(name)`, `fetch(name)`, `load(name, lam)`, `heldout(name)`, `make_ref(name, lam)`.

## 4. Result files

Everything is under `adam/results/recognized/`.

- `ref/<name>__<lam>.json`: reference value and certificate.
- `<suite>/*.jsonl` (one file per job) then `<suite>/<method>.jsonl.gz` (after `merge`): one line per (problem, ridge, method, track), with the configuration, the tuning
  runs in short form and ten reporting runs. `point_columns` names the columns of a point: passes, seconds, gap, matrix passes, updates, other reads, value of the
  objective, multiplications of the products with the data, and for our method all its multiplications. Tuned Adam has one line per `choice` (gap, unit of cost). Where one
  run may take an hour, the ten seeds of our method are spread over several lines (field `seeds`).
- `<suite>/adam_star*.tuning.gz`: every tuning run of Adam, and apart the random draws, which give the price of tuning.
- `<suite>/adam_star.spp`: seconds per pass of Adam's batch sizes, one process alone on a machine, measured before the tuning.
- `timing/jobs/`: one line per problem and kind, never mixed with another. `timing/timing.jsonl`: the same for `stats.py`, with the number of the line.
- `tables/`: `report.txt` (all the counts and the sentences), the tables in LaTeX and the figures.

A machine appears as a pseudonym (`adam/tools/hostlabel.py`). The account has a limit on the number of files: merge each block.

## 5. Rules fixed in the code, to be read before the freeze

- **Checkpoints** at 0.05, 0.1, 0.15, 0.2 pass, every quarter of a pass up to 8, every half pass up to 20, then every pass; beyond 100 passes (Adam's longer runs) every 1 %.
- **End of a run.** A value that is not finite; for the published methods also a gap above 10 after two passes; 100 passes (200 for PROMISE); 300 seconds, or 3,600 where
  one pass of our method costs more than 5 seconds by the formula of `sizes.py` (n, d, K only, the same limit for every method; tuning runs keep 300 seconds). In
  `timing.py` the 3,600 seconds become at most 1,500, because all that is compared must fit in one job.
- **Reads** = rows whose gradient is computed / n + matrix passes + every other full read. The limit of 100 is applied in this unit by `stats.py`.
- **Arithmetic** of our method = products with the data, counted by the run, + its own matrix work, computed from the number of updates (`sizes.own_work`).
- **Adam's longer runs** use the seconds that our method needs to 1e-6, or to 1e-3 when it does not reach 1e-6 (`blocks.ours_seconds`).
- **Seconds** are compared inside one timed line. Our method is in every line of a problem, and this is what relates two lines (`stats.one_clock`).
- **Groups.** Cost ratio: `sizes.cost_ratio`, limits 10 and 100. Difficulty: updates of L-BFGS (default rule) to 1e-6, limits 20 and 60.
- `CIFAR_10` and `Devnagari-Script` need more than 2 GB for the matrices of our method: one process per job, one seed per job. If they are not run they are lost.
