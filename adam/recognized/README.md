# adam/recognized: the final test on recognized benchmarks

This folder holds the whole chain of the final test: the problems, their reference values, the runs of the two registered methods, of tuned Adam and of the
published methods, the timings, the statistics and the tables of the report. One program, `blocks.py`, drives everything. The design is
`paper/adam/notes/v3_recognized_benchmarks.md` (fixed by Amendment 10 of `paper/adam/process/BENCH_PROTOCOL.md`); each file says in its docstring
which section it follows. The harness `adam/bench/` (problem class, counted primitives, recorder, tuning procedure) is imported and never edited.
Python 3.9, numpy 1.22, scipy 1.9, gcc; for the timings scikit-learn 1.6.1. Everything runs from the root of the repository.

**Two registered methods**, each with one default rule for every task, each judged alone under its own name:

| printed name | name in the files | what it is |
|---|---|---|
| **Ramp**, which leads | `grit` | the row method, in one of two forms; the sizes of the task choose. Complete rules: `grit_rules.md` |
| RampSAGA | `grit`, engine "ramp" | its first form, one linear model per row: a SAGA with implicit row steps whose step ramps up. "RampSAGA alone", `grit_ramp`: this form on the tasks of the other one |
| RampNewton | `grit`, engine "quad" | its second form, one quadratic model per row, for few unknowns |
| **CT-Adam** | `ct_adam12` | the matrix method: rules in words in `adam/bench/methods/_ct_adam12r.py` |

Both have one compiled code, which gives the reads and the seconds, and a second, slow program written from the rules, which checks the reads on three seeds of each task.
The printed names stand in one line each of `stats.py` (`ROW`, `LINEAR`, `QUADRATIC`, `MATRIX`) and in this table, nowhere else: the rest of this page uses the names in the files.

The function `engine(n, d, K, sparse)` of `grit.py` chooses the form by the sizes alone. `sizes.py`, `suite.py` and `stats.py` ask it, so that nothing is to be changed there when the choice
changes; as long as it answers "ramp" everywhere, the method has one form. On the tasks of "quad" a run that is only described, `grit_ramp` (`suite.VARIANT`), stands next to the method, and the
counts are also printed for the tasks of each form (`tab_rec_engines.tex`).

`laplace` is not ours: Laplace propagation (2003) with one row per factor, a published method close to the second form, run by the code of `grit.py` without tuning. It is run as soon as `ENGINES` of
`grit.py` has it (`sizes.grit_forms`), on the tasks with at most 300 unknowns (its arithmetic is D^2 per row), and `stats.py` counts it among the published row methods.

**Lock.** A problem whose raw data the study has not opened has the status "fresh". Its files cannot be downloaded, loaded or read by any program here
until the methods are frozen (`adam/tools/get_data.py`, function `frozen_problem`). All the tests below use opened problems or invented results.

## 1. How to run the test

    python3 adam/recognized/freeze.py write --amendment N         # 0. the freeze: refused if a file is missing or if the design page is not the one of the amendment; then commit and push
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
- The plan of a block is written by its first `submit` in `adam/results/recognized/plan/` and does not move afterwards.
- **Rehearsal** on opened tasks of suite A, results in `adam/results/recognized_trial`: add `--trial cc18_28,cc18_32,cc18_2074,cc18_14952` to every command.

## 2. Files

| file | content |
|---|---|
| `problems.py` | registry of all the problems; `load(name, lam)` gives a `core.Problem` ready to run; reference values and their certificates |
| `cc18.py`, `cc18_table.csv`, `.md` | suite A: the 72 tasks (64 fresh), download with checksum, columns, groups of the design |
| `parquet.py` | small reader of the second copy that OpenML keeps of each file, used when the first one does not answer |
| `promise.py`, `text.py`, `libsvm.py`, `optsuites.py` | suites B; C and D; E; F and G |
| `sizes.py` | every rule that depends on the sizes only: rows per unknown, limit of time, tasks that need a machine alone; estimates of time and memory for the plan |
| `grit.py`, with the C files of its list `SOURCES` (`grit2.c`, `gritk.c`, `grits.c`, ...) | the row method: `run`, `timing_entry`, `work`, `memory`; `fit(X, y)` for a user. `grit_rules.md`: its rules; `grit_ref.py`: the slow program |
| `ct_adam12c.py`, with `ct12.py`, `ct12.c`, `ct12_loops.c` | the matrix method, with the same functions. The slow program: `adam/bench/methods/ct_adam12r.py`. Not run here: `ct_adam12.py` of that folder, the first version in numpy |
| `adam_star.py`, `adam_one.json` | tuned Adam: the configurations, the choice for each task, gap and cost (`adam_star`), the same in the metric of `grit` (`adam_metric`); the default step (`adam_default`); one configuration for all the tasks, chosen on the development sets (`adam_one`) |
| `cadam.py`, `cadam.c` | compiled Adam |
| `rows.py`, `rows.c`; `rivals.py` | the published methods that visit one row or eight rows at a time (Point-SAGA, dual coordinate ascent, SAGA, SPDHG, ...), compiled; their tuning for each task, gap and cost |
| `solvers.py`, `solvers.c` | standard solvers compiled with the same care: Newton, L-BFGS, trust-region Newton |
| `suite.py` | runs a method on a problem with the tuning procedure of the harness; the registered methods and their slow programs (`REGISTERED`, `REFERENCE`, `METHOD_FILES`); accuracy of suite G; merging of result files |
| `timing.py` | seconds: all the methods of a task in one process, alone on one machine, with scikit-learn |
| `blocks.py` | the plan of the test, its jobs, their submission, the final tables |
| `stats.py`, `figures.py` | counts, tests, groups, sentences; tables and figures (Section 6) |
| `freeze.py` | the freeze: the files that decide the test with their SHA-256 (`list`, `write`, `check`). A change of one of the locked files closes the lock on the fresh data again |
| `test_*.py` | tests of each part (`python3 adam/recognized/test_X.py`; `test_promise.py unit`; `test_cadam.py check`; `test_ct12.py all`); each docstring gives the time |

`psa_*` and `test_psa*` (earlier programs of the row method) and `ct12_torch.py` (the matrix method for a graphics card) are kept as records: the test does not use them.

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
  objective, multiplications of the products with the data, and for the registered methods all their multiplications (`arithmetic`). `f0`, `fref`, `cert`: objective at the start,
  reference value and its certificate, with which the gaps were made. `held`: loss and error rate on the held-out rows at the checkpoints. The slow programs have three seeds, and where one run may take an hour the ten seeds are spread over several lines (field `seeds`).
- Tuned Adam (`adam_star*`) and the published row methods (`rivals*`) have one line per `choice` (gap, unit of cost), each with its configuration `cfg`; a line serves its gap only. Lines of Adam also
  have `best_of_five`, `edge` (a setting at the edge of what was tried) and `undecided`.
- `<suite>/adam_star*.tuning.gz`: every tuning run of Adam, and apart the random draws, which give the price of tuning. `<suite>/rivals*.tuning.gz`: the same for the row methods.
- `<suite>/adam_star.spp`, `<suite>/pace*`: seconds per pass of Adam's batch sizes and seconds of one run of each registered method, one process alone on a machine, measured before the tuning.
- `timing/jobs/`: one line per problem and kind, never mixed with another. `timing/timing.jsonl`: the same for `stats.py`, with the number of the line. A line without `runs` gives only the
  reason (`error`) why a program has no point there; `stats.py` prints it under "Not run".
- `tables/`: `report.txt` (all the counts and the sentences), the tables in LaTeX and the figures.

A machine appears as a pseudonym (`adam/tools/hostlabel.py`). The account has a limit on the number of files: merge each block.

## 5. Rules fixed in the code, to be read before the freeze

- **Checkpoints** at 0.05, 0.1, 0.15, 0.2 pass, every quarter of a pass up to 8, every half pass up to 20, then every pass; beyond 100 passes (Adam's longer runs) every 1 %.
- **End of a run.** A value that is not finite; for the published methods also a gap above 10 after two passes (never for Adam, the registered methods and `laplace`); 100 passes (200 for PROMISE); 300
  seconds, or 3,600 where one read of `ct_adam12` costs more than 2 seconds by the formula of `sizes.py` (n, d, K only: the largest tasks, listed by the test `sizes` of `test_driver.py`; the same limit for
  every method; tuning runs keep 300 seconds). In `timing.py` the 3,600 seconds become at most 900, because all that is compared must fit in one job.
- **Reads** = rows whose gradient is computed / n + matrix passes + every other look at a row. The limit of 100 is applied in this unit by `stats.py`. A registered method reads the rows itself:
  its compiled code counts its own looks and all its multiplications.
- **Seconds** come from `timing.py` alone and are compared inside one timed line. `grit` is in every line of a problem, and this is what relates two lines (`stats.one_clock`). Compiled code
  meets compiled code or scikit-learn; for `ct_adam12` the count in numpy is printed too, with its slow program against Adam in numpy.
- **Adam's longer runs**: at least five times the seconds that the slower of the two registered methods needs to 1e-6 (to 1e-3 for one that does not reach 1e-6), at most 3,000 passes
  (`blocks.ours_seconds`). A run of Adam that meets a limit before five times the seconds of a method leaves the task undecided for this method: a tie.
- **What decides**: 64 tasks, 53 families, eight tests (two methods, two gaps, two costs) at the level 0.05 / 8. The numbers of wins that this needs, 44 and 37, are computed, not typed. The three
  other settings (ridge 1e-2/n, second scaling, Adam in the metric of `grit`) can only add words to a sentence. The last one is counted on 61 tasks: this arm of Adam is not run on the three
  largest (`UNPLANNED` in `sizes.py`), because of the cost of its search. Tuned Adam itself is run on all of them.
- **Groups**: rows per unknown, n / ((K - 1) d), limits 10 and 100; difficulty, updates of L-BFGS (default rule) to 1e-6, limits 20 and 60. Holm's correction over 24 combinations for each method.
- `CIFAR_10` and `Devnagari-Script` need more than 2 GB for the matrices of `ct_adam12`: one process and one seed per job. If they are not run they are lost for it. `grit` needs little memory there; a
  missing run of it stops the count.
- **Which choices help which side** is listed in the docstring of `stats.py`.

## 6. Reading the results

    python3 adam/recognized/stats.py verdict             # the four tests of each method and the sentences that may be written
    python3 adam/recognized/stats.py report              # everything the design asks for, in one text
    python3 adam/recognized/stats.py table               # one line per task: reads, milliseconds, multiplications, memory, break-even cost of a row
    python3 adam/recognized/stats.py pair A B            # any two methods
    python3 adam/recognized/figures.py --out DIR         # the tables in LaTeX, the macros and the figures

- When a run that a sentence needs is missing, no sentence is printed, and the program says what is missing. `--provisional` allows the sentences while another *setting* is not complete, and
  says so inside each one; a missing run of the test itself is never replaced.
- No sentence either when a method has other seeds than the ten reporting ones on a task (a job that held some seeds was cut), when the lines of a task were made with two reference values, when a
  run goes below the reference value (compute it again with `problems.py ref`, then make the lines of the task again), or when the declared difficulty of a task is unknown (L-BFGS was not run).
- A remark next to the sentence says when the lines of a method come from two versions of its program (hashes of its files, in every line of `suite.py`): after the freeze there is one.
- "Check of the timings" in the report: for each method, on how many seeds the run that was timed and the run that was counted arrive after the same reads. They have the same seed and
  configuration, so this should be all of them.
- "Not run" in the report: the tasks where a method has no runs, or no seconds, although it has some on other tasks, with the reason written in its line. In a best of several such a hole can only
  help our methods; it is also said next to the count against the standard solvers. A missing run of a side of the test itself is refused, also where `ct_adam12` has lost the task without a run.
- After the runs, `python3 adam/recognized/test_stats.py recount DIR` counts the files a second time, by plain loops that share nothing with `stats.py` but the lock: medians of the reads and of the
  seconds, tasks and families won at 1e-3 and 1e-6. It must end with "0 differences". It says how many numbers it leaves to `stats.py` alone (the rules for a side that does not arrive in time).
- The other suites are in `report`, in the tables `tab_rec_<suite>_<ridge>.tex` and, for PROMISE, in `fig_rec_promise_<ridge>.pdf`: problems never opened before and opened ones always apart,
  nothing is decided there.
- `--problems cc18_28,cc18_32,...` puts opened tasks in the place of the suite (a rehearsal), `--results DIR` reads another folder.
- Macros in `numbers_rec.tex`: `\Rec<Method><What><Gap><Cost>`, for example `\RecGritWonThreeReads`; methods `Grit` and `Mat`, gaps `Two`, `Three`, `Six`; `\RecGritVerdict`, `\RecMatVerdict`.
- `test_stats.py` checks the formulas with exact fractions, the conditions one by one, the 81 patterns of verdicts, missing results, and the whole chain on 64 invented tasks.
