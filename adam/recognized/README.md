# adam/recognized: the final test on recognized benchmarks

**Changed on 25 December at 11:45: the design is now DRAFT 2** (`paper/adam/notes/v3_recognized_benchmarks.md`, rewritten after two hostile readings; read it
again if you started on draft 1). What changes for the code: 64 tasks in suite A (`CIFAR_10` and `Devnagari-Script` are listed, status fresh, and count as losses if not run); batches of
Adam 32, 128, 512, 2048 and 8 when `n < 5000`; an exponential average of the iterates recorded next to the last one; a second stage of tuning (20 best plus neighbours, seeds 2 to
6); runs of up to 3,000 passes for the seconds; recording also at 0.05, 0.1, 0.15, 0.2 pass; reads of the data = gradients + matrix passes + every other full read (one each); arithmetic counted;
seconds decided by compiled code, ties within 10 %; decision rule with four conditions (43 of 64 tasks, 37 of 53 families, Wilcoxon on families, median ratio 0.80); groups by cost ratio and
by difficulty with Holm's correction; suites F and G added (`optsuites.py`); compiled Adam in `cadam.c`, `cadam.py`. If you cannot do your part of this before your deadline, say so in your
return: a second round of code follows.

Design: `paper/adam/notes/v3_recognized_benchmarks.md` (fixed by Amendment 10 of `paper/adam/process/BENCH_PROTOCOL.md`). This folder holds
the code of that test: problems, runs, timings, statistics. The harness `adam/bench/` (problem class, counted primitives, recorder, tuning
procedure) is imported and never edited. Python 3.9, numpy 1.22, scipy; run from the repository root (or from a private copy).

## 1. Files

| file | content |
|---|---|
| `problems.py` | registry of all the problems; `load(name, lam)` gives a `core.Problem` ready to run; reference values |
| `cc18.py`, `promise.py`, `text.py` | the suites: list of problems, download, preprocessing (one module per source) |
| `suite.py` | runs methods on problems with the tuning procedure of the harness, one result file per (suite, method, part) |
| `adam_star.py` | tuned Adam: the grid of configurations, the choice per target and per unit |
| `timing.py` | seconds, alone on one machine |
| `stats.py`, `figures.py` | counts, tests, profiles, tables and figures of the report, made from the result files only |

## 2. Interface of a suite module (`cc18.py`, `promise.py`, `text.py`)

    TASKS = {name: {"suite": "cc18", "status": "fresh" or "opened", "family": raw-data family (string, equal for problems built from the same raw data),
                    "title": name in the source, "b": batch size, "lams": {"main": function(n) -> lam, ...}, "expected": {"n":, "d":, "K":} from public metadata,
                    "abs_target": absolute gap asked by the source or None, "note": ""}}
    build(name) -> {"X": float64 array or scipy CSR matrix (training rows, preprocessed), "y": int64 labels 0..K-1, "X_test":, "y_test": (or None),
                    "info": {...}}          # downloads to a temporary folder, never into the home except the final file

Names: `cc18_<task id>`, `cc18rms_<task id>` (same task, second scaling), `promise_<name>`, `imdb_counts`, `imdb_binary`, `senteval_<task>`. For a problem with
status "fresh", `build` begins with `lock()` of `problems.py`, which raises an error until the method is frozen
(`adam/tools/get_data.py`, function `frozen_problem`). Everything is tested on "opened" problems before that.

## 3. Interface of `problems.py`

    names(suite=None, status=None) -> list            meta(name) -> dict
    fetch(name)      build and store adam/data/recognized/<name>.npz (compressed; float32 when it is exact or when the source is float32; one file per problem)
    load(name, lam="main", need_ref=True) -> core.Problem with .b, .lam, .name, .lam_name, reference value and targets set
    heldout(name) -> (X_test, y_test) or (None, None)
    reference file: adam/results/recognized/ref/<name>__<lam>.json (fields of the harness's files); L-BFGS then Newton (core.reference), and a full Newton
    method when the certificate is not good enough
    command line: python3 adam/recognized/problems.py list | fetch NAMES | ref NAMES [--lam main] | describe NAMES

## 4. Results

`adam/results/recognized/<suite>/<method>[__partK].jsonl`: one line per (problem, lam, method, track) with the selected configuration, the tuning runs in
short form, the reporting runs with their points `[passes, seconds, gap, matrix passes, updates]`, the machine as a pseudonym
(`adam/tools/hostlabel.py`). Few files: the account has a limit on their number. The checkpoint grid of the test is finer than the harness's: every
quarter of a pass up to 8 passes, every half pass up to 20, then every pass.
