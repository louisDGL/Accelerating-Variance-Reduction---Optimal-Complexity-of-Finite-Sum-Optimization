# Independent check of the driver and of the bundling tool (`adam/bench/drive.py`, `adam/bench/bundle.py`)

Reviewer: independent agent (key "driver"), 22 Dec 2026 23:30 to 23 Dec 2026 00:20 CET, while the Stage A jobs were
running. Nobody had read these two files before. I did not write any of them.

Versions read and tested (SHA-256, first 16 hex; the full values are in the scratch outputs):

| file | SHA-256 | modified |
|---|---|---|
| `adam/bench/drive.py` | `a40d65f8260964c0` (also its predecessor `e29d4bb34fb62f58`, 23:04; the 23:38 change only touches node selection in `submit`) | 22 Dec 23:38 |
| `adam/bench/bundle.py` | `8d4553f4bedc1986` | 23:01 |
| `adam/tools/cluster.py` (read as far as `drive.py` calls it) | `6735a3d0f6169183` | 23:38 |
| `adam/tools/hostlabel.py` (read as far as `bundle.py` calls it) | `0030274e13e5c856` | 21:15 |
| `adam/bench/run.py`, `adam/bench/core.py` (read where the two tools depend on them) | `3add3142f95ff980`, `37b9636f77b3b96a` | 23:33, 22:33 |
| `adam/bench/drive.py`, later version, checked in the Addendum | `51508a99db5993b2` | 23 Dec 00:04 |
| `adam/tools/cluster.py`, later version (placement of jobs; the calls of `drive.py` re-read) | `435875d8d2b27581` | 23 Dec 00:07 |

Line numbers in sections D1 to D15 refer to the version `a40d65f8` of `drive.py` and to the version `6735a3d0` of
`cluster.py`, unless stated; the Addendum gives those of the later versions.

Rules kept: nothing under `adam/` was edited or written; no git command that changes anything (only `git log`,
`git show`, `git diff` on branch `adam-generalization`); no cluster job (no `sbatch`, `srun`, `cluster.py submit`).
Tests ran on copies under `/tmp/adam-study/own-review-driver/` (mode 700): `repo/` (copy of `adam/` without results,
for `drive.py`) and `bund/repo/` (copy of the tools plus a snapshot of `adam/results/bench` and
`adam/results/bench_bundles`, for `bundle.py`). Dry runs of `submit` used a stub `cluster.py` that contains no
`sbatch` and fake Slurm commands first on `PATH` (none was called). One process at a time, one core (`taskset -c 0`),
one BLAS thread, development data only (scikit-learn digits). Computing: three digits tunes (54 s, 45 s, 12 s) and a
few packs (about 50 s each, mostly waiting for the scheduler query): well under 10 minutes. On the real tree I ran only
read-only commands: `PYTHONDONTWRITEBYTECODE=1 python3 adam/bench/drive.py stale --stage A` and `... plan --stage A
--roles published` at 23:55, `... plan --stage A` at 00:13 (bytecode disabled so that not even `__pycache__` was
written under `adam/bench/`), and reads of result files, stamps, claims and job logs.

## Verdict

The two tools do most of what their docstrings say: per-cell stamps are written atomically and only after a tune
that exited 0 with unchanged hashed code; `submit` sends one bounded batch, never loops, and no job it creates can
submit jobs; bundles are deterministic and round-trip every result file to equal JSON. But **the rule that decides
which stored cells count is weaker than the README says**, in five ways that can let a wrong cell count and never be
rerun: (D1) a result without a stamp counts as done, so precisely the cells the driver refused to stamp (code changed
during the run) are kept, which happened live at 23:33-23:36 on three MNIST cells; (D2) a method file that loads
another method file (twelve of them, among them the new `lkatyusha_sr1`) is not re-checked when that file changes;
(D4) a stamp is not tied to the result it vouches for; (D5) the content of the result is not checked (an ablation or a
`--no-stall` diagnostic counts); (D6) `drive.py` ignores `ADAM_BENCH_OUT` while `run.py` honours it. `headline.py`
reads no stamp at all, so whatever `done()` keeps enters the headline.

**No held-out cell is wrong today as far as I could check**: every stamped Stage A cell has the method (and engine)
hash of the present file; for the 288 stamped cells no imported sibling file is newer than the start of the run; all
295 stored cells agree with their reference files (`fref`, `cert`); the only code drift is `run.py`, changed at 23:33
by two lines that apply `--override` to the default track (development gate only; `git diff f7d7459 2fb38c6 --
adam/bench/run.py`). The five holes are latent, and cheap to close before the freeze.

**Update, 23 Dec 00:20.** After reading a draft of this record the orchestrator replaced `drive.py` at 00:04:57
(`51508a99`). Checked on a fresh scratch copy (Addendum): D1 and D2 are fixed (a cell without a readable stamp is no
longer done; the method files a method loads are hashed under `dep:` keys), D3 is narrowed (the `run.py` of before
23:33 is declared equivalent, and that is right: two added lines; the MNIST `lsvrg_sr` cell rerun at 00:12:57 equals
the unstamped one of 23:36 in every number except seconds). The 139 stamps completed by the new `backfill` command
pass an independent recomputation. D4, D5 and D6 remain open, and so do the notes.

## Findings

| id | kind | one line |
|---|---|---|
| D1 | error | a result without a (readable) stamp counts as done: the cells the driver refused to stamp are never rerun (live: 3 MNIST cells); fixed in `51508a99` |
| D2 | error | files a method loads from `methods/` other than `_*.py` are not hashed (12 methods); their edits are invisible to `done` and `stale`; fixed in `51508a99` |
| D4 | error | the stamp is not tied to the result: a result rewritten after its stamp inherits it |
| D5 | error | `done()` reads only the number of reporting seeds: an ablation, a `--no-stall` run, or another cell's content counts |
| D6 | error | `drive.py` ignores `ADAM_BENCH_OUT`: results go to the redirect, stamps to the real tree; jobs inherit the variable |
| D3 | doc | `core.py`/`run.py` hashes are recorded and not compared; stated only in a docstring; `stale` lists 270 of 294 cells for a 2-line gate change (this last point fixed in `51508a99`) |
| B3 | note | a dataset that fails the privacy check keeps its old bundle in place while `pack` exits 0 |
| B5 | note | the machine-name word check silently disappears when `sinfo` is not on `PATH` |
| B6 | note | `unpack` breaks result/stamp pairs; `--force` overwrites newer files without warning |
| D7 | note | a result whose method file was removed or renamed is invisible to `stale`, but `headline.py` counts it |
| D8 | note | `stale` counts five-seed and truncated results as "produced by the present code" |
| D10 | note | claims ignore the track; a failing `squeue` empties the claim set (duplicate jobs) |
| D11 | note | `submit` without `--roles` runs candidates and arms on held-out data: no guard for A1.12 |
| D12 | note | `work`: failure, timeout and kill paths; `run.py` writes result, timing and reference files non-atomically |
| D13 | note | `freeze` omits the data loader, the data, the reference values, `sklearn_ref.py`, `bundle.py`/`hostlabel.py`, the per-method dependency closure, and the boxes and constants |
| D14 | note | reference values and data are in no stamp: a recomputed `F_ref` leaves every cell "done" and "current" |
| D15 | note | the hashed versions are recoverable only through commits of `adam-generalization` (`lkatyusha_sr1.py` not committed when first checked; committed in `6f3078d` at 00:09) |
| D16 | note | `backfill` (version `51508a99`) trusts modification times |
| B1 | note | round trip JSON-equal, not byte-identical; dates lost, which makes `headline.py`'s timing-date warning fire on every dataset |
| B4 | note | the scrub never changes a number, but rewrites any string field named host/node/machine and corrupts a value with an escaped quote |
| B7 | note | `pack` crashes on a truncated result file (loud, not silent) |
| D9 | doc | three docstring statements of `drive.py` are wrong |
| X1 | note (outside the two files) | the gate cell `gate/dm40/.../mnist/wcs_polar_strat.json` was run across the 23:33 change: its default track lacks the override |

### D1 (error). A result without a stamp counts as done

Code: `done()` returns True when the stamp is absent (`drive.py:130-132`, comment "cells written before the stamps
existed: checked by hand (see `stale`)"); `read_stamp` also returns None for an unreadable stamp (`drive.py:100-104`).
`cmd_work` deliberately writes no stamp when a hashed file changed during the run (`drive.py:210-214`) and prints
"(it will be listed by `stale`)". So the cells that the driver itself judged suspicious are exactly the ones that
`plan`, `submit` and `work` will never rerun. The same holds for a job killed (time limit, administrator) between the
final write of `run.py` and the stamp.

Live instance (real tree, read-only):
- `adam/results/logs/bench-A-mnist-main-2.log`, `-3.log`, `-4.log`: "work mnist main lsvrg_sr: a code file changed
  during the run, the cell is NOT stamped", and the same for `saga` and `sketchysaga_nys` (results written 23:35:05
  to 23:36:19; `run.py` was edited at 23:33:00 while they ran).
- `PYTHONDONTWRITEBYTECODE=1 python3 adam/bench/drive.py plan --stage A --roles published` (23:55) printed
  `mnist main ref ok missing 2: sketchysaga_ssn,svrg_bb`: the three unstamped cells count as done.
- `drive.py stale --stage A` printed them as "differs: no stamp" among 276 lines (D3).
- Three older unstamped MNIST cells count as done too and are in no claim: `nus_saga.json` written 22:14:08 while
  `nus_saga.py` was modified at 22:19:24 (the code, not only the docstring, differs between the version committed at
  22:15, `dfdc8e4`, and the present one: 17 changed code lines, in the adaptive variant and the memory count, so the
  fixed variant run here may be unaffected: not rerun by me); `lkatyusha_cov.json` 22:42:02 against the file at
  22:42:59; `table_adam_white.json` 22:22:44 against the file at 22:19:01 (a tune of several minutes, possibly
  started before the edit). The first two also predate the `core.py` edit of 22:33 and the `run.py` edit of 22:47
  (no `final_gap_full` in their runs). They are MNIST control cells, printed in the tables and quoted in README
  Section 11.

For the three cells of 23:35 the edited file was `run.py`, which `done()` ignores anyway (D3), and their content was
produced by the same `run.py` as the 270 stamped Stage A cells: they are consistent with the rest. The danger is the
mechanism. Constructed case (scratch, `repo/`): `drive.py work --dataset digits --lam main --methods saga,sgd --minutes
6`, `saga.py` edited while its tune ran: log "work digits main saga: a code file changed during the run, the cell is
NOT stamped", then `drive.done('digits', 'main', 'saga')` = True (no stamp, ten seeds). Case C11 of
`scripts/t_done_stale.py`: a stamp file that is not JSON gives `done()` = True.

Consequence: a cell produced by the old version of a method file, or by a job killed after its write, can enter the
tables and the headline and stay there. README Section 12 ("written only when the job ended normally with unchanged
code") suggests the opposite. Proposed fix: `done()` returns False when the stamp is absent or unreadable, except for
cells listed in a hand-checked allow-list (for instance `_stamps/_legacy.json` with the SHA-256 of each accepted
result file); `work` prints "will be rerun" and, if time is left, reruns the cell at once.

### D2 (error). Files loaded from other method files are not hashed

`code_hashes` (`drive.py:83-92`) hashes the method file, the files `methods/_*.py` whose stem occurs in its source,
`core.py` and `run.py`. Twelve method files load other (non-underscore) method files when they run, which are
therefore not in their stamp (closures found by a static scan of `"<name>.py"`, `import <name>` and
`_load("<name>")`): `cov_saga_box2` -> `cov_saga`; `lkatyusha_mu`, `lkatyusha_sr` -> `lkatyusha` -> `saga`;
`lsvrg_sr` -> `lsvrg` -> `saga`; `nus_saga` -> `saga`; `lbfgs`, `newton_cg_sub` -> `newton_cg`; `sketchysaga_nys` ->
`sketchysaga_ssn`; `lkatyusha_cov_sr` -> `lkatyusha_cov`; `lkatyusha_sr1` -> `lkatyusha_sr`, `lkatyusha`, `saga`
(that is, with `lkatyusha` and `lsvrg` themselves, twelve methods). A thirteenth, `lkatyusha_cov`, loads
`lkatyusha.py` in its self-test only (`lkatyusha_cov.py:138-140`). The new `lkatyusha_sr1.py` (23:35:57, run on
Stage A since 23:39 per STATUS) is a wrapper whose whole algorithm lives in the files it loads.

Test (scratch, phase 2 of `scripts/t_done_stale.py`, eight of the twelve methods): with a stamped result for each, a
line changing `SPEC["fixed"]` appended to each loaded file: `done()` = True for all eight and `stale --stage A` lists
none of them ("counted as produced by the present code"). Today no stamped cell is affected (for the 288 stamped cells, no
loaded file is newer than the start of the run, `mtime - wall_seconds`). Proposed fix: hash the closure (static scan
as above, recursive), or let `run.py` record the SHA-256 of every file of `adam/bench/` it loaded and compare those.

### D3 (doc). `core.py` and `run.py`: recorded, not compared

Yes, it is so: `done()` compares only `method` and `engine:*` (`drive.py:134`; test C4: other `core` and `run` hashes
give `done()` = True). The reason is given in the docstring of `done()` (`drive.py:118-120`): these files also change
for reasons that leave a method untouched, and `stale` lists such cells for a decision by hand. It is not stated in the
module docstring nor in README Section 12, which say only that `stale` lists the cells of another code version. What
the rule hides: any harness change that alters numbers keeps every older cell "done", e.g. the selection by
`final_gap_full` (README Section 10: it changes the selected configuration when no configuration reaches 1e-6), the
period of the table mean (A1.10), the charge of `project` (A1.7 a), the stall rule, the checkpoint grid, the
divergence threshold; and the baselines of Stage A would then be tuned under one harness and the candidates under
another (fairness, direction unknown). What it costs today: since the 23:33 edit, `stale --stage A` prints 270 of its
294 cells as "differs: run" for a change that does not touch any benchmark cell, so a material change would be
invisible in that list. Proposed fix: compare a hash of the code without docstrings and comments (AST), and keep a
hand-written list of declared-neutral transitions (old hash, new hash, reason; first entry: `f7d7459` -> `2fb38c6`,
`--override` on the default track, gate only) that `done()` and `stale` accept; and say in README Section 12 that
`done()` ignores `core.py` and `run.py`.

### D4 (error). The stamp is not tied to the result it vouches for

Test C9: result and stamp of the present code, then the result rewritten with another selected configuration:
`done()` = True and `stale` counts it as produced by the present code. Ways a cell is rewritten without the driver:
a manual `run.py tune` (README Section 11 records such a rerun: "result file overwritten by the cell above"),
`run.py tune --no-stall` (a diagnostic that writes into the real tree: unlike `--override` it does not require
`ADAM_BENCH_OUT`, `run.py:359-364`), an ablation run with `ADAM_BENCH_OUT` pointing at the real tree, and `bundle.py
unpack` (B6). Proposed fix: put the SHA-256 of the result file into the stamp and check it in `done()` and `stale`;
better, let `run.py` write the code hashes inside the result file (one atomic file), and compare those.

### D5 (error). `done()` does not look at the content of the result

Only `len(reporting_seeds) == 10` is read (`drive.py:128`). Test C7: a file at `mushrooms/lbfgs.json` whose content
says `b = 16`, `lam_name = ill`, `dataset = phishing`, `method = other`, with a present stamp: `done()` = True. Test
C8: `override = {"_law": "curv_x2"}` and `stall_rule_in_tuning = false`, present stamp: `done()` = True.
`headline.py` rejects C7 ("content does not match its path"; the driver will then never rerun the cell and the headline
stays "incomplete"), but it has no check of `override` or `stall_rule_in_tuning` (no occurrence of either word in
`headline.py`), so C8 would count in the headline. Proposed fix: `done()` (and `headline.py`) require the content to
name the cell of the path, reporting seeds exactly 10 to 19, `override == {}` and `stall_rule_in_tuning` true.

### D6 (error). `ADAM_BENCH_OUT` honoured by `run.py`, ignored by `drive.py`

`drive.py:40` fixes `RES` to the tree next to the file; `core.py:27` redirects the result files when `ADAM_BENCH_OUT`
is set. Test (scratch): `ADAM_BENCH_OUT=/tmp/adam-study/own-review-driver/out python3 adam/bench/drive.py work
--dataset digits --lam main --methods lbfgs --minutes 5` wrote the result to `out/scaled/main/digits/lbfgs.json` and
the stamp to `repo/adam/results/bench/_stamps/scaled/main/digits/lbfgs.json` (the tree of `drive.py`); `done()` =
False. In the real checkout the stamp would land in `adam/results/bench/_stamps/` for a result that is elsewhere, and
a later file at that path (manual run, unpack) would inherit it (D4). `cluster.py` builds `sbatch ... --wrap` without
`--export`, so under Slurm's default (`--export=ALL`; site setting not verified, no job submitted) a job inherits the
submitting shell's environment: one `export ADAM_BENCH_OUT=...` left from a gate session would send a whole batch of
Stage A cells into that folder (overwriting the gate's MNIST cells of the same methods) and leave stamps without
results. Proposed fix: `work`, `submit` and `refs` refuse to run when `ADAM_BENCH_OUT` is set.

### D7 (note). Results without a method file

`cmd_stale` iterates over the present method files only (`drive.py:221-225`). Test: a ten-seed result for a method
`ghost_method` without a file: not listed by `stale`; `headline.build_roster` adds it from the result file with the
role it carries ("published" by default), so it enters both denominators. A renamed or removed method would keep
counting against the candidate with no code to reproduce it. Proposed fix: `stale` lists result files whose method
file does not exist.

### D8 (note). `stale` overstates "produced by the present code"

Tests C6 (five seeds) and C10 (truncated file) with a present stamp: not listed, counted among the cells "produced by
the present code" (`drive.py:225-235` checks only that the result file exists). `done()` rejects both, so nothing is
miscounted by `plan`; only the summary line of `stale` is wrong.

### D9 (doc). Docstrings of `drive.py`

(a) Line 24: "never two jobs for the same dataset and lam": the heavy datasets are deliberately split into
simultaneous jobs (`cmd_submit` docstring, `HEAVY`, `drive.py:277`; live claims `bench-A-mnist-main-0` to `-5`,
`bench-A-realsim-main-0` to `-6`). (b) Line 22: `[--chunk 8]`; the default is 40 (`drive.py:380`). (c) Line 13:
`plan` lists files "missing or older than Amendment 1"; it also lists method or engine hash mismatches. (d) The message
"(it will be listed by `stale`)" omits that the cell counts as done (D1), and `stale` covers only the datasets of the
stages (digits, or any configuration outside `STAGES`, is never listed).

### D10 (note). Claims and job names

- A method cannot be given to two jobs by `submit` while the first job is in `squeue` (dry runs 1-2 of
  `scripts/t_submit.py`: "23 methods already in queued or running jobs"). A job that died frees its methods: they are
  resubmitted under a new name (dry run 3: `bench-A-mushrooms-main-1`). A pending job keeps its methods claimed for as
  long as it is pending (visible in `squeue`).
- Claims ignore the track: neither the claim file nor the job name records it, and `claimed()` compares (dataset, lam,
  b) only (`drive.py:289`). Dry run 5 with a raw-track reference: "mushrooms main: 23 methods already in queued or
  running jobs" while only scaled-track jobs were queued. Stage D (raw track) would be blocked by Stage A jobs.
- `cluster.sh()` discards `stderr` and the exit status (`cluster.py:41-42`): if `squeue` fails while `sbatch` works,
  `my_jobs()` is empty, every claim is inactive, and the methods of running jobs are submitted again (two jobs on one
  cell: same deterministic numbers, last writer wins, the result/stamp pair could come from different jobs). A crash of
  `drive.py` between `sbatch` and the claim write has the same effect. Reasoned, not provoked.
- Names are never reused while `_claims/` exists (`drive.py:324`); the name of a refused submission is reused by the
  next attempt (dry run 4 then 6: `bench-A-codrna-main-1`), harmless since no job and no log exist. Deleting `_claims/`
  restarts the numbering and `cluster.py` opens logs with `--open-mode=truncate` (`cluster.py:153`): old logs would be
  overwritten.

### D11 (note). `submit`: bounded; what it does with references, dense-only methods and roles

Bounded by `--max-jobs` (default 4); it never waits for jobs, never loops, never resubmits; a refused submission ends
the dataset and the loop goes on, each attempt waiting at most one minute for a slot (`--max-wait 1`). No job it
creates can submit jobs: `work` runs `run.py tune`, `refs` runs `run.py ref`, and neither `run.py`, `core.py` nor any
method file calls `sbatch`, `srun` or `cluster.py` (grep). Dry runs: a dataset without a reference file is skipped
with "no reference value, skipped"; dense-only methods are never given on rcv1 (chunks `adam,adamsaga,lbfgs,lkatyusha`
...); a role filter selects by `SPEC["role"]`, and a misspelt role (`study_baseline`) silently selects nothing.
**Without `--roles` the batch contains every method file, candidates and arms included** (dry run 6: 36 methods on
codrna, with `cs_saga`, `wp_saga_muon`, `wcs_*`). A1.12 requires Amendment 2 before the first run of a candidate on
non-development data; one forgotten flag would break it. Proposed guard: refuse roles `candidate` and `arm` on any
dataset other than mnist and digits unless a freeze file (with the hashes of Amendment 2) exists and matches. Also:
`plan` and `submit` test only that the reference file exists, not that it is readable and makes 1e-6 reportable; a
dataset that fails there gets jobs whose tunes all exit 1 at once, at every `submit`.

### D12 (note). `work`: failures, time limit, kills, partial files

- A non-zero exit of `run.py tune` does not stop the other methods (scratch: `work --dataset shuttle --methods
  saga,sgd` without data: "exit 1" twice, both tried); `drive.py work` itself exits 0 even when every tune failed, so
  the job looks completed.
- An exception inside `drive.py` stops the rest of the chunk: `work --dataset digits --methods nosuchmethod,sgd` ended
  on `FileNotFoundError` in `code_hashes` before reaching `sgd`. This happens if a method file is renamed or removed
  while a job listing it waits in the queue, or if writing a stamp fails (quota).
- The stamp hashes are taken before the run (`drive.py:199`) and compared after (`:210`). `run.py` loads the method
  file after loading the data, so an edit in that window is also caught. Exit status checked (`code == 0`).
- At the time limit: `subprocess.run(timeout=left - 60)` kills `run.py` but not its pool workers. Stand-in test
  (`scripts/t_orphan.py`, a pool whose task sleeps 12 s, timeout 3 s): one worker still alive 1 s after the timeout,
  none 11 s after. After a timeout no new tune starts (less than 240 s left), so the orphans overlap nothing in the job
  and write nothing. `--minutes 3` gives "NOT STARTED, 180 s left". `cluster.py` may cut the Slurm limit below
  `--minutes + 8` (120 minutes at most, end before 06:50, `cluster.py:135`) while `work` still plans with
  `--minutes`: a tune can then be killed by Slurm in the middle (lost work). Also outside the two files: the limit is
  computed from the submission time, so a job that waits in the queue ends correspondingly later, possibly after
  07:00 (`sbatch --deadline` would prevent it).
- `run.py` writes its result files (`run.py:459`), timing files (`:508`) and reference files (`:320`) in place, not
  atomically: a kill during the write leaves a truncated file, and on a rerun destroys the previous complete one.
  `done()` rejects a truncated result (C10), `headline.py` reports it unreadable (missing cell), `bundle.py pack`
  crashes on it (B7); a truncated reference passes `plan` ("ref ok") and `refs` never recomputes it. The window is one
  write of 30 to 90 kB. Proposed fix: write to a temporary file and `os.replace`, as `drive.stamp` does.

### D13 (note). `freeze`

It lists the 36 method files of `adam/bench/methods` (all files not starting with `_`), with the role, the
dense-only flag, the centres of the boxes and the first 16 hex of the SHA-256, then the full SHA-256 of `_wcs.py`,
`core.py`, `run.py`, `drive.py` and `headline.py` (output in `/tmp/adam-study/own-review-driver/freeze.out`). Roles
agree everywhere I looked: `drive.py` executes `SPEC` and defaults to "published" like `run.py` (`spec.get("role",
"published")`); `headline.py` reads the literal `SPEC` statically: 0 disagreements over the 36 files, no `SPEC`
mutated after its literal, and the role stored in each of the 302 result files equals the present one. Missing for a
freeze that makes the headline reproducible: `adam/tools/get_data.py` (parsing and labels of every dataset), the data
files (not versioned, fetched from the web, no checksum anywhere), the reference values `adam/results/bench/ref/*.json`
(`F_ref` sets every gap), `adam/bench/sklearn_ref.py` (writes `_sklearn_ref.json`, read by `headline.py`),
`bundle.py` and `hostlabel.py` (they rewrite and package the versioned results); the dependency closure per row
(D2: the row of `cov_saga_box2` does not pin its algorithm); and the declared boxes (kind, ratio), fixed constants and
default rules that A1.12 asks Amendment 2 to record (only the centres are printed; the file hashes pin the rest).

### D14 (note). Reference values and data are in no stamp

`run.py ref` overwrites a reference file; `get_data.py` rebuilds the data. Either change leaves every cell "done" and
"current", and no tool compares the `fref` stored in a cell with the present reference. Checked now: all 295 stored
cells agree with their reference files (0 mismatches). Proposed fix: add the SHA-256 of the reference file (and of the
data file) to the stamp, or compare `fref` and `cert` in `done()`.

### D15 (note). Can the stamped code be recovered?

`adam/` is untracked in the main checkout; the hashed versions exist only in the commits of branch
`adam-generalization`. Every hash recorded in the 288 stamps has a committed version (`git show` of each version of
`core.py`, `run.py` and the method files on that branch), except `lkatyusha_sr1.py` (`12909ec2`, 13 stamps; the
file was not yet committed when checked; it is in commit `6f3078d` of 00:09, and at 00:20 each of the 40 distinct
(file, hash) pairs recorded in the stamps had a committed version). Nothing in `drive.py` ensures this. Proposed
fix: when stamping, store a copy of each hashed file under a content address (for instance
`_stamps/_code/<sha256>.py`, small), or refuse to stamp a version that is not committed.

### B1 (note). Round trip pack, unpack

Snapshot of 23:47 (302 result files, 286 stamps): after `pack`, removal of `scaled/` and `_stamps/`, and `unpack`,
every file is back and all 302 result files are JSON-equal to the originals, but none is byte-identical (keys come
back in alphabetical order, `_timing.json` loses its indentation); the 286 stamps are byte-identical. Dates are not
kept, and `unpack` writes the files of a folder in sorted order, underscore files first. Constructed test: a
`_timing.json` written after the results, then pack, removal, unpack: `headline.py` warns "phishing/_timing.json is
older than 23 result file(s) of its folder", a warning that will therefore fire on every dataset after a fresh clone
and can no longer reveal a stale timing file. Proposed fix: store the raw text and the date of each file, or document
the limit (the substantive check, same configuration in timing and result, is unaffected).

### B2 (note, check passed). Determinism

`pack` twice: "15 bundles, 0 written" and identical SHA-256. A fresh pack in another directory reproduced the `a9a`
and `pendigits` bundles written by the orchestrator at 22:59 byte for byte. Caveat: gzip output depends on the zlib
version.

### B3 (note). A folder that fails the privacy check keeps its old bundle

Test: a folder packed once, then a result rerun and a file added that fails the check: "NOT PACKED
scaled/main/zz_stale: machine name, home path or login in m2.json", exit status 0, summary "15 bundles, 0 written";
the old bundle stays in place (it holds `lr = 1.0`, the raw file now `lr = 2.0`). The failure is reported, not
silently dropped, but a commit after `pack` would version the old bundle as if current. Proposed fix: exit non-zero
when a folder is not packed, and remove or rename its stale bundle.

### B4 (note). Scrub: numbers safe, fields by name only

The scrub regex (`hostlabel.py:32`) rewrites only string values of the keys host, node, hostname, nodename, machine.
Test with a real machine name taken from the scheduler (never printed; masked in all outputs): `"node": 12345`
unchanged, `fref` 0.30000000000000004 unchanged, a `"machine"` field with the real name replaced by a pseudonym, a
text field (`source`) containing the name left alone and flagged, so the whole folder is "NOT PACKED"; a method named
like a machine (file name and `method` field): "NOT PACKED", the raw file unchanged. All 343 `node` fields of the
stored results are pseudonyms already. Two edges: any string field with one of the five names is rewritten, whatever
it means (no method uses such a key today, but a configuration key `node` would be altered in place in the raw file);
a value containing an escaped quote is cut at it and the file becomes invalid JSON (a `node` value written abc\"def
becomes a pseudonym followed by a stray def and quote), rewritten in place. A file containing the home-directory
prefix that `bundle.py:47` assembles as `"/" + "users" + "/"` anywhere (for instance in a URL of a citation) is also
refused.

### B5 (note, privacy). The word check depends on `sinfo`

`hostlabel.cluster_names()` returns an empty set when `sinfo` cannot be run (`hostlabel.py:117-123`), and `check`
then tests the five fields only. Test (`scripts/t_nosinfo.py`): a file whose text field contains a machine name is
flagged with `sinfo` on `PATH` (227 names) and not flagged without it (0 names), so `pack` would put it in a versioned
bundle. Proposed fix: `pack` refuses to run when the list of machine names is empty or implausibly short.

### B6 (note). Stamps travel with their results, but not as pairs

Stamps are packed in the bundle of their folder and restored with it (B1). The pairing is not checked. Tests: (a) a
newer result whose stamp is absent (a rerun not stamped, D1): `unpack` keeps the result and restores the old stamp
next to it, so the cell leaves `stale`'s "no stamp" list; (b) a newer stamp whose result was lost: the old result comes
back next to it; (c) `unpack` without `--force` never overwrites an existing file; with `--force` it overwrites all
302 result files and the stamps, newer or not ("all with --force" in the docstring, but no date check and no backup).
Proposed fix: restore a result and its stamp together or not at all, and refuse `--force` over files newer than the
bundle unless asked twice.

### B7 (note). `pack` stops on an unreadable file

A truncated file in the first folder: `JSONDecodeError`, exit status 1, no later bundle written (`bundle.py:65` has
no guard). Loud, not silent. Since `run.py` writes non-atomically and jobs run while one packs, a pack at the wrong
moment can meet a half-written file. Proposed fix: skip and report unreadable files (and keep the old bundle of that
folder flagged), or pack only when no job runs. `bundle.py` cannot be pointed at another tree or output folder
(`bundle.py:26-27`; it ignores `ADAM_BENCH_OUT`), so it was tested on a copy.

### X1 (note, outside the two files)

`adam/results/gate/dm40/scaled/main/mnist/wcs_polar_strat.json` (override `{"_delta_mult": 40}`, wall time 90 s,
written 23:34:00) was run with the `run.py` of before 23:33: its tuned runs carry `_delta_mult = 40`, its default
runs do not (`{"lr": 0.4267, "q": 0.7}`), so its default track is the main configuration under the label of the
ablation. The seven other gate cells with an override and a default track were written after 23:33 and carry it.
Nothing stamps the gate cells.

## Addendum (23 Dec, 00:10 to 00:20): the version of `drive.py` of 00:04:57

At 00:04:57 the orchestrator replaced `drive.py` (`51508a99db5993b2`, recorded in A2.12 (c) of
`paper/adam/process/BENCH_PROTOCOL.md`) after reading a draft of this record; `cluster.py` changed at 00:07:02
(`435875d8d2b27581`: nodes targeted by a pending job of the study are avoided). I copied the present `adam/bench` and
`adam/tools` to a fresh scratch tree (`repo2/`, same stub `cluster.py`, no results) and reran the constructed cases.

- **D1 fixed.** `done()` returns False when the stamp is absent or unreadable (new `drive.py:194-195`). Rerun of
  `scripts/t_done_stale.py` on `repo2/` (output `t_done_stale_v2.out`): C1 (no stamp), C11 (corrupt stamp) and C12
  (stamp for b = 16 only) now give False; C2 to C10 unchanged. Live: the read-only `drive.py plan --stage A` at 00:13
  lists `nus_saga`, `saga`, `sketchysaga_nys`, `table_adam_white`, `lkatyusha_cov` as missing on MNIST, and `lsvrg_sr`
  was rerun and stamped at 00:12:57. That rerun equals the unstamped result of 23:36 (kept in my snapshot of 23:47)
  in every passes, gap, matrix and update entry of the 20 runs and in the selected `lr`: of 11185 leaves, the 2097
  that differ are seconds, the node and `wall_seconds` (2059 differing point entries, all in the seconds column). This
  confirms, for one cell, that the three cells of 23:35 were right.
- **D2 fixed.** `deps_of` (new `drive.py:88-122`, an AST scan, recursive) gives, for each of the 36 method files, the
  same closure as my independent scan, and the same engines as the old substring rule (thirteen files get `dep:`
  keys, `lkatyusha_cov` through its self-test: an extra key, conservative). Phase 2 of the test: all eight cases now
  give `done()` = False and `stale` lists them, e.g. "lsvrg_sr differs: dep:lsvrg, dep:saga". `work` compares the same
  hashes before and after the run, so an edit of a loaded file during a run now leaves the cell unstamped, hence
  rerun.
- **`backfill` (D16)** (new command, already run on the real tree: 139 stamps carry a `backfilled` note) adds the missing
  `dep:` keys of a stamp only if every newly hashed file was last modified at least 120 s before the cell began
  (modification time of the result minus its `wall_seconds`). The rule holds because `wall_seconds` is counted from
  before the data and the method file are loaded (`run.py:348-350`). Independent recomputation on the real tree
  (read-only, 00:11, 315 stamps): 139 backfilled stamps, none whose added hash differs from the present file or whose
  file is newer than the start minus 120 s; no stamp lacking a `dep:` or `engine:` key that `deps_of` asks for; no
  result without `wall_seconds`. (Two stamps of 00:11:45 and 00:11:48 had no result at the moment of my scan; both
  results exist, written 0.02 to 0.03 s before their stamps, seconds before the scan: a race of my scan with two
  jobs on other nodes, not a defect of the driver.) Limitation: the rule trusts
  modification times, which a copy preserving an older time (`cp -p`, `tar`, `rsync -t`) would falsify; this matters
  only for a repeat of the repair.
- **D3 narrowed.** `EQUIVALENT_RUN` accepts the `run.py` hash `ee8dccb5`, which is that of commit `f7d7459`;
  `git diff --stat f7d7459 2fb38c6 -- adam/bench/run.py` prints "1 file changed, 2 insertions(+)". The real stamps
  carry only `ee8dccb5` (270) and `3add3142` (45) and a single `core` hash, so `stale` no longer lists them. Still
  true: `done()` ignores `core.py` and `run.py`, and README Section 12 does not say so.
- **Unchanged.** D4 (C9 still True), D5 (C7 and C8 still True), D6 (`RES` fixed at new `drive.py:45`; the `ENV` prefix
  of `cluster.py:38` does not clear `ADAM_BENCH_OUT`), D8 (C6 and C10 still counted as produced by the present code),
  D9 (a) to (c) at new lines 28, 26 and 13; the message of `work` (new `drive.py:275-276`) still says only "(it will
  be listed by `stale`)", now incomplete rather than misleading, since the cell is also rerun. D10 (`cluster.py:41-42`
  unchanged; `--open-mode=truncate` now at `:172`), D12 (the limit is cut at `cluster.py:154`, now with a warning on
  standard error, while `work` still plans with `--minutes`), D7, D11, D13, D14. D15: the versions stamped so far
  are all committed (`6f3078d`, 00:09, holds `lkatyusha_sr1.py` `12909ec2`, `drive.py` `51508a99`, `cluster.py`
  `435875d8`, `bundle.py` `8d4553f4`), but nothing in the driver ensures it. `bundle.py` is unchanged (`8d4553f4`),
  so B1 to B7 stand.

## Privacy (task item 6)

`drive.py` writes no login, home path or machine name into a versioned file: stamps hold hashes and a date, claims are
not versioned (`adam/.gitignore`), `freeze` prints repository-relative paths. `work` copies the last three lines of
`run.py`'s output into the job log; when `run.py` fails these are a traceback with absolute paths under the home
directory (seen in my scratch run). Logs are not versioned, but quoting them into a note would carry the path.
`bundle.py` checks the result files before packing (fields scrubbed; words, home path, login and home prefix refused),
not the stamp files it also packs (they hold only hashes and dates today), and its word check needs `sinfo` (B5).

## Checks that passed

- Stamps: written atomically (`tmp` then `os.replace`, `drive.py:107-114`) and only after exit 0 with unchanged hashes
  (live logs and scratch test); one file per (track, lam, dataset, method, b): a stamp for `b = 16` does not apply to
  the `b = 128` result (C12).
- `done()`: other method hash (C3) or other engine hash (C5) gives False; five seeds (C6) or a truncated result
  (C10) gives False.
- Stage lists (`drive.py:42-50`) match A1.1, A1.2 and A1.11 (13 held-out, 7 seen, 3 sparse; Stage B without MNIST,
  whose `lam` is fixed); `headline.py` takes its groups from them and asserts their sizes.
- `freeze` lists every method file; roles agree between `drive.py`, `run.py`, `headline.py` and the 302 result files.
- `submit`: bounded, no loop, no resubmission, no recursion; no reference -> skipped; dense-only methods never on
  sparse data; heavy datasets split into disjoint chunks; claims honoured while jobs are queued; methods of a dead job
  resubmitted under a new name.
- `work`: a failed tune does not stop the others; after a timeout no tune starts; no partial file from a timeout.
- `bundle.py`: deterministic; 302 result files JSON-equal after a round trip and 286 stamps byte-identical; the scrub
  never changed a number; machine-name words, home path and login refused (with `sinfo`); `unpack` never overwrites
  without `--force`.
- All 295 stored cells agree with their reference files; all 343 `node` fields are pseudonyms; every stamped code
  version except `lkatyusha_sr1.py` had a commit at 23:55, and every one (40 pairs) at 00:20.
- Version `51508a99` (Addendum): no stamp, a corrupt stamp, a stamp of another b, and an edited loaded file all give
  "not done"; `deps_of` equals my independent closure on all 36 files; the 139 backfilled stamps pass a recomputation;
  the `run.py` declared equivalent differs by two added lines; the rerun MNIST `lsvrg_sr` equals the unstamped one
  except in seconds.

## Not checked

Whether the site's `sbatch` exports the environment by default (no job submitted); a real Slurm kill during a write
(reasoned from the code); duplicate jobs after an `squeue` failure (reasoned, not provoked); gzip determinism across
zlib versions; the numerical effect of the code differences behind the old MNIST cells `nus_saga`, `table_adam_white`,
`lkatyusha_cov` (not rerun); `cluster.py` beyond the calls of `drive.py` (its 23:38 fallback on loaded nodes was read
only for those calls); `headline.py` beyond its derivation of roles and its use, or not, of stamps and of the fields
`override` and `stall_rule_in_tuning`; `run.py` beyond its writes, `--override` and `--no-stall`.

## Reproduction

Scripts and outputs in `/tmp/adam-study/own-review-driver/` (run from the scratch copies, never from the
repository): `scripts/t_done_stale.py` (cases C1-C12 and the eight loaded-file cases; output `t_done_stale.out`),
`scripts/t_submit.py` (dry runs 1-7 of `submit` against the stub; `t_submit.out`), `scripts/t_orphan.py`,
`scripts/t_bundle_scrub.py` (`t_bundle_scrub.out`, machine name masked), `scripts/t_nosinfo.py`; the `work` tests are
the shell commands quoted in D1, D6 and D12 (log `work1.log`); `real_stale.out` and `real_plan.out` are the read-only
outputs of `stale` and `plan` on the real tree at 23:55. Addendum: `repo2/` (copy of the version of 00:04:57),
`t_done_stale_v2.out` (the same script run there), `real_plan_v2.out` (read-only `plan --stage A` on the real tree at
00:13); the comparison of the two MNIST `lsvrg_sr` results and the recomputation of the backfilled stamps were
inline scripts that only read files.
