# Independent check of the hardened driver and of the bundle tool

(The part of this record that concerned the hours of computation was taken out of the versioned file on 25 December 2026; the numbers of the other findings are unchanged.)

Reviewer: independent agent ("driver-fix check 3"), 23 Dec 2026 from 19:34 CET. I wrote none of the files read here.
An earlier checker was interrupted on the morning of 23 Dec; I read its scripts but reran everything myself and used
none of its outputs.

Status: complete. Summary: the hardened driver does what it states on every constructed case and on the real tree, except that `headline.py` is not tied to its rule (P1);
the stored result hashes rest on modification times (P2).

## Versions read

| file | commit of the version read | SHA-256 (first 12 hex) |
|---|---|---|
| `adam/bench/drive.py` | `ec693e9` (unchanged in `0ec17db`) | `90edc3909059` |
| `adam/bench/bundle.py` | `96c43de` (unchanged in `0ec17db`) | `5fb9167c3e46` |
| `adam/tools/cluster.py` | `0ec17db` | `222789991044` |
| `adam/tools/compute_window.py` | `0ec17db` | `8b230b72c443` |
| `adam/tools/calc.sh` | `0ec17db` | `2d2c2cde5d97` |
| `adam/tools/dev_copy.sh` | `0ec17db` | `85d5dfeaae6c` |
| `adam/bench/timing_jobs.py` | `0ec17db` | `06cfbe2a2f06` |
| `adam/bench/README.md` | `0ec17db` | `2bf72a0fb463` |

The working-tree files are byte-identical to these commits (SHA-256 compared at 19:35). The versions before the
change are those of commit `bd87c0d` (driver, bundle tool) and `68f5bda` (cluster helper).

Rules kept: nothing under `adam/` or `paper/` was edited except this record; git was used read-only; no cluster job of
any kind; every local computation was started through `adam/tools/calc.sh`; at most one Python process of mine at a
time; tests ran on copies in the scratch copy (a folder under the system's temporary directory).

## The driver and the bundle tool

### What I ran (Part 1)

- Scratch copy: `adam/bench` and `adam/tools` of the working tree (SHA-256 equal to the commits above), the
  reference files (`*.json`), and, copied with their modification times, the result folders, stamps and bundles of
  mushrooms and phishing at both values of lam (148 cells, all done in the copy before any case).
- `scripts/t_cases.py` and its second half `t_cases_part2.py` (through `calc.sh`, 19:51 and 19:54): the cases of
  the first reader rebuilt on real cells, each change undone afterwards (bytes and modification times restored; the
  148 cells were done before and after). For each case the reasons returned by `problems` and the line printed by
  `stale`.

### What I saw (Part 1, constructed cases; numerical, `t_cases.py`)

| case | `problems` (empty = done) | `stale` |
|---|---|---|
| C1 stamp removed | no stamp | listed, "no stamp" |
| C3 stamp with another method hash | method | listed |
| C4 stamp with other `core` and `run` hashes | done (by design) | listed, "core, run" |
| C5 another engine hash; C5b another hash of a loaded method file | `engine:_wcs`; `dep:lsvrg` | listed |
| C6 five seeds; the ten seeds 11 to 20 (stamp re-hashed to isolate the condition) | content: reporting seeds | listed |
| C7 dataset, lam_name, b, method or track of another cell (stamp re-hashed) | content: that key | listed |
| C7b the phishing result and its own stamp copied under mushrooms | content: dataset; reference | listed |
| C8 override set, override key absent, stall rule false, absent, or `1` (stamp re-hashed) | content: override / stall rule | listed |
| C9 one selected value doubled after the stamp | result changed after its stamp | listed |
| C9b same result with indent 4 and reversed key order; C9c trailing blank lines | done | not listed |
| C9d `budget_passes` written `100.0` instead of `100` | result changed after its stamp | listed |
| C10 truncated result | unreadable result | listed |
| C11 stamp not JSON | no stamp | listed |
| C11b stamp that is a JSON list; C11c result that is a JSON list | **exception** (`AttributeError`) | **`stale` and `plan` stop** |
| C11d stamp whose `when` has another format | done | not listed |
| C11e `result: null`; C11f stamp without the hash | result changed / stamp without the hash | listed |
| C12 stamp only for b = 16 | no stamp | listed |
| R1 `fref` of the reference file changed by 1e-12 relative; R2 reference removed; R3 `fref` stored as a string; R4 result's `fref` changed (stamp re-hashed) | reference | listed |
| M1 method file `sgd.py` removed | no method file | listed for both datasets, "no method file of this name" |
| M2 a result `ghost_method.json` without a method file | (no stamp) | listed, "no method file of this name" |

Other runs of Part 1 (all numerical unless marked):

- **Bundles** (`scripts/t_bundle.sh`, one Python process at a time, through `calc.sh`, 19:57 to 20:01, scratch
  copy only). `pack` with the real scheduler reproduced the four committed bundles byte for byte ("4 bundles, 0
  written"). Round trip: raw files and stamps of the four folders removed, `unpack` restored 151 result files; the
  same 148 cells are done after as before (line-by-line equal `problems` output); 151 of 151 files JSON-equal, 0
  byte-identical. With a stub `sinfo` (7 names counting the local machine): "fewer than 50 ... nothing is packed",
  exit 1, no bundle rewritten. A folder holding a file with the home-path prefix: "NOT PACKED ... the bundle
  scaled__main__phishing.json.gz on disk is the OLD one", exit 1, the other folders packed. A truncated result in
  another folder: "UNREADABLE, left out of its bundle", exit 1, **and that folder's bundle was rewritten without the
  file** (37 files before, 36 after; its stamp still packed). A truncated stamp: the bundle was rewritten with the
  result and without the stamp. A file that is not UTF-8: `pack` stopped with a `UnicodeDecodeError` traceback.
- **Canonical hash** (one-line Python demonstration): two NaN with different payloads, `0.1` against its 34-digit
  decimal expansion, `1e400` against `Infinity`, an escaped against a raw accented string, a duplicated key against
  its last value, and two key orders give equal hashes; `1` against `1.0` and `0.0` against `-0.0` give different
  hashes (and C9d above).
- **`submit`, `work`, `refs`** (`scripts/t_submit.py`, one process: the driver's `subprocess.run` replaced by a
  recorder, so neither `cluster.py` nor `run.py` was executed; six fake nodes; the clock of `compute_window` set per
  test; five stamps hidden to make cells missing). `ADAM_BENCH_OUT=/tmp/x`: `submit`, `work` and `refs` exit with
  the message (an empty value counts as unset, as in `core.py`). Unknown role (`study_baseline`, `publshed`, and a
  trailing comma): exit with the list of roles. `squeue` failing: exit, nothing submitted. Wed 23 Dec 19:50: three
  jobs `bench-A-mushrooms-main-0`, `bench-A-phishing-main-0`, `bench-A-codrna-main-0` (scaled names as before),
  `-t 108`, `work --minutes 100`; the same request with those jobs queued: "3 / 2 / 23 methods already in queued or
  running jobs" and four new jobs on other datasets (cap 4); `--track raw` while the scaled jobs are queued: one job
  `bench-A-mushrooms-main-raw-0` with all 23 methods, no claim conflict. An unreadable reference file:
  "no readable reference value, skipped". `work`: two failing tunes, both tried, exit non-zero naming both; a
  timeout counted as a failure; a method without a file ("ERROR in the driver, FileNotFoundError", the next method
  still run) and a success that wrote a stamp holding the result hash (the cell done afterwards).
- **`backfill`** (`scripts/t_backfill.py`, `t_backfill_cp.py`, scratch copy, stamps turned back into the earlier
  format). Blessed (the cell then counts): a result rewritten with its modification time 40 s after the start of
  the stamp's minute; **a different result copied in with the modification time of the original (as `cp -p`, `tar`
  or `rsync -t` do)**; an unchanged result at the end of the minute + 4.9 s. Refused: a result rewritten now; the
  end of the minute + 5.1 s; a stamp whose `when` has another format. Run again with `TZ=UTC`: a result rewritten
  50 minutes after its stamp's minute was blessed, and the +5.1 s one too. Every blessed stamp carries the note
  `backfilled_result` with its date.
- **Real tree, read-only** (`scripts/real_tree.py` with bytecode disabled, 20:04 to 20:07; afterwards no file under
  `adam/` was newer than the start). 807 stamps, all with a result hash, all back-filled (360 notes dated 09:13 and
  447 dated 09:14), none written by a run since. For every one, the modification time of the result lies between
  0.0 s and 60.0 s after the start of the stamp's minute (median 28.6 s): none needed the five seconds of tolerance,
  and none is older than its stamp's minute. `missing` (all roles): stage A 17 cells, all news20; stage B 79
  (connect4 24, rcv1 13, realsim 21, news20 21; 75 for the published methods and study baselines); **none of these
  96 cells has a result file**, so no stored result is rejected. Cells with a result that count: 453 (A) and 354 (B).
  Twelve done cells drawn at random (six per stage, seed 20261223) recomputed by my own code (my own regular
  expression scan of the loaded files, my own canonical hash, my reading of the reference file): every condition
  holds for all twelve; my dependency scan equals `deps_of` for every method file.
- **Speed** (real tree, read-only, through `calc.sh`): `plan --stage A` 24 s; `stale --stage A` 40 s, "453 cells
  produced by the present code, 0 listed above"; `stale --stage B` 36 s, "354 ..., 0 listed". On a full copy of the
  result tree in the scratch copy: the driver of `bd87c0d` 15.0 s, the present one 16.3 s for `plan --stage A`,
  with identical output.
- `freeze` (real tree, read-only): prints the hashes of `sklearn_ref.py`, `bundle.py`, `timing_jobs.py`,
  `cluster.py`, `hostlabel.py`, one hash of the 43 reference values, the sentence on the data files and the
  loaded-file closure of each method.

## Findings

| id | kind | one line |
|---|---|---|
| P1 | doc | `headline.py` does not use `problems`, although the module docstring of `drive.py` says it does and A3.3 announced it |
| P2 | note | `backfill` (b) blesses a result rewritten within its stamp's minute or copied in with an old modification time, and depends on `TZ` |
| P3 | note | a stamp or result that is JSON but not an object stops `plan` and `stale` (`AttributeError`) |
| P4 | note | `bundle.py pack` rewrites the bundle of a folder without its unreadable file; a non-UTF-8 file still stops `pack` |
| P5 | doc | README Section 13: "B1 and B6 are documented" and three other sentences say more than the code or the docstring |
| P6 | note | `freeze` does not print `compute_window.py` and `calc.sh`, on which `cluster.py` and local runs now depend |
| P7 | note | the side files that `headline.py` reads (`_timing.json`, `_sklearn_ref.json`) carry no stamp and no hash |

### P1 (doc). `headline.py` is not tied to the driver's rule

The module docstring of `drive.py` says the rule of `problems` is "the single rule used by `plan`, `work`,
`submit`, `stale` and by adam/bench/headline.py", and A3.3 says that "`adam/bench/headline.py` then counts a cell
only if the driver verifies it". Read in the code: `headline.py` imports `drive` only for `HELD_OUT`, `SEEN` and
`SPARSE` (`headline.py:49,69-72`); `read_cell` (`headline.py:271-326`) checks the path fields, the ten seeds 10 to 19
and the summaries, and never reads a stamp, the result hash, `override`, `stall_rule_in_tuning` or the reference
file (no occurrence of `problems`, `done(`, `stamp`, `override` or `stall_rule` in the file). README Section 13 lists
only `plan`, `work`, `submit` and `stale`. Consequence: the guarantee rests on the procedure "the headline is computed
only when `drive.py stale` lists nothing" (A3.3); `stale` does list every result file of a stage that fails the rule
(Part 1 cases), but `headline.py` run alone would count a result with an override or without the stall rule, a
result rewritten after its stamp, or a result with another reference value (D4 and D5 for the headline). Fix:
`read_cell` calls `drive.problems` and marks the cell bad when the list is not empty (or `headline.py` refuses to run
while `stale` lists anything), and correct the docstring until then.

### P2 (note). What the transition of the result hashes rests on

`backfill` rule (b) compares only the modification time of the result with the minute recorded in the stamp
(`drive.py:456-469`; the README, the module docstring and the code agree on "five seconds after the end of the
minute"). Evidence (numerical, scratch copy): it blessed a result rewritten 40 s into the stamp's minute, and a
different result copied in with the modification time of the original; with `TZ=UTC` (the minute is then read in
UTC by `time.mktime`) it blessed a result rewritten 50 minutes after the stamp. Nothing in the code protects against
these cases. What reassures on the real tree (numerical, read-only): the transition ran once, at 09:13-09:14; for
all 807 stamps the result was last modified 0.0 to 60.0 s after the start of the stamp's minute, which is what a
result written seconds before its stamp gives; no result needed the tolerance and none is older than its stamp's
minute. A rewrite inside the same minute, or a copy keeping an older time made before 09:13, cannot be excluded from
these data. The transition is recorded: each back-filled stamp carries `backfilled_result` with its date, so a
reader can tell it from a hash written at the run (no stamp has the latter yet). The note's text ("last modified
before the end of the stamp's minute") omits the five seconds of tolerance, and the docstring of `cmd_backfill`
itself still describes only rule (a). Fix: none needed for the stored stamps beyond saying so; before any further
run of `backfill`, fix `TZ=Europe/Paris` inside the command and refuse files whose time is older than the stamp's
minute by more than the run's `wall_seconds`.

### P3 (note). A JSON file that is not an object stops `plan` and `stale`

`read_stamp` returns whatever JSON it reads, and `problems` calls `.get` on the result and on the stamp. Evidence
(numerical, C11b and C11c): a stamp `[1, 2]` or a result `[1, 2]` makes `problems` raise `AttributeError`; `plan` and
`stale` stop at that file. In `work` the exception is caught per method: the cell is reported as failed, never
rerun by that job, and the job exits non-zero. The driver of `bd87c0d` had the same behaviour (its `done` also
called `.get`), so this is not a regression. Fix: treat a non-dict like an unreadable file in `read_stamp` and in
`problems`.

### P4 (note). `pack` and unreadable files

Evidence (numerical, `t_bundle.sh`): with a truncated result in a folder, `pack` reports it and exits 1 as stated,
but it rewrites that folder's bundle without the file (37 to 36 files), so the bundle on disk loses the complete
earlier version it held; with a truncated stamp, the bundle is rewritten with the result and without its stamp. If
the bundles are committed after such a run (the exit status ignored), the versioned copy is worse than the one it
replaces; after a fresh clone such a cell would be missing or unstamped, hence rerun, never wrongly counted. A file
that is not UTF-8 still stops `pack` with a traceback (`private_strings` reads text without a guard; `bundle.py:51`).
Fix: leave the old bundle of a folder in place when one of its files is unreadable, as for a refused folder, and catch
`UnicodeDecodeError` in `private_strings`.

### P5 (doc). README Section 13 against the code

- "B1 and B6 are documented in its docstring": the docstring of `bundle.py` documents that restored files have other
  bytes and that removed files stay in an old bundle; it says nothing of the lost modification dates (the timing
  warning of `headline.py` after a fresh clone, B1) nor of `unpack --force` overwriting newer files (B6). The other
  half of B6, a restored stamp next to another result, is now harmless because of the result hash (it does not count).
- "writes the track into claims and job names": job names carry the track only off the scaled track (scaled names
  unchanged, as intended; numerical, D1 and D3 of `t_submit.py`).
- "gives `work` the minutes that `cluster.py` will really grant": true at the minute of the computation; each later
  call of `cluster.py` in the same batch may first wait up to one minute for a slot and then cut the limit, while
  `work` keeps `granted - 8` (read in the code; a tune can then be killed by Slurm, within the allowed time).
- "The four wrong statements of the module docstring are corrected": yes for the four of D9, but the new docstring
  adds the statement of P1.
- "The data files are not pinned (a change of the data would show through the reference value)", and the line of
  `freeze` "a change of the data changes the reference value, which every cell is compared with": a stored reference
  value does not change when the data do; it changes only if someone recomputes it, and `refs` computes only the
  missing ones (`drive.py:297`, read in the code). A change of the data alone leaves every cell done.

### P6 (note). `freeze` and the calendar

`cluster.py` now imports `compute_window.py`, and local runs go through `calc.sh`; `freeze` prints neither hash.
These files do not change a number of a cell, so this matters only for the record of the setting of a run.

### P7 (note). Side files of the headline

Read in the code: `headline.py` takes the seconds from `_timing.json` (`headline.py:431`) and the scikit-learn
denominators from `_sklearn_ref.json` (`headline.py:453`); neither file has a stamp or a hash, and `plan` and
`stale` do not look at them (they skip names starting with an underscore). A rerun or an edit of these files is
therefore invisible to the driver's rule; `headline.py` checks that `_timing.json` names the dataset, lam, track
and b of its folder, that it holds three repetitions of seed 10, and its date against the result files
(`headline.py:431-451`). Fix: stamp the two side
files like cells (hash of their canonical JSON and of `sklearn_ref.py` or `run.py time`), or state the limit.

## Verdict on the findings of the first review

| finding | verdict | evidence |
|---|---|---|
| D1 | closed | C1, C11, C12: no stamp, a corrupt stamp, a stamp of another b give "no stamp" |
| D2 | closed | C5b; my scan of loaded files equals `deps_of` for every method file |
| D3 (doc) | closed | README Section 13 says that `core.py` and `run.py` are not in the rule; `stale` lists them (C4) |
| D4 | closed in the driver (C9, C9d); open in `headline.py` (P1); the stored hashes rest on modification times (P2) | |
| D5 | closed in the driver (C6 to C8); open in `headline.py` (P1) | |
| D6 | closed | `submit`, `work`, `refs` refuse with `ADAM_BENCH_OUT` set |
| D7 | closed | M1, M2: `stale` lists results without a method file |
| D8 | closed | C6 and C10 are now listed by `stale` |
| D9 (doc) | closed | (a) to (d) corrected; a new wrong statement in the docstring (P1) |
| D10 | partly closed | track in claims and names, raw not blocked by scaled claims, `squeue` failure stops `submit`; open: a crash between `sbatch` and the claim write; `cluster.my_jobs` still hides a failing `squeue` (cap and pending targets) |
| D11 | partly closed | unknown roles refused; the reference must be readable; no guard on candidate and arm roles (moot for development data under Amendment 4); the reference is not checked to make 1e-6 reportable |
| D12 | partly closed | failures, timeouts and driver errors no longer stop the job, and its exit status says so; minutes consistent with `cluster.py`; open: pool workers of a timed-out tune, non-atomic writes of `run.py` (stated) |
| D13 | partly closed | more hashes printed; data files not pinned (stated); `compute_window.py`, `calc.sh` not printed (P6) |
| D14 | partly closed | the reference value is compared (R1 to R4); the data are not pinned (stated) |
| D15 | open (stated) | |
| D16 | open (stated), extended to rule (b) | P2 |
| B1 | partly closed | JSON-equal round trip and the hash survives it (148 of 148 cells done after it); dates still lost, not documented (P5) |
| B2 | check passed again | the scratch `pack` reproduced the four committed bundles byte for byte |
| B3 | closed | exit 1 and the old bundle named |
| B4 | open (stated) | not re-tested |
| B5 | closed | fewer than 50 names: nothing packed, exit 1 |
| B6 | partly closed | mismatched pairs no longer count (hash); `--force` still overwrites newer files, undocumented |
| B7 | partly closed | unreadable files skipped and reported, exit 1; the folder's bundle is rewritten without them; non-UTF-8 still stops `pack` (P4) |
| X1 | not re-checked | outside these files (A3.5) |

## Not checked

- Whether the site's scheduler removes a queued job at its deadline, and whether `sbatch` and `srun` read
  `--deadline` with libslurm's `slurm_parse_time` (no job submitted; manual pages and the library function only).
- Real Slurm behaviour at the time limit of a job (SIGTERM then SIGKILL after `KillWait`) for pool workers (read
  from the configuration only).
- `run.py` beyond its pool and its handling of `ADAM_BENCH_OUT`; `headline.py` beyond its reading of a cell; B4.
- Whether any Python code of the harness depends on the key order of a result's dictionaries (the canonical hash
  and the bundles both drop it); I found no such use in `drive.py`, not searched elsewhere.
- `dev_score.py` (only checked that it does not call `minutes_left`).

## Reproduction

Scripts in the scratch copy, folder `scripts/`, outputs in `out/` (run from the repository root through `calc.sh`,
with the scratch repository as argument): `cal_check.py` (`cal_check.out`), `build_check.py` with the stub commands
of `stubs/` first on `PATH` (`build_check.out`), `children.sh`, `t_cases.py` and `t_cases_part2.py`
(`t_cases*.out`), `t_bundle.sh` with `bhelp.py` (`t_bundle.out`), `t_submit.py` (`t_submit.out`), `t_backfill.py`
and `t_backfill_cp.py` (`t_backfill*.out`), `real_tree.py` (`real_tree.out`, read-only on the repository), and the
read-only outputs of `plan` and `stale` on the real tree (`real_*.out`).
