# Brief of the third design round: repair the method and make it cheaper (25 December 2026)

Read first: `paper/adam/process/ops/night/AGENT_RULES.md` (rules, binding), then this page, then Amendment 9 of
`paper/adam/process/BENCH_PROTOCOL.md` (what may change and how the frozen method is chosen).

## 1. Where the study stands

- The candidate is `ct_adam10` ("CT-Adam", curvature-table Adam): Adam's three recurrences, fed by a table that keeps, for each
  training row, its last residual, its last log-probabilities and its curvature. It is defined for a softmax loss on a model
  linear in its parameters, with a ridge. Files: `~/adam-study-v2/round3_base/adam/bench/methods/_ct_adam10.py` (engine; its
  docstring explains everything) and `ct_adam10.py`. Never edit these two files.
- It has three shapes, chosen by the sizes: a full D x D matrix when `D = (K-1) d <= 1024` (class `DenseTable`); one d x d matrix
  per pair of classes and 3 conjugate-gradient steps when `D > 1024` (class `WideTable`); a diagonal for sparse data
  (class `DiagonalTable`).
- The goal set by the user: a new method more efficient than Adam, at least in specific cases, shown on recognized benchmarks.
  The final test will be on problems chosen by others: many small and medium tabular tasks (500 to 100,000 rows, 2 to 26
  classes, mixed columns), binary problems, linear classifiers on frozen features, word counts.

## 2. What was measured this morning (development figures)

| fact | source |
|---|---|
| In passes (matrix passes included), ahead of the best tuned Adam on 13 of 13 development datasets at 1e-3, 1e-6 and 1e-9 | `adam/dev2/recognized/adam_fair.md` |
| In seconds, timed alone in numpy on one core: ahead of the best Adam on 3 of 13 at 1e-3 and 13 of 13 at 1e-6; SAGA or L-BFGS ahead of us on 8 of 13 at 1e-6 | same |
| Shape `D <= 1024`: 514 runs of 516 reach 1e-6 on synthetic problems built to break it | `adam/dev2/recognized/stress.md` |
| Shape `D > 1024`: all seeds reach 1e-6 in 13 cells of 26, none in 10; it can climb above its starting value | same, with the causes in `stress/diagnosis.md` |
| At the small ridge `1e-2/n`: `rcv1` fails at 1e-9, `realsim` reaches 1e-6 on 7 seeds of 10 | `paper/adam/process/ops/night/STATE.md` |

## 3. The common measure

From the root of your private copy (made by `bash adam/tools/dev_copy.sh NAME`; copy the two files of `ct_adam10` into its
`adam/bench/methods/`):

    python3 ~/adam-study-v2/round3/r3.py METHOD CELLS [--cap SECONDS] [--part k/m] [--alone]

`CELLS`: `A` (13 datasets of stage A, ridge 1/n), `B` (12 datasets, ridge 1e-2/n), `W` (26 synthetic cells with `D > 1024`),
`S` (86 synthetic cells with `D <= 1024`), `Q` (20 quick cells of `S`), or `name:main`, `name:ill`. It prints, per cell, the seeds
that reach 1e-6, the counted passes to 1e-3 and 1e-6 and the seconds, next to those of `ct_adam10` on the same seeds
(`~/adam-study-v2/round3/base.json`; being computed now, the parts appear as `~/adam-study-v2/round3_base/work/r3_ct_adam10_*.json`).
"Counted passes" are gradient passes plus matrix passes, as the protocol counts them.

Use seeds 0 to 5 to decide. A difference of less than 10 % is noise. Quick cells with `calc.sh` (two minutes, two processes), the rest with
`cluster.py submit -c 8 -t MINUTES -n NAME -- COMMAND`. Timings that you quote: `--alone` on a machine taken with
`cluster.py submit --alone`, all methods compared in the same job.

## 4. What a proposal must respect

1. Label `strict`: `m_t = beta1 m + (1 - beta1) g_t`, `V_t = beta2 V + (1 - beta2) S_t`, step `- eta_t P(V_t) m_t`. What `g_t` and `S_t` are, the shape
   of `V` and how the linear system is solved may change. One hyperparameter, `kappa`, default 1.
2. The data are touched only through the counted primitives of `core.py`; matrix passes are charged by `weighted_gram`.
3. No branch on the name of a dataset. A rule may depend on `n, d, K, b, lam`, on the density, and on statistics whose cost is counted.
4. The dense shape for `D <= 1024` must keep its passes: no cell of `A` or `S` may lose more than 10 % in counted passes to 1e-6 nor a
   seed, unless the gain elsewhere is large and you say so plainly.
5. New engine files only, one name per version: `_ct_<you>1.py`, `_ct_<you>2.py`... with a method file `ct_<you>1.py` next to each. Import what you do
   not change from `_ct_adam10.py` (subclass its classes) so that your change can be read in one screen and merged with the others.
6. Simplicity counts. A rule that can be removed without loss should be removed: say which rules of `ct_adam10` you found useless.

## 5. Your return

Write a note `paper/adam/notes/v3_r3_<you>.md` as you go (plain words, overview first, every figure with its kind), then return: what
you changed and why it works, the tables of the common measure (passes AND seconds), what you tried that failed, what is not
checked, the exact files, and what you recommend to merge. If your deadline comes, stop your jobs and return what you have.
