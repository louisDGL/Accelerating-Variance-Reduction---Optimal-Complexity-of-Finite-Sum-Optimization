# harness: try a new optimization method in a minute

You have an idea for an algorithm. Write it in one short file, run one command, and see how many readings of the data it needs next to a well-tuned Adam, next to
Ramp (the method of [the Adam report](../paper/adam/report_adam.pdf)) and next to some thirty published methods. Nothing has to be tuned or run again for the others:
their costs are stored.

```
python3 harness/lab.py new my_idea        # writes harness/ideas/my_idea.py, a file that already runs
python3 harness/lab.py try my_idea        # eight small tasks, three seeds: about ten seconds
python3 harness/lab.py why my_idea        # what limits it: noise or slowness, and in which directions
```

It needs Python 3.9, numpy and scipy (matplotlib for the pictures), and the data, public files of OpenML that one command fetches: `python3 adam/recognized/problems.py fetch suite:cc18`.
Sending AI agents to search? Give them [AGENTS.md](AGENTS.md).

## A method is one function

```python
"""my_idea: say in one line what the idea is and why it should help."""
import numpy as np

KNOBS = {"lr": 1e-2, "beta": 0.9}           # settings: the same values for every task

def run(prob, knobs, seed, rec):
    w = prob.start(seed)                    # zeros, K x d for a linear model
    m = np.zeros_like(w)
    for idx in prob.batches(seed):          # row numbers, 128 at a time
        g = prob.grad(w, idx)               # mean gradient on these rows, ridge included
        m = knobs["beta"] * m + (1 - knobs["beta"]) * g
        w -= knobs["lr"] * m
        if rec(w):                          # after EVERY change of w; True when the run is over
            return
```

`prob` is the only way to the data, and it counts what you read. One rule: **a read is one row multiplied by the weights at one point.**

| you call | you get | it costs (reads) |
|---|---|---|
| `prob.grad(w, idx)`, `prob.loss(w, idx)`, `prob.loss_grad(w, idx)` | on these rows, or on all of them without `idx`; ridge included | one per row |
| `prob.residuals(w, idx)`, then `prob.backproject(R, idx)` | the two halves of a gradient: for tables (SAGA, SAG) | one per row, then nothing on the same rows |
| `prob.hvp(w, v, idx)` | the Hessian times a direction | one per row (two for a network) |
| `prob.rows(idx)`, `prob.labels(idx)` | the rows themselves, read only, for steps that solve a small problem per row | one per row, which pays for one product with the weights; nothing right after `residuals` on the same rows |
| `prob.factors(w, idx)` | pairs (G, A), one per weight matrix, with gradient = G'A / rows | one per row |
| `prob.feature_stats()`, `prob.weighted_gram(idx, c)` | norms of rows and columns; X'diag(c)X | one per row |
| `prob.n, d, K, lam, b, kind`, `prob.matrices(w)` | sizes, ridge, usual batch, "linear" or "network"; the weight matrices as views on w | nothing |

* **Rows that you hold are still counted.** Multiply the rows of `prob.rows` by the weights at a second point (an inner loop, a line search, Newton steps on the batch): they are charged again, without a
  word from you ([meter.py](meter.py)), whether you write `X @ w.T`, `np.einsum`, `(X * v).sum(1)`, a loop over the rows, over blocks or over the classes. With two classes one column of weights is an
  evaluation: compute the difference of the two scores once, not both. The residuals times the rows, norms and means cost nothing; `X.T @ X`, `np.linalg.svd(X)` and the like cost one read per row each time. The meter cannot tell rows to which something was added from weights: a Gram matrix in a metric written `(X * M - c * np.outer(prob.along(X, u), u)) @ X.T` is charged as weights, m / K reads per row; write `(X * M) @ X.T - c * np.outer(prob.along(X, u), prob.along(X, u))` to pay one read per row.
* **Two things to say yourself.** Only `np.asarray(X)`, `np.array(X)` and compiled programs go out of sight: declare their evaluations with `prob.charge(number of rows)`; `check` finds the methods that
  forget. And a product of the rows with a direction made from the data alone (the mean row, an axis), which is no evaluation: `prob.along(X, u)` instead of `X @ u`.
* **A pass is n reads**, not every row once: `prob.batches(seed)` draws each batch independently. `prob.batches(seed, 64, order="rr")` gives batches of 64 that visit every row once per pass.
* `rec` also has `rec.passes()` (reads so far, divided by n), `rec.log(step=..., ...)` (figures that `why` prints next to the curve) and `rec.note_memory(numbers)`.

Examples to copy: [adam](methods/adam.py), [sgd](methods/sgd.py), [saga](methods/saga.py), [muon](methods/muon.py), and [ramp_plain](methods/ramp_plain.py): Ramp itself in numpy, one function
or one setting per ingredient, so that you can change one and see. The method files of the study (`adam/bench/methods/`) run here unchanged.

## From an idea to a claim

| step | command | what it answers |
|---|---|---|
| 0 | read [TRIED.md](TRIED.md) | has it been tried already? |
| 1 | `try` | is it worth going on? The eight tasks were chosen because they predict the full set: usual error, a factor 1.16 |
| 2 | `why` | is the rest of the error noise or slowness, in steep or in flat directions? This says what to change |
| 3 | `sweep my_idea lr=0.01,0.1 beta=0,0.9` | which settings; the honest figure is the one measured on tasks that did not choose |
| 4 | `check` | does everything go through the counters, does the same seed give the same run, does it survive difficult data? |
| 5 | `score`, then `board`, `compare my_idea ramp` | the 41 development tasks, ten seeds: where does it win and lose, could it be chance? About seven minutes of one core, shared out over yours |
| 6 | `laws`, `nets` | how the cost grows with the conditioning and n; five small neural networks |
| 7 | `guard my_idea --why "..."` | one yes or no on twenty tasks kept apart |
| 8 | a final test on data that nobody has opened | the only figures that support a claim in a paper: see the end of this page |

Options that work with most commands:

| option | effect |
|---|---|
| `lr=0.03` after the name | another value of a setting, for this run |
| `--lam ill` | a ridge a hundred times smaller: harder problems |
| `--tune lr=0.01,0.1` (`try`, `score`) | the setting is chosen on each task and for each gap, with other seeds, as was done for Adam. The fair comparison for a method that has a step to tune |
| `--picture FILE.png` (`why`, `show`) | the curves, next to those of tuned Adam and Ramp |
| `--json` (`try`, `score`, `show`) | one line for a program or an agent |
| `--why "..."` | one sentence for the journal |
| `--queue` | the same command on another machine (needs a `machine.py`, see Files) |

`journal` lists what was run and why. Every `try`, `sweep`, `score`, `laws`, `nets` and `guard` is kept, the disappointing ones too.

## How to read the figures

* **The problem.** Multinomial logistic regression with a ridge, on the 64 tasks of the final test of the Adam report (OpenML-CC18). The **gap** is F(w) - min F, divided by its value at the
  start. A method **arrives** at a gap on a task when six seeds of ten reach it within 100 passes; its cost is the median over the seeds. The gap is measured after 0.05, 0.1, ..., 0.25 pass, then every
  quarter of a pass up to 8, every half up to 20, then every pass: a cost is rounded up to the next measurement, for everybody.
* **Reads.** The unit is the pass, n reads. These are the counts of the final test, by the same code: the tests of the harness check that Adam, L-BFGS and Newton cost here what the final test stored,
  to the digit.
* **Ratio.** Your cost over the other's, median over the tasks: below 1 you read less. Where a method does not arrive, the 100 passes stand for its cost. `>5.6`: you do not arrive everywhere, and the true
  median is larger. `<0.4`: the same for the other, it is smaller. `~`: both. `never`: you arrive on none of these tasks.
* **The opponents are strong.** Adam had its step, batch and momenta tuned on each task and for each gap; the published methods too. `best*` takes the best of them on each task, afterwards: nobody
  has such a method. Yours has one setting for all the tasks.
* **best*+LP** (since 1 January 2027). The study ran Laplace propagation (LP, Smola, Vishwanathan and Eskin 2003, `laplace`), the published method that reads least on the dev tasks, only up to
  300 unknowns ((K - 1) d, `sizes.LAPLACE`); `best*` leaves it out on the 13 dev tasks beyond (mfeat-zernike, -karhunen, -fourier, -factors, -pixel, texture, madelon, splice, dna, semeion,
  cnae-9, Internet-Advertisements, har), where it reads 1.375 to 2.25 passes to 1e-3 and 2.5 to 3.5 to 1e-6 at the ridge 1/n (medians of ten seeds, 12 of the 13 tasks; har pending on 1 January 12:45), against 2.52 to 16.5 and 5.27 to 49 for Ramp. `opponents_lp_big.json.gz` (an additive side file, same format,
  method `laplace` only) holds it there, from `adam/results/recognized_lp_big/` (the study's suite.py and stats.py as they are, ten seeds, same counting; the code `adam/recognized/gritl_big.c`
  gives the same iterates as `gritl.c` bit for bit, faster on many classes; the limit of one run is one hour instead of 300 s, because LP is slow in seconds; made by
  `ideas/lpstore_run.py run` and `collect`). When the file is present, `try` and `score` print a column `best+LP` and a line "best* with Laplace propagation ..." next to `best*` (`judge.stored(task, "published_lp", ...)`;
  `"laplace_big"`: these records alone), and `compare --against published_lp` works; without it nothing changes. A claim in reads on these tasks is made against `best*+LP`.
* **`neither`**: on the task in the middle, none of the two arrives.
* **Reads are not seconds.** The column `time` compares a pass with a pass of plain Adam, both in numpy; `multiplications` compares the arithmetic of the products with the rows. A method that reads half as
  much but takes four times longer per pass is slower. For a method that works on small groups of rows numpy exaggerates the time. Real seconds are measured with compiled programs, on a machine without
  other work: `adam/recognized/cadam.c` is the program of Adam, a model of what to write, and `adam/recognized/timing.py` measures.
* **Networks** (`nets`). The cost is the number of passes to the training loss that the stored tuned Adam (28 December) has after 5, 15 and 40 passes (L5 / L15 / L40). Since 30 December
  the rivals printed are **Muon v3** ([ideas/rivals2_muon.py](ideas/rivals2_muon.py): Muon with Nesterov momentum (quasi-hyperbolic in 13 of its 15 settings), clipping where chosen (not on letter, nor auto L5 and L40), its Adam
  part's step, rows reshuffled each pass, a step that decays to zero at a horizon fitted to the level, and four more published knobs, tuned jointly: chosen for each network and level among
  99 to 159 settings on seeds 0 and 1, 172 with the neighbours checked after the choice) and the **best tuned Adam** ([ideas/rivals_adam.py](ideas/rivals_adam.py): Adam or schedule-free
  AdamW on grids; schedule-free AdamW wins everywhere, at batch 2 to 8: 2 is the smallest allowed, and on pen and fashion 8 was the smallest tried). Median passes to L5 / L15 / L40 on fresh seeds:

  | network | Muon v3 (seeds 120-129) | best Adam (seeds 40-44) |
  |---|---|---|
  | auto | 0.5 / 2 / 5.5 | 2.5 / 5.5 / 15 |
  | letter | 1.5 / 4.5 / 9.5 | 3 / 8.5 / 25 |
  | satellite | 1.5 / 3 / 8 | 2 / 5 / 15 |
  | pen | 1 / 3 (8 of 10 seeds arrive) / 7 | 2 / 5.5 / 24 |
  | fashion | 1.5 / 3 / 6 | 3 / 8.5 / 23 |

  Rivals chosen on passes are often slow in seconds (small batches): for seconds, run `muon_v3`, `muon_v3_seconds` (chosen on seconds at batch 128 to 1,024; none at pen L40) and
  `muon_v2_seconds` (and `mN8_b512` on fashion) in the same job and take the fastest per level; seconds compare only within one job.
  A gain in passes to a training-loss level did not carry over to held-out loss in the night of 29 to 30 December (TRIED.md): check both, with both sides tuned for held-out loss
  before comparing it (the gap between Muon and Adam then held on auto only). The stored rivals of 28 December stay in
  `net_opponents.json` (keys `adam`, `sgd`, `muon`: tuned Muon needed 0.4 to 0.8 times the passes of Adam, SGD with momentum 0.8 to 2 times and missed the last level on two networks);
  the results in TRIED.md written before 30 December were measured against them or against the rival named in their row. Run any rival with `python3 harness/rivals.py muon_v3 40` (in a job).
  Five small networks of 5,000 rows: a hint, not a result.

## How not to fool yourself

* **The development tasks** (`dev`, 41) may be used as often as you like. That is why their figures are not a proof: the best of fifty variants owes part of its rank to luck.
* **A sweep chooses a lucky variant.** Believe the figure "chosen on all tasks but one", and remember that `try` and `sweep` use the same eight tasks.
* **The guard** (20 tasks of 20 other families) answers yes or no, and nothing else is shown. The k-th question is judged at the level 0.05 x 2^(1-2k), i.e. 0.025, then 0.006, then 0.0016. With
  this rule the chance of one wrong yes or more stays below 5 %, however many questions are asked and even if each idea depends on the earlier answers. Ask when you have something. The questions are
  counted by the files of `results/guard-main/`: commit them, and never delete one. One caution: Ramp's own results on these tasks are printed in the report.
* **`check` looks for mistakes, not for malice**: data read around the counters, rows used out of sight of the meter, random draws without the seed, a memory as large as the data.

## The final test

A claim needs data that played no part in the design, and a rule written before the figures are known. In this order:

1. Write the claim, the rule and the list of the tasks in a page, with everything that would count as a failure. Freeze the code. Commit both.
2. Only then fetch the data, tune Adam and the published methods there with the same care as before, run once, and publish the outcome whatever it is.

[closed.json](closed.json) lists 30 classification tasks of OpenML that nobody here has downloaded (names and public sizes only; the anonymous ones need a check of their source first), 7 more that are too large for numpy, and says
what else is still closed.
The program of the Adam report does the whole chain (`adam/recognized/`, its README and `freeze.py`); its own tasks are now opened, and a next method must not use them for a claim.

## Files

`lab.py` the commands; `engine.py` problems, counters, runs in parallel; `meter.py` the rows that count their own products; `judge.py` comparisons; `checks.py`, `why.py`, `picture.py`, `made.py` (made-up problems), `nets.py` (networks; run as a
program, it tunes the rivals again); `collect.py` builds `opponents.json.gz` from the results of the study, `sets.py` builds `sets.json`; `methods/` examples, `ideas/` yours; `results/` every record,
with the source of the method; `tests/test_harness.py`.
A file `machine.py` (not versioned) may hold the rules of your machines: `allow(minutes)` says whether a computation may start, `workers()` how many processes, `submit(command, cores, minutes, name)`
sends a command to a queue; then `--queue` works.
