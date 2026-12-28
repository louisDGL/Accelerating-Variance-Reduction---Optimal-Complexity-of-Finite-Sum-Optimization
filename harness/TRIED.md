# Already tried

Read this before you start an idea. It is the short form of the appendix "What was tried to go faster" of [the report](../paper/adam/report/app_tried.tex), which gives the
sources. Every figure is a **development result**: measured on opened data, mostly by the author of the idea alone. `a / b / c` are the reads needed to reach the gaps
1e-2 / 1e-3 / 1e-6, divided by those of RampSAGA without the idea (below 1, the idea reads less); first on 32 subsamples of 500 to 4,000 rows, then on 17 full tables, ridge 1/n.
Differences below 3 % are not decided by such runs.

## Kept, now part of Ramp

| idea | what was found |
|---|---|
| Keep the last residual of each row, take implicit steps, let the step grow from pass to pass | the core of RampSAGA; reads to 1e-2 / 1e-3 against Adam 0.59 / 0.27 and 0.54 / 0.37 |
| After the drift, each row corrects its own entry by less than the drift | 0.95 / 0.89 / 0.82 and 1.01 / 0.94 / 0.80 |
| Let each row come back at regular times instead of drawing a new order for each pass | 0.97 / 0.92 / 0.91 and 0.97 / 0.97 / 0.96 |
| First step = distance travelled over the size of the gradients | against a constant step: 0.90 / 0.93 / 0.96 and 0.67 / 0.85 / 0.86 |
| A quadratic model of each row, made where its own step ends (no step size) | two classes, few columns: about half the reads and half the time; with 68 columns or more, twice the time |

## Fewer reads, but slower in seconds or not safe

| idea | what was found |
|---|---|
| A matrix in place of the scales of the columns | 0.88 / 0.89 / 0.86 and 0.89 / 0.78 / 0.73; no time gained beyond about 20 columns (an estimate) |
| Correct the stored slope of a row by its first-order change between two visits | 0.65 / 0.60 / 0.45 and 0.76 / 0.65 / 0.56; time 2.1 / 2.0 / 1.7 |
| Eight blocks a pass, each time to the minimum of all the quadratic models | 0.78 / 0.68 / 0.45 and 0.97 / 0.84 / 0.56; time 10.9 / 10.0 / 7.2 |
| 128 rows side by side for several cores, one matrix per class against the overshoot | 0.87 / 0.85 / 0.76 and 0.88 / 0.86 / 0.86, but it loses 24 runs of 100 on hard made-up tables |
| First pass: slope of a row at the running average of the points | 0.94 / 0.98 / 0.99 and 0.94 / 0.89 / 0.92; that pass takes 1.3 to 2 times longer |

## No gain, or too small a gain

| idea | what was found |
|---|---|
| Rescale the returned weights class by class with scores already computed | three classes or more 0.93 / 0.94 / 0.97 on small tables, nothing on full ones; found after the rules were closed: **still open** |
| Let a program change the formulas at random and keep the best (104,934 formulas) | three changes survive, 0.93 / 0.93 / 0.94; in time 0.94 / 0.98 / 0.97 |
| At the end of a pass, move further along the last displacements | 0.97 / 0.96 / 0.94 at best; with a ridge a hundred times smaller 0.91 / 0.87 / 0.87, worse on 7 tables of 32 |
| A velocity with a friction measured on the run | 0.97 / 0.97 / 0.98; small ridge 0.86 / 0.79 / 0.73 on small tables with three classes or more |
| Choose the growth of the step at each pass | within 4 to 7 % of the fixed growth |
| Visit a row when its slope has changed | 1.5 % at best with what can be measured |
| Order the visits so that successive corrections cancel | an ideal order, not computable, saves 5 to 10 %; the best real one nothing |
| Several runs on the same reads, combined | no better than a second average of one run |
| The step of a row in another geometry | 1.00 / 1.04 / 1.00 |
| Alternate short and long steps ("silver" steps) | from pass to pass 1.01 / 1.02 / 1.07; inside a pass 1.00 / 1.11 / 1.23 |

## Fails

| idea | what was found |
|---|---|
| Start with a large ridge and lower it from pass to pass | 1.23 / 1.28 / 2.06 at best: the growing step does this already |
| Approximate message passing | reaches 1e-6 on one problem of ten |
| Pull the point back to an anchor, with restarts (Halpern) | 1.03 / 1.20 / 1.77 |
| A usual momentum: a velocity for each row, or an accelerated method on the dual | the velocity fails on some tables; the dual method needs 2.9 / 6.2 times the reads of Adam |

## Measured with this harness

Reads divided by those of **tuned Adam** (not of RampSAGA) on the 41 development tasks, ten seeds, ridge 1/n. `>`: it does not arrive everywhere, the true median is larger.

| idea | what was found |
|---|---|
| Adam on a table of the last residuals ([ideas/adam_table.py](ideas/adam_table.py)): `why adam` answers "noise in the steep directions", and a table removes that noise | one setting for all tasks >10.5 / >4.5 / neither arrives; step and memory of the squares tuned on each task 3.13 / >2.23 / neither, 2 tasks won and 39 lost at 1e-3. Removing the noise is not enough |

## Before Ramp existed

Reads divided by those of CT-Adam (the matrix method), which led at that time.

| idea | what was found |
|---|---|
| Quadratic model of each row at a point averaged over what is unknown of its score | two classes 0.87 / 0.93 / 0.92; it came back in RampNewton |
| Growing groups of rows, one quadratic model per group | two classes, up to 9 columns 0.39 / 0.56 / 0.82; from 37 columns on, 2.1 / 1.8 / 1.5 |
| With few rows per unknown, start from a least-squares fit | 0.64 / 0.77 / 0.88 in reads, 4 to 6 times the time of Adam (from a model of the arithmetic) |
| The curvature that a row will have on its way, not the present one | 0.89 / 0.87 / 0.86 and 0.96 / 0.97 / 0.95 |
| Choose the rows by class in the first pass, later by their predicted error | 0.97 to 1.14 |
| Newton or quasi-Newton steps with a cheap matrix, on all rows or a growing sample | 1.7 / 2.0 / 3.9 in reads, yet fast in seconds on small tables |

## Where little is left to gain, and where something is

* **The length of the step.** The best of seven steps, chosen at each pass by looking at the objective, saves only 2 to 6 % at 1e-3 and 1e-6.
* **The order of the rows.** 3 to 9 % are taken already; an ideal order would save 4 to 14 % more, and nobody found a real one.
* **A second momentum.** A table with a growing step is already a momentum; adding one saves at most 7 % at the ridge 1/n, up to 27 % at a ridge a hundred times smaller.
* **Curvature.** The four ideas that save 14 to 55 % of the reads at 1e-6 all handle a d x d matrix. The open question is to get their gain at the price of a gradient.
* **The small ridge** (`--lam ill`) and **neural networks** (`lab.py nets`) are the least explored. Three searches on networks were started and their figures were never checked.

## Method files that already exist

`adam/bench/methods/` holds about fifty method files of the study (published ones and ours): they run here as they are, for example `python3 harness/lab.py try nus_saga`. Those of the search
itself, with their notes, are in `adam/dev2/`.
