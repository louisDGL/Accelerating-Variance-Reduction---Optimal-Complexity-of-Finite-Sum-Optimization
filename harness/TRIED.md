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

### Night of 28 December 2026 (development results; files in `ideas/`, records in `results/`)

Reads divided by those of the same code without the idea (`ramp_plain`), or of Ramp as stored when the line says so; 41 development tasks, ten seeds, gaps 1e-2 / 1e-3 / 1e-6.

| idea | what was found |
|---|---|
| Correct each row's stored residual by its first-order change, along r directions only (low-rank tracking of the curvature) | the top 8 directions of the Hessian at the optimum hold 46 to 97 % of its trace on six tasks; along Ramp's path a full first-order prediction explains 10 to 90 % of the staleness of the table, the top 8 directions about half of that, the last displacements 2 to 25 %; with exact curvature the extra arithmetic is +26 / +60 / +160 % at r = 2 / 4 / 8 (two classes, 40 columns, an estimate). Stopped: no cheap form keeps the gain. Not run through `score` |
| Make Ramp faster to 1e-3 in seconds on the easy tasks | there Ramp reads at most a quarter of a pass more than tuned Adam, often less; a pass costs 1.25 to 5.6 times a pass of Adam in compiled code, the first one 1.4 to 3 times a later one, and allocating fresh tables at each run costs up to a third of the time to 1e-3 on the largest easy tasks (a shared machine: ratios only). 19 changes of the rules: the best saves about 5 %. The loss is in the cost of a read, not in the rules |
| Solve the step of a whole group of rows exactly (prox of the group, Gram matrix in Ramp's metric, Newton on m(K-1) unknowns) ([ideas/blocks_exact.py](ideas/blocks_exact.py)) | no overshoot any more with large groups, where Ramp's own row step fails (groups of 128: 7.5 / 8.4 / 10.6 with fewer arrivals); but as many visits as Ramp, so twice its reads with the Gram matrix: 1.98 / 2.00 / 1.91, 41 tasks lost of 41. On made-up problems of high conditioning, about half the visits. Fails |
| At the end of each pass, move half a pass further along the last displacement when the last two agree and the table's gradient says it descends; when they disagree, halve the counter that makes the step grow ([ideas/smallridge_mr.py](ideas/smallridge_mr.py)) | against `ramp_plain`, which reproduces Ramp where Ramp is RampSAGA: ridge 1e-2/n 0.903 at 1e-3 and below 0.903 at 1e-6; ridge 1/n 1.00 and 0.911; the same without the eight tasks that chose the factor 0.5, and 0.3 or 0.7 give about the same. A contradictor found: the gain at 1e-3 is matched by a larger growth of the step alone (0.5 instead of 1/3); the restart does almost nothing, the extrapolation brings the gain; at 1e-6 the gain stands at both ridges, also on Fashion-MNIST and on 48 hostile made-up problems (no divergence; median 0.81). In the way it would be used (RampNewton where its rule says so) against Ramp as stored: 0.937 / 0.945 at 1e-3 / 1e-6 for the ridge 1e-2/n, 0.996 / 0.96 for 1/n. In compiled code (16 tasks, ratios of seconds): 0.98 / 0.92 for the ridge 1/n, 0.93 / 0.87 for 1e-2/n, about 1 % of extra arithmetic; it does not change the loss to tuned Adam at 1e-3. With the growth chosen leaving one task out (RampSAGA on all 41 tasks), the gain at 1e-6 stays (0.91 at the ridge 1/n, below 0.91 at 1e-2/n). Inside Ramp's own switch ([ideas/ramp_mr.py](ideas/ramp_mr.py), with [methods/ramp_newton.py](methods/ramp_newton.py) on the tasks of RampNewton): 0.96 of the reads of Ramp as stored to 1e-6 at the ridge 1/n (26 won, 3 lost, 12 tied). **Question 1 to the guard (29 December, 02:45): does it read less than Ramp at 1e-6 on tasks it has never seen? YES** (level 0.025). Its safety profile (new seeds 20-29, made-up problems): the gain repeats on new seeds (0.925 and 0.909 at 1e-6), but every tail loss comes from the restart (halving the growth counter): cylinder-bands at 1e-2/n 88 passes against 65.5, a made-up problem with a few long rows stalls near 4.5e-3 (1 run of 10 reaches 1e-3, 10 of 10 without the change), conditioning 1e8: 5 of 10 runs reach 1e-2 against 10 of 10; the jump alone has none of these failures but gains less (0.963 and 0.947). A floor on the restart (the growth counter never below half the pass count; [ideas/trap_mr.py](ideas/trap_mr.py), designed on seeds 10-19 and made-up problems, then checked unchanged on seeds 20-29): 0.857 and 0.925 of the reads of the same program without the change at 1e-6 (worst task 1.03 and 1.00, against 1.32 for ramp_mr), and the trap problem reaches 1e-3 in 10 runs of 10; it gives up ramp_mr's rescue of kc2 at the ridge 1e-2/n (2 runs of 10 reach 1e-6, against 10 for ramp_mr and 0 for Ramp), and the tails of the extra step itself on long-row made-up problems remain. A candidate for a next version at tight gaps; not a result for a paper before a final test |
| Other convex losses of a linear model with the same ingredients, only the row step changed (Poisson, Huber, squared hinge, logistic with an l1 penalty; ten binary tasks with at most 1,234 rows; made-up targets for Poisson and Huber) | median reads over those of the best of SAGA, Point-SAGA and L-BFGS, each tuned on each task and gap, at 1e-3 / 1e-6: squared hinge 0.53 / 0.54, Huber 0.54 / 0.65, Poisson 0.49 / 0.48 (logistic, for comparison, 0.53 / 0.40). But the growing step makes Poisson diverge on 4 seeds of 10 on one task, and with an l1 penalty the method reaches 1e-6 on no task (a bias from the rank-one part of the metric, then a stall near 1e-4). These figures are with the growth fixed at 1/3; chosen per task among seven values they are 0.50 / 0.47, 0.50 / 0.58 and 0.41 / 0.42 |
| Make the compiled code cheaper per read without changing a single iterate (a table not written in the first pass, rows fetched ahead, two loops fused; RampNewton only) | iterates equal bit for bit on the 41 development tasks; 0.57 and 0.76 of the time to 1e-3 on the two large two-class tasks (bank-marketing, electricity), unchanged within 2 % elsewhere; thresholds of 2 and 4 MB chosen on these tasks. Estimated effect on the lost test in seconds at 1e-3: about one task more, not four. RampSAGA, where 11 of the 18 losses are, has no such saving left |
| An l1 penalty done right (logistic, two classes): an exact proximal step in the diagonal metric, and rows that move only the coordinates of the current support | the earlier stall was a bias (the threshold after the implicit ridge step inflates the penalty by 1.5 to 3 %). With both changes, against prox-SAGA, FISTA and L-BFGS-B each tuned on each task and gap, medians of the reads at 1e-6 of 0.41 / 0.51 / 0.80 for three sizes of the penalty (14 tasks, all arrive), 0.55 and 1.12 on three tasks not used before. Designed on the same 14 tasks: development results. Without the second change: 0.74 / 1.16 / 2.84. A contradictor (wider grids for the rivals, a counting error corrected that had favoured them) left these medians unchanged, except at the largest penalty, where supports of one or two coordinates let a large-step FISTA win; with more than two classes the variant loses (1.41 and 2.30) until each class moves only its own non-zero entries: then 0.43 and 0.56 at 1e-6 on five tasks, 0.52 and 0.57 on four new ones (three seeds). Then against coordinate descent (LIBLINEAR's CDN and newGLMNET with shrinking, the better of seven settings per task and gap; reads counted in favour of CD): medians at 1e-3 / 1e-6 of 0.53 / 0.37, 0.70 / 0.51 and 1.26 / 1.94 for the three penalties; with an exact-Hessian proximal Newton method among the rivals, 0.64 / 0.93, 0.83 / 1.18 and 1.26 / 1.94. Coordinate descent wins where the solution has few, weakly correlated coordinates; it loses on strongly correlated columns. A hybrid (the row variant until its support settles, then coordinate descent on that support, and back to rows if it stalls) never beats the best rival in median (0.93, 1.15, 1.26 at 1e-6 for the best of four switches, designed after seeing the 14 tasks; 1.08, 1.19, 1.44 for the switch fixed before the runs): coordinate descent from zero reaches 1e-6 in about 2.25 passes where the support is small, while the rows need 2 to 3 passes to settle it. **Fails as a general claim**: at most a claim for small penalties at loose gaps (0.64 of the best of all rivals at 1e-3, 13 of 14 tasks), in reads only (in numpy CPU coordinate descent is far ahead). The harness cannot express an l1 penalty yet: files in a private folder. In the same runs, the smooth losses with the growth fixed at 1/3 (not chosen per task): see the line above |
| A safe cap of the growing step, for two failures seen tonight: kc1 stalls at the ridge 1e-2/n, and Poisson regression diverges on one task ([ideas/cap_ramp.py](ideas/cap_ramp.py)) | the cap is never reached in either case (the runs go bad at a fifth of it or less), so no cap helps. On kc1 the cause is the group of eight rows treated side by side: with groups of two, against `ramp_plain`, the same reads at 1e-3 and 0.96 at 1e-6 at both ridges (29 tasks won, 0 to 3 lost), and 1e-6 is reached on kc1, jm1, pc1 and kc2 at the small ridge; a pass costs 2.3 to 3.5 times more in numpy, not timed in compiled code. For Poisson nothing tried among 20 variants is safe at no cost; a guard on the change of the table is safe and reads three times more. Then a limit per row ([ideas/pois_dc.py](ideas/pois_dc.py)): at a visit, the stored residual of a row changes by at most what moves the row's own score by `dc` over its next interval, the row's own step unchanged (the optimum is unchanged; the curvature of e^z grows like e^z along the score, so without the limit one row's change can push the scores of the rows it overlaps without bound). On the failing task: 9 of 40 seeds diverge without it, 0 of 40 with dc = 4 or 8; the other nine Poisson tasks are unchanged (0.96 to 1.00), Poisson against the best tuned rival 0.49 / 0.48; with dc = 8 the smooth losses are unchanged at 1e-3 on all 30 task-loss pairs and within 0.94 to 1.05 at 1e-6. On the 41 softmax dev tasks it ties `ramp_plain` on 39, but on cnae-9 (sparse rows, nine classes) it reads 2.53 times as much to 1e-3 and 1.89 times to 1e-6: the limit must not be applied as it is to softmax. The cause is the unit of the score: on nearly separable data the limit cuts confident rows whose curvature is tiny. Applied only to losses whose curvature has no bound (Poisson among those tried; [ideas/pois2_dc.py](ideas/pois2_dc.py)), it leaves softmax as it was (41 of 41 tied, by construction) and keeps 0 of 40 divergences on the failing Poisson task. A version without such a declaration, firing on rows whose step times curvature exceeds 1, still reads 1.07 times as much on cnae-9 at 1e-6. dc = 8 was chosen on two tasks (several losses on each); no proof of contraction; one failing task only, made-up targets. **Open, promising** |
| RampNewton for more than two classes: quadratic row models with the curvature of the softmax, d(K-1) unknowns, rows in blocks ([ideas/newtonk_d.py](ideas/newtonk_d.py)) | on 9 development tasks with more than two classes, 0.39 (ridge 1/n) and 0.24 (1e-2/n) of the reads of Ramp to 1e-6, all 9 won; about 5 times fewer reads than tuned Adam at 1e-3; but it needs 1.24 and 1.6 times the reads of the best published method to 1e-6, mostly Laplace propagation, and the arithmetic pays only while (K-1) d is at most about 75. The divergence of three runs of ten on one task at the small ridge had three causes, each fixed with a reason ([ideas/newtonk2_b.py](ideas/newtonk2_b.py): the row equation solved as a convex problem, the cavity variance capped as for two classes, a test of the kept matrices along every class direction): no failure left, the same reads elsewhere. In compiled code it is 6 to 300 times slower than Ramp: on jungle_chess, the worst loss of the final test in seconds, a visit costs about 250 ns against 20 to 26 for Ramp, and a bound shows that no such method can beat tuned Adam there at 1e-3. Fails in seconds |
| Keep groups of eight rows, but shorten the move of a group whose own measured overlap is far above the damping, and leave such groups out of the mean that sets the damping ([ideas/group8_ramp.py](ideas/group8_ramp.py), safe=2 bx=1) | at the ridge 1e-2/n it removes the stall of kc1 and reaches 1e-6 on kc1, jm1, pc1 and kc2 where `ramp_plain` never does (25 won, 1 lost, 15 tied at 1e-6), as groups of two do, at a quarter of their numpy cost per pass; at the ridge 1/n groups of two are better. With the end-of-pass extrapolation added: 0.861 and 0.903 of the reads of `ramp_plain` at 1e-6 for the two ridges. Inside Ramp's switch ([ideas/ramp_mr2.py](ideas/ramp_mr2.py)) it cannot be told from the extrapolation alone at the ridge 1/n (6 won, 3 lost, 32 tied), because kc1, jm1 and pc1 run RampNewton there. Compiled, it gives the same reads, but the extra sweep over each group costs 8 to 16 percent per pass with two classes (1 percent with more): seconds over Ramp on 16 dev tasks 1.06 to 1.10, and with the extrapolation 0.93 to 1.09 against 0.83 to 0.98 for the extrapolation alone. **Fails in seconds** unless its cost is paid only by the groups it shortens |
| The rule of the visits (rows come back at regular times) in the form "one row at a time" | a model of the iteration on three least-squares rows grows at large conditioning; the real code, logistic and softmax, sparse form, 3404 runs: no failure. The dense form with groups of 8 does fail on tiny made-up problems (12 to 18 rows, conditioning 1e4 and more), with the rule of the visits and sometimes with a random order too |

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
