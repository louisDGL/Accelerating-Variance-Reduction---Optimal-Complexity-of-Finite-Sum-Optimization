# The final test on recognized benchmarks

Draft 4, 26 December 2026 (the time that counts is that of the commit). Draft 1 was rewritten after two hostile readings; draft 3 followed a third one
and a change of the leading method; draft 4 gives this method a second form for problems with few unknowns. Section 12 lists the objections and
what was done with each, Section 13 what changed from draft to draft. In force once Amendment 10 of the protocol gives its hash, which happens before the methods are frozen and before any fresh file is
downloaded. Sources of the facts: `adam/dev2/recognized/` (seven notes, each with a list of what was not checked).

## 0. Overview

1. **Question.** On problems that other people chose, does the frozen method, with its default rule and no tuning, reach a given precision
   (a) by reading the data fewer times than a heavily tuned Adam, (b) in less time? Two costs, both primary: **reads of the data** and
   **seconds**. A third figure, the arithmetic, is printed next to every count of reads, because one read of our method costs more operations
   than one read of Adam.
   **The method.** Two methods of the study are frozen. *Our method*, below, is **Ramp** (`grit` in the programs, its working name: a training method for
   LoRA already has that name). It keeps one model of the loss of every training row, made at the last visit of that row, and it takes the slope of a row at the point
   where the step of this row ends. It has two forms. **RampSAGA**, for any number of unknowns: one *linear* model per row (its last residual), a step that grows from
   pass to pass, visits that are more frequent for the rows of larger curvature, no matrix. **RampNewton**, for few unknowns: one *quadratic* model per row (its last
   residual and its curvature); the weights are the minimizer of the sum of the models, and there is no step at all. A formula of the sizes alone chooses the form
   before the run (Section 2). It is not a variant of Adam (label `other` of Amendment 5). With one row at a time and a constant step the first form is a published
   method (Point-SAGA, 2016, and its variant with a ridge of 2020), and row by row the second one is Laplace propagation (2003) with one row per factor: these relatives are in the comparison
   (Section 8). The **matrix method** (`ct_adam12`, label `other`, corrected from `strict` by Amendment 10) is the one that rule A9.3 of the protocol designates. It is run on the same tasks, and the same
   counts are printed for it under its own name.
2. **What decides.** The 64 tasks of the OpenML-CC18 suite that the study has not opened, and four tests (gaps 1e-3 and 1e-6, reads and
   seconds) of Ramp against Adam. The matrix method takes the same four tests under its own name; since eight tests are then made, the
   pass mark is the one of eight tests, for both. Neither the other suites, nor the matrix method, nor one form of Ramp taken alone can rescue a failed test;
   they are reported whatever they show.
3. **Adam gets the advantages listed in Section 4**, among them a choice of step, schedule and batch for every task, gap and cost. The method
   gets none.
4. **What the test cannot say.** Every problem is a softmax loss on a model linear in its parameters, with a ridge. Neural networks are
   outside. CC18 is a recognized choice of data, made for classifiers; the objective, the precision and the costs are ours. The suites that were
   made to compare optimizers are B, F and G.

## 1. The suites

| Suite | Why it is recognized | Problems | Fresh data | Setting |
|---|---|---|---|---|
| A. OpenML-CC18 (decides) | 72 classification tasks selected by written rules (Bischl et al., NeurIPS 2021) | 64: all but the 8 whose raw data the study has opened | all | ours (Section 2) |
| B. PROMISE | logistic part of the testbed of Frangella, Rathore, Zhao, Udell; curves of every run published | 31 of 34 (`epsilon`, `HIGGS`, `SUSY` are too large for our disk or memory), from 16 sources | 7: german.numer, gisette, madelon, splice, sonar, svmguide3, webspam | theirs |
| C. Adam's own paper | Kingma and Ba, Section 6.1: word counts of IMDB reviews (MNIST, the other one, is opened: shown as development data) | 1, in two versions | yes | theirs without the 50 % dropout: an adaptation |
| D. SentEval | toolkit for sentence vectors (Conneau and Kiela); its default classifier is a softmax regression trained by Adam | 16 tasks | yes | the training problems of its classifier, not its scores |
| E. List of Amendment 8 | announced before; not a recognized suite | 9 | yes | registered |
| F. Benchopt, L2 logistic regression | benchmark of solvers judged in seconds (Moreau et al., NeurIPS 2022); Adam is not in it, and we expect to look worse there | adult, ijcnn1, madelon, news20.binary, rcv1 at three ridges, raw and scaled (criteo is too large) | madelon | theirs |
| G. The 12 LIBSVM problems of D-Adaptation, used again by Schedule-Free | published comparison of optimizers with tuned Adam on this very loss | 11: all but `aloi` (1,000 classes, that is 499,500 pairs) | 7: dna, glass, iris, smallnorb, vehicle, vowel, wine | theirs, and a variant with our ridge |

- No task is chosen by hand, and Ramp runs on all 64. A task that it could not finish within the limits of Section 10 **counts as a
  loss** in the tests concerned. The matrix method may be too expensive on `CIFAR_10` and `Devnagari-Script`, because its matrices grow like `d^2`
  per pair of classes; the same rule holds for its own counts.
- The sizes of all the tasks were known while the methods were being designed, and they were used. The blocks of eight rows were chosen on opened data with 500 to
  4,000 rows, because most fresh tasks have such sizes. The switch between the two forms was placed on times measured on opened tables and on made-up tables that have
  the sizes of the fresh tasks; it is a formula of the sizes, not a list of tasks. Eleven tasks have `D = (K-1) d > 1024`; the verdict is also printed without them.
- The same raw data may appear in several tasks: the 64 tasks come from 53 families (six descriptions of the same digits, six tables of
  software defects, `splice` and `dna`).
- Opened problems of B, F and G are printed apart, as development data.

## 2. Suite A in detail

- **Source.** The file of the dataset version attached to the task (study 99); its checksum is compared with the one OpenML gives. If the file cannot be read or has another checksum, the second
  copy of OpenML (parquet) is taken; no checksum is published for it, so its columns, types, missing entries, rows and classes are compared with the metadata, and the tasks read in this way are listed. Target: that
  of the task. Columns marked "ignore" or "row identifier" are dropped. Type of a column: as declared. Rows: those marked TRAIN in the
  official split (repeat 0, fold 0), in increasing order; the held-out tenth serves only for Section 9.
- **Columns**, in this order, all statistics on the training rows only. (1) Numeric: dropped if empty; missing values replaced by the mean.
  (2) Symbolic: one 0/1 column per category present, a missing entry being one more category. (3) Every column of (1) and (2), 0/1 columns included: dropped if constant;
  centred; divided by its standard deviation (divisor `n`). A rare category thus gives a column with a few very large entries (up to 66 on an opened task); the development data were
  prepared in the same way. (4) A last column of ones, penalized like the others. Labels numbered in the sorted order of their names; a class that has no training row stops the program, and the
  task is then reported as not run.
- **Why.** Centring and scaling is common practice and lowers the condition number on most development datasets, which helps Adam; it also
  removes a known failure of our method, on uncentred features. The four counts are therefore repeated with the registered scaling of the
  study (each column divided by its root mean square, no centring, no column of ones) and with the smaller ridge `1e-2/n`. If a verdict
  changes there, the conclusion says "with centred columns" or "with ridge 1/n".
- **Ridge** `lam = 1/n` for all: for more than two classes this is the default of scikit-learn (`C = 1`, version 1.6); for two classes that
  default would be `2/n`.
- **The switch.** RampNewton if the problem has two classes, the rows are given in full, `n >= d^2` and `d <= 100` (`n` training rows, `d` columns with the column of ones); RampSAGA in every other case. It gives the quadratic form to 18 of the 64 tasks. The same form is used for reads and for seconds. The four counts are also printed
  separately for the tasks of each form.
- **Batches.** RampSAGA treats eight rows side by side, each with its own implicit step, and moves along the mean of the stored gradients once every eight visits
  (sixteen for more than two classes). RampNewton solves for the weights once per block of rows; in the first pass a block has a quarter of the number of rows read so far (at least 64 rows or one per unknown, at most a tenth of
  the table), later there are five blocks per pass. Both are part of the rules, the same for reads and for seconds. The matrix method uses its
  default formula of the sizes. Adam: Section 4. Published stochastic methods (Section 8): one row, eight rows and 128 rows, tuned like their
  other settings.

## 3. The other suites

- **B.** The data are rebuilt with the calls of the authors' code, in their order: seeds 2468 and 1234; split 80/20 when there is no test file;
  rows of unit norm *before* the random features; their Gaussian matrix divided by `sqrt(m)`; file `ijcnn1.tr`; the two damaged lines of
  `webspam` repaired as they do. Ridge `nu = 1e-2/n`, second table `1e-1/n` (for our two-class softmax `lam = 2 nu`), batch 256, start at 0,
  absolute gap 1e-4, 200 passes; our relative targets are added. No test: shares of problems solved against reads and seconds, for the 7
  fresh and the 24 opened problems separately, and by source.
- **C.** 25,000 training reviews, counts of the 10,000 most frequent words, `lam = 1/n`, batch 128. Second version: presence instead of counts.
- **D.** MR, CR, SUBJ, MPQA (all rows), SST-2, SST-5, TREC (training file), and the probing tasks Length, Depth, TopConstituents, BigramShift,
  Tense, SubjNumber, ObjNumber, OddManOut, CoordinationInversion (100,000 training rows). Features: mean of the `crawl-300d-2M` vectors of the
  words found. Column of ones, mean loss, penalty on all weights, start at 0, batch 64, ridge 1e-5 (the toolkit's 1e-4, 1e-3, 1e-2 if time
  allows). Its default Adam (step 1e-3, constant) is printed next to the tuned one. WordContent (1,000 classes) and sentence pairs are left out.
- **E.** As registered in Amendment 8.
- **F.** `lam = 0.2/n, 2/n, 20/n` for our two-class softmax, no intercept, raw and scaled columns; seconds to 1e-4, 1e-6 and 1e-10 of the
  optimal value, against the solvers of scikit-learn on the same core.
- **G.** Batch 16, 100 passes, final training accuracy, no ridge for Adam; our method needs a ridge and is run with `lam = 1/n`; both are also
  compared on the gap of the problem with this ridge.

## 4. What Adam gets

One fresh permutation per pass, bias correction, the exact gradient of the ridge. "Adam" below is the update of its paper **or its Nesterov form**
(NAdam), whichever is better on the tuning seeds of the task. On 30 subsamples of opened tasks the Nesterov form is chosen for 22, 23 and 1 of the 30, 30 and
16 cells where Adam arrives at 1e-2, 1e-3 and 1e-6. The number of tasks where it is chosen is printed.

1. **Stage 1.** 13 steps from 1e-4 to 3 (ratio 2.36). 17 schedules: constant, `1/sqrt(t)` (the one of Adam's paper), exponential (factor per
   pass 0.5, 0.75, 0.9, 0.95, 0.98), cosine to zero and linear to zero (horizons 3, 10, 30, 60, 100 passes). Batches 8 (tasks below 5,000 rows only; on the others it comes with the draws and with stage 2), 32, 128, 512, 2048, each
   replaced by `n` if larger; in the other suites the batch of the source replaces 128. That is up to 1,105 configurations, with
   `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`; the grid is run again in the Nesterov form at batches 8, 32 and the batch of the source. Then three sets of random draws: 75 from the published laws of Schmidt, Schneider and Hennig (ICML 2021,
   Table 4), which give the price of a random search; and up to 3,000 (3,000, 1,500, 500 or 150, by the size of the task) from wider laws, half of them in the Nesterov form, where the batch goes
   from one row to all the rows, `beta1` and `beta2` down to 0, `eps` up to 1 and the average over 1/4 to 16 passes, with a warm-up of 1/20 to 5 passes in three draws of ten; and up to 1,000 more (1,000, 500, 200 or 50) with all the rows in one batch. Seeds 0 and 1. For every run the gap is
   recorded for the last iterate and for an exponential average of the iterates (time constant one pass, bias-corrected).
2. **Stage 2**, for each task, gap and cost: seeds 2 to 6 are added for the 20 best. Then, one to five times (by the size of the task; up to ten for a gap that is
   nearly reached), all the neighbours of the best ones are tried: step, warm-up, `beta1`, `beta2`, `eps`, batch, length of the average, schedule and its
   parameter, a batch that doubles every 1, 2 or 4 passes, the Nesterov form; and random moves of everything at once around them. The configurations with all the rows in one batch and
   the others are searched apart. The candidates are ranked by their median over seeds 0 to 6; the first 5 to 20 of each ranking are then run on twenty other seeds (20 to 39), and the
   smallest median among those that arrive with at least 16 of them is chosen, a configuration found for a tighter gap being allowed to win at a larger one. If the chosen step is at an edge of the grid, three more values are tried on that side, at most twice. The number of tasks where a
   choice ends at an edge is reported for every axis. On 28 subsamples of opened tasks (500 to 4,000 rows) an earlier version of this search lowered the reads of the grid
   alone by 15 to 22 % at 1e-2 and 1e-3; the present one lowers them again by 3, 6 and 6 % at 1e-2, 1e-3 and 1e-6 (30 subsamples), and the seconds by 20, 27 and 33 %, faster code included.
   The three largest tasks (Devnagari-Script, CIFAR_10, Fashion-MNIST) get the smallest search; this is said wherever they are counted.
3. **Report**: ten other seeds (10 to 19). Printed next to it: the best, on these reporting seeds, of the five best of stage 2 (a bound that
   favours Adam).
4. **Longer runs for the seconds.** A limit in passes would stop Adam before it has used the time that our method uses. So for this cost Adam
   runs until the larger of 100 passes and 6 times the median time of our method to 1e-6, at most 3,000 passes: the 20 best configurations
   are continued, and long ones are added (5 steps around the best, cosine and linear, horizons 300, 1,000, 3,000 passes, and 30 to 300 random draws with such horizons). **When Adam does not reach a gap, this counts
   as our win in seconds only if its timed runs lasted at least 5 times the median time of our method to 1e-6** (to 1e-3 if our method misses 1e-6), whatever ended them; otherwise the task is "undecided in seconds", which is not a win.
5. Printed as well: Adam with its default step 1e-3, constant.
6. **How good is this tuning?** An agent without part in it searched again on ten opened subsamples (500 to 3,000 rows), with 6,000 to 950,000 runs for each gap and evolution from its own draws and from the choices of the
   version of 25 December. At 1e-3 it needed 6 % fewer reads (median; from 3 % more to 13 % fewer); at 1e-6, 10 to 28 % fewer on six subsamples, and on two others it arrived (89 and 94.5 reads) where the version of 25 December
   did not within 100. It used values outside the menu of that version (`eps` above 0.1, averages over 9 to 16 passes, other warm-ups): the menu above now contains them. On the twenty subsamples of the validation (A10.9) the new menu gives Adam the same number of reads at 1e-3 (median ratio 1.00), 8 % fewer at 1e-6 on the seven where both menus arrive, and two more arrivals there. Because no search is complete, **the four counts are printed again with every cost of Adam lowered by 10 % and by
   20 %**.

Known to exist and not given: second-order corrections of Adam (they are other methods; some are in the second comparison), and the fixed metric that our
method reads from the data. This last one is a choice that favours us, so **the four counts are made a second time against Adam in that metric**
(Section 8.5; the statistics of the metric are not charged to Adam; the three largest tasks are left out of this second count because of the cost of the search); if a verdict changes,
the sentence of Section 6 says "against Adam on the columns as given".

## 5. Costs

- **Reads of the data**: rows whose gradient is computed, divided by `n`, plus matrix passes (rows read outside their visit to form the products of their columns), plus
  every other look at a row (rows read in advance, norms of the rows, statistics of the columns, recomputed means). A quantity computed from a row while this row
  is being visited costs nothing more; the same quantity computed at any other time costs the read of that row, for every method. So RampNewton, which forms the products of the columns of a row during its visit, pays them in arithmetic and in seconds, not in reads,
  while the matrix method, which forms them apart, pays a read. **Because this rule favours RampNewton, the count of reads is made a second time with one more read for each such row** (its reads to 1e-3 then grow by a fifth to six tenths on four opened subsamples). The residual of a row computed again at
  another point is another read, even if the row has stayed in memory: the inner iterations of a method that solves a problem on a block of rows are all counted. A check written
  by an agent without part in the design runs both methods on data that can only be read through a counter. The words "work", "cheaper" and "more
  efficient" are not used for this count. A run fails after 100 passes.
- **Arithmetic**: all multiplications (products with rows, every back-projection, matrices of products of columns, products and solves with
  matrices in memory, factorizations, updates), counted by the code of both methods. It has its own column and its own count of wins in the main table.
- **Seconds**: **the compiled code decides**: same language, compiler and linear algebra library for both methods, one thread; Adam's code may use every instruction of the processor (`-march=native`), ours those of AVX2 (`-march=haswell`). Adam's
  code is read by an agent who did not write our method, and any faster correct version proposed before the freeze is taken. The machine runs
  nothing else, one fixed core; one run to warm up, discarded; then every reporting seed, methods in random order, each repeated at least three
  times and until 0.2 s are reached; median of the repetitions, then of the seeds. A run longer than one second is timed once per seed; above 20 s three seeds are timed, above 100 s one, and the ten seeds of the counted runs decide
  whether the method arrives. A line of timings is made again only if its machine was disturbed or its job was cut: the last undisturbed line counts, and the tasks timed more than once are listed. Setting up counts, evaluating the objective does not.
  Adam's configuration for this cost is chosen by passes times the seconds per pass of its batch size, measured alone. **Two times
  within 10 % are a tie.** Every sentence on seconds begins with "in compiled code". For both methods the compiled code also gives the reads, and a second, slower
  program written from the definition (`grit_ref`, `ct_adam12r`) is run on three seeds per task to check them; for the matrix method the seconds of this second
  program, in numpy, are printed next to the compiled ones (for RampSAGA they would only time one call of Python per row).
- **Memory** beyond the data, for both methods, on every task.
- **Recording**: at 0.05, 0.1, 0.15 and 0.2 pass, then every quarter of a pass up to 8 passes, every half pass up to 20, then every pass.
- **Gaps** `(F(W) - F*) / (F(0) - F*)`: 1e-2, 1e-3, 1e-6, 1e-9. `F*`: L-BFGS then full Newton steps in double precision until
  `|grad F|^2 / (2 lam) <= 1e-11 (F(0) - F*)`; gaps that are not 100 times above this certificate are not reported; if a run ever finds a lower value,
  `F*` is computed again and all gaps are recalculated from the stored values of `F`. A task without a valid reference at a gap is a tie.

## 6. What decides

Suite A, `lam = 1/n`, centred columns, each registered method with its default rule (for Ramp: the form given by the switch of Section 2) against Adam of Section 4. Value of a method on a task: the median over the
ten reporting seeds of the cost at the first recorded point at or below the gap; a seed that does not arrive is infinite, so at least six must
arrive. Win: strictly smaller (for seconds, by more than 10 %). Both infinite, or equal: tie, not a win.

Four tests for each of the two registered methods: gap 1e-3 or 1e-6, reads or seconds. **A method is said to be better than Adam in a test only if all of
this holds:**

1. at least **44 wins on 64 tasks** (exact two-sided sign test 0.0037, below 5 % divided by eight, that is 0.00625; 43 wins give 0.0081);
2. at least **37 of the 53 families**, the value of a family being the median of the log-ratios of its tasks (exact 0.0055);
3. Wilcoxon signed ranks on the 53 log-ratios, two-sided, below 0.00625 (a failure of one method only gets the largest rank, zeros are removed);
4. median ratio (ours / Adam) at most 0.80.

Same rule with the roles exchanged for "Adam is better". Otherwise: "no difference shown". Printed in the same table: quartiles and worst five
ratios, tasks lost by more than 1.25 and by more than 2, failing seeds of both methods, wins where Adam arrives later and wins where Adam does not
arrive (written "Adam does not arrive on N tasks; our method needs R reads there", never as a ratio), and the count at the gap 1e-2. We expect Adam to miss 1e-6
within its limits on most tasks: it did on most development problems. Any method that converges linearly wins that comparison, so the two tests at 1e-6 are
printed next to the count against the best standard solver at 1e-6, which is the informative one.

**What will be written.**

| Result | Sentence |
|---|---|
| all four tests | "more efficient than tuned Adam on this suite" |
| reads only, both gaps | "reads the data fewer times than tuned Adam, with more (or less) arithmetic on N of 64 tasks, and is not faster" |
| seconds at one gap only | "faster than tuned Adam to a gap of ...; at this gap a standard solver (L-BFGS, Newton, SAGA) is faster than our method on N of 64 tasks", in the same sentence |
| any claim in seconds | the sentence begins with "in compiled code"; for the matrix method it also gives the count in numpy if the winner is not the same |
| none | "no difference shown" or "Adam is better" |

Every sentence names the gap, the cost, the ridge and the class (softmax regression, linear in its parameters). The abstract gives the four
counts whatever they are.

## 7. Specific cases, declared in advance

Two groupings, computed without running Adam or our method: the **rows per unknown** `n/D`, below 10, 10 to 100, above 100 (24, 29 and 11 tasks),
and the **difficulty**, number of iterations of L-BFGS to 1e-6 (up to 20, 21 to 60, more). Our method is said to be better in a group only if the sign test inside the group passes Holm's correction over
all the combinations of group, gap and cost (24) at 5 %. The rest is described, not claimed: number of rows, two classes or more, sparse or dense over all suites.

**The two forms of Ramp.** The four counts are printed for the 18 tasks of the quadratic form and for the others, as a description; no test is made on them.

For every task: the **break-even cost of a row**, (seconds of our method - seconds of Adam) / (rows read by Adam - rows read by our method). If
fetching a row costs more than this, our method is the faster one. The share of tasks where it is below 1, 10 and 100 microseconds is printed.

## 8. Other comparisons, never the headline

1. **Untuned against untuned**: Adam with one configuration for all the tasks, chosen on the 13 development datasets for each gap and cost before
   the test, against our default.
2. **Price of tuning**: number of random trials (from the 75 draws) that Adam needs before its expected best equals our default run, and total
   reads and seconds with these trials.
3. **Standard solvers**, in the same jobs as the timings: scikit-learn 1.6.1 with lbfgs, newton-cg and saga, and newton-cholesky and liblinear for two
   classes; time to a gap read on calls with increasing iteration limits. Next to them, **on every task**, our own compiled versions of L-BFGS, Newton and trust-region
   Newton, written with the same care as the code of our method (`adam/dev2/round9/solvers.md`), because the calls of a library carry
   costs that have nothing to do with the solver. On problems with few rows and few unknowns they are the natural competitors of RampNewton in seconds. The main table has four columns in seconds: ours, tuned Adam, best standard solver, best
   published method.
4. **Published methods**, tuned with the procedure of the study. The nearest relatives of RampSAGA come first, compiled, one row and eight
   rows at a time, with and without the column scales of our method: Point-SAGA, BS-Point-SAGA (Zhou, So, Cheng 2020: the same splitting as RampSAGA, one constant step), the stochastic
   primal-dual method SPDHG, SAGA, SAG with line search, SVRG, Katyusha, dual coordinate ascent (`adam/dev2/round9/published_rows.md`). **Point-SAGA, SPDHG, dual coordinate ascent and
   SAGA, tuned per task, stand in the main table next to Adam**: RampSAGA is Point-SAGA at its core, and on development problems Point-SAGA and BS-Point-SAGA with one fresh permutation per
   pass and the best constant step per problem also read less than tuned Adam. What the rules of our method add is measured there. The relatives of RampNewton: Laplace propagation row by row and
   by chunks of rows (every inner iteration on a chunk counted as a read of its rows, the size of the chunk tuned), the incremental Newton method NIM, and the online Newton step in one
   pass (`adam/dev2/round17/rivals.md`). In numpy: L-BFGS, Newton with the exact matrix, subsampled
   Newton-CG, subsampled Newton with unit step, TRON, incremental Newton (NIM), SketchySAGA (two preconditioners), SOAP, Shampoo, Sophia,
   AdaHessian, schedule-free Adam, Prodigy, Adan, MARS.
5. **Adam with the same information.** Tuned Adam on the variables of the fixed metric of RampSAGA (column scales and mean direction, computed from
   all the rows and not charged). It shows which part of a gain comes from these statistics of the data, and which part from the table and the steps. On twelve
   development problems the metric lowered Adam's reads by a factor 0.72 at 1e-2 and 0.84 at 1e-3.
6. **The first form alone.** RampSAGA alone on the tasks that the switch gives to RampNewton, in reads and in seconds: what the second form adds. No verdict is drawn from it. RampNewton exists for two classes
   only; it is not run on the other tasks.
7. **The matrix method** next to Ramp: the same four counts against Adam, and the count between the two. For this list the abstract gives, at 1e-3 and 1e-6 and in both
   costs, on how many tasks our method is first and the median ratio to the best other method (an oracle: no single method does it). "State of
   the art" is not written unless this median is below 1 in seconds. Performance profiles (Dolan and More).

## 9. Usefulness

Accuracy and loss on the held-out rows along the runs. Printed: seconds until the held-out accuracy stops changing (within 0.5 point of its final
value for good) for default Adam, tuned Adam, L-BFGS and our method. The study's own audit found that the sampling error of the training loss is
above 1e-3 of the scale on 15 of 16 development datasets: a gap of 1e-6 matters for reproducible estimates, for tests on coefficients and for
paths of ridge values, not for accuracy. The report says so.

**Three uses are left out of this test.** The models of the rows are a memory, and a memory should pay more when the same rows are used again: rows that arrive in blocks, a list of
penalties, cross-validation. They were studied on opened data only. An earlier draft of this page announced a registered test for them; its programs were not finished and checked in time, so nothing
is claimed about them on fresh data, and the report calls their figures development results.

## 10. Order of events, failures, records

1. Amendment 10 fixes this page. 2. The method is frozen (hash, committed, pushed), with the lists of tasks, the code of loaders, runs, statistics and
figures, the grid and the draws of Adam. 3. Downloads. 4. Runs, once. The blocks run in this order, and a block is reported only when complete:
(1) references of suite A; (2) suite A, main setting: Adam and our method; (3) timings of block 2 with the standard solvers; (4) suite E; (5) suites F and G;
(6) suite C; (7) suite B at `1e-2/n`; (8) published methods on suite A; (9) suite D at 1e-5; (10) second ridge, second scaling, the rest. Inside a block the
tasks run in a random order drawn with seed 0. What is not run is listed as such.

A run that ends by an error of the machine or of the file system is run again with the same code and listed. A divergence, a wrong number or an
exceeded time is a result, not an error. Recorded: checksums of raw and final data, versions of python, numpy, scipy, scikit-learn, linear algebra library
and compiler, processor model, `F` at every recorded point, every run done twice with its reason. One command rebuilds all the tables from the
files. Number of versions of the method tried before the freeze: given in the report.

## 11. Expected weak points, written before the test

For RampSAGA, from the development data and the public sizes of the tasks (the first two points are the reason for the second form):
- **the gap 1e-2**: no advantage is expected against Adam tuned as in Section 4;
- **many rows per unknown** (11 tasks with `n > 100 D`): Adam reaches 1e-3 in about one pass there;
- **many rows** (13 tasks with 5,000 training rows or more): on the opened datasets of this size the seconds to 1e-3 were not better than Adam's;
- **0/1 columns** (20 tasks have symbolic columns, 6 have nothing else): a rare category gives a few rows far longer than the others, and some columns repeat each other (`protein`: 34 passes to 1e-6,
  twice the best published method);
- **very wide tasks** (`CIFAR_10`, `Devnagari-Script`, `isolet`, `Fashion-MNIST`): a read costs seconds in a code that goes row by row;
- **few rows** (12 tasks have fewer than 700 training rows): the 64 rows read in advance are 9 to 14 % of a read, and compiled Newton and L-BFGS are natural there;
- **rows of very different lengths** (on synthetic data one row ten thousand times longer than the others makes the gap rise far above its start, or stops the
  progress near 1e-5), raw word counts, and the smaller ridge `1e-2/n`, where on some opened problems the gap 1e-6 is not reached within 100 passes.

For RampNewton (two classes only): seconds on tables with few rows per unknown, where its matrices cost more than the data; the few tasks where Adam is near
1e-2 before a quarter of a pass; rows far heavier than the others at the smaller ridge; seconds to 1e-6 against a compiled Newton method, which solves the same kind of systems a few times only.
There the two are close on development problems.

For the matrix method: dense data with `D > 1024`; tasks with few rows per unknown, where its matrices cost more than the data; seconds at 1e-3. For both: on small
problems with two classes a compiled Newton method is faster than either.

**What we expect, in figures.** The final programs were raced against the same tuned Adam on 61 opened problems from 18 source tables (26 December, one core of a machine that ran nothing else, ridge 1/n; on 18 of them,
the full tables, Adam had an older and weaker tuning). A difference of less than 10 % is a tie.

| Ramp against Adam, 61 opened problems | 1e-2 | 1e-3 | 1e-6 |
|---|---|---|---|
| seconds: won / tied / lost, mean ratio | 13 / 7 / 41, 1.23 | 43 / 10 / 8, 0.74 | 61 / 0 / 0, 0.18 |
| the same with RampSAGA alone | 11 / 7 / 43, 1.30 | 41 / 9 / 11, 0.81 | 60 / 1 / 0, 0.22 |
| reads: fewer on, mean ratio | 43, 0.75 | 59, 0.35 | 61, 0.08 |

Seven of the eight losses in seconds at 1e-3 are full tables, of 8,124 rows or more. Carried over to the public sizes of the 64 tasks, the race gives **47 wins in seconds at 1e-3** (42 to 52 with probability 0.9), for a mark of 44: the test is passed with
probability 0.85, or 0.66 if the 18 source tables are themselves counted as a random draw. **So this test may fail.** At 1e-6 we expect 59 wins in seconds; in reads we expect to pass both tests; at 1e-2 we expect 22 wins in seconds, that is a loss.
In both programs the memory of a run is taken inside the clock. This costs more to ours, which copies the rows: in a race made the day before, where the programs kept their memory from one run to the next, it was 2 to 4 milliseconds faster on the largest tables, a quarter to a third of its time to 1e-3 there.
The race was made with the tuning of Adam of 25 December, before its menu was widened (Section 4, point 6). On twenty subsamples that nobody had measured, against the menu of Adam of the final test, the figures at 1e-3 in seconds are 13 won, 3 tied, 4 lost, median ratio 0.69 (Amendment 10, A10.9).

## 12. The three hostile readings

**Two readings of draft 1.** Both readers were agents without part in the design; their full returns are kept with the study. **Accepted:** the limit of 100 passes stopped Adam
too early in seconds (4.4); reads are not work (5); the sentences did not say which tests must pass (6); the implementation that decides was open
(5); selection on two seeds (4.2); batches, averages, warm-up (4); the size rule that removed two tasks was a limit of our method (1); families,
Wilcoxon and size of the effect had no rule (6); the groups had none (7); two benchmarks recommended by our own surveys had been dropped in silence
(F and G); most of PROMISE is opened data (1); details of PROMISE and SentEval did not follow the sources (3); the recipe of suite A could not
be redone (2); the standard solvers decided nothing (8.3); no order of blocks (10). **Where they disagreed:** one wanted the compiled code to
decide the seconds, the other numpy; the compiled code decides, both are printed, and the sentence says it when they differ. **Not followed:** a claim in
seconds withdrawn altogether when numpy disagrees (it is qualified instead); the last layer of an image classifier on frozen features as one more
suite (optional, needs another environment). **Corrected fact:** Amendment 9 says that no published result on a fresh problem has been read; the survey of
deep-learning benchmarks quotes the final training accuracies that D-Adaptation reports for suite G (among them dna, vehicle, vowel and
smallnorb), and three agents have read them. They say nothing about the gap of a problem with a ridge.

**The third reading** came with a review of RampSAGA itself (`adam/dev2/round9/review_before_freeze.md`), by an agent without part in either. **Accepted:** the
looks at the data that the first version of the method did not count (repaired in the method; the definition of a read names them, Section 5); the protocol
had to be amended for a method that is not a variant of Adam (Amendment 10); smaller batches, shorter horizons, `beta1`, `beta2`, `eps` and the Nesterov form for Adam (4);
Point-SAGA, dual coordinate ascent and SAGA in the main table (8.4); no ratio at 1e-6 when Adam does not arrive (6); arithmetic and memory next to the reads (5); the
new list of weak points (11); a validation on cells that no designer had measured, before the freeze; the level of eight tests (6). **Not followed as asked:** the
metric of our method inside Adam's menu; the four counts are made twice instead, and the sentence changes if a verdict does (4). **Corrected:** the reader
asked for 38 families of 53 at the level of eight tests; 37 are enough (exact probability 0.0055, below 0.00625).

**The audit of the programs**, on 26 December, by an agent without part in the design or in the programs. **It found no error** in the reference values, the gaps, the first arrivals, the counts, the exact probabilities, nor any row used before it was declared.
**Repaired before the freeze:** a missing line of results of Adam at 1e-3 was replaced in silence by its configuration for 1e-6 and could count as our win; a failure of Adam in seconds counted when its runs had lasted 1.1 times ours, not the 5 times
promised here (4.4); RampSAGA went once over all its stored rows after the first pass, for more than two classes and at most 48 columns, without counting it (each row now takes its new scales at its next visit: the same iterates, bit for bit); the first
block of RampNewton is read twice (now counted: 0.03 read in the median); two programs that decide were not locked; the menu of Adam was too narrow (4.6). **Said more exactly:** what RampNewton does not pay in reads (5), the scaling of the 0/1 columns
(2), the number of timings of long runs and the compiler options (5), the second copy of a file (2).

## 13. What changed from draft to draft

**From draft 2 to draft 3: the leading method.** Between 15:55 and 17:05 on 25 December, following an instruction of the owner of the study to try completely different ways to
accelerate (Amendment 9, A9.7), RampSAGA was found on opened data. Its last rules (the own step of a row, the evenly spaced visits, three safeguards against very long
rows) were chosen until 19:00 the same day, on the same data (`adam/dev2/round15/final_rules.md`). Unlike the matrix method, it forms no matrix, runs on all the tasks, and is
faster than compiled Adam to 1e-3 on small opened problems. It is not an Adam-type method (neither is the matrix method in its last form), and it does not satisfy the rule A9.3, which was written for the
successors of the matrix method. It is therefore not presented as the version that A9.3 designates: that one is frozen and run as announced, and the primary
comparison with Adam, A9.5, is given to RampSAGA. This was decided after seeing development results only, and before any fresh file was downloaded.
Unchanged: the suites, the objective, the gaps, the costs, the four tests and the order of the blocks. Made stricter: the pass mark, now that of eight tests (44 tasks
instead of 43). Changed in favour of Adam: batches down to one row, random draws from wider laws, rounds of neighbours on every setting, the Nesterov form, and a
second count against Adam in the metric of our method (Section 4). Changed for both sides: what counts as a
read (Section 5). Changed because the method has no matrix: the groups of Section 7, the batches of Section 2, the neighbours in Section 8, the weak points
of Section 11.

**From draft 3 to draft 4: the second form.** On 25 December, between 19:30 and 21:00, the search for a better first pass on opened data led to the quadratic form: on tables with few unknowns it reads the data one
to two times to 1e-6, where RampSAGA needs three to ten passes. Its rules and its compiled code were finished in the night that followed (`adam/dev2/round17/`), on opened data and on made-up tables with
the sizes of the fresh tasks, within the time allowed by A9.8. We had expected RampSAGA to be close to the pass mark in seconds at 1e-3 and to lose there on tables with many rows per unknown; the second form was
developed for these tables in particular. The reader should know that the switch was placed with the public sizes of the fresh tasks in view, and with nothing else about them.
Also new: SPDHG and BS-Point-SAGA among the published relatives, the first form alone (Section 8), the standard solvers on every task, the exact rule for a residual computed twice (Section 5), and the last version of Adam's
menu (Section 4). Unchanged: the suites, the objective, the gaps, the costs, the tests, the pass marks, the sentences.
