# The final test on recognized benchmarks

Draft 2, 25 December 2026 (the time that counts is that of the commit). Rewritten after two hostile readings of draft 1; Section 12 lists
their objections and what was done with each. In force once Amendment 10 of the protocol gives its hash, which happens before the method is
frozen and before any fresh file is downloaded. Sources of the facts: `adam/dev2/recognized/` (seven notes, each with a list of what was not checked).

## 0. Overview

1. **Question.** On problems that other people chose, does the frozen method, with its default rule and no tuning, reach a given precision
   (a) by reading the data fewer times than a heavily tuned Adam, (b) in less time? Two costs, both primary: **reads of the data** and
   **seconds**. A third figure, the arithmetic, is printed next to every count of reads, because one read of our method costs more operations
   than one read of Adam.
2. **What decides.** The 64 tasks of the OpenML-CC18 suite that the study has not opened, and four tests (gaps 1e-3 and 1e-6, reads and
   seconds) whose pass mark is fixed here. The other suites are reported whatever they show; they cannot rescue a failed test.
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

- No task is chosen by hand. On `CIFAR_10` and `Devnagari-Script` (suite A) our method may be too expensive to run here: its matrices grow
  like `d^2` per pair of classes. If it is not run there, **they count as losses of our method** in all four tests.
- The sizes of all the tasks were known while the method was being repaired for `D = (K-1) d > 1024`; eleven tasks of suite A are in that range.
  The verdict is also printed without them.
- The same raw data may appear in several tasks: the 64 tasks come from 53 families (six descriptions of the same digits, six tables of
  software defects, `splice` and `dna`).
- Opened problems of B, F and G are printed apart, as development data.

## 2. Suite A in detail

- **Source.** The file of the dataset version attached to the task (study 99); its checksum is compared with the one OpenML gives. Target: that
  of the task. Columns marked "ignore" or "row identifier" are dropped. Type of a column: as declared. Rows: those marked TRAIN in the
  official split (repeat 0, fold 0), in increasing order; the held-out tenth serves only for Section 9.
- **Columns**, in this order, all statistics on the training rows only. (1) Numeric: dropped if empty; missing values replaced by the mean;
  dropped if constant; centred; divided by the standard deviation (divisor `n`). (2) Symbolic: one 0/1 column per category present, a missing
  entry being one more category; not rescaled. (3) A last column of ones, penalized like the others. Labels numbered in the order of the
  file, absent classes removed.
- **Why.** Centring and scaling is common practice and lowers the condition number on most development datasets, which helps Adam; it also
  removes a known failure of our method, on uncentred features. The four counts are therefore repeated with the registered scaling of the
  study (each column divided by its root mean square, no centring, no column of ones) and with the smaller ridge `1e-2/n`. If a verdict
  changes there, the conclusion says "with centred columns" or "with ridge 1/n".
- **Ridge** `lam = 1/n` for all: for more than two classes this is the default of scikit-learn (`C = 1`, version 1.6); for two classes that
  default would be `2/n`.
- **Batch** `b = 128` for every stochastic method in the table of reads; other batches for Adam: Section 4. For seconds our method may use one
  other batch rule, a formula of the sizes fixed at the freeze; the count with 128 is printed next to it.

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

One fresh permutation per pass; `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, bias correction, the exact gradient of the ridge.

1. **Stage 1.** 13 steps from 1e-4 to 3 (ratio 2.36). 17 schedules: constant, `1/sqrt(t)` (the one of Adam's paper), exponential (factor per
   pass 0.5, 0.75, 0.9, 0.95, 0.98), cosine to zero and linear to zero (horizons 3, 10, 30, 60, 100 passes). Batches 32, 128, 512, 2048, and 8 when
   `n < 5000` (51 tasks of 64), each replaced by `n` if larger; in the other suites the batch of the source replaces 128. That is 884 or 1,105
   configurations, plus 75 random draws of step, `beta1`, `beta2`, `eps`, schedule and batch. Seeds 0 and 1. For every run the gap is
   recorded for the last iterate and for an exponential average of the iterates (time constant one pass, bias-corrected).
2. **Stage 2**, for each task, gap and cost: the 20 best, and around the first five of them the step multiplied and divided by 1.5 and a warm-up
   of one pass; seeds 2 to 6 are added; the smallest median over seeds 0 to 6 is chosen. If the chosen step is at an edge of the grid, three
   more values are tried on that side, at most twice; the number of such cases is reported.
3. **Report**: ten other seeds (10 to 19). Printed next to it: the best, on these reporting seeds, of the five best of stage 2 (a bound that
   favours Adam).
4. **Longer runs for the seconds.** A limit in passes would stop Adam before it has used the time that our method uses. So for this cost Adam
   runs until the larger of 100 passes and 5 times the median time of our method to 1e-6, at most 3,000 passes: the 20 best configurations
   are continued and 30 long ones are added (5 steps around the best, cosine and linear, horizons 300, 1,000, 3,000 passes). If Adam meets
   the limit of 3,000 passes before that time, the task is "undecided in seconds", which is not a win.
5. Printed as well: Adam with its default step 1e-3, constant.

Known to exist and not given: a batch that grows along the run; second-order corrections of Adam (they are other methods; some are in the
second comparison).

## 5. Costs

- **Reads of the data**: rows whose gradient is computed, divided by `n`, plus matrix passes (rows whose products of columns are formed), plus
  every other full read (norms of the rows, statistics of the columns, recomputed means), one each. The words "work", "cheaper" and "more
  efficient" are not used for this count. A run fails after 100 passes.
- **Arithmetic**: all multiplications (products with rows, every back-projection, matrices of products of columns, products and solves with
  matrices in memory, factorizations, updates), counted by the code of both methods. It has its own column and its own count of wins in the main table.
- **Seconds**: **the compiled code decides**: same language, compiler, flags and linear algebra library for both methods, one thread. Adam's
  code is read by an agent who did not write our method, and any faster correct version proposed before the freeze is taken. The machine runs
  nothing else, one fixed core; one run to warm up, discarded; then every reporting seed, methods in random order, each repeated at least three
  times and until 0.2 s are reached; median of the repetitions, then of the seeds. Setting up counts, evaluating the objective does not.
  Adam's configuration for this cost is chosen by passes times the seconds per pass of its batch size, measured alone. **Two times
  within 10 % are a tie.** The same table in numpy is printed next to it.
- **Memory** beyond the data, for both methods, on every task.
- **Recording**: at 0.05, 0.1, 0.15 and 0.2 pass, then every quarter of a pass up to 8 passes, every half pass up to 20, then every pass.
- **Gaps** `(F(W) - F*) / (F(0) - F*)`: 1e-2, 1e-3, 1e-6, 1e-9. `F*`: L-BFGS then full Newton steps in double precision until
  `|grad F|^2 / (2 lam) <= 1e-11 (F(0) - F*)`; gaps that are not 100 times above this certificate are not reported; if a run ever finds a lower value,
  `F*` is computed again and all gaps are recalculated from the stored values of `F`. A task without a valid reference at a gap is a tie.

## 6. What decides

Suite A, `lam = 1/n`, centred columns, our method with its default rule against Adam of Section 4. Value of a method on a task: the median over the
ten reporting seeds of the cost at the first recorded point at or below the gap; a seed that does not arrive is infinite, so at least six must
arrive. Win: strictly smaller (for seconds, by more than 10 %). Both infinite, or equal: tie, not a win.

Four tests: gap 1e-3 or 1e-6, reads or seconds. **Our method is said to be better in a test only if all of this holds:**

1. at least **43 wins on 64 tasks** (exact two-sided sign test 0.0081, below 5 % divided by four);
2. at least **37 of the 53 families**, the value of a family being the median of the log-ratios of its tasks (exact 0.0055);
3. Wilcoxon signed ranks on the 53 log-ratios, two-sided, below 0.0125 (a failure of one method only gets the largest rank, zeros are removed);
4. median ratio (ours / Adam) at most 0.80.

Same rule with the roles exchanged for "Adam is better". Otherwise: "no difference shown". Printed in the same table: quartiles and worst five
ratios, tasks lost by more than 1.25 and by more than 2, failing seeds of both methods, wins where Adam arrives later and wins where Adam does not
arrive (written "at least ... times", never as a ratio), and the count at the gap 1e-2.

**What will be written.**

| Result | Sentence |
|---|---|
| all four tests | "more efficient than tuned Adam on this suite" |
| reads only, both gaps | "reads the data fewer times than tuned Adam, with more (or less) arithmetic on N of 64 tasks, and is not faster" |
| seconds at one gap only | "faster than tuned Adam to a gap of ...; at this gap a standard solver (L-BFGS, Newton, SAGA) is faster than our method on N of 64 tasks", in the same sentence |
| compiled code and numpy do not give the same winner | the sentence on seconds begins with "in compiled code" and gives the count in numpy |
| none | "no difference shown" or "Adam is better" |

Every sentence names the gap, the cost, the ridge and the class (softmax regression, linear in its parameters). The abstract gives the four
counts whatever they are.

## 7. Specific cases, declared in advance

Two groupings, computed without running Adam or our method: the **cost ratio**, arithmetic of one pass of our method over one pass of Adam at the
same batch, from `n, d, K, b` alone (three classes, limits fixed with the freeze), and the **difficulty**, number of iterations of L-BFGS to 1e-6
(up to 20, 21 to 60, more). Our method is said to be better in a group only if the sign test inside the group passes Holm's correction over
all the combinations of group, gap and cost (24) at 5 %. The rest is described, not claimed: `n/D` below 10, 10 to 100, above 100 (24, 29 and 11
tasks), batches per pass, two classes or more, sparse or dense over all suites.

For every task: the **break-even cost of a row**, (seconds of our method - seconds of Adam) / (rows read by Adam - rows read by our method). If
fetching a row costs more than this, our method is the faster one. The share of tasks where it is below 1, 10 and 100 microseconds is printed.

## 8. Other comparisons, never the headline

1. **Untuned against untuned**: Adam with one configuration for all the tasks, chosen on the 13 development datasets for each gap and cost before
   the test, against our default.
2. **Price of tuning**: number of random trials (from the 75 draws) that Adam needs before its expected best equals our default run, and total
   reads and seconds with these trials.
3. **Standard solvers**, in the same jobs as the timings: scikit-learn 1.6.1 with lbfgs, newton-cg and saga, and newton-cholesky and liblinear for two
   classes; time to a gap read on calls with increasing iteration limits. The main table has four columns in seconds: ours, tuned Adam, best
   standard solver, best published method.
4. **Published methods**, tuned with the procedure of the study, in numpy: L-BFGS, Newton with the exact matrix, subsampled Newton-CG, subsampled
   Newton with unit step, TRON, SAGA, SAG with line search, loopless Katyusha, dual coordinate ascent, incremental Newton (NIM), SketchySAGA (two
   preconditioners), SOAP, Shampoo, Sophia, AdaHessian, schedule-free Adam, Prodigy, Adan, MARS. The abstract gives, at 1e-3 and 1e-6 and in both
   costs, on how many tasks our method is first and the median ratio to the best other method (an oracle: no single method does it). "State of
   the art" is not written unless this median is below 1 in seconds. Performance profiles (Dolan and More).

## 9. Usefulness

Accuracy and loss on the held-out rows along the runs. Printed: seconds until the held-out accuracy stops changing (within 0.5 point of its final
value for good) for default Adam, tuned Adam, L-BFGS and our method. The study's own audit found that the sampling error of the training loss is
above 1e-3 of the scale on 15 of 16 development datasets: a gap of 1e-6 matters for reproducible estimates, for tests on coefficients and for
paths of ridge values, not for accuracy. The report says so.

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

Dense data with `D > 1024` (eleven tasks of suite A, two of them possibly lost by default); tasks with few rows per unknown, where Newton and
L-BFGS are natural and our matrices cost more than the data; seconds at 1e-3; tasks that Adam solves in fewer than four passes; the small ridge; word
counts with rows of very different lengths.

## 12. The two hostile readings of draft 1

Both readers were agents without part in the design; their full returns are kept with the study. **Accepted:** the limit of 100 passes stopped Adam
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
