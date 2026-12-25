# The final test on recognized benchmarks

Draft 1, 25 December 2026, 12:15. Not in force: two hostile readers attack it first, then Amendment 10 of the protocol fixes it, before the
method is frozen and before any fresh file is downloaded. Sources of the facts quoted here: `adam/dev2/recognized/` (seven notes, each with its
own list of what was not checked).

## 0. Overview

1. **Question.** On problems that other people chose, does the frozen method reach a given precision with less work than Adam, and in which
   cases? Two units of work, both primary: passes over the data (matrix passes included) and seconds.
2. **Problems.** 62 tasks of OpenML-CC18; 31 logistic problems of the PROMISE testbed; the word-count problem of the paper that introduced Adam;
   the linear classifiers of SentEval, a toolkit that trains them with Adam by default; and the nine datasets announced in Amendment 8.
3. **Adam gets every reasonable advantage**: tuned step, five schedules, one permutation per pass, three batch sizes, a separate choice for
   every target and every unit. **The method gets none**: its default rule, one batch size, no tuning.
4. **What the test cannot say.** Every problem is a softmax loss on a model linear in its parameters, with a ridge. Neural networks are outside.

## 1. The suites

| Suite | Why it is recognized | Problems run | Setting |
|---|---|---|---|
| A. OpenML-CC18 | 72 classification tasks selected by written rules (Bischl et al., NeurIPS 2021 datasets and benchmarks track) | 62: all, minus 8 whose raw data the study has opened, minus 2 with `n d K > 1e9` | ours (Section 2) |
| B. PROMISE | logistic part of the testbed of Frangella, Rathore, Zhao, Udell; curves of every run published | 31 of 34: `epsilon`, `HIGGS`, `SUSY` are too large for our disk or memory | theirs |
| C. Adam's own paper | Kingma and Ba, Section 6.1: word counts of IMDB reviews; MNIST is the other one and is already opened | IMDB (fresh); MNIST shown as development data | theirs where stated |
| D. SentEval | Conneau and Kiela: toolkit for sentence vectors; its default classifier is a softmax regression trained by Adam (step 1e-3, batch 64) | the single-sentence classification tasks with at most 20 classes | theirs |
| E. List of Amendment 8 | announced before; not a recognized suite | the eight datasets and `gisette` | registered |

No task is chosen by hand. Those left out are printed with the reason. The same raw data may appear twice (`madelon` in A, B, E; `dna` and
`splice`; six descriptions of the same digits `mfeat-*`): every count is printed by problem and by raw-data family.

## 2. Suite A in detail

- **Rows.** The training part of the first split (repeat 0, fold 0) of the task's official ten-fold split; the held-out tenth serves only to report accuracy.
- **Columns.** Numeric: missing values replaced by the mean, then centred and divided by the standard deviation. Symbolic: one-hot, every
  category kept, a missing entry is a category of its own. Constant columns dropped. A column of ones is added and penalized like the others.
  This is the setting most favourable to Adam, which corrects each coordinate separately. Second table: the registered scaling of the study
  (each column divided by its root mean square, no centring, no column of ones).
- **Ridge.** `lam = 1/n` (for more than two classes this is the default of scikit-learn's `LogisticRegression`, `C = 1`); second table `lam = 1e-2/n`.
- **Batch.** `b = 128` for every stochastic method; Adam may also take 32 or 512.

## 3. The other suites

- **B.** Rules of the paper: rows of unit norm, its random features where it uses them, ridge `nu = 1e-2/n` and `1e-1/n` (for our two-class softmax
  `lam = 2 nu`), batch 256, start at 0, target: absolute gap 1e-4, at most 200 passes; our relative targets are added. Its competitors with its own tuning rule (ten steps).
- **C.** 25,000 training reviews, counts of the 10,000 most frequent words, `lam = 1/n`, batch 128, no dropout (the paper uses 50 % dropout, which
  is not a finite sum: this is an adaptation and is called so). Second version: presence instead of counts.
- **D.** Average of the fastText vectors of the words (the toolkit's own example), raw features and a column of ones; the toolkit's four ridge values
  1e-5, 1e-4, 1e-3, 1e-2; batch 64. Reported next to the optimization figures: the accuracy that the toolkit reports. Adam is run with the
  toolkit's default as well as tuned.
- **E.** As registered in Amendment 8.

## 4. What Adam gets

One fresh permutation per pass. `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`. Grid: 13 steps from 1e-4 to 3; schedules constant, `1/sqrt(t)` (the one of
Adam's paper), exponential (5 rates), cosine to zero and linear to zero (5 horizons each, 3 to 100 passes); batch 32, 128, 512. That is 663
configurations, tried on two seeds each; the best is chosen for each problem, each target and each unit of work; its figure is the median over ten
other seeds. A second arm draws 75 configurations at random with `beta1`, `beta2` and `eps` free. The figure of "tuned Adam" is the better of the two
arms. Printed as well: Adam with its default step 1e-3, constant.

## 5. Costs

- **Passes**: gradients of rows divided by `n`, plus matrix passes. Also printed: rows read alone, and an estimate of the arithmetic.
- **Seconds**: one process, one thread, on a machine that runs nothing else, all methods of a problem in the same job, median of three repetitions;
  the choice of Adam's configuration for this unit uses its seconds. Three implementations: numpy for all methods; compiled code for Adam
  and for our method; PyTorch, with `torch.optim.Adam`, for suite D (processor and graphics card).
- **Resolution**: the gap is recorded every quarter of a pass up to 8 passes, every half pass up to 20, then every pass.
- **Targets**: relative gaps 1e-2, 1e-3, 1e-6, 1e-9. A run that does not arrive within 100 passes has failed.

## 6. What decides

Suite A, `lam = 1/n`, standardized columns. For each target 1e-3 and 1e-6 and each unit (passes, seconds): on how many of the 62 tasks the method
(default) needs less than tuned Adam; a task where Adam fails and the method arrives is a win, the converse a loss, both failing a tie.
**The method is said to be better than Adam in a unit and at a target if it wins at least 42 of 62** (two-sided sign test, exact probability 0.007, below 5 % divided by the
four tests), and if the Wilcoxon test on the logarithms of the ratios agrees. Same count with one value per raw-data family.

**Specific cases, declared in advance.** The counts are given for these groups, defined by sizes only: fewer than 10, 10 to 78, more than 78 batches of
128 per pass; `D = (K-1) d` up to 100, 100 to 1024, above; two classes or more. A group found afterwards is called a hypothesis.

**What we will write.** Better in passes and in seconds: "more efficient than Adam on this suite". Better in passes only: "reads less data than Adam, and is not
faster". Better in seconds only at 1e-6: "faster when high precision is wanted". Better in some declared groups only: these groups are named, with
the others. Worse everywhere: written as such.

Second comparison, with the best published method: a closed list of about fifteen, made of every method that was best or second best on
a development dataset in passes or in seconds; performance profiles (Dolan and More) and shares of problems solved against passes and seconds.

## 7. Usefulness

Accuracy and loss on the held-out rows along the runs, for Adam and for the method: at which gap does the accuracy stop changing? If it does so
before 1e-3 on most tasks, the report says that the gain is in the training loss.

## 8. Order of events

1. Amendment 10 fixes this page. 2. The method is frozen (hash, committed, pushed). 3. Downloads; the loaders were tested before on opened data only.
4. Reference values. 5. Every run once. 6. Failures of a technical kind are run again with the same code and listed. 7. The tables are
produced by scripts written before step 3.

## 9. Expected weak points, written before the test

Dense data with `D > 1024` (nine tasks of suite A); seconds on small problems, where any method takes milliseconds; tasks that Adam solves in
fewer than four passes; the small ridge; word counts with rows of very different lengths.
