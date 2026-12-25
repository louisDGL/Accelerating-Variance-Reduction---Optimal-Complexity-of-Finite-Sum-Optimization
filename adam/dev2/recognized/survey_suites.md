# Survey 4 of 4: suites of datasets chosen by others, and how to report a comparison over many problems

Written on 25 December. Only metadata and papers were read: no data file was opened or downloaded, and no experiment was run. Computed figures come from the OpenML
metadata (list: `cc18_tasks.csv`, one line per task) or from the timing fields already stored by the study.

## Answer first

1. **OpenML-CC18 is usable as the backbone of the final test for the present candidate.** It has 72 classification tasks chosen by others with written rules. 8 are built
   from data the study has opened; **64 are not opened**. Of these, 4 use data already in our planned fresh list (madelon, dna, segment, and splice = raw data of dna).
2. **Rule of size proposed: keep a task when n x d x K <= 1e9** (d after one-hot encoding). It removes only CIFAR_10 and Devnagari-Script and leaves **62 tasks**.
   Estimated cost per value of lam: about 60 core-hours with 12 methods, 180 with 45 (error up to a factor 3 either way).
3. **It tests regimes the study has hardly seen**: 22 tasks have fewer than 1,280 rows (10 updates per pass at b = 128) and none of the opened ones does; 11 have
   (K-1) d above 1,024 (2 of the 19 opened dense ones); 14 mix numeric and categorical columns.
4. **What it does not repair.** Every task is still a convex linear model, most are small (median 2,000 rows), and CC18 is a benchmark of classifiers, not of optimizers:
   its authority covers the *choice of the data*, not our objective, precision or cost measure.
5. **The planned criterion "at least 5 of 8" is weak evidence**: a method with an even chance on each dataset passes it 36 % of the time. With 62 tasks the two-sided
   5 % threshold of the sign test is 40 wins.
6. **Passes and seconds must both be headlines.** Beiranvand et al. call the count of evaluations "unreasonable when fundamental evaluations do not dominate the internal
   workings of the algorithm". That is the situation of the candidate.

## 1. The suites

| Suite | Tasks | Not opened | Remarks |
|---|---|---|---|
| OpenML-CC18 (study 99) | 72 | 64 | 500 to 100,000 rows, fewer than 5,000 columns after one-hot, dense |
| AutoML benchmark, classification (study 271) | 71 | 65 | 31 tasks shared with CC18; up to 4.9 million rows; the ChaLearn sets hide their origin |
| Grinsztajn et al. 2022, classification (studies 337 and 334) | 16 + 7 | 21 | all binary; 2 are covertype; transformed copies |
| PMLB | 179 classification sets | not decided | 98 have 500 to 100,000 rows; many are the UCI sets of CC18 |

- CC18: Bischl et al., arXiv:1708.03731, "Accepted for publication in the Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks
  (NeurIPS 2021)" (arXiv page). List: https://www.openml.org/api/v1/json/study/99. Rules on PDF pages 6-7: "The number of observations is between 500 and 100 000";
  "less than 5000 features, counted after one-hot-encoding categorical features (which is the most frequent way to deal with categorical variables)"; no class under 20
  rows; minority / majority above 0.05; not sparse; no subset of a larger dataset.
- Mistakes the authors acknowledge (page 7): "sick is a newer version of the hypothyroid dataset with several classes merged, electricity has time-related features,
  balance_scale is an artificial dataset and mnist_784 requires grouping samples by writers". madelon is also artificial, by its own OpenML description. None of this
  matters for minimising a training loss; I would keep these tasks and say so.
- Reduced versions are accepted practice (page 10): "some researchers have used subsets of the OpenML-CC18 in their work".
- AutoML benchmark: Gijsbers et al., arXiv:2207.12560, Section 5.1.1. It limits software-defect data because adopting them all "would lead to a bias" (page 14): CC18
  has six such tasks. Count of 65: I removed covertype, PhishingWebsites, connect-4, adult, shuttle and Satellite. The last one is judged from its description
  (satellite images in four wavelengths, 36 columns, like satimage). One further set (albert) had no feature metadata when asked. Hidden overlaps in the ChaLearn sets
  cannot be excluded.
- Grinsztajn et al., arXiv:2207.08815, page 3: at least 3,000 rows, d/n below 1/10, two classes. K = 2 only: no use for the multiclass part of the candidate.
- PMLB: read from its summary table (github.com/EpistasisLab/pmlb, `pmlb/all_summary_stats.tsv`); overlap not worked out.

## 2. CC18: overlap and regimes

Opened, by raw data: letter, optdigits (scikit-learn's digits are "a copy of the test set" of it), pendigits, satimage, mnist_784, adult (a9a is UCI Adult),
PhishingWebsites, connect-4. Not opened: 64.

**The 64 are not 64 independent sources.** Six `mfeat-*` tasks describe the same 2,000 digits; splice and dna are the same sequences; six tasks are software-defect tables of
the same kind (jm1, kc1, kc2, pc1, pc3, pc4). Counting each group once leaves 53 sources (51 after the size rule). Column `raw_data_family` of the CSV.

Quantiles (D = (K-1) d; d after one-hot for CC18, as used by the harness for the opened data):

| | min | 10 % | 25 % | median | 75 % | 90 % | max |
|---|---|---|---|---|---|---|---|
| n, CC18 not opened (64) | 500 | 645 | 982 | 2,000 | 5,101 | 41,710 | 96,320 |
| n, opened dense (19) | 1,797 | 6,720 | 9,590 | 43,500 | 59,770 | 179,300 | 581,012 |
| d, CC18 not opened | 4 | 6.6 | 21 | 40.5 | 167 | 600 | 3,113 |
| d, opened dense | 8 | 14.6 | 29 | 54 | 125 | 311 | 784 |
| K, CC18 not opened | 2 | 2 | 2 | 2 | 7 | 10 | 46 |
| K, opened dense | 2 | 2 | 2 | 3 | 10 | 10.2 | 26 |
| D, CC18 not opened | 4 | 9.6 | 25.5 | 72 | 510 | 2,655 | 46,080 |
| D, opened dense | 8 | 48 | 84 | 180 | 440 | 1,030 | 7,056 |
| n/D, CC18 not opened | 0.16 | 2.0 | 3.7 | 24 | 77 | 466 | 4,587 |
| n/D, opened dense | 3.1 | 7.4 | 31 | 163 | 797 | 3,306 | 10,760 |

| Regime | CC18 not opened (64) | Opened dense (19) |
|---|---|---|
| fewer than 1,280 rows | 22 | 0 |
| fewer than 3,000 rows | 39 | 1 (digits) |
| 10,000 rows or more | 10 | 14 |
| n/D below 1 | 4 (isolet, semeion, cnae-9, mfeat-pixel) | 0 |
| n/D below 10 | 24 | 3 |
| D above 1,024 | 11 | 2 (mnist, usps) |
| 10 classes or more | 13 (up to 46) | 6 (up to 26) |
| symbolic columns | 20 (14 mixed, 6 symbolic only) | only already encoded (a9a, connect4, mushrooms, phishing) |
| missing values | 8 | not looked up |

With the three sparse sets (rcv1, realsim, news20) the study has seen n/D below 1 twice, but only in the candidate's sparse shape. **Never seen: fewer than about 1,800 rows, more than 26 classes,
and dense data with n/D below 3.** CC18 is weak where the study is strong: only 10 fresh tasks have 10,000 rows. An all-CC18 test would say little about large n; the
large sets of the present fresh list (skin_nonskin, webspam) keep their use.

## 3. Preprocessing: what is standard, and one decision to take

- Source: the example pipeline of the CC18 paper itself (page 5): `impute.SimpleImputer()` on continuous columns, `preprocessing.OneHotEncoder(handle_unknown='ignore')` on
  categorical ones. scikit-learn's defaults make this the **mean** imputation and **no dropped category** (documentation pages of the two classes). Grinsztajn et al. also
  use `OneHotEncoder` (page 4). Neither paper prescribes a scaling for a linear model.
- Mechanical rule proposed: numeric or symbolic as declared by OpenML; drop the target, the ignored and the row-identifier columns; mean imputation; one-hot with every category
  kept and a missing entry as a category of its own; drop columns that are entirely missing or constant (in sick, TBG is missing in all 3,772 rows); all rows, no split.
- **To decide before the freeze: the scaling.** The registered track divides each column by its root mean square, without centring or intercept. Practitioners more often
  standardise and add an intercept (my judgement, no source checked). I would keep the registered scaling, which was fixed before any result, and show standardisation as a
  sensitivity table. Consequence to expect: a one-hot column of frequency f is multiplied by 1/sqrt(f), so rare categories give a few very long rows.

## 4. Reporting: what the references say

| Source (opened) | What it says | Consequence here |
|---|---|---|
| Beiranvand, Hare, Lucet 2017, arXiv:1709.08242, page 5 | "an experiment should contain at least 20 test problems (preferably more)"; with few problems it "should be referred to as a case study or a proof of concept, but not benchmarking"; about 100 when comparing versions of one algorithm; an easy and a hard group | 8 datasets are a case study in their terms; 62 are not |
| same, page 8 | evaluation counts are "unreasonable when fundamental evaluations do not dominate the internal workings of the algorithm" | seconds next to passes, same rank |
| same, page 12 | "it is not appropriate to tune the parameters of some methods while leaving other methods at their default settings" | equal tuning for all, Adam included, at every target |
| same, page 16 | profiles compare each method with the best only; to compare the second and the third, redraw without the first | add two-method profiles, candidate against Adam |
| Dolan and More 2002, arXiv:cs/0102001, pages 3-5 | ratio to the best solver, failures kept at the largest ratio; works for time or counts; "no consensus on how to choose problems" | profile over all tasks, failures included |
| More and Wild 2009, preprint ANL/MCS-P1471-1207, page 11 | data profile: share of problems solved within a budget, cost divided by (variables + 1); "our choice of scaling is for illustration only" | use the share of tasks solved against passes: it does not depend on the other methods |
| Bartz-Beielstein et al. 2020, arXiv:2007.03488, page 12 | problem sets should be diverse and representative | state the regimes covered |
| same, page 20 | "best practice would be to report both: FEs and the CPU time" (FEs: function evaluations) | as above |
| same, pages 34-35 | "One step towards better replicability is to pre-register experimental designs"; asks what is done against "cherry-picking" | the amendment before the freeze plays this role |
| Demsar 2006, JMLR 7, pages 5-9 | the sample size is the number of datasets, not of seeds; Wilcoxon signed ranks for two methods, Friedman and post-hoc tests for several; the sign test is weaker and assumes independent datasets | one value per dataset (median over seeds); families counted once in a second reading |

Sign test. Demsar's Table 3 asks 7 wins of 8 at the 5 % level; the exact two-sided probability of 7 or more (or 1 or fewer) is 0.070, so strictly 8 of 8. Exact two-sided thresholds: 33 of 51,
39 of 60, 40 of 62. "At least 5 of 8" has probability 0.363 for a method that wins half of the time.

**To fix in writing before the first run:** the list of tasks and the rule that produced it; preprocessing; lam, b, start; target precisions; the cost (passes + matrix passes, *and* seconds with
machine and thread count); tuning budget and box of every method; how failures and ties enter; the primary comparison (candidate against tuned Adam) and the secondary one
(against the best published method); the test and its level; the strata.

**The strata matter for the aim "better at least in specific cases".** A specific case is a result only if its boundary is drawn before the runs. Proposed, from sizes alone: updates per pass
(below 10, 10 to 78, above: n of 1,280 and 10,000), D up to or above 1,024, K = 2 or more, n/D below or above 10. Any regime found afterwards is a hypothesis.

## 5. Cost

Basis: the wall time x number of workers stored for each (dataset, method) at lam = 1/n, 16 dense datasets and the 37 methods present on all of them. Each entry covers tuning (24 x 2
runs), 10 reporting seeds and 10 default seeds, **with early stopping**. Fit per method, in core-seconds: 0.00123 n + 1.38e-5 n d K + 18. It reproduces the 16 datasets within a factor 0.32 to
1.53 (0.31 to 2.3 when the dataset is left out). The candidate has its own fit, plus a term in n d^2 K(K-1)/2 above D = 1,024 calibrated on mnist and usps only.
The Adam and SAGA files were read in the main results folder: the evaluator's copy named in the task holds no `adam.json` or `saga.json`.

| Set, one value of lam | Tasks | 45 methods | 12 methods |
|---|---|---|---|
| all CC18 | 72 | 1,850 core-h | 870 core-h |
| not opened | 64 | 1,730 | 830 |
| n d K <= 1e9 (**proposed**) | 62 | 180 | 60 |
| n d K <= 2e8 (also without Fashion-MNIST) | 61 | 71 | 23 |
| n d K <= 1e8 (also without isolet) | 60 | 45 | 13 |

- Cross-check with no early stopping (5,800 passes per method: 48 + 10 runs of 100 passes) and the stored seconds per pass (Adam: 3.7e-7 n + 5.3e-10 n d K): the 64 tasks cost 6.3 core-hours for
  a method as cheap as Adam, 9.8 for one like SAGA. So 45 methods of that kind take 280 to 440; the rest of the 1,730 is the candidate (530) and heavier methods.
- **Adam's share will grow**: its stored runs stop at 1e-3. If it must be followed to 1e-6, plan its full 100 passes.
- Devnagari-Script (46 classes, d = 1,024) alone takes about 580 of the 830 core-hours. The candidate keeps one d x d matrix per pair of classes there: 1.1e9 numbers for H, 8.7 GB in double
  precision, before its other arrays; CIFAR_10 needs 4.2e8. These two are a **limit of the method**, to be printed as "not run, too large", not hidden by the rule.
- Why 1e9 and not less: mnist (4.7e8) has already been run by the study, and Fashion-MNIST has almost the same size (5.5e8). The bound follows what the harness has shown it can do.
- Storage: 62 tasks are 0.8 GB as dense double matrices (3.1 GB for the 64). 45 methods x 62 tasks x 2 values of lam are 5,580 result files, and the harness also writes a stamp per cell: about
  11,000 files, close to the 12,000 left. With 12 methods: about 3,000.

## 6. Recommendation

1. Take CC18 as a whole, minus the opened tasks, minus n d K > 1e9: 62 tasks. Print the ten exclusions with their reasons. Do not pick tasks by hand.
2. Roster of about 12: Adam and SGD tuned to the same targets as the rest, the candidate, and the published methods that were best on the development data, chosen before the freeze.
3. Primary: candidate against tuned Adam, at 1e-3 and at 1e-6, in passes and in seconds; Wilcoxon on the logarithms of the ratios and the count of wins, over the 62 tasks and
   again with one value per raw-data family. Secondary: the same against the best published method. Profiles for both costs.
4. Keep the other sets of the planned fresh list as a separate table for large n. Take the nonconvex or deep part from the other surveys: CC18 cannot supply it.
5. Expect losses (my expectation, not measured). With 4 to 10 updates per pass, full-batch L-BFGS and Newton are likely to do well, and these problems are solved in very little time by any method.

## Not checked

- No data file was opened: the sizes come from OpenML's metadata; the harness will find slightly smaller d after dropping constant columns.
- Overlap is judged from descriptions and documentation, not by comparing rows.
- Whether CC18 has been used before to compare *optimizers* was not searched. The reference on switching in profiles (Gould and Scott 2016) was read only through Beiranvand et al.
- The journal version of More and Wild was not opened (preprint of April 2008 read). PMLB overlap not worked out.
- The cost of the candidate above D = 1,024 is an extrapolation from two datasets, by a factor 60 in the case of Devnagari-Script.
