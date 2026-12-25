# Recognized benchmarks for regularized finite sums and convex machine learning

Survey 1 of 4, 25 December 2026. Independent of the designers of the study. Everything below was read at its source (URL and place given) unless it is marked "not verified". No data file was downloaded. One small
computation was made, on a9a (already opened), to test that a published problem can be reproduced (Section 2).

## 0. Overview

1. **The planned fresh list is not a recognized one.** Of its eight counted datasets, only `madelon` and `webspam` appear in any of the 23 papers and benchmarks read here. `skin_nonskin`, `svmguide1`, `poker`,
   `dna`, `segment` and `smallnorb` appear in none. `gisette`, which the plan sets apart, is used by two (PROMISE; Bollapragada et al.).
2. **The class of problem and the two values of lam are recognized.** L2-regularized logistic regression is the main problem of this literature. A ridge of 1/n is that of SAG, MISO, SARAH and Bollapragada et al.;
   1e-2/n and 1e-1/n are those of PROMISE. But almost all of it is **binary**: only four sources read here use a multiclass softmax (Adam, AMSGrad, SVRG, Byrd et al.).
3. **The best ready-made test is PROMISE**: 34 logistic problems with fixed ridge, preprocessing, target, batch and tuning grids, and with the curve of every run published. 31 are feasible here. Its optimum on
   a9a was reproduced to 1.4e-7. It does not contain Adam: we must run Adam ourselves.
4. **The only recognized convex problems where Adam is the published reference** are those of Adam's own paper: 10-class logistic regression on MNIST (batch 128, as in our protocol; already opened, development
   data here) and binary logistic regression on IMDB with 10,000 word counts (never opened here: a true fresh test).
5. **Benchopt is judged in seconds, against L-BFGS and Newton solvers, and Adam is not among them.** Our method is expected to look worse there than in passes. Leaving that out would be a selective report.
6. **Trap in the ridge.** Our two-class softmax with ridge `lam` is the usual binary problem with ridge `lam/2`. To reproduce a binary benchmark of ridge `nu`, set **lam = 2 nu** (checked numerically).

## 1. Benchopt

Paper: Moreau et al., NeurIPS 2022, https://arxiv.org/pdf/2206.13424 . Code: https://github.com/benchopt/benchmark_logreg_l2 .

**Problem** (paper, Section 3, eq. 2): *sum* over the rows of log(1 + exp(-y x.w)) + (lambda/2)|w|^2, binary. As it is a sum, lambda = 1 is a ridge nu = 1/n of the mean, so `lam = 2/n` for us.

**Datasets** (Table D.2, PDF p. 26): ijcnn1 (49,990 x 22), madelon (2,000 x 500), news20.binary (19,996 x 1,355,191), criteo (45,840,617 x 1,000,000). Figure D.1 adds rcv1.binary and adult.

**Regularization**: lambda in {0.1, 1, 10} (Figure D.1). **Variants**: raw, features divided by their standard deviation, unregularized intercept (Figure 3).

**Solvers** (Table D.1): SAG and SAGA (lightning, scikit-learn), SVRG (tick), SGD (scikit-learn), coordinate descent (lightning, snapML), liblinear, L-BFGS, Newton-CG, cuML. Stochastic methods: yes. **Adam: no.**

**Metric**: suboptimality against **time in seconds**; "the iterate achieving the lowest objective_value among all solvers" stands for the optimum (Appendix C.1).

What the paper concludes (Section 3): "On CPU, quasi-Newton solvers are often the most efficient ones"; on news20.binary SAG, SAGA or SVRG "have worst performances for the presented datasets"; and "For future
benchmarking of stochastic solvers, we therefore recommend using such a large dataset" (criteo).

**The paper and the repository differ.**

| Source | Datasets | lambda (sum form) |
|---|---|---|
| Paper | ijcnn1, madelon, news20.binary, criteo, rcv1.binary, adult | 0.1, 1, 10 |
| Published result file of the paper (1) | adult, ijcnn1, madelon, news20, rcv1; each raw and scaled | 0.1, 1, 10; with and without intercept; 5 repetitions |
| Tag `neurips2022` (commit bd30cba, 25 Nov 2022) | covtype, madelon, news20, rcv1, simulated | `[1., 0.01]` in objective.py |
| Main branch (commit c96744d, 15 Dec 2026) | adult, covtype, criteo, ijcnn1, madelon, news20, rcv1, two EEG tasks, simulated | 0.1, 1, 10 **times a value chosen by 5-fold cross-validation** (since 23 Nov 2026) |

(1) https://github.com/benchopt/results , file benchmarks/neurips_22/outputs/logreg_l2.csv. Only the names of datasets, solvers and settings were read, no value.

- The README says that the paper's code and lambda are at the tag; the tag holds neither ijcnn1 nor adult, and other lambda. The paper and the result file are therefore the safer reference.
- Summary targets of the main branch: *relative* suboptimality 1e-10, 1e-6 and 1e-4 (`benchmark_utils/summary.py`), median time over the repetitions.
- Adult comes from OpenML (id 1590, 48,842 rows) with one-hot coding: not the a9a file, but the same raw data.

**Other Benchopt repositories** (43 listed through the GitHub interface): l1 logistic (news20.binary, rcv1.binary, SUSY), ridge regression (bodyfat, leukemia; absent from our class, squared loss), Huber, binary SVM, GLM
(insurance). **No multiclass logistic benchmark was found** (list of names; search in the code of seven repositories; the bilevel benchmark has a multiclass inner problem on MNIST, but it is another problem).

**Without installing it**: yes for the rules, which are simple (data, scaling, lambda, start at zero). Local scikit-learn is 1.6.1, so L-BFGS, Newton-CG, Newton-Cholesky, liblinear, SAG and SAGA can be timed on the same
machine. The published seconds come from other machines and cannot be compared with ours.

## 2. PROMISE and SketchySGD

PROMISE: Frangella, Rathore, Zhao, Udell, https://arxiv.org/abs/2309.02014 . The dataset list is only in **version 2** (https://arxiv.org/pdf/2309.02014v2 , Table 20, PDF p. 113, looked at as an image);
version 3 is shorter and refers to it. Code and results: https://github.com/udellgroup/PROMISE .

**51 problems = 17 ridge regressions + 34 logistic regressions** (v3, Sections 6.1.1 and 6.1.2). The ridge regressions (squared loss) are outside our class.

**The 34 logistic problems, all from LIBSVM** (rows x features; "rf m" = m random cosine features):

- a1a 1,605, a2a 2,265, a3a 3,185, a4a 4,781, a5a 6,414, a6a 11,220, a7a 16,100, a8a 22,696, a9a 32,561 (all x 123);
- w1a 2,477, w2a 3,470, w3a 4,912, w4a 7,366, w5a 9,888, w6a 17,188, w7a 24,692, w8a 49,749 (all x 300);
- covtype.binary 581,012 x 54 (rf 100), epsilon 400,000 x 2,000, german.numer 1,000 x 24 (rf 100), gisette 6,000 x 5,000, HIGGS 10,500,000 x 28 (rf 500), ijcnn1 49,990 x 22 (rf 2,500), madelon 2,000 x 500,
  mushrooms 8,124 x 112, news20.binary 19,996 x 1,355,191, phishing 11,055 x 68 (rf 100), rcv1.binary 20,242 x 47,236, real-sim 72,309 x 20,958, splice 1,000 x 60 (rf 100), sonar 208 x 60 (rf 100),
  SUSY 4,500,000 x 18 (rf 1,000), svmguide3 1,243 x 21 (rf 100), webspam unigram 350,000 x 254 nonzero columns.

**These are not 34 independent datasets.** a1a to a9a are one source, w1a to w8a another: 19 sources. Always print a count by source next to a count by problem.

**Rules**

- Ridge: nu = 1e-2/n_tr (v2, Section 6), and 1e-1/n_tr (Appendix D.3.2). Hence `lam = 0.02/n` and `0.2/n` for us.
- Every row scaled to unit norm, before the random features (D.3.1). Training file if there is one, otherwise a random 80/20 split (the row counts above are then those before the split). No intercept. Start at zero (D.2).
- Batch 256 and target 1e-4 (`performance_experiments.py`, `BATCH_SIZE = 256`, `TOLERANCE = 1e-4`). The gap is **absolute**: `experiment.py` line 139 tests `train_loss - min_loss < tol`.
- Limit of 200 passes. Metrics: seconds **and** full passes; share of problems solved against each.
- Competitors SVRG, SAGA, L-Katyusha, stochastic L-BFGS, tuned over 10 values; the authors' own methods with default values. **No Adam** in the convex experiments.

**Can it be reproduced here? Checked on a9a** (exact Newton solution in double precision, numerical):

| nu | Published minimum | Ours, binary | Ours, two-class softmax at lam = 2 nu |
|---|---|---|---|
| 1e-2/n | 0.32277487661 | 0.32277473627 | 0.32277473627 |
| 1e-1/n | 0.32359092986 | 0.32359090964 | 0.32359090964 |

The published minimum is higher by 1.4e-7 and 2.0e-8: harmless at 1e-4, too coarse for a target of 1e-6. Use our own reference value.

**Published passes to an absolute gap of 1e-4** (computed from the published files at nu = 1e-2/n; one seed; best of the 10 tuned values, which favours the tuned methods; SVRG-type epochs counted as two passes, as the
paper does; opened datasets only):

| Dataset | SAGA | SVRG | L-Katyusha | stochastic L-BFGS | SketchySAGA (SSN) | SketchyKatyusha (SSN) |
|---|---|---|---|---|---|---|
| a9a | 57 | 116 | 62 | 48 | 8 | 10 |
| w8a | 24 | 52 | 70 | 18 | 25 | 42 |
| rcv1 | 48 | 98 | 140 | 90 | 49 | 62 |
| real-sim | 50 | 100 | 164 | 40 | 39 | 66 |

Second-order stochastic methods are therefore the serious competitors, not only SAGA; on w8a the tuned classical ones win. The published SketchySAGA seconds for these four are 0.8 to 10 s on the authors' machine.

**Twenty problems can be compared directly with the published curves**, because they have an official training file and no random features: a1a to a9a, w1a to w8a, gisette, madelon, rcv1.binary (epsilon would be the 21st). For the
others the random split or features must be drawn again, so the problem is only similar. The repository has no licence file: cite its figures, do not copy its files into ours.
**The result files of unopened datasets (madelon, gisette, splice...) contain their optimum. They were not read, and must stay unread until the freeze.**

**Feasibility** (sizes by a header request, nothing downloaded): epsilon 3.9 GB compressed, more than the free disk; HIGGS 1.4 GB compressed and SUSY 0.5 GB, but 42 GB and 36 GB once the random features are formed. These three are
out; 31 remain. webspam unigram 93 MB, 0.7 GB dense in memory; gisette 22 MB; the others small.

**SketchySGD** (https://arxiv.org/pdf/2211.08597 , Table 2 p. 21, Appendix E): logistic on ijcnn1-rf (2,500), real-sim, susy-rf (1,000), and HIGGS-rf (10,000; 840 GB); ridge regression on E2006-tfidf, YearPredictionMSD-rf,
yolanda-rf; nu = 1e-2/n_tr, unit rows, batch 256, 40 full gradients. Adam is compared only on its neural networks (Section 5.5). It adds nothing to PROMISE for us.

## 3. Who uses which dataset

Eighteen reference papers asked for (Catalyst counts once: conference and journal versions merged).

| Paper | Place read | Convex problems on real data | Ridge |
|---|---|---|---|
| SAG, arXiv:1309.2388 | Table 2, p. 17 | quantum, protein (KDD Cup), covertype, rcv1, news20.binary, spam, rcv1 full, sido, alpha; binary logistic; metric = effective passes | 1/n |
| SAGA, 1407.0202 | Sec. 6, p. 8 | MNIST (binary), covtype, ijcnn1; Million Song (least squares) | value not given |
| SVRG, NIPS 2013 | Sec. 5, p. 7 | **MNIST 10 classes**; rcv1, covtype, protein (KDD Cup); **CIFAR-10 10 classes** | 1e-4; 1e-5; 1e-3 |
| SDCA, 1209.1873 | Sec. 8, p. 22 | astro-ph, CCAT (rcv1), cov1 (covertype); smoothed hinge | several |
| Prox-SVRG, 1403.4699 | Table 1, p. 13 | rcv1, covertype, sido0; logistic with l2 and l1 | 1e-4, 1e-5, 1e-4 |
| Katyusha, 1603.05953 | Sec. 7; App. B, p. 27 | adult (a9a), web (w8a), mnist (class 1), rcv1, covtype, sensit combined; **ridge and lasso, not logistic** | 1e-4 to 1e-7 |
| Catalyst, 1506.02186 and 1712.05654 | p. 8; table p. 30 | real-sim, rcv1, ocr; then covtype, alpha, real-sim, rcv1, MNIST and CIFAR features (one class against the rest) | mu/L = 0.1/n, 1e-3/n, 0; then 1/(2^k n) |
| MISO, 1402.4419 | Table 1, p. 20 | covtype, alpha, ocr, real-sim, rcv1, webspam (trigram) | 1/n (also 0.1/n, 10/n) |
| L-SVRG, 1901.08689 | Sec. 5, p. 7 | a9a, w8a, mushrooms, phishing, cod-rna | several |
| SARAH, 1703.00102 | Table 3, p. 7 | covtype, ijcnn1, news20.binary, rcv1 | 1/n, "as is common practice" |
| Byrd et al., 1401.7020 | Sec. 4, p. 17-22 | rcv1 (own version); **speech, 129 classes**, 191,607 x 235 (provided by Google, not public as far as I know: not verified) | none in the objectives read |
| Moritz et al., 1508.02087 | Sec. 6 (p. 6) | Million Song (ridge), rcv1 (SVM); Netflix (not convex) | 1e-3; 0 |
| Roosta and Mahoney I, 1601.04737 | Table 2, p. 24 | none: three synthetic matrices (part II, 1601.04738: no dataset found) | not applicable |
| Bollapragada et al., 1609.08502 | Table 5.1, p. 22 | MNIST (even/odd), covertype, mushrooms, CINA, gisette, one synthetic | 1/n |
| **Adam**, 1412.6980 | Sec. 6.1, p. 5; Fig. 1, p. 6 | **MNIST 10 classes; IMDB, 10,000 word counts** | "L2-regularized", value not given |
| **AMSGrad**, 1904.09237 | Sec. 5, p. 7 | **MNIST 10 classes** | not mentioned |
| Sophia, 2305.14342 | text searched | none (language models) | not applicable |
| SOAP, 2409.11321 | text searched | none (language models) | not applicable |

Five more sources read: Finito (1407.2710, p. 7: ijcnn1, covtype, MNIST, Million Song, slice localization), accelerated Prox-SDCA (1309.2375: the three of SDCA), Benchopt, PROMISE, SketchySGD.

**Frequency** (papers using the raw source, any loss or version; out of the 18, then out of all 23)

| Dataset | /18 | /23 | In our study |
|---|---|---|---|
| covertype | 10 | 13 | opened |
| rcv1 | 10 | 13 | opened |
| MNIST | 7 | 8 | opened (development) |
| alpha (Pascal challenge) | 3 | 3 | no |
| ijcnn1 | 2 | 6 | opened |
| news20.binary | 2 | 4 | only the 20-class version |
| adult / a9a | 2 | 4 | opened |
| real-sim | 2 | 4 | opened |
| w8a, mushrooms | 2 | 3 | opened |
| Million Song (regression) | 2 | 3 | outside our class |
| protein (KDD Cup 2004), sido, CIFAR-10, ocr | 2 | 2 | no |
| phishing | 1 | 2 | opened |
| gisette, webspam, astro-ph | 1 | 2 | no |
| cod-rna | 1 | 1 | opened |
| IMDB, quantum, spam, CINA, speech, sensit combined | 1 | 1 | no (we have sensit "seismic") |
| madelon, SUSY, HIGGS | 0 | 2 | no |
| criteo, epsilon, german, splice, sonar, svmguide3 | 0 | 1 | no |

**Used by others and missing from ours**: alpha, news20.binary, KDD Cup protein, sido, ocr, CIFAR-10, gisette, webspam, madelon, SUSY, HIGGS, IMDB.

**Ours and used by none of the 23 as a classification problem**: connect4, covtype with 7 classes, letter, pendigits, protein (LIBSVM), satimage, sensorless, shuttle, usps, digits, news20 with 20 classes. So every multiclass
problem of the study except MNIST. They are ordinary public datasets, but they cannot be called the benchmarks of this field.

**False friend**: "protein" in SAG and SVRG is the KDD Cup 2004 set (145,751 x 74, binary). LIBSVM's `protein` (17,766 x 357, 3 classes) is another dataset.

## 4. Adam's own convex problems

- Text (p. 5): "We evaluate our proposed method on L2-regularized multi-class logistic regression using the MNIST dataset." Batch 128. Step alpha / sqrt(t). "The hyper-parameters, such as learning rate and momentum, are searched
  over a dense grid and the results are reported using the best hyper-parameter setting." Compared with SGD with Nesterov momentum and AdaGrad.
- Figure 1 (p. 6, looked at as an image): 45 passes on MNIST, training cost about 0.26 for Adam at the end; about 170 passes on IMDB, about 0.24. Read by eye. Raw training cost, no gap to the optimum.
- IMDB: "bag-of-words (BoW) feature vectors including the first 10,000 most frequent words"; **all curves of the figure use 50 % dropout**. With dropout the objective is no longer our finite sum: a run without dropout is an adaptation
  and must be called so. Ridge and feature scaling are not given: they must be fixed by us in advance.
- AMSGrad (p. 7): MNIST, batch 128, alpha / sqrt(t), beta1 = 0.9, beta2 in {0.99, 0.999}, grid search. DeepOBS (ICLR 2019; its page says it is no longer maintained) also has `mnist_logreg` and `fmnist_logreg`, **without
  regularization** (`fmnist_logreg.py`), so without the ridge on which our method relies.
- Consequence: the Adam of the final test should have the step alpha / sqrt(t) among its tuned schedules, and should be run to 1e-6 even if it fails there, so that "does not reach" is measured and not assumed.

IMDB is feasible: 25,000 training reviews, balanced (https://ai.stanford.edu/~amaas/data/sentiment/). The Keras copy is one file of 17 MB, words already ranked by frequency (https://keras.io/api/datasets/imdb/). The original archive
is 84 MB, but holds one file per review (100,000 reviews): never unpack it here, the account has about 12,000 files left.

## 5. Recommendation

In this order, all fixed in writing before the freeze, counts printed by problem and by source, opened and fresh apart.

1. **PROMISE, the 31 feasible logistic problems**, with its rules: unit rows, its random features, lam = 0.02/n and 0.2/n, batch 256, absolute gap 1e-4. Add our own targets 1e-6 and 1e-9. Reason: the list is somebody else's, which answers the
   question of the user; published curves of strong competitors exist. Fresh sources in it: german.numer, madelon, sonar, splice, svmguide3, webspam, and gisette (apart, built from MNIST). Run tuned Adam, SAGA and
   SketchySAGA or SketchyKatyusha ourselves.
2. **Adam's two convex problems**: MNIST with 10 classes (labelled "already opened") and IMDB with 10,000 word counts (fresh). Reason: the only place where the claim "better than Adam" meets problems that Adam's authors chose.
3. **Benchopt's grid without intercept**: adult, ijcnn1, madelon, news20.binary, rcv1, raw and scaled, lam = 0.2/n, 2/n, 20/n: 30 problems. Report **seconds** to 1e-4, 1e-6 and 1e-10 (relative) against scikit-learn's solvers on the same
   machine, whatever it shows. Reason: it is the recognized judge in time, our known weak point.
4. Optional: SVRG's CIFAR-10 with 10 classes, ridge 1e-3 (lam = 1e-3, no factor 2 since it is already a softmax). The wide shape stores one 3,072 x 3,072 matrix per pair of classes: 45 matrices, 3.4 GB, plus 1.2 GB of data. Heavy.
5. Keep the planned LIBSVM multiclass datasets only as a secondary "wider LIBSVM" table: the recognized lists contain almost no multiclass problem, and nothing else would test K > 2 on fresh data.

## 6. Risks

- PROMISE has nine sources already opened (adult, web, covtype, ijcnn1, mushrooms, phishing, rcv1, real-sim, 20 newsgroups). A good result there is no fresh evidence.
- Four of its six fresh sources are tiny (sonar: 166 training rows, fewer than one batch of 256; german, splice, svmguide3: 800 to 1,243). There a stochastic method is a nearly deterministic one, and Newton's method is trivial.
- Unit rows are not the scaling of our protocol (features divided by their root mean square). The method was developed under another scaling: a real test of robustness, which may fail.
- news20.binary has 1.36 million columns: above the limit of one million parameters of rule A4.7, to be lifted explicitly for lists 1 and 3.
- Three definitions of the gap: absolute (PROMISE), relative to the optimal value (Benchopt), relative to the initial gap (ours). Never mix them in one table.
- The ridge factor 2 applies to binary problems only (item 6 of the overview).

## 7. Not checked

- Published journal versions (only arXiv versions, and the NIPS file for SVRG). Tables other than PROMISE's Table 20 and Adam's Figure 1 were read from extracted text, not as images.
- The number of citations of each benchmark. Whether LIBSVM's `splice` and `dna` come from the same raw data (both are DNA splice problems: probable, not verified); if so, do not count both.
- Reproduction of PROMISE's optimum on any dataset other than a9a. Time and memory of our method on any problem named here: sizes above are computed from dimensions, nothing was run.
- Availability of alpha, ocr, sido, quantum, KDD Cup protein, spam and astro-ph today.
- Convex experiments of other papers of the field (Finito and accelerated Prox-SDCA were the only additions).
