# Recognized benchmarks where Adam is compared: deep learning (survey 2 of 4)

Written 25 December 2026. Sources were opened as PDF text or raw files; "p." is the PDF page. No dataset file was downloaded and
nothing was run. "Not verified" marks what was not opened. "My reading" marks an inference.

## 1. Overview

1. **The candidate runs on none of the scored deep-learning benchmarks.** Every scored problem of DeepOBS, Crowded Valley, AlgoPerf,
   the Benchopt ResNet benchmark and the speed records is a neural network, except one synthetic quadratic. The candidate needs a
   softmax loss on a model linear in its parameters. A win over Adam "in deep learning" cannot be claimed or tested with it.
2. **There are recognized convex problems, with Adam as the reference, that do fit.** Four sources:
   - the Adam paper's own first experiment: L2-regularized softmax regression on MNIST, then logistic regression on IMDB bag of words;
   - `mnist_logreg` and `fmnist_logreg`, distributed with DeepOBS (but outside its two scored sets);
   - a suite of 12 LIBSVM softmax regressions, used against tuned Adam in D-Adaptation (its PDF p. 11) and again in Schedule-Free;
   - linear probes (last layer trained on frozen features), used against tuned Adam and SGD in the DoG paper.
3. **The study's Adam is too weakly tuned for these communities.** It has one schedule only, `lr_0/(1 + t/t_0)` with `t_0` = one pass, and
   beta1, beta2, eps fixed. The Adam paper itself uses `1/sqrt(t)`; Crowded Valley uses four schedules; Choi et al. tune all four
   hyperparameters. This must be repaired before the freeze (Section 5).
4. **Counting passes will be attacked.** AlgoPerf rejects gradient counts in print and scores seconds. In seconds the candidate is often slower
   today (coordinator's fact 2).

## 2. DeepOBS and Crowded Valley

### DeepOBS (Schneider, Balles, Hennig, ICLR 2019) https://arxiv.org/abs/1903.05499
Scored problems (Appendix A, p. 14) and published Adam results (table of the last page of Section 4, p. 9; mean of 10 seeds, best rate):

| | problem | batch | epochs | Adam: performance | Adam: epochs to target |
|---|---|---|---|---|---|
| P1 | quadratic, 100 dimensions | 128 | 100 | loss 87.11 | 39.9 |
| P2 | MNIST, VAE | 64 | 50 | loss 27.83 | 1.0 |
| P3 | Fashion-MNIST, CNN 2c2d | 128 | 100 | 92.34 % | 40.1 |
| P4 | CIFAR-10, CNN 3c3d | 128 | 100 | 84.75 % | 36.0 |
| P5 | Fashion-MNIST, VAE | 64 | 100 | loss 23.07 | 1.0 |
| P6 | CIFAR-100, All-CNN-C | 256 | 350 | 56.15 % | 152.6 |
| P7 | SVHN, Wide ResNet 16-4 | 128 | 160 | 95.25 % | 12.1 |
| P8 | War and Peace, character LSTM | 50 | 200 | 61.23 % | 62.8 |

- Tuning (p. 7): "evaluating on a logarithmic grid from alpha_min = 10^-5 to alpha_max = 10^2 with 36 samples", then "ten times with different
  random seeds". Adam's betas and eps stay at default; no schedule is mentioned there. Metrics: test accuracy or loss, train loss, epochs to a
  fixed target, learning-rate sensitivity, and a measured wall-clock ratio to SGD (Section 2, p. 4).
- **Problems linear in the parameters.** `mnist_logreg` and `fmnist_logreg`: softmax regression, 784 inputs, 10 classes, with a bias, started at
  zero. Source: `deepobs/tensorflow/testproblems/_logreg.py`, lines 11-25, and line 14 of the two problem files: "No regularization is used and
  the weights and biases are initialized to ``0.0``." Both are convex. Batch 128, 50 epochs: `deepobs/config.py`, branch `develop`; the same for
  MNIST in Cockpit (arXiv:2102.06604, p. 28).
- `quadratic_deep` is convex, but is a quadratic with noise, not a softmax loss: `0.5 (theta - x)^T Q (theta - x)`, 1000 samples, 90 eigenvalues in
  (0,1), 10 in (30,60) (`quadratic_deep.py` lines 54-103, `datasets/quadratic.py` line 43). The candidate does not apply.
- **The two logistic problems are not scored.** They are absent from both sets in `config.py`, and the public baselines
  (https://github.com/fsschneider/DeepOBS_Baselines) hold only P1 to P8.
- Published use of `mnist_logreg` with Adam: BackPACK (ICLR 2020, arXiv:1912.10985), Table 2 p. 18 (7,850 parameters), Table 3 p. 18 (Adam's
  rate 2.98e-4), curves in Figure 10 p. 19. No number is printed for the final loss. Cockpit calls it one of "two convex DeepOBS problems".
- Fashion-MNIST softmax regression against tuned Adam also appears in arXiv:2001.06130, Section on logistic regression, PDF p. 4 (batch 128).

### Descending through a Crowded Valley (Schmidt, Schneider, Hennig, ICML 2021) https://arxiv.org/abs/2007.01547
- Same eight problems, batches and epochs (Table 1). Approximate time of one Adam run on a Tesla K80: P1 under 1 min, P2 10 min, P3 20 min,
  P4 35 min, P5 20 min, P6 4 h, P7 3 h 30, P8 5 h 30. **No logistic problem.**
- Budgets (Section 2.3): one run at defaults, then 25, 50 and 75 random-search runs; one seed for tuning, ten for the result.
- Adam's space (Table 4, p. 13): alpha LU(1e-4, 1), beta1 LU(0.5, 0.999), beta2 LU(0.8, 0.999); eps fixed at 1e-8.
- Schedules (Section 2.4): constant, cosine, cosine with warm restarts, trapezoidal.
- Adam, large budget, no schedule (Table 6, p. 27): 86.58, 27.77, 91.69 %, 82.95 %, 23.06, 54.84 %, 94.84 %, 61.97 % for P1 to P8.
- Conclusion: "Adam remains a viable (but also not a clearly superior) choice for many problems".

## 3. AlgoPerf and small benchmarks

### AlgoPerf (Dahl et al., arXiv:2306.07179; results: ICLR 2025, arXiv:2502.15015)
- Current workloads (`docs/DOCUMENTATION.md`, lines 802-812, https://github.com/mlcommons/algorithmic-efficiency): Criteo 1TB DLRM, fastMRI U-Net,
  ImageNet ResNet-50 and ViT, LibriSpeech Conformer and DeepSpeech, OGBG GNN, WMT Transformer, FineWeb-edu language model. All are networks.
- Rule: wall-clock time to a fixed validation target, on fixed hardware. Paper: 8 V100, 20 trials x 5 studies (p. 34). First competition: 5 trials x 5
  studies. Now: 4 A100 of 40 GB, 5 trials x 3 studies (lines 732-758, 974-976).
- Targets came from AdamW, NadamW, Nesterov and heavy ball with 200 trials each round (lines 1000-1010).
- Published: Distributed Shampoo is 27.87 % faster than the NadamW baseline; Schedule-Free AdamW 7.76 % faster without tuning (Table 6, p. 21).
- Cost: "3469 h per external tuning submission" on 8 V100 (Appendix A.3, p. 15). **Not feasible here. The candidate does not apply.**
- On counting (Section 4.1.1, p. 27): "Counting gradient computations is similarly meaningless since submissions can vary in what derivatives (if any) they
  compute".

### Benchopt ResNet18 (arXiv:2206.13424, Section 5, pp. 8-9; https://github.com/benchopt/benchmark_resnet_classif)
CIFAR-10, SVHN, MNIST; SGD, Adam, Lookahead; test error against seconds; Adam rate 0.001, decoupled decay 0.02, batch 128 (Table F.2). The best SGD
gets 4.45 % on CIFAR-10. The candidate does not apply. The paper's L2 logistic benchmark (Table D.2, p. 26: ijcnn1, madelon, news20.binary, criteo) fits
the candidate but contains **no Adam** (solver list, Table D.1), so it belongs to the convex survey.

### Speed records and small models
- CIFAR-10 airbench (https://github.com/KellerJordan/cifar10-airbench): 94 % in 2.59 s on one A100. Its reference is Nesterov SGD, then Muon, not
  Adam. Would run on a 24 GB card (my reading).
- Modded-NanoGPT main track: 8 H100. **Optimization track** (`records/track_3_optimization/README.md`): fewest steps to 3.28 validation loss, slow methods
  allowed, one forward-backward per step. Adam: 5625 steps, "most likely undertuned"; first Muon entry 3600. Written for A100 or H100; memory and time on a
  24 GB card not verified.
- nanoGPT character Shakespeare: "about 3 minutes" on one A100, validation loss 1.4697 (README). A demonstration, not an optimizer benchmark.

The candidate applies to none of them.

## 4. Convex problems with Adam as reference, and last-layer problems

| source | problem | Adam's treatment | fits the candidate? |
|---|---|---|---|
| Adam paper, Section 6.1, p. 5 | L2 softmax regression, MNIST, batch 128, about 45 passes | step alpha/sqrt(t) | yes; MNIST is already opened; the ridge value is not given |
| same | IMDB reviews, 10,000 most frequent words, 50 % dropout, about 160 passes | same | yes without dropout; with dropout a table of stored residuals loses its meaning |
| AMSGrad (ICLR 2018), arXiv:1904.09237, p. 7 | softmax regression, MNIST, batch 128 | alpha/sqrt(t), grid on alpha, beta2 in {0.99, 0.999} | yes, opened data |
| D-Adaptation, arXiv:2301.07733, Section 7.1 p. 11, Table 3 p. 40 | 12 LIBSVM softmax regressions, batch 16, 100 epochs, no decay, 10 seeds, training accuracy | grid on the rate, tenfold cuts at 60, 80, 95 epochs | mostly (below) |
| Schedule-Free, arXiv:2405.15682, Section 4.3 p. 12, G.1 p. 30 | the same 12, batch 16, 100 epochs | power-of-two grid on the rate, linear decay baseline, betas 0.9 / 0.95 | mostly |
| DoG (ICML 2023), arXiv:2302.12022, Section 4.4 p. 13 | linear probes on features of its vision models | tuned Adam in the legend of Figure 5; settings printed for its VTAB fine-tuning are cosine, 20K steps, batch 128 (not confirmed for the probes) | yes when classes are few |

**The 12-problem suite** (Figure 2 of D-Adaptation, Figure 8 of Schedule-Free): sensorless, aloi, dna, glass, iris, letter, pendigits, smallNORB, usps, vehicle,
vowel, wine. Four are opened (sensorless, letter, pendigits, usps). Sizes from the LIBSVM index: dna 2,000 x 180, 3 classes; glass 214 x 9, 6; iris 150 x 4,
3; smallNORB 24,300 x 18,432 (or 2,048 reduced), 5; vehicle 846 x 18, 4; vowel 528 x 10, 11; wine 178 x 13, 3; aloi 108,000 x 128, 1,000. `dna` and
`smallnorb` are already in Amendment 8. Aloi is out of reach: one matrix per pair of classes means 499,500 matrices.
Tuned Adam's final training accuracy in D-Adaptation: aloi 94.1, dna 100.0, glass 72.0, iris 98.3, letter 77.8, pendigits 96.2, sensorless 89.5, smallNORB 92.9,
usps 98.6, vehicle 82.1, vowel 77.4, wine 100.0. Prodigy (arXiv:2306.06101) also reports 12 classification sets, but with a margin loss and full batches.

**Training only the last layer** is an established evaluation, normally solved by L-BFGS or SGD, not Adam: CLIP (arXiv:2103.00020, p. 38: scikit-learn's L-BFGS, 1,000
iterations, ridge swept from 1e-6 to 1e6); Kornblith et al. (arXiv:1805.08974, p. 15: L-BFGS, 45 ridge values, warm starts); SimCLR (arXiv:2002.05709, p. 15) and
DINOv2 (arXiv:2304.07193, Appendix B.3): SGD. The real rival there is L-BFGS along a path of ridge values.

**A convex problem as a component of deep training:** Abreu et al., arXiv:2510.09378, p. 3 and p. 8, minimize the loss of the linearized network at each outer step,
"still convex". There the "features" are Jacobians of a 150M-parameter model, so the candidate cannot run. Kunstner et al., arXiv:2402.19449, p. 14, train only the
last layer of a frozen transformer and study softmax linear models with many classes, where Adam beats gradient descent; the number of class pairs rules the candidate
out (my reading).

**Three mismatches to settle in writing.** (a) DeepOBS and the 12-problem suite use no ridge. On separable data (Adam reaches 100 % on dna and wine) no
minimizer exists and "relative gap 1e-6" has no meaning. Adding `lam = 1/n` makes a new problem and must be called a variant. (b) They have a bias; the study has none.
(c) They score accuracy or loss after a fixed number of epochs, where all good methods may tie.

## 5. What Adam must be given

| source | budget | tuned | schedule |
|---|---|---|---|
| DeepOBS | 36 rates, 1e-5 to 1e2 | rate | none mentioned |
| Crowded Valley | 1, 25, 50, 75 runs | rate, beta1, beta2 | four |
| AlgoPerf, now | 5 trials x 3 studies | any, one space for all workloads | free |
| Choi et al., arXiv:1910.05446 | 10, 50 or 100 trials | rate, beta1, beta2, eps, decay | linear decay, tuned |
| Sivaprasad et al., arXiv:1910.11758 | every budget up to 100 | rate alone, or all | constant or polynomial decay |

- Choi et al.: the search space "may be the single most important factor explaining the rankings" (p. 1); studies that fix eps = 1e-8 must "defend that choice" (Section 5, p. 8).
  Example space, CNN on Fashion-MNIST (Table 7, p. 15), final: alpha/eps in [0.1, 10], 1-beta1 in [1e-3, 1], 1-beta2 in [1e-4, 1], eps in [1e-6, 1e-2].
- Sivaprasad et al.: tuning only Adam's rate is the best choice at small budgets. Their priors (Table 2, p. 6): rate log-normal(-2.69, 1.42), 1-beta log-uniform(-5, -1),
  eps log-uniform(-8, 0). They recommend showing performance as a function of the budget.

**Proposed specification.** (1) Rate: at least the 24 values already granted, box 1e-5 to 1e2. (2) Schedules: constant, 1/sqrt(t), cosine to zero, linear to zero, with
the horizon tuned (for example 5, 10, 20, 50, 100 passes), plus the present one. (3) A second arm with 75 random draws of rate, beta1, beta2, eps. (4) Measured down to
1e-6 and 1e-9; report where it stops. "Adam does not reach 1e-6" must be measured, since a rate that decays to zero removes the noise floor argument. (5) Batch size
free for Adam in one arm. (6) Curves of the result against the number of trials, and the candidate's default against tuned Adam. (7) Passes and seconds together,
same language, same machine; one GPU arm for both methods.

## 6. The sceptical reviewer

Likely objections, strongest first:
1. "This is a convex solver for softmax regression. The rivals are L-BFGS, SAGA and Newton, not Adam. Beating Adam at 1e-6 is expected of any
   variance-reduced or second-order method."
2. "Nobody needs 1e-6 in learning; at the accuracy that matters the methods tie." The candidate must be shown at 1e-2 and 1e-3 and in test accuracy.
3. "Passes hide the cost of an update. In seconds you lose."
4. "Adam had one schedule and stopped at 1e-3 by decision of the authors."
5. "Variance reduction is known to fail in deep networks" (Defazio and Bottou, arXiv:1812.04529: "naive application of the SVRG technique and related
   approaches fail"). A later paper reports gains over AdamW with a damped SVRG (arXiv:2311.05589).

**Smallest answers.** To "is it Adam's own ground?": Fashion-MNIST softmax regression in the DeepOBS setting, plus the IMDB problem of the Adam paper.
To "is it useful in deep learning?": a last layer on frozen features of a standard network, 10 classes, in seconds, against tuned Adam **and** L-BFGS over a path of ridge values.
To "does it train networks?": DeepOBS P3 (Fashion-MNIST 2c2d) or P4 is the smallest recognized test. The candidate cannot enter it; a version with a table only on the last
layer would be another method, with stored residuals made stale by moving features. The claim should therefore read: *for softmax regression with
a ridge, including the last layer on frozen features*, and say that networks are not covered.

## 7. Recommendation, in order

1. `fmnist_logreg` (60,000 x 784, 10 classes, about 31 MB, MIT licence): the best single addition. Run it twice: as published (no ridge, bias, batch 128, 50 epochs,
   loss and test accuracy) and with `lam = 1/n` to 1e-6. Memory (my arithmetic, single precision): 45 matrices of 784 x 784, about 110 MB, plus one weight per row and pair of classes, about 108 MB.
2. The 12-problem suite without aloi, with its own settings (batch 16, 100 epochs, 10 seeds, training accuracy) and with the ridge. The seven unopened ones include
   four with fewer than 900 rows: print them apart from the large ones and never let them carry the count.
3. IMDB, 25,000 training reviews (size from arXiv:1910.11758, Appendix A), 10,000 words, without dropout, stated as a variant.
4. One frozen-feature problem with 10 classes (CIFAR-10 features): details in the survey on last layers.
5. Report MNIST (Adam paper, AMSGrad, `mnist_logreg`) as development data, never as fresh.
6. No neural network row, and an explicit sentence saying why.

## 8. Not checked

- Ridge of the Adam paper's MNIST experiment: absent from Section 6.1; the rest of the paper was not searched.
- Whether the candidate runs correctly with `lam = 0`, with a bias, or at batch 16: code not tested.
- Run times on this card, and memory of the NanoGPT optimization track at 24 GB.
- Whether DeepOBS baselines for the logistic problems exist elsewhere (BackPACK says DeepOBS provided them; the public repository lacks them).
- Formulas and tables were read in extracted text, not on rendered pages. Accuracies in the D-Adaptation figure are read from the legends.
- The study's Adam was read in `adam/bench/methods/adam.py` and Section 5 of the protocol; amendments that may change its tuning were not all read.
- Venues of D-Adaptation, DoG, Schedule-Free and Crowded Valley are from memory.
