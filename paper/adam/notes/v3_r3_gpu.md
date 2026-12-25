# CT-Adam on a graphics card, against torch.optim.Adam (third design round, "gpu")

Every figure is a development result: opened datasets, design seeds. "ct12" = `adam/recognized/ct12_torch.py`, the engine ct_adam12 written in PyTorch. Problems: softmax heads on dense features, ridge 1/n (1e-4 for the MNIST problems), D = (K-1) d.
Gap = (F - min F) / (F(0) - min F), computed in double precision outside the timed runs. A "read" is one row whose gradient is computed; "passes" = reads / n. ct12 also uses the features of the rows just read a second time for its curvature; it keeps them for that, so no feature is asked for again.
The first pass and the batch rule of ct_adam12 were still open when this was measured: the figures are those of the engine of 25 December, 15:30.

**In short.** The engine runs on a card and on a CPU and reads the same number of rows as the numpy version. Whether it saves *seconds* against a tuned torch.optim.Adam depends on the accuracy asked and on the price of reading a row:

| situation (12 problems, or 2 for the last three lines) | against tuned Adam | against the best full method (exact Newton, L-BFGS) |
|---|---|---|
| features stored on the card, gap 1e-3 | Adam faster on 10 of 12 | slower on 12 of 12 |
| features stored on the card, gap 1e-6 | ct12 faster on 12 of 12 | slower on 11 of 12 |
| features computed at every read, gap 1e-3 | ct12 faster above 0.04 microseconds per row (cnnt) or at any price (cnnr); 8 and 13 times faster at the highest price | ct12 faster above 0.08 to 0.14 microseconds per row |
| the same, gap 1e-6 | Adam does not reach it | ct12 faster above 0.2 to 0.3 microseconds per row |
| features computed once, then kept | nearly level at 1e-3: 1.5 and 1.1 times faster at the highest price | the same at 1e-3; at 1e-6 Newton is slightly ahead |

So the case for ct12 on a card is: a row costs a forward pass, the features can neither be kept nor change between two visits, and n is large. With stored features and D <= 1,024, exact Newton is the method to use.
One defect of the engine was found on the way, in numpy too: on one problem with D/n = 0.075 a third of the seeds (4 of 12) stay above 1e-6 within the 9 passes allowed; a smaller limit on the length of the steps repairs it (section 3).

## 1. The engine
`CTAdamHead` in `adam/recognized/ct12_torch.py`: `fit(X, y)`, or `ask()` (which rows) / `tell(features, labels)` (one update), usage example at the top of the file. Shapes: D <= 1,024 (inverse or Cholesky factor on the card) and larger D (conjugate gradients). The rules that may still change are three short functions
at the top (`batch_rule`, `first_pass_matrix`, `first_pass_rate`).

What is computed differently from numpy, not what is computed: the rows of the updates up to the next check of the table are chosen on the host and sent together; the table is one array read and written by one kernel each; the matrices of all pairs of classes are formed from one selection of rows.

**Same reads as numpy.** Same batch, same constants, seeds 0 to 4 (rf10 at batch 1,125: 0 to 3; batch 2,048 of the last two: 0 and 1); passes at the first update that reaches the gap, median (in brackets: seeds that reach it within the 8 passes allowed, 12 for D > 1,024):

| problem | D | batch | numpy 1e-3 | PyTorch 1e-3 | numpy 1e-6 | PyTorch 1e-6 |
|---|---|---|---|---|---|---|
| codrna | 8 | 128 | 0.408 | 0.389 | 1.84 (5 of 5) | 1.74 (5 of 5) |
| codrna | 8 | 2048 | 0.826 | 0.826 | 2.34 (5 of 5) | 2.33 (5 of 5) |
| ijcnn1 | 22 | 128 | 0.638 | 0.597 | 1.82 (5 of 5) | 1.73 (5 of 5) |
| ijcnn1 | 22 | 2048 | 0.778 | 0.778 | 2.3 (5 of 5) | 2.34 (5 of 5) |
| shuttle | 54 | 128 | 1.42 | 1.36 | 2.75 (5 of 5) | 2.69 (5 of 5) |
| shuttle | 54 | 2048 | 2.97 | 2.8 | 5.23 (5 of 5) | 4.86 (4 of 5) |
| seismic | 100 | 128 | 0.994 | 0.994 | 3.34 (5 of 5) | 3.37 (5 of 5) |
| seismic | 100 | 2048 | 2.16 | 2.23 | 3.53 (5 of 5) | 3.87 (5 of 5) |
| connect4 | 252 | 128 | 0.981 | 0.961 | 3.07 (5 of 5) | 3 (5 of 5) |
| connect4 | 252 | 2048 | 1 | 1 | 3.28 (5 of 5) | 3.27 (5 of 5) |
| w8a | 300 | 128 | 2.24 | 1.88 | 5.28 (5 of 5) | 5.17 (5 of 5) |
| w8a | 300 | 2048 | 3.01 | 3.01 | 6.21 (5 of 5) | 6.35 (4 of 5) |
| protein | 712 | 128 | 2.71 | 2.71 | 5.28 (5 of 5) | 5.62 (5 of 5) |
| protein | 712 | 2048 | 2.42 | 2.43 | 7.95 (3 of 5) | 7.4 (4 of 5) |
| mnist2 | 717 | 128 | 1.53 | 1.61 | 2.99 (5 of 5) | 3.04 (5 of 5) |
| mnist2 | 717 | 2048 | 1.79 | 1.79 | 3.16 (5 of 5) | 3.14 (5 of 5) |
| rf10 | 4500 | 2048 | 4.25 | 4.22 | - (1 of 2) | - (1 of 2) |
| mnist10 | 6453 | 2048 | 2.11 | 2.13 | 3.46 (2 of 2) | 3.45 (2 of 2) |
| rf10 | 4500 | 1125 | 2.77 | 2.65 | 5.51 (3 of 4) | 4.91 (3 of 4) |

Ratio PyTorch / numpy of the medians: median 0.996, smallest 0.84, largest 1.10.

The random numbers of the two versions differ, and the medians of five seeds are noisy. On made-up data (n = 6,000, D = 20, batch 128, 60 seeds) the means to 1e-3 and 1e-6 are 1.183 and 2.947 for numpy, 1.206 and 2.933 for PyTorch (standard errors 0.012 to 0.014), so the difference is at most 2 %. The test `test_ct12_torch.py` repeats this with 8 seeds, on a CPU and on a card, and checks the table and the ask/tell interface.

**Precision.** Features and products with them in single or in double precision; table, means and iterate always in double. Batch 128, card constants (below), 3 seeds, 12 passes, worst seed for the smallest gap:

| problem | smallest gap, single | smallest gap, double | reads to 1e-9, single | double |
|---|---|---|---|---|
| codrna | 8e-11 | below 1e-15 | 2.46 | 2.46 |
| ijcnn1 | 2e-14 | below 1e-15 | 2.2 | 2.2 |
| shuttle | 4e-11 | below 1e-15 | 3.93 | 3.89 |
| seismic | 1e-11 | below 1e-15 | 3.2 | 3.23 |
| connect4 | 7e-11 | below 1e-15 | 2.89 | 2.71 |
| w8a | 2e-12 | below 1e-15 | 6.72 | 6.72 |
| protein | 7e-13 | below 1e-15 | 5.42 | 5.63 |
| mnist2 | 3e-13 | below 1e-15 | 3.12 | 3.12 |

Single precision is enough for 1e-6 everywhere and for 1e-9 at batch 128; the reads do not change. At larger batches 1e-9 is missed on some problems within 12 passes (connect4 from 2,048 on); whether precision or the batch is the reason was not separated.

**Constants for the card.** Three things change on a card, both by default when the device is a card:
- *Batch* min(n/8, 8,192) (never less than the numpy rule). An update costs 0.6 ms at batch 128 and 2 to 5 ms at 8,192, for 64 times more rows, so fewer and larger updates win in seconds although they read more: on mnist2, 1.22 passes and 114 ms to 1e-3 at batch 1,024, against 1.67 passes and 41 ms at 7,500.
- *Payment of the curvature* up to 4 weights per row read instead of 1/4 to 1, and changes above 10 % instead of 30 %. The features are already on the card, so this costs almost no time and the reads fall: seismic at batch 128 needs 2.2 passes to 1e-6 instead of 3.4, connect4 2.0 instead of 3.0, protein 4.1 instead of 5.6. In the counted cost of the study (gradient + matrix passes) it is a loss: seismic 6.6 instead of 4.2.
  Paying everything (up to 45 weights per row with ten classes) saves at most 5 % of the reads and takes 1.1 to 2.7 times longer (cnnt, cnnr, cnnw, mnist10; seeds 0 to 2).
- *Longest step* after the first pass 0.3 instead of 1 (root mean square change of the logits). Reason in section 3, "Failures".

**torch.compile** on the three functions with many small kernels saves 18 to 23 % of the time per update at batch 128, 7 to 9 % at 2,048 on two problems of three, and nothing at 8,192 (one job, median of five runs; on shuttle the compiled version was slower at 2,048 and 8,192). It takes 1 to 4 s the first time, many times the length of a run. It is an option, off by default.

## 2. How the comparison was measured
- One process alone on a reserved workstation, data on the card (NVIDIA RTX 4000 Ada, 20 GB, for section 3; named in each table of section 4), torch 2.15. Launching a kernel costs about 2.5 to 4 microseconds there. The same comparison on two other cards (RTX 3090, RTX 4500 Ada), before the limit on the steps below was adopted, gave the same order between ct12 and Adam on the ten problems with D <= 1,024.
- No objective inside the clock: a first run keeps the iterates, then the run is repeated for exactly the number of updates that reached the gap, from the start (set-up included), three times. Compilation is not included.
- Seeds 2, 3, 4, median; a seed that misses the gap counts as infinite. L-BFGS and Newton have no seed.
- **Adam**: torch.optim.Adam, beta 0.9 and 0.999, one permutation per pass. Tuned for each problem, batch (64, 128, 512, 2,048, 8,192) and gap separately on seeds 0 and 1: 306 to 408 configurations of step and schedule (17 steps; cosine, exponential, inverse; 1.5 passes up to the budget) plus 51 with a constant step and an average of the iterates
  (not at batch 64). Budget 200 to 2,000 passes according to the batch, at most 200,000 updates. ct12: nothing tuned per problem.
- Three ways to run it: "closed form" (gradient written by hand, fused update: the fastest of fused, foreach and capturable), "autograd" (cross_entropy and backward, the usual loop) and "compiled" (one function for gradient and update). Closed form was timed to the gap; the two others are its number of updates times their time per update.
- L-BFGS: the faster of scipy's (values and gradients on the card) and torch.optim.LBFGS. Newton: exact D x D Hessian, the fastest of single and double precision; for D > 1,024 also with conjugate gradients.

## 3. Features stored on the card
**Relative gap 0.001: milliseconds [batch or variant; passes over the data]**

| problem | n, D | card | ct12, rule | ct12, best batch | Adam, closed form | Adam, autograd | Adam, compiled | L-BFGS | Newton |
|---|---|---|---|---|---|---|---|---|---|
| codrna | 59535, 8 | RTX 4000 Ada | 28.3 [7441; 1.67] | 26.8 [8192; 1.7] | 7.22 [2048; 3.92] | 13.9 [2048; 3.92] | 5.57 [2048; 3.92] | 7.16 [scipy; 25] | 2.92 [32; 4] |
| ijcnn1 | 49990, 22 | RTX 4000 Ada | 26.5 [6248; 1.67] | 26.3 [8192; 2.01] | 4.12 [2048; 2.54] | 7.56 [2048; 2.54] | 3.62 [2048; 2.54] | 2.62 [scipy; 13] | 2.97 [32; 5] |
| shuttle | 43500, 54 | RTX 4000 Ada | 116 [5437; 4.58] | 112 [8192; 6.01] | 39.7 [8192; 100] | 71.9 [8192; 100] | 38.4 [8192; 100] | 18.2 [scipy; 65] | 42.7 [32; 18] |
| seismic | 78823, 100 | RTX 4000 Ada | 42 [8192; 1.88] | 42 [8192; 1.88] | 12.7 [8192; 14.3] | 17.8 [8192; 14.3] | 12.4 [8192; 14.3] | 10.1 [scipy; 33] | 7.16 [32; 6] |
| connect4 | 67557, 252 | RTX 4000 Ada | 23.6 [8192; 1.21] | 23.6 [8192; 1.21] | 5.77 [8192; 9.09] | 9.4 [8192; 9.09] | 5.6 [8192; 9.09] | 6.31 [scipy; 19] | 76.8 [double_data; 3] |
| w8a | 49749, 300 | RTX 4000 Ada | 79.8 [6218; 4.17] | 79.8 [6218; 4.17] | 34.7 [2048; 18.5] | 55.3 [2048; 18.5] | 33.7 [2048; 18.5] | 15.6 [scipy; 34] | 15.8 [32; 8] |
| protein | 17766, 712 | RTX 4000 Ada | 33.9 [2220; 1.55] | 20.5 [8192; 2.25] | 7.35 [2048; 11.9] | 13.2 [2048; 11.9] | 6.43 [2048; 11.9] | 3.9 [scipy; 16] | 6.98 [32; 3] |
| mnist2 | 60000, 717 | RTX 4000 Ada | 40.6 [7500; 1.67] | 39.7 [8192; 1.69] | 38.1 [2048; 14] | 48.5 [2048; 14] | 36 [2048; 14] | 111 [scipy; 87] | 27.7 [32; 4] |
| rf_mnist2 | 60000, 800 | RTX 4000 Ada | 55.8 [7500; 1.99] | 55.8 [7500; 1.99] | 404 [2048; 146] | 499 [2048; 146] | 381 [2048; 146] | 178 [scipy; 125] | 45.3 [32; 5] |
| rf_seismic | 78823, 1000 | RTX 4000 Ada | 112 [8192; 2.37] | 112 [8192; 2.37] | 948 [2048; 352] | 1532 [2048; 352] | 896 [2048; 352] | 458 [scipy; 363] | 89.4 [32; 7] |
| mnist10 | 60000, 6453 | RTX 4000 Ada | 344 [7500; 2.77] | 337 [8192; 2.8] | 39.7 [2048; 14.3] | 47.2 [2048; 14.3] | 35.8 [2048; 14.3] | 178 [scipy; 95] | 671 [cg32; 5] |
| rf10 | 60000, 4500 | RTX 4000 Ada | 423 [7500; 5.22] | 401 [16384; 7.69] | 302 [2048; 143] | 462 [8192; 285] | 276 [2048; 143] | 317 [scipy; 216] | 3839 [full32; 27] |

ct12 (rule) is faster than Adam (closed form) on 2 of 12, Adam (autograd) on 4 of 12, L-BFGS on 3 of 12, Newton on 3 of 12 (a method that misses the gap counts as slower).

**Relative gap 1e-06: milliseconds [batch or variant; passes over the data]**

| problem | n, D | card | ct12, rule | ct12, best batch | Adam, closed form | Adam, autograd | Adam, compiled | L-BFGS | Newton |
|---|---|---|---|---|---|---|---|---|---|
| codrna | 59535, 8 | RTX 4000 Ada | 46.2 [7441; 2.68] | 38 [16384; 3.57] | 90.7 [8192; 188] | 172 [8192; 188] | 77.7 [8192; 188] | 15.6 [scipy; 55] | 4.14 [32; 6] |
| ijcnn1 | 49990, 22 | RTX 4000 Ada | 45.2 [6248; 2.73] | 38 [16384; 4.32] | 97.9 [2048; 66.5] | 195 [2048; 66.5] | 85.1 [2048; 66.5] | 3.51 [scipy; 18] | 3.48 [32; 6] |
| shuttle | 43500, 54 | RTX 4000 Ada | 198 [5437; 7.82] | 184 [8192; 10.1] | 612 [8192; 1619] | 1136 [8192; 1619] | 580 [8192; 1619] | 52.4 [scipy; 188] | 51.7 [32; 23] |
| seismic | 78823, 100 | RTX 4000 Ada | 70.7 [8192; 3.18] | 66.8 [16384; 4.5] | 1674 [8192; 1993] | 2405 [8192; 1993] | 1622 [8192; 1993] | 31.8 [scipy; 106] | 9.41 [32; 8] |
| connect4 | 67557, 252 | RTX 4000 Ada | 41.3 [8192; 2.09] | 39.8 [16384; 2.88] | 1988 [2048; 994] | 3887 [2048; 994] | 1888 [2048; 994] | 14.8 [scipy; 45] | 98.8 [double_data; 4] |
| w8a | 49749, 300 | RTX 4000 Ada | 139 [6218; 7.36] | 132 [8192; 8.49] | - | - | - | 97.1 [scipy; 210] | 23.3 [32; 12] |
| protein | 17766, 712 | RTX 4000 Ada | 77.5 [2220; 3.6] | 49.5 [8192; 6.21] | - | - | - | 67.8 [scipy; 276] | 17.9 [32; 8] |
| mnist2 | 60000, 717 | RTX 4000 Ada | 66.8 [7500; 2.83] | 65 [8192; 2.87] | - | - | - | 408 [scipy; 318] | 41.4 [32; 6] |
| rf_mnist2 | 60000, 800 | RTX 4000 Ada | 92 [7500; 3.28] | 91.9 [8192; 3.36] | - | - | - | 585 [scipy; 410] | 62.8 [32; 7] |
| rf_seismic | 78823, 1000 | RTX 4000 Ada | 203 [8192; 4.64] | 175 [16384; 5.68] | - | - | - | - | 127 [32; 10] |
| mnist10 | 60000, 6453 | RTX 4000 Ada | 552 [7500; 4.42] | 511 [16384; 6.52] | - | - | - | 528 [scipy; 280] | 1190 [cg32; 7] |
| rf10 | 60000, 4500 | RTX 4000 Ada | 622 [7500; 7.65] | 622 [7500; 7.65] | - | - | - | 1179 [scipy; 802] | 4966 [full32; 35] |

ct12 (rule) is faster than Adam (closed form) on 12 of 12, Adam (autograd) on 12 of 12, L-BFGS on 4 of 12, Newton on 3 of 12 (a method that misses the gap counts as slower).

Reading:
- **To 1e-3 the tuned Adam is faster than ct12 on 10 of 12 problems** (by 1.07 on mnist2 to 8.7 on mnist10), although it reads 1.5 to 27 times more rows: a pass at batch 2,048 or 8,192 takes it 0.4 to 3 ms. ct12 is 7.2 and 8.5 times faster on the two sets of random features rf_mnist2 and rf_seismic, where Adam needs 146 and 352 passes. Against the usual autograd loop ct12 is ahead on 4 of 12.
- **To 1e-6 ct12 is faster than Adam on 12 of 12**: 2 to 3 times on codrna, ijcnn1 and shuttle, 24 and 48 times on seismic and connect4; on the seven others Adam does not reach 1e-6 within its budget.
- **With D <= 1,024 and stored features, use exact Newton, not ct12.** To 1e-6 it is 1.5 to 13 times faster than ct12 on 9 of these 10 problems; on connect4 (nearly dependent columns: it needs the data in double precision) L-BFGS is 2.8 times faster than ct12. ct12 is the fastest method in no line with D <= 1,024, at either gap.
- D > 1,024: to 1e-3 Adam is the fastest on both. To 1e-6, ct12 and L-BFGS are level on mnist10, and on rf10 ct12 is the fastest, 1.9 times ahead of L-BFGS.

**Failures.** On rf10 (D/n = 0.075; exact Newton needs 34 iterations) the engine as it stands does not always converge, **in numpy either**: with its own batch, 1,125, 8 of 12 seeds reach 1e-6 within 9 passes; the others stay between 7e-5 and 4e-4. The runs that fail make steps of the longest length allowed (1) again and again.
Limiting the length to 0.3 after the first pass repairs it: 12 of 12 in numpy (4.6 to 7.6 passes). In PyTorch with the card's constants, seeds that reach 1e-6 within 10 passes at batches 1,125, 2,048, 4,096 and 7,500: 7, 6, 6 and 4 of 8 with the limit 1, 8 of 8 each time with 0.3.
At the numpy batch and constants the limit is never active on codrna, ijcnn1, shuttle, seismic, connect4, w8a, protein and mnist2 (6 seeds each: the same reads, run by run). At the card's batches it costs 14 % more reads to 1e-6 on shuttle, 8 % on w8a, at most 6 % elsewhere. A limit of 0.1 is too small (shuttle and w8a no longer reach the gaps at large batches).
The value 0.3 was found on rf10 itself; no other problem with such failures was at hand to test it.

## 4. When reading a row costs a forward pass
Problem: the 60,000 training images of MNIST, ten classes, ridge 1e-4, features computed by a frozen network of three convolutions (d = 112, D = 1,008) when a row is read. cnnt: weights trained on the 10,000 test images; cnnr: random weights. The network is evaluated r times per row, so the problem stays the same and only the price moves (below one evaluation: the network runs on a part of the rows). The price in the table is measured on requests of 4,096 rows, the network working on pieces of 512 rows, the fastest size on both cards. Adam gets its features by groups of 4,096 rows, whatever its batch, and here its tuning also has batches 16, 32 and 256. For every price, method and gap: the best batch among those timed, median of 3 seeds ("one run" where a run is longer than 20 s). ct12: batches 252 (the numpy rule) to 8,192, card constants.
\* L-BFGS and Newton: not timed with the network in the loop; time on stored features + evaluations x price of a pass. For ct12 and Adam, where both exist, the measured time is 0.72 to 1.13 times what this formula gives when the features are recomputed and 0.78 to 1.42 times when they are kept: read the computed columns with that error.

**cnnt**: n = 60000, d = 112, K = 10, D = 1008; card RTX 4000 Ada Generation.

Features computed at every read, gap 0.001: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.0963 [8192; 2.81] | 0.0492 [8192; 87.1] | 0.511 | 0.0694 | 0.0694 |
| 0.131 | 0.111 [2048; 1.36] | 0.229 [512; 14.1] | 2.05 | 0.904 | 0.109 |
| 0.173 | 0.112 [2048; 1.36] | 0.227 [512; 14.1] | 2.03 | 1.17 | 0.121 |
| 0.282 | 0.115 [2048; 1.36] | 0.291 [512; 14.1] | 2.53 | 1.86 | 0.154 |
| 0.814 | 0.138 [1024; 0.939] | 0.647 [64; 8.95] | 4.67 | 5.25 | 0.314 |
| 3.54 | 0.284 [512; 0.853] | 1.77 [32; 6.87] | 6.24 | 22.6 | 1.13 |
| 14.2 | 0.855 [512; 0.853] | 6.38 [32; 6.87] | 7.46 | 90.1 | 4.31 |
| 56.6 | 3.16 [252; 0.836] | 24.6 [32, one run; 6.87] | 7.8 | 360 | 17.1 |

Break-even with Adam: 0.038 microseconds per row.
Break-even with Newton (computed): 0.14 microseconds per row.

Features computed at every read, gap 0.0001: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.122 [8192; 3.46] | 0.139 [2048; 74.8] | 1.14 | 0.112 | 0.0864 |
| 0.131 | 0.143 [2048; 1.78] | 0.761 [256; 33.7] | 5.32 | 1.45 | 0.134 |
| 0.173 | 0.144 [2048; 1.78] | 0.763 [256; 33.7] | 5.29 | 1.88 | 0.149 |
| 0.282 | 0.149 [2048; 1.78] | 0.775 [256; 33.7] | 5.22 | 2.99 | 0.188 |
| 0.814 | 0.203 [2048; 1.78] | 2.03 [256; 33.7] | 10 | 8.42 | 0.38 |
| 3.54 | 0.441 [1024; 1.47] | 7.65 [256; 33.7] | 17.3 | 36.2 | 1.36 |
| 14.2 | 1.35 [512; 1.35] | 30.2 [256, one run; 33.7] | 22.4 | 144 | 5.18 |

Break-even with Adam: ct12 is already faster when the features cost nothing.
Break-even with Newton (computed): 0.16 microseconds per row.

Features computed at every read, gap 1e-06: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.154 [8192; 4.39] | - | - | 0.183 | 0.104 |
| 0.131 | 0.193 [8192; 4.39] | - | - | 2.37 | 0.159 |
| 0.173 | 0.198 [8192; 4.39] | - | - | 3.07 | 0.177 |
| 0.282 | 0.222 [2048; 2.62] | - | - | 4.89 | 0.222 |
| 0.814 | 0.302 [1024; 2.1] | - | - | 13.8 | 0.446 |
| 3.54 | 0.627 [512; 1.91] | - | - | 59.2 | 1.59 |
| 14.2 | 1.92 [512; 1.91] | - | - | 236 | 6.05 |
| 56.6 | 7.03 [512; 1.91] | - | - | 945 | 23.9 |

Adam does not reach this gap within its budget for any tuned batch.
Break-even with Newton (computed): 0.28 microseconds per row.

Features kept at the first visit, gap 0.001: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.0963 [8192; 2.81] | 0.0492 [8192; 87.1] | 0.511 | 0.0694 | 0.0694 |
| 0.814 | 0.131 [1024; 0.939] | 0.125 [8192; 87.1] | 0.958 | 0.118 | 0.118 |
| 3.54 | 0.237 [1024; 0.939] | 0.288 [8192; 87.1] | 1.22 | 0.282 | 0.282 |
| 14.2 | 0.686 [512; 0.853] | 0.952 [8192; 87.1] | 1.39 | 0.918 | 0.918 |
| 56.6 | 2.46 [252; 0.836] | 3.72 [8192; 87.1] | 1.51 | 3.47 | 3.47 |

Break-even with Adam: 1.1 microseconds per row.
Break-even with Newton (computed): 1.4 microseconds per row.

Features kept at the first visit, gap 1e-06: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.154 [8192; 4.39] | - | - | 0.183 | 0.104 |
| 0.814 | 0.203 [8192; 4.39] | - | - | 0.232 | 0.153 |
| 3.54 | 0.364 [8192; 4.39] | - | - | 0.396 | 0.316 |
| 14.2 | 1.03 [8192; 4.39] | - | - | 1.03 | 0.953 |
| 56.6 | 3.68 [2048; 2.62] | - | - | 3.58 | 3.5 |

Adam does not reach this gap within its budget for any tuned batch.
Break-even with Newton (computed): not reached.

**cnnr**: n = 60000, d = 112, K = 10, D = 1008; card RTX 4500 Ada Generation.

Features computed at every read, gap 0.001: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.0619 [8192; 2.17] | 0.153 [8192; 261] | 2.47 | 0.108 | 0.0489 |
| 0.138 | 0.0817 [8192; 2.17] | 0.56 [512; 33.5] | 6.85 | 2.05 | 0.0903 |
| 0.202 | 0.0832 [8192; 2.17] | 0.569 [128; 15.6] | 6.83 | 2.94 | 0.109 |
| 0.582 | 0.118 [2048; 1.3] | 0.683 [128; 15.6] | 5.77 | 8.28 | 0.224 |
| 2.34 | 0.252 [2048; 1.3] | 2.34 [128; 15.6] | 9.27 | 32.9 | 0.75 |
| 9.33 | 0.755 [1024; 1.18] | 9.01 [64; 15.4] | 11.9 | 131 | 2.85 |
| 37.5 | 2.77 [1024; 1.18] | 35.1 [64, one run; 15.4] | 12.7 | 526 | 11.3 |

Break-even with Adam: ct12 is already faster when the features cost nothing.
Break-even with Newton (computed): 0.083 microseconds per row.

Features computed at every read, gap 0.0001: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.085 [8192; 2.74] | 0.309 [8192; 528] | 3.64 | 0.152 | 0.0609 |
| 0.138 | 0.11 [8192; 2.74] | 1.27 [512; 75.9] | 11.6 | 2.89 | 0.111 |
| 0.202 | 0.112 [8192; 2.74] | 1.31 [512; 75.9] | 11.6 | 4.15 | 0.134 |
| 0.582 | 0.152 [2048; 1.68] | 2.89 [512; 75.9] | 19 | 11.7 | 0.271 |
| 2.34 | 0.326 [2048; 1.68] | 9.38 [64; 59.4] | 28.8 | 46.4 | 0.903 |
| 9.33 | 1.02 [1024; 1.54] | 37 [64, one run; 59.4] | 36.3 | 185 | 3.42 |

Break-even with Adam: ct12 is already faster when the features cost nothing.
Break-even with Newton (computed): 0.14 microseconds per row.

Features computed at every read, gap 1e-06: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.116 [8192; 3.76] | - | - | 0.257 | 0.0731 |
| 0.138 | 0.151 [8192; 3.76] | - | - | 4.87 | 0.131 |
| 0.202 | 0.154 [8192; 3.76] | - | - | 7.01 | 0.158 |
| 0.582 | 0.221 [2048; 2.4] | - | - | 19.7 | 0.318 |
| 2.34 | 0.47 [2048; 2.4] | - | - | 78.4 | 1.06 |
| 9.33 | 1.47 [1024; 2.3] | - | - | 312 | 3.99 |
| 37.5 | 5.4 [512; 2.22] | - | - | 1253 | 15.8 |

Adam does not reach this gap within its budget for any tuned batch.
Break-even with Newton (computed): 0.19 microseconds per row.

Features kept at the first visit, gap 0.001: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.0619 [8192; 2.17] | 0.153 [8192; 261] | 2.47 | 0.108 | 0.0489 |
| 0.582 | 0.093 [8192; 2.17] | 0.233 [2048; 80.1] | 2.51 | 0.143 | 0.0838 |
| 2.34 | 0.202 [8192; 2.17] | 0.339 [2048; 80.1] | 1.68 | 0.248 | 0.189 |
| 9.33 | 0.61 [1024; 1.18] | 0.804 [2048; 80.1] | 1.32 | 0.668 | 0.609 |
| 37.5 | 2.19 [1024; 1.18] | 2.47 [2048; 80.1] | 1.13 | 2.36 | 2.3 |

Break-even with Adam: ct12 is already faster when the features cost nothing.
Break-even with Newton (computed): 9.7 microseconds per row.

Features kept at the first visit, gap 1e-06: seconds [batch; passes]

| price of a row, microseconds | ct12 | Adam | Adam / ct12 | L-BFGS* | Newton* |
|---|---|---|---|---|---|
| 0 | 0.116 [8192; 3.76] | - | - | 0.257 | 0.0731 |
| 0.582 | 0.148 [8192; 3.76] | - | - | 0.291 | 0.108 |
| 2.34 | 0.251 [8192; 3.76] | - | - | 0.397 | 0.213 |
| 9.33 | 0.676 [8192; 3.76] | - | - | 0.817 | 0.633 |
| 37.5 | 2.41 [2048; 2.4] | - | - | 2.51 | 2.32 |

Adam does not reach this gap within its budget for any tuned batch.
Break-even with Newton (computed): not reached.

Reading:
- **Features computed at every read.** Adam loses its cheap passes: it needs at least 6.9 (cnnt) and 15.4 (cnnr) passes to 1e-3, ct12 0.84 and 1.18. The break-even price is 0.04 microseconds per row on cnnt (interpolated between 0 and the smallest price tried, 0.13); on cnnr ct12 is ahead even with free features. At the highest price ct12 is 7.8 times (cnnt) and 12.7 times (cnnr) faster to 1e-3, and at 1e-4 up to 22 and 36 times. (At the highest prices Adam has one run.)
- **Against Newton** (computed): it needs 5 to 7 passes over the network, so ct12 overtakes it at about 0.1 microseconds per row to 1e-3 and 0.2 to 0.3 to 1e-6, and ends 3.4 (cnnt) and 2.9 times (cnnr) ahead to 1e-6.
- **Features kept at the first visit.** The advantage nearly disappears, because every method then pays for at most one pass. To 1e-3 ct12 keeps a factor 1.3 to 1.5 on cnnt from 14 microseconds on, since it stops before having seen all the rows, and 5 to 13 % on cnnr at the highest price. To 1e-6 Newton (computed) and ct12 are level at the two highest prices (4 to 8 % in favour of Newton): both read every row once.
- **What real networks cost.** Forward pass on images of 224 x 224, batch of 128, one measure on an RTX 3090 limited to 130 W: ResNet-18 677 to 986 microseconds per row (half and single precision), ResNet-50 1,826 to 3,111, ViT-B/16 4,766 to 14,246. That is thousands of times the break-even prices; there the ratio of times is the ratio of reads (8 on cnnt and 13 on cnnr, to 1e-3).
- **The batch must follow the price.** The default of the card (7,500 here) is right for stored features only: at high prices the batches of 8,192 take, by the formula, 3.4 times longer than the best one on cnnt to 1e-3, and 1.8 times on cnnr. The numpy rule (252) is 2 to 4.6 times too slow for free features and within 8 % of the best from 40 microseconds per row on. Pass `batch=` accordingly.

## 5. On one processor core
One thread, features in memory, batch of the numpy rule, one job; Adam only as time per update.

| problem, batch | numpy, ms to 1e-3 / 1e-6 | PyTorch double | PyTorch single | torch.optim.Adam, microseconds per update at batch 128 / 1,024 |
|---|---|---|---|---|
| ijcnn1, 128 | 85 / 201 | 119 / 332 | 119 / 335 | 291 / 124 |
| connect4, 128 | 275 / 838 | 389 / 1043 | 357 / 987 | 84 / 361 |
| protein, 178 | 557 / 1024 | 635 / 1055 | 571 / 1074 | 118 / 590 |
| mnist2, 179 | 1595 / 2704 | 1859 / 2971 | 1469 / 2271 | 240 / 1370 |

PyTorch in double precision is 1.2 to 1.7 times slower than numpy on ijcnn1 and connect4, and 3 to 17 % slower on protein and mnist2; in single precision it is 8 to 16 % faster than numpy on mnist2. On a CPU the numpy version stays the reference. (Adam's time at batch 128 on ijcnn1 is above its time at 1,024: that measure was probably disturbed.)

## 6. Not done, and limits
- One family of problems (softmax heads, opened data). Data augmentation changes the features of a row at every visit: the table is then wrong, and ct12 was not tried there.
- Memory: ct12 keeps about 2 K + K(K-1)/2 + 4 doubles per row and K(K-1)/2 matrices d x d. With ten classes and d = 112 that is more than the features themselves in single precision (138 numbers against 112), so in the experiment of section 4 the features could have been kept: it measures prices, not a need. In general "the features do not fit" is a case for ct12 only when d is well above that count; with 100 classes the pairs make this shape impractical.
- Adam's configurations were chosen on seeds 0 and 1 with the gap known: this favours Adam. Compiled times of Adam and all autograd times are computed from the time per update.
- The host work of ct12 (choice of the rows) was not optimised.

## Files
`adam/recognized/ct12_torch.py`, `adam/recognized/test_ct12_torch.py`. In the private copy `r3_gpu`: `work/sweep12.py` (batches and constants), `work/fid12.py` (against numpy), `work/compare12.py`, `work/adam_avg.py` and `work/tune12.py` (tuning), `work/nets.py`, `work/featcost.py`, `work/nets_cost.py` (price of real networks), `work/stab.py`, `work/stabx.py`, `work/stabz.py` and `work/late_np.py` (failures), `work/cpu12.py`, `work/tables12.py` and `work/make_note.py` (this note), with their json files;
`adam/bench/torch/{problems,bench,baselines}.py`. The measurements of the earlier engine ct_adam10 on a card are in `work/cmp_*.json` and are superseded.
