# Survey 3 of 4: softmax regression on frozen features ("linear probes") as a recognized test

Written on 25 December. Nothing was downloaded except papers, source code and file sizes; no data file was opened and no experiment was run.
"Read" means that the file or the PDF was opened for this survey. Line numbers are those of the `main`/`master` branch on that day.

## Answer first

1. One recognized benchmark solves exactly our problem with Adam as the documented default: **SentEval** (Conneau and Kiela, 2018).
   Its default classifier is a softmax regression on frozen sentence vectors, with an L2 penalty on all the weights including the bias, trained by
   `torch.optim.Adam`, step 1e-3, batch 64. SimCSE uses these settings for its reported transfer results. It is my first recommendation.
2. For images the usual tools are L-BFGS (CLIP, Kornblith et al., SimCLR transfer, DINOv2 on small datasets) or SGD with momentum (SimCLR on
   ImageNet, DINO, DINOv2 on ImageNet, VTAB). Adam is not the default there. The one exception found, LAION's CLIP_benchmark, uses **AdamW**, whose
   decoupled weight decay does not minimise the ridge objective.
3. SGC (graphs) is also a softmax regression with Adam and L2, but its problems have 60 to 140 training rows: no use for a mini-batch method.
4. No dedicated benchmark of linear probing *as an optimization problem* was found (three searches, not exhaustive).
5. What these benchmarks publish is an accuracy after early stopping, never a training loss at 1e-6. A result of ours would therefore be
   "on the training problems of SentEval", not "on the SentEval score", unless the accuracy is reported too.

## Which optimizer is the default

| Source | Head | Optimizer by default | Penalty | Is the ridge objective ours? |
|---|---|---|---|---|
| SentEval | linear (`nhid` 0) | **Adam**, 1e-3, batch 64 | L2, 1e-5 to 1e-2, chosen on validation | **yes**, on fixed features (add a constant column for the bias) |
| SimCSE, transfer results | the same code | **Adam**, batch 64 | the same | **yes** |
| SGC, citation graphs | linear | **Adam**, 0.2, 100 full-batch epochs | L2, tuned in 1e-10 to 1e-4 | yes, but n = 60 to 140 |
| SGC, Reddit | linear | L-BFGS, 2 steps | none | only with lam = 0 |
| DGI (graphs) | linear | **Adam**, 0.01, 100 full-batch steps | none | only with lam = 0 |
| LAION CLIP_benchmark | linear | **AdamW**, 0.1, cosine, 10 epochs, batch 64 | decoupled, 1e-6 to 1e2 | no (decoupled decay) |
| MTEB classification | scikit-learn | `LogisticRegression`, max_iter 100 | scikit-learn default | yes, bias not penalised; 8 rows per class |
| CLIP, 27 datasets | scikit-learn | L-BFGS, 1,000 iterations | L2, 1e-6 to 1e6 | yes, bias aside |
| Kornblith et al. | multinomial | L-BFGS, warm starts | L2, 45 values 1e-6 to 1e5 | yes (penalty on the SUM of losses) |
| SimCLR, transfer | multinomial | L-BFGS | L2, 45 values 1e-6 to 1e5 | yes |
| SimCLR, ImageNet | linear | SGD type, step 1.6, 90 epochs | see paper B.5 | no (augmented images: features not fixed) |
| VTAB, linear evaluation | linear | momentum (code) | see paper | no fixed regularised objective stated |
| DINO, ImageNet | linear | SGD, batch 1024, 100 epochs | none | no (augmentation) |
| DINO, low shot | multinomial | Cyanure library | not read | yes: a competitor, see below |
| DINOv2, ImageNet | linear | SGD momentum 0.9, 12,500 iterations | 0 | no (augmentation) |
| DINOv2, small datasets | cuML logistic regression | cuML solver, tol 1e-12, 1,000 iterations | 45 values of C | yes |
| LP-FT (Kumar et al.) | scikit-learn | `LogisticRegression`, max_iter 200, warm start | L2, 100 values | yes |
| Last-layer retraining | scikit-learn | `liblinear` | **L1** on Waterbirds/CelebA | no |
| Last-layer retraining, ImageNet-9 | PyTorch | full-batch SGD, step 1, 1,000 epochs | L2, 100 | yes |

## SentEval in detail (all read in the code)

Paper: https://arxiv.org/abs/1803.05449 (Section 4). Code: https://github.com/facebookresearch/SentEval (archived; about 2,100 stars, 300 forks).

- README, lines 207-212: "To produce results that are **comparable to the literature**, use the **default config**:"
  `{'nhid': 0, 'optim': 'adam', 'batch_size': 64, 'tenacity': 5, 'epoch_size': 4}`, `kfold` 10. The paper: "To fit the Pytorch models, we use
  Adam (Kingma and Ba, 2014), with a batch size 64. We tune the L2 penalty of the classifier with grid-search on the validation set."
- `senteval/tools/classifier.py`: `nhid == 0` gives `nn.Sequential(nn.Linear(inputdim, nclasses))`; loss `nn.CrossEntropyLoss()`;
  `optim` defaults to "adam"; `max_epoch` 200; `param_groups[0]['weight_decay'] = l2reg`. No step is passed (`senteval/utils.py`), so it is
  PyTorch's default 1e-3, constant. There is no tuning of the step.
- `senteval/tools/validation.py`: `regs = [10**t for t in range(-5, -1)]`, that is 1e-5, 1e-4, 1e-3, 1e-2.
- Stop: when the validation accuracy has not improved several times; the best model is kept. The training loss is never driven to its minimum.
- **Objective.** `torch.optim.Adam` adds `weight_decay * w` to the gradient, so the code minimises mean cross-entropy + (l2reg/2)|W|^2 with the
  bias included. This is F(W) of the study after adding a column of ones (the study's protocol has no intercept).
- **Trap.** The code sets `loss_fn.size_average = False` after building the loss. In PyTorch 0.3.1 this attribute is read, so the loss is the SUM over the batch and
  the penalty per row is l2reg/64. In PyTorch 2.15 it is ignored and the loss is the mean. The published figures may
  come from either; we should state the mean convention. (0.3.1 and 2.15 were read; the version of the change was not.)
- Exception: SNLI has `noreg` = True (l2reg 1e-9) and 15 epochs: almost no penalty, 550,000 rows. Leave it out.
- `examples/bow.py` averages fastText `crawl-300d-2M` vectors. It ships with the faster configuration (`rmsprop`), not with the default one.

Tasks with 300-dimensional averaged word vectors (d = 301 with the ones). n is from the README and the probing README. "Pairs" is K(K-1)/2 d^2 x 8 bytes.

| Task | n train | K | d | D | Shape | Pairs | Published accuracy, fastText + logistic regression |
|---|---|---|---|---|---|---|---|
| SST-2 | 67k | 2 | 301 | 301 | dense | 0.7 MB | 82.3 |
| Tense | 100k | 2 | 301 | 301 | dense | 0.7 MB | 87.8 |
| SubjNum | 100k | 2 | 301 | 301 | dense | 0.7 MB | 81.9 |
| ObjNum | 100k | 2 | 301 | 301 | dense | 0.7 MB | 79.3 |
| SentLen | 100k | 6 | 301 | 1,505 | wide | 11 MB | 54.8 |
| TreeDepth | 100k | 8 (5 to 12) | 301 | 2,107 | wide | 20 MB | 32.3 |
| TopConst | 100k | 20 | 301 | 5,719 | wide | 138 MB | 63.1 |
| MR, SUBJ, MPQA, CR | 11k, 10k, 11k, 4k | 2 | 301 | 301 | dense | 0.7 MB | 78.2, 91.8, 88.0, 80.2 |
| TREC | 6k | 6 | 301 | 1,505 | wide | 11 MB | 83.4 |
| SST-5 | 8.5k | 5 | 301 | 1,204 | wide | 7 MB | 45.1 |
| MRPC | 4.1k | 2 | 601 | 601 | dense | 3 MB | 74.4 |
| SICK-E | 4.5k | 3 | 601 | 1,202 | wide | 9 MB | 78.9 |
| WC | 100k | 1,000 | 301 | 300,699 | impossible | 362 GB | 91.6 |

Accuracies: SentEval paper, Table 3; probing paper (https://arxiv.org/abs/1805.01070), appendix, Table 4 (row "BoV fastText"). They let us
check that our features are the right ones. The probing paper's main table uses an MLP; the README says so too ("For probing tasks, we used an MLP").
Logistic regression is the appendix, except for WC. So the downstream tasks are the most faithful use, the probing tasks the larger ones.

Downloads (sizes from HTTP headers or the GitHub tree, nothing fetched): fastText `crawl-300d-2M.vec.zip` 1,524 MB (CC BY-SA 3.0); each probing file 8 to 10 MB;
SST-2 training file 3.8 MB; `datasmall_NB_ACL12.zip` (MR, SUBJ, MPQA, CR) 114 MB; TREC 0.3 MB. The vectors can be read from the zip as a stream on local temporary disk and only
the words needed kept. Do not run the official download script: it also fetches SNLI, MultiNLI and COCO. The licence of the repository is BSD "for SentEval
software"; the licences of the texts were not checked. Features: no network and no GPU needed. In float32, 100k x 300 is 120 MB.

## Image probes: what they would cost

CLIP (https://arxiv.org/abs/2103.00020, Appendix A.3; Table 9 for sizes): "We train a logistic regression classifier using scikit-learn's L-BFGS
implementation, with maximum 1,000 iterations"; the penalty is searched between 1e-6 and 1e6. Features are taken BEFORE the projection (768 for ViT-B/32).

| Problem | n | K | d | D | Pairs | Data to download |
|---|---|---|---|---|---|---|
| CIFAR-10 | 50,000 | 10 | 769 | 6,921 | 213 MB | 170 MB |
| EuroSAT (CLIP's split) | 10,000 | 10 | 769 | 6,921 | 213 MB | 95 MB (MIT, Zenodo 7711810) |
| Rendered SST2 | 7,792 | 2 | 769 | 769 | 5 MB | 138 MB |
| PatchCamelyon | 294,912 | 2 | 769 | 769 | 5 MB | several GB (not verified) |
| CIFAR-100 | 50,000 | 100 | 769 | 76,131 | 23 GB | 169 MB |
| CIFAR-100, d = 512 | 50,000 | 100 | 512 | 50,688 | 10.4 GB | 169 MB |
| Pets, d = 385 | 3,680 | 37 | 385 | 13,860 | 0.8 GB | 792 MB |
| ImageNet, d = 385 | 1.28 M | 1,000 | 385 | 384,615 | 592 GB | out of reach |

"Pairs" is ONE copy; the wide shape keeps at least two (H and V). K = 100 is therefore out of reach in practice.

Models: CLIP ViT-B/32 354 MB; DINOv2 ViT-S/14 88 MB (d = 384, Apache-2.0); ResNet-50 103 MB; all-MiniLM-L6-v2 91 MB (d = 384, Apache-2.0).
Extraction: timm's table for an RTX 3090 (24 GB, not our card) gives 5,865 images/s for ViT-B/32 and 3,687 for ResNet-50. CIFAR-10 is then about 10 s of network time;
a few minutes with decoding and resizing is my estimate, not a measurement.

LAION CLIP_benchmark (`clip_benchmark/metrics/linear_probe.py`): `torch.optim.AdamW`, with the comment "instead of scikit-learn LBFGS use FCNNs with AdamW".
Defaults in `cli.py`: `--fewshot_lr` 0.1, `--fewshot_epochs` 10, `--batch_size` 64, features normalised to length 1.

## Other places read

- **Kornblith et al. 2019** (https://arxiv.org/abs/1805.08974, A.4): L-BFGS, "an L2 regularization parameter applied to the sum of the per-example losses",
  45 values, warm starts "since the optimization problem is convex".
- **SimCLR** (https://arxiv.org/abs/2002.05709, B.6 and the transfer appendix): SGD-type on ImageNet, L-BFGS for the 12 transfer datasets.
- **ViT-22B** (https://arxiv.org/abs/2302.05442, D.1, Table 10): L-BFGS against SGD on ImageNet heads, in accuracy only: 79.94 against 80.18 for B/32.
- **DINO** (https://arxiv.org/abs/2104.14294, low-shot paragraph): "The logistic regression is trained with the cyanure library [45]".
- **Cyanure** (https://arxiv.org/abs/1912.08165, Section on benchmarks): variance-reduced and quasi-Newton solvers, 11 datasets, training objective against CPU time. Two
  are softmax problems on fixed network features: ckn_mnist (60,000 x 2,304, K = 10) and ckn_svhn. No Adam. Its lam grid is 2^-i/n, i = 1 to 16.
- **glm_saga** (https://arxiv.org/abs/2105.04857): mini-batch SAGA on a GPU for (sparse) last layers.
- **Last-layer retraining** (https://arxiv.org/abs/2204.02937): `dfr_evaluate_spurious.py` uses `liblinear` with `REG = "l1"`; L2 only in the ImageNet-9 appendix.
- **SGC** (https://arxiv.org/abs/1902.07153): "we train SGC for 100 epochs using Adam (Kingma & Ba, 2015) with learning rate 0.2".

Consequence: on fixed features, variance-reduced solvers with a table are already known and used. The comparison must include SAGA and L-BFGS, not only Adam.

## Recommended set

1. **Core: SentEval, fastText averages, default classifier**: SST-2, Tense, SubjNum, ObjNum (dense shape), SentLen, TopConst (wide shape). Six problems, n = 67k to 100k.
   Optional and nearly free: MR, SUBJ, MPQA, TREC, SST-5. Fix the list before downloading; if TreeDepth is dropped, say so.
2. **Optional second family**: CIFAR-10 on CLIP ViT-B/32 features, against L-BFGS, the documented reference.

Settings: lam in SentEval's own grid (1e-5 is 1/n at n = 100k), batch 64 as published and 128 as in the study, features **raw** as in the code (the study's main track
divides each feature by its root mean square, which changes the ridge problem), bias column added.
Report Adam at its published default (1e-3) AND tuned: beating the untuned default alone would be a weak claim. Report the test accuracy beside the gap.

## Risks

- The accuracy may be the same long before a gap of 1e-3: the gain would then be in training loss only. This should be measured and said.
- Time. Derived operation counts, not timings: for K = 2, d = 301, one product with the 301 x 301 matrix costs about as much as one batch gradient (128 x 301, twice).
  For TopConst one product with the 190 pair matrices is about 17 M multiplications against 1.5 M for a batch gradient, and there are 3 conjugate-gradient steps per update.
  The two-class tasks are where an advantage in seconds is plausible.
- L-BFGS is strong on these sizes. Four of the six core tasks have K = 2, and five share one corpus and one feature map: they are not six independent confirmations.
- At lam = 1e-3 or 1e-2 the problems are well conditioned and every method should be fast (expected, not tested).

## Not checked

The published accuracies were not reproduced. Licences of the SentEval texts and of CIFAR-10. The GloVe site did not answer. The real extraction time on our card. VTAB's exact schedule and SimCLR's B.5
were not read in detail; cuML's solver name was not read. Newer releases of these toolkits may differ. That no optimization benchmark of linear probes exists rests on three searches only.
