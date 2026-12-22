# Design note "stream": a streaming correction of Adam's bias for skewed noise and rare events

Agent design-stream, Adam study, 22 December 2026 (19:57 to 21:20). One agent, NOT reviewed. Code
`adam/experiments/proto_stream.py` (parts `mf`, `mfcap`, `mflimit`, `s1`, `s1truth`, `s2`, `s3`; `--part show`
prints the S1-S3 tables); results `adam/results/proto_stream.json`. Statuses: proved/derived/numerical/heuristic/open.

## 0. Verdict (negative for the state of the art)

The design ("skew-capped Adam", SkewCap) feeds Adam `g + delta`, `delta` = the first-order bias offset of note T2
built from running second and third central moments of each coordinate, CAPPED at the event mass sigma^4/|kappa_3|.
The cap rests on note T5's Proposition "linear": in T5's scaling limit Adam's equilibrium probability of a rare class
is exactly `p_eq/pi = max(0, 1 - kappa/2)`, `kappa = (1-beta2)/(b pi)` (T5's result; I derived it independently,
Section 2). New here: the online moment estimates and the cap. Measured at equal tuning (lr only):
- mean field (exact evaluator, oracle moments): `p_eq/pi` in [0.866, 1.178] for kappa up to 25, where Adam falls to
  1e-16 and the uncapped offset overshoots to 8.6;
- it repairs short-memory Adam on count noise: at the same `(beta1, beta2)`, KL on the unigram model (S1) -54 to
  -78 % where Adam collapses (+3 % at (0.9, 0.99), b = 512, where it does not); -43 to -97 % from a start at the
  truth; excess loss of synthetic imbalanced logistic regression (S2) -3 to -53 %;
- against the strongest tuned baseline: S2 at b >= 128, -1.7 to -5.1 % (two instances, one pre-registered, met); S2
  b = 32 tie; S1 +2 % (b = 512) and +21 % (b = 64, vs ADOPT 0.999); **MNIST with Zipf-subsampled classes
  (pre-registered): +45 % and +208 %, and worse than plain Adam at the same setting.**
So no streaming candidate of this note improves on long-memory baselines (Adam (0.9, 0.999), AMSGrad, ADOPT (0.999),
SGD with momentum) on a real-data benchmark. The failures of Section 5 (Richardson, uncapped offset, ADOPT with error
feedback, ADOPT's clipping, intercept-only offset) are part of the outcome.

## 1. The algorithm

    hyperparameters: lr (tuned, with the schedule), beta1 = 0.9, beta2 in (0,1) (aimed at 0.95-0.99), eps = 1e-8,
                     bs = 0.9999 (memory of the moment estimates), center = "slow" (or "fast", bf = beta1),
                     c = (1-beta1)(1-beta2)/(1-beta1 beta2)          (fixed by note T2; not tuned)
    state per coordinate: m = v = 0 (Adam), mu = s2 = s3 = 0
    for t = 1, 2, ...:
        g     <- stochastic gradient
        slow:  mu0 <- (g if t = 1 else mu/(1-bs^(t-1)));  x <- g - mu0;  mu <- bs mu + (1-bs) g;  k2 = k3 = 1
        fast:  mu0 <- (g if t = 1 else mu/(1-bf^(t-1)));  x <- g - mu0;  mu <- bf mu + (1-bf) g;
               k2 = 2/(1+bf),  k3 = 1 - (1-bf)^3/(1-bf^3)        (exact for i.i.d. noise; checked by MC, 2e6 draws)
        s2 <- bs s2 + (1-bs) x^2;   s3 <- bs s3 + (1-bs) x^3
        S2 <- s2/((1-bs^t) k2);     S3 <- s3/((1-bs^t) k3)
        delta <- sign(S3) * min( c |S3| / (2 S2),  S2^2 / |S3| )   (0 where S2 = 0)
        gt <- g + delta
        m <- beta1 m + (1-beta1) gt;   v <- beta2 v + (1-beta2) gt^2
        theta <- theta - lr_t (m/(1-beta1^t)) / (sqrt(v/(1-beta2^t)) + eps)

Cost: about 15 more flops and 3 more buffers per coordinate than Adam (5 d floats), no extra gradient; SAGA stores n
per-sample gradients (n d floats; n scalars for linear models), while this rule's memory does not grow with n. Time
per update (numerical; one core, numpy, 1e6 coordinates, 40 steps): SkewCap 159 ns per coordinate (fast centring
133), Adam 35, AMSGrad 31, ADOPT 23, SGD+momentum 5.4 (4.6 times Adam unfused; a fused kernel moves 5 buffers, not 2).
Special cases: S3 = 0 or beta2 -> 1 (c -> 0) gives Adam; cap inactive gives Adam fed T2's first-order offset (seed
S6, `skew_*` below); cap active on count noise gives Adam fed `g - pi_hat`.

## 2. Theory

- (T2, author status: proved as beta2 -> 1 at a fixed law with 16 moments; derived for large b) Adam settles where the
  true gradient is `G* = c kappa_3/(2 sigma^2) + O((1-beta2)^2)`. Feeding Adam `g + delta` moves the zero to
  `G* - delta` exactly (the field depends on G only through G + delta): `delta = G*` removes the bias.
- (T5) Scaling limit `lambda = b pi -> 0`, `beta2 -> 1`, `kappa` fixed, random arrivals: `rho = N/D`, `N = int
  s^(-1/2) e^(-s) e^(-Ein(s)/kappa) ds`, `D` the same without `e^(-s)`. **T5's Proposition "linear" (identity proved,
  limit derived there): `rho(kappa) = 1 - kappa/2` for `kappa < 2`, 0 beyond.** My independent check: integrating
  `s^(1/2)` against `d/ds e^(-Ein/kappa)`, `Ein'(s) = (1-e^(-s))/s`, boundary terms zero iff `kappa < 2`, gives
  `(D - N)/kappa = D/2`; quadrature at 10 kappa in [0.01, 1.9]: error < 1e-10 (numerical). Part `mflimit` (exact
  evaluator, b = 512) reproduces T5's approach to the limit: kappa = 0.5, 1, 1.5, 3, beta2 = 0.99 -> 0.999, beta1 = 0:
  0.754 -> 0.7505, 0.518 -> 0.506, 0.320 -> 0.293, 0.041 -> 0.022 (beta1 = 0.9: within 0.015, then 0.002).
- **Design rule (derived here).** In that limit the exact offset is `delta* = G* = -min(kappa/2, 1) pi`. For count
  noise (`g = p - K/b`) `c|kappa_3|/(2 sigma^2) = c(1-2pi)/(2b)` and `sigma^4/|kappa_3| = pi(1-pi)/(1-2pi)`, so
  `delta* = sign(kappa_3) min(c|kappa_3|/(2 sigma^2), sigma^4/|kappa_3|)` up to `O(pi)` and `c = 1-beta2 +
  O((1-beta2)^2)`: the first-order offset capped at the event mass, both computable from the moments, without
  knowing b or pi. (T5's "offset from the law itself" is the uncapped offset for a known noise family; it overshoots.)
- **Mean field at finite beta2 (numerical; exact evaluator copied from `adam/lab/meanfield.py`, b = 512, eps = 0,
  oracle moments; parts `mf`, `mfcap`).** `p_eq/pi`:

| (beta1, beta2) | kappa | Adam | Richardson | first-order offset | capped offset (design) |
|---|---|---|---|---|---|
| (0.9, 0.95) | 0.5 / 1 / 1.67 | 0.824 / 0.616 / 0.363 | 1.074 / 1.260 / 1.395 | 0.997 / 0.960 / 0.937 | same (cap off) |
| (0.9, 0.95) | 2.5 / 5 / 10 / 25 | 0.155 / 4.2e-3 / 1.9e-7 / 1.1e-16 | - / 0.936 / - / - | 1.017 / 1.728 / 3.45 / 8.62 | 1.017 / 1.004 / 1.0000 / 1.0000 |
| (0.9, 0.99) | 0.33 / 1 / 2 | 0.847 / 0.532 / 0.186 | 1.042 / 1.368 / - | 1.000 / 0.991 / 1.103 | same (cap off) |
| (0.9, 0.99) | 3.33 / 5 / 10 | 0.024 / 9.0e-4 / 4.0e-9 | - | 1.554 / 2.29 / 4.59 | 1.024 / 1.0009 / 1.0000 |
| (0, 0.99) | 1 / 2 / 5 | 0.518 / 0.178 / 8.2e-4 | - | 1.018 / 1.178 / 2.50 | 1.018 / 1.178 / 1.0008 |
| (0.95, 0.95) | 1.67 / 5 / 10 | 0.439 / 8.7e-3 / 1.1e-6 | - | 0.866 / 1.29 / 2.56 | 0.866 / 1.0087 / 1.0000 |

  Over the 34 cases of parts `mf`, `mfcap` (kappa 3.3e-4 to 25) the capped offset keeps `p_eq/pi` in [0.866, 1.178]
  (Adam: down to 1.1e-16); the worst points sit at the cap transition (`c/lambda` near 2), where finite-beta2 Adam has
  not collapsed yet; a finite-beta2 `rho` table would close this gap (open). ADOPT: exactly pi (T5, Prop. "delayed").
- (O1, proved by its author, Hoeffding 1977) a bounded rule of finitely many past gradients cannot be unbiased for
  every centred law. SkewCap is bounded (`|delta| <= S2^2/|S3|`); its EMAs have unbounded but fading memory, so O1
  does not apply literally; what it gives up is exactness beyond first order for non-count laws (heuristic).
- Open: convergence of the online rule; noise in S2, S3 (one event in memory: `S2^2/|S3|` is an EMA of the event
  count, relative s.d. about `sqrt((1-bs)/(2 lambda))`, heuristic); drift contamination of S3 (motivates `fast`).

## 3. Closest prior art (opened by me unless marked)

- ADOPT, Taniguchi et al., arXiv:2411.02853 (NeurIPS 2024): Alg. 2 read on the rendered page 7 (clip at `c_t`,
  `Theta(t^(1/4))`); defaults `beta2 = 0.9999`, `eps = 1e-6` read in the extracted text of the hyperparameter table
  (not rendered). Unbiased by decorrelation, unbounded; its clipped form is bounded and, by O1, biased: measured below.
- Kar, arXiv:2609.37535 (abstract read; T5 read Thm 4 on the rendered page 4): diagnosis of rare-token bias, SGD and
  AMSGrad unbiased; no corrective rule proposed in the abstract.
- HAdam, Jiang et al., arXiv:1910.06878 (Alg. 1, rendered page 3): `V_t = beta2 V + (1-beta2) g^k`, step
  `m/V^(1/k)`: higher moments in Adam, skewness only as a cause of divergence for odd k; no offset, no bias law.
- Adathm, Sun, Gu, Sun, IEEE DSC 2019 (SciSpace summary only, NOT opened, unverified): third-order moment estimates
  with dynamic bounds on the rate; whether it uses an additive skewness correction is unknown.
- Error feedback on clipping: Clip21 (arXiv:2305.18929), DiceSGD (arXiv:2311.14632), abstracts read: EF for norm
  clipping of SGD (distributed, DP). My `adoptef` (EF on ADOPT's coordinatewise clip) combines them with ADOPT.
- Kunstner et al., arXiv:2402.19449 (abstract): heavy-tailed class imbalance, Adam vs GD (S2 is of this type). Han,
  Song, Park 2026 (larger eps on rare-token embeddings), Kassinos 2025 (dynamic beta2): SciSpace summaries, unverified.
- Queries (arXiv API, 22 Dec): "error feedback" AND clipping AND adaptive / AND bias; ADOPT AND Adam AND clipping;
  Adam AND "rare tokens"; Adam AND "heavy-tailed class imbalance"; Adam AND "class imbalance" AND "second moment";
  "beta_2" AND Adam AND rare; skewness AND Adam AND bias AND optimizer; "third moment" AND Adam; "higher-order
  moments" AND "adaptive optimizer"; Adam AND "skewed noise"; Adam AND "stationary bias" AND correction; "error
  feedback" AND ADOPT; SciSpace: skewness correction in Adam; remedies for rare-token underestimation. **Not found:**
  an additive skewness offset estimated online in an adaptive method, a cap at sigma^4/|kappa_3|. Inside the study,
  T5 has the exact law and the uncapped known-family offset (Section 2).

## 4. Measurements (numerical; lr tuned on a ratio-2 grid of 7, extended at an edge, then +-sqrt(2): 9-12 configs
for EVERY method; criterion: mean final metric, seeds 0, 1; report: seeds 10-14, mean +- s.e.; common random numbers;
constant lr for T/2 then cosine to 0; no warmup; no non-finite iterate in any reported run)

**S1, unigram softmax, Zipf s = 1, V = 5000, T = 10^4, z_0 = 0; metric KL(pi || p)** (statistical floor: smoothed
empirical frequencies of all tokens seen, KL 0.00390 at b = 64, 0.000489 at b = 512).

| method (configs) | b = 64 KL | rarest-decile mass error | b = 512 KL | mass error |
|---|---|---|---|---|
| ADOPT (0.9, 0.999) (9) | **0.004942 +- 5e-5** | +0.206 | 0.000842 | +0.063 |
| SGD + momentum 0.9 (9) | 0.005471 +- 5e-5 | +0.259 | 0.000962 | +0.073 |
| Adam (0.9, 0.999) (9) | 0.006268 +- 8e-5 | +0.167 | **0.000809 +- 9e-6** | +0.045 |
| AMSGrad (0.9, 0.999) (9) | 0.006223 | +0.077 | 0.000821 | +0.083 |
| ADOPT default (0.9, 0.9999) / clipped t^(1/4) (9) | 0.006418 / 0.014657 | +0.145 / +0.441 | 0.001333 / 0.001490 | +0.004 / -0.032 |
| Adam (0.9, 0.95) / (0.95, 0.95) / (0.9, 0.99) | 0.01574 / 0.01797 / 0.01870 | -0.23 / -0.26 / -0.23 | 0.00501 / 0.00452 / 0.000899 | -0.33 / -0.33 / +0.06 |
| **SkewCap (0.9, 0.95)** (9) | 0.006071 +- 8e-5 | -0.066 | 0.001114 | +0.041 |
| **SkewCap (0.95, 0.95)** (9) | 0.005978 +- 1e-4 | -0.065 | 0.000992 | +0.057 |
| **SkewCap (0.9, 0.99)** / (0.9, 0.999) (9) | 0.008553 / 0.005985 | -0.093 / +0.132 | 0.000927 / 0.000827 | +0.044 / +0.063 |

Fast centring (part s1_c) changes nothing that matters: b = 64 KL 0.00607 / 0.00604 / 0.00905 / 0.00599 for (0.9,
0.95) / (0.95, 0.95) / (0.9, 0.99) / (0.9, 0.999); b = 512 0.000994 / 0.001063 / 0.000915 / 0.000825.
Paired: SkewCap (0.9, 0.95) vs Adam (0.9, 0.95): -61 % (b = 64), -78 % (b = 512); best SkewCap vs best baseline:
+21 % (b = 64, vs ADOPT 0.999), +2.2 % +- 0.2 % (b = 512, vs Adam 0.999). Mean signed log(p/pi) on tokens with
`lambda = b pi` in [1e-3, 1e-2) at b = 64: Adam (0.9, 0.95) -0.30, SkewCap (0.9, 0.95) -0.08, AMSGrad -0.01. KL at
T/10 (b = 64): SkewCap (0.9, 0.95) 0.89, Adam (0.9, 0.95) 1.74 (no start-up cost), SGD 0.065 (fastest early).

**S1 started AT the truth (z_0 = log pi, tuned lr of each method; part s1truth): the distance left is bias + noise.**
b = 64: SGD 0.00467, ADOPT (0.9999) 0.00561, SkewCap (0.9, 0.95) 0.00607, SkewCap (0.95, 0.95) 0.00642, Adam
(0.9, 0.999) 0.01553, AMSGrad 0.01661, Adam (0.9, 0.99) 0.0612, Adam (0.9, 0.95) 0.2156 (rarest bin log-ratio
-1.96), ADOPT (0.999) 0.78 +- 0.48, ADOPT (0.95) 72 (blow-up). b = 512: AMSGrad 0.000742, SkewCap (0.9, 0.999)
0.000774, Adam (0.9, 0.999) 0.000802, SGD 0.000906, SkewCap (0.9, 0.95) 0.00102, Adam (0.9, 0.95) 0.0238.

**S2, multiclass logistic regression, K = 100 Zipf(1.2) classes, d = 20, x|y ~ N(mu_y, I), well specified;
T = 10^4 streaming steps; metric: excess population loss E_x KL(posterior || model) on 20 000 fixed points.**

| method | b = 32 | b = 256 |
|---|---|---|
| AMSGrad (0.9, 0.999) | **0.011902 +- 1.5e-4** | 0.0020524 +- 3.9e-5 |
| Adam (0.9, 0.999) / (0.9, 0.99) | 0.012074 / 0.014053 | 0.0020621 / 0.0020610 |
| Adam (0.9, 0.95) / (0.95, 0.95) | 0.04951 / 0.03980 | 0.0029724 / 0.0025950 |
| SGD + momentum | 0.013524 | 0.0023658 |
| ADOPT default / clipped / (0.999) / (0.95) | 0.0204 +- 5e-3 / 0.01705 / 0.050 +- 0.037 / 0.028 +- 0.012 | 0.002971 / 0.002921 / 0.002705 / 0.002217 |
| SkewCap (0.9, 0.99) slow / fast | 0.011982 +- 1.7e-4 / 0.012375 | 0.0019960 / 0.0019723 |
| SkewCap (0.95, 0.95) slow / fast | 0.018902 / 0.023142 | 0.0020648 / **0.0019487 +- 3.6e-5** |
| SkewCap (0.9, 0.95) slow / fast | 0.02765 / 0.03291 | 0.0020599 / 0.0019702 |

Paired vs AMSGrad: b = 256, SkewCap-fast (0.95, 0.95) -5.1 % (diff -1.04e-4 +- 1.2e-5), (0.9, 0.99) -3.9 %, (0.9,
0.95) -4.0 %; b = 32, SkewCap (0.9, 0.99) +0.7 % +- 0.5 %. At b = 32 the short-memory variants are noise-limited (U-
shaped tuning curve, best lr 0.002, rare classes over-estimated by 17-32 %): the offset does not cure the variance
of a short second-moment memory.

## 5. What failed

- **Richardson extrapolation in beta2** (two second moments, `2 D(beta2) - D(beta2')`): over-corrects for kappa in
  [0.33, 1.67] (mean field 1.04-1.40); S1 b = 64 KL 0.0383 vs 0.0187 for Adam (0.9, 0.99); level with Adam at
  beta2 = 0.999 (S1, S2).
- **Uncapped first-order offset (seed S6 as stated):** overshoots once `c/lambda > 2` (mean field up to 8.6 pi; S1
  b = 64 rarest-decile mass +200 %, KL 0.0518). The cap is what makes the offset usable.
- **ADOPT + error-feedback clipping (`adoptef`, c = 2):** = ADOPT at beta2 >= 0.999 (clip inactive); at 0.95, 17 %
  lower KL at b = 64 (0.01415 vs 0.01712 +- 0.0013), equal at b = 512, far from the best; it tames ADOPT's blow-up
  from the truth start (KL 72 -> 0.13 at beta2 = 0.95, 0.78 -> 0.030 at 0.999, b = 64), not to a competitive level.
- **ADOPT's own clipping (t^(1/4))** biases rare classes as O1 predicts (S1 b = 512 rarest bin log-ratio -0.08 from
  the truth start; KL 0.00345 vs 0.00128 unclipped). ADOPT at beta2 <= 0.999 is unstable on rare coordinates
  (s.e. comparable to the mean in S2 b = 32 and in the truth-start runs): the variance face of unbiasedness.
- `bs = 0.999` (moment memory shorter than ~10 inter-arrival times) loses: S1 b = 64 KL 0.0222 vs 0.0061.
- Fast centring helps at S2 b = 256 and hurts at b = 32 with short memories; no single default wins everywhere.
- All-coordinate SkewCap on MNIST-Zipf (pre-registered, Section 5b) and the intercept-only variant (both problems).

## 5b. Pre-registered re-test (registered at 20:28, before the run; job ds-s2pre)

Fresh S2 instance (`--inst 777`), b = 128 and 256, same protocol. Single design variant: SkewCap-fast (0.95, 0.95).
Success criterion: lower mean excess loss than every baseline run (AMSGrad, Adam (0.9, 0.999), (0.9, 0.99),
(0.95, 0.95), SGD + momentum, ADOPT (0.999)) at BOTH batch sizes. **Result: met** (part s2_pre). b = 128: SkewCap
0.0035229 +- 3.6e-5; best baseline AMSGrad 0.0035822 (-1.7 %, paired t = -1.9 on 4 dof, 4 of 5 seeds), Adam (0.9,
0.999) 0.0036240 (-2.8 %, 5/5), Adam (0.9, 0.99) 0.0037043, SGD 0.0041007, Adam (0.95, 0.95) 0.0058758, ADOPT
(0.999) 0.0742 (unstable). b = 256: SkewCap 0.0018976 +- 4.0e-5; best baseline Adam (0.9, 0.99) 0.0019642 (-3.4 %,
t = -6.8, 5/5), Adam (0.9, 0.999) 0.0019694, AMSGrad 0.0019970 (-5.0 %, t = -13.5), SGD 0.0022473, Adam (0.95,
0.95) 0.0025036, ADOPT (0.999) 0.118 +- 0.12. (Not pre-registered, same run: SkewCap-fast (0.9, 0.99) 0.0034936 and
0.0019070.) Caveat: I chose b = 128, 256 knowing that at b = 32 this variant loses by 94 % (Section 4).

Second pre-registered test (registered at 20:34, before the run; job ds-s3): ridge softmax regression on MNIST with
classes subsampled to a Zipf profile (part s3: class of rank k keeps round(6000 k^-2) images, n = 9141, rarest class
0.66 %; intercept added; lambda = 1e-4; T = 5000; b = 32 and 128; metric F - F*, F* by L-BFGS, |grad| <= 2.4e-8).
Variants SkewCap-fast (0.95, 0.95) and (0.9, 0.99); a gain is claimed only if one of them has a lower mean than every
baseline at both b. **Result: failed, clearly** (part s3). Best baselines: b = 32 AMSGrad 0.008802 +- 3.7e-4 (SGD
0.009105, Adam (0.9, 0.999) 0.009214); b = 128 SGD 0.001507 +- 5.7e-5 (Adam (0.9, 0.999) 0.001912, AMSGrad
0.001962). SkewCap-fast (0.9, 0.99): 0.012724 (+45 %) and 0.004650 (+208 %); (0.95, 0.95): 0.035226 and 0.011341.
It is worse than plain Adam at the SAME setting: (0.9, 0.99) +2 % (b = 32, t = 1.1) and +107 % (b = 128, t = 12);
(0.95, 0.95) +27 % and +96 %. Heuristic reading: on pixel features the skewness of every weight coordinate comes
from sparse features, not from rare classes, and the estimation noise of the offsets is amplified by the
ill-conditioning (ridge 1e-4) in parameter space. Exploratory follow-up (NOT pre-registered; parts s3_b, s2_preb):
the same SkewCap-fast variants with the offset on the intercept coordinates only (`skewcapb_*`). MNIST-Zipf, (0.9,
0.99) / (0.95, 0.95): b = 32 0.012864 / 0.029989, b = 128 0.0031843 / 0.0084523: +3.5 to +46.4 % against plain Adam
at the same setting (paired t >= 8). S2 instance 777: b = 128 0.0038439 / 0.0069352, b = 256 0.0020230 / 0.0028178:
+3.0 to +18.0 % (t >= 36). So the S2 gain comes from the offsets on the weights; restricted to the coordinates the
theory is about, the offset loses.

## 6. Risks

Five seeds, one or two instances per problem, convex models only; equal lr tuning, but the design had 9 variants and
I fixed `bs`, the cap and the centring after pilot runs (hence the pre-registered tests). S1 from z_0 = 0 tests speed
more than bias (rare decile still converging at T = 10^4); the truth-start runs use rates tuned elsewhere. No deep
network or LLM-style (0.9, 0.95) training. The S2 gains (2-5 %) are small and do not survive the intercept-only test.

## 7. Next steps

(1) finite-beta2 rho table in place of `min(kappa/2, 1)`; (2) explain why the S2 gain sits on the weights, not on
the intercepts, before any further benchmark; (3) only then, the output layer of a small language model trained with
(0.9, 0.95) against Adam (0.9, 0.999) and AMSGrad; (4) review of the cap rule and the code by a second agent.
