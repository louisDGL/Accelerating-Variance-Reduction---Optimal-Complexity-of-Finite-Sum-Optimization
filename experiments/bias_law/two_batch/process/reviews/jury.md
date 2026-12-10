# Jury read of the two-batch plan and draft (2026-12-10)

Inputs: the briefs, the draft and its macros, the phase A JSON files, the scripts as of 10 Dec. [quick] = my own check.

## 1. Fairness of the comparison
- Gradient cost. Muon(2b) sits next to R1/R2 everywhere (tb_lib NOTABLE, C_COOL). But in phase B every method runs the
  same T steps: Muon(b) and the SAGA variants use b gradients per step, R1/R2/Muon(2b)/naive use 2b. That does not matter
  for the bias at the zero, but it does matter for the columns "one run, averaged" and "last iterate" of Table B. Label
  them "equal steps" or add Muon(b) at 2T. Phase C is at equal gradients (passes). There, SAGA's table fill is not
  charged, although the docstring says "charged one pass" (0.3%, but the docstring is wrong).
- Polar factors 1/1/2/3 and SAGA 0: stated, not normalized. Memory: "none" for R1/R2 is wrong. They keep G1 next to Gbar
  (one extra K x d buffer), and phase D needs two EMA buffers, twice Muon's optimizer state.
- Sampling. With replacement without a table and distinct indices with one: consistent within each family, and the
  bias law assumes i.i.d. draws. Say so. Practical Muon reshuffles epochs (without replacement), and this is not
  covered.
- Lengths. In B the polar methods share the paper's eta_t untuned. Their steps differ in size: E|R1|^2 = 3 - sqrt2 = 1.59,
  E|R2|^2 = 1.09 against 1 (1-D Gaussian, G = 0), with operator norm up to 1 + sqrt2. So equal eta_t is not an equal
  step. That is fine for the zero but not for the precision columns.
- Phase C grid (tb_slurm): q in {0.7..0.99}, lr0 in {0.01..10} by half-decades, the same for all cooldown methods. Good.
  q = 0.99 leaves 0.99^300 = 5% of lr0 at the end, so the slow end is covered unless q = 0.99 is selected (then add
  0.995). The 2b methods take half as many steps of the same per-pass length, so their total length is halved, and a
  sqrt(10) grid cannot match a factor 2 exactly. Selection and reporting use the SAME seeds 10-19, while the repo's own
  protocol (M9) tunes on 0-4 and confirms on 10-19: this is a winner's curse, larger for the noisier R1. The draft's
  Table C caption still shows the OLD grid (q in {0.8,0.9,0.95}, eta0 in {0.03..3}), typed by hand.
- Horizons and chains. B: T = 240000 with checkpoints at T/8, T/4, T/2 and T. Chains: 512 for Muon, 4096 for R1/R2, 256
  for SAGA. C: 300 passes and 10 seeds. Error bars: the jackknife s.e. of a NUCLEAR NORM is invalid when the true bias
  is near 0 (the norm is not differentiable at 0, and its floor is about sigma*sqrt(6)). Report the signed component
  along Muon's bias direction (as phase A does with the signed c), or an upper bound. C gives the median and range over
  10 seeds, which is not a CI. Say so.

## 2. Sentences not supported, or stated too strongly
- Verdict (i): "The weight sqrt2 cancels the 1/b bias of Muon at leading order (derived; exact computation in dimension
  one, Monte Carlo for 1x3 and 2x3 noise)". This holds only for i.i.d. noise that does not depend on the iterate and has a
  FINITE THIRD MOMENT. [quick] With Lomax noise, alpha = 2.5 (finite variance), the corrected zero is 0.356, 0.347 and
  0.326 times Muon(2b)'s at b = 4, 16, 64, against the heuristic 2 - 2^{(alpha-1)/2} = 0.318: there is no gain in order.
  The 1x3 Monte Carlo resolves the corrected zero only at b = 2 (4.9 s.e.) and b = 4 (2.1 s.e.). From b = 8 on it is
  "consistent with 0".
- Verdict (i): "at b = 8, the limit gradient is \tbBzeroGainEight times smaller than that of Muon at the same gradient
  cost". This is the zero of a Monte-Carlo mean field, not a measured limit (convergence is not proved). It is a ratio
  whose denominator may be unresolved, so give a one-sided bound. It is one instance (seeds 5 and 6 are zeros only).
  Why b = 8? Give all b.
- Verdict (ii): "on Muon's geometric cooldown it freezes like Muon, at $10^{-1}$ of the initial squared distance, where
  SAGA+Muon reaches ...". The number is typed by hand and was written before the runs. "Freezes like Muon" does not
  separate a bias floor from a noise or schedule floor, and C cannot test the correction anyway. Its labels are Gaussian
  (make_matrix_ls), so the eps x^T part of the noise is symmetric and g_* comes only from the ridge shrinkage and the
  finite-sample skew. And b = 8-32 is far below Kd = 320, outside the leading-order regime.
- Verdict (iii): "at the price of 2b gradients and two or three polar factors per step, and of noisier steps". This
  omits the extra gradient buffer and the loss of the spectral-norm bound (operator norm up to 2.41). "Noisier" should
  be quantified: the asymptotic variance of the averaged iterate at equal steps is 2(3 - sqrt2) = 3.2x (R1) and
  2(5/2 - sqrt2) = 2.2x (R2) that of Muon(2b) (1-D Gaussian, derived; phaseA_extra will measure 2x3).
- Sec. 1: "The first-order lemma ... then gives, for |G| = O(1/b), Phi_b(G) = sqrt b J(G - g*/b) + O(b^{-3/2})". The
  O(b^{-3/2}) remainder needs the second-order Edgeworth term and the parity argument ("derived, formal" in BRIEF2), not
  the first-order lemma. Display it as formal.
- Sec. 1: "sqrt b xi_b is Gaussian up to a skewness correction of size b^{-1/2}". This holds at fixed dimension, not in
  phase C (Kd = 320 against b <= 32).
- Sec. 1: "(i.i.d. noise that does not depend on the iterate, Cramer's condition or a bounded lattice law)". The finite
  sum of B is a discrete non-lattice law, so it satisfies neither condition, and its noise depends on the iterate. B is
  a robustness test, outside the hypotheses even for o(1/b). Say it in the B paragraph.
- Table, R1/R2, "where it stops: grad F = o(1/b) (derived)". "Stops" suggests convergence, which is not proved, and on
  B this is measured, not derived. Write "zero of the mean field". Memory column: "none" (see 1).
- Results A: "at b = 4, $\tbAoneCorrAtFour$ against $\tbAonePlainAtFour$". This is cherry-picked: in 1-D the corrected
  zero changes sign between b = 2 (+1.7e-4) and b = 4 (-8.0e-6). At b = 4, b^2 x zero = -1.3e-4, 7x below its limit
  -9.25e-4. Quote b^2 x zero for all b, or b = 8.
- report_numbers: "AthreeCorrSlopeA -2.0 +- 0.4" (1x3 fit over b in [1,16]) must not enter the note. It is fitted on
  unresolved points (b = 16 is at 0.02 s.e.), and its bootstrap keeps only the 160/400 resamples with one sign
  (selection). The 1-D exact exponent -1.99 is fine.
- Results B: "The stochastic runs go to these zeros." Keep it only if the run bias equals the zero within 2 s.e. AND
  does not drift across T/4, T/2, T. The tail average has an O(eta_t) nonlinearity bias (eta ~ 4e-3 at t = 6e4), which
  may exceed an O(1/b^2) zero.
- Captions (c) and Table C: the grids are typed by hand and outdated. Generate them from the JSON.

## 3. Missing baselines and controls (most certain first)
1. Averaged plain minibatch SGD, no table, same b, same T and the same t^{-3/4} decay (B), and the same cooldown grid
   in units of 1/R^2 (C). It is unbiased and table-free, and "why not SGD?" is the first question. Answer: the bias is
   specific to the normalized step, and the study is about Muon's step.
2. What limits Muon in C: its bias or its step noise? Without this, C says nothing about the correction (run 1 below).
   The planned data already give part of it: the floors of Muon(b) at b = 8, 16, 32 and Muon(2b) at 16, 32, 64 should
   scale as 1/b^2 if the floor is the bias.
3. Fresh confirmation seeds for the selected cells of C, and a flag when a selection is on the edge of the grid (M9
   protocol).
4. Finite-horizon bias-variance: the horizon at which R2's single-run tail-average error drops below Muon(2b)'s, from
   the B checkpoints. Also the "equivalent batch" b_eq = g_*/|zero_corr|, so that a reader can compare with simply
   raising Muon's batch (no new run).
5. Heavy-tailed noise (finite variance, infinite third moment) in A: the condition of the claim (run 4).
6. Weight-2 control: already in A and B. It is the parameter-free test (1-D: 0.2265; 1x3 b = 64: 0.2255 +- 0.0034). Keep
   it prominent.
7. Newton-Schulz map. The weight needs only 0-homogeneity, so it is derived to carry over with Frobenius
   pre-normalization, but it is untested (run 5). Muon's eps = 1e-7 breaks the homogeneity only at |G| ~ 1e-7.
8. Low priority, answer in one line. Three levels (b, 2b, 4b; weights 1/3, -sqrt2, 4/3 on Phi_b, Phi_2b, Phi_4b, slope
   sqrt b J): [quick] 1-D exact gives b^3 x zero -> -5.2e-4 (b = 8..512), i.e. O(b^-3), at 4b gradients and more noise.
   Independent instead of nested batches: same mean field, E|R1|^2 = 3 instead of 1.59 (1-D Gaussian), 3b gradients, so
   nesting is strictly better. Equal number of polar factors: irrelevant at 2x3 and small in practice.

## 4. Untested failure modes the note must name
- b = 1, or b below the rank: the half-batch polar factor has rank one (Frobenius 1 against sqrt2 for polar(Gbar)), and
  the expansion does not apply. B at b = 1 shows the small gain. C excludes b < K = 8 (Muon made no progress at all).
- Heavy tails: [quick] alpha = 2.5 gives a ratio of about 0.33 at every b, so the order is lost. For 3 < alpha < 4 the
  order should drop from b^-2 to b^-(alpha-1)/2 (heuristic). Lattice noise: the 1-D field is piecewise constant and the
  zero is an interval.
- Iterate-dependent, discrete (finite-sum) noise: outside the hypotheses. Kd >> b: the Edgeworth expansion is not
  asymptotic. Momentum: only D (beta 0.5, 0.9; b <= 8; one instance). Newton-Schulz, eps, bf16, non-quadratic: untested.
- The step has operator norm up to 1 + sqrt2. It is no longer a spectral-norm steepest-descent step, and at Muon's
  cliff schedules (M9: the fastest q sits next to a cliff) a larger step can fall off the schedule. The potential
  sqrt2 Psi_2b - Psi_b is a difference of convex functions, so convergence is not proved. The radial sign is checked only
  on 52 directions for i.i.d. 2x3 noise.
- Reshuffled epochs (sampling without replacement), as practitioners use: the bias law differs. Not covered.

## 5. Extra runs (at most five, ranked; each under about 2 core-hours)
1. Bias diagnosis on the C instance (ls-cond 8x40, n = 200). In phaseC.run, replace lr0 q^(...) by
   eta_t = lr0 (1 + t/t0)^(-3/4) with lr0 = 0.3, t0 = 1000, and accumulate the tail average over (T/2, T]. b = 16; muon_b,
   muon_2b, R2, saga_muon; T = 200000 steps; 16 chains each (about 30 s per chain). Measure ||grad F(Wbar)||_* pooled
   over the chains, its signed component along Muon(2b)'s, and ||Wbar - W*||^2/||W*||^2, at T/4, T/2 and T. It supports
   or kills the reading of verdict (ii). If Muon(2b)'s bias is below the C floor, C cannot judge the correction. If R2
   removes a resolved bias, "freezes like Muon" is a schedule effect.
2. Confirmation in C. For each (method, b), rerun the selected (q, lr0) and its two lr0 neighbours on seeds 20-29
   (6 x 3 x 3 x 10 = 540 short runs, < 1 core-hour). If the selection is q = 0.99 or lr0 in {0.01, 10}, add q = 0.995 or
   the next half-decade. Report the confirmation median and range. This supports every number of Table C against
   selection bias.
3. Averaged minibatch SGD. Method "sgd" in phaseB.run_task: W <- W - gamma_t G1, G1 a with-replacement batch,
   gamma_t = c (1 + t/200)^(-3/4) / max|x_i|^2, c in {1/4, 1/16}, b in {1, 8, 64}, T = 240000, 128 chains, tail average.
   In C, the same with lr0 q^(pass)/R^2 on the cooldown grid, c in C_CS. Measure the bias (expected: at the MC floor)
   and the distances. This supports the statement that the bias is specific to the polar step, and it is the table-free
   unbiased reference.
4. Heavy tails in A (1x3 closed form, secant). In one_replication, replace the Gamma draws by means of b i.i.d. Lomax
   draws standardized to mean 0 and variance 1, alpha in {2.5, 3.5}; b = 1..64, S = 1e6 x 20 replications. Measure the
   corrected zero over Muon(2b)'s zero and the log-log slopes. Predicted (heuristic): ratio -> 2 - 2^{(alpha-1)/2}
   (0.318) at alpha = 2.5, and order b^-(alpha-1)/2 = b^-1.25 at alpha = 3.5. This kills the unqualified "cancels the 1/b
   bias" and adds "finite third moment (fourth for the b^-2 order)".
5. Newton-Schulz map in A, 2x3. A ProjNS class (Muon's quintic 3.4445, -4.7750, 2.0315, 5 steps, Frobenius
   pre-normalization, with and without eps = 1e-7) in place of Proj2; b in {2, 4, 8, 16, 32}, S = 1e6 x 20 replications.
   Measure the zeros of Muon(2b), of the corrected field and of the weight-2 control, and the 0.2265 ratio. This
   supports "applies to Muon's actual map" (predicted by 0-homogeneity). Vectorize it: a naive version did not finish
   4e5 x 4 x 2 within 2 minutes.

## 6. Questions a jury would ask, with honest answers
1. Converges to the corrected zero? Not proved (no convex potential); only the radial sign (i.i.d.) and B checkpoints.
2. Why sqrt2 and not 2? Half-sample jackknife of b^{-1/2} Phi_b. Weight-2 control: 0.2265 predicted, 1-D exact 0.2265,
   1x3 0.2255 +- 0.0034 at b = 64. Three levels give O(b^-3) in 1-D [quick].
3. Better PRECISION than Muon(2b) at equal gradients? Only when the bias dominates: averaged-iterate variance 2.2-3.2x
   (1-D Gaussian). Crossover from the B checkpoints. No gain expected on a finite cooldown.
4. Why not averaged SGD (unbiased, no table)? Unbiased on these quadratics; the point is Muon's geometry (run 3).
5. Is Muon's floor in C its bias? Unknown: Gaussian labels, b << Kd, same seeds for selection. Runs 1-2 answer it.
6. CI of the headline gain, why b = 8? Lower bound where unresolved; one instance (+2 for zeros); show all b.
7. Momentum, Newton-Schulz, heavy tails? D partly; NS derived, untested (run 5); heavy tails fail [quick, run 4].
8. New? "Not found" (Richardson, jackknife, MLMC debiasing of sign/normalized/polar steps); no novelty claim.

## 7. The most misleading take-away
The box reads as "on a real finite sum the correction makes Muon end X times closer at the same cost". X is the zero
of a Monte-Carlo mean field (possibly over an unresolved denominator, one instance), convergence to it is unproved, the
steps are 2-3x noisier, and the cooldown verdict ("10^-1") was written before the runs, outside the theory's regime.
