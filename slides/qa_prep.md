# Q&A preparation: From SAGA to Muon

Likely questions from a Statistical Learning Theory audience, with short answers and the backup slide to show.
Rule for answering: say whether a statement is **proved**, **measured**, or **conjectured**, and do not go beyond what
is written here.

Questions 25–37 and the corrections to questions 10, 12–14, 16, 18–20, 23 and 24 come from a check of every statement
against its source in the repository (1 December 2026). Where a number is not on a slide, the answer names its file.
Questions 38–40 and backup B7 were added the same day from a reading of arXiv:2602.11557v2 (Li, Tang and Zou), of
Algorithm 1 and Theorem 2 of arXiv:2509.26337v1 (FedMuon) and of Section 6 of arXiv:1603.05953v6 (Katyusha); each
statement about them was checked on the pages, and two reviews of the wording followed.

---

## The bias (slides 6–7)

**1. Is the bias law exact?**
No. It is a leading-order law: ∇F(W∞) = g*/b_eff + o(1/b), proved as b → ∞. On real data (digits, least squares,
4×16) the excess loss agrees with ⟨g*, H⁻¹g*⟩/(2 b_eff²) to within 15 % for b_eff ≥ 2048, with no fitted constant.
For small batches (b_eff between 32 and 512) it is off by up to a factor of 5. → *A2, slide 7.*

**2. Why a median and not the mean?**
The average polar step, E[polar(G + ξ)], is a subgradient of the noise-smoothed nuclear norm
ψ(G) = E[‖G + ξ‖* − ‖ξ‖*]. The iteration is stochastic mirror descent on ψ, so it settles at the minimizers of ψ. Those
are minus the nuclear-norm medians of the noise. Analogues: sign descent goes to the coordinatewise median, normalized
SGD to the geometric median. → *A1.*

**3. What exactly is assumed?**
For the median limit (proved): F strongly convex with Lipschitz gradient, i.i.d. additive noise with finite variance,
any norm, momentum β ∈ [0, 1), steps η_t = η₀(t + t₀)^(−θ) with ½ < θ ≤ 1. Nothing else is assumed about the noise law.
For the 1/b law (proved): Cramér's condition, or, for the nuclear norm, any bounded noise with nondegenerate
covariance, lattice laws included (all sizes except 1×1). One honest caveat: this proof quotes a classical Edgeworth
theorem (Bhattacharya–Rao, Thm 20.1) whose exact form we have not re-read in the original. The 12-page paper states
the i.i.d.-entries case as a formal expansion. → *A1, A2.*

**4. Real gradient noise depends on W. Does the theorem cover finite sums?**
The median theorem assumes additive noise. A separate result covers parameter-dependent noise locally (zeros of the
mean field sit at W* + H⁻¹g*/b + o(1/b)); it is proved with the same quoted-theorem caveat. The digits experiment is
exactly this case. → *A2.*

**5. Why not just decay Muon's learning rate, as for SGD?**
Decay is the setting of the theorem: with decaying deterministic steps Muon converges to the median point, not to W*.
No schedule in that class removes the offset. SGD differs because its map is linear, so the mean (zero) is what
matters.

**6. Does momentum fix it?**
Only partly. Momentum acts through b_eff = b(1 + β + β²)/(1 − β²). The variance-effective batch is b(1 + β)/(1 − β). At
β = 0.9 the variance is divided by 19 and the bias only by 14.3. → *A3.*

**7. When is g* zero? Is real gradient noise skewed?**
g* = 0 for symmetric noise. It is set by the third cumulant (exactly, by two contractions of it, for isotropic
covariance). An intercept or skewed residuals is enough to make it nonzero, and g* ≠ 0 on the digits problem. → *A2.*

**8. Your 1-D example: the 1/b law fails for sign descent with lattice noise. Is that a problem?**
No. The example only illustrates the nonlinearity at batch size 1. The median characterization holds for any norm:
there the median is −1, so sign descent stops where ∇F = +1. It is the 1/b law that is false for 1×1 lattice noise
(proved), and it holds for every matrix size except 1×1. → *A1.*

**9. How does Muon's bias compare with sign descent's?**
With i.i.d. skewed entries, the per-entry offset of K×d Muon is that of sign descent divided by a factor between
(max(K, d) + 2)/3 and (K + d + 1)/3 (proved). → *A4.*

**25. How large is the bias at the batch sizes where Muon is used?**
We measured it on one problem only, the digits problem of slide 7 (4×16 least squares, no table, decaying steps).
There it is small once the effective batch is large. As a share of the initial gap F(W₀) − F*, the excess loss at the
limit is 17.9 % (b = 4), 8.9 % (b = 16), 4.5 % (b = 32), 0.53 % (b = 128) and 0.018 % (b = 512) without momentum; with
momentum 0.9 it is 0.51 % (b = 4), 0.060 % (b = 16) and 0.0008 % (b = 128). At a fixed batch size it never vanishes.
The freeze of slide 9 is another effect (question 26). Measured; `results/bias_law/figure_data/fig_digits.json`.
→ *slide 7, A3.*

## The fix (slide 8)

**10. You show a fixed point. Do you prove convergence?**
These are two separate statements. **Fixed point** (proved, any SAGA/SVRG estimator): at W* with a refreshed table,
the estimate is 0 for every batch, and this is the only fixed point. **Convergence** (proved, Prop. 5(b)): linear rate
D_t ≤ D₀ρ^t for ridge GLMs with the exact polar factor, no momentum, table entries at most A iterations old, μ_op ≤
L_max, and the slow cooldown η_t = η₀ρ^(t/2) with the prescribed η₀ = (2μ_op D₀)^(1/2)/(L_op + 10 A L_max) and
ρ = 1 − μ_op/(L_op + 10 A L_max). **Not covered:** the fast cooldowns used in experiments, momentum, Newton–Schulz,
and the critical q. On the two 8×40 instances, in log(1/q), q = 0.8 is 3·10⁴ to 9·10⁴ times faster than the certified
cooldown with the sure age bounds of a cyclic or reshuffled order, and 6·10⁵ to 9·10⁵ times faster with the
high-probability bound for independent batches (300 passes, probability 0.95), which is what the runs use. A
vanishing learning rate alone does not imply convergence. → *B2, B2′.*

**11. How do the ages A arise?**
At most n/b for a fixed cyclic order, 2n/b − 1 for a fresh permutation per pass, and ⌈(n/b) log(nT/δ)⌉ with
probability 1 − δ for independent batches. → *B2.*

**12. Why does the estimator error vanish? Does that explain the speed?**
‖ω − ∇F(W)‖* ≤ (L_max + L̄) max_i ‖W − φ_i‖_op, with no rank factor, because per-sample GLM gradients are rank one
(proved). It does not explain the speed. Along one fast run on each of the two 8×40 instances (exact polar factor,
q = 0.8, η₀ = 0.1) the error is still 2.3 to 3.5 times the gradient, so this bound cannot give a decrease. Averaging
over the sampled index is not established as the explanation either: at the seven states examined on each run, the
one-step mean of D_{t+1}/D_t lies between 0.990 and 1.005, and on the least-squares run it is above 1 at two states
of seven. The decrease is observed along the run, not proved. → *B3.*

**13. Why SAGA rather than SVRG?**
The fixed-point argument covers both, but a fixed point is not its attraction. Measured in the head-to-head experiment
(batch one, nuclear-scaled polar step, constant steps): with the loopless-SVRG estimator the step misses the target on
all six instances (0/10 seeds on five, 1/10 on one), where the SAGA table reaches it on 9/10 or 10/10 seeds.
Memory-free variants built on an anchor do converge, with more passes: 22.9–129.2 for anchor-PolarGrad L-SVRG against
18.0–43.5 for SAGA–Muon (SVRG is charged two gradients per step). SVRG was not run inside the fast fixed-length
cooldowns (only on the certified slow one, on a 12-sample instance: question 40), so memory-free debiasing on the
schedules we use remains open. The table costs n × K numbers for a GLM layer (rank-one
storage): less than the data when K < d, as much as the data on our 20×20 instances. `muon/results/digest.md`, M1
overview. → *C4, E1; the published SVRG method: B7, question 38.*

**26. Is the 8–15 % of slide 9 the bias of slides 6–7?**
Not as such. Slides 6–7 are a statement for slowly decaying steps and large effective batches. Slide 9 is batch one
on a geometric cooldown, whose total length is finite: an estimator that does not vanish at W* is outrun, and the
iterate freezes. The level depends on the schedule: at slower geometric cooldowns, up to q = 0.98, the run without a
table still ends between 0.25 % and 12 % (audit check, one seed). What the table changes is established separately:
the estimate vanishes at W* for every batch, so W* is the only fixed point (proved), and the same cooldown then
converges (measured, B5). Do not say that the bias law predicts the 8–15 %. → *B1, B5.*

**27. With momentum or Newton–Schulz, is W* still a fixed point?**
Yes: with the table at W* the estimate is zero for every batch, a zero momentum buffer stays zero, and both maps send
0 to 0. This is a three-line argument; it is not written in the paper. Convergence with momentum or with
Newton–Schulz is measured, not proved: Proposition 5 needs the exact polar factor and no momentum. → *B2, B4.*

## The experiments (slides 9–10)

**14. The curves on slide 9 use different schedules. Is the comparison fair?**
They differ, and the caption lists them: with the table q = 0.8 (η₀ = 0.3 for the exact polar factor, 0.1 for
Newton–Schulz); without a table q = 0.75, η₀ = 0.3. That last point is the one that tuning selected for Newton–Schulz
with momentum *and the table*: the runs without a table were not tuned on their own. (The orange Newton–Schulz curve
is drawn at q = 0.8, η₀ = 0.1, a point chosen once for all instances, where no seed leaves the schedule.) The fair
comparison is the matched one: same schedule (q = 0.75, η₀ = 0.3), map, momentum and seeds. There, on this
least-squares instance, four of five SAGA-table seeds reach about 10⁻¹⁸ (one leaves the schedule at 2.6·10⁻⁶, because
that point sits next to a cliff in q), and without a table the five runs of Muon freeze at 8–9 % of the initial
squared distance (MARS-M, on that schedule with its own momentum: 13 %). With their own tuning (cosine schedule,
minibatches of 16 or 32), Muon, MARS-M and STORM-Muon end between 10⁻⁴ and 2·10⁻² on the six instances and do not
reach the 10⁻⁶ target (`muon/results/digest.md`, M1 overview). → *B5, B5′.*

**15. Where does the 10⁻¹⁸ floor come from?**
Newton–Schulz first normalizes by ‖G‖_F + ε with ε = 10⁻⁷. As ω_t → 0 this breaks scale invariance and the step
shrinks. With ε = 10⁻³⁰ the floor is 4·10⁻³⁰. Newton–Schulz also does not map singular values exactly to 1. → *B4.*

**16. Is the speed-up from the spectral geometry, or just from normalization?**
At batch size 1 it is not specific to Muon: a Frobenius-normalized or sign step, tuned on the same grid of
cooldowns, matches it (0.92–1.06). With b = 16 or 32 the spectral map needs 0.58–0.93 of the passes of the best such
control; this ratio is resolved to about 20 % only (on a four times finer grid, 0.58 became 0.69). It needs 0.41–0.89
of the passes of the faster of SAGA and B-SAGA (damped SAGA) at the same batch size; the finer grid moved that ratio
by less than 6 % in the five cells that were redone. → *C2, C1.*

**17. Did you cherry-pick the four bars?**
No. Slide 10 shows all eight comparisons: four instances, each at b = 16 (circles) and b = 32 (bars). Every instance and
batch size reported in the paper's minibatch study is included. → *C2.*

**18. What about wall-clock time?**
It was not measured for the recipe. Passes count gradient evaluations, not the factorization, and there is one
factorization per step, so n/b per pass. By the flop counts of C4, Newton–Schulz costs 2.75 (8×40) to 9.4 (20×20)
batch gradients at b = 16, and 1.4 to 4.7 at b = 32. Counting it, the saving in passes survives in one of the eight
cells of slide 10: least squares 8×40 at b = 32 with the exact polar factor, 0.62 of the flops of B-SAGA (with
Newton–Schulz, 0.99 at best). So the result is about data passes, not compute; it turns into a compute saving only
where a gradient costs much more than a factorization (b well above K, or a gradient that crosses a whole network).
The only timing in the repository is at batch one: an orthogonalized iteration takes 3 to 4 times a SAGA iteration
(numpy, 10×50). → *C4, B6.*

**19. How robust is the tuning?**
Every family was tuned on 5 seeds and confirmed on 10 fresh ones. SAGA and B-SAGA use step grids of ratio 2^(1/4); the
recipe is tuned on q in steps of 0.05 or 0.1 and on half-decades of η₀, where one notch of η₀ moves the passes by
12–28 %. On a four times finer grid the ratio to B-SAGA moved by less than 6 % (question 16); ratios between maps are
resolved to about 20 % only. The fastest cooldowns sit next to a cliff in q: tuned recipe points lose seeds at batch
one (7/10, 9/10, 9/10 on three of the four conditioning-limited instances; 9/10 and 8/10 on a memory-limited one), and
a run that leaves its schedule freezes for good. One point chosen once, q = 0.8 and η₀ = 0.1, loses no seed at batch
one on the four conditioning-limited instances (Newton–Schulz with momentum: 21.3–26.4 passes; exact polar factor:
25.0–32.7) but is too slow or fails on the two memory-limited ones. On factor-2 grids, at b = 16, the nuclear-scaled
step had looked 1.7–2.7 times slower than the best Euclidean method; with steps resolved it needs 0.55–0.75 of its
passes. → *C2′.*

**20. How large are the problems?**
n = 200 to 1000 samples. The minibatch comparison uses matrices 8×40 (n = 200) and 20×20 (n = 500); the 10×50
instances (n = 1000) are the memory-limited ones of C3. Softmax and least squares, synthetic, with exact minimizers.
The bias-law check uses real data (sklearn digits, n = 1797). → *C0, slide 9 caption, C2.*

**28. Which Euclidean methods did you compare with? Which method is the fastest on your instances?**
At b = 16 and 32: SAGA and B-SAGA only, both tuned; B-SAGA won the eight cells. At batch one our recipe is not the
fastest method of the study: SAGA or B-SAGA in a covariance metric needs 13.1–16.1 passes on the four
conditioning-limited instances (the better of the two on each), the tuned recipe 13.4–25.5; they are level on one
instance (13.4 against 13.5). Neither covariance-metric variant was run with minibatches. The recipe is ahead of the
deterministic and accelerated baselines in passes (L-BFGS 40–63, loopless Katyusha 37.6–77.6, Nesterov's method 98–203
or target not reached). We do not claim to beat the state of the art. `muon/results/digest.md`, M1 overview.
→ *C2, B6.*

**29. Is it really "Muon's recipe"?**
Partly. From Muon: steps of fixed length, the Newton–Schulz map (five iterations, ε = 10⁻⁷), Nesterov momentum, a
learning rate that is cooled. Our choices: the geometric form of the cooldown (Muon's reference runs decay linearly)
and the momentum 0.9 (Muon's default is 0.95); our runs are in double precision. The form matters: in one audit check
(one instance, three seeds) a linear cooldown with the table stops between 10⁻⁶ and 10⁻³, not at rounding level. And
with minibatches the fastest variants have no momentum: Newton–Schulz with Nesterov needs 0.43–1.07 of the passes of
B-SAGA, against 0.42–0.89 without momentum. Say "a geometric cooldown", not "Muon's own schedule"; the paper's heading
"Muon's own recipe" means the fixed-length Newton–Schulz step with a cooled learning rate, and the geometric form is
ours. → *B4, C2.*

**30. How do you choose q and η₀?**
Two constraints. A geometric cooldown has a finite total length, η₀/(1 − q^(b/n)), and a polar step has spectral
length η_t, so the iterate cannot reach W* unless η₀ ≥ ‖W₀ − W*‖_op (1 − q^(b/n)): η₀ must grow with b. Above that,
when q is safely above its critical value, a factor f too large in η₀ costs about ln f / ln(1/q) passes; q is the
sensitive one, and no result gives its critical value. Selected values for the spectral maps: q from 0.6 to 0.8; η₀
from 0.01 to 1 at batch one and from 0.3 to 10 at b = 16 and 32. → *C2′, B5′.*

**31. Is the gain from reshuffling specific to your method?**
No. A fresh permutation per pass refreshes every table entry once per pass, and linear SAGA gains from it: in
expectation, on sums with identical Hessians, up to two nats per pass instead of one (proved in the theory note on
sampling order of the main study, quoted on backup C3). Measured for the recipe on the two memory-limited instances
(n = 1000, exact polar factor, 5 seeds): passes to 10⁻⁹ go from 16.7–20.0 to 9.1–12.2 at b = 20 and 50. On a
conditioning-limited instance the gain is 38.7 to 29.5 passes at b = 20 and nil at b = 50. The gain is not a property
of the table alone: on a model where only the table limits the speed, reshuffling changes nothing at b = 20 and 50.
The instances lose more than that model to independent batches, and reshuffling removes that loss; why is not
established. → *C3.*

**32. You reach 10⁻²⁹. Who needs that?**
Nobody: it is a diagnostic. It shows that no floor is left, which is what separates a fixed point at W* from a small
offset. Such accuracies are far below the estimation error of n = 200 to 1000 samples, and optimization need not go
below the statistical error (Bottou and Bousquet, NIPS 2007). The speed claim is at 10⁻⁶ and does not rest on high
precision: at the target 10⁻³, with the same tuned points, the exact polar factor needs 0.41–0.82 of the passes of
B-SAGA in the eight minibatch cells (`muon/results/M9_summary.json`). → *slide 9, C2.*

## The method: limits and practical value (backup B6)

**33. What are the main drawbacks of your method?**
Five. (1) Memory: a table of n gradients, n × K numbers only because a GLM gradient has rank one, and a fixed dataset
that is revisited. (2) Compute: one polar factor per step, not counted in the passes (question 18). (3) Theory: the
proof holds for a cooldown 10⁴ to 10⁶ times slower than the one used, without momentum or Newton–Schulz
(question 10). (4) Tuning: the cooldown is mandatory and sits next to a cliff (question 19). (5) Scope of the gain:
nothing specific to Muon at batch one, and no proved gain over SAGA (questions 16 and 21). → *B6.*

**34. And what does it buy in practice?**
Four things, all measured on small synthetic convex problems. (1) Convergence where Muon freezes: on least squares
8×40, at the same schedule, map, momentum and seeds, about 10⁻¹⁸ with the table (four seeds of five) against 8–9 %
without (B5). On the softmax instance at its own matched point, four seeds of five leave the schedule (they end
between 10⁻¹² and 3·10⁻⁵, against 24–28 % without a table); at q = 0.8, η₀ = 0.1 all five stay on schedule on both
instances. (2) Fewer data passes with minibatches: 0.41–0.89 of those of SAGA and B-SAGA at b = 16 and 32, in all
eight cells. (3) A simple variant is enough: Newton–Schulz without momentum reaches the target on 10/10 seeds in the
eight cells, with 0.42–0.89 of the passes of B-SAGA. (4) No extra gradient: b per-sample gradients per step, as for
Muon, after one pass that fills the table. → *B6, B5, C2.*

**35. Where would you use it?**
On a softmax layer or a linear probe trained alone on frozen features: a fixed dataset visited many times, a matrix
parameter, a ridge-regularized convex loss. That is the setting of our runs, and there the memory is one that is
already accepted: the SAG and SAGA solvers of scikit-learn store the same n × K array of per-sample residuals. Two
cautions: those solvers work at batch one and scikit-learn's default is L-BFGS, while our gain appears at b = 16 and
32; and we never ran the method on real data. → *E1.*

**36. Why not a memory-free variance reduction, such as MARS-M?**
Measured here: tuned on their own (momentum 0.95, cosine schedule), MARS-M and STORM-Muon end between 3·10⁻⁴ and
2·10⁻² on the six instances and miss the targets (question 14). On the geometric cooldown they freeze at 13–34 % of
the initial squared distance at batch one (least squares 8×40 and softmax 8×40), against 8–26 % for Muon without a
table; they ran on the cooldown tuned for the table. The reason we give, an estimate that does not vanish at W*, is
an argument, not a measurement. Their published guarantees are sublinear (MARS-M: order T^(−1/3) for the average
gradient norm, with decaying parameters), not a linear rate. Error feedback (Karimireddy et al., ICML 2019) is a
published route for biased maps: one extra buffer of the size of the parameter, and the rate of SGD, not a linear
rate; we did not test it. For SVRG, see questions 13 and 38. → *slide 9, B5.*

**37. Was the fix tested on the problem where the bias was measured?**
No. The bias is measured on digits (real data, no table, decaying steps); the fix is shown on synthetic problems with
a geometric cooldown. The link is the fixed-point statement, which holds for every finite sum (proved). One experiment
of the paper has both on the same finite sum (its Figure 3: least squares with an intercept and skewed residuals,
batch one, decaying steps): averaged polar steps go to the least-distances solution, the SAGA estimator to the
least-squares solution. → *B1.*

## Broader theory

**21. Does the "no free lunch" theorem contradict slide 10?**
No. The theorem concerns worst-case global constants: on ridge logistic or softmax losses, no norm (the spectral one
included) improves the condition number. The speed-ups are trajectory effects, from the curvature met near W*. → *D4,
D3, D2.*

**22. How loose is the SAGA certificate?**
Measured exactly along runs, the observed contraction exponent is 3.2 to 220 times the certified one. For κ ≥ 10⁴,
77–96 % of the gap comes from the two inequalities that use global constants. → *D1, D2.*

**23. What is new compared with the literature?**
Not found in the literature (we searched about 60 papers): the median characterization for polar steps, the SAGA-table
Muon with a linear-rate guarantee, and the explicit skewness-based bias law with b_eff. Known analogues: medians for
sign descent and normalized steps (Chen et al. 2020; Cardot et al. 2013); for Muon, non-convergence in dimension one
under skewed noise and an error bound of order 1/b plus the learning rate (Do, Dereich and Jentzen 2026);
momentum-based variance reduction for Muon (MARS-M); an SVRG anchor inside fixed-length steepest-descent steps, the
spectral norm included, for the max-margin problem on separable data, with sublinear margin rates (Li, Tang and Zou
2026; question 38); and, in federated learning, per-client control variates inside the same step (FedMuon, Takezawa
et al. 2025): by our own derivation from their algorithm, not a statement of their paper, one client per round, one
local step, no momentum and exact local gradients give a batch-one table at a constant step (question 39). Three
more searches on 1 December 2026 for a gradient table inside Muon or spectral steps found nothing beyond these. We
do not claim to beat the state of the art. → *B7.*

**38. How does your method differ from Li, Tang and Zou (2026)?**
Same skeleton: a finite-sum variance-reduced estimator inside the fixed-length steepest-descent step, the polar factor
in the spectral norm. Four differences. **Problem:** they study a linear classifier on linearly separable data, where
the loss has no finite minimizer, and ask whether the iterates reach the maximum margin; we take a strongly convex
ridge GLM and ask whether the minimizer is reached. **Estimator:** theirs is an SVRG-style snapshot with a full
gradient at the start of every epoch, under random reshuffling, and no table; ours is a SAGA table, filled by one
full gradient at W₀, with none afterwards. **Schedule:** polynomial steps of infinite sum for them; a geometric
cooldown of finite sum for us (question 40). **Guarantee:** they prove that the normalized margin converges to the
maximum margin for every batch size, with or without momentum, at a sublinear rate, for every entry-wise and Schatten
norm; we prove a linear rate for the function gap, for the spectral norm, without momentum, on a prescribed slow
cooldown, not the fast ones we run (Proposition 5; question 10). A margin rate and a function-gap rate are not
comparable, and neither method was run as a whole on the other's problems. → *B7.*

*Details, if asked.* Source: arXiv:2602.11557v2 (16 June 2026); their Figure 4 names the spectral variants
VR-Spectral-SGD and, with momentum, VR-Muon. Schedule: η_t = c·t^(−a), 0 < a ≤ 1. Convergence: Theorem 4.7; rate
O((n/b)^(5/2) (n + log t)/√t) at a = 1/2 without momentum (Corollary 4.8). Experiments: synthetic separable data
(n = 200) in three norms, a constructed batch-one dataset for Theorem 4.10 (n = 500), and a two-layer network on
MNIST, outside their theory. Our table holds n × K numbers for a GLM layer. *Without variance reduction* the two
studies point the same way, in different settings. Theirs (finite sum, reshuffling, margin): without momentum the
guarantee holds only at full batch (Theorem 4.1; Proposition 4.2 is a two-sample counterexample for reshuffled
signSGD started at zero); with momentum β₁, Theorem 4.4 guarantees, in the limit, a margin of at least
γ − 2(1 − β₁)m(m² − 1)R when this is positive (γ the maximum margin, R the bound on the ℓ1 norms of the features,
m = n/b), a lower bound that equals γ at b = n and tends to γ as β₁ → 1; at batch one, where the spectral step is
normalized SGD (their Lemma H.1, which our paper uses), Theorem 4.10 proves another limit direction on a constructed
dataset. Ours (i.i.d. additive noise, steps η₀(t + t₀)^(−θ) with ½ < θ ≤ 1): the gradient at the limit is minus a
nuclear median of the noise, g*/b_eff + o(1/b) for large batches, with g* = 0 for symmetric noise, for which 0 is a
median (the only one if 0 is in the support of the noise) (slide 7, A1–A3); this is not the freeze of slide 9
(question 26). *Proofs:* both bound the error of the estimator through the displacement from the stored points, at
most the sum of the last step lengths (their Lemma C.13, used in Lemma F.1; our Proposition 5(a)); their bound is
multiplied by a proxy G(W) of the gradient norm, ours is absolute. *Cost:* in our accounting their estimator takes
three gradient evaluations per sample and per epoch (n for the snapshot, two per sampled index), two if the residuals
at the snapshot are stored, which is the memory of the table; the table takes one. *What our experiments ran with
SVRG-type estimators* is another step rule (question 13): loopless estimators at batch one at a constant step size,
in Euclidean steps and in the nuclear-scaled step and its variants (split, frozen metric, anchor); none on a decaying
schedule or on the fast geometric cooldowns. The only fixed-length runs are the check of question 40: their estimator
on the certified slow cooldown, on a 12-sample instance.

**39. Is that really the closest method? What about federated learning?**
It is the closest we found on a single machine: the same fixed-length step applied to the minibatch estimator, with an
SVRG anchor in place of the table. In federated learning, FedMuon (Takezawa, Koloskova, Jiang and Stich,
arXiv:2509.26337, Algorithm 1) passes a client's momentum minus its stored control variate plus the mean of the stored
ones to the same fixed-length step. With one sample per client, one uniformly sampled client per round, one local
step, no momentum, exact local gradients (the initial control variates included) and their undefined N read as n, this
is our batch-one step at the constant learning rate η/n, with the ridge term kept inside the table: a derivation from
their algorithm box, checked numerically (`muon/theory_checks/check_fedmuon_special_case.py`), not a statement of
their paper. With several clients it averages polar factors, where we take the polar factor of the minibatch
estimator, and its guarantees are sublinear bounds for nonconvex objectives at constant parameters (their Theorem 2
for full participation, their Lemma 11 for S sampled clients). So a per-sample table inside the polar step is not new
in itself; what we add is the geometric cooldown, the linear rate of the fixed-length step on strongly convex GLMs,
the joint minibatch fixed-length step with a table and the bias law. Further relatives with sublinear rates: on a
constrained set, SagaFw (Reddi et al., arXiv:1607.08254) feeds a SAGA estimator to the linear minimization oracle of
a Frank–Wolfe step; in the sign geometry, SignSVRG (arXiv:2305.13187) signs an SVRG estimator plus a uniform dither
and SignRVR (arXiv:2310.15976) signs an epoch-anchored SVRG estimator. One relative has a linear rate with another
length rule: Katyusha (Allen-Zhu, arXiv:1603.05953, Section 6) feeds an SVRG estimator to the gradient step of an
arbitrary norm on strongly convex finite sums, with a length that scales with the estimator; we found no spectral
instance of it. → *B7.*

**40. Does your proof cover their SVRG snapshot? Their step sizes on your problems? Your method on theirs?**
**Their estimator in our proof:** yes, by the same proof, though it is not a statement of our paper. The staleness
bound holds for a reference point (theory notes, F12, remark (iii)), and the induction of Proposition 5(b) uses only
the age bound, which is n/b for a snapshot taken at the start of every epoch. Checked on one tiny instance taken from
our tests (ridge least squares, n = 12, W of size 3 × 4, b = 1, 2, 4, three seeds each, prescribed cooldown):
F(W_t) − F* ≤ D₀ρ^t at every iteration; the ratio is largest at the first step (0.991–0.998), at most 0.971 once
the snapshot is stale, and about 10⁻⁵ in median (`muon/theory_checks/check_prop5_svrg_snapshot.py`). The certified
linear rate therefore does not need the table: it comes from strong convexity, bounded staleness and the geometric
cooldown. The table changes the cost (question 38), and whether an SVRG anchor follows the fast cooldowns was not run
(question 13). **Their step sizes on our problems:** proved in our theory notes (F13(e)), not in the paper: with a
SAGA table, the exact polar factor, independent batches and deterministic lengths with Σ η_t = ∞ and Σ η_t² < ∞
(their schedules with ½ < a ≤ 1), F(W_t) − F* → 0 almost surely, without a rate and without a numerical test. One
experiment of the paper is on such a schedule (Figure 3(b): unregularized least squares, batch one,
η_t = 0.3(1 + t/200)^(−3/4), 32 runs): with the SAGA estimator the iterate, averaged over the second half of the run
and over the runs, ends 2.1·10⁻⁴ from the least-squares solution, where the same average without a table goes to the
least-distances solution. No linear rate is possible on such a schedule: while the estimator is nonzero, a
fixed-length step leaves the iterate at least half its length away from the minimizer, in spectral norm, at one of
two consecutive iterations (F2). **Our method on their problem:** not run, and it cannot be run as it stands: without
a ridge term the minimizer is at infinity, while a geometric cooldown has the finite total length η₀/(1 − q^(b/n));
their steps have an infinite total length, which a margin result needs. → *B7, B2.*

**24. Does any of this carry over to deep networks?**
Nothing is claimed there: every run is a ridge-regularized convex GLM, on synthetic data except the bias check on
digits. Three obstacles are known. (1) Memory: outside a GLM layer the table is n times the size of the layer.
(2) Muon is used on hidden layers; its authors keep AdamW for the embedding and the output layer, which is the layer
where our table is cheap. (3) A table needs a fixed dataset visited several times. Data augmentation, dropout and
batch normalization break the finite sum and need workarounds; even with them, Defazio and Bottou (NeurIPS 2019)
measure no variance reduction from SVRG during most of an epoch on large CIFAR-10 networks, because the iterate moves
too far from the stored point. Stored gradients would go stale in a table as well (our reading, not a result). What
remains is a softmax layer or a linear probe on frozen features (question 35). → *E1, B6.*

---

### Three numbers to know by heart
- 8–15 % remains without a table (least squares, batch one, geometric cooldown: Muon 8 %, MARS-M 13 %); about 10⁻¹⁸
  with Newton–Schulz; about 10⁻²⁹ with the exact polar factor.
- 0.41–0.89 times the passes of the faster of SAGA and B-SAGA (11–59 % fewer), at b = 16 and 32.
- b_eff = b(1 + β + β²)/(1 − β²): at β = 0.9 the bias falls 14.3× while the variance falls 19×.

### Wordings to avoid
- "The best Euclidean method": say "SAGA and B-SAGA at the same batch size" (question 28).
- "Muon's own schedule": the geometric cooldown and the momentum 0.9 are our choices (question 29).
- "Each curve at its own tuned cooldown": the runs without a table use a cooldown tuned for Newton–Schulz with the
  table (question 14).
- "The bias law predicts the 8–15 %": another schedule and another batch size (question 26).
- "Cheaper" or "the polar factor is amortized": the gain is in data passes (question 18).
- "Averaging over the indices explains the speed": not established (question 12).
- "We need 10⁻²⁹" or "a useful accuracy of 10⁻²⁹": it is a diagnostic that no floor is left (question 32).
- "The first variance-reduced Muon" or "the table is what gives the rate": an SVRG anchor (Li, Tang and Zou) and
  per-client control variates (FedMuon) are published, and our proof also covers an SVRG snapshot; not found is the
  linear rate (questions 23, 38–40).
