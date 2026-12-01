# Q&A preparation: From SAGA to Muon

Likely questions from a Statistical Learning Theory audience, with short answers and the backup slide to show.
Rule for answering: say whether a statement is **proved**, **measured**, or **conjectured**, and do not go beyond what
is written here.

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

## The fix (slide 8)

**10. You show a fixed point. Do you prove convergence?**
These are two separate statements. **Fixed point** (proved, any SAGA/SVRG estimator): at W* with a refreshed table,
the estimate is 0 for every batch, and this is the only fixed point. **Convergence** (proved, Prop. 5(b)): linear rate
D_t ≤ D₀ρ^t for ridge GLMs with the exact polar factor, no momentum, table entries at most A iterations old, μ_op ≤
L_max, and the slow cooldown η_t = η₀ρ^(t/2), ρ = 1 − μ_op/(L_op + 10 A L_max). **Not covered:** the fast cooldowns used
in experiments (q = 0.8 is 3·10⁴ to 9·10⁴ times faster in log(1/q)), momentum, Newton–Schulz, and the critical q. A
vanishing learning rate alone does not imply convergence. → *B2, B2′.*

**11. How do the ages A arise?**
At most n/b for a fixed cyclic order, 2n/b − 1 for a fresh permutation per pass, and ⌈(n/b) log(nT/δ)⌉ with
probability 1 − δ for independent batches. → *B2.*

**12. Why does the estimator error vanish?**
‖ω − ∇F(W)‖* ≤ (L_max + L̄) max_i ‖W − φ_i‖_op, with no rank factor, because per-sample GLM gradients are rank one.
Along the fast runs the error is still 2.3 to 3.5 times the gradient, so the observed speed is explained only on
average over indices. → *B3.*

**13. Why SAGA rather than SVRG?**
The fixed-point argument covers both. We used SAGA because, for GLM layers, the table is n × K (rank-one storage),
which is smaller than the data. Memory-free SVRG snapshots are listed as future work. → *C4, E1.*

## The experiments (slides 9–10)

**14. The curves on slide 9 use different schedules. Is the comparison fair?**
Each curve has its own tuned cooldown, as the slide says. At the same schedule, map, momentum and seeds as Muon
without a table (q = 0.75, η₀ = 0.3), four of five SAGA-table seeds reach about 10⁻¹⁸. One seed leaves the schedule at
2.6·10⁻⁶ because that point sits next to a cliff in q. Without a table, the runs freeze at 8–15 % of the initial
squared distance on this instance. → *B5, B5′.*

**15. Where does the 10⁻¹⁸ floor come from?**
Newton–Schulz first normalizes by ‖G‖_F + ε with ε = 10⁻⁷. As ω_t → 0 this breaks scale invariance and the step
shrinks. With ε = 10⁻³⁰ the floor is 4·10⁻³⁰. Newton–Schulz also does not map singular values exactly to 1. → *B4.*

**16. Is the speed-up from the spectral geometry, or just from normalization?**
At batch size 1 it is not specific to Muon: a Frobenius-normalized or sign step on the same cooldown matches it
(0.92–1.06). With b = 16 or 32 the spectral map needs 0.58–0.93 of the passes of the best such control, and 0.41–0.89
of those of the best Euclidean SAGA. → *C2, C1.*

**17. Did you cherry-pick the four bars?**
No. Slide 10 shows all eight comparisons: four instances, each at b = 16 (circles) and b = 32 (bars). Every instance and
batch size reported in the paper's minibatch study is included. → *C2.*

**18. What about wall-clock time?**
It was not measured. Passes count gradient evaluations, not the factorization. By flop counts, the polar step costs
relatively less as b grows (ratio ∝ 1/b), but that is a formula, not a timing. → *C4.*

**19. How robust is the tuning?**
Steps were tuned on 5 seeds and confirmed on 10 fresh ones, on grids of ratio 2^(1/4). Differences below about 10 % are
not resolved. The fastest spectral steps sit next to a cliff: on factor-2 grids, one method looked 1.7–2.7 times
slower, and tuned recipe points lose seeds (7/10, 9/10, 9/10) on three instances. → *C2′.*

**20. How large are the problems?**
n = 200 to 1000 samples, matrices 8×40, 10×50 and 20×20. Softmax and least squares, synthetic, with exact minimizers.
The bias-law check uses real data (sklearn digits, n = 1797). → *C0, slide 9 caption, C2.*

## Broader theory

**21. Does the "no free lunch" theorem contradict slide 10?**
No. The theorem concerns worst-case global constants: on ridge logistic or softmax losses, no norm (the spectral one
included) improves the condition number. The speed-ups are trajectory effects, from the curvature met near W*. → *D4, D3,
D2.*

**22. How loose is the SAGA certificate?**
Measured exactly along runs, the observed contraction exponent is 3.2 to 220 times the certified one. For κ ≥ 10⁴,
77–96 % of the gap comes from the two inequalities that use global constants. → *D1, D2.*

**23. What is new compared with the literature?**
Not found in the literature (we searched about 60 papers): the median characterization for polar steps, the SAGA-table
Muon with a linear-rate guarantee, and the explicit skewness-based bias law with b_eff. Known analogues: medians for
sign descent and normalized steps (Chen et al. 2020; Cardot et al. 2013), non-convergence of 1-D Muon under skewed noise
(Do et al. 2026), and momentum-based variance reduction for Muon (MARS-M). We do not claim to beat the state of the art.

**24. Does any of this carry over to deep networks?**
Nothing is claimed there. Everything is on structured convex problems. The open questions are memory (table size),
nonconvexity, and the wall-clock cost of the polar step. → *E1.*

---

### Three numbers to know by heart
- 8–15 % remains without a table; about 10⁻¹⁸ with Newton–Schulz; about 10⁻²⁹ with the exact polar factor.
- 0.41–0.89 times the passes of the best Euclidean SAGA (11–59 % fewer), at b = 16 and 32.
- b_eff = b(1 + β + β²)/(1 − β²): at β = 0.9 the bias falls 14.3× while the variance falls 19×.
