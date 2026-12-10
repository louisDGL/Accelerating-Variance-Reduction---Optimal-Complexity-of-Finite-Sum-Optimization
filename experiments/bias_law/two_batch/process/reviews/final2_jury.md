# Final review 2, jury lens: the two-page note read cold (2026-12-10)

Read: rendered PDF (110 and 300 dpi), `two_batch_correction.tex`, macros, `report_numbers.json`, `phaseC_cooldown.json`,
`extra/wor.json`, `extra/*.md`, `math_review.md` §6, `radial_offset_check.md`, `final_claims.md`, `verification.tex`.
md5 at 10:03:58 and again at 10:09:56: .tex 2a6b2c10..., numbers 6f45722..., report_numbers a5faede... (unchanged; PDF of 10:03).
No blocker found. 10 findings (4 major, 6 minor); 5 lesser ones dropped (listed at the end).

## Findings, most serious first
F1 [major] Costs, "and more noise: ... $\E\|R\|_F^2=1.665$ (R2) against 2.000 for Muon". R2's number is *smaller* than Muon's;
the extra noise exists only per unit of slope (R2 has the slope $\sqrt b J$ of Muon at batch $b$, Muon at batch $2b$ has
$\sqrt{2b}J$: $1.665/(2/2)=1.67$ = `tbEvarRtwoEight`, `phaseA_extra.json`, "2 cov / cov(Muon 2b)"). A jury reads a contradiction.
Replace "and more noise:" by "and more noise per unit of slope:" and "against $2.000$ for Muon, and an asymptotic" by "against
$2.000$ for Muon, whose slope at batch $2b$ is $\sqrt2$ times larger, so an asymptotic" (+12 words; cut "(two with momentum)").
F2 [major] Box (ii) "It does not reduce the variance." and (iii) "2b gradients, ..., noisier steps". The data say it *raises* the
asymptotic variance of the average (1.67 R2, 2.67 R1, `tbEvar*Eight`), and R2's steps are not noisier in size (F1); the box never
says that R2 contracts like Muon at batch $b$ (Section 1, "the slope is then $\sqrt b J$"). Replace (ii)'s first sentence by "It
raises the variance (formally 1.67 times Muon's at batch $2b$ for R2, 2.67 for R1)." and in (iii) "Price: $2b$ gradients for the
slope of Muon at batch $b$, two or three polar factors and one more gradient in memory per step, no convergence proof, sampling
with replacement." To make room: "by $\tbXcdiagGainRtwo$ ($b=16$, chains started at the minimizer)" -> "by 6.1 ($b=16$)".
F3 [major] Limits, sampling without replacement: only $b=8$ is quoted (-0.1561 at $n=200$). At $n=200$, $b=32$ (the $n$ and $b$ of
Table 2) the $\sqrt2$ zero is $-1.270\pm0.012$ of Muon's at batch $2b$ (`extra/wor.json`, `cases.wor_n200_b32.ratio_sqrt2_muon2b`;
sheet `wor.md` Reading 4: "the gain disappears when 2b/n reaches 0.3"): worse than no correction. Already raised in
`final_claims.md` second pass (2), not applied. Replace "for $n=200$," by "for $n=200$ and $-1.27$ at $b=32$, where the gain is
lost," (+9 words; cut "(sheets: \texttt{process/reviews/extra/})" to "(\texttt{extra/} sheets)").
F4 [major] Box (i) "proved for i.i.d. noise independent of the iterate (three moments, ...)". The proof rests on Bhattacharya-Rao
Thm 20.1 "quoted ... from memory ... not re-read" (`verification.tex:13-16`, `radial_offset_check.md` A verdict); the box, the only
part many readers see, drops this qualifier which Status keeps. Replace "proved for" by "proved, given the Edgeworth theorem as
quoted, for" (+5 words).
F5 [minor] Table 2, SAGA $b=16$, "$8.4\cdot10^{-7}$": one of the ten report seeds diverges (max 234.5, `phaseC_cooldown.json`,
`summary[saga_euclid,16].best.max`; noted in `extra/sgd.md` Caveats). A median of 10 hides it. Add to the caption after
"edge of the grid.": " At $b=16$ one SAGA seed diverges." (+7 words; the table row is untouched).
F6 [minor] Table 2 and "no consistent gain": medians without spread although min/max exist. Ranges (`best.min/max`): $b=8$ R2
[4.10, 4.73]e-2 vs Muon(2b) [3.45, 4.10]e-2 (R2 worse); $b=16$ [5.7, 7.5]e-3 vs [9.3, 11.7]e-3 (R2 better); $b=32$ overlap.
Replace "(b=8,16,32; medians of ten seeds)" by "(b=8,16,32; medians of ten seeds; ranges disjoint at b=8 and 16)" (+6 words).
F7 [minor] Panel (c): the $\beta=0.9$ upper limit at $b=8$ (<7.8 %: `tbDNineRtwoEight` <1.0e-4 over `tbDNineMtwobEight` 1.29e-3)
is a small teal triangle hidden under the × and diamond at $2^3$; and filled triangles also mean "weight 2, zeros", so the caption's
"(triangle: upper limit)" is ambiguous. Caption: "(open downward triangle at b=8, partly hidden: upper limit)"; better, offset it.
F8 [minor] Panel (a): the grey dashed curve runs through its own label "1×1, exact" (struck through at 110 and 300 dpi). Move
the label above the curve (no text change).
F9 [minor] Table 1 rows "SAGA+Muon, length $\gamma\|\hat G\|_\ast$": $\gamma$ and $\hat G$ appear nowhere else in the note.
Replace by "SAGA+Muon, paper's scaled length" or add to the caption "($\hat G$: SAGA estimate)" (+4 words).
F10 [minor] "relative squared bias ... chains started at $W_\ast$": relative to what is not said; it is $/\|W_\ast\|_F^2$
(`cdiag.md` Results header), i.e. Table 2's $\|W_0-W_\ast\|_F^2$ with $W_0=0$ (`phaseC_cooldown.py:74`). Replace "relative squared
bias" by "squared bias (units of Table 2)" (+2 words).

## Questions (1)-(5) of the brief
(1) Fairness: equal gradients in Table 2 ("passes"), equal steps in Table 1 ("grad." column); selection and report seeds disjoint
(10 + 10, `phaseC_cooldown.json` `select_seeds`/`eval_seeds`); untuned lengths and one instance stated ("the paper's untuned
lengths", "on that instance"). Fine, except F6. SGD in Table 1 uses half the gradients (in its disfavour): fine.
(2) Most misleading for a box-only reader: (ii) "does not reduce the variance" (F2) and "proved" (F4). Box already states: no
consistent gain on the cooldown, SGD ahead for $b\le16$, with-replacement only, no convergence proof. Missing: variance increase,
slope of Muon($b$) (F2); heavy tails (only implied by "three moments"; acceptable).
(3) Consistency: all box numbers match text, tables and macros (rechecked 11.1, 6.4, 61.6, 3.6, 0.56, 0.25, 6.102, 0.63, 1.16,
6.58, 0.87, 0.92, 1.67, 2.67, -0.1561, 0.32533). Only F1 is a textual contradiction.
(4) Rendering: no clipping; F7, F8; Table 1 "signed, %" is of the runs, Table 2 dagger explained.
(5) Five hardest jury questions:
 a. "What does a practitioner gain under Muon's own schedule?" Answered: "no consistent gain" (box ii; Table 2 paragraph).
 b. "Why not averaged SGD?" Answered: "On a quadratic SGD has neither bias nor table: the correction matters only where the polar
    step itself is wanted."
 c. "Is the theorem fully proved?" Answered in Status ("quoted ... from memory"), not in the box: F4.
 d. "Real training draws batches without replacement." Partly: F3 (the reversal at $2b/n\approx0.3$ is missing).
 e. "When does the bias reduction beat the extra variance, and why not just a larger batch?" Not answered: "needs a horizon where
    the bias dominates" gives no number. `math_review.md:185-190`: formally beyond 49b steps for R2 (2×3), and "the correction buys a
    small bias at a small batch, not a better rate". Add after "dominates this extra noise": "(formally after about $49b$ steps
    for R2 in $2\times3$)" (+9 words); cut "(measured at constant lengths, linear in the length: ...)" to "(measured at constant
    lengths: $\tbXetaOffsetFracRtwo$ of the zero)".

Dropped (lesser): "the mean field is the half-sample jackknife of $b^{-1/2}\Phi_b$" (it is $\sqrt b$ times it); "the weight 2
leaves 0.22759 of Muon's zero" (Muon at batch $b$, while every other ratio is to batch $2b$); $b^{-1.42}$ without its ±0.07;
"the talk"/"the paper's Figure 3" unexplained to an outsider; Table 1 header "signed, %" does not say "runs, % of Muon($2b$)".
