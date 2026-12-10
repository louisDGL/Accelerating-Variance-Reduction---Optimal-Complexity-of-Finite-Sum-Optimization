# Final review 2, lens "claims and their statuses" (2026-12-10, read-only)

Note read at 10:04, re-checked at 10:10: md5 `2a6b2c10...` (.tex), `6f457225...` (numbers), `a5faeded...` (report_numbers.json), unchanged.
No blocker. 7 major, 2 minor, 4 lesser dropped. Quotes are from the .tex; "+n" = words added by the replacement.

## Major
1. **Box (i): "bias ... cancels: proved".** Quote: "the first-order bias of Muon (it stops where $\nabla F=g_\ast/b$) cancels: proved for i.i.d.\ noise".
   Proved: a statement on the zeros of the mean field, not on where the iteration stops (Status: "Not proved: ... convergence of the iteration";
   box (iii): "no convergence proof"). In the master's own tags it is P*, not P: `master.tex:45,83`, `verification.tex:13-16` ("quoted from
   secondary sources and from memory ... not re-read"), `radial_offset_check.md:7-9` ("PROVED UNDER AN EXTRA ASSUMPTION"). Status says it, the box
   does not. Replace by: "the first-order term $g_\ast/b$ of the zero of Muon's mean field cancels: proved, given a quoted Edgeworth theorem, for
   i.i.d.\ noise" (+7). Cut in the box: "what is left is $o(1/b)$" -> "zeros $o(1/b)$"; "Muon's with the same $2b$ gradients" -> "Muon's at
   batch $2b$"; "(signed component)" -> "(signed)".
2. **Status, "Formal (five moments ...)" with "+O(b^{-3})".** Quote: "the corrected zero is $J^{-1}T_3(0)/(2b^2)+O(b^{-3})$". The $b^{-3}$ term is
   $(3/4)J^{-1}T_5(0)/b^3$ (`math_review.md:90`) and $T_5$ contains the seventh cumulant; with five moments the review gives
   "$J^{-1}T_3(0)/(2b^2)+o(b^{-2})$" (`math_review.md:116-119`). Replace "$+O(b^{-3})$" by "$+o(b^{-2})$" (+0).
3. **Limits, without replacement: the number quoted has the sign opposite to the formula quoted.** Quote: "$\tbXworRatioLarge$ for $n=2000$"
   (+0.00728 +- 0.00087). The first-order zero behind the stated weight, $-\tfrac32g_\ast/n$, gives $-3b/(n(1-4b/n))=-0.0122$ at $b=8$, $n=2000$
   (my arithmetic; -0.143 for $n=200$, measured -0.156). `extra/wor.md` Reading 3: "REFUTED as stated for b <= 8 ... opposite sign on n = 2000":
   the with-replacement residual of that finite population is +0.01383 (`wor.json` cases.wr_n2000_b8, macro `XworRatioLargeWr`); at $b=32$ the
   ratio is -0.050. Replace by: "for $n=2000$ $\tbXworRatioLarge$, against $\tbXworRatioLargeWr$ with replacement" (+5; macro defined,
   `two_batch_correction_numbers.tex:1069`). Cut "non-quadratic objectives." (covered by "the bias beyond these least-squares instances").
4. **Box (i) and Limits: "dimension one" for one law.** Quotes: "confirmed exactly in dimension one"; "the order $b^{-2}$ beyond dimension one".
   The exact computation is for $\mathrm{Exp}(1)-1$ only (`phaseA_1x1.json`; recomputed with mpmath: $10^4b^2\times$zero = -5.31, -8.77, -9.25 at
   $b=8,64,4096$). In dimension one the order is not general: lattice noise breaks even the first order (`statements.tex:94-112`), no $b^{-2}$
   without Cramer (`math_review.md:121-123`), and the note's own with-replacement control on a population of 2000 exponential values keeps
   1.38 % at $b=8$ (`XworRatioLargeWr`) against 0.040 % for the law (`AoneKeptEight`). Replace by: "exact for $\mathrm{Exp}(1)-1$ noise in
   dimension one" (+2) and "the order $b^{-2}$ beyond one law in dimension one" (+3).
5. **Finite sum, `prop:field`: a hypothesis dropped, and not a statement of the master.** Quote: "for bounded noise at a fixed iterate the proved
   bound is $O(b^{-3/2}\log^3b)$ (master document, \texttt{prop:field})". `p_codim.tex:30-35` bounds the field against the comparison field on
   $|x|\le1$; the bound on the corrected zero is a corollary written in `math_review.md:54-58` with `lem:locate` (`p_fourier.tex:41-49`,
   $|x|\le A\varepsilon$), for zeros with $|G|\le A/b$ only (`math_review.md:231`: "zeros within $O(1/b)$"). The global radial argument needs
   `lem:edge`, i.e. Cramer (`p_cf.tex:24`), which discrete noise violates: zeros farther out are not excluded. Replace by: "for bounded noise at
   a fixed iterate, zeros within $O(1/b)$ are proved $O(b^{-3/2}\log^3b)$ (from \texttt{prop:field})" (+1).
6. **Box (iii) "noisier steps" and Costs "more noise" against the number shown for R2.** Quote: "and more noise: ... $\E\|R\|_F^2=\tbEnoiseRoneEight$
   (R1) and $\tbEnoiseRtwoEight$ (R2) against $\tbEnoiseMbEight$ for Muon": 1.665 < 2.000. `phaseA_extra.json` step_noise, $b=8$: R2 second_moment
   1.6655, cov_over_muon_b 0.836; only avg_variance_over_muon_2b = 1.668 exceeds 1, because the slope is $\sqrt bJ$ instead of $\sqrt{2b}J$.
   Replace "and more noise:" by "and more noise relative to the slope:" (+4) and, in the box, "noisier steps" by "more noise per unit of slope"
   (+3). Cut: "(formal, sandwich formula)" -> "(formal)"; box "and one more gradient in memory per step" -> "one more gradient in memory".
7. **Prior art: "found nothing" wider than its support.** Quote: "and no combination of two batch sizes (search not exhaustive ...)". Supported
   object (`prior_art.md:5`, `prior_art_check.md:7,39`): a combination of the sign, normalized or polar MAP evaluated at batch sizes $b$ and $2b$.
   As worded it also denies normalized steps that mix a large and a small batch (variance-reduced normalized methods of the SPIDER type: my
   recollection, not checked on a page, searched by neither file). Replace by: "and no combination of the map at two batch sizes" (+3).

## Minor
8. Quote: "the two-section jackknife of Gordy and Juneja (Management Science 2010; indicators)". The formula was read in the 2008 working paper
   only, the journal version "COULD NOT VERIFY", and "two sections" is the checker's substitution $I=2$ (`prior_art_check.md:19-21`). Replace by:
   "the jackknife of Gordy and Juneja with two sections (Management Science 2010, read in the 2008 working paper; indicators)" (+6).
9. Quote: "With $\alpha=2$ the zero is $0.2265\,g_\ast/b$". First order only (`math_review.md:65`); measured $0.22759\pm0.00056$ at $b=8$
   (`AtwoNaiveEight`). Replace by: "With $\alpha=2$ the first-order zero is $0.2265\,g_\ast/b$" (+1).

## Checked and found right
- Status "Proved": the list is Assumption N (`statements.tex:42-45`); polar meets the three norms of `lem:edge` (`p_cf.tex:3,24`); $\rho_b=o(b^{-1/2})$ = `p_cf.tex:44`; zeros $o(1/b)$ and existence with a density = `radial_offset_check.md:5-35`; "from memory" = `verification.tex:13-14`.
- Section 1: algebra, "if and only if" with $g_\ast\ne0$, slope, jackknife, 0.2265, 0.453, $-1/(1080b^2)$ (`math_review.md:60-114`, my recomputation).
- Finite sum presented as outside the hypotheses in box and text; iterate dependence "not covered" (`verification.tex:99-101`).
- Box against body: 11.1, 6.4, 61.6 %; "runs approach it" (runs/zero 0.87 to 1.00, $b=1..32$); 3.6 % marked signed; 0.56, 0.25; 6.102; 0.63 to 1.16; SGD ahead for $b\le16$ only. No contradiction other than finding 6.
- Limits against `extra/heavy.md` (Reading 2-3), `extra/ns.md` (ii-iii), `extra/eta.md` (3): right.
- Prior art against `prior_art_check.md`: He and Kasiviswanathan (l. 12-16), Blanchet and Glynn (l. 26), Kim and Fan (l. 45), Wang et al. (l. 46), Schucany et al. "abstract only" (`prior_art.md:67`), "search not exhaustive" (l. 49): right.

Dropped (lesser): "SAGA+Muon reach the minimizer" holds for the scaled length only; "ahead of it" has an unclear antecedent; "the cancellation carries over" (Newton--Schulz) is one noise law with an unresolved zero; "from memory" omits "and from secondary sources".
