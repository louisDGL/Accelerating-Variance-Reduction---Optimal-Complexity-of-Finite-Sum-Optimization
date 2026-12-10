# Review of the derivation behind the two-batch correction (read-only except `process/reviews/math_review.md`)

Repository root: /users/eleves-b/2023/louis.darrigol/projetSTATS. Read `experiments/bias_law/two_batch/process/BRIEF.md`
(section "The idea") and Section 1 of the draft note `theory/bias_law/notes/two_batch_correction.tex`.
The claim: for Phi_b(G) = E polar(G + xi_b), xi_b the mean of b i.i.d. noise matrices, the field
alpha Phi_2b - Phi_b has its zero at o(1/b) (indeed O(b^-2)) from the true stationary point if and only if
alpha = sqrt(2), while Muon's own field Phi_b has its zero at g_*/b; with alpha = 2 the zero is at
(sqrt(2) - 1)/(2 sqrt(2) - 1) g_*/b.

Sources to read in the repository: `theory/bias_law/proofs/p_fourier.tex` (Lemma `lem:locate` and the lemmas around
it), `theory/bias_law/shared/statements.tex` (the statements of the first-order law, its assumptions, the momentum
and the state-dependent versions), `theory/bias_law/master.tex` (dependency map, status of each theorem),
`theory/bias_law/verification.tex` (known gaps). The exact 1 x 1 computation is in
`experiments/bias_law/two_batch/phaseA_mean_field.py` (`f_exact`, `zeros_1x1`) with output in
`results/bias_law/two_batch/phaseA_1x1.json`.

Decide, with the precise statement and location of what you rely on:
1. Is "Phi_b(G) = sqrt(b) J (G - g_*/b) + O(b^(-3/2)) for |G| = O(1/b)" a correct consequence of the repository's
   lemmas, and for which object (the Edgeworth comparison density, or the true law, under which assumption)? What
   remainder is actually proved for the true law? Redo the change of variables x = sqrt(b) G, eps = b^(-1/2).
2. The algebra of alpha Phi_2b - Phi_b: constant term, slope, the "if and only if alpha = sqrt(2)", the ratio 0.2265.
3. What can rigorously be said about the zero of the corrected field: existence and local uniqueness near 0 (what is
   needed on J), order o(1/b) or O(b^-2), and what cannot (global uniqueness, convergence of the stochastic
   iteration: the field sqrt(2) grad Psi_2b - grad Psi_b is the gradient of a difference of convex functions).
4. R1 and R2 have the same mean field: correct? Does nesting (the b-batch being a half of the 2b-batch) matter for
   the mean field, or only for the variance?
5. Does the weight sqrt(2) survive (a) momentum with two buffers (the repository's effective batch b_eff: check its
   formula and whether both the slope and the offset scale as the argument needs), (b) noise that depends on the
   iterate (finite sums; the repository's state-dependent version), (c) batches drawn without replacement from a
   finite sum (the repository's finite-population factor)? For each: yes at leading order / no / not covered, why.
6. Check the 1 x 1 exact formula E sign(g + xi_b) = 1 - 2 P(Gamma(b,1) < b(1 - g)) and that the numbers of the JSON
   support "zero of the corrected field = 9.3e-4 / b^2 in absolute value, exponent -2".

Write `experiments/bias_law/two_batch/process/reviews/math_review.md`: for each point a verdict (correct / wrong /
needs a qualifier), the reason in a few lines, and at the end a replacement for the "Status" paragraph of Section 1
of the note, at most 110 words, that says exactly what is proved, what is derived formally and what is only observed.
Your final message: the verdicts in one line each and the replacement paragraph.
