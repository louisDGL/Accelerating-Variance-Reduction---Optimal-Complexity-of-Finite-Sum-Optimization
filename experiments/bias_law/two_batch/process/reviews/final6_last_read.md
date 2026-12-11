# Last read of the delivered note and check of the quoted Edgeworth theorem (11 December 2026)

Object: `theory/bias_law/notes/two_batch_correction.{tex,pdf}` at commit `314b2e9`. Three agents, none of which wrote the
note.

## Cold read of the two pages
No substantive finding. Compared with the result files: the ranges of the corrected zero (`bigb`), the 64 other
instances (`inst`), the runs on other instances (`runsx`), the cooldown medians and counts on both grids and the wider
windows (`coolr`, `coolrx`), the bias on the talk's instance (`cdiag`), the cells of Table 2 (`coolx`; the SGD row through
its macros), the logistic claim, the momentum values. By hand: the weight sqrt(2), the values 0.2265 and 0.453, the
formula of the corrected zero, the weight without replacement, the variance formula, the ratios of Table 1. Not checked
by it: prior-art citations, the theorem below, the proofs.

## Text changed by commit `314b2e9`
One finding (low): in "SGD has no bias here: this is for polar steps only", "this" had no clear antecedent. Applied: "SGD
has no bias here and needs no correction." The numbers of every changed sentence match the raw result files; `analyze.py`
run on a copy regenerates the committed numbers file, and it stops on each falsification of the data that was tried.

## Theorem 20.1 of Bhattacharya and Rao
The note and `theory/bias_law/proofs/p_cf.tex` (Lemma `lem:edge`) rest on it; it had been quoted from memory. The book
was not read (no access obtained). Statements read on rendered pages, as restated by others:
- S. He and H. Lam, arXiv:2111.06859, Appendix F, p. 46, attributed to Theorem 20.1 on p. 29: i.i.d. vectors in R^k,
  Cramér's condition, mean zero, finite s-th moment, V the covariance; for every Borel f with M_{s'}(f) finite,
  0 <= s' <= s,
  |int f d(Q_n - sum_{r=0}^{s-2} n^{-r/2} P_r(-Phi_{0,V}))| < M_{s'}(f) delta_1(n) + c(s,k) osc_bar_f(2 e^{-gamma n}; Phi_{0,V}),
  delta_1(n) = o(n^{-(s-2)/2}); gamma and delta_1 do not depend on f. For s' = 0, M_0(f) = sup |f(x) - f(y)|.
- Y. Wei, J. Hu and Z. Bai, arXiv:2511.01603, Theorem 1, pp. 8-9: the same form (a generalization under a conditional
  Cramér condition), with s >= 3.
- Theorem 20.8 (strongly non-lattice laws) is restated in dimension 2 in arXiv:1506.03355, p. 6; the proofs do not use it.

Use in `lem:edge` (s = 3, bounded f): covered by the restated statement. M_0(f) <= 2 sup |f|; the radius is 2 e^{-cb} in
both; delta_1 and gamma do not depend on f, so the theorem applies to every translate f(. + h), which gives the uniformity
in h.

Differences: (a) arXiv:2111.06859 prints "s > 3" (the second source has s >= 3, the case used); (b) neither restatement
takes a supremum over translates, while `lem:edge` writes sup_y in its oscillation term: its right-hand side is larger,
so its inequality follows, but it is not a literal quotation; (c) c(s,k) depends on s and the dimension only.

Left to the owners of the theory documents (not edited by this study): the item on this theorem in
`theory/bias_law/verification.tex` still asks for a reading of the book; `lem:edge` could drop sup_y.

Note updated: the status of Section 1 now says "read only as restated in arXiv:2111.06859".
