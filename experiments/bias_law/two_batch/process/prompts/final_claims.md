# Final review B: status of every claim of the note

You are a demanding examiner (thesis-defense standard) reviewing a two-page note before delivery. Work alone, read-only
except for your report. No long computation (a check of under 2 minutes on one core is fine). No web. Do not edit any
file other than your report.

Repository: /users/eleves-b/2023/louis.darrigol/projetSTATS.
- Note: `theory/bias_law/notes/two_batch_correction.tex` and its PDF (render the pages with `pdftoppm -r 110 -png` into
  a temporary directory and look at them: layout, figure legibility, two pages at most).
- Earlier reviews, whose findings the note must respect (all in `experiments/bias_law/two_batch/process/reviews/`):
  `math_review.md` (status of the derivation; replacement texts A, B, C1-C7), `radial_offset_check.md` (two claims
  re-checked), `prior_art.md` and `prior_art_check.md` (what exists, corrected sentence, DP-Muon), `jury.md`
  (fairness, unsupported sentences, missing controls, failure modes), `code_review.md`.
- Numbers and their provenance: `results/bias_law/two_batch/report_numbers.json`; decisions:
  `experiments/bias_law/two_batch/process/DECISIONS.md`.
- The user's request, for scope: a one- or two-page LaTeX report on the feasibility of the step
  sqrt(2) polar(G_2b) - polar(G_b) (two nested batches), comparing its results (precision, bias) with SAGA+Muon, Muon
  alone and SAGA alone.

What to do:
1. List every claim of the note (verdict box, Section 1, each results paragraph, captions, Section 3). For each: what
   status the note gives it (proved / formal / exact computation / Monte Carlo / measured on one instance / not
   established) and whether that status is right according to the reviews above and to the numbers. Flag every claim
   stated more strongly than its support, every hypothesis missing next to a "proved", every "not found" that is too
   strong or too weak, every comparison that is not at equal cost without saying so.
2. Check each item of `math_review.md` (table of verdicts and C1-C7), of `radial_offset_check.md`, of
   `prior_art_check.md` and of sections 2, 4 and 7 of `jury.md` against the final text: fixed, partly fixed, or still
   wrong. Quote the sentence.
3. Does the verdict box follow from the results below it? Would a reader who reads only the box be misled (jury.md
   section 7)? Is anything important for the feasibility question missing from the two pages, or present but not
   needed (the note cannot grow: propose a cut for every addition)?
4. Internal consistency: the same quantity called by two names, a symbol used before it is defined (R, J, g_*, T_3,
   A_3, rho_b, "tail average", "signed fraction", "scaled length"), a table column not explained, English that a reader
   outside the project cannot follow.

Report: write `experiments/bias_law/two_batch/process/reviews/final_claims.md`, at most 120 lines: MUST FIX (a claim
that is wrong or overstated: quote it, say why, give the replacement sentence), SHOULD FIX, then the list of claims
you found correctly stated. End your final message with the MUST FIX items in five lines at most.
