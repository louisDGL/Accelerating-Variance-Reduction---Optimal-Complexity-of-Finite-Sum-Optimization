# Brief for the writer agents of the 5-page NeurIPS version

Project root: /Users/belineyuan/Documents/Berkeley/Cours/STAT 241/Accelerating-Variance-Reduction---Optimal-Complexity-of-Finite-Sum-Optimization
Working folder: paper/neurips/. Main file main.tex inputs sections/*.tex. Read main.tex once for the preamble (macros,
theorem environments) and outline.md for the plan of the section you write. The outline's conventions (P:a-b = lines of
paper/paper_saga_to_muon.tex, T: = slides/project_talk.tex, etc.) apply.

## Decisions already taken by the authors (do not reopen)
- Storyline: SAGA and its certified bound -> Muon's bias -> the fix (a SAGA table in Muon's fixed-length polar step) -> experiments.
- Anonymized submission (default option of the template). Never name the authors, the university or the course.
- Proofs: 3-5 line sketches in the body; full proofs in the appendix (written by another agent).
- The no-free-lunch theorem gets one sentence in Section 2; statement and proof are in the appendix as Theorem~\ref{thm:nfl}.
- Bias law in Section 3: the authors chose the companion study's law $\nabla F(W_\infty)=g_\ast/b_{\mathrm{eff}}+o(1/b)$,
  $b_{\mathrm{eff}}=b(1+\beta+\beta^2)/(1-\beta^2)$, cited as \citet{companionI} (an anonymous companion submission).
  Proposition prop:offset of the long paper is mentioned in one clause as the i.i.d.-entries special case (formal).
- Naming: say "Muon's fixed-length step on a geometric cooldown" or "the recipe", never "Muon's own schedule".
- Say "SAGA and B-SAGA at the same batch size", not "the best Euclidean method". The gain is in data passes, not compute.
- Keep "We propose no method that beats the state of the art" (P:107) in the introduction.

## Labels (use exactly these; other sections reference them)
- Equations: eq:saga (SAGA update), eq:saga-cert (certified bound), eq:polar (polar step), eq:recipe (fixed length on a cooldown), eq:biaslaw (the bias law).
- Statements: thm:smd, prop:comp, prop:offset, prop:schedule, thm:nfl (appendix), thm:beff (bias law, Section 3).
- Figures: fig:classical (Fig. 1, SAGA vs its bound, file figR1_classical), fig:bias (Fig. 2, three panels: (a) bias law on
  real data, (b) minibatch polar steps vs the SAGA estimator on one finite sum, (c) b x offset with and without the table;
  file figN_bias_fix), fig:recipe (Fig. 3, file figP4_recipe, panels (a) floors, (b) batch size, (c) sampling order),
  fig:mnist (Fig. 4, file figP5_mnist). Appendix: fig:time (MNIST vs wall-clock, figN_mnist_time), fig:pipeline (figE4_recipe_pipeline).
- Table: tab:mnist (Section 5).
- Sections: sec:intro, sec:saga, sec:bias, sec:fix, sec:exp, sec:concl; appendix sections app:saga, app:nfl, app:smd, app:comp, app:offset, app:schedule, app:exp.
- Findings: write them as \finding{C1}, \finding{M5}, etc., keeping the labels of the long paper.

## Rules
1. Every number, every quoted range and every claim comes from the sources pointed to by the outline. Do not compute,
   round differently, or extrapolate. If the outline has no source for something you want to say, do not say it.
2. At the end of every LaTeX line that contains a number taken from a source, add a comment `% SRC: <pointer>` with the
   outline's pointer (e.g. `% SRC: P:385-386` or `% SRC: MN[summaries.SAGA.targets.0.001]`). Verifiers will check each one.
3. Status of claims: proved [p], measured [m], experiment [e], formal [f]. Never present an [e] or [f] result as proved.
   Use the words "proved", "measured", "observed", "formal" accordingly.
4. LaTeX blocks that the outline gives as "verbatim" are copied verbatim (statements of theorems and propositions, the
   notation). Shorten only where the outline explicitly allows it.
5. Citations: natbib, \citep{key} and \citet{key}; only keys listed in outline.md (section "Bibliography keys") plus
   companionI. No new bib entries.
6. Style: NeurIPS; plain, precise English; short sentences; no marketing words; headings in sentence case; no
   \vspace hacks; no new macros; no \section* except where the template requires.
7. Stay within the word budget of the outline for your section (count the words of your file at the end and write the
   count in a LaTeX comment on the first line: `% words: 430`). Floats are placed with [t] and their captions are
   self-contained (what the figure shows, data, what to take away), as the template asks.
8. Write only your own file(s). Do not touch main.tex, outline.md, other sections, scripts, figures or git.
9. Finish with a short report: word count, the pointers you could not verify or that disagree between sources, and
   anything you left as a TODO (TODOs are written as `% TODO(author): ...` comments, never as visible text).
