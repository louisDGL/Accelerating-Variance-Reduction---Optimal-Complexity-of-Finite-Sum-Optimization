# Final review A: every number of the note against the result files

You review a two-page note before delivery. Work alone, read-only except for your report. Do not run long computations
(under 2 minutes each, one core, `OPENBLAS_NUM_THREADS=1`). Do not edit any file other than your report. No web.

Repository: /users/eleves-b/2023/louis.darrigol/projetSTATS (branch two-batch-correction; do not use git to change anything).
- Note: `theory/bias_law/notes/two_batch_correction.tex` and its PDF next to it (read the rendered PDF pages too:
  `pdftoppm -r 110 -png` into a temporary directory, then look at the images).
- Macros: `theory/bias_law/notes/two_batch_correction_numbers.tex` (generated). Provenance of each macro:
  `results/bias_law/two_batch/report_numbers.json` (name -> {tex, source}).
- Generator: `experiments/bias_law/two_batch/analyze.py`; merges: `tb_merge.py`; plans and seeds: `tb_slurm.py`.
- Result files: `results/bias_law/two_batch/phaseA_1x1.json, phaseA_1x3.json, phaseA_2x3.json, phaseA_direct.json,
  phaseA_extra.json, phaseB_zeros.json, phaseB_runs.json, phaseC_cooldown.json, phaseD_momentum.json`.

What to check, in this order of priority:
1. For EVERY macro used in the note (`\tb...` in the .tex, including the two table macros and the lists), recompute the
   value from the result JSON with your own short Python (not by calling analyze.py) and compare with the macro. Report
   each mismatch with the macro name, the note's value, your value, and the JSON path.
2. For every sentence and caption, check that the words around a number say what the number is: the quantity (nuclear
   norm or signed fraction, zero of a mean field or runs, ratio to Muon at batch b or at batch 2b), the batch size, the
   instance, the unit (percent or fraction), the number of chains, pairs, replications, seeds, the grid. A right number
   with a wrong label is an error. Check the list macros against the batch sizes written next to them.
3. Numbers typed by hand in the .tex (not macros): list them all and check each (for instance 0.2265, 0.453, 1.414,
   0.464, -9.26, 1080, "three orders of magnitude", "20 web queries", "26", radii 0.01 and 10, grids in captions,
   exponents written in words).
4. Tables: every cell against the JSON; column headers; the caption's description of chains, steps, costs, selection
   rule, grids; the dagger. Figure: axes, legend and caption against what `figure()` in analyze.py plots.
5. Standard errors: is each "±" what the text says (jackknife, s.e. over replications, two s.e. on bars)? Any ratio
   quoted without an error where the denominator or numerator is within three standard errors of zero?
6. Rounding: a value printed as "x ± 0.00", too many or too few digits, signs.

Report: write `experiments/bias_law/two_batch/process/reviews/final_numbers.md`, at most 120 lines: first a table of
MUST FIX items (wrong number, wrong label), then SHOULD FIX, then what you checked and found right (counts: how many
macros recomputed, how many matched). Give for each item the exact sentence of the note and a replacement.
End your final message with the list of MUST FIX items in five lines at most.
