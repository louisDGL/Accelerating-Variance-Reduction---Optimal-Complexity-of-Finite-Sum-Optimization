# Review of the fifth revision of the note (evening extension)

Object: `theory/bias_law/notes/two_batch_correction.{tex,pdf}` at commit `adcc211`, with `analyze.py`, the numbers file,
the figure and the result files behind them.

## Design

2026-12-10, evening: six independent finders, each followed by an adversarial verifier (told to refute, to re-derive
every number from the result files with its own code, and to recheck three items of the finder's "correct" list).
Dimensions: numbers on the zeros; numbers on the runs; numbers on the cooldown benchmark, the logistic run, costs and
limits; claims and scopes; analysis code; rendering and language.

The cooldown/logistic finder stopped on a model usage limit before returning anything. It was run again on
2026-12-11 on the corrected note (`7036c66`), see the last two sections.

## Result of the five completed dimensions

| dimension | findings (major / minor / nit) | confirmed / partly |
|---|---|---|
| numbers, zeros | 1 / 3 / 1 | 4 / 1 |
| numbers, runs | 0 / 2 / 2 | 4 / 0 |
| analysis code | 1 / 6 / 2 | 8 / 1 |
| claims and scopes | 0 / 7 / 4 | 9 / 2 |
| rendering and language | 0 / 14 / 3 | 12 / 5 |

46 findings, none refuted. No printed number was wrong. The two major ones are scopes:

1. The verdict box gave "50 to 60 % of its distance below b = 16", but b = 12 keeps 45.5 ± 0.4 % (and panel (c) draws
   it). The range holds for b ≤ 8 only, which the text now says.
2. The 64 other instances were described at b = 8 only. At b = 64 the paper's instance goes down to 2.9 % of the
   gradient norm while the worst of the 64 keeps 25 %, 19 % (loss) and 56 % (distance): the worst case does not
   decrease with b. The b = 64 medians (an upper limit for the gradient norm) and largest values are now printed.

## Applied (commit `7036c66`)

Text: the two scopes above; "among the four largest" instead of an exact rank that is resolved to second–fourth only;
the loss-and-distance reading of the momentum 0.9 case; the budget of the cooldown floor ("300 passes"); "zeros only"
for the logistic run, and "a gain on each only from b = 32" instead of "no gain at small batches"; the count of logistic
instances and scales; percentages everywhere a kept fraction is given; the memory price against SAGA's; "R2 (Section 1)"
in the box; the status words around the fitted exponent; the meaning of the rounding limits in Table 1.

Code: the momentum series and the extra runs can no longer be dropped silently, assertions behind the sentences that
depend on one run or one count, file names in the provenance strings, open symbols for upper limits in the figure,
upward and downward rounding of printed bounds.

## Not applied, and why

The note is exactly two pages with no free line, so a longer wording had to pay for itself.

- "(medians)" after the last-iterate numbers became "(medians over chains)"; "of Muon(2b)" after "ahead on each" was
  not restored (the paragraph compares with Muon at batch 2b throughout).
- Optional items with no effect on the note: reading two medians from the raw results file instead of the rounded
  strings in one text check.

## Re-run of the cooldown / logistic / limits dimension

2026-12-11, on `7036c66`: one finder, one adversarial verifier. Five findings, four confirmed, one partly (kept as
minor), none refuted, no wrong printed number. The verifier compiled the replacement strings together (two pages).

| id | severity | finding | applied |
|---|---|---|---|
| F1 | major | the cooldown verdict was not tied to its coarse grid, although the errors of R1 and R2 vary far more than Muon's from one grid cell to the next | "(coarse grid)" and "on this grid"; the grid is then refined by the run `coolr` (next section) |
| F2 | major | "for b ≥ 32" on logistic regression went beyond the two batch sizes run | "at b = 32, 64" (macro `XlogitLate`) |
| F3 | partly, minor | "the gain" in the verdict meant all three metrics at once without saying so | "gradient, loss and distance gain together on each only from b = 32", with the tested range b ≤ 64 |
| F4 | minor | the logistic zeros are those a root finder reaches from W_*; uniqueness is not checked | "zeros found from W_*" |
| F5 | nit | "one SAGA seed diverges" at b = 16: three of the twenty seeds of that cell do (two of selection) | "3 of 20 SAGA seeds diverge", from `phaseC_cooldown.json`, with an assertion that no other selected cell has a final error above 1 |

With the five dimensions above: 51 findings, none refuted.

## Finer grid for the cooldown comparison (run `coolr`)

Why: a reviewer of the first pass observed on one instance (11, b = 8) that between two grid values of (q, eta0) the
error of R2 fell by a fifth while that of Muon(2b) did not, so the coarse grid of Table 2 could decide a ratio.

Design (`extra/x_coolr.py`): around the cell each method selects on the coarse grid, one coarse step on each side, four
steps of equal ratio per step (81 cells), same instances, seeds and streams, same selection rule. An independent review
before the launch said "launch"; its requests were written into the script before any result existed: the same
statistics on the nested sub-lattices (1 and 2 steps per interval) from the same runs, a stability rule (same verdict
and medians within 5 % between 2 and 4 steps), edge selections quoted, coarse cells close to the optimum outside the
windows listed, paired change against the coarse ratios, verdict without instance 11.

Result (2026-12-11, 19 core-hours; the coarse cells are replayed within 8e-6): median over the 16 instances of the
squared error of R2 over that of Muon(2b), b = 8, 16, 32: 1.35, 0.63, 1.01 on the coarse grid; 1.07, 0.51, 1.02 on the
finer one (better on 6, 16, 5 instances). R1: 1.45, 0.93, 1.55 then 1.12, 0.78, 1.59 (4, 15, 0). Every ratio is stable
between 2 and 4 steps. At b = 8 the verdict changes: a consistent loss on the coarse grid, neither gain nor loss on the
finer one; the gain at b = 16 holds and grows; b = 32 does not move.

Extension decided after these results (`extra/x_coolrx.py`, rules in the script, committed before the run): at b = 8
every instance selects for R1 and R2 the upper edge in q of its window, at b = 16 five and seven instances the lower
edge, so the windows were widened in q up to q = 1 for the three methods (21 core-hours). Medians at b = 8: R2 1.07 to
1.06, R1 1.12 to 1.10; b = 16 unchanged. No verdict changes and no median moves by more than 5 %: the numbers of `coolr`
stay in the note, with "wider windows in q give the same verdicts (post hoc)".

In the note: the verdict box and the cooldown paragraph quote the finer grid; the cooldown floor of R2 in "Costs" is now
that of the finer grid (4.1 times its squared bias, 5.1 on the coarse one). To make room, the single-instance ratios
(they are in Table 2) and two phrases that repeated the verdict were removed.

On the talk's instance alone (k = 0) the finer grid gives R2 over Muon(2b) 0.97, 0.50, 1.04 at b = 8, 16, 32, against
1.16, 0.63, 0.95 in Table 2 (coarse grid). At b = 8 and 32 these are ties (bootstrap intervals [0.94, 1.02] and
[0.97, 1.15]); the note quotes the medians over the 16 instances and does not print these three ratios.

## Review of this integration (commit `5ca8a93`)

Three reviewers (numbers recomputed from the raw parts with their own code; claims, scopes and rendering; the code),
one adversarial verifier each: 15 findings, none refuted, no wrong number. Every number of the changed sentences was
recomputed from `coolr_parts` and `coolrx_parts`. The findings are about wording, scope and guards.

| dimension | findings | confirmed / partly |
|---|---|---|
| numbers | 1 minor, 2 nit | 0 / 3 |
| claims and scopes | 2 major (rated lower by the verifier), 4 minor, 2 nit | 4 / 4 |
| code | 4 nit | 3 / 1 |

Applied: the coarse-grid medians (1.35, 0.63, 1.01) are printed next to the finer ones; "same coarse grid" in the
caption of Table 2; "around each selected cell" in the verdict; the draws named ("16 data draws, Table 2's first");
"later grids" and "(b ≤ 16, post hoc)" for the wider windows; the numerator of the cooldown floor (5.1·10^-3, macro);
"SGD has no bias here" restored in place of the premise cut for room; "2 planted W, 2 scales"; assertions on the
completeness and arithmetic of `coolrx.json`, on its stored medians, on the b = 32 edges of the three methods and on the
printed coarse medians (each checked by falsifying a copy of the files: the analysis stops); an erratum in the docstring
of `x_coolrx.py` (the edges are at q = 0.99 to 0.998 at b = 8 and q = 0.99 at b = 16, and the lr0-edge cells of Muon(2b)
beat the best interior cell by at most 0.55 %). Not applied: printing the three ratios of the talk's instance on the finer
grid (no room; recorded above).
