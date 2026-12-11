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

(pending)
