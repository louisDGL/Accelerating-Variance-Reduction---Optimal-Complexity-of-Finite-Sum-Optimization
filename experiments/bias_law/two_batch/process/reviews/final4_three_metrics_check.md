# Third check, excess loss, and final check of the three-metric note (10 December 2026)

This sheet records four independent controls made after commit 7342d65 ("bias in distance to the minimizer") and what
each one changed in the note. None of the reviewing agents had written the note. Earlier controls:
`final_numbers.md`, `final_claims.md`, `final2_*.md`, `final3_revision_check.md`.

## A. Third independent check (on commit 7342d65)

Three reviewers (the new numbers recomputed from the shards without the new functions; a cold read of the changed
claims and of the cuts; the figure and the rendering), then one adversarial verifier per reviewer who tried to refute
each finding. Six agents.

Result: 14 findings, none refuted (11 confirmed, 3 partly: DC1, DC4, DC8). No wrong number. Two are major (DC1, DC2).

| id | sev. | verdict | finding | what was done |
|---|---|---|---|---|
| DN1 | minor | confirmed | box (ii): "near the bias ratios above" holds at b = 8 only; at b = 32 one run is at 0.25 of Muon's distance, the bias at 0.198 | phrase removed; the body gives the value at T/2 and the share of the bias in the loss of one run |
| DN2 | minor | confirmed | Sigma is not the covariance of the inputs: it is the uncentred second-moment matrix X^T X / n, and the first input is the constant 1 | the text gives the formula of Sigma; wording corrected in `tb_merge.py`, `analyze.py` and the provenance strings |
| DN3 | minor | confirmed | "weight 2: 71.1 +- 0.4 %" without batch size nor instance | "the weight 2 keeps 71.1 +- 0.4 % of the distance at b = 8" (verdict box, next to the values of the corrected zero) |
| DC1 | major | partly | the central caveat was stated only in the harshest of three natural metrics (distance); the quantity that is minimized, the excess loss, was never given | section B: the excess loss is computed everywhere; box, finite-sum paragraph, Table 1, momentum and 8 x 40 paragraphs give the three metrics side by side |
| DC2 | major | confirmed | momentum paragraph: it led with the signed fraction (the most favourable metric), quoted the most favourable cell and did not say that the statistic is pooled over the chains; the verifier computed that one run is at 0.46 and 0.84 of Muon's distance | paragraph rewritten: pooled ratios in the three metrics with the noise-floor rule, the values at b = 1, then the one-run ratios and "with momentum 0.9 the variance dominates"; same in the box |
| DC3 | minor | confirmed | same as DN1 ("the bias ratios above" is ambiguous) | same |
| DC4 | minor | partly | an earlier cut had removed the hypotheses from the box | "(three moments, Cramer; zeros o(1/b))" is back in the box |
| DC5 | minor | confirmed | "57.0 % for Muon" without batch size | "for Muon at batch 2b" |
| DC6 | minor | confirmed | same as DN2 | same |
| DC7 | minor | confirmed | an earlier cut had removed the sign convention of a matrix-valued zero | "along 1 1^T" is back |
| DC8 | minor | partly | "of Muon's zero" for the weight 2 is at batch b there, at batch 2b everywhere else | "of Muon's zero at batch b = 8" |
| DC9 | minor | confirmed | "the paper" and "the talk" had no antecedent after the header was cut | the header names the project: Bias-law study of "From SAGA to Muon" (the paper, the talk) |
| DC10 | minor | confirmed | without replacement: fractions, next to percentages for the same ratio elsewhere | percentages (macros `XworPct...`) |
| DF1 | minor | confirmed | panel (c): the corrected zeros in distance (dash-dotted) lie above the weight-2 zeros, drawn in gradient norm, at b = 4 and 8; read at face value the weight 2 looks better | the caption names the metric of the dash-dotted curve and the box gives the weight 2 in the same metric (71.1 +- 0.4 % of the distance at b = 8, against 55.7 +- 0.8 %) |

## B. Excess loss: independent recomputation (before the text was written)

One agent, with its own code and the raw shards.

- Formula. F - F_* = tr((W - W_*) Sigma (W - W_*)^T) / 2, checked against a direct evaluation of F (F_* = 0.2665).
- Numbers. 82 of the 82 macros of the excess loss that existed at that time, and the column "loss, one run" of Table 1,
  were reproduced from the shards: no disagreement.
- Its findings on the first draft of the text, and what was done:

| id | finding | what was done |
|---|---|---|
| C1 (blocking) | momentum 0.9: "0.6 +- 0.2 % of the excess loss" is a statistic pooled over 1024 chains, at 2.4 noise floors, while one run keeps 58 %; "13.2 % of the distance" of the committed note had the same defect of presentation (one run: 0.84) | noise-floor rule applied to every pooled ratio (upper limits "< 1.1 %" for the loss, "< 8.0 %" for the gradient norm; the distance, at 3.3 floors, keeps its value and standard error); the word "pooled"; the one-run ratios next to them |
| C2 | the headline must say "excess loss", that it is a squared scale, and that it measures a bias | first sentence of the box: ranges in the three metrics, "(a squared norm: 6.7 to 27 %)", "removes the first-order bias, not the variance" |
| C3 | the one-run value at b = 32 depends on the horizon (5.3 % at T/2, 3.2 % at T) | box: "after 240000 steps ... on average"; body: the value at T/2 and the share of the bias (35 %) |
| C4 | last iterate: the loss ratio used means, the distance ratio medians | medians for both (56 and 102 %) |
| C5 | the norm behind the square root was not named | "(24 % for the norm \|(W - W_*) Sigma^{1/2}\|_F)" |
| C6 | say how each metric weighs the flattest direction | "which the gradient multiplies by 0.088 and the norm of the loss by 0.30" |
| C7 | "like the zeros" was false at b = 32 for the runs | removed |
| C8 | zeros at b = 1: the root finder reports `success=False` for some replications (residual at most 1e-5) | no change: 37.34 % on the six clean replications against 37.60 +- 0.13 % on all; a verifier rebuilt three replications, the ratio moves by less than 0.003 points |
| C9 | the second digit of 9.4e-12 and 7.0e-7 (Table 1) is not significant | left as printed (two digits in the whole column) |

Points noted for the defense, without change to the text: the excess loss here is the training objective of a finite
sum; the loss of averaged SGD is 16.6 +- 1.0 times lower than that of R2 at b = 8, with half the gradients; instance 4
(the paper's) is the least favourable of the three in loss (5.9 % against 2.6 and 3.7 %); the loss ratio of the zeros
has a plateau between b = 4 and b = 8 (5.6 and 5.9 %).

Lesson kept: a statistic pooled over many chains measures a bias, not what one run achieves. Every pooled ratio of the
note now has the one-run figure next to it, and the noise-floor rule decides whether it is printed as a value or as an
upper limit.

## C. Final check of the three-metric text (on commit 046cc53)

Four reviewers (the numbers of the three-metric text recomputed from the result files; a cold read of the claims and
of the cuts; the rendered pages and the figure; the code of the new statistics), then one adversarial verifier per
reviewer who tried to refute each finding and looked for what the reviewer had missed. Eight agents.

Result: 24 findings, none refuted (18 confirmed, 6 partly: N4, C3, C4, R5, K3, K4). No wrong number: every recomputed
number matched its source. Three findings are major and bear on two points: the scope of the first sentence of the box
(N1, C2) and a hypothesis lost in a cut (C1). Findings on the same point are grouped.

| id | sev. | verdict | finding | what was done |
|---|---|---|---|---|
| N1, C2 | major | confirmed | first sentence of the box: the ranges (4.5 to 24 %, 0.5 to 7.2 %, 50 to 60 %) are exact for the finite sum of the paper's Figure 3 and b <= 64 only, and the sentence named neither; the two other instances of the note fall outside (36 and 35 % of the distance at b = 8); the lower end of the loss was printed 0.5 in the box and 0.45 in the body | the sentence carries its scope: "on the paper's Figure 3 finite sum (2 <= b <= 64)"; sentence (i) continues with "On that 2 x 3 sum"; the range is printed "0.45 to 7.2 %" (`rng_str` keeps two decimals below 1). The reviewer's replacement for the lists of the body was itself wrong (verifier): the lists are unchanged |
| R5 | note | partly | the ends of the ranges and the values at b = 1 are printed in the box only | no change: each has its provenance entry and the curves are in panel (c) |
| C1, R3 | major, minor | confirmed | "(proved for bounded noise at a fixed iterate: O(b^-3/2 log^3 b), prop:field)": the cut of the previous round had removed "zeros within O(1/b)" and added "proved". The proposition bounds the field; the bound on a zero is a corollary for zeros within A/b, and uniqueness of the zero is listed as not proved | "(proved, bounded noise, fixed iterate, zeros within O(1/b): O(b^-3/2 log^3 b), prop:field)" |
| N2, C8, R4 | minor | confirmed | dimension one, b = 8: "0.040 %" for the law (printed without its sign) and "1.38 % with replacement" read as the same quantity. The second belongs to one fixed sample of 2000 draws: on six fresh samples the verifier found -3.6 % to +6.0 %. "Gain lost" holds for n = 200 only | the macro is signed (-0.040 %); the sentence of the limits says "n fixed draws", "(1.38 +- 0.09 % with replacement, same draws; the law: -0.040 %)", and "gain lost" sits inside the parenthesis of n = 200 |
| N3, C3 | minor | confirmed, partly | the box gave one horizon (240000 steps) while the momentum runs have 120000 (effect on the comparison small: without momentum one run keeps 6.9 % of the loss at 120000 steps, 6.4 % at 240000) | "With momentum 0.9 (120000 steps)" in the box; "(120000 steps; Muon with the same beta)" in the caption of Figure 1 |
| N4, K3 | minor, note | partly | with momentum 0.9 the distance ratio 13.2 +- 2.4 % is the only one of the three metrics above the noise floors, narrowly; the loss is tested at nine floors (a squared quantity), which only the provenance said | momentum paragraph: "limits as in Table 1, nine floors for a loss; the beta = 0.9 distance at b = 8 is at 3.3 floors" |
| N5, K2 | note, minor | confirmed | the ratios of medians of the last iterate (56 and 102 %, 0.88 and 1.08) had no uncertainty, and the standard error of the provenance belonged to the ratio of the means; 102 % cannot be told apart from 100 % | bootstrap standard errors of the medians (1000 resamples of the chains, `tb_merge.py`); the body prints 56 +- 3 and 102 +- 6 %, 0.88 +- 0.03 and 1.08 +- 0.03 |
| N6 | note | confirmed | "condition number 10^4" (Table 2): the 10^4 is the parameter L / lambda of the generator; the condition number of the ridge Hessian is 728 | "L/lambda = 10^4" |
| C4 | minor | partly | box: "beyond b = 1 the residual lies along the flattest direction", while the body prints the share at b = 8 only (on the main instance it is 81 to 99.6 % for b >= 2) | "at b = 8 the residual lies along the flattest direction" |
| C5 | minor | confirmed | the scope "this instance" had been cut from the cooldown paragraph; "ten seeds" could be read as ten problems | "Muon's recipe on the talk's benchmark (one instance)" |
| C6, R1, R6 | minor, note | confirmed | panel (c): the open triangle (an upper limit) was explained under panel (a) only; the crosses of the runs were hidden under the diamonds; the momentum curves are relative to Muon with the same momentum; T was never defined | caption: the triangle "also in (c)", "second half of T = 240000 steps", "(120000 steps; Muon with the same beta)"; the crosses are drawn on top (`zorder`). "Figure 3" in the caption of Table 1 is left (the box and the caption of Figure 1 say "the paper's Figure 3") |
| C7, R6 | minor, note | confirmed | "noise floor", which decides whether a value or an upper limit is printed, was not defined | caption of Table 1: "noise floor: its mean at zero bias; under three floors, value plus two s.e. as a limit" |
| R2 | minor | confirmed | "ranges disjoint only at b = 16" is true for R2 only: the ranges of R1 over the ten seeds are disjoint from Muon's at b = 8 and 32, R1 being worse on every seed | "R1 at 1.25, 0.90, 1.57 (disjoint at b = 8, 32): no consistent gain" |
| K1 | minor | confirmed | one upper limit was rounded to the nearest digit ("< 8.0 %" for 8.004 %), and the limit of the gradient-norm ratio used the standard error of the numerator only | upper limits are rounded upwards (`sci_up`, `pct_or_lim`): "< 8.1 %"; the limit uses the standard error of the ratio |
| K4 | note | partly | `cdiag_posthoc.json` recorded neither its horizon nor its step, and with the default horizon the script wrote a file without methods | the file records `T`, `li`, `lr0`; an assert stops the script when no line matches. The raw file `cdiag_lines.jsonl` stays on disk only, like the shards of the main phases (decision of 10:00) |

Added by the verifiers. One point of panel (c) (momentum 0.9, b = 4) stood at 3.0045 noise floors with a floor
estimated on 200 random sign flips, and at 2.92 floors with 4000: the floor is now estimated on 4000 flips
(`FLIPS` in `tb_merge.py`), the point is drawn as an upper limit, and no other printed value changes side (the floors
move by at most 8 %).

What changed in the numbers. No measured value. Ten macros changed because of the rounding of upper limits and of the
4000 flips (one is used by the text: "< 8.1 %"); the range of the loss is printed "0.45 to 7.2"; two macros of
dimension one are signed; the two grids of the caption of Table 2 allow line breaks; 34 macros are new (standard
errors of the medians, numbers of floors). 1303 macros in all, against 1269.

## D. Page budget of this revision

The third metric, the one-run statistics and the restored hypotheses cost more lines than the two pages had free.
They were recovered without changing `\linespread` (0.97) nor the margins, and without removing a caveat:

- mean field, 2 x 3: the six values of 10^3 b^2 times the corrected zero are replaced by the two fitted exponents (the
  six points and the upper limit at b = 32 are in panel (a));
- the signed fraction of the zeros at b = 32 and the gradient-norm ratio of the two other instances at b = 32 are no
  longer printed (the three metrics at b = 8 on these instances are; their curves are in panel (c));
- the closing sentence of the finite-sum paragraph on SAGA+Muon and SGD is removed: the box and Table 1 say it, and the
  caveat on the step of SGD is in the caption of Table 1;
- "Tuned SGD is below both for b <= 16" is removed from the cooldown paragraph (the box says it, Table 2 shows it);
- "(last length ...)" is removed from the caption of Table 1 (the formula of the lengths is in the caption of Figure 1);
- the date is on the title line and the header on one line; the weight 2 in distance moved from the caption to the box;
- words without information.

Trap met while rebuilding: `extra/x_cdiag.py --posthoc` needs `--T 200000` (the horizon of the run). With the default
horizon it found no line and wrote a file without methods; since part C the script stops with a message instead.
`STATUS.md` gives the exact command.

The corrections of part C cost six more lines (68 pt). They were recovered in the same way, without removing a caveat
or a status label:

- caption of Figure 1: the size of W (in the title of panel (b) and in the box), "to the minimizer" (the dash-dotted
  curve is labelled "distance"), the open triangle given as a symbol;
- finite-sum paragraph, wording only: "Discrete, iterate-dependent noise", "still rising", "R2's pooled tail average",
  "Muon's excess loss at batch 2b", "bias: 35 % of R2's loss at T";
- caption of Table 1: "noise floor: its mean at zero bias; under three floors, value plus two s.e. as a limit",
  "last iterate: median distance", the symbol of the excess loss (defined in the box and in the text);
- momentum and cooldown paragraphs: "Muon(2b)" for "Muon at batch 2b" (the notation of the legends and of Table 2),
  "panel c", "ten-seed medians";
- costs and limits: "Beyond the price in the box," removed; "n fixed draws".

A first version of these cuts had also removed "(measured)" from the title of the momentum paragraph, "gradient" from
"At equal gradient cost" and the names of the two cost columns in the caption of Table 1: the three were restored and
paid by the cuts above. The two grids of the caption of Table 2 may now break after a comma, which removed four
stretched lines. Final state: 2 pages, 8.0 pt free on page 2, no overfull nor underfull box.

## E. Check of the corrections (on the working tree, before the commit)

Three reviewers looked at the changes only: the numbers, recomputed from the raw shards with their own scripts; every
changed sentence against the sources and against the 24 findings of part C; the rendering, the code and a full rebuild
in a scratch copy. One adversarial verifier per reviewer then tried to refute each finding and rebuilt the files
himself. Six agents; none had written the note or the corrections. (The session ended before the verifiers had
finished; they were run again in the evening from the reviewers' saved results.)

**Result.** 15 findings, all confirmed, none refuted, no wrong number: three minor, twelve notes. About 150 printed
numbers were recomputed from the raw shards and match. The merges, `analyze.py` and the LaTeX build reproduce the
files of the working tree byte for byte. The 33 edits of this round were checked one by one: none removes a
hypothesis, a scope or a status label. The verifiers added five points: three repeat a finding of another reviewer,
one concerns a file that is not committed, one is new (a squeezed line).

| id | level | finding | what was done |
|---|---|---|---|
| N1, C4 | minor | Cooldown: "ranges disjoint only at b = 16" was true, but next to the new parenthesis for R1 it hid that at b = 8 R2 is worse than Muon(2b) on 98 of the 100 seed pairs (the ranges overlap by 0.07 % through one seed of Muon(2b)). | Text: "ranges disjoint at b = 16 and, but for one seed, at 8". |
| C1 | minor | "slide 9 of the talk" was stale: the deck has 13 slides and the 8 x 40 benchmark is on slide 11. | Text (caption of Table 2) and docstring of `phaseC_cooldown.py`. |
| C2 | minor | Box: the cooldown range 0.63 to 1.16 is over b = 8, 16, 32 but followed "(b = 16)". | Text: "(b = 8, 16, 32)". |
| C3 | note | Caption of panel (c): "(120000 steps; Muon with the same beta)" could be read as the horizon of the runs without momentum (240000 steps). | Text: "(beta > 0: 120000 steps, same beta for Muon)". |
| N3, C5 | note | "3.3 floors" (momentum 0.9, distance, b = 8) counts root-mean-square floors, while the caption of Table 1 defines a floor as a mean; with that definition the count is 3.5, so the printed one is the conservative one. The provenance of the 16 floor counts said "printed as a value above three" also for the rows printed as limits. | Text: "3.3 r.m.s. floors". Provenance rewritten. |
| N2, K3, CM1 | note | The open triangles of panel (c) used the standard error of the numerator, the text that of the ratio (8.004 against 8.015 %). | Code: one function, `kept_ratio`, for the text and the figure; the PNG is byte-identical (shift under one pixel). The figure code now stops if a point drawn as a value is under three floors. |
| K1 | note | Provenance strings that say "the same" have no referent in a file sorted by name. | The 49 strings that said so are self-contained (with those of N3, 65 provenance strings change; no value). |
| K2 | note | `pct_or_lim`: two formats near 10 %, and a silent "<nan" or "<-0.0" on a degenerate input (no current macro is concerned). | Code: one format and an assertion. |
| K4, NM1 | note | `extra/sgd.json` still held noise floors from 200 sign flips (the SGD cell of Table 1 stands at 0.56 floors, far from the threshold of three). | Rebuilt with `python3 extra/x_sgd.py --finalize`: its 58 floors move by at most 8 %, no macro changes, the cell stands at 0.58 floors. |
| KM1 | note | One line of "The bias itself" was squeezed ("(7.67±0.02)·10^-3" printed without spaces); the log does not show it. | Same words in another order: "squared bias (7.67 ± 0.02) · 10^-3 (units of Table 2) for Muon(2b)". |
| C6 | note | In the two SAGA rows of Table 1, "< 10^-11" and "< 10^-22" are a rounding threshold of the code (`ROUNDING`), not the noise-floor rule that the caption states. | Not changed. No neutral wording fits in the two pages (five variants tried by the verifier; the only one that fits needs a cut rejected in part D because it carries information). No conclusion depends on it; to be said orally if asked. |
| K5, NM2 | note | Placeholders left in `STATUS.md` and in this sheet. | Filled. |
| K6 | note | The copy handed to the reviewers could not run the merges: `tb_lib.py` imports `muon/theory_checks/make_paper_figures.py`, and the post hoc of the 8 x 40 run imports `muon/experiments/common.py` and `muon/lab`, which imports `vrlab`. With these added, the verifiers reproduced every file. | Dependency written in `STATUS.md`. |
| NM3 | note | A launcher in `process/` holds an absolute path of the machine. | It is ignored by Git (`process/.gitignore`) and is not committed. |

**After these corrections.** `analyze.py` writes the same 1303 values: the numbers file is byte-identical to the
reviewed one. The extracted text of the PDF differs from the reviewed one on the seven passages of the table (N1, C1
and its compensation "Muon's recipe, one instance", C2, C3, C5, KM1) and nowhere else. 2 pages, 8.0 pt free on page 2,
no overfull nor underfull box; both pages were read after rendering.
