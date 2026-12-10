# Final review 2: verdicts of the adversarial verifiers, and what was done (2026-12-10)

Four independent audits of the delivered note (commit d41eb86): `final2_claims.md` (C1-C9), `final2_jury.md` (F1-F10),
`final2_numbers_headline.md` (H1-H6), `final2_numbers_body.md` (NB1-NB7). Each finding was then handed to a second agent
whose task was to refute it and to test the proposed replacement (true? does the note still compile to two pages?).

**Outcome.** 32 findings, none refuted: 27 confirmed, 5 partly right (F6, H3, H5, NB4, NB6). No wrong number: every macro
and every cell of Tables 1 and 2 was reproduced from the result files by the auditors' own code. All findings are about
wording, scope or missing qualifiers. The binding constraint was space (page 2 had about 1 pt of slack).

| Id | Verdict | Finding (short) | Done in the note |
|---|---|---|---|
| C1, F4 | confirmed | box (i): "bias cancels: proved" is a statement on the zeros of the mean field and rests on a theorem quoted from memory | "cancels in the mean field: proved (quoted Edgeworth theorem) for ..."; "zeros $o(1/b)$" |
| C2 | confirmed | "+O(b^-3)" needs seven moments | "+o(b^-2)" |
| C3, F3 | confirmed | without replacement: n = 2000 value uninterpretable without its with-replacement control; reversal at n = 200, b = 32 missing | both added (new macro `XworRatioSmallThirtyTwo`, -1.270 +- 0.012: "gain lost"); "non-quadratic objectives" cut (covered by "beyond these least-squares instances") |
| C4 | confirmed | "confirmed exactly in dimension one" is one law | "confirmed exactly for one law in dimension one"; "the order b^-2 beyond one law in dimension one" |
| C5, NB1 | confirmed | `prop:field` bounds the field; the bound on zeros holds for zeros within O(1/b) only | "zeros within O(1/b) are O(b^-3/2 log^3 b) (from prop:field)" |
| C6, F1, F2, H1 | confirmed | "more noise", "noisier steps": the step of R2 has less noise than Muon's (1.665 against 2.000); only the variance of the average rises | box (ii): measured s.d. of the tail average (1.40 times Muon's at batch 2b); box (iii): "noisier steps" removed; Costs: "a noisier average at equal cost ... whose slope at batch 2b is sqrt2 times larger, hence (formal) ..." |
| C7 | confirmed | "no combination of two batch sizes" wider than the search | "and none in the batch size" (extrapolation) |
| C8 | confirmed | Gordy and Juneja read in the 2008 working paper only | "(Management Science 2010, 2008 working paper read; indicators)" |
| C9 | confirmed | 0.2265 is first order | "the first-order zero is" |
| F5, H2 | confirmed | Table 2, SAGA, b = 16: one report seed in ten diverges (max 234.5) | caption: "At b = 16 one SAGA seed diverges." |
| F6 | partly | medians without spread; the proposed "ranges disjoint at b = 8 and 16" is false at b = 8 (R2 min 0.040988 < Muon(2b) max 0.041017) | "ranges disjoint only at b = 16" |
| F7, NB5 | confirmed | panel (c): upper limit hidden, "triangle" ambiguous | marker enlarged and drawn on top (`analyze.py`); caption "(open triangle: upper limit)" |
| F8, NB6 | confirmed / partly | panel (a): label struck through; the grey curve joins values of opposite signs | label moved; curve drawn in two segments, one per sign; caption unchanged |
| F9 | confirmed | Table 1 row label used symbols defined nowhere | "SAGA+Muon, the paper's scaled length" |
| F10 | confirmed | "relative squared bias": relative to what | "squared bias (units of Table 2)" |
| H3 | partly | box (ii) quoted the gain in squared distance, box (i) in the gradient norm | box (ii) now in the unit of (i): "keeps 0.2983 +- 0.0036 of the bias"; the factor 6.102 stays in the body |
| H4 | confirmed | Table 1: 3e-12 and 8.2e-12 are rounding of the running sum of the tail average | cells printed "<10^-11" (`analyze.py`, constant `ROUNDING`) |
| H5 | partly | formal variance ratios only; measured ones exist and are larger | "(runs of Table 1: 1.74^2, 1.40^2)" next to the formal 2.67 and 1.67 |
| H6 | confirmed | "momentum Muon's bias": which batch | "of the bias of momentum Muon at batch 2b" |
| NB2 | confirmed | radial test: size not named | "The 2x3 corrected field points outward ..." |
| NB3 | confirmed | other instances quoted at b = 8 only, where they agree best | b = 32 added (4.1 and 4.6 %) |
| NB4 | partly | "three orders of magnitude" holds for one SAGA+Muon row at b = 8 | "At b = 8 the tail average of SAGA+Muon with lengths eta_t ..." |
| NB7 | confirmed | exponent 1.42 without error | "1.42 +- 0.06" (new macro `BzeroCorrExpLateSe`) |

**Not applied.** Jury question (5e), break-even "formally after about 49b steps": the figure comes from
`math_review.md`, not from a result file read by `analyze.py`; the note keeps the qualitative sentence. The longer caption
wording proposed for F7 ("open triangle, beta = 0.9, b = 8") was not needed once the marker is visible.

**Also changed.** The last sentence on Newton-Schulz now states the measurement only ("the corrected zero stays below
0.34 % of Muon's at batch 2b at b = 8") instead of "the cancellation carries over" (lesser remark of `final2_claims.md`:
one noise law, zero not resolved). The box now gives the last-iterate ratios (0.88 and 1.08) next to those of the tail
average. To keep two pages: `\linespread{0.98}`, and cuts of words that carried no information ("Monte Carlo,", "(second
half of the run)" defined in the caption of Figure 1, "(two with momentum)", "of the master document", "plain").

**Checks after the edits.** `analyze.py` rerun: 1017 macros, the 1014 earlier ones unchanged (three new: the exponent's
s.e., two without-replacement ratios at n = 200, b = 32); `wor.json` identical apart from its meta block; note rebuilt
with two `pdflatex` passes: 2 pages, no overfull box, no undefined reference; both pages and the figure read on screen.
A sheet error was corrected on the way (`extra/wor.md`: job 120 was held by Slurm itself during an outage, not by a
person).
