# Final review B: status of every claim of the note (2026-12-10)

Read: `two_batch_correction.tex` and its PDF (pages rendered at 110 dpi), the six reviews, `DECISIONS.md`, `report_numbers.json`
(every macro quoted below was checked against its source line), `analyze.py` (panel c). Macros `\tbX*` and `extra/` ignored.
Layout: two pages, nothing overflows; the figure is legible but its legends are about 5.5 pt (hard to read in print).
## MUST FIX (wrong or overstated)
M1. Prior art, "not found" too strong (l. 81-82). "We found no combination of two batch sizes with the weight $\sqrt2$".
For any estimator whose bias is $c\,n^{-1/2}$, the generalized jackknife (Schucany, Gray and Owen 1971) gives
$(\sqrt2\,\theta_{2n}-\theta_n)/(\sqrt2-1)$: weight $\sqrt2$ on two sample sizes. `prior_art.md:67` records this reading and says
the paper was seen as abstract only. Replace by: "The weight $\sqrt2$ is that of the generalized jackknife for a bias of order
$n^{-1/2}$ (Schucany, Gray and Owen, JASA 1971; read as abstract only); we found no use of it, or of any combination of two batch
sizes, for sign, normalized or polar steps (search not exhaustive: \texttt{process/reviews/prior\_art*.md})."
M2. Section 3, l. 183: "SAGA+Muon remains the only variant here that converges to the minimizer." Wrong: Euclidean SAGA also
converges (Table 1: distance $8.2\cdot10^{-12}$, last iterate $8.5\cdot10^{-15}$; Table 2: $2.4\cdot10^{-9}$ to $1.5\cdot10^{-5}$).
Replace by: "the two table methods, SAGA+Muon and Euclidean SAGA, are the only variants here that reach the minimizer."
M3. Verdict (i), mixed metrics. "stops where $\|\nabla F\|_\ast$ is 11.1 % of its value ... with momentum 0.9 R2 keeps
$3.6\pm1.5$ % of the bias at $b=8$". 11.1 % is a ratio of nuclear norms at the zeros; 3.6 % is a signed fraction of runs. In the
signed metric the plain runs keep 4.2 % (zero: 5.2 %), so the reader infers a gain from momentum (11.1 -> 3.6) that is not there.
Also "stops" presupposes convergence (math_review C-outside, jury section 2; item (iii) itself says no convergence proof).
Replace by: "the zero of the corrected mean field has $\|\nabla F\|_\ast$ equal to 11.1 % of Muon's with the same $2b$
gradients at $b=8$, 6.4 % at $b=32$, but 61.6 % at $b=1$ (signed component along Muon's bias: 5.2 % at $b=8$); runs with
decaying lengths approach it (signed 4.2 % at $b=8$), and with momentum 0.9 (signed) 3.6 ± 1.5 %."
M4. Verdict (i), missing hypotheses next to "proved": "proved for i.i.d. noise (what is left is $o(1/b)$)". The proof needs three
moments, Cramér's condition, a positive definite covariance ($J$ invertible, math_review section 4) and noise independent of the
iterate; without a third moment the order is lost (jury [quick], Lomax $\alpha=2.5$: a third of Muon(2b)'s bias kept at every $b$).
Replace by: "proved for i.i.d. noise with three moments, Cramér's condition and a nonsingular covariance (what is left is $o(1/b)$)".
Add "positive definite covariance" to the Status list (l. 72) as well.
M5. Cooldown, "no gain" (l. 155) and verdict (ii). The ratios R2/Muon(2b) are 1.16, 0.63, 0.95 at $b=8,16,32$ (medians over 10
seeds, no spread or CI reported): two of three favour R2, one by a factor 1.6. "No gain" is not supported either way, and "of Muon"
does not say which Muon (it is Muon at batch $2b$). Replace by: "At equal gradient cost R2 ends at 1.16, 0.63 and 0.95 times the
error of Muon at batch $2b$ ($b=8,16,32$; medians of ten seeds, spread not shown), R1 at 1.25, 0.90, 1.57: no consistent gain."
In the box: "between 0.63 and 1.16 times the error of Muon at batch $2b$".
M6. Section 3, "What it gives" (l. 175-176): "with decaying lengths and tail averaging this is a gain in precision at equal
gradient cost (Table 1)". Measured on one instance, with the paper's untuned lengths (equal $\eta_t$ is not an equal step:
$\E\|R\|^2$ differs, jury section 1), at a horizon (240000 steps) where the bias dominates. Replace by: "on the instance of Table 1,
with the paper's untuned lengths and 240000 steps, the tail average of one run of R2 is 0.56 to 0.25 times as far from the minimizer
as Muon at batch $2b$ ($b=8$ to $32$); formally this needs a horizon beyond about $49b$ steps, where the bias dominates the extra
noise (math\_review, section 6)."
## SHOULD FIX

S1. Box omits the one positive precision result (M6, Table 1) and SAGA alone (the user's scope names it). Add to (ii): "On the
finite sum, with decaying lengths, the averaged run of R2 is 0.56 ($b=8$) to 0.25 ($b=32$) times as far from the minimizer as Muon
at batch $2b$; SAGA alone and SAGA+Muon reach the minimizer." Cut: "($8\times40$, 300 passes)" and the momentum clause of (i)
(kept in the text).
S2. l. 119: "for discrete noise the theory only gives $O(b^{-3/2})$ up to logarithms". Missing status and hypotheses: it is
Proposition prop:field (bounded noise at a fixed $W$, zeros within $O(1/b)$, $2\times3$: $O(b^{-3/2}\log^3b)$), an upper bound, and
the iterate dependence of a finite sum is a recorded gap (math_review 3(c), 7(b)). Write: "for bounded noise at fixed $W$ the proved
bound is $O(b^{-3/2}\log^3 b)$ (Proposition prop:field); the iterate dependence is not covered."
S3. Status (l. 72-74): the Edgeworth theorem (Bhattacharya-Rao Thm 20.1) is "quoted from memory, not re-read"
(`verification.tex`, radial_offset_check A); the radial argument exists only in `math_review.md` section 4 and
`radial_offset_check.md` (valid for the $\ell^1$, Euclidean and nuclear norms: fine for polar, say "nuclear"). Cite them.
S4. l. 179-180: "an asymptotic variance of the averaged iterate 2.67 and 1.67 times" is the sandwich formula, which assumes
convergence: mark it "(formal)".
S5. Panel (c) vs text. Panel (c) plots ratios of pooled nuclear norms for the runs (`analyze.py:499,505`); the momentum paragraph
says "(panel c; ...) signed fractions". The R2 runs without momentum are not marked as upper limits when near the noise floor
($b\ge16$, signed fractions 1.4 and $-0.5$ %). Either plot signed fractions or write "panel (c): ratios of norms; text: signed".
S6. l. 117-118: "decays like $b^{-1.42}$ between $b=8$ and $64$": a two-point exponent without s.e. (b=64 has ±0.6 on 4.5 %):
say "two-point estimate". l. 106: exponent $-2.24$ is fitted including $b=1$, where the half-batch factor has rank one and the
expansion does not apply (jury section 4); quote the $b\ge4$ fit ($-2.15\pm0.11$) or both.
S7. Notation: $R$ is the step (l. 47), the SAGA data radius ($c/R^2$) and $R_t$ (Table 2 caption): rename the radius. $A_3$ and $T_j$
are used undefined (l. 68-69): define $\E\,\polar(x+\sqrt b\,\xi_b)=\sum_j b^{-j/2}T_j(x)$ as in math_review (B). $g_\ast$ appears in
the box before its definition. "Signed fraction" is never defined: "component along the direction of Muon($2b$)'s bias, divided by
its norm". "Scaled length: $\gamma\|\text{estimator}\|_\ast$, the paper's" and "tail average" (defined only in Fig. 1 as "average over
the second half") need one plain phrase each. Same quantity, four names: "Muon at batch $2b$", "Muon($2b$)", "Muon with the same
$2b$ gradients", "Muon at equal cost": keep two.
S8. Outsider-unreadable references: "the paper's Figure 3", "slide 9 of the talk", "benchmark of the talk", "master document,
Lemmas lem:edge": give one line of reference. No reference list for He-Kasiviswanathan, Gordy-Juneja (Management Science 56(10)),
Blanchet-Glynn (WSC 2015), Kim-Fan, Wang et al.: a footnote-size list of five lines; cut l. 63-65's last clause or the
"Reproducibility" line to make room.
S9. Missing for feasibility (one line each, or in "Not established"): the break-even horizon (math_review 6: $N^\ast\approx98b^2$
samples for R2 in $2\times3$); lattice noise (1-D zero is an interval); averaged plain SGD as the table-free unbiased reference
(jury 3.1; runs in `extra/`, not checked here). "noise without third moment, where no cancellation is expected": write "no gain in
order (a quick check with Lomax tails kept a third of Muon(2b)'s bias)".
S10. l. 64: "the step is the half-sample jackknife of $b^{-1/2}\Phi_b$": its mean field is; R2 is the jackknife proper, R1 uses
one half (math_review 2). Table 1: the "polar" column (number of polar factors per step) is not explained in the caption.
## Status of the earlier reviews' items in the final text
math_review table: 1 fixed ("$\rho_b=o(b^{-1/2})$", Lemmas lem:edge, lem:gauss); 2 fixed ("When $g_\ast\neq0$ ... iff"); 3 fixed
("$G=J^{-1}T_3(0)/(2b^2)$ ... $-1/(1080\,b^2)$"); 4 partly (radial argument and "Not proved: uniqueness" in; $J$ invertibility
missing, M4); 5 fixed ("two estimators with the same mean"); 6 partly (noise numbers right; sandwich not marked formal, S4; offset
added as formal); 7a fixed as "measured"; 7b fixed ("a test outside the hypotheses"); 7c fixed ("$\sqrt2(1+3b/(2n))$ ... not
tested"); 8 fixed (all $b$ listed, limit $-9.26$). C1 fixed; C2 fixed; C3 fixed ("to $o(1/b)$", order $b^{-2}$ formal); C4 fixed
("to first order Muon stops"); C5 fixed (no "bounded lattice law"); C6 partly (bounded-noise bounds dropped from Status, one
remnant without hypotheses, S2); C7 fixed ($R$). "Where it stops ... (derived)": table gone, but "stops" survives in the box (M3).
radial_offset_check: A partly ("Proved ... by a radial argument", norm and not-re-read theorem missing, S3); B fixed ("as the formal
offset $O(\eta_tb^{-1/2})$ of a stationary mean predicts").
prior_art_check: citations right (He-Kasiviswanathan NeurIPS 2023, Gordy-Juneja 2010, Blanchet-Glynn 2015); DP-Muon exception fixed
("we found only an extrapolation in the level of an injected Gaussian noise, with weight 2"); Wang et al. cited for $\sqrt b$ fixed;
"not found" still too strong in its last sentence (M1).
jury section 2: third moment partly (Status and Section 3 yes, box no: M4); "limit gradient ... times smaller" partly (all $b$ in
text, $b=1,8,32$ in box, "stops" left: M3); hand-typed $10^{-1}$ fixed (macros); "freezes like Muon" fixed ("tests a cooldown, not
the bias"); price fixed (buffer, operator norm 2.41, noise quantified); formal $O(b^{-3/2})$ fixed; "fixed dimension" fixed; finite
sum outside hypotheses fixed; $b=4$ cherry-pick fixed; AthreeCorrSlopeA absent (fixed); "runs go to these zeros" fixed in the text
(ratios 0.87, 0.92, drift, offset), partly in the box ("go there"); hand-typed grids fixed (macros; SAGA $c$ grid typed but right).
jury section 4: $b=1$ fixed (61.6 %); heavy tails fixed; iterate dependence fixed; $Kd\gg b$ partly ("larger than $3\times3$");
momentum fixed (measured, one instance); Newton-Schulz fixed (not established); operator norm fixed; convergence fixed; radial scan
on 26 directions stated; reshuffling fixed; lattice noise missing (S9).
jury section 7: the box no longer gives an "X times closer at the same cost" for the zero, but M3 (mixed metrics, "stops") and
M5 ("no gain" from 0.63-1.16) still mislead; precision gain of Table 1 absent from the box (S1).
code_review: SAGA table charged ("a table is charged one") fixed; selection/report seeds split fixed; last iterate fixed; noise
floor reported as upper limits fixed in Table 1 (not in panel c, S5).
## Claims found correctly stated (status right, numbers match `report_numbers.json`)
- Two estimators with the same mean $\sqrt2\Phi_{2b}-\Phi_b$; 0-homogeneity rescaling; algebra and "iff $\alpha=\sqrt2$ when
  $g_\ast\neq0$"; slope $\sqrt bJ$; weight 2 leaves $0.2265\,g_\ast/b=0.453$ of Muon(2b) (first order, derived).
- Formal $b^{-2}$ argument (parity), coefficient $J^{-1}T_3(0)/(2b^2)$, $-1/(1080b^2)$; status "formal, five moments".
- Status: existence with a density; uniqueness and convergence not proved (difference of two subgradients).
- 1-D exact: $b\times$zero $\to0.3333$; $10^4b^2\times$zero list and $-9.25$ at 4096; 0.040 % at $b=8$; weight-2 ratio 0.2265.
- $2\times3$ MC: $0.4651\pm0.0013$ (paper 0.464); slope ratio 1.419; weight 2 $0.22759\pm0.00056$; corrected zero 2.41, 0.43,
  0.10 % at $b=1,4,16$ (one Newton step, stated); $3\times3$ and $1\times3$ lists and exponents, "still growing at $b=32$".
- Radial scan: 26 directions, radii $0.01$-$10\,b^{-1/2}$, $b\in\{1,4,16,64\}$ (MC; significance at the smallest radius not checked).
- Finite sum: zeros kept 61.6 ... 4.5 %; two other instances 11.5, 10.9 %; signed 5.2 %, 1.1 %; runs 0.87, 0.92 of the zero; trace
  1.0-4.2 %; tail ratio 0.56, 0.25 and last 0.88, 1.08 "with the same gradients and steps" (equal cost, correct); SAGA+Muon three
  orders closer (8.4e-6 vs 1.6e-2); Table 1 rows, gradient counts and "Rows 2 to 5 use $2b$".
- Momentum fractions (β = 0.5, 0.9), labelled measured; Table 2 values, grids from macros, a table charged one pass, selection and
  report on different seeds, † on the edge.
- Costs: $\E\|R\|_F^2$ 2.662, 1.665 vs 2.000; $3-\sqrt2$, $5/2-\sqrt2$ (derived); operator norm 2.41; extra buffer(s); "Not
  established" list (order $b^{-2}$ beyond 1-D, $>3\times3$, without replacement $\sqrt2(1+3b/(2n))$, NS, non-quadratic).

Not checked (time): significance of every radial-scan point; the Lomax figure (jury's [quick], not rerun); the break-even value
for this instance; the master document's lemmas themselves.

## Second pass (final text of 09:58, PDF two pages; sheets `extra/*.md` read: Reading and Caveats)
(1) M1 fixed (generalized jackknife, Schucany-Gray-Owen 1971, "abstract only read"). M2 fixed ("SAGA and SAGA+Muon reach the
minimizer"). M3 fixed ("at the zero of the corrected mean field"; momentum clause no longer quotes a mixed metric). M4 fixed
(three moments, Cramér, nonsingular covariance in box and Status). M5 fixed (1.16, 0.63, 0.95 "medians of ten seeds ... no
consistent gain"; box says "Muon's error at batch $2b$"). M6 fixed ("one instance, the paper's untuned lengths ... needs a horizon
where the bias dominates"; the break-even value itself is not given). S1, S2, S3, S4, S6, S10 fixed. S5 fixed in text ("panel (c):
ratios of norms"). S7 partly: $L$ replaces the radius, $T_3$ and "signed fraction" defined, but Table 1 row "SAGA+Muon, the paper's
length" is no longer explained, and Muon(2b) still has three names ("Muon's with the same $2b$ gradients", "Muon at batch $2b$",
"Muon's error at batch $2b$"). S8 partly: references now inline with venues; "the paper's Figure 3", "benchmark of the talk",
"slide 9 of the talk" still unexplained to an outsider. S9 partly: lattice, SGD, heavy tails in; break-even horizon absent.
Lost in "Costs and limits": the operator norm up to $1+\sqrt2$ (the step leaves Muon's spectral-norm ball) and the two buffers
needed with momentum ("one more gradient in memory" only). Neither is essential to feasibility; add "operator norm up to 2.41" in
four words to Costs.
(2) New sentences against their sheets. cdiag: "R2 divides Muon's squared bias by 6.102" matches Reading (3) (R2 vs Muon(2b), equal
cost), but one instance, one $b$, chains from $W_\ast$; the box should say "Muon's at batch $2b$" and that in $\|\nabla F\|_\ast$ R2
still keeps 0.30 (stated only in the text). "most of its cooldown floor" matches Reading (2); Reading (4), the reason for "no
consistent gain" (R1/R2 cooldown floors are 5-8 times their squared bias: noise or schedule), is missing and would help. sgd: "6.58
times closer than R2 at $b=8$" matches Reading (2) (SGD uses half the gradients: in its disfavour, fine); but box "plain SGD ... is
ahead of it (Table 1 ...)" holds only with the step $1/(4L)$: at $c=1/16$ SGD had not converged and was behind every polar row
(Reading 3; Caveat: "compare schedules as much as methods"): add "with a step set from the smoothness". "Tuned SGD is below both
for $b\le16$" matches Reading (4). eta: "$-0.163$ of the zero for R2" is the component along Muon's bias direction (Reading 3; nuclear
norm lowered by 6 %, which is what the 0.92 shows): add "along Muon's bias". heavy: numbers right; but tail indices 3.5 and 4.5 have
a third moment, so they lie inside the proved hypotheses: "under-corrects" there means pre-asymptotic at $b\le64$ (Reading 3), say so.
wor: "0.9684 times the predicted $-\frac32g_\ast/n$" is the wor-minus-wr shift on $n=200$, as in the sheet; it omits that the gain
vanishes when $2b/n\approx0.3$ (Reading 4). ns: "below 0.34 % ... at $b=8$" is a bound as in the sheet; fine.
(3) Box "runs with decaying lengths approach it, also with momentum": no corrected zero was computed with momentum; write "with
momentum the runs keep 3.6-8.1 % of momentum Muon's bias ($b=4,8$, signed)". No other inconsistency between box, text and tables.
MUST FIX (second pass): none.
