# Final review 2 — numbers of the body (Section 1, Figure 1, paragraphs "Mean field" and "Finite sum")
Reviewed: `two_batch_correction.tex` md5 `2a6b2c10…`, `…_numbers.tex` md5 `6f457225…`, `report_numbers.json` md5
`a5faeded…`; all three unchanged between 10:04 and 10:15 CET (10 December 2026). Method: own Python reading of the
JSON files (not analyze.py), mpmath for dimension one, figure rendered at 700 dpi.
**Result: no blocker; every number of the lens is reproduced. 2 major (missing qualifiers), 5 minor; 6 lesser dropped.**

## Findings (most serious first)
1. **major** — "for bounded noise at a fixed iterate the proved bound is $O(b^{-3/2}\log^3b)$ (master document, `prop:field`)".
   `prop:field` (`proofs/p_codim.tex:30-36`) bounds the *field* error, $C(\varepsilon^c+\varepsilon^3)L^{N/2}$; the
   $O(b^{-3/2}\log^{N/2}b)$ of the master (`statements.tex:62`) is for Muon's zero, located by convexity. For the corrected
   field (not a gradient) only the zeros within $O(1/b)$ follow (math_review.md:231 had this qualifier; the note lost it).
   Orders are right ($N=6$, $c=d-K+1=2$). Replace by: "for bounded noise at a fixed iterate the zeros within $O(1/b)$
   are $O(b^{-3/2}\log^3b)$ (from `prop:field` of the master document)" (+2 words).
2. **major** — "The corrected field points outward along \tbErDirs directions": follows the $1\times3$ sentence and names
   no size; the data are $2\times3$ only (`phaseA_extra.json` "size": "2x3"; `tb_slurm.py:100-108`). Recomputed: 52 cells
   (4 batch sizes x 13 radii), minimum over 26 directions positive everywhere, weakest 4.2 s.e. ($b=1$, $r=0.01$).
   Replace by: "The $2\times3$ corrected field points outward along" (+1 word).
3. **minor** — "(\tbBzeroKeptOtherEight\,\% at $b=8$ on two other instances": $b=8$ is where the instances agree best.
   `phaseB_zeros.json` instances 5, 6: $b=4$: 18.4±0.4, 16.0±0.4 (main 14.1±0.3); $b=32$: 4.1±0.5, 4.6±1.1 (main
   6.4±0.3); signed fraction at $b=8$: 9.6±0.4, 5.0±0.4 (main 5.2±0.3). Replace by: "(\tbBzeroKeptOtherEight\,\% at
   $b=8$, \tbBzeroKeptOtherThirtytwo\,\% at $b=32$ on two other instances" (macro exists; +5 words; cut "Monte Carlo, ").
4. **minor** — "The tail average of SAGA+Muon is about three orders of magnitude closer": holds for the row "lengths
   $\eta_t$" at $b=8$ only: R2 / saga_muon_fixed `tail_dist_mean` = 1869 ($b=8$), 437 ($b=32$), 410 ($b=1$); the other
   SAGA+Muon row of Table 1 is nine orders closer. Replace by: "The tail average of SAGA+Muon with the same lengths is
   about three orders of magnitude closer at $b=8$" (+6 words; the paragraph ends on a short line).
5. **minor** — caption (c), "(triangle: upper limit)": the filled orange triangles of panel (c) are the weight-2 zeros
   (`analyze.py:561`); the only upper limit is the open down-triangle of $\beta=0.9$, $b=8$ at 0.080 (`analyze.py:582`),
   hidden in the rendering under the diamond (0.111), the cross (0.103) and the circle (0.087). Replace by: "(open
   triangle: upper limit)", as in (a); in the code give the "v" and "x" markers a higher zorder.
6. **minor** — panel (a), grey dashed curve: $|$corrected zero$|$ in dimension one, joined across the sign change between
   $b=2$ ($+1.65\cdot10^{-4}$) and $b=4$ ($-8.05\cdot10^{-6}$), hence the plateau at $b=4,8$; the label "$1\times1$,
   exact" is struck through by this line (`analyze.py:508-509`). Replace caption "grey: dimension one, exact" by "grey:
   dimension one, exact, absolute values" (+2 words); move the label to $y\approx2\cdot10^{-5}$.
7. **minor** — "decays like $b^{-\tbBzeroCorrExpLate}$ between $b=8$ and $64$ (two-point estimate)": the only exponent
   without error. Jackknife s.e. 2.7 % ($b=8$) and 12.5 % ($b=64$) give 1.42±0.06; weighted fit on $b=8,…,64$:
   1.38±0.03 ($\chi^2$ 0.6/2). Replace by: "$b^{-\tbBzeroCorrExpLate\pm0.06}$ between $b=8$ and $64$ (two points)"
   (better: a macro for the s.e. next to `BzeroCorrExpLate` in `analyze.py`).
Dropped (lesser): "as in dimension one below $b=64$" (there $b^2\times$zero still grows above 64: -8.77, -9.02, -9.25);
corrected root at $b=1$ has `all_success` false (residual 1e-5, immaterial); "0.22759 of Muon's zero" is relative to batch
$b$, the caption's 0.453 to $2b$; the offset "along Muon's bias" uses the direction of Muon($b$), the signed fraction that
of Muon($2b$); ratios 2.41/0.43/0.10 % carry no s.e. (0.01/0.02/0.02); $3\times3$ at $b=8$ is at 2.1 s.e.

## Checks made, all passed
- **Section 1.** $(\sqrt2-1)/(2\sqrt2-1)=0.22654$, twice that $=0.45308$; displayed algebra. $-1/1080$: $p_3(0)=
  3\kappa_5/120-15\kappa_3\kappa_4/144+105\kappa_3^3/1296=-1/540$ for Exp(1), zero $=p_3(0)/(2b^2)$; mpmath:
  $10^4b^2\times$zero $=-9.2517$ ($b=4096$), $-9.2588$ ($b=65536$).
- **Dimension one** (`phaseA_1x1.json`, re-solved with mpmath, 12 digits agree): 0.33333; the five values; -9.25; 0.0400 %.
- **$2\times3$** (`phaseA_2x3.json`, `phaseA_direct.json`): 0.46511±0.00134 at $b=256$; the paper's 0.464 is
  `paper/paper_saga_to_muon.tex:578`; 0.22759±0.00056; pairs 5.0e10; ratios 2.410, 0.429, 0.095 % (denominator: secant
  zero of Muon($2b$)); the six $10^3b^2\times$nuclear norms; one-step against secant zero at $b\le4$.
- **Exponents refitted** (weighted log-log): $2\times3$, $b\le16$: -2.236±0.019 ($\chi^2$ 2.6/3); $4\le b\le16$:
  -2.147±0.107; $3\times3$, $b\le8$: -1.995±0.068; $1\times3$, $b\ge2$: -1.579±0.062. Pairs 2.2e8, 3.3e10; signs.
- **Finite sum** (`phaseB_zeros.json`, `phaseB_runs.json`, `extra/eta.json`, `extra/sgd.json`): the seven percentages and
  s.e.; replications, pairs; 11.5 and 10.9 %; exponent 1.4216; signed 5.2±0.3, 1.1±0.3 (definition `tb_merge.py:48`);
  0.873, 0.917; trace 1.03, 2.36, 3.64, 4.15; offset $-0.1635±0.0107$ at $\eta_{\rm tail}=1.871\cdot10^{-3}$ (linear
  fit $\chi^2$ 2.1/2; $c\sqrt b=-0.23,-0.22,-0.23$ at $b=2,8,32$); 0.564, 0.253; 0.876, 1.078; SGD 6.58±0.23.
- **Figure** (`analyze.py:499-590`, rendered PDF and its copy in the note): curves, bars (2 s.e.), upper limits, thin
  lines = instances 5 and 6, dotted line at 0.4531 (weight-2 zeros reach 0.456 at $b=64$), axes, $T$, $\eta_t$, $n$.
- **Hand-typed numbers**: 0.2265 (x2), 0.453 (x2), $-1/(1080b^2)$, $-9.26$, 0.464, 24 random, radii 0.01 and 10, batch
  lists, fit ranges, $T/8,…,T$, $b^{-3/2}\log^3b$, "three orders", "four times", $n=2000$, $0.3(1+t/200)^{-3/4}$.
