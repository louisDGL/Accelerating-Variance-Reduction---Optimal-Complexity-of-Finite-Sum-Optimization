# Final review A: numbers of `two_batch_correction.tex` against the result files

Reviewer: independent recomputation with short Python reading the JSON directly (analyze.py not called).
Files: tex 09:43, numbers.tex 09:43, report_numbers.json 09:43, PDF 09:44 (2 pages, built after the macros; no `??`).
Ignored as instructed: `results/.../extra/` and `\tbX*` macros (none used in the note).

## MUST FIX (wrong label; no wrong number was found)

| # | Sentence of the note | Problem | Replacement |
|---|---|---|---|
| 1 | "$10^3b^2$ times its nuclear norm is \tbAtwoDirBsqList ... \emph{$1\times3$} ...: \tbAthreeDirBsqList" | The values are signed (1x3: -0.40 ... -4.58); a nuclear norm cannot be negative. They are `corr_zero * nuc_scale`, the signed component along 11^T in nuclear-norm units (source string says "nuclear norm, signed"). | "$10^3b^2$ times its signed nuclear norm (component along $\mathbf 1\mathbf 1^\top$; negative: opposite to Muon's bias) is ..." |
| 2 | "The corrected field points outward along each of \tbErDirs{} random directions" | 26 directions = the two all-ones directions $\pm\mathbf 1\mathbf 1^\top/\sqrt6$ plus 24 random ones (`tb_slurm.py` extra_radial_task). | "along each of 26 directions ($\pm\mathbf 1\mathbf 1^\top/\sqrt6$ and 24 random ones), at every Frobenius radius tested between ..." |

(Recomputed: all 52 (b, r) cells have min radial component > 3 s.e.; r is in units of b^{-1/2}, |U|_F = 1: the radius claim is right.)

## SHOULD FIX

| # | Sentence | Issue | Replacement |
|---|---|---|---|
| 3 | Verdict (ii): "the corrected step ends between \tbCratioRtwoSixteen{} and \tbCratioRtwoEight{} times the error of Muon at equal cost" | 0.63-1.16 is R2 only; R1 is 0.90-1.57. | "R2 ends between 0.63 and 1.16 times (R1: 0.90 to 1.57) the error of Muon at batch $2b$" |
| 4 | Verdict (i): "with momentum $0.9$ R2 keeps \tbDNineFracRtwoEight\,\% of the bias at $b=8$" | Signed fraction (3.6 +- 1.5 %); the nuclear-norm ratio plotted in panel (c) is 6.38e-5/1.286e-3 = 5.0 %. | "... keeps a signed fraction 3.6 +- 1.5 % of the bias ..." |
| 5 | "\textbf{Momentum (panel c; measured).} ... R2 keeps ... (signed fractions ...)" | Panel (c) plots bias(R2)/bias(Muon 2b) of nuclear norms (`figure()` l.506), not signed fractions: text and panel show different quantities. | Either "(signed fractions; panel (c) shows the ratio of nuclear norms)" or drop "panel c". |
| 6 | "(signed fractions; \tbDT{} steps, \tbDchains{} chains)" | 1024 chains is R2; momentum Muon(2b) (denominator) uses 256. report_numbers source "chains of the first row" is wrong (first row = mom_muon_b, 256). | "... 1024 chains for R2, 256 for Muon" |
| 7 | "(\tbBzeroKeptOtherEight\,\% at $b=8$ on two other instances)" | Other instances (seeds 5, 6) have 6 replications, not 16-64; no s.e. given. | "(11.5 and 10.9 % at b=8 on two other instances, 6 replications each)" |
| 8 | "Its nuclear norm decays like $b^{-1.42}$ between $b=8$ and $64$" | The quantity is ‖∇F‖_* at the corrected zero (gnorm_of_mean_root), not the nuclear norm of the zero W. | "$\|\nabla F\|_\ast$ at the corrected zero decays like ..." |
| 9 | "\emph{Runs:} at the last step the pooled bias of R1 and R2 is 0.87 and 0.92 of the corrected zero" | The bias is ‖∇F‖_* at the tail average over (T/2,T] pooled over chains, at checkpoint T, not at the last iterate. | "at $T$, the bias of the tail average pooled over the chains is ..." |
| 10 | "($\tbAtwoDirPairs$ nested pairs)", also 3x3, 1x3 | 5.0e10 / 2.2e8 / 3.3e10 are totals over all batch sizes (2x3: 1+1+2+4+12+30 e9). | "nested pairs in total over $b$" |
| 11 | "The averaged iterate of SAGA+Muon is three orders of magnitude closer." | Tail distances: SAGA+Muon/R2 = 5.3e-4 (b=8), 2.3e-3 (b=32); /Muon(2b) = 3.0e-4, 5.8e-4. Range 2.6-3.5 orders. | "about three orders of magnitude closer (b=8; 2.6 orders against R2 at b=32)" |
| 12 | Table B caption "upper limit within three noise floors" | Rule is: when the bias is below 3 noise floors, print value + 2 s.e. (8.6e-7 = 3.17e-7 + 2x2.7e-7). | "upper limit (value + 2 s.e.) when the bias is below three noise floors" |
| 13 | Panel-(c) claim "at the zero 5.2 %" vs runs 4.2 % | Fine, but note BzeroFracThirtytwo = 1.1 +- 0.3 is 3.2 s.e.; BzeroKeptSixtyfour has s.e. -- OK. Momentum b=8, beta=0.9: 3.6 +- 1.5 is 2.4 s.e. from 0 (error is printed, so acceptable). | none required |
| 14 | "($b\in\{\tbErBatches\}$)" and "every radius tested between $0.01\,b^{-1/2}$ and $10\,b^{-1/2}$" | Radius is Frobenius norm of G; grid 0.01 ... 10 (13 radii). | add "Frobenius" (see #2). |

## Checked and found right

Macros used in the note: 79 (77 scalars/lists + \tbTableBEight + \tbTableC). All 79 also coincide with
report_numbers.json "tex". Recomputed independently from the JSON: 77 scalar/list macros + 2 tables (8x7 and 6x6
cells) -> **all match** (0 numeric mismatches).

- phaseA_1x1: PlainConst 0.3333 (b=4096: 0.333329); BsqList +20.28, +6.62, -1.29, -5.31, -8.77 at b=1,2,4,8,64;
  CorrLimitE -9.25 (b=4096: -9.2517); KeptEight 0.040 % (|corr|/plain2); Naive 0.2265 (naive_over_plain, b=4096: 0.22654).
- phaseA_2x3: PlainConst 0.4651 +- 0.0013 (256*plain*sqrt6); SlopeRatioEight 2.00959/1.41665 = 1.419;
  NaiveEight 0.22759 +- 0.00056 (ratio to Muon at batch b, as the text says).
- phaseA_direct: 2x3 ratios to Muon(2b) [plain2 of phaseA_2x3] 2.41, 0.43, 0.10 % at b=1,4,16; BsqLists of 2x3 (6),
  3x3 (4), 1x3 (6) values and s.e. all match (`1e3*b^2*corr_zero*nuc_scale`); slopes -2.24 +- 0.02 (b<=16),
  -1.99 +- 0.07 (3x3), -1.58 +- 0.06 (1x3, b>=2); Blists and pair counts.
- phaseA_extra: E|R|_F^2 at G=0, b=8: 2.000 / 2.662 / 1.665; Gaussian 1-d 3-sqrt2 = 1.586, 5/2-sqrt2 = 1.086 (match
  `gaussian_1d`); variance ratios 2.67, 1.67 (cov/slope^2 relative to Muon(2b)); max op norm 2.41 (= 1+sqrt2); radial 26 dirs, b in {1,4,16,64}.
- phaseB_zeros: Kept 61.6, 24.1, 14.1, 11.1, 8.4, 6.4, 4.5 % (s.e. consistent with independent delta-method 0.2-0.55);
  other instances 11.5, 10.9; exponents 1.42 / 0.98 (log ratio b=8->64); signed fractions 5.2 +- 0.3, 1.1 +- 0.3;
  5e5 pairs; 16 to 64 replications (16 for b<=8, 64 for b>=16).
- phaseB_runs: T=240000, eta_T=1.47e-3, chains 256/1024/64, length formula; R1/R2 bias over zero 0.87, 0.92;
  R2 trace 1.0, 2.4, 3.6, 4.2 % at 30000/60000/120000/240000 = T/8..T; tail ratios 0.56, 0.25; last-iterate ratios 0.88, 1.08.
- Table B (b=8): all 56 cells (zeros, pooled bias +- jackknife, signed %, tail mean, last median); grad/polar columns
  match `cost`; "rows 2 to 5 use 2b gradients" right.
- phaseC: Table C all 36 cells recomputed from `runs` (selection on seeds 10-19 by median, report median on 20-29);
  cells and daggers (SAGA+Muon b=8,16: lr0=10 = grid edge) right; ratios 1.16, 0.63, 0.90, 1.57; 3.8e-28; grids q, eta0,
  c = 2^-4..2^6; 300 passes; 10 + 10 seeds; instance n=200, d=40, K=8, kappa=1e4.
- phaseD: all 8 signed fractions and s.e.; T = 120000.
- Hand-typed: 0.2265 (= naive_ratio_predicted 0.22654); 0.453 = 2 x 0.2265 = dotted line of panel (c)
  (`(sqrt2-1)/(2sqrt2-1)*2` = 0.4531); -10^4/1080 = -9.259 -> "-9.26" consistent with the measured -9.25 (b=4096,
  still converging: -9.244 at 2048); radii 0.01 and 10; eta_t = 0.3(1+t/200)^(-3/4); n=2000; panel (a) bars = 2 s.e.
  and open (down-)triangles = value + 2 s.e. for |corr_zero| <= 2 s.e. (b=32), as in `figure()`.
- Rounding/signs: no "x +- 0.00" in the printed note (only in unused \tbTableBOne); signs of 1x1/1x3 lists right.

## Not checked (time)
- "the paper's 0.464" (no paper file opened; 0.4651 +- 0.0013 is within 1 s.e.); "slide 9 of the talk"; "ridge".
- Rendered PDF pages were not inspected visually (only pdftotext: 2 pages, no unresolved refs); figure image not viewed.
- Exact jackknife s.e. of the B-zero ratios (only an independent delta-method check, consistent).

## Second pass

(1) Items 1-6, 8, 9, 11, 12, 14 fixed in the final text. Item 10 fixed for 2x3 ("over all $b$"); 3x3 and 1x3 still say
"($\tbAsqDirPairs$ pairs)", "($\tbAthreeDirPairs$ pairs)" (also totals; minor). **Item 7 not applied**: "(\tbBzeroKeptOtherEight\,\% at
$b=8$ on two other instances)" -> add "6 replications each" (instances 5, 6 have 6 reps, no s.e.). SHOULD FIX.
(2) Recomputed from the JSON, all match: cdiag (T=2e5, b=16) Muon(2b) sqbias_deb 7.67+-0.02e-3, R2 1.26+-0.01e-3,
gain 1/0.16389 = 6.102+-0.044, grad_nuc ratio 0.2983+-0.0036; heavy (1x3, Lomax alpha 2.5/3.5/4.5, b=64, 48 reps)
corr_over_plain2 0.32533+-0.00064, 0.1665+-0.0012, 0.0883+-0.0019; ns b=8 bound |ratio|+2 s.e. = 0.338 % -> "0.34 %"
(not resolved, correctly worded "below"); eta R2 b=8 offset at eta_tail=1.87e-3 / zero (signed) = -0.163+-0.011, and it
is consistent with runs/zero signed 4.15/5.2 = 0.80; wor S3_diff_lead_n200 0.9684+-0.0067; BsgdChains 128;
R2/SGD tail distance 0.01557/0.002374 = 6.58+-0.23; Dchains 1024 (mom_R2), DchainsMuon 256 (mom_muon_2b);
BrunFracRtwoEight 4.15+-0.08 (not used in the text); BzeroFracEight 5.2+-0.3; AtwoDirSlopeBgeFour -2.15+-0.11
(b=4,8,16); new CratioRtwoThirtytwo 0.95 and CratioRoneEight 1.25 also right.
(3) Table 1 "SGD, averaged": upper limit 5.09e-5 + 2x5.89e-5 = 1.7e-4 (below 3 floors), tail 2.4e-3, last 4.0e-3,
128 chains, T=240000; step c(1+t/200)^(-3/4)/XMAX with XMAX = max_i |x_i|^2, c = 1/4: caption right. Row "weight 2"
removed. Table 2 "SGD": 2.0e-3 (0.99, 10), 3.2e-3 (0.995, 10), 5.1e-3 (0.998, 10) = part2 selected; lr0 = 10 is not an
edge since the extension {0.003, 30, 100} was run: "eta_0 up to 100" and no dagger are right.
(4) Verdict (ii): 6.102 at b=16 right; "SGD ahead" right in Table 1 (b=8: 2.4e-3 vs R2 1.6e-2) and Table 2 for b<=16
(b=32: SGD 5.1e-3 > R2 4.4e-3, Muon(2b) 4.7e-3), so "for b<=16" is exact; "Tuned SGD is below both for b<=16" right.
"The bias itself": 7.67e-3 is 0.74 of Muon(2b)'s b=16 cooldown error 1.0e-2 ("most of its floor": fine). Not checked:
the normalization of "relative squared bias" (sheet cdiag.md not opened) and lr0 of the cdiag schedule (omitted in the
text). Limits paragraph: heavy, wor (n=200), Newton-Schulz values and labels right.
MUST FIX of the second pass: none.
