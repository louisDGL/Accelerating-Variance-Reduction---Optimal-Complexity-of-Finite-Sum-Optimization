# Final review 2, lens "headline numbers": verdict box, Tables 1-2, Momentum, Cooldown, The bias itself, Section 3
Reviewed: `two_batch_correction.tex` md5 2a6b2c10..., `two_batch_correction_numbers.tex` 6f457225..., `report_numbers.json`
a5faeded... (10:03:59, again 10:12:31 and 10:13:46, 10 Dec 2026: unchanged; PDF of 10:03:32, 2 pages, same numbers).
Method: own Python on the JSON files and on the per-chain data where they exist (`shards/phaseB_runs_chains.npz`,
`shards/Dmom`, `shards/Bzeros*`, `extra/cdiag_lines.jsonl`, raw `runs` of `phaseC_cooldown.json`); analyze.py only read.
**No wrong number.** Every macro of the lens and all cells of Tables 1 and 2 are reproduced, with standard errors and
rounding. 6 findings (2 major, 4 minor); 3 lesser ones dropped.
## Findings (most serious first)
1. **[major] "more noise" contradicts the number printed for R2.** Section 3: "and more noise: ... $\E\|R\|_F^2=2.662$ (R1) and
   $1.665$ (R2) against $2.000$ for Muon"; box (iii): "noisier steps". `phaseA_extra.json` step_noise b=8: R2 second_moment 1.6655,
   cov_trace 1.6655 against 1.9932 (Muon b) and 1.9966 (Muon 2b), cov_over_muon_b 0.836: the R2 step is 17 % *less* noisy than
   Muon's. Only the slope-normalised variance is larger (avg_variance_over_muon_2b 1.668; 0.835 against Muon at batch b).
   Replace "and more noise:" by "and more noise per unit of slope:"; in the box replace "noisier steps" by "a noisier average".
2. **[major] Table 2, row SAGA, $b=16$: "$8.4\cdot10^{-7}$, $c=16$" is the median of an unstable cell.** Raw runs (saga_euclid,
   b=16, c=16): evaluation seeds from 2.5e-9 to 2.3e+2 (best.max = 234.5), selection seeds 2.7e-9 to 5.2 (two of ten above 1).
   Neighbours are stable (b=16, c=8: 1.5e-5 on all 20 seeds; b=8, c=8: 2.4e-9). Add at the end of the caption:
   "SAGA, $b=16$: one seed in ten diverges." To make room cut ", and the cell ($q,\eta_0$)" (the header says "cell").
3. **[minor] Box (ii) changes unit and does not give the gain in the unit of box (i).** "R2 divides the squared bias of Muon at
   batch $2b$ by $6.102\pm0.044$": squared Frobenius distance (cdiag.json sqbias_deb 7.668e-3 / 1.2567e-3; from the 32+32 chains:
   6.102 +- 0.044). In $\|\nabla F\|_\ast$, the unit of box (i), R2 keeps 29.8 % (grad_nuc ratio 0.2983 +- 0.0036), against 8.4 % at
   the same $b=16$ on the 2x3 sum. Replace "($b=16$, chains started at the minimizer)" by "($\tbXcdiagGradRatioRtwo$ of it in
   $\|\nabla F\|_\ast$; $b=16$, chains started at the minimizer)"; cut "of the talk" in that sentence.
4. **[minor] Table 1, rows "SAGA+Muon, length $\gamma\|\hat G\|_\ast$" and "SAGA (Euclidean)": "$3\cdot10^{-12}$" and
   "$8.2\cdot10^{-12}$" are a summation artefact.** Per-chain data: tail average minus $W_{LS}$ is the same matrix for every chain,
   both methods, b = 8 and 32 (spread < 1e-14); its norm grows with the window (1.1e-12, 2.8e-12, 5.0e-12, 8.2e-12 at the four
   checkpoints) while the last iterate is within 1.7e-14: rounding of the running sum, not a distance reached. As printed the
   average looks 2600 times worse than the last iterate ($3.1\cdot10^{-15}$). Replace the four cells by "$<10^{-11}$" (analyze.py
   `lim` and the tail column), or add to the caption "; $10^{-12}$: rounding of the running sum".
5. **[minor] Section 3 ties formal variance ratios (noise of panel a) to Table 1, where measured ones exist and are larger.**
   "(formal, sandwich formula) $2.67$ and $1.67$ times that of Muon at batch $2b$. So the gain in precision of Table 1 ...".
   `phaseB_runs.json` b=8, tail_var_trace: R1 3.02 +- 0.15, R2 1.96 +- 0.10 times Muon(2b) (bootstrap over chains; R2 1.96 to 2.13
   for b >= 2). Replace "(formal, sandwich formula)" by "(formal; s.d. measured in Table~\ref{tab:B}: $\tbBsdRatioRoneEight$,
   $\tbBsdRatioRtwoEight$ times)" (existing macros: 1.74, 1.40).
6. **[minor] Box (i): "R2 keeps $3.6\pm1.5\,\%$ of momentum Muon's bias at $b=8$" does not say which Muon.** The reference is
   mom_muon_2b (`phaseD_momentum.json` 3.608 +- 1.486; from `shards/Dmom`: 3.61 +- 1.57); momentum Muon at batch b has 1.95 times
   that bias. Replace "of momentum Muon's bias" by "of the bias of momentum Muon($2b$)".
Dropped (lesser): R2 signed fraction at T printed "4.2" in the text and "4.15 +- 0.08" in Table 1; ratio 0.63 of the text against
0.65 from the rounded cells of Table 2 (exact 6.471e-3 / 1.0327e-2); s.e. of the "kept" percentages is an unpaired delta
method, conservative at b=1 (0.2 printed, 0.11 with a paired jackknife; identical for b >= 4).

## Checks made and found right
- **Box.** 11.1 +- 0.3, 6.4 +- 0.3, 61.6 +- 0.2 % (norm at the mean root, corrected / Muon 2b; paired jackknife from the shards:
  11.08 +- 0.29, 6.41 +- 0.33, 61.58 +- 0.11); 0.56, 0.25 (tail_dist_mean ratios 0.564, 0.253; 0.38 at b=16); 0.63 and 1.16 bracket
  0.95; SGD ahead in Table 1 (2.4e-3 against 1.6e-2) and in Table 2 only for b <= 16 (b=32: 5.1e-3 against 4.4e-3, 4.7e-3). Box
  and body use the same macros.
- **Table 1** (56 cells + SGD row) from the per-chain arrays: biases, s.e. (bootstrap = jackknife), signed fractions (Frobenius
  inner product of gradients), mean tail and median last distances, limits 3.17e-7 + 2 x 2.71e-7 and 5.09e-5 + 2 x 5.89e-5,
  chains 256 / 1024 / 64 / 128, eta_T = 1.47e-3. Text: 0.873, 0.917; trace 1.03, 2.36, 3.64, 4.15; last-iterate ratios 0.876, 1.078;
  SGD 6.577 +- 0.233; SAGA+Muon 1870 times closer than R2; c = 1/16 not converged (tail 5.9e-2, transient 5.88e-2).
- **Momentum.** 8 signed fractions and s.e. from `shards/Dmom` (1024 / 256 chains, T = 120000); panel (c) plots norm ratios.
- **Table 2** (36 cells + SGD) from the 19560 raw runs: selection on seeds 10-19, median on 20-29, cells, daggers; SGD cells
  interior once eta_0 goes to 100; ratios 1.156, 0.627, 0.946 (R2) and 1.246, 0.904, 1.565 (R1).
- **The bias itself.** 7.668e-3 +- 1.8e-5, 1.2567e-3 +- 8.5e-6, 6.102 +- 0.044, 0.2983 +- 0.0036, floor / bias 5.149 -> 5.1, "most of"
  = 0.743 of 1.033e-2; b = 16, T = 2e5, lr0 = 1, t0 = 1000, start at W_*; same normalisation as Table 2 (W_0 = 0).
- **Section 3.** 2.662, 1.665, 2.000; 2.67, 1.67; Lomax 0.32533, 0.1665, 0.0883 at b = 64; without replacement -0.1561 +- 0.0019,
  0.00728 +- 0.00087; Newton-Schulz 0.167 + 2 x 0.085 = 0.34 %; offset -0.163 +- 0.011 (eta.json, chi2 2.1 / 2 dof).
- **Hand-typed digits:** 0.2265, 0.453, -9.26, 0.3(1+t/200)^(-3/4), n = 2000, T/8..T, c = 1/4 over max |x_i|^2, "four times
  smaller", "three orders", "ten seeds", (1+t/1000)^(-3/4), 8x40, n = 200, 10^4, 2^-4..2^6, "up to 100", 2.5 / 3.5 / 4.5, b = 64,
  n = 200 / 2000, five iterations, beta 0.5 / 0.9, 24 + 2 directions, radii 0.01 to 10. Not checked: "the paper's 0.464",
  "slide 9", the formula sqrt2 (1 + 3b/(2n)) (wor.json alpha_n: 1.5163, 1.4228; formula: 1.4991, 1.4227).
