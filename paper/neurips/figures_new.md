# New figures for the NeurIPS paper

All drawn with `experiments/plotstyle.py` (usetex off, mathtext), run from the project root with the BIOEC249 Python (OPENBLAS/OMP threads 1). Nothing existing was modified or committed.

## A. Copies (paper/figures -> paper/neurips/figures)

`figR1_classical`, `figP4_recipe`, `figP5_mnist`, `figE4_recipe_pipeline` (pdf + png), byte copies. figR1 cannot be regenerated (`results/B3.pkl` missing); it is the existing Nov 28 figure, and the talk variant (`figR1_classical_talk`) recomputes it and agrees per the audit.

## B. figN_bias_fix (label fig:bias)

- Script: `paper/neurips/scripts/make_figN_bias_fix.py`; output `paper/neurips/figures/figN_bias_fix.{pdf,png}`, 5.50 x 2.31 in saved, included at 5.5 in (scale 1.00). Smallest text object 7.5 pt (legends); mathtext exponents of log tick labels are 70 % of 8 pt (about 5.6 pt), as in every existing paper figure.
- (a) data `results/bias_law/figure_data/fig_digits.json` (keys `pred_excess_coef`, `rows[beta, b_eff, excess]`) and `fig_digits_largeb.json` (`state[b, all.loss_ratio]`, b > 512). The data code of `make_figM2_bias_law.py` is copied, not imported: that script sets `text.usetex=True` at import (main_style) and no LaTeX exists. Axes and series as the slide figure (log-log, excess loss against b_eff, no momentum, momentum 0.9, dashed prediction `pred_excess_coef / b_eff^2`, no fitted constant); y-limits widened to 1e-14 to make room for the legend.
- (b), (c) data `muon/theory_checks/paper_figures_data.json`, keys `noise_trace` (`checkpoints, mb_to_ls, mb_to_lad, saga_to_ls`) and `noise_offsets` (`rows[b, root_mean, run, saga]`); plotting functions recut from `_noise_panel_trace` / `_noise_panel_offsets` of `make_paper_figures.py` (which figP3 uses).
- Colours (convention of figP4_recipe, as requested): ORANGE = SAGA table inside the polar step (SAGA estimator, squares in (b), (c)); MUTED grey = polar steps without a table (no momentum filled circles, momentum 0.9 open squares in (a); minibatch to LS filled and to LAD open circles in (b); minibatch runs in (c)); predictions black dashed (prediction in (a), mean-field zero in (c)). Blue does not appear. This replaces the earlier blue/orange assignment; data and numbers unchanged.
- Titles: "(a) Bias law", "(b) Batch one", "(c) b × offset" (shortened so that they do not collide at 5.5 in).

### Comparison for (a): numbers plotted vs the slide script's printed numbers

The slide script cannot run here (usetex), so its `main()` was executed unchanged with a stub `main_style` (setup returning pyplot, save a no-op); its 16 printed lines were compared with the 16 lines of the new script (same order: 10 no-momentum points, then 6 momentum points). All 16 lines agree character for character (b_eff, excess, predicted, ratio). Values:

| series | b_eff | excess (slide = new) | predicted | ratio |
|---|---|---|---|---|
| no momentum | 4.0 | 1.616e-02 | 1.009e-01 | 0.16 |
| no momentum | 8.0 | 1.334e-02 | 2.523e-02 | 0.53 |
| no momentum | 16.0 | 8.060e-03 | 6.307e-03 | 1.28 |
| no momentum | 32.0 | 4.063e-03 | 1.577e-03 | 2.58 |
| no momentum | 64.0 | 1.597e-03 | 3.942e-04 | 4.05 |
| no momentum | 128.0 | 4.746e-04 | 9.854e-05 | 4.82 |
| no momentum | 512.0 | 1.584e-05 | 6.159e-06 | 2.57 |
| no momentum | 2048.0 | 4.417e-07 | 3.849e-07 | 1.15 |
| no momentum | 8192.0 | 2.677e-08 | 2.406e-08 | 1.11 |
| no momentum | 32768.0 | 1.727e-09 | 1.504e-09 | 1.15 |
| momentum 0.9 | 57.1 | 4.589e-04 | 4.960e-04 | 0.93 |
| momentum 0.9 | 114.1 | 1.685e-04 | 1.240e-04 | 1.36 |
| momentum 0.9 | 228.2 | 5.407e-05 | 3.100e-05 | 1.74 |
| momentum 0.9 | 456.4 | 1.440e-05 | 7.750e-06 | 1.86 |
| momentum 0.9 | 912.8 | 3.153e-06 | 1.938e-06 | 1.63 |
| momentum 0.9 | 1825.7 | 6.767e-07 | 4.844e-07 | 1.40 |

Prediction coefficient `pred_excess_coef` = 1.614519. Ratios: within 1.4 for b_eff >= 1800 (1.11-1.15 for b >= 2048), 2-5 above for b_eff 64-512, as stated in the slide docstring.

### Every number printed by the script (stdout, (a) repeated above)

```
(b) 25 checkpoints; iteration, minibatch to LS, minibatch to LAD, SAGA to LS
        200  0.1538  0.07735  9.857
        259  0.1582  0.07651  11.77
        336  0.1604  0.06049  13.44
        435  0.1566  0.03429  12.63
        563  0.156  0.02555  7.591
        730  0.1556  0.0312  1.88
        946  0.1539  0.02774  4.404
       1225  0.1568  0.01859  2.082
       1587  0.1529  0.02279  0.3975
       2057  0.1542  0.01923  0.5238
       2664  0.1544  0.01811  0.4056
       3452  0.1612  0.01229  0.1067
       4472  0.1662  0.0145  0.07261
       5794  0.1669  0.0104  0.03086
       7506  0.1675  0.01612  0.005193
       9725  0.1669  0.01607  0.005732
      12599  0.1667  0.00977  0.009148
      16323  0.1664  0.006329  0.005621
      21147  0.1664  0.007575  0.001339
      27398  0.167  0.005958  0.00182
      35495  0.1676  0.004924  0.0006669
      45986  0.1679  0.004235  0.0004595
      59578  0.1681  0.003904  0.0001442
      77187  0.1686  0.002072  0.000159
     100000  0.1689  0.002609  0.0002147
(c) b, b x root_mean, b x run, b x saga
  b =   1  0.1683  0.1659  2.13e-15
  b =   2  0.2404  0.2353  3.82e-15
  b =   4  0.2757  0.2719  7.647e-15
  b =   8  0.2848  0.2814  1.564e-14
  b =  16  0.3032  0.2917  2.951e-14
  b =  32  0.3079  0.2936  7.597e-14
   5.50 x 2.31 in; included at 6.5 in: scale 1.18, height 2.73 in, smallest text 7.5 pt -> 8.9 pt
saved figures/figN_bias_fix.{png,pdf}
```

## C. figN_mnist_time (label fig:time)

- Script `paper/neurips/scripts/make_figN_mnist_time.py`; output `paper/neurips/figures/figN_mnist_time.{pdf,png}`, 3.20 x 2.61 in saved (included at 3.2 in).
- Data `muon/results/SVRG_mnist.json`: `confirmed.<method>[*].points` columns [steps, component_gradients, seconds, F_minus_F_ref], `reference.gap_upper_bound`. `make_figP5_mnist.py` is imported (no import side effect) for SERIES, colours and `median_curve`; since `median_curve` reads column 1, the seconds are swapped into that slot before the call. Median and interquartile band of log10 gap over five seeds; each curve stops at the last time shared by the seeds. Same colours, line styles, dotted reference-bound line (label moved to the lower left so it does not cross SAGA-Muon).
- Printed numbers:

```
reference bound 1.94e-11; median gap (q1, q3) at given seconds; end = last shared time
SVRG         seconds 0.07 to 5.10; t=5: 0.000252 (0.00023, 0.00026)  end: 0.000225 (0.00022, 0.00023)
L-SVRG       seconds 0.07 to 4.77; end: 0.000235 (0.00021, 0.00027)
SAGA         seconds 0.06 to 7.88; t=5: 1.2e-05 (1.2e-05, 1.4e-05)  end: 5.62e-07 (4.7e-07, 5.8e-07)
L-SVRG-Muon  seconds 0.06 to 6.20; t=5: 0.000237 (0.0001, 0.00025)  end: 3.97e-05 (1.6e-05, 6.2e-05)
SAGA-Muon    seconds 0.06 to 13.26; t=5: 5.45e-07 (5.2e-07, 6.2e-07)  t=10: 1.97e-10 (1.6e-10, 2.3e-10)  end: 1.14e-12 (9.3e-13, 1.4e-12)
   3.20 x 2.61 in; included at 6.5 in: scale 2.03, height 5.30 in, smallest text 7.5 pt -> 15.2 pt
saved figures/figN_mnist_time.{png,pdf}
```

Reading: SAGA-Muon reaches the reference bound (1.94e-11) at about 11.5 s and ends at 1.14e-12 at 13.3 s; SAGA ends at 5.6e-7 at 7.9 s; SVRG, L-SVRG and L-SVRG-Muon stop between 4.8 and 6.2 s (shared-time end of the seeds) above 4e-5 (the lines are the shortest because the five seeds end earlier).

## D. Visual checks

- figN_bias_fix.png: three panels in one row, grey (no table) / orange (SAGA table) palette; (a) the grey no-momentum and open-square momentum series follow the black dashed 1/b_eff^2 line on a log-log plot, above it at small batch; (b) minibatch distance to LS stays flat near 0.15 while the distance to LAD and SAGA's distance to LS decrease, SAGA reaching 2e-4; (c) mean-field zero rises from 0.17 to 0.31, runs just below, SAGA estimator at 0. No overflow or collision; legends sit inside the panels and clear of data (the (a) legend is close to, but not on, the points at b_eff 1e3-1e4, which lie above it).
- figN_mnist_time.png: five median curves against seconds; SAGA-Muon (green) falls fastest, crosses the dashed reference bound near 11.5 s, SAGA (blue) stops at 5.6e-7 at 7.9 s, the others end near 1e-4 to 1e-3 sooner. Legend below in two rows, no overflow; the "reference error bound" label sits at lower left under the line.
