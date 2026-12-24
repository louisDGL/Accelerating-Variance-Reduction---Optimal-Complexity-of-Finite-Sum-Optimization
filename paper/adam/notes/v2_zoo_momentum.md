# Second round, lineage zoo_momentum: published variants of Adam that change the first moment or the moment laws

Written on 23 Dec 2026 from 22:38, as the work went (round 1 of the lineage). Every figure on the stage A datasets is
a **development result** (protocol, Amendment 4, A4.2). Kinds of figures: "one run" (one seed below 10),
"tuning seeds" (seeds 0 and 1), "ten-seed median of the registered procedure" (mine: the driver of my private copy
and `adam/tools/dev_score.py`; or the evaluator's: the scoreboard). Status labels: proved, derived, numerical,
heuristic, open, refuted.

## 0. Overview (kept up to date)

### 0.0 Round 2 (24 Dec 2026, from 23:53; state at 00:26)

**Choice: option (b).** The lineage is dominated at stage A (its best file `zm_mf_xg`: 13 of 13 by the evaluator's
cells like the leaders, but higher figures, ratio 0.5516 against 0.5269 for `ms_adam_one_v2`, and its w8a gain is a
selection effect, Section 5.4). Round 2 takes the leading method `ms_adam_one_v2` (lineage merge_strict, submission
1223-230800) and asks which MOMENT LAW, if any, lowers what it still loses: the 1e-9 column (w8a 29.42 against 22.07,
connect4 10.73 against 8.915, mnist 24 against 22.5) and the outlier seeds of w8a. Engine `_zm_one.py` = its engine
`_ms_one_v2.py` plus four neutral switches (bit-equal check, Section 9.1).

**Best method of the lineage: `zm_one_xgd` (label strict; submitted 00:08, id 1224-000823; evaluator's count not yet
known: its queue had 14 waiting and 47 claimed submissions at 00:13).** It is `ms_adam_one_v2` with ONE change in its
diagonal shape (the shape of rcv1, realsim, mnist at b = 128): Adam's first moment is fed with the extrapolated
table estimator `g_t + 0.9 (g_t - g_{t-1})` (NAdam's look-ahead with constant `mu = beta1`; exactly "MARS-approx's
momentum with gamma = 1 - beta1" of Yuan et al., arXiv:2411.10438v4, page 6: Section 9.10). On the ten dense
datasets it computes the leader's iterates bit for bit. **Registered procedure in my copy (ten-seed medians):
mnist 11 [11, 11] 10/10 against 12, 1e-9: 20 against 24 (target 22.5), default rule 11; rcv1 and realsim equal to
the leader's cells.** With the leader's ten dense cells: 13 of 13 at 1e-6, **11 at 1e-9** (leader 10), 12 with the
default rule, ratio 0.5231 (my computation; leader 0.5269). At the configuration it selects, the change lowers
each of the ten reporting seeds of mnist by 2 passes (same-`lr` check, Section 9.4): a property of the change (it
makes a 1.19 times larger step usable), not a tuning accident. The gain is narrow: one dataset, one pass.

**What the lineage found in round 2** (numerical; design seeds 0 to 3 unless said; Section 9):
1. **The moment laws of the leader's matrix shapes are at a local optimum.** Every law of `beta2` per feed of the
   curvature second moment tried (constant 0, 0.25, 0.8, 0.95; running mean; a drift-adaptive Kalman-gain law with no
   tuned constant) loses on at least 8 of the 10 dense datasets (protein 13.2 to 39 to 60 with longer memories, w8a
   failing with shorter ones); only connect4 (1e-9) and protein (0.25) would like other values. `beta1 = 0` and the
   look-ahead (with or without the stronger floor of `ms_adam_one_v3`) are mixed. Adopt none of them there.
2. **The look-ahead helps in the diagonal shape only** (mnist; rcv1 and realsim unchanged), and AdaBelief's centring
   of the table statistic changes nothing there (identical figures on rcv1, realsim, mnist).
3. **What sets the leader's 1e-9 tail:** the step length on connect4 (`lr` x2: 7.46 against 11.28 at an unchanged
   1e-6 figure; the two-seed tuning ranks by passes to 1e-6), the stability edge on w8a (`lr` x1.41 fails).
4. **The excursions of w8a are one rare feature oscillating** (feature 183, in 100 of 49749 rows; trace of seed 3:
   54 passes of oscillation of that coordinate). The stronger floor of `ms_adam_one_v3` (merge_strict) removes this
   excursion (seed 3: 16.5 / 29.4 against 88.65 / not reached); a moment-law remedy was not needed (Section 9.6).
   Combined file `zm_one3_xgd` (v3's floor + the diagonal look-ahead; bit-equal to v3 on dense data and to
   `zm_one_xgd` on the diagonal ones) written, not submitted (Section 9.7).
5. **Fidelity of the published baselines:** the five HTML algorithm boxes of round 1 were re-read on the rendered
   arXiv PDFs (Section 2). Four were implemented as written; **Adan's initial values** (`m_0 = g_0, v_0 = 0,
   v_1 = g_1 - g_0, n_0 = g_0^2`, under Algorithm 1, page 5) had been replaced by zeros in `zm_adan`. Corrected file
   `zm_adan2` submitted (1224-000552); at `zm_adan`'s step it is slower (mushrooms gap 3e-3 against 6e-5 at 100
   passes, seeds 0 and 1), so its own tuning will tell; the 0 of 13 at 1e-6 is not expected to change.

**Ingredient for the integrators:** `xg_diag = beta1` in the diagonal shape (two lines; Section 9.4); it composes
with `ms_adam_one_v3` without interaction (disjoint shapes). **Not checked:** the evaluator's cells of `zm_one_xgd`;
b = 16 and b = 1024 (at b = 16 the shape rule sends mushrooms, phishing, protein, w8a, connect4 to the diagonal shape,
where round 1 saw the look-ahead lose phishing on `adam_visit`: a risk; a check was queued at 00:20); the protocol
timing.

### 0.1 Round 1 (state at 23:51 on 23 Dec, unchanged)

State at 23:51.

**Best method of the lineage: `zm_mf_xg` (label strict). Evaluator: better than the target on 13 of 13 counted
datasets (all 13 cells measured in the evaluator's tree by 23:45; its feedback file not yet written at 23:51); at
1e-9: 11 (`mf_merge1` 10; connect4 8.10 against the 1e-9 target 8.915 is the cell gained, with another selected
`lr`, not separated; w8a and mnist lost by both); default rule: 12; ratio 0.5516 by the scoreboard's formula (my
computation from the evaluator's cells; `mf_merge1` 0.5931, `mf_merge3` 0.5304, `ms_adam_one_v2` 0.5269).** It is
`mf_merge1` (lineage merge_free) with one change in its matrix (curvature) shapes: Adam's first moment is fed with
the **extrapolated table estimator** `gx_t = g_t + beta1 (g_t - g_{t-1})`, `beta1 = 0.9` (no new constant). This is
NAdam's Nesterov momentum with constant `mu = beta1` (Dozat 2015) rewritten exactly inside Adam's three recurrences
(derived, Section 5.2). Evaluator's ten-seed medians against `mf_merge1`: mushrooms 8.26 (9.55), w8a 16.50 (20.78:
now below the target 20.68), shuttle 10.69 (14.76), sensorless 89.7 (104.6: within the budget of 100), ijcnn1 2.76
(3.28: the `lr` alone, Section 5.4), phishing 7.37 (7.37), the seven other datasets equal.

**But most of these gains are the selected step length, not the change** (numerical, Section 5.4; prompted by the
auditor's finding 12 on `zm_mf_adan`). With both methods at the same `lr`, ten reporting seeds: w8a 20.78 and 20.78
at `mf_merge1`'s `lr`, 17.04 (base) and 16.50 (xg) at xg's `lr`, per-seed 3 lower / 4 equal / 3 higher; so the base
would also be below the w8a target at the `lr` the tuner chose for xg, and the count gain on w8a comes from the
two-seed tuning. The change itself is consistently helpful only on shuttle (8 of 10 seeds lower at one `lr`, 7 of 10
at the other; 14.76 to 12.62 and 11.19 to 10.69); on mushrooms the medians drop by 0.6 to 0.7 with per-seed pairs
5/5; on sensorless mixed (better at one `lr`, worse at the other). At `lam = 1e-2/n` (stage B, Section 5.3) the
tuned cells lose w8a (47.7 to 55.3) and phishing (9.14 to 9.80), the w8a loss being again the selected `lr` (equal
medians at equal `lr`). What the change does at equal `lr`: lower medians on shuttle at both stages, and fewer failing
or outlier seeds at the larger `lr` on mushrooms, shuttle and sensorless (stage B mushrooms at `lr` 4.15: 61.4 with
2 failures for the base, 13.50 with none), but 2 failing seeds of 10 on w8a at stage B. On `mf_merge3` it is not
additive (w8a and shuttle worse at stage A, sensorless failing at stage B). A milder look-ahead (`c = 0.5`) is no
remedy.

**On the diagonal table-fed designs the published moment laws give little or lose.** On `adam_visit`: the centred
table second moment (AdaBelief's centring applied to the per-sample second moment of the table: `zm_tv_fc`, strict)
lowers codrna (4.50 to 4.25) and ijcnn1 (4.0 to 3.5) and is equal elsewhere; **evaluator's count 8 of 13** (13 run;
`adam_visit` 7: codrna moves below its target 4.501, but by one seed of ten and with another selected configuration;
the ijcnn1 gain is at the same configuration; Section 4.1). The look-ahead laws gain half a pass on codrna, seismic, mnist
but lose phishing (12 to 17.5 or 21.5); ADOPT's ordering, AdEMAMix's slow average, AdaBelief on the estimator and
AMSGrad's maximum lose. On `tad_floor` every law tried (Nesterov, Adan, AdaBelief, AMSGrad) loses shuttle and one
other dataset.

**The seven published variants on minibatch gradients** (NAdam, AMSGrad, AdaBelief, Adan, ADOPT, AdEMAMix, Lion;
files `zm_<law>.py`, role `published`, engine `_zm_pub.py`) stop between 3.5e-6 and 3.6e-3 at 100 passes (one seed,
five step sizes) and **reach 1e-6 on 0 of 13 datasets each** (evaluator's feedback, all seven); none lowers a target
at 1e-6. At 1e-3 (evaluator's ten-seed medians) NAdam on mushrooms (2.51 passes) is below the best published figure
(`adam.py`, 6.26); no other variant is below the best published figure anywhere. ADOPT with its recommended eps
diverges on the datasets with sparse or binary features (a feature absent from the first minibatch gets `v_0 = 0`
and a first step of `1e6 g`); the clipped ADOPT (Algorithm 2) does not diverge but is slow (0 of 13; evaluator's
partial cells at 23:45, 7 run).

Moment law to adopt (one paragraph for the integrators): Section 8.

## 1. Files

All under `adam/dev2/zoo_momentum/` (copies of the files of the private copy of zoo_momentum).

- `_zm_pub.py`: the loop of `adam/bench/methods/adam.py` with a switch `law`; `law = "adam"` gives the iterates of
  `adam.py` to the last bit (check below). Laws: `nadam`, `amsgrad`, `adabelief`, `adan`, `adopt`, `ademamix`,
  `lion`. The docstring holds every formula with the page read.
- `zm_nadam.py`, `zm_amsgrad.py`, `zm_adabelief.py`, `zm_adan.py`, `zm_adopt.py`, `zm_ademamix.py`, `zm_lion.py`: one
  method file each, role `published`, one tuned hyperparameter (`lr_0`), the schedule of `adam.py`
  (`lr_0/(1 + t/t_0)`, `t_0` one pass: protocol Section 6, item 12), `targets: [1e-3]` as `adam.py`.
- `_zm_tv.py`: the loop of `_tas.py` (engine of `adam_visit`, agent design_adam_sparse) with the switches `law1`
  (`adam`, `nesterov`, `adan`, `ademamix`), `order1` (`adam`, `adopt`) and two new values of `second` (`belief`,
  `fisher_c`); with the new switches neutral it gives the iterates of `_tas.run_tas` to the last bit.
- `zm_tv_nest.py`, `zm_tv_adan.py`, `zm_tv_adopt.py` (broad), `zm_tv_fc.py`, `zm_tv_belief.py` (strict): `adam_visit`
  with one moment law changed, same box (`lr`, `eps_rel`) centred on (0.4, 1), same default.
- `_zm_tad.py` (copy of `_tad.py`, agent design_adam_diag, with options `nest`, `belief`, `vmax`, `adan`) and
  `zm_tad_nest.py`, `zm_tad_adan.py` (broad), `zm_tad_belief.py`, `zm_tad_vmax.py` (strict): `tad_floor` with one law.
- `_zm_curv.py` (copy of `_curv.py`, agent design_adam_curv, with options `nest`, `adan`) and `zm_curv_nest.py`,
  `zm_curv_adan.py` (broad): `adam_curv_psi` with one law.
- `_zm_mf.py` (copy of `_mf_engine.py`, lineage merge_free, with the option `adan` in the matrix branch; the file
  submitted with `zm_mf_adan`, unchanged since) and `zm_mf_adan.py` (broad, **submitted**); `_zm_mf2.py` (the same
  with a second option `nest`) and `zm_mf_nest.py` (broad, not submitted).
- `_zm_mf3.py` (copy of `_mf_engine.py` with the option `xg = c`: the first moment of the matrix branch fed with
  `g_t + c (g_t - g_{t-1})`) and `zm_mf_xg.py` (`c = beta1 = 0.9`, strict, **submitted 23:20**), `zm_mf_xg92.py`
  (`c = 0.92`, not submitted), `zm_mf_xg5.py` (`c = 0.5`, not submitted, Section 5.3); `_zm_m3x.py` (copy of `_mf_engine3.py`, lineage merge_free, with the same option)
  and `zm_m3_xg.py` (`mf_merge3` with `c = 0.9`, strict, **submitted 23:23**).
- To run them, put them in the methods folder of a private copy together with the base files they import:
  `_tas.py` (adam/dev2/design_adam_sparse/), `_tad.py` and `tad_floor.py` (adam/dev2/design_adam_diag/), `_curv.py`
  and `adam_curv_psi.py` (adam/dev2/design_adam_curv/), `_mf_engine.py` and `mf_merge1.py`, `_mf_engine3.py` and `mf_merge3.py`
  (the queue folder of the shared evaluation folder, submissions `1223-224321_merge_free_mf_merge1` and
  `1223-225911_merge_free_mf_merge3`).
- Scripts (run from the root of a private copy, on the cluster): `check_zm.py` (checks (1) (2) and smoke runs),
  `check_zm2.py` (checks of `_zm_tad`, `_zm_curv`; paired runs at the base configurations), `check_zm3.py`,
  `check_zm4.py` (re-checks after edits), `floors.py` (Section 7), `sweep_la.py` (Section 5.1); readers of result
  files (a few seconds, local): `paired.py`, `floor_table.py`, `pub_1e3.py`; same-configuration checks on the reporting
  seeds (cluster): `samelr.py` (Sections 5.3 and 5.4; argument `ill` for stage B), `samecfg_fc.py` (Section 4.1).

Round 2 files (also under `adam/dev2/zoo_momentum/`):
- `_zm_one.py`: the engine `_ms_one_v2.py` of the lineage merge_strict (`ms_adam_one_v2`) with the switches `xg`,
  `xg_diag`, `second_diag = "fisher_c"`, `v_law` (search "ZM:"); neutral setting bit-equal (Section 9.1).
- `zm_one_xgd.py` (strict, **submitted 00:08**): `ms_adam_one_v2` with `xg_diag = 0.9`. `zm_one3_xgd.py` (strict, not
  submitted): `ms_adam_one_v3` with `xg_diag = 0.9`. `zm_one_dev.py`: `ms_adam_one_v2` on `_zm_one.py` (development
  file for the ablation hook).
- `_zm_pub2.py` and `zm_adan2.py` (published, **submitted 00:05**): Adan with the paper's initial values.
- Scripts (cluster, from the root of a private copy that also holds `ms_adam_one_v2.py`, `_ms_one_v2.py` and, for
  the last two, `ms_adam_one_v3.py` from the queue folder): `check_one.py`, `check_one3.py` (bit-equality checks),
  `diag_tail.py` (Section 9.2), `zm_sweep.py` (Sections 9.3 to 9.9; environment variables `ZM_METHOD`, `ZM_LAM`,
  `ZM_LRS`, `ZM_B`), `trace_w8a.py` and `w8a_feat.py` (Section 9.6), `adan_init.py` (Section 9.5).

## 2. Sources read (formulas read on the rendered page; page or equation numbers)

- NAdam: Dozat, "Incorporating Nesterov Momentum into Adam", Stanford CS229 report 2015 (the ICLR 2016 workshop
  paper has the same algorithm), **Algorithm 8, page 3**, rendered PDF: `ghat = g/(1 - prod_{i<=t} mu_i)`,
  `m = mu m + (1 - mu) g`, `mhat = m/(1 - prod_{i<=t+1} mu_i)`, `n = nu n + (1 - nu) g^2`, `nhat = n/(1 - nu^t)`,
  `mbar = (1 - mu_t) ghat + mu_{t+1} mhat`, `theta -= eta mbar/(sqrt(nhat) + eps)`; Section 4, page 3: `nu = 0.999`,
  `eps = 1e-8`, `mu_t = mu (1 - 0.5 * 0.96^(t/250))`, `mu = 0.99`, only the learning rate tuned.
- AMSGrad: Reddi, Kale, Kumar, ICLR 2018 (arXiv:1904.09237), **Algorithm 2, page 5**, rendered PDF:
  `m = b1t m + (1 - b1t) g`, `v = b2 v + (1 - b2) g^2`, `vhat = max(vhat, v)`, `x -= alpha_t m/sqrt(vhat)`; no bias
  correction, no eps; constant `b1t` "in practice" (page 5); page 7, logistic regression on MNIST: `b1 = 0.9`,
  `b2` in {0.99, 0.999} by grid search, `alpha_t = alpha/sqrt(t)`, minibatch 128.
- AdaBelief: Zhuang et al., NeurIPS 2020, arXiv:2010.07468v5, **Algorithm 2, Section 2.1**, HTML rendering:
  `s = b2 s + (1 - b2)(g - m)^2 + eps`, bias corrections, `theta -= alpha mhat/(sqrt(shat) + eps)`; defaults
  `b1 = 0.9, b2 = 0.999, eps = 1e-8, alpha = 1e-3` (Section 3). (The text of Section 2.1 says the extra eps is added
  "during bias-correction"; the box adds it at every step; the box is implemented.)
- Adan: Xie et al., arXiv:2208.06677v5, **Algorithm 1, Section III-B**, HTML rendering (betas weight the new term):
  `m = (1 - b1) m + b1 g`, `v = (1 - b2) v + b2 (g - g_prev)`, `n = (1 - b3) n + b3 [g + (1 - b2)(g - g_prev)]^2`,
  `theta = (1 + lambda eta)^-1 [theta - eta/(sqrt(n) + eps) o (m + (1 - b2) v)]`; default `b1 = 0.02, b2 = 0.08,
  b3 = 0.01` (Sections V-B1, V-B2, V-C); no bias correction (Section III-A); restart not used except in one table.
  The paper gives neither eps nor the initial values: eps = 1e-8, zero moments, `g_prev = g` at the first update.
- ADOPT: Taniguchi et al., arXiv:2411.02853v3, **Algorithm 1, Section 4**, HTML rendering; Eqs. (13)-(14), Section
  3.2; Table 5, Appendix D: `b1 = 0.9, b2 = 0.9999, eps = 1e-6`; Section 5: experiments use Algorithm 1 (no clip).
- AdEMAMix: Pagliardini, Ablin, Grangier, arXiv:2409.03137v2, **Algorithm 1 and the schedulers (f_alpha),
  (f_beta3) of Section 3**, HTML rendering; `b3 = 0.9999` ("we often use"), `alpha` in [4, 10] ("work well"), here
  8; `T_alpha = T_beta3 = T` total iterations (here the budget, 100 passes); `b_start = b1`.
- Lion: Chen et al., arXiv:2302.06675v4, **Figure 1 program and Section 2.1** (`interp`), Section 5 (`b1 = 0.9,
  b2 = 0.99`; lr "typically 3-10x smaller than that for AdamW"), HTML rendering. The pseudocode of Appendix A was
  not reached by the reader (page truncated); the Figure 1 program was used.

Caveat on "rendered page" (round 1): the five HTML renderings were read through a fetch tool that converts the page
to text; the two PDFs (Dozat; Reddi et al.) were read as rendered page images.

**Round 2 (00:00, 24 Dec): the five algorithm boxes re-read on the rendered arXiv PDFs** (page images):
- AdaBelief, arXiv:2010.07468v5, **page 2, Algorithm 2**: `s_t = b2 s_{t-1} + (1 - b2)(g_t - m_t)^2 + eps`, bias
  corrections of `m` and `s`, `theta_t = Pi(theta_{t-1} - alpha mhat_t / (sqrt(shat_t) + eps))`; defaults
  `alpha = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8` (same page, Notations). As implemented.
- Adan, arXiv:2208.06677v5, **page 5, Algorithm 1**: the recurrences as implemented, and **under the box: "we set
  m_0 = g_0, v_0 = 0, v_1 = g_1 - g_0, and n_0 = g_0^2"**. `zm_adan` (round 1) started from zeros and the note said
  that the paper gives no initial values: wrong. Corrected file `zm_adan2` (engine `_zm_pub2.py`), Section 9.5.
- ADOPT, arXiv:2411.02853v3, **page 6, Algorithm 1**: `v_0 = g_0 o g_0`, `m_1 = g_1 / max(sqrt(v_0), eps)`; for
  t = 1..T: `theta_t = theta_{t-1} - alpha_t m_t`, `v_t = b2 v_{t-1} + (1 - b2) g_t o g_t`, `m_{t+1} = b1 m_t +
  (1 - b1) g_{t+1} / max(sqrt(v_t), eps)`. As implemented.
- AdEMAMix, arXiv:2409.03137v2, **page 6, Algorithm 1 and the schedulers (f_alpha), (f_beta3)**: zero initial
  EMAs, `m2` not bias-corrected, `theta = theta - eta (mhat1 + alpha(t) m2) / (sqrt(nuhat) + eps)` (weight decay
  0 here); `T_alpha = T_beta3 = T`, `beta_start = beta1`. As implemented.
- Lion, arXiv:2302.06675v4, **page 24, Algorithm 2** (Appendix A, not reached in round 1): `c_t = b1 m_{t-1} + (1 -
  b1) g_t`, `theta_t = theta_{t-1} - eta_t (sign(c_t) + lambda theta_{t-1})`, `m_t = b2 m_{t-1} + (1 - b2) g_t`,
  `m_0 = 0`. As implemented (lambda = 0: the ridge term is in the objective).

## 3. Checks (numerical)

`python3 adam/tools/cluster.py run -c 4 -t 9 -- python3 work/check_zm.py mushrooms` (22:46, one job):
- `_zm_pub` with `law = "adam"` against `adam.py`, seed 3, 600 updates, `lr = 0.02`: max |W - W_ref| = 0, gradients
  charged 76800 and 76800, every checkpoint gap identical.
- `_zm_tv` with the new switches neutral against `_tas.run_tas` with the `FIXED` of `adam_visit`, seed 3, 600
  updates, `(lr, eps_rel) = (0.4, 1)`: max |W - W_ref| = 0, gradients 76188 and 76188, gaps identical.

`python3 adam/tools/cluster.py run -c 2 -t 9 -- python3 work/check_zm3.py` (22:56, after the last edit of the two
engine copies): `_zm_tad.py` with every added option off against `_tad.py` with `tad_floor`'s switches, both step
forms (`q = 0.4` and `q = 0.9`, `lr = 0.0381`), mushrooms, seed 3, 600 updates: max |dW| = 0, gradients equal, gaps
equal; `_zm_curv.py` with `nest` off and `adan = 0` against `_curv.py` with `adam_curv_psi`'s `FIXED`, `lr = 0.6169`:
max |dW| = 0, gradients 94405 both, matrix passes 2.6402 both, gaps equal.

Same form of check, same result (max |dW| = 0, equal gradients, matrix passes and gaps), seed 3, 600 updates:
`_zm_mf.py` (`adan = 0`) against `_mf_engine.py` with `mf_merge1`'s `FIXED`, mushrooms and rcv1 (`work/check_zm4.py`,
22:58); `_zm_mf2.py` (options off) against `_mf_engine.py`, mushrooms (`work/sweep_la.py`, 23:04); `_zm_mf3.py`
(`xg = 0`) against `_mf_engine.py`, mushrooms (`work/check_zm5.py`, 23:12); `_zm_m3x.py` (`xg = 0`) against
`_mf_engine3.py` with `mf_merge3`'s `FIXED`, mushrooms and shuttle (K = 7: the edge form is exercised;
`work/check_zm6.py`, 23:16). The plain-Adam requirement (A5.1 a) of the strict files is inherited: with `c = 0` they
are `mf_merge1` / `mf_merge3`, whose switch setting `PLAIN` gives `adam.py` (checked by the lineage merge_free, not
re-run by me).

## 4. Table-fed moment laws on `adam_visit` (ten-seed medians of the registered procedure, my private copy)

Command: `python3 adam/bench/drive.py submit --stage A --methods zm_tv_nest,zm_tv_adan,zm_tv_adopt,zm_tv_fc --only
mushrooms,phishing,codrna,ijcnn1,seismic,connect4,rcv1 --max-jobs 7 --cores 8 --minutes 60` (22:47), then
`python3 adam/tools/dev_score.py --methods ...` and `python3 work/paired.py adam_visit <variants>` (per-seed pairs
against the evaluator's cells of `adam_visit`, same reporting seeds 10 to 19; the procedure is deterministic given
the seed, so the evaluator's cell of `adam_visit` is what my copy would give). Figure = median over seeds 10-19 of
passes to 1e-6 (no matrix pass in any of these methods); "l/e/h" = number of seeds where the variant needs fewer /
as many / more passes than `adam_visit`.

| dataset | adam_visit (evaluator) | nest (broad) | l/e/h | adan (broad) | l/e/h | adopt (broad) | l/e/h | fc (strict) | l/e/h |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 17.5 (8/10) | 17 (7/10) | 5/2/3 | 17 (7/10) | 5/2/3 | 19 (6/10) | 0/5/5 | 17.5 (9/10) | 1/9/0 |
| phishing | 12 | 17.5 | 0/1/9 | 21.5 | 0/0/10 | 13.5 | 2/3/5 | 12.5 | 0/9/1 |
| codrna | 4.501 | 4.0 | 9/1/0 | 4.0 | 7/3/0 | 4.75 | 1/7/2 | 4.25 | 7/2/1 |
| ijcnn1 | 4.0 | 4.502 | 0/3/7 | 4.0 | 0/9/1 | 4.0 | 0/9/1 | 3.502 | 2/8/0 |
| seismic | 5.0 | 4.5 | 7/3/0 | 4.5 | 7/3/0 | 5.0 | 0/10/0 | 5.0 | 0/9/1 |
| connect4 | 5.5 | 5.25 | 1/9/0 | 5.25 | 1/9/0 | 5.5 | 1/5/4 | 5.5 | 0/10/0 |
| rcv1 | 6.506 | (running) | | 6.506 | 0/10/0 | 6.506 | 0/10/0 | 6.506 | 0/10/0 |

Reading (numerical, development, seven datasets, one tuning each):
- **The centred table second moment (`fc`, strict) is the only law that is never clearly worse**: lower on codrna
  (4.50 to 4.25, 7 seeds of 10 lower) and ijcnn1 (4.0 to 3.5), equal elsewhere within one seed. It moves codrna
  below its target (4.501). Submitted to the evaluator at 22:55 (`1223-225518_zoo_momentum_zm_tv_fc`).
- **The look-ahead laws (`nest`, `adan`, both broad) behave alike**: half a pass lower on codrna, seismic and (one
  seed) connect4, half a pass lower on mushrooms on 5 seeds of 10 but with 7 of 10 seeds reaching instead of 8;
  **much worse on phishing** (12 to 17.5 and 21.5, every seed but one higher), where `adam_visit` selects a large
  relative eps (16) that makes its step nearly linear in `m`. `nest` is also worse on ijcnn1. Not adopted.
- **ADOPT's ordering** (broad): no gain anywhere, worse on mushrooms, phishing, codrna. Refuted here.
- Not run on `adam_visit` through the driver: AdEMAMix (`ademamix`), AdaBelief on the estimator (`belief`), AMSGrad
  (`vmax`), whose smoke runs on mushrooms (seed 0, 40 passes, `lr` in {0.1, 0.2, 0.4, 0.8}, `eps_rel = 1`;
  `work/check_zm.py`, one run each) did not reach 1e-6 at any `lr`, where `adam_visit` reaches it in 18 to 23
  passes at `lr` 0.1 and 0.2 (AdEMAMix: gap 0.1 to 5 at 40 passes; `belief`: 1.7e-3 at best; `vmax`: 2e-4 at
  best). `vmax` on `adam_visit` had already been refuted on mushrooms by its author
  (paper/adam/notes/v2_design_adam_sparse.md, Section 5.4).
- The targets moved during the run (published methods added by other lineages: at 22:57 mushrooms 13.18, phishing
  12.54, connect4 7.085, `bp_ssn_bns_c20`); none of these variants is below the new mushrooms target.

### 4.1 Evaluator's count of `zm_tv_fc` and a same-configuration check

Evaluator (`dev_score.py --methods zm_tv_fc` in the evaluator's tree, 23:45, 13 cells run): **8 of 13** (phishing
12.5 against the target 12.54, codrna 4.25, ijcnn1 3.502, seismic 5, connect4 5.5, rcv1 6.506, realsim 5.501,
mnist 12.5); mushrooms 17.5 (target 13.18), shuttle, protein, w8a and sensorless not reached; `adam_visit` has 7
(the same without codrna). Selected configurations (`work/paired.py adam_visit zm_tv_fc`): identical on 7 datasets,
including ijcnn1 (so the ijcnn1 gain, 2 seeds lower and 8 equal, is the change itself) and phishing (12.5 against
12.0, one seed higher); different on codrna (`lr` 2.69, `eps_rel` 1 against 5.38, 1.59) and seismic.

Codrna at both configurations (`python3 adam/tools/cluster.py run -c 8 -t 9 -- python3 work/samecfg_fc.py`, 23:45,
seeds 10 to 19, one run each): at `zm_tv_fc`'s configuration `adam_visit` 4.501 and `zm_tv_fc` 4.25 (per seed 1
lower, 9 equal); at `adam_visit`'s configuration 4.501 and 4.501 (2 lower, 7 equal, 1 higher). The figures take only
the values 4.0, 4.501, 5.0, 5.501 (half-pass checkpoints), and the median 4.25 against 4.501 is one seed of ten
moving from 4.501 to 4.0. Status of "the centred table second moment moves codrna below its target": numerical,
**one seed of ten**; the count 8 is by the letter of the protocol and is fragile.

## 5. Moment laws on the matrix design `adam_curv_psi` (ten-seed medians of the registered procedure, my copy)

Files: `zm_curv_nest.py`, `zm_curv_adan.py` (broad), engine `_zm_curv.py` (copy of `_curv.py`, agent
design_adam_curv, with the options `nest` and `adan`; bit-exact with both off, Section 3). Commands:
`python3 adam/bench/drive.py submit --stage A --methods zm_curv_nest,zm_curv_adan --only shuttle,connect4,mushrooms`
(22:51), `... --methods zm_curv_adan --only sensorless,phishing,protein,w8a` (22:55), then `dev_score.py` and
`work/paired.py adam_curv_psi zm_curv_adan,zm_curv_nest` (base: the evaluator's cells). Figure = median over seeds
10-19 of passes + matrix passes to 1e-6.

| dataset | target (22:58) | adam_curv_psi (evaluator) | curv_adan (mine) | l/e/h | curv_nest (mine) | l/e/h |
|---|---|---|---|---|---|---|
| mushrooms | 13.18 | 9.546 | 9.605 | 2/0/8 | fails (5/10 reach; tuned lr 2.93) | 5/0/5 |
| phishing | 12.54 | 7.374 | 7.365 | 8/0/2 | - | |
| shuttle | 74.61 | 14.76 | **11.18** | 9/0/1 | 11.17 | 8/0/2 |
| protein | 32.75 | 13.22 | 13.23 | 3/0/7 | - | |
| w8a | 20.68 | 20.78 (not better) | **16.50** [16.49, 46.7] | 8/0/2 | (running) | |
| connect4 | 7.085 | 4.576 | 4.576 | 3/0/7 | 4.576 | 2/0/8 |
| sensorless | none reaches | 104.6 | 118.1 [74.7, 397.6] | 3/0/7 | (running) | |

At 1e-9 (same runs): w8a 30.48 against 38.59 for `adam_curv_psi` (target 22.07: neither is better), shuttle 15.98
against 27.46. Default track (no tuning): w8a 18.12 against 18.66. Loop seconds on w8a: 8.8 s against 3.1 s in the
evaluator's tree (different nodes, shared machines: not a protocol timing; the matrix passes double, 1.78 to 3.66,
which costs time).

Reading (numerical, development): **Adan's extrapolation of the first moment (the paper's default weight 0.08, no
new constant) takes w8a below its target (20.78 to 16.50, 8 seeds of 10 lower) and lowers shuttle (14.76 to 11.18),
changes the other dense datasets by at most 0.06, and is worse on sensorless (104.6 to 118.1, both above the budget
of 100 in passes + matrix passes).** (Refuted as an effect of the change by the auditor's same-`lr` runs, finding 12 of
paper/adam/notes/v2_audit.md: at equal `lr` w8a 20.78 / 20.78, 17.04 / 16.50, 15.42 / 15.41, shuttle 10.72 / 11.18 and
14.76 / 11.18, base / Adan form; the differences of this table are mostly differences of selected `lr`.) On the leading method `mf_merge1` (lineage merge_free; 12 datasets better,
w8a not), whose matrix branch is `adam_curv_psi`'s, the same change is `zm_mf_adan.py` (engine `_zm_mf.py`, copy of
`_mf_engine.py` with the option `adan` in the matrix branch only; bit-exact with it off on mushrooms and rcv1,
`work/check_zm4.py`, 22:58). Submitted to the evaluator at 22:58 (`1223-225843_zoo_momentum_zm_mf_adan`), label
broad. Why it would help on w8a (heuristic, not checked): `g_t - g_{t-1}` of the table estimator is close to
`H (W_t - W_{t-1})`, so the added term is a curvature-informed look-ahead; with an exponent below one on the
curvature the step is shorter than Newton's along stiff directions and the look-ahead restores part of it.

### 5.1 Why the look-ahead lowers w8a: a larger stable step, not a better step at the same length

Two readings, both numerical (development):
- **Tuning records** (seeds 0 and 1, read from the result files): `adam_curv_psi` on w8a reaches 1e-6 for `lr` up
  to 0.0459 (19.0 passes + matrix passes) and fails from `lr = 0.050`; with Adan's extrapolation the method reaches up
  to `lr = 0.0648` (15.0) and fails from 0.0771; with the Nesterov form the same (16.0 at 0.0648, fails from
  0.0771). The tuner then selects 0.0648. On mushrooms the Nesterov form reaches up to `lr = 1.74` (6.76) where the
  base fails from 0.80; the tuner picks an isolated point at 2.93 (its neighbours 2.07, 2.47 and 3.2 fail on the
  tuning seeds) and 5 of the 10 reporting seeds then fail: the failure of `zm_curv_nest` on mushrooms is a failure
  of the selection on an extended but ragged stable range.
- **Same `lr`** (`work/sweep_la.py`, job of 23:04, `adam_curv_psi`'s selected `lr`, seeds 0 to 3, one run each):
  on w8a the base, the Nesterov form and Adan with weights 0.01 to 0.16 all need 20.78 (one seed of 4 at 21.86 or
  39.1); on shuttle the Nesterov form is the most regular (9.7, 9.7, 10.7, 10.7 against 11.6, 10.7, 9.8, 51.4 for
  the base and 11.6, 41.8, 12.6, 10.7 for Adan 0.08); on sensorless all settings sit at 82 to 90 on most seeds with
  one seed out of four at 97 to 200, no ordering readable from four seeds; on mushrooms Adan's weight 0.01 is worse
  (15.9 on all four seeds), 0.02 to 0.16 give 9.4 to 9.6 on three seeds of four.

~~So the gain on w8a is a gain of stability at large steps~~ **Corrected at 23:44 (refuted as stated):** the wider
stable range holds on the two tuning seeds only. On the ten reporting seeds the base reaches 1e-6 at `lr = 0.0648`
on 10 of 10 seeds (median 17.04, Section 5.4; the auditor found the same for the Adan form, and 15.42 for the base
at 0.0771). The w8a gain is the two-seed tuning choosing a larger `lr` for the variant than for the base, not a
stability the base lacks; what remains of a stabilising effect is a smaller spread at `lr = 0.0648` (worst seed
32.6 with xg against 107.0 for the base, one seed each).

At `lam = 1e-2/n` (stage B, my copy, `python3 adam/bench/drive.py submit --stage B --methods
adam_curv_psi,zm_curv_adan --only w8a,shuttle`, 23:01): shuttle 132.1 (9/10 reach) against 139.7 (9/10) for the
base, both above the budget of 100 in passes + matrix passes (no published method reaches there); **w8a: the Adan
variant is worse, 55.3 (9/10 reach) against 47.7 (10/10) for the base** (no published method reaches 1e-6 on w8a at
`lam = 1e-2/n` either, so both count as better there; the gain of `lam = 1/n` does not carry over).

### 5.2 The strict form: Adam fed by the extrapolated estimator (`zm_mf_xg`, submitted 23:20)

**Derivation (derived, exact up to the first updates and the bias corrections).** NAdam's direction with constant
`mu = beta1`, `mbar_t = beta1 m_t + (1 - beta1) g_t` with `m_t = beta1 m_{t-1} + (1 - beta1) g_t`, satisfies
`mbar_t - beta1 mbar_{t-1} = beta1 (1 - beta1) g_t + (1 - beta1)(g_t - beta1 g_{t-1}) = (1 - beta1) [g_t + beta1 (g_t
- g_{t-1})]`. So the Nesterov form is Adam's first-moment recurrence fed with the extrapolated estimator
`gx_t = g_t + beta1 (g_t - g_{t-1})`, and the step `eta P(Vhat_t) mhat_t` is Adam's. Adan's direction `m_t + (1 - b2)
v_t` is the same form with `c = 1 - b2 = 0.92` and a different smoothing of the differences. Written this way, Adam's
three recurrences of A5.1 survive and only "what g_t is" changes (an extrapolated table estimator, which estimates
the gradient at `W_t + c (W_t - W_{t-1})` to first order): label **strict** (to be confirmed by the auditor: the
question is whether an extrapolated estimator is an admissible `g_t` in the sense of A5.1).

Files: `_zm_mf3.py` (copy of `_mf_engine.py` with the option `xg = c` in the matrix branch; bit-exact with `c = 0`,
`work/check_zm5.py`, 23:12), `zm_mf_xg.py` (`c = beta1 = 0.9`: no new constant) and `zm_mf_xg92.py` (`c = 0.92`,
Adan's default, for comparison). Command: `python3 adam/bench/drive.py submit --stage A --methods
zm_mf_xg,zm_mf_xg92 --only w8a,mushrooms,shuttle,sensorless,phishing` (23:12); `work/paired.py adam_curv_psi ...`
(on these five dense datasets `mf_merge1` is `adam_curv_psi` to the digit: same cells on the scoreboard).

| dataset | mf_merge1 = adam_curv_psi (evaluator) | xg, c = 0.9 (mine) | l/e/h | xg, c = 0.92 (mine) | l/e/h | Adan form (zm_mf_adan, evaluator) |
|---|---|---|---|---|---|---|
| mushrooms | 9.546 | **8.259** | 9/0/1 | 8.261 | 7/0/3 | 9.605 |
| phishing | 7.374 | 7.367 | 8/0/2 | 7.370 | 6/0/4 | 7.365 |
| shuttle | 14.76 | **10.69** | 8/0/2 | 10.71 | 7/0/3 | 11.18 |
| w8a | 20.78 (not better) | **16.50** | 9/0/1 | 15.41 | 9/0/1 | 16.50 |
| sensorless | 104.6 (above budget) | **89.69** (within budget) | 7/0/3 | 97.04 | 8/0/2 | 118.1 |

Reading (numerical, development, ten-seed medians of the registered procedure, one tuning each): **the strict form
with `c = beta1` is at least as good as the broad Adan form on all five datasets and better on mushrooms, shuttle and
sensorless**; it keeps the w8a gain (below the target 20.68) and brings sensorless within the budget. It does not
show the mushrooms failure of the Nesterov form `zm_curv_nest` (selected `lr` 0.87 here, a regular point of the
tuning scan; why the two numerically close iterations select so differently was not examined). Submitted to the
evaluator at 23:20 (`1223-232023_zoo_momentum_zm_mf_xg`), label strict. The same change on `mf_merge3` (lineage
merge_free, the edge form of the curvature for K > 2; 13 datasets better at 23:14) is `zm_m3_xg.py` (engine
`_zm_m3x.py`, bit-exact with `c = 0` on mushrooms and shuttle, `work/check_zm6.py`, 23:16). Command: `python3
adam/bench/drive.py submit --stage A --methods zm_m3_xg --only w8a,shuttle,sensorless,mushrooms,protein,connect4`
(23:17), `work/paired.py mf_merge3 zm_m3_xg` (base: the evaluator's cells of `mf_merge3`):

| dataset | mf_merge3 (evaluator) | zm_m3_xg (mine) | l/e/h |
|---|---|---|---|
| mushrooms | 9.546 | **8.259** | 9/0/1 |
| connect4 | 4.176 | 3.905 | 4/0/6 |
| sensorless | 16.12 | 14.37 | 5/0/5 |
| protein | 13.22 | 13.22 | 4/0/6 |
| shuttle | **5.994** | 7.032 | 3/0/7 |
| w8a | **15.42** | 17.04 | 2/0/8 |

On this base the extrapolation is **not additive**: `mf_merge3` already runs w8a at `lr = 0.0771` (its own changes
of the curvature sampling keep it stable there; for K = 2 the edge form itself is not active, so it is another of
its options: not examined), and the extrapolation selects 0.0648 and loses 1.6 passes; it loses shuttle by 1.0 and
gains mushrooms (1.3), sensorless (1.7) and connect4 (0.3 in median, 4 seeds of 10 lower). Submitted to the evaluator
at 23:23 (`1223-232332_zoo_momentum_zm_m3_xg`) so that the integrators have the full table before deciding.

How much of this is the selection (numerical, tuning records): on the tuning seeds 0 and 1 the two methods are
level on w8a (15.0 passes + matrix passes for both, at `lr` 0.0648 for `zm_m3_xg` and 0.0771 for `mf_merge3`;
`zm_m3_xg` needs 17.0 at 0.0771) and `zm_m3_xg` is ahead on shuttle (4.0 against 4.75); the reporting seeds reverse
both (w8a 17.04 against 15.42, shuttle 7.03 against 5.99, shuttle's range over the seeds being [4.4, 31.8]). The
differences on `mf_merge3` are of the size of the tuning-to-reporting variability of the procedure; they are not a
property I can state. On `mf_merge1` the gains (w8a, shuttle, mushrooms, sensorless) hold on 7 to 9 seeds of 10
(but see Section 5.4: most of them are the selected `lr`).

Selected `lr` (read from the result files: the evaluator's for `mf_merge3`, mine for `zm_m3_xg`): equal on connect4
(0.0229), sensorless (0.218) and shuttle (1.234), so on these three datasets the differences are the change itself at
the same configuration, and their per-seed pairs are split (connect4 4 lower / 6 higher, sensorless 5/5, shuttle
3/7): no consistent effect; different on mushrooms (0.617 against 0.872, the same pair as for `mf_merge1`, where the
change at equal `lr` gives per seed 5/5) and w8a (0.0771 against 0.0648).

Evaluator's cells of `zm_m3_xg` (its tree, 23:52, 10 of 13 run, 10 better; sensorless and two others pending):
shuttle 7.032 as mine, but **w8a 16.5 where my copy has 17.04**, with the same selected `lr` (0.0648) and the same
tuning score (15.0016), and 12 configurations reaching in its tuning records against 13 in mine. The two runs are
not bit-identical on w8a (different nodes; the cause was not examined): a w8a cell near the edge of stability can
move by half a pass between two executions of the same procedure, which is the size of several differences
discussed in this section.

### 5.3 Stage B (`lam = 1e-2/n`) of the strict form: the w8a gain reverses

Commands: `python3 adam/bench/drive.py submit --stage B --methods ... --only mushrooms,phishing,shuttle,w8a` (my
copy, jobs ending 23:23 to 23:26; `adam_curv_psi` run alongside on mushrooms and phishing), `python3
adam/tools/dev_score.py --methods zm_mf_xg,adam_curv_psi,zm_curv_adan --lam ill`. Base: `mf_merge1` in the private
copy of merge_free (`dev_score.py --methods mf_merge1 --lam ill`) on mushrooms, phishing and w8a, where my copy's
`adam_curv_psi` gives the same three figures to the digit; on shuttle `mf_merge1` was not run at stage B, so the base
is `adam_curv_psi` in my copy (equal to `mf_merge1` there at stage A, not checked at stage B). Ten-seed medians of passes + matrix passes to 1e-6,
[range over the reaching seeds], reach count; tuning records (seeds 0 and 1) read from the result files:

| dataset | base | zm_mf_xg | selected `lr` base / xg | `configurations_reaching_target` of the tuning records, base / xg (of 24) |
|---|---|---|---|---|
| mushrooms | 13.51 [12.38, 29.96] 10/10 | 13.50 [12.4, 77.94] 10/10 | 1.47 / 4.15 | 18 / 11 |
| phishing | **9.143** [7.374, 10.8] 10/10 | 9.799 [8.552, 10.81] 10/10 | 0.0917 / 0.0917 | 18 / 20 |
| shuttle | 139.7 [130.2, 177] 9/10 | **132.9** [94.13, 156.6] 9/10 | 0.130 / 0.183 | 3 / 3 |
| w8a | **47.7** [46.69, 86.49] 10/10 | 55.31 [55.3, 61.72] 9/10 | 0.0545 / 0.0459 | 5 / 3 |

Reading (numerical, development, one tuning each): at `lam = 1e-2/n` the extrapolated estimator **loses w8a by 7.6
and phishing by 0.66**, is level on mushrooms and lowers shuttle by 6.8 (both figures above the budget of 100). No
published method reaches 1e-6 on shuttle or w8a there, and the targets of mushrooms and phishing are 20, so all four
cells still count as better; the point is the comparison with the base. On w8a the mechanism of Section 5.1 is
**reversed**: at `lam = 1/n` the extrapolation widened the stable range of `lr` on the tuning seeds (the base fails
there from 0.050, xg runs to 0.0648; on the reporting seeds the base runs at 0.0648 too, Section 5.4), at `lam =
1e-2/n` it narrows it (field `configurations_reaching_target` of the tuning records: 5 of 24 for the base, 3 for xg)
and the tuner selects a smaller `lr`. The broad Adan form behaves the same (55.3, 9/10, `lr` 0.0459, 4
configurations reaching). Why the stiffer problem (smaller ridge, larger condition number) turns the look-ahead
from stabilising to destabilising is not examined (open). On phishing both select the same `lr` and the tuning
seeds favour xg (7.55 against 7.80), the reporting seeds do not: a 0.66 difference of the size of the
tuning-to-reporting variability.

**Same `lr` at stage B** (`python3 adam/tools/cluster.py submit -c 12 -t 25 -- python3 work/samelr.py
w8a,shuttle,mushrooms ill`, 23:47; reporting seeds 10 to 19, one run each; medians, reach):

| dataset | `lr` | mf_merge1 | zm_mf_xg |
|---|---|---|---|
| w8a | 0.0545 (base's) | 47.7, 10/10 | 47.7, 8/10 |
| w8a | 0.0459 (xg's) | 55.3, 9/10 | 55.31, 9/10 |
| shuttle | 0.130 (base's) | 139.7, 9/10 | 132.1, 9/10 |
| shuttle | 0.183 (xg's) | 147.9, 6/10 | 132.9, 9/10 |
| mushrooms | 1.47 (base's) | 13.51, 10/10 | 13.55, 10/10 |
| mushrooms | 4.15 (xg's) | 61.4, 8/10 | 13.50, 10/10 |

So the stage B loss on w8a is **also the selected `lr`**: at equal `lr` the medians are equal (47.7 / 47.7, 55.3 /
55.31); xg's tuning avoided 0.0545 because the change makes 2 seeds of 10 fail there (1 on the tuning seeds is
enough). On shuttle the change lowers the median at both `lr` (139.7 to 132.1, 147.9 to 132.9) and keeps 9 seeds of
10 reaching at the larger `lr` where the base keeps 6; on mushrooms it is level at the base's `lr` and removes the
failures at the larger one (61.4 with 2 failures against 13.50 with none). The `mf_merge1` cell at 0.130 on shuttle
(139.7) equals `adam_curv_psi`'s stage B cell, which checks the base used in the table above.

The same on `mf_merge3` (`python3 adam/bench/drive.py submit --stage B --methods zm_m3_xg --only
shuttle,sensorless,seismic`, 23:29, my copy; base: `mf_merge3` in the private copy of merge_free, `dev_score.py
--methods mf_merge3 --lam ill`):

| dataset | mf_merge3 | zm_m3_xg | selected `lr` base / xg | configurations reaching, base / xg |
|---|---|---|---|---|
| shuttle | 88.42 [70.97, 102.7] 7/10 | 88.40 [83.66, 100.6] **10/10** | 0.130 / 0.109 | 1 / 2 |
| seismic | 5.317 [5.315, 5.319] 10/10 | 5.314 [4.825, 5.831] 10/10 | 0.109 / 0.154 | 15 / 16 |
| sensorless | **93.97** [92.89, 93.98] 7/10 | fails (5/10 reach) | 0.218 / 0.308 | 2 / 3 |

On sensorless the tuner selects a larger `lr` for xg (tuning-seed score 59.0 against 83.5) and half of the reporting
seeds then fail: the ragged-selection failure already seen for `zm_curv_nest` on mushrooms (Section 5.1). Shuttle and
seismic are level in median (xg reaches on 10 seeds of shuttle instead of 7).

**Is a milder look-ahead a remedy? No** (numerical, development; file `zm_mf_xg5.py`, `c = 0.5`, not submitted;
`python3 adam/bench/drive.py submit --stage A --methods zm_mf_xg5 --only w8a,shuttle,mushrooms,sensorless,phishing`
and `--stage B ... --only w8a,phishing`, 23:34 to 23:41, my copy; `work/paired.py adam_curv_psi zm_mf_xg5`). Stage A,
ten-seed medians against `mf_merge1` (= `adam_curv_psi` on these datasets): mushrooms 9.58 (9.55; 4 seeds of 10
lower), phishing 7.36 (7.37), shuttle 11.65 (14.76), sensorless 82.2 (104.6), **w8a 41.83, 9/10 reach (20.78; 9
seeds of 10 higher; the tuner selects `lr = 0.0771`, an isolated stable point of the tuning seeds)**. Stage B: w8a
55.31 (9/10; base 47.7), phishing 9.136 (base 9.143). The stage B loss on w8a is the same as with `c = 0.9`, and the
stage A gain on w8a is gone. The choice `c = beta1` was made from the derivation, before these runs; this sensitivity
check was made on the reporting seeds and is not a selection.

### 5.4 Same step length: what the change does by itself (`work/samelr.py`)

The auditor showed (paper/adam/notes/v2_audit.md, finding 12) that the gains credited to Adan's extrapolation in
`zm_mf_adan` are differences of the selected `lr`. Same check for the strict form: `python3 adam/tools/cluster.py
submit -c 12 -t 25 -- python3 work/samelr.py mushrooms,shuttle,w8a` and `... sensorless` (23:42, two jobs):
`mf_merge1` and `zm_mf_xg`, each at both selected `lr` (the evaluator's result files), reporting seeds 10 to 19, one
run each, passes + matrix passes to 1e-6, 100 passes. Medians; "l/e/h" = seeds where xg is lower / equal to 0.01 /
higher than the base at the same `lr`.

| dataset | `lr` | mf_merge1 | zm_mf_xg | l/e/h |
|---|---|---|---|---|
| mushrooms | 0.617 (base's) | 9.545 | 8.874 | 5/0/5 |
| mushrooms | 0.872 (xg's) | 8.854 | 8.259 | 5/0/5 |
| shuttle | 1.234 (base's) | 14.76 | 12.62 | 8/0/2 |
| shuttle | 1.037 (xg's) | 11.19 | 10.69 | 7/1/2 |
| sensorless | 0.259 (base's) | 104.6 | 89.54 | 6/1/3 |
| sensorless | 0.308 (xg's) | 85.92 | 89.69 | 6/0/4 |
| w8a | 0.0459 (base's) | 20.78 | 20.78 | 1/8/1 |
| w8a | 0.0648 (xg's) | 17.04 | 16.50 | 3/4/3 |
| ijcnn1 | 0.0545 (base's) | 3.283 | 2.763 | 3/6/1 |
| ijcnn1 | 0.0500 (xg's) | 2.763 | 2.762 | 2/7/1 |
| phishing | 0.0917 (base's) | 7.373 | 7.369 | 5/4/1 |
| phishing | 0.0771 (xg's) | 7.369 | 7.367 | 5/3/2 |
| protein | 0.0162 (base's) | 13.22 | 13.23 | 1/4/5 |
| protein | 0.0193 (xg's) | 13.23 | 13.22 | 3/4/3 |
| connect4 | 0.0229 (base's) | 4.575 | 4.283 | 3/5/2 |
| connect4 | 0.0386 (xg's) | 4.577 | 4.576 | 0/10/0 |

All 320 runs reach 1e-6 (10/10 in every cell; the last four datasets: `python3 adam/tools/cluster.py submit -c 12
-t 25 -- python3 work/samelr.py ijcnn1,phishing,protein,connect4`, 23:45). The cells at the selected `lr` reproduce
the evaluator's medians to the printed digits (9.545, 8.259, 14.76, 10.69, 104.6, 89.69, 20.78, 16.50, 3.283, 2.762,
7.373, 7.367, 13.22, 13.22, 4.576; connect4's base prints 4.575 here against 4.576 in `dev_score.py`, a rounding of
the same median, not checked further), so the runs are the registered ones. On ijcnn1 and connect4 the figures take
two values (2.76 or 3.28; 3.99 or 4.58), and a median moves by one seed. The per-seed values are compared after
rounding to 0.01, so a difference of 0.01 (phishing 7.36 against 7.37) counts as lower or higher.

Reading (numerical, ten seeds, one run each). Of the headline differences between the two tuned cells, the part
due to `lr` and the part due to the change are, at xg's `lr`: w8a 20.78 to 16.50 = 3.74 (lr) + 0.54 (change, per
seed 3/4/3: not distinguishable from zero); shuttle 14.76 to 10.69 = 3.57 + 0.50 (7 of 10 seeds lower); mushrooms
9.55 to 8.26 = 0.69 + 0.60 (5/5 per seed); sensorless 104.6 to 89.7 = 18.7 + (-3.8). **The only consistent effect of
the change is on shuttle** (lower on 8 and 7 seeds of 10 at the two `lr`); ijcnn1's 3.28 to 2.76 is the `lr` alone
(the base at xg's `lr` gives 2.763); phishing and protein are level; **the count gain on w8a is a selection
effect** (the base at xg's `lr` is at 17.04, also below the target 20.68; its two-seed tuning picks 0.0459 because its
tuning runs at the larger values fail, Section 5.1). Status of the claim "the extrapolated estimator lowers w8a below its
target": **refuted as a property of the change**; it is a property of the registered procedure applied to the two
files.

What the change does do (numerical, same runs, small counts): it **removes outlier seeds at the larger `lr`**. At
xg's `lr` the worst seed and the mean over the ten seeds are, base against xg: mushrooms 24.2 / 10.86 against 9.6 /
8.58 (seeds above 1.5 times the median: 2 against 0), shuttle 66.3 / 18.1 against 36.1 / 13.3 (3 against 1), w8a
107.0 / 26.1 against 32.6 / 18.4 (1 against 1), sensorless 200.3 / 110.2 against 180.6 / 95.7 (3 against 1). At the
base's (smaller) `lr` the tails are alike except shuttle (worst 92.9 against 45.7). So the stabilising reading of
Section 5.1 survives in this weaker form: fewer bad seeds at large step lengths, which the mean shows and the median
(the figure of the count) hardly does. Ten seeds give 0 to 3 outliers per cell: this is an indication, not a
measured rate.

A third same-configuration view comes free from the evaluator's **default track** (both files share `mf_merge1`'s
default rule, so the same `lr` on each dataset; ten-seed medians, `dev_score.py --methods zm_mf_xg,mf_merge1` in the
evaluator's tree): xg against base, w8a 17.58 against 18.66, protein 24.05 against 26.76, sensorless 248.9 against
241.8, mushrooms 31.46 against 31.42, phishing 10.81 against 10.82, shuttle 56.73 against 56.76, the seven others
equal. Small gains on w8a and protein, a small loss on sensorless, nothing on shuttle at this `lr`: consistent with
the reading above (no large effect of the change at a fixed `lr`).

## 6. Moment laws on `tad_floor` (ten-seed medians of the registered procedure, my copy)

Files: `zm_tad_nest.py`, `zm_tad_adan.py` (broad), `zm_tad_belief.py`, `zm_tad_vmax.py` (strict); engine
`_zm_tad.py` (copy of `_tad.py`, agent design_adam_diag, with the options `nest`, `belief`, `vmax`, `adan`;
bit-exact with all off, Section 3). Command: `python3 adam/bench/drive.py submit --stage A --methods
zm_tad_nest,zm_tad_belief,zm_tad_vmax,zm_tad_adan --only mushrooms,shuttle,ijcnn1` (22:56); `work/paired.py
tad_floor ...` against the evaluator's cells of `tad_floor`. Figure = median over seeds 10-19 of passes to 1e-6.

| dataset | tad_floor (evaluator) | nest | l/e/h | adan | l/e/h | belief | l/e/h | vmax | l/e/h |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 4.013 | 4.005 | 9/0/1 | 5.508 | 1/0/9 | 4.258 | 6/0/4 | fails | 0/0/10 |
| ijcnn1 | 4.502 | 5.000 | 4/0/6 | 4.002 | 7/0/3 | 5.501 | 1/1/8 | 4.502 | 6/1/3 |
| shuttle | 17.50 | 26.00 | 0/0/10 | 19.00 | 0/0/10 | 20.00 | 0/0/10 | fails | 0/0/10 |

Reading (numerical, development): on `tad_floor` (beta1 = beta2 = 0.7, gated cooldown) **no published moment law
helps**: each loses shuttle (17.5 to 19-26, or fails) and at least one other dataset; AMSGrad's maximum fails on
mushrooms and shuttle (the step can no longer grow when the second moment shrinks, as found for `adam_visit` by its
author). Paired runs at `tad_floor`'s selected configurations on seeds 0 and 1 (`work/check_zm2.py`, 22:50) had
already shown the Nesterov form losing shuttle (17/18 to 27/27) and w8a (17/17 to 23/19). Not run: w8a, realsim,
mnist, connect4 with the four laws (the shuttle and mushrooms losses decided).

## 7. The published variants on minibatch gradients (task (a))

### 7.1 Where each stops: the gap at 100 passes (one run per value, seed 0)

Command: `python3 adam/tools/cluster.py submit -c 16 -t 45 -- python3 work/floors.py <datasets>` (two jobs, 22:50),
summarised by `python3 work/floor_table.py last` (reads the logs). For each law and dataset, five runs of seed 0
(a seed below 10, not a tuning seed of the procedure) with `lr_0 = lr_adam * {1/16, 1/4, 1, 4, 16}` (`lr_adam`: the
stored tuned `lr_0` of `adam.py` on that dataset; Lion: `lr_adam/10` times the same factors), full budget of 100
passes without stopping, the protocol's schedule `lr_0/(1 + t/t_0)`. Entry: the smallest gap at 100 passes over the
five values ("div": every value diverged). Kind: one run per value; the five-value grid is coarse (ratio 4).

| dataset | adam | nadam | amsgrad | adabelief | adan | adopt | ademamix | lion |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 1.6e-05 | 7.2e-06 | 1.2e-03 | 8.7e-06 | 4.0e-06 | div | 9.8e-05 | 3.5e-06 |
| phishing | 4.8e-04 | 3.2e-04 | 4.3e-04 | 5.1e-04 | 1.6e-04 | div | 1.7e-03 | 2.4e-04 |
| codrna | 2.1e-05 | 6.2e-05 | 5.2e-05 | 2.0e-05 | 1.0e-04 | 5.1e-04 | 2.3e-05 | 2.4e-05 |
| shuttle | 3.2e-04 | 5.5e-04 | 4.8e-04 | 3.0e-04 | 6.0e-04 | 7.3e-03 | 2.4e-04 | 7.3e-04 |
| ijcnn1 | 1.4e-04 | 1.5e-04 | 9.6e-05 | 1.0e-04 | 6.7e-05 | 3.9e-04 | 9.9e-05 | 1.1e-04 |
| protein | 1.1e-03 | 1.1e-03 | 1.1e-03 | 1.2e-03 | 1.4e-03 | 8.4e+00 | 3.2e-03 | 1.9e-03 |
| w8a | 2.1e-04 | 2.2e-04 | 2.2e-04 | 3.3e-04 | 9.8e-04 | div | 4.8e-04 | 5.3e-04 |
| seismic | 7.0e-04 | 5.3e-04 | 6.3e-04 | 7.1e-04 | 8.1e-04 | 3.5e-02 | 6.8e-04 | 8.0e-04 |
| connect4 | 1.2e-04 | 1.2e-04 | 1.1e-04 | 1.3e-04 | 2.3e-04 | div | 1.7e-04 | 3.7e-04 |
| sensorless | 1.2e-03 | 1.2e-03 | 2.5e-03 | 1.4e-03 | 3.6e-03 | 1.4e-01 | 9.5e-04 | 2.2e-03 |
| rcv1 | 4.4e-04 | 4.6e-04 | 3.4e-04 | 2.3e-04 | 2.4e-03 | div | 1.2e-03 | 2.2e-03 |
| realsim | 3.1e-04 | 3.0e-04 | 1.6e-04 | 1.5e-04 | 3.8e-03 | 1.1e+00 | 3.4e-04 | 2.3e-03 |
| mnist | 5.9e-04 | 5.9e-04 | 5.5e-04 | 6.9e-04 | 9.7e-04 | 3.0e+00 | 6.4e-04 | 1.4e-03 |

**No published variant reaches 1e-6 within 100 passes on any of the 13 datasets** (numerical, one seed, coarse
grid): every one stops between 3.5e-6 (Lion on mushrooms) and 3.6e-3, the level set by the minibatch noise and the
decay of the schedule; none changes the order of magnitude of Adam's floor except ADOPT, which diverges or stalls.
The evaluator's registered runs agree at 1e-6: `zm_adabelief` reaches 1e-6 on 0 of 13 datasets (feedback of
22:55); the six others were still being measured at 23:05.

**ADOPT with its recommended eps = 1e-6 diverges at every `lr_0` on mushrooms, phishing, w8a, connect4, rcv1**
(numerical; derived cause): ADOPT takes `v_0 = g_0 o g_0` from one minibatch; a feature absent from that batch has
`v_0 = 0` exactly, so its first normalised gradient is `g/eps = 1e6 g` (Algorithm 1 of the paper, as written). On
the dense continuous datasets (codrna, ijcnn1) it runs but is slower than Adam.

**Clipped ADOPT** (Algorithm 2 of the same paper, clip `c_t = t^(1/4)`, the setting Table 5 recommends; file
`zm_adopt_clip.py`, self-contained, submitted 23:25 as `1223-232538_zoo_momentum_zm_adopt_clip`): the clip bounds the
first step and removes the divergence, but the method is slow. One run per value, seed 0, 100 passes, the same five
`lr_0` values (`python3 adam/tools/cluster.py run -c 8 -t 9 -- python3 work/smoke_adopt_clip.py
mushrooms,phishing,w8a,connect4`, 23:24): smallest gap at 100 passes 8.0e-4 (mushrooms), 1.1e-3 (phishing), 1.35e-3
(w8a), 1.9e-4 (connect4); fewest passes to 1e-3: 27, 44, not reached, 29.

### 7.2 Passes to 1e-3

One run per value (same runs, `python3 work/floor_table.py p3`), fewest passes to 1e-3 over the five values:

| dataset | adam | nadam | amsgrad | adabelief | adan | adopt | ademamix | lion |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 5.5 | 4.0 | none | 6.0 | 16.0 | none | 63.0 | 17.0 |
| phishing | 21.0 | 21.0 | 14.0 | 22.0 | 9.0 | none | 66.0 | 40.0 |
| codrna | 3.0 | 2.5 | 3.0 | 4.0 | 2.0 | 3.0 | 3.0 | 3.5 |
| shuttle | 28.0 | 19.0 | 36.0 | 20.0 | 28.0 | none | 28.0 | 30.0 |
| ijcnn1 | 5.0 | 5.0 | 5.0 | 5.0 | 3.5 | 9.0 | 5.0 | 6.5 |
| protein | none | none | none | none | none | none | none | none |
| w8a | 19.0 | 18.0 | 17.0 | 25.0 | 93.0 | none | 25.0 | 39.0 |
| seismic | 48.0 | 42.0 | 42.0 | 48.0 | 61.0 | none | 48.0 | 61.0 |
| connect4 | 10.0 | 10.0 | 10.0 | 10.0 | 18.0 | none | 17.0 | 25.0 |
| sensorless | 89.0 | 95.0 | none | none | none | none | 72.0 | none |
| rcv1 | 46.0 | 46.0 | 39.0 | 27.0 | none | none | none | none |
| realsim | 23.0 | 23.0 | 18.0 | 16.0 | none | none | 41.0 | none |
| mnist | 39.0 | 39.0 | 35.0 | 46.0 | 67.0 | none | 65.0 | none |

The figures that count are the evaluator's ten-seed medians of the registered procedure (tuned `lr_0`, `targets:
[1e-3]`), tabulated by `python3 work/pub_1e3.py <repository root>` (reads the evaluator's tree and the stored cells):
see Section 7.3.

### 7.3 The evaluator's ten-seed medians at 1e-3 (registered procedure, `targets: [1e-3]`)

`python3 work/pub_1e3.py <repository root>` at 23:09 (reads the evaluator's cells of `zm_*` and the stored cells of
the repository; "best pub" = smallest ten-seed median of passes to 1e-3 among the stored cells of role `published`
reached by at least 6 seeds; `fk/10` = fewer than six seeds reach; `*` = below the best published figure):

| dataset | best published | adam.py | nadam | amsgrad | adabelief | adan | adopt | ademamix | lion |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 6.26 (adam) | 6.26 | **2.51*** | 91.01 | 7.01 | 14.01 | f0/10 | f0/10 | 17.00 |
| phishing | 5.51 (sketchysaga_nys) | 17.51 | 13.00 | 9.01 | 14.00 | 11.01 | f0/10 | 88.51 | 16.51 |
| codrna | 1.50 (sketchysaga_ssn) | 3.75 | 3.00 | 3.00 | 3.50 | 3.00 | 4.75 | 4.25 | 2.75 |
| shuttle | 12.00 (nus_saga) | 26.50 | 21.50 | 31.50 | 26.00 | 37.00 | f0/10 | 26.00 | 34.50 |
| ijcnn1 | 2.50 (sketchysaga_ssn) | 6.00 | 4.50 | 3.75 | 5.00 | 4.25 | 13.50 | 5.25 | 6.00 |
| protein | 9.00 (cov_saga) | f | f0/10 | f0/10 | f0/10 | f1/10 | f0/10 | f0/10 | f0/10 |
| w8a | 11.50 (nus_saga) | 21.00 | 20.50 | 21.50 | 26.00 | 66.00 | f0/10 | 21.00 | 36.50 |
| seismic | 4.50 (sketchysaga_nys) | 45.50 | 50.00 | 42.50 | 45.00 | 42.50 | f0/10 | 39.00 | 53.50 |
| connect4 | 3.50 (cov_saga) | 10.00 | 9.00 | 7.00 | 10.00 | 10.00 | f0/10 | 10.50 | 13.50 |
| sensorless | 22.00 (nus_saga) | f | 88.00 | f0/10 | f0/10 | f0/10 | f0/10 | 62.50 | f0/10 |
| rcv1 | 4.00 (sketchysaga_nys) | 47.00 | 48.00 | 33.00 | 26.00 | f0/10 | f0/10 | f0/10 | f0/10 |
| realsim | 3.00 (sketchysaga_nys) | 22.00 | 22.50 | 18.00 | 16.00 | f0/10 | f0/10 | 26.00 | f0/10 |
| mnist | 5.50 (sketchysaga_ssn) | 42.50 | 42.50 | 39.50 | 44.50 | 50.50 | f0/10 | 41.00 | f0/10 |

Count at 1e-3 against the best published figure (evaluator, label published): NAdam 1 of 13 (mushrooms, 2.51
against 6.26 for `adam.py`: it lowers the 1e-3 target there), every other variant 0. Against `adam.py` alone the
variants are mostly level or slower, with AMSGrad and AdaBelief faster on the sparse datasets (rcv1 33 and 26
against 47; realsim 18 and 16 against 22) and AMSGrad on connect4 (7 against 10). At 1e-6 no variant reaches on any
dataset (evaluator's feedback files of the submissions; Section 7.1 for where they stop). The ADOPT and AdEMAMix
cells were read while their feedback was not yet written (state "claimed"): a cell may still change.

## 8. Which moment law to adopt (paragraph for the integrators)

**Round 2 (00:26, 24 Dec).** On the leading method (`ms_adam_one_v2`, and equally `ms_adam_one_v3`): keep its
matrix-shape moment laws (`beta1 = 0.9`, `beta2 = 0.5` per feed, no look-ahead): no constant or adaptive law of
`beta2` and no first-moment change tried beats them on more than two of the ten dense datasets (Sections 9.3, 9.8).
In the diagonal shape adopt the look-ahead `xg_diag = beta1` (`zm_one_xgd`): it lowers mnist from 12 to 11 passes
and from 24 to 20 to 1e-9 (my registered procedure; ten of ten reporting seeds lower at the selected step), leaves
rcv1 and realsim unchanged, costs one `K x d` array and nothing charged, and is MARS-approx's momentum (Section 9.10).
Check b = 16 before relying on it there (Section 9.9). The round-1 paragraph follows.


Keep Adam's moment laws as they are in the leading methods: no published variant gives a gain in the count that
survives a same-configuration comparison, and the effects that do survive are small. The best candidate, the **extrapolated table estimator** on the matrix
(curvature-fed) designs (`gx_t = g_t + beta1 (g_t - g_{t-1})` fed to Adam's first moment, nothing charged, one extra
`K x d` array; NAdam with constant `mu = beta1` rewritten inside Adam's recurrences, so the label stays **strict**),
gives `zm_mf_xg` 13 of 13 by the evaluator's cells where `mf_merge1` has 12, but the gain on w8a that makes the
difference is the `lr` the two-seed tuning selects (at the same `lr` the two methods differ by 0.54 passes, per seed
3 lower / 4 equal / 3 higher), and the only consistent effects of the change are on shuttle (about 0.5 to 2 passes, 7
or 8 seeds of 10 lower) and fewer outlier seeds at the larger step length (worst seed and mean lower on mushrooms,
shuttle, w8a, sensorless; 0 to 3 outliers per cell, Section 5.4). Its tuned cells lose w8a and phishing at `lam = 1e-2/n` (w8a: again the selected `lr`; at equal `lr` the
medians are equal and the change makes 2 seeds of 10 fail at the larger `lr`), and it is not additive on `mf_merge3`. Adopt it
only if the integrators want the w8a cell of `mf_merge1`'s registered procedure and accept that this is a selection
effect; a better remedy for the w8a cell is a less ragged tuning of `lr` on the base, which is the auditor's point.
Adan's extrapolation (broad) is the same idea with another smoothing and gives equal or worse figures. On the
diagonal table-fed designs do not adopt a look-ahead (phishing loses 5.5 to 9.5 passes on `adam_visit`, shuttle 1.5
to 8.5 on `tad_floor`); the only law that helps there without losing a counted dataset is the strict **centred table second moment**
(`S_t` = per-sample variance instead of second moment: `zm_tv_fc`, evaluator 8 of 13 against 7 for `adam_visit`,
half a pass on ijcnn1 at the same configuration; on codrna, the cell that moves the count, the selected
configurations differ and the move rests on one seed of ten: Section 4.1). Do not adopt AMSGrad's maximum (the step must be able to
grow as the table second moment shrinks: fails on mushrooms and shuttle), ADOPT's ordering (no gain; on minibatch
gradients it diverges on sparse or binary features), AdEMAMix's slow average (unstable at the step lengths these
methods use), or AdaBelief's second moment on the estimator (loses on `adam_visit` and `tad_floor`).

## 9. Round 2: moment laws on the leading method `ms_adam_one_v2`

All figures of this section are development results (A4.2) on the design seeds 0 to 3 (below 10), one run per
seed, each run stopped at a gap of 1e-9 or after 100 passes, the figure being passes + matrix passes at the first
checkpoint at or below 1e-3, 1e-6, 1e-9 ("inf": not reached in 100 passes); a median is over the four seeds. The
step is the `lr` that the evaluator's registered tuning selected for `ms_adam_one_v2` on that dataset (its cells,
lam main). These are paired one-run comparisons, not registered figures. Scripts: `work/diag_tail.py`,
`work/zm_sweep.py` (copies in `adam/dev2/zoo_momentum/`), run on the cluster from the root of the private copy.

### 9.1 Engine and checks

`_zm_one.py` is `_ms_one_v2.py` (lineage merge_strict, the engine of `ms_adam_one_v2`) with four switches, all
neutral by default (search "ZM:" in the file): `xg` and `xg_diag` (the first moment fed with `g_t + c (g_t -
g_{t-1})` in the matrix or the diagonal shape: NAdam's look-ahead with constant `mu = c`, as in round 1), the
value `"fisher_c"` of `second_diag` (the table statistic of the diagonal shape centred: per-sample variance instead
of second moment, AdaBelief's centring), and `v_law` (the law of `beta2` per feed of the matrix second moment:
`"ema"` constant, `"kalman"`, `"uniform"`; docstring). `zm_one_dev.py` is `ms_adam_one_v2.py` on this engine
(development file, not submitted).

Check (`python3 adam/tools/cluster.py run -c 5 -t 9 -- python3 work/check_one.py`, 00:00): `_zm_one.run_one` with
the FIXED of `ms_adam_one_v2` against `_ms_one_v2.run_one`, seeds 3 and 11: mushrooms (600 updates) and shuttle
(400; matrix shapes), rcv1 and mnist (300; diagonal shape): max |dW| = 0, charged gradients and matrix passes equal,
every recorded gap equal. Plain Adam: `_zm_one.run_one` with `_zm_one.ADAM` against `adam.py` (mushrooms, seed 10,
lr 1e-3, 190 updates): max |dW| = 2.8e-17, gaps equal (the auditor's figure for `_ms_one_v2`).

### 9.2 What sets the tail of the leader (`work/diag_tail.py w8a,connect4,mnist`, job of 23:56)

| dataset | configuration | 1e-6 | 1e-9 | per seed (1e-6/1e-9) |
|---|---|---|---|---|
| w8a | leader (`lr` 0.0771) | 16.49 | 30.48 | 15.42/29.40, 17.57/28.35, 15.41/31.55, 88.65/inf |
| w8a | `beta1` = 0 | 18.64 | 33.74 | 15.42/26.19, 15.41/38.09, 42.33/46.67, 21.86/29.39 |
| w8a | `beta2` 0.8 per feed | 27.28 | 41.8 | all four seeds 27.3 to 29.4 |
| w8a | `beta2` 0.95 | 67.1 | 91.86 | |
| w8a | twice the curvature rows | 17.66 | 33.55 | |
| w8a | feeds at least every 1/4 pass (not 1/2) | 15.16 | 29.43 | 18.56/31.16, 15.16/27.71, 15.15/34.57, 13.99/27.71 |
| w8a | `lr` x1.41 / x2 | inf / inf | | 3 of 4 seeds fail / 4 of 4 |
| connect4 | leader (`lr` 0.0229) | 4.173 | 11.28 | 3.62/10.18, 4.17/12.38, 4.18/12.39, 4.18/10.18 |
| connect4 | `beta1` = 0 | 4.181 | 9.641 | |
| connect4 | `beta2` 0.8 / 0.95 | 3.901 / 4.176 | 8.553 / 8.001 | |
| connect4 | twice the rows / feeds every 1/4 pass | 4.716 / 4.427 | 13.0 / 12.69 | |
| connect4 | `lr` x1.41 / x2 | 4.17 / 4.162 | 8.832 / 7.462 | |
| mnist | leader (`lr` 0.3668, diagonal shape) | 12 | 24 | 13/24, 12/24, 12/24, 12/24 |
| mnist | `beta1` = 0 | inf | inf | fails on 4 of 4 (gap 6e-3 to 1e-2 at 100 passes) |
| mnist | `beta2_diag` 0.999 / 0.9 | 13 / 12 | 24 / 24 | |
| mnist | `eps_rel` 0.5 | 16 | 27 | |
| mnist | `lr` x1.41 / x2 | 18.5 / inf | 31.5 / inf | |

Reading (numerical, four seeds): on w8a the selected `lr` is at the edge of stability (x1.41 fails) and a longer
memory of the curvature is much slower from the start (1e-3: 4.64, 7.34, 11.1 for `beta2` 0.5, 0.8, 0.95); fresher
feeds help slightly and remove the excursion of seed 3. On connect4 the tail is set by the step length (x2 halves
the tail at an unchanged 1e-6 figure; the two-seed tuning ranks by passes to 1e-6, where these `lr` tie) and a
longer memory also shortens it. On mnist nothing tried moves the tail at the selected `lr`.

### 9.3 Laws of `beta2` per feed (matrix shapes; `work/zm_sweep.py law`, jobs of 00:02)

Medians over seeds 0 to 3 of passes + matrix passes to 1e-6 / to 1e-9:

| dataset | leader (0.5) | kalman | uniform | 0.95 |
|---|---|---|---|---|
| mushrooms | 9.76 / 12.44 | 10.32 / 14.22 (one seed 26.4) | 46.1 / 62.2 | 36.6 / 44.9 |
| phishing | 7.37 / 13.15 | 8.84 / 13.16 | 20.6 / 34.5 | 19.5 / 28.1 |
| codrna | 2.72 / 3.76 | 2.72 / 4.79 | 2.46 / 3.76 | 2.46 / 4.01 |
| shuttle | 5.20 / 11.23 | 12.81 / 17.02 | 12.81 / 21.24 | 12.81 / 20.19 |
| ijcnn1 | 2.76 / 4.32 | 3.28 / 4.32 | 2.76 / 4.32 | 3.28 / 4.32 |
| protein | 13.23 / 20.46 | 39.4 / 110 | 59.7 / inf | 41.3 / 70.8 |
| w8a | 16.49 / 30.48 | 28.9 / 44.0 | inf / inf | 67.1 / 91.9 |
| seismic | 5.32 / 8.17 | 5.08 / 7.91 | 18.3 / 27.6 | 16.7 / 22.9 |
| connect4 | 4.17 / 11.28 | 4.17 / 11.83 | 4.18 / 9.38 | 4.18 / 8.00 |
| sensorless | 18.35 / 26.83 | 13.21 / 41.58 | 75.2 / inf | 51.9 / 72.9 |

The Kalman law (no tuned constant; docstring of `_zm_one.py`) sets the gain of a feed from the relative drift of
the curvature mass since the last feed and a noise model `D / s_eff`. In practice its gain is 0.8 to 0.9 in the
first passes (shorter memory than the leader's 0.5) and falls to 0.02 to 0.07 once the drift is below 1e-2 (logged
gains, seed 0 of each dataset). It wins only seismic (by a quarter pass) and sensorless at 1e-6 (13.2 against 18.4)
and loses everywhere else, badly on protein, w8a and shuttle. Status: **refuted** as a law for this family (four
seeds, one run each, at the leader's `lr`; a law that changes V changes the best `lr`, which was not re-tuned: a
re-tuned long memory might lose less, but the 1e-3 figures, where `lr` matters less, already lose on w8a and
sensorless).

Shorter memories (`work/zm_sweep.py short`, jobs of 00:06; same design, 1e-6 / 1e-9):

| dataset | leader (0.5) | 0.25 | 0 (V = the last feed) |
|---|---|---|---|
| mushrooms | 9.76 / 12.44 | 12.43 / 14.10 | 10.64 / 13.59 |
| phishing | 7.37 / 13.15 | 8.25 / 13.70 | 9.17 / 14.25 |
| codrna | 2.72 / 3.76 | 2.98 / 4.79 | 3.24 / 4.79 |
| ijcnn1 | 2.76 / 4.32 | 3.02 / 4.32 | 3.02 / 4.32 |
| seismic | 5.32 / 8.17 | 5.32 / 8.17 | 5.32 / 9.46 |
| shuttle | 5.20 / 11.23 | 45.5 / inf (3 of 4 reach 1e-6) | fails on 4 of 4 |
| protein | 13.23 / 20.46 | **11.84 / 18.60** | 13.23 / 18.60 |
| w8a | 16.49 / 30.48 | inf (2 of 4 reach) | fails on 4 of 4 |
| connect4 | 4.17 / 11.28 | 4.18 / 12.93 | 4.45 / 12.93 |
| sensorless | 18.35 / 26.83 | 20.01 / 28.56 | fails on 4 of 4 |

So `beta2 = 0.5` per feed (the value the parents adjusted on these datasets) sits at a dataset-dependent optimum:
protein would like a shorter memory, connect4 a longer one at 1e-9, and every other dataset loses in both
directions. **No law of `beta2` tried (constant 0, 0.25, 0.8, 0.95; running mean; drift-adaptive) beats the
constant 0.5 on more than two of the ten dense datasets** (numerical, four design seeds, leader's `lr`).

### 9.4 Diagonal shape: centring and look-ahead (`work/zm_sweep.py diag mnist,rcv1,realsim`, job of 23:58)

| dataset, `lr` | leader | `xg_diag` 0.9 | `fisher_c` | both | `xg_diag` 0.5 |
|---|---|---|---|---|---|
| mnist, x1 | 12 / 24 | 12 / 24 | 12 / 24 | 12 / 24 | 12 / 24 |
| mnist, x1.41 | 18.5 / 31.5 | 12 / 20 | 18.5 / 31.5 | 12 / 20 | 12.5 / 22 |
| rcv1, x1 | 6.005 / 10.01 | same | same | same | same |
| rcv1, x1.41 | 6.506 / 11.01 | same | same | same | same |
| realsim, x1 | 5.501 / 9 | 5.501 / 9 | same | 5.501 / 9 | 5.501 / 9 |
| realsim, x1.41 | 5.501 / 10 | 5.501 / 10 (seed 2: 9) | same | as `xg_diag` | as `xg_diag` |

The centred statistic gives the same figures to the printed digits on the three datasets: the per-sample mean is
negligible against the per-sample second moment there. The look-ahead matters only on mnist and only at the
larger step, where it removes the slow-down of the leader.

**Step scan on mnist** (`work/zm_sweep.py xgd mnist 0,1,2,3 <multipliers>`, job of 00:05; 1e-6 / 1e-9, medians
of seeds 0 to 3; multipliers of the leader's selected `lr` 0.3668):

| `lr` multiplier | 1 | 1.19 | 1.41 | 1.68 | 2 | 2.38 |
|---|---|---|---|---|---|---|
| leader | 12 / 24 | 13 / 22.5 | 18.5 / 31.5 | 40 / 72 | fails (4 of 4) | fails |
| `xg_diag` 0.9 | 12 / 24 | **11 / 20** (all four seeds 11 / 20) | 12 / 20 | 15 / 26.5 | 23 / 42.5 | 57.5 / inf |

With the look-ahead the best step moves up by a factor of about 1.19 and the figures at that step are lower (11
against 12 to 1e-6; 20 against 24 to 1e-9, the 1e-9 target being 22.5); without it the leader at that step is
slower (13 / 22.5). This is the mechanism of round 1 (a larger stable step), here on the dataset where the leader
loses its 1e-9 cell. Method `zm_one_xgd` (= `ms_adam_one_v2` with `xg_diag = 0.9`; matrix shapes untouched, so the
ten dense datasets are the leader's cells bit for bit, and at b = 128 none of the nine datasets counted at
`lam = 1e-2/n` is in the diagonal shape) **submitted at 00:08 (1224-000823)**; my driver runs the registered
procedure on mnist, rcv1, realsim (jobs 3881, 3883, 3885).

**Registered procedure in my private copy** (`python3 adam/bench/drive.py submit --stage A --methods zm_one_xgd
--only mnist,rcv1,realsim --max-jobs 3 --cores 8 --minutes 60`, then `python3 adam/tools/dev_score.py --methods
zm_one_xgd`, 00:12; ten-seed medians, tuning on seeds 0 and 1, reporting seeds 10 to 19; mine, not the
evaluator's):

| dataset | `zm_one_xgd` (1e-6; 1e-9; selected `lr`) | `ms_adam_one_v2`, evaluator's cell | target (1e-6; 1e-9) |
|---|---|---|---|
| mnist | **11 [11, 11] 10/10; 20; 0.4362**; default track 11 | 12 [12, 13]; 24; 0.3668 | 14; 22.5 |
| rcv1 | 6.005 [6.005, 6.506]; 10.01; 0.3668 | 6.005; 10.01; 0.3668 | 9.003; 14 |
| realsim | 5.501 [5.501, 5.501]; 9; 0.3084 | 5.501; 9; 0.3084 | 8; 13.03 |

So with the ten dense cells of the leader (identical code path), `zm_one_xgd` would count 13 of 13 at 1e-6 and
**11 at 1e-9** (the leader 10: mnist moves below 22.5), with a lower mnist figure (11 against 12). Loop seconds on
mnist: 6.0 (mine) against 7.67 (the leader's cell; different nodes, indicative only).

**Same-configuration check on the reporting seeds** (round 1's lesson; `work/zm_sweep.py xgd mnist 10,...,19
1,1.1892`, job 3893, 00:14; one run per seed, an analysis of the selected configurations, not a selection; the
second `lr` is 0.3668 x 2^(1/4), equal to the selected 0.4362 up to the last binary digit):

| `lr` | `ms_adam_one_v2` (1e-6 / 1e-9) | `zm_one_xgd` (1e-6 / 1e-9) |
|---|---|---|
| 0.3668 (leader's selection) | 12 / 24 (seed 10: 13 / 24) | 12 / 24, all ten seeds |
| 0.4362 (`zm_one_xgd`'s selection) | 13 / 22.5 (seed 16: 14; 1e-9 from 22 to 24) | **11 / 20, all ten seeds** |

At the configuration it selects, the change lowers every one of the ten seeds (by 2 passes to 1e-6 and 2 to 4 to
1e-9); without it, that step is worse than the leader's own. So the mnist gain is a property of the change (it
makes the larger step usable), not of the tuning alone (status: numerical, ten seeds, one dataset).

### 9.5 Adan's initial values (`work/adan_init.py`, job of 00:04)

`zm_adan` (round 1) against `zm_adan2` (the paper's `m_0 = g_0, v_0 = 0, v_1 = g_1 - g_0, n_0 = g_0^2`), at the `lr`
the evaluator selected for `zm_adan`, seeds 0 and 1, 100 passes: mushrooms gap at 100 passes 6.5e-5 and 5.3e-5
against 3.1e-3 and 2.8e-3; phishing 1.4e-4 and 1.0e-4 against 1.1e-3 and 5.4e-4; w8a 9.0e-4 and 8.3e-4 against
2.1e-3 and 2.5e-3. At this `lr` the paper's start (a first step of `lr` in every coordinate, kept for about 50
updates by `beta1 = 0.02`) is worse; the evaluator's own tuning of `zm_adan2` will say where it stands. The round-1
statement "the paper gives no initial values" was wrong (it is under Algorithm 1 on the rendered page 5).

### 9.6 The excursions of w8a: one rare feature (diagnosis; supports `ms_adam_one_v3`)

`MS_DEBUG=97 python3 work/trace_w8a.py 3` (cluster, 00:10): the leader on w8a, design seed 3, at its selected
`lr`. The gap falls normally to 9.6e-5 at 9 passes, then oscillates between 1e-4 and 8.5e-2 for about 54 passes,
then converges linearly (factor 0.72 per pass) from pass 61 and reaches 1e-9 only after 100 passes. During the
whole oscillating phase the largest entry of the step is on **feature 183**, and the largest weight swings between
0.6 and 8.7; when the oscillation stops, the largest step moves to feature 45. Feature 183 is non-zero in **100 of
the 49749 rows** (0.2 %; feature 45 in 85; median column count 1130; `work/w8a_feat.py`). A fresh curvature sample
of 2400 rows sees about 5 of its rows, so its sampled curvature fluctuates by a large factor, and the floor
`0.5 x` (exact table diagonal) still lets the step in that coordinate be about `2^0.52 = 1.43` times too long: a
one-coordinate oscillation (heuristic reading of the trace, consistent with the numbers). Seed 0 (no excursion)
reaches 1e-9 at 27 passes with a regular gap. **`ms_adam_one_v3`** (lineage merge_strict: floor `(1 + psi)/2`,
0.98 on w8a) at the same `lr`, seeds 0 to 3: 16.5/30.48, 16.49/27.27, 15.41/33.71, **16.5/29.4** (1e-6/1e-9;
seed 3: 88.65/inf for v2). So the merge_strict floor removes this excursion; a moment-law remedy (an AMSGrad-type
maximum on the sampled curvature) would address the same under-estimate less directly and was not built.

### 9.7 Combined file `zm_one3_xgd` (not submitted at 00:15)

`ms_adam_one_v3` (floor rule, matrix shapes) with `xg_diag = 0.9` (diagonal shape). The two changes act on disjoint
shapes. Check (`work/check_one3.py`, cluster, 00:14): against `ms_adam_one_v3` on w8a (500 updates) and shuttle
(400), and against `zm_one_xgd` on mnist and rcv1 (300), seeds 3 and 12: max |dW| = 0, gradients, matrix passes and
recorded gaps equal. So its cells are those of `ms_adam_one_v3` on the ten dense datasets and those of `zm_one_xgd`
on rcv1, realsim, mnist, to the last bit on the same node. Not submitted, to spare the evaluator's queue (14 waiting
and 47 claimed at 00:13): an integrator can compose the cells of its two parents.

### 9.8 The look-ahead in the matrix shapes, with and without the floor of `ms_adam_one_v3`

Design seeds 0 to 3, 1e-6 / 1e-9 medians, the `lr` of `ms_adam_one_v2` (x1) and x1.41. Leader + `xg = 0.9`
(`work/zm_sweep.py mat`, job of 00:09) and `ms_adam_one_v3` + `xg = 0.9` (the same with `ZM_METHOD=zm_one3_xgd`, jobs
of 00:13):

| dataset | v2 x1 | v2 + xg x1 | v2 x1.41 | v2 + xg x1.41 | v3 x1 | v3 + xg x1 | v3 x1.41 | v3 + xg x1.41 |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 9.76 / 12.44 | 9.60 / 11.22 | 8.85 / 11.81 | 10.64 / 13.62 | 9.56 / 11.83 | 9.60 / 11.21 | 10.02 / 14.81 | 13.63 / 15.93 |
| phishing | | | | | 7.96 / 13.16 | 7.67 / 12.58 | 11.98 / 20.04 | 9.17 / 14.25 |
| codrna | | | | | 2.72 / 4.27 | 2.72 / 4.27 | 2.98 / 4.79 | 2.72 / 4.79 |
| ijcnn1 | | | | | 3.28 / 4.32 | 3.28 / 4.32 | 3.28 / 4.58 | 3.28 / 4.32 |
| seismic | | | | | 5.32 / 8.43 | 5.32 / 8.43 | 5.32 / 8.42 | 5.32 / 8.43 |
| shuttle | 5.20 / 11.23 | 4.94 / 42.31 | 27.6 / inf | 38.6 / inf | 6.27 / 8.86 | 4.94 / 8.87 | 6.00 / 24.9 | 5.47 / 50.2 (3 of 4) |
| protein | | | | | 13.23 / 20.47 | 13.23 / 20.46 | 14.28 / 26.06 | 14.28 / 21.61 |
| w8a | 16.49 / 30.48 | 18.64 / 32.64 | 89.2 / 97.8 | inf (1 of 4) | 16.50 / 29.94 | 18.12 / 34.78 | 24.6 / 35.9 | 21.9 / 32.1 (3 of 4) |
| connect4 | 4.17 / 11.28 | 4.18 / 10.73 | 4.17 / 8.83 | 4.17 / 8.84 | 4.18 / 14.59 | 4.18 / 14.59 | 4.17 / 11.28 | 4.17 / 11.28 |
| sensorless | 18.35 / 26.83 | 14.38 / 24.03 | 12.04 / 27.37 | 12.62 / 50.05 | 24.57 / 50.69 | 23.54 / 46.72 | 18.88 / 33.64 | 18.89 / 34.77 |

(Blank cells: not run.) Reading (numerical, four seeds, one run each): in the matrix shapes the look-ahead remains mixed with or without the
stronger floor: it lowers some cells (sensorless with v2, phishing and shuttle to 1e-6 with v3) and raises others
(w8a in both, one shuttle seed to 1e-9), so it is **not adopted in the matrix shapes**, as in round 1 (`zm_m3_xg`).
Side observation for the integrators (not a finding of this lineage): at the `lr` of v2, the floor of v3 makes
sensorless slower (24.6 against 18.4 to 1e-6; 50.7 against 26.8 to 1e-9) and the 1e-9 tail of connect4 longer (14.6
against 11.3); v3's own tuning may select another `lr` (at x1.41: 18.9 and 11.3).

### 9.9 Robustness of `zm_one_xgd` (diagonal shape)

- **Other second-moment laws with the look-ahead on mnist** (`work/zm_sweep.py xgd2 mnist 0,1,2,3 1.19,1.41,1.68`,
  00:16): `beta2_diag` 0.999 or 0.95, look-ahead 0.95, `beta1` 0.95: at x1.19 all give 11 to 1e-6 and 20 or 21 to
  1e-9; at x1.41 11.5 to 12; at x1.68 14 to 15.5. No further gain: 11 / 20 is a plateau of these laws.
- **`lam = 1e-2/n`** (not counted for rcv1 and realsim; mnist is not a stage B dataset), `lr` 0.1834 (the stage B
  selection of `mf_merge1`, whose diagonal branch is the same family; `ZM_LAM=ill`, 00:18): rcv1 and realsim, with or
  without the look-ahead, reach 1e-3 at the same passes (20 and 19; 15 and 14 at x1.41) and neither reaches 1e-6 in
  100 passes. Neutral there.

### 9.10 The look-ahead is MARS-approx's momentum with gamma = 1 - beta1 (published precedent for the label)

Read on the rendered PDF of Yuan, Liu, Wu, Zhou, Gu, "MARS: Unleashing the Power of Variance Reduction for Training
Large Models", arXiv:2411.10438v4 (00:24, 24 Dec): **page 4, Algorithm 1** and **page 6, Algorithm 2 (MARS-AdamW)**:
`c_t = grad f(x_t, xi_t) + gamma_t beta1/(1 - beta1) (grad f(x_t, xi_t) - grad f(x_{t-1}, xi_t))`, clipped to norm
1, then Adam's three recurrences with `c_t` in place of the gradient (`m_t = beta1 m_{t-1} + (1 - beta1) c_t`,
`v_t = beta2 v_{t-1} + (1 - beta2) c_t^2`, bias corrections, `x -= eta (mhat / (sqrt(vhat) + eps) + lambda x)`);
**page 6, Remark 3.3 (MARS-approx)**: the same with `grad f(x_{t-1}, xi_{t-1})` (the previous batch) in the
difference; and, same page, "Connection between MARS-AdamW and Adan": with `beta2 = beta1` Adan's momentum is
`m_t = beta1 m_{t-1} + (1 - beta1)[grad f(x_t, xi_t) + beta1 (grad f(x_t, xi_t) - grad f(x_{t-1}, xi_{t-1}))]`,
"a special case of MARS-approx's momentum with gamma_t = 1 - beta1". This is exactly the first moment of
`zm_one_xgd` (and of round 1's `zm_mf_xg`) with the table estimator in place of the stochastic gradient, and without
MARS's clipping of `c_t` and its use of `c_t^2` in `v` (here `V` is fed by the table statistic). So a published
Adam variant (MARS-AdamW) keeps Adam's recurrences with this corrected gradient as the input of the first moment;
that is the reading under which the lineage labels `zm_one_xgd` strict (A5.1: `g_t` may change). Status of the
identity: derived (direct comparison of the formulas).
- **b = 16** (`ZM_B=16 ... zm_sweep.py xgd phishing,mushrooms,connect4 0,1 0.25,0.5,1,2` with `lr` = multiples of
  0.4, the default of the diagonal shape; job 3902, 00:27; at b = 16 the shape rule `d <= 4 b` sends these three
  datasets to the diagonal shape). Inconclusive: the leader's diagonal shape itself fails on mushrooms and connect4
  at all four steps (0.1 to 0.8: not even 1e-3 on connect4 in 100 passes), so the step range is wrong for b = 16.
  On phishing (seeds 0 and 1) the look-ahead gives 14 against 19 passes to 1e-6 at `lr` 0.2 and 46.5 against 41 at
  0.1; neither reaches 1e-9; both fail at 0.4 and 0.8. No sign here of the phishing loss seen on `adam_visit` in
  round 1, but this is two seeds at untuned steps. The leader's b = 16 behaviour is not established (the auditor
  did not run it either).
  Mushrooms at smaller steps (job 3920, 00:29; `lr` 0.0125, 0.025, 0.05): only 0.0125 reaches 1e-6 (17 passes on
  both seeds, with and without the look-ahead; to 1e-9: 35 and not reached without it, 35 and 80 with it); the two
  larger steps fail for both. Neutral to 1e-6 at b = 16 on the two datasets where the leader reaches; the b = 16
  behaviour of the leader's diagonal shape itself is poor (not a finding about the look-ahead).

### 9.11 Why does the look-ahead allow a larger step on mnist? Not by deterministic stability (derived; open)

On one coordinate of a quadratic, `g_t = lambda w_t`, with Adam's first moment fed by `u_t = (1 + c) g_t - c g_{t-1}`
and a fixed preconditioner (the step `w_{t+1} = w_t - eta m_t`, bias correction ignored), the recursion is
`w_{t+1} = (1 + beta - a (1 + c)) w_t - (beta - a c) w_{t-1}` with `a = eta lambda (1 - beta)`. The Schur conditions
for `z^2 - (1 + beta - a(1 + c)) z + (beta - a c)` give `0 < a < min(2 (1 + beta) / (1 + 2c), (1 + beta) / c)` (derived,
two lines). With `beta = 0.9`: `a < 3.8` without the look-ahead (`c = 0`) and `a < 1.36` with `c = 0.9`. So on the
deterministic quadratic the look-ahead SHRINKS the stable step by a factor 2.8; and on independent estimator errors
it multiplies their variance by `(1 + c)^2 + c^2 = 4.4`. Neither explains the larger usable step on mnist (where V
moves slowly and the preconditioner is close to fixed). The mechanism is **open**; candidates not tested: the
interaction with the relative eps (`eps_t` follows the mean of `V_hat^p`), the temporal correlation of the table
estimator's error (the visit weight makes consecutive errors correlated), the burn-in steps.
