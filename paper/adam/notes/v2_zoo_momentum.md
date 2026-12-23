# Second round, lineage zoo_momentum: published variants of Adam that change the first moment or the moment laws

Written on 23 Dec 2026 from 22:38, as the work went (round 1 of the lineage). Every figure on the stage A datasets is
a **development result** (protocol, Amendment 4, A4.2). Kinds of figures: "one run" (one seed below 10),
"tuning seeds" (seeds 0 and 1), "ten-seed median of the registered procedure" (mine: the driver of my private copy
and `adam/tools/dev_score.py`; or the evaluator's: the scoreboard). Status labels: proved, derived, numerical,
heuristic, open, refuted.

## 0. Overview (kept up to date)

State at 23:25 (updated as the work goes).

**Best method of the lineage: `zm_mf_xg` (label strict, submitted 23:20, evaluator's count pending).** It is the
leading method `mf_merge1` of the lineage merge_free with one change in its matrix (curvature) shapes: Adam's first
moment is fed with the **extrapolated table estimator** `gx_t = g_t + beta1 (g_t - g_{t-1})`, `beta1 = 0.9` (no new
constant). This is NAdam's Nesterov momentum (Dozat 2015, constant `mu = beta1`) rewritten exactly inside Adam's
three recurrences (derived, Section 5.2), so only "what g_t is" changes. My ten-seed development medians of the
registered procedure, against `mf_merge1` (= `adam_curv_psi` on these datasets, evaluator): **mushrooms 8.26
(9.55), w8a 16.50 (20.78; target 20.68: now below it), shuttle 10.69 (14.76), sensorless 89.7 (104.6: now within the
budget of 100), phishing 7.37 (7.37)**; the other datasets not yet measured with it (the diagonal shape used on
rcv1, realsim, mnist is unchanged). Its broad predecessor `zm_mf_adan` (Adan's extrapolation, Xie et al., the
paper's default weight; submitted 22:58) has the **evaluator's count 13 of 13** (label broad; at 1e-9: 10; default
rule: 12; sensorless 118.1, flagged above the budget), the second line of the scoreboard at 23:14 behind `mf_merge3`
(strict, 13, lower figures on shuttle, w8a, sensorless, seismic, connect4).

**Ingredient for the integrators: a look-ahead on the first moment of the matrix designs, written as an
extrapolated estimator (strict).** It acts by stability: on w8a the base fails on the tuning seeds from `lr = 0.050`,
the extrapolated forms run up to 0.0648, which the tuner then selects (Section 5.1); at the same `lr` the figures
do not change on w8a. It is **not additive with `mf_merge3`'s changes** on w8a and shuttle (`zm_m3_xg`: w8a 17.04
against 15.42, shuttle 7.03 against 5.99, mushrooms 8.26 against 9.55, connect4 3.91 against 4.18; sensorless
running), and **at `lam = 1e-2/n` the Adan form loses on w8a** (55.3 against 47.7, my copy): robustness open.

**On the diagonal table-fed designs the published moment laws give little or lose.** On `adam_visit`: the centred
table second moment (AdaBelief's centring applied to the per-sample second moment of the table: `zm_tv_fc`,
strict) lowers codrna (4.50 to 4.25) and ijcnn1 (4.0 to 3.5) and is equal elsewhere (evaluator: 5 better of 10 run
at 23:14, sparse datasets pending); the look-ahead laws gain half a pass on codrna, seismic, mnist but lose
phishing (12 to 17.5 or 21.5); ADOPT's ordering, AdEMAMix's slow average, AdaBelief on the estimator and AMSGrad's
maximum lose. On `tad_floor` every law tried (Nesterov, Adan, AdaBelief, AMSGrad) loses shuttle and one other
dataset.

**The seven published variants on minibatch gradients** (NAdam, AMSGrad, AdaBelief, Adan, ADOPT, AdEMAMix, Lion;
files `zm_<law>.py`, role `published`, engine `_zm_pub.py`, submitted 22:47) stop between 3.5e-6 and 3.6e-3 at 100
passes on every dataset (one seed, five step sizes): none reaches 1e-6 (evaluator: 0 of 13 for each measured), none
lowers a target at 1e-6. At 1e-3 (evaluator's ten-seed medians) NAdam on mushrooms (2.51 passes) is below the best
published figure (`adam.py`, 6.26); no other variant is below the best published figure anywhere. ADOPT with its
recommended eps diverges on the datasets with sparse or binary features (a feature absent from the first minibatch
gets `v_0 = 0` and a first step of `1e6 g`).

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
  (`c = 0.92`, not submitted); `_zm_m3x.py` (copy of `_mf_engine3.py`, lineage merge_free, with the same option)
  and `zm_m3_xg.py` (`mf_merge3` with `c = 0.9`, strict, **submitted 23:23**).
- To run them, put them in the methods folder of a private copy together with the base files they import:
  `_tas.py` (adam/dev2/design_adam_sparse/), `_tad.py` and `tad_floor.py` (adam/dev2/design_adam_diag/), `_curv.py`
  and `adam_curv_psi.py` (adam/dev2/design_adam_curv/), `_mf_engine.py` and `mf_merge1.py`, `_mf_engine3.py` and `mf_merge3.py`
  (the queue folder of the shared evaluation folder, submissions `1223-224321_merge_free_mf_merge1` and
  `1223-225911_merge_free_mf_merge3`).
- Scripts (run from the root of a private copy, on the cluster): `check_zm.py` (checks (1) (2) and smoke runs),
  `check_zm2.py` (checks of `_zm_tad`, `_zm_curv`; paired runs at the base configurations), `check_zm3.py`,
  `check_zm4.py` (re-checks after edits), `floors.py` (Section 7), `sweep_la.py` (Section 5.1); readers of result
  files (a few seconds, local): `paired.py`, `floor_table.py`, `pub_1e3.py`.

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

Caveat on "rendered page": the five HTML renderings were read through a fetch tool that converts the page to text;
the two PDFs (Dozat; Reddi et al.) were read as rendered page images. A reader who wants the strict standard should
re-read the five HTML algorithm boxes on the rendered page.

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
of 100 in passes + matrix passes).** On the leading method `mf_merge1` (lineage merge_free; 12 datasets better,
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

So the gain on w8a is a gain of **stability at large steps** (heuristic reading: a Nesterov-type correction enlarges
the range of step lengths for which a momentum iteration is stable on the stiff directions, which is classical
for quadratics; not proved here for this method). It is what the registered tuner turns into fewer passes.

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
property I can state. On `mf_merge1` the gains (w8a, shuttle, mushrooms, sensorless) hold on 7 to 9 seeds of 10.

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

On the matrix (curvature-fed) designs, feed Adam's first moment with the **extrapolated table estimator**
`gx_t = g_t + c (g_t - g_{t-1})` with `c = beta1` (`m_t = beta1 m_{t-1} + (1 - beta1) gx_t`, everything else
unchanged; one extra `K x d` array for `g_{t-1}`, nothing charged). It is NAdam's Nesterov momentum written inside
Adam's recurrences (derived), so the method stays **strict**; Adan's extrapolation (`mhat + 0.92 vhat`, broad) is the
same idea with another smoothing and gave equal or worse figures. On `mf_merge1` (my ten-seed development medians)
it takes w8a from 20.78 to 16.50 (below its target), shuttle from 14.76 to 10.69, mushrooms from 9.55 to 8.26 and
sensorless from 104.6 to 89.7 (within the budget), phishing unchanged; its effect is to widen the range of stable
step lengths, which the tuner turns into fewer passes. Two cautions: on `mf_merge3`, which already runs w8a at the
larger step through its own changes, it loses w8a (15.42 to 17.04) and shuttle (5.99 to 7.03) while it still gains
mushrooms and connect4; and at `lam = 1e-2/n` the Adan form lost w8a (47.7 to 55.3; the strict form not run there).
So adopt it on a base that does not already reach the edge of stability by other means, and check stage B. On the
diagonal table-fed designs do not adopt a look-ahead (phishing loses 5.5 to 9.5 passes on `adam_visit`, shuttle 1.5
to 8.5 on `tad_floor`); the only law that helps there without loss is the strict **centred table second moment**
(`S_t` = per-sample variance instead of second moment), worth half a pass on codrna and ijcnn1 for `adam_visit`. Do
not adopt AMSGrad's maximum (the step must be able to grow as the table second moment shrinks: fails on mushrooms
and shuttle), ADOPT's ordering (no gain; on minibatch gradients it diverges on sparse or binary features), AdEMAMix's
slow average (unstable at the step lengths these methods use), or AdaBelief's second moment on the estimator (loses
on `adam_visit` and `tad_floor`).
