# Second round, lineage zoo_momentum: published variants of Adam that change the first moment or the moment laws

Written on 23 Dec 2026 from 22:38, as the work went (round 1 of the lineage). Every figure on the stage A datasets is
a **development result** (protocol, Amendment 4, A4.2). Kinds of figures: "one run" (one seed below 10),
"tuning seeds" (seeds 0 and 1), "ten-seed median of the registered procedure" (mine: the driver of my private copy
and `adam/tools/dev_score.py`; or the evaluator's: the scoreboard). Status labels: proved, derived, numerical,
heuristic, open, refuted.

## 0. Overview (kept up to date)

**In progress.** Seven published variants of Adam implemented from their papers (role and label `published`, files
`zm_<law>.py`, one engine `_zm_pub.py`), submitted to the evaluator at 22:47. Table-fed versions on `adam_visit`
(files `zm_tv_*.py`, engine `_zm_tv.py`) in the quick loop.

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
- `check_zm.py`: the two checks and the smoke runs.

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
