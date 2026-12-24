# Second reading of the published variants of Adam (files `sf_*`, `zm_*`, `zp_*`, `zv_*` of role `published`)

Written on 24 and 25 Dec 2026 by an agent that wrote none of these files. Question: is each file the algorithm that its
paper prints, and is it treated fairly (a baseline slower than its paper would make our method look better than it is)?
19 files read, with their engines `_sf_pub.py`, `_zm_pub.py`, `_zm_pub2.py`, `_zp_pub.py`. Every figure here is a
development result. Kinds of figures: "ten-seed" (stored cells of the evaluation, median over seeds 10 to 19) and
"seeds 0, 1" (my small grids; the figure is the worse of the two seeds at the best setting of the grid).

## 0. Overview

1. **18 of the 19 files compute the algorithm printed in their paper; the 19th, `zm_adan`, does not (initial values),
   says so, and its corrected form `zm_adan2` is in the roster.** Checked in two ways: formulas read on the rendered
   page, and an independent rewriting from that page compared iterate by iterate over 200 updates on mushrooms and
   phishing (Section 2). SOAP is the only one whose iterates I do not reproduce to rounding; the file does not
   reproduce its own either when the data are perturbed by one rounding unit (Section 2).
2. **No figure to beat at 1e-6 or 1e-9 moves** (stage A; numerical, plus the heuristic bound of Section 3). None of
   the 19 sets one, and none of the choices I varied brings one near it. At the gap 1e-3 one of them
   equals the figure of the report's table and probably sets it: `zv_vradam_sr` on connect4 (3.50 passes, ten-seed); it is faithful and my variants do not lower it.
3. **Four choices of the files can cost a baseline up to a factor 2 to 4 at the gap 1e-3, on some datasets**: the exact form
   of MARS (never the faster one at 1e-3 on six datasets), the averaging of DoG (better on some, worse on others), `beta2`
   of AdaHessian (mostly mushrooms), and a selection aimed at 1e-6 for methods that never reach it (Section 4). None
   changes a figure of the 1e-6 or 1e-9 columns.
4. **None of the 19 was run at `lam = 1e-2/n` (stage B).** A sentence saying that every published method was run there
   would be false. My spot checks found no figure to beat that would move (Section 5); they are not the registered
   procedure, except on one cell.

| file | page of the algorithm read as an image | verdict | what is adapted or to be said |
|---|---|---|---|
| `sf_dog` | 2302.12022v3, p. 5 (step, eq. (2)), p. 10 (`r_eps`, averaging) | faithful, disclosed adaptation | reports the average of eq. (2), which the theorem bounds; the paper's experiments use polynomial-decay averaging (parameter 8) and keep the better of averaged and last iterate: 2 times faster at 1e-3 on mushrooms and codrna, 2.5 times slower on connect4 |
| `sf_prodigy` | 2306.06101v4, p. 6, Alg. 3 | faithful, disclosed adaptation | length of the cosine schedule tuned; `gamma` at the lower edge on 3 datasets |
| `sf_sfadam` | 2405.15682v4, p. 13, Alg. 1; p. 30 (`beta2` = 0.95, now read as an image) | faithful | weight decay 0, ridge in the loss; default rule not from the paper (said in the file) |
| `zm_nadam` | Dozat's report, p. 3, Alg. 8 | faithful, disclosed adaptation | step schedule of the protocol |
| `zm_amsgrad` | 1904.09237v1, p. 5, Alg. 2; p. 7 | faithful, disclosed adaptation | schedule of the protocol, not the paper's `alpha/sqrt(t)`; `beta2` = 0.999 fixed, the paper chooses in {0.99, 0.999} |
| `zm_adabelief` | 2010.07468v5, p. 2, Alg. 2 | faithful, disclosed adaptation | schedule of the protocol; both epsilons as printed |
| `zm_adan` | 2208.06677v5, p. 5, Alg. 1 and the line under it | **not faithful (disclosed)** | starts from zeros instead of `m_0 = g_0`, `n_0 = g_0^2`; at 1e-3 it is the faster of the two on 6 of the 9 datasets where either reaches, so keeping both is in the baseline's favour |
| `zm_adan2` | same page | faithful, disclosed adaptation | schedule of the protocol; the paper prints no epsilon |
| `zm_adopt` | 2411.02853v3, p. 6, Alg. 1; p. 16 (Table 5) | faithful, disclosed adaptation | schedule of the protocol; the failures are the instability that the paper describes on p. 7 |
| `zm_adopt_clip` | same paper, p. 7, Alg. 2 and eq. (16) | faithful, disclosed adaptation | schedule of the protocol |
| `zm_ademamix` | 2409.03137v2, p. 6, Alg. 1; p. 5 (constants) | faithful, disclosed adaptation | schedule of the protocol; `T` = the budget; `alpha` = 8 fixed inside the paper's [4, 10] |
| `zm_lion` | 2302.06675v4, p. 24, Alg. 2; p. 14 | faithful, disclosed adaptation | schedule of the protocol |
| `zp_adahessian` | 2006.00719v3, p. 7, Alg. 1, eqs. (10) to (12); p. 16 | faithful, disclosed adaptation; **one sentence of the docstring is wrong** | `beta2` = 0.999 is not "the beta of each task": the paper uses 0.98 for translation and for its recommendation model, whose block size 1 the file takes |
| `zp_sophia` | 2305.14342v4, p. 3, Alg. 2 and 3; p. 10 | faithful, disclosed adaptation | ridge added to the curvature estimate; schedule of the protocol; `gamma` at the upper edge on 3 datasets |
| `zp_shampoo` | 1802.09568v2, p. 3, Alg. 1; pp. 13, 14 | faithful, disclosed adaptation | roots every 50 steps and momentum 0.9, both from p. 13 |
| `zp_soap` | 2409.11321v2, p. 6, Alg. 3 and 4; pp. 7, 18, 19 | faithful, disclosed adaptation | schedule of the protocol; `beta2` at the upper edge (0.996) on 6 datasets |
| `zv_mars` | 2411.10438v4, p. 6, Alg. 2; p. 29 | faithful, disclosed adaptation | exact form, 2b gradients per update; the paper recommends the approximate form for practice (Remark 3.3, p. 6), which costs b |
| `zv_vradam` | 2210.05607v2, p. 5, Alg. 2 (option A); p. 7; p. 11 | faithful, disclosed adaptation | epsilon = 1e-8 inside the root (value not in the paper): of three values tried, the best at 1e-6 or within 6 % |
| `zv_vradam_sr` | same | faithful, disclosed adaptation | snapshot residuals stored: same iterates, b gradients per inner step instead of 2b, in the baseline's favour |

## 1. What was read, and what was not

The page of the algorithm of every method was rendered and the formulas read on the image: placement of the bias
corrections, of epsilon, of the ridge, order of the updates, initial values. The constants were read as images on the
pages listed. The Adan constants on page 8 as an image, the other places where that paper repeats them in extracted
text only. The reference implementations of the authors were not opened: where a paper is silent the file's choice was
compared with nothing.

Points checked and found right, because they are easy to get wrong: NAdam's product runs to `t+1` for the momentum and
to `t` for the gradient; AMSGrad has no bias correction and no epsilon; AdaBelief adds epsilon inside the recursion of
`s` and again outside the root; ADOPT divides by the PREVIOUS second moment and its first momentum is `g_1/max(sqrt(v_0),
eps)` without the factor `1 - beta1`; AdEMAMix does not correct its slow average; Lion uses the old momentum in the
sign; Prodigy uses `d_k`, not `d_{k+1}`, in the step; Schedule-Free Adam evaluates the gradient at `y`, is judged at
`x`, and weights by `gamma_t^2`; VRADAM has epsilon inside the root and resets both moments at each snapshot.

## 2. Independent rewriting (numerical)

Script `adam/dev2/auditor/baselines_b/reimpl.py`: each method rewritten from the page, without using the engines, run on
the same batches, 200 updates, seed 3, on mushrooms (3.2 passes of batches) and phishing (2.3).

- 18 files: largest difference of any entry of any iterate at most 2e-13 (entries of order 0.1 to 3; for `zm_adopt` on
  mushrooms 1.4e-14 with entries up to 130). For `zm_adan` the comparison is with the page's recursion started from zeros.
- `zp_soap`: difference 5e-2 for entries up to 0.4. Cause: the first factors `G G^T`, `G^T G` have rank at most
  `K`, so most eigenvectors are an arbitrary basis of a null space, fixed by rounding. Test (`soap_sens.py`): the FILE run
  twice with the data multiplied by `1 +- 2.2e-16` moves by 5.5e-2 to 6.5e-2, while the gaps over 30 passes agree within
  6 % (mushrooms) and 2 % (phishing). My rewriting agrees with the file in the gap within 0.5 % (mushrooms) and 0.8 %
  (phishing) after 300 updates. Verdict: same algorithm; SOAP's figures carry this extra scatter.
- **Charges** measured in the same runs, in units of b gradients per update: 1 for the methods on one minibatch gradient
  (ADOPT one batch more at the start), 2 for AdaHessian (one Hessian-vector product on the batch, as the paper counts
  it, p. 7), 1.05 for Sophia, 2 for MARS except its first update, 2 plus n per snapshot for `zv_vradam`, 1 plus n per
  snapshot for `zv_vradam_sr`. They follow Section 4 of the protocol. Shampoo and SOAP charge no matrix pass: right,
  their factors come from the K x d gradient and never read the data; their cost is in the seconds.

## 3. Why these files cannot set a figure at 1e-6

**Sampling floor** (heuristic: asymptotic optimality of averaged stochastic gradients, applied at finite time; numbers
computed at the stored minimizer, `floor.py`, `floor_big.py`). A method that sees fresh random rows and keeps no memory
of them cannot, on average, be below about `tr(H^-1 S)/(2N)` after `N` rows (`H` Hessian, `S` covariance of the row
gradients at the minimizer). Passes at which this equals the relative gap 1e-6, `lam = 1/n`:

| mushrooms | codrna | ijcnn1 | shuttle | connect4 | seismic | phishing | sensorless | w8a | rcv1 | protein |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 130 | 550 | 930 | 2500 | 2500 | 2900 | 3200 | 6300 | 23000 (+- 6000) | 50000 |

The budget is 100 passes. This covers the 17 files other than VRADAM. The stored cells agree: of these 17, only SOAP
reaches 1e-6 anywhere (mushrooms, 8 seeds of 10, 96.5 passes, against 5.5 for the best published method of the report's
table; codrna, 1 seed of 10). On mushrooms the floor (15 passes) is above that figure too. Realsim and MNIST: floor not
computed. At `lam = 1e-2/n` the floors are nearly the same, except on mushrooms (0.4 pass), where it excludes nothing.

**VRADAM** is variance-reduced and does reach 1e-6 (ten-seed, `zv_vradam_sr`: ijcnn1 11.0, realsim 12.0, rcv1 13.0,
codrna 15.0, mushrooms 23.0, MNIST 32.0, seismic 74.0; `zv_vradam` 14.0 on codrna). The figures to beat (report's table)
are 4.0, 5.5, 5.5, 4.0, 5.5, 14.0 and 10.0. Would another value of what the file fixes help? Grid of 10 settings (step x 1/4 to
4, two decays) around the stored selection, seeds 0 and 1, stored residuals, passes to 1e-6 (`sweep.py`, part `vr`):

| variant | ijcnn1 | realsim | rcv1 | codrna | mushrooms | seismic |
|---|---|---|---|---|---|---|
| as in the file (epsilon 1e-8, inner loop n/b) | 11.0 | 12.0 | 13.0 | 13.0 | 20.9 | 74 |
| epsilon 1e-12 | 12.0 | 30.0 | 31.0 | 17.0 | 26.9 | 70 |
| epsilon 1e-16 | 12.0 | 37.0 | 33.0 | 17.0 | 26.9 | 70 |
| inner loop n/(2b) | 10.0 | 11.5 | 11.5 | 15.0 | 29.6 | not reached |
| inner loop 2n/b | 13.0 | 15.0 | 14.0 | 14.0 | 26.0 | 59 |

On connect4, phishing, w8a, protein and shuttle no variant reaches 1e-6. The best variant stays at least twice above the
figure to beat everywhere. MNIST and sensorless were not run in this grid.

## 4. Fairness

**Tuning budget.** One or two tuned hyperparameters everywhere, 24 settings plus the counted extension (at most 34
in all), as the protocol asks. The recommended value of each paper lies inside the span of the coarse grid for every
tuned hyperparameter, SOAP's `beta2` apart: the span is 0.96 to 0.99, the paper starts from 0.95 and keeps 0.99 at its
smaller batch (p. 19). The selections go up, not down, so nothing is lost.

**Selections at an edge of the tried values** (stored cells, `lam = 1/n`): `sf_dog` alpha 8e-10 on codrna, connect4,
ijcnn1, w8a; `sf_prodigy` gamma 0.0047 on connect4, realsim, w8a; `sf_sfadam` warm-up 0.02 pass on codrna, ijcnn1;
`zm_adopt` lr on w8a (diverges at every larger one); `zp_sophia` gamma 1.27 on rcv1, realsim, w8a; `zp_shampoo` eps on
mushrooms, realsim, sensorless; `zp_soap` beta2 0.996 on protein, rcv1, realsim, sensorless, shuttle, w8a; `zv_mars`
gamma 2.5 on ijcnn1, phishing and lr on shuttle; `zv_vradam` gamma on codrna; `zv_vradam_sr` gamma 0.96 on phishing,
protein. The one extension allowed was used in each case. By Section 3 a wider box cannot bring the first eight
below a figure at 1e-6.

**Choices that cost the baseline something** (my grids, `sweep.py`, seeds 0 and 1, passes to 1e-3, best setting of a small
grid around the stored selection; "-" = not reached by both seeds):

| choice | mushrooms | phishing | ijcnn1 | codrna | w8a | connect4 |
|---|---|---|---|---|---|---|
| DoG, average of eq. (2) (file) | 10.0 | 13.0 | 2.0 | 10.0 | - | 4.0 |
| DoG, polynomial decay 8 (paper's experiments) | 5.0 | 13.0 | 2.5 | 4.5 | 77 | 10.0 |
| MARS, exact, 2b (file) | 5.5 | 23.0 | 6.5 | 6.5 | - | 22.0 |
| MARS, approximate, b (recommended in the paper) | 2.0 | 12.0 | 5.0 | 6.5 | - | 11.0 |
| AdaHessian, `beta2` 0.999 (file) | 62 | 24 | 10.0 | 6.0 | 87 | 22 |
| AdaHessian, `beta2` 0.98 | 14 | 17 | 10.0 | 6.5 | 94 | 19 |
| Shampoo, roots every 50 (file) | 6.0 | 22 | 7.0 | 4.0 | 88 | 12 |
| Shampoo, roots every 20 | 4.5 | 25 | 9.0 | 5.5 | 69 | 14 |
| NAdam, schedule of the protocol (file) | 2.0 | 22 | 5.0 | 4.5 | 18 | not run |
| NAdam, `1/sqrt(t)` | 4.5 | 22 | 7.0 | 6.0 | 27 | not run |
| NAdam, cosine over the budget | 10.0 | 37 | 9.0 | 4.5 | 39 | not run |
| AMSGrad, schedule of the protocol (file) | - | 12.0 | 5.0 | 4.0 | 21 | not run |
| AMSGrad, `1/sqrt(t)` (paper) | 68 | 12.0 | 5.0 | 13.0 | 52 | not run |
| AMSGrad, cosine over the budget | 7.0 | 37 | 9.0 | 5.0 | 61 | not run |

Figure to beat at 1e-3 in the report's table: 1.50, 3.00, 2.50, 1.50, 7.00, 3.50. With DoG chosen for 1e-3, ijcnn1 alone goes
below it (2.0). The schedule of the protocol is the best or equal best of the three at 1e-3 everywhere, except for AMSGrad
on mushrooms: it is not a handicap. At 1e-6, both seeds: no variant except DoG with polynomial decay or last iterate (98
passes) and SOAP (99), on mushrooms. AdaBelief with epsilon 1e-16 instead of 1e-8: 0 to 16 % fewer passes to 1e-3 (five datasets).
SOAP beyond the edge of its box (`beta2` 0.998 and 0.999, six datasets): equal or slower at 1e-3; on w8a, where the stored value is
at the edge, the final gap falls from 3.1e-4 to 2.2e-4. The sweep stopped at its time limit after 880 of 936 runs.

**Selection aimed at 1e-6.** The `zm_*` files are tuned for the gap 1e-3. The `sf_*`, `zp_*` files and `zv_mars` are tuned
for 1e-6, which they do not reach, so their setting is the one with the smallest gap after 100 passes and their figure at
1e-3 is a by-product. Chosen for 1e-3 instead (`sf_low.py`, seeds 0, 1), Schedule-Free Adam takes 2.5 passes on
ijcnn1 (stored 2.75) and 1.5 on codrna (stored 2.5): equal to the figures of the report's table (2.50 and 1.50), not
below them. DoG at `alpha` = 1e-2 takes 2.0 on ijcnn1 (stored 6.0). This is the registered rule (A1.6 b) and it applies to
our method as well, but the 1e-3 column must not be read as "the best that these methods can do at 1e-3".

## 5. Stage B (`lam = 1e-2/n`): not run for these files

No stored cell exists. Spot checks: mushrooms, all methods but plain ADOPT, coarse grids, seed 0 (`ill_mush.py`): best at
1e-6 Schedule-Free Adam 22 and SOAP 25, against 4.0. VRADAM with stored residuals, seeds 0 and 1 (`ill_vradam.py`):
codrna 17 (figure to beat 4.5), ijcnn1 10 (5.5), mushrooms and phishing not within 60 passes; one seed (`ill_one.py`):
rcv1 fails 1e-3 within 48 passes at six settings; protein 14, w8a 20, connect4 4.0 at 1e-3 (to beat: 10.5, 13.0, 3.5).
One cell looked as if it could move: phishing at 1e-3 (5.5 at a setting picked for it, against 6.51). I ran the
registered procedure there (30 settings, ten seeds): **17.0 at 1e-3 and 30.9 at 1e-6 (to beat: 6.51 and 19.0): it does
not move.**

## 6. What to change

1. `zp_adahessian` docstring: replace "the betas of Adam for each task" by "0.999 for image classification and language
   modelling; the paper uses 0.98 for translation and recommendation".
2. Report: state that DoG is judged at the average of its theorem, not at the one of its experiments, and that MARS is
   the exact form, charged 2b, while its authors recommend the approximate one. Better: replace the reported iterate of DoG
   and add the approximate MARS as a file, both cheap; neither can change the 1e-6 or 1e-9 columns.
3. Report: say that these 19 files were run at `lam = 1/n` only, or run them at `lam = 1e-2/n`.
4. `roster.py`: `read=` can name this note for the 19 files.

## 7. Not checked

The authors' code; the seconds; the raw track and other batch sizes; Sophia's warm-up and cosine schedule, SOAP's
warm-up; the edges beyond the values listed; stage B by the registered procedure except one cell; the cells of
SOAP on MNIST (absent) and of the 19 files on news20 and on the stage C datasets (absent).
Scripts: `adam/dev2/auditor/baselines_b/`, to be run from the root of a private copy of the harness (`selections.py` and
`best_by_gap.py` from the repository root).
