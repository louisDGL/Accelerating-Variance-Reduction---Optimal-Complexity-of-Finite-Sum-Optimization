# Revision check of the note (10 December 2026, after commit 2ca439d)

Two independent reviewers read only the passages changed by commit 2ca439d (one on numbers and code, one cold read of
the claims and of the rendering). One adversarial verifier per reviewer then tried to refute each finding and compiled
each proposed replacement in a scratch copy. Four agents, none of which had written the note.

Result: 11 findings, none refuted (9 confirmed, 2 partly: RN2, RC6). No wrong number. Two findings are major (RC1, RC2):
they concern what a reader infers, not a false figure.

## Findings, verdicts, what was done

| id | sev. | verdict | finding | what was done |
|---|---|---|---|---|
| RN1 | minor | confirmed | Costs: "hence ... 2.67" does not follow from the printed second moments (2 x 2.662 / 2.000 = 2.66); the macro uses covariance traces at G = 0 | sentence rewritten: the variance ratio is stated first, with its definition ("formal: twice the ratio of the step covariances at G = 0, Muon's slope at batch 2b being sqrt 2 times larger"); the second moments are no longer printed |
| RN2 | minor | partly | Newton-Schulz: "stays below 0.34 %" states estimate + 2 s.e. of an unresolved zero as a fact | the sentence now prints the estimate and its standard error: "(0.167 +- 0.085) % of Muon's at batch 2b at b = 8" |
| RN3 | minor | confirmed | box: "SGD ... is ahead" has lost its object | "is ahead of R2" |
| RC1 | major | confirmed | box (ii) and Costs suggest that noise turns a ninefold bias gain into "0.56 times as far"; in fact the bias itself, measured as a distance to the minimizer, is 0.56 of Muon's at b = 8 | see "Extension" below: the bias in distance is now in the box, in the text, in the figure and in the result files |
| RC2 | major | confirmed | without replacement: the with-replacement control (1.4 %) sits unexplained next to the exact-law value (0.040 %) of the same dimension and batch size | the population is named: "n draws of Exp(1) - 1" |
| RC3 | minor | confirmed | same as RN3 | same |
| RC4 | minor | confirmed | box: the cooldown ratios are ratios of squared distances, next to ratios of distances | "times Muon's squared error" in the box and in the cooldown paragraph |
| RC5 | minor | confirmed | same as RN2 | same |
| RC6 | minor | partly (older than the revision) | "There ||grad F||_* decays": "There" points at the two other instances | "Its ||grad F||_* decays" |
| RC7 | minor | confirmed | "with the step of Table 1" reads as the step of R2 | "that of SGD, unbiased here, with the step of Table 1 is ... times closer than R2" |
| RC8 | minor | confirmed | panel (c): the enlarged upper-limit triangle (momentum 0.9, b = 8) hides the resolved point of momentum 0.5 | the resolved points are drawn above the triangle (zorder) |

## Extension of RC1: the bias in distance to the minimizer

RC1 was checked in the data and then measured where it matters, at the zeros of the mean fields.

On these least-squares problems grad F = (W - W_*) Sigma, with Sigma the input covariance. A ratio of gradient norms and
a ratio of distances to the minimizer therefore differ when the two deviations do not point the same way. They do not:
for b >= 2 the residual of the corrected zero lies mostly along the eigenvector of Sigma with the smallest eigenvalue
(0.088 against 1.00 on the instance of Figure 3), which the gradient norm weighs 11 times less.

New statistics (code: `tb_merge.py`, functions `dist_ratio` and `flat_share`; the three result files were rebuilt from the
shards, and every value they held before is unchanged, checked key by key):

- `phaseB_zeros.json`: `dist_of_mean_root`, its jackknife s.e., `dist_ratio_to_muon_2b` (paired jackknife), `flat_share`,
  `sigma_eigenvalues`, for the three instances;
- `phaseB_runs.json`: `dist_ratio_to_muon_2b` (jackknife over the chains of both methods) and `flat_share` at each
  checkpoint;
- `phaseD_momentum.json`: the same two keys.

Corrected zero over the zero of Muon at batch 2b, instance of Figure 3:

| b | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| ratio of gradient norms, % | 61.6 | 24.1 | 14.1 | 11.1 | 8.4 | 6.4 | 4.5 |
| ratio of distances, % | 63.8 +- 0.2 | 50.0 +- 0.6 | 60.4 +- 0.5 | 55.7 +- 0.8 | 35.3 +- 0.6 | 19.8 +- 0.8 | 10.0 +- 0.9 |
| share of the squared distance of the corrected zero along the flattest eigenvector, % | 13.2 | 82.8 | 97.9 | 99.6 | 96.9 | 89.0 | 81.0 |
| same share for Muon at batch 2b, % | 5.3 | 17.7 | 37.1 | 57.0 | 68.0 | 73.3 | 75.1 |
| weight 2, ratio of distances, % | 79.7 | 67.5 | 71.4 | 71.1 | 62.2 | 54.8 | 49.9 |

Two other instances, ratio of distances: 36 and 35 % at b = 8, 9 and 13 % at b = 32. Between b = 8 and 64 the distance of
the corrected zero decays like b^(-1.69 +- 0.05), that of Muon at batch 2b like b^(-0.86).

Runs (pooled tail average of R2 over that of Muon at batch 2b, in distance): 55.7 +- 0.3 % at b = 8, 18.2 +- 0.4 % at
b = 32, in agreement with the zeros. So "one run ends 0.56 times as far" at b = 8 is the ratio of the biases in distance,
not an effect of the noise; the noise matters at b = 32 (0.18 becomes 0.25).

Momentum (R2 over momentum Muon at batch 2b, b = 8, in distance): 39.5 +- 0.6 % at beta = 0.5 and 13.2 +- 2.4 % at
beta = 0.9, against signed fractions of the gradient of 4.3 and 3.6 %. The box now quotes the distance.

Talk's 8 x 40 benchmark (b = 16): 0.40 in distance (square root of the ratio of squared biases, 0.4048 +- 0.0014), 0.30 in
gradient norm.

## What changed in the note

- Verdict line: "The idea removes the first-order bias; in distance to the minimizer the gain is modest at small
  batches, and it is not a substitute for the SAGA table."
- Box (i): the three ratios of distances next to the three ratios of gradient norms, the reason in one clause, and the
  momentum result in distance. Box (ii): the tail average of one run "near the bias ratios above"; the 8 x 40 benchmark
  in both metrics; "squared error"; "ahead of R2".
- Finite-sum paragraph: one passage on the zeros in distance (four batch sizes, the other instances, the weight 2, the
  identity grad F = (W - W_*) Sigma, the eigenvalues, the share along the flattest eigenvector), one sentence on the runs.
- Momentum paragraph: the two ratios in distance at b = 8.
- Figure, panel (c): dash-dotted curve "distance" (the corrected zeros in distance to the minimizer, bars of two s.e.);
  axis label "bias relative to Muon(2b)"; caption updated.
- 83 new macros (1100 in all); the 1017 earlier ones are unchanged.

## What was cut to stay on two pages

The additions cost about eleven lines. Paid by:

- header on one line (the path of the master document moved to Section 1);
- box (i): the list of hypotheses (it is in the Status paragraph);
- mean-field paragraph: the numbers of pairs, "along 11^T by symmetry", "first order: 0.2265" (it is in Section 1),
  "where it is resolved", "as in dimension one below b = 64", the description of the 26 directions;
- finite-sum paragraph: "the dependence on the iterate is not covered" (the sentence keeps "at a fixed iterate");
- momentum paragraph: the signed fractions at b = 1, 2, 4 (panel (c) shows the ratios of norms; the macros remain);
- cooldown paragraph: "a table changes the regime" (Table 2 shows it);
- Costs: the three second moments (see RN1);
- Limits: "mean field" twice, "asymptotic regime is not reached" shortened;
- layout: `\linespread{0.97}` (was 0.98), top and bottom margins 8 and 8.5 mm (were 9 and 9.5 mm).

Nothing that was cut is a caveat of the verdict. The note compiles to two pages, no overfull box, no error; it is full
(one more line gives a third page).
