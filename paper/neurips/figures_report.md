# Figures audit report

Run on 2026-12-06 from the project root with `/Users/belineyuan/miniconda3/envs/BIOEC249/bin/python`, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1. No script or data file edited, nothing committed. Raw stdout/stderr logs: `/private/tmp/claude-501/s/325695364908/scratchpad/logs/<script>.out|.err`. md5 lists: `.../scratchpad/md5_before.txt`, `md5_after.txt`.

Git status before: only untracked `paper/detailed_3_1.pdf`, `paper/detailed_3_1.tex`, `paper/neurips/`, `paper/neuroips_template/`, `work/` (no modified files).
Git status after: the same untracked entries, plus 29 modified tracked figure files (listed under each script). `git diff --stat` reports 29 files, 0 insertions/0 deletions (binary).

## General findings

- Environment: matplotlib in BIOEC249 is newer than the figE3 script expects (`QuadContourSet.collections` removed), and no LaTeX is installed, so every script using `main_style.py` (`text.usetex=True`: figM1-figM4) fails at the first text rendering.
- PNG comparison (before = git HEAD, after = regenerated, pixel-wise with PIL): figS1/figS2/figS3 PNGs are pixel-identical (S1 main and s3: 13 pixels differ by 1 grey level) and the PDF md5 change is metadata only. figP4_recipe, figE4_recipe_pipeline, figR1_classical_talk, figP2a_constants PNGs differ in many pixels; I opened old and new versions: the data, curves, labels and numbers are the same, the differences are font/hinting/tick-label alignment and mathtext spacing (renderer/matplotlib version), and for figP2a_constants the canvas height changed from 493 to 501 px. No visible change of content in any of them. The PDFs of figP2, figP3, figP5 changed md5 with identical-looking PNGs (figP2_geometry.png, figP3_noise.png, figP5_mnist.png have unchanged md5), and figP5_mnist.pdf has the same byte size: this is PDF metadata (creation date) only.
- Pre-existing PNGs for the 6 scripts that failed (R1, E3, M1-M4) were left untouched and are of Nov 28 - Dec 1; they cannot be confirmed up to date by regeneration.

## Per script

### paper/scripts/make_figR1_classical.py

- Output files: `paper/figures/figR1_classical.pdf`, `paper/figures/figR1_classical.png`
- Data read: results/B3.pkl (MISSING), results/B3_summary.json (present), digest muon/results/digest.md
- Status: **FAILED**
- Error: FileNotFoundError: results/B3.pkl (line 84, load_runs). The script has no in-memory fallback. Not rebuilt, as instructed.
- md5 before -> after:
- `paper/figures/figR1_classical.pdf`: 7b8df675d2729bd26be3817f5e2f0145 -> 7b8df675d2729bd26be3817f5e2f0145 (UNCHANGED)
- `paper/figures/figR1_classical.png`: 5ce5d54514023e1fc81e199bfb76fdba -> 5ce5d54514023e1fc81e199bfb76fdba (UNCHANGED)
- Figure content: Existing figure (stale-by-date Nov 28, not regenerated): three panels, SAGA on logistic regression n=1000, d=50. (a) SAGA mean squared distance against the Prop. 5.9 bound and the (mu_eff, L_eff) bound, kappa=1e4; (b) exact/certified rate ratio against kappa for alpha=0,1,2, rising to ~200; (c) share of the log-gap carried by inequalities I1-I5 against kappa. y-label of (a) still reads eta*.
- Internal checks: None reached (script died before any check).

Stdout (complete):

```
(empty)
```

### paper/scripts/make_figP2_geometry.py

- Output files: `paper/figures/figP2_geometry.pdf`, `paper/figures/figP2_geometry.png`
- Data read: muon/results/M7_summary.json, M1_summary.json, M3_summary.json, M6_summary.json, muon/results/digest.md (all present)
- Status: **OK**
- md5 before -> after:
- `paper/figures/figP2_geometry.pdf`: f1d48b51c5933c3cd1d4e0519f3665aa -> 96d69f12c3bd1e3d175542d4dfb011f7 (CHANGED)
- `paper/figures/figP2_geometry.png`: 37c9562d43c49d06ab6551ea0e4b4400 -> 37c9562d43c49d06ab6551ea0e4b4400 (UNCHANGED)
- Figure content: Panel (a): per-sample condition number R_P^2/mu_P of SAGA in the identity, one-shot polar and covariance metrics on six instances, global (filled) against local (open); fixed metrics lower the constant by up to 163x for least squares. Panel (b): passes to 1e-6 of Euclidean vs orthogonalized SAGA families on soft-cond and ls-cond, with the SAGA-Muon (joint) ls-cond whisker running off the axis (1 of 10 seeds not reaching 1e-6).
- Internal checks: PASSED: 36 values of (a) compared with digest tables 'Conditioning in the frozen polar metric', 0 disagreements; 56 cells of (b)/(M3, M6, M1 tables) compared, 0 disagreements; layout checks ok; Theorem 1 check (softmax ratio >= 1) gives 1.0000.

Stdout (complete):

```
(a) per-sample condition number R_P^2/mu_P: global (certified) / local (at the optimum); for the two fixed metrics the best value over the floors of the gains, with the floor that attains it
    soft-mem  identity: 1000 / 863; one-shot polar metric: 1419 / 547 (f=1 / f=0.3); covariance metric: 1000 / 362 (f=1 / f=0.1)
    soft-cond identity: 10000 / 9659; one-shot polar metric: 10680 / 2634 (f=1 / f=0.3); covariance metric: 10000 / 551 (f=1 / f=0.01)
    soft-sq   identity: 10000 / 9214; one-shot polar metric: 10013 / 1327 (f=1 / f=0.03); covariance metric: 10000 / 1166 (f=1 / f=0.03)
    ls-mem    identity: 476 / 476; one-shot polar metric: 300 / 300 (f=0.3 / f=0.3); covariance metric: 62 / 62 (f=0 / f=0)
    ls-cond   identity: 7297 / 7297; one-shot polar metric: 1614 / 1614 (f=0.3 / f=0.3); covariance metric: 45 / 45 (f=0 / f=0)
    ls-orth   identity: 4364 / 4364; one-shot polar metric: 42 / 42 (f=0 / f=0); covariance metric: 39 / 39 (f=0 / f=0)
    softmax: smallest ratio (best certified constant of a fixed metric) / (Euclidean certified constant) = 1.0000 (Theorem 1 predicts >= 1)
    soft-mem: best local constant 362 against Euclidean global 1000 (factor 2.8)
    soft-cond: best local constant 551 against Euclidean global 10000 (factor 18.2)
    soft-sq: best local constant 1166 against Euclidean global 10000 (factor 8.6)
    ls-mem: best certified constant of a fixed metric 62 against Euclidean 476 (factor 7.6)
    ls-cond: best certified constant of a fixed metric 45 against Euclidean 7297 (factor 163.2)
    ls-orth: best certified constant of a fixed metric 39 against Euclidean 4364 (factor 110.8)
digest check of (a) (tables 'Conditioning in the frozen polar metric'): 36 values compared, 0 disagreement(s)
(c) tuned steps. Source: M1_summary.json, [<instance>]['rows'][family]['summary']['1e-06'] and ['confirm_passes'] (passes to the relative squared distance 1e-06; selected step of each family run on the confirmation seeds 10..19; budget 300 passes).
    soft-cond (softmax): softmax, n = 200, d = 40, K = 8, kappa = 10000, alpha = 2, data seed 0
    ls-cond (least squares): ls, n = 200, d = 40, K = 8, kappa = 10000, alpha = 2, data seed 0
    - SAGA  [group 'euclid': Euclidean]
        soft-cond median 69.55 (digest format: 69.5), min 69.4, max 69.7, reached 10/10; sorted seeds: 69.4, 69.4, 69.5, 69.5, 69.5, 69.6, 69.6, 69.6, 69.6, 69.7; selected step: gamma=4/R2
        ls-cond   median 98.70 (digest format: 98.7), min 98.3, max 99.1, reached 10/10; sorted seeds: 98.3, 98.4, 98.5, 98.6, 98.7, 98.7, 98.8, 98.8, 99.0, 99.1; selected step: gamma=2/R2
    - B-SAGA  [group 'euclid': Euclidean]
        soft-cond median 33.80 (digest format: 33.8), min 27.5, max 46.3, reached 10/10; sorted seeds: 27.5, 28.4, 28.9, 32.2, 33.2, 34.4, 38.3, 40.6, 40.6, 46.3; selected step: theta=0.2, gamma=16/R2
        ls-cond   median 31.90 (digest format: 31.9), min 30.4, max 36.7, reached 10/10; sorted seeds: 30.4, 30.7, 31.1, 31.5, 31.7, 32.1, 32.1, 32.9, 34.1, 36.7; selected step: theta=0.1, gamma=8/R2
    - IS-B-SAGA  [group 'euclid': Euclidean]
        soft-cond median 25.70 (digest format: 25.7), min 23.8, max 27.7, reached 10/10; sorted seeds: 23.8, 24.1, 25.2, 25.4, 25.6, 25.8, 25.8, 26.0, 26.4, 27.7; selected step: theta=0.2, gamma=16/R2
        ls-cond   median 27.60 (digest format: 27.6), min 26.6, max 29.1, reached 10/10; sorted seeds: 26.6, 26.9, 27.0, 27.2, 27.4, 27.8, 28.0, 28.6, 28.6, 29.1; selected step: theta=0.2, gamma=8/R2
    - cov-metric B-SAGA  [group 'euclid': Euclidean]
        soft-cond median 15.05 (digest format: 15.1), min 14.4, max 17.1, reached 10/10; sorted seeds: 14.4, 14.8, 14.9, 14.9, 15.0, 15.1, 15.9, 16.0, 16.5, 17.1; selected step: theta=0.6, metric_floor=0.01, c_metric=1
        ls-cond   median 16.05 (digest format: 16.1), min 14.3, max 21.1, reached 10/10; sorted seeds: 14.3, 14.3, 14.6, 14.9, 16.0, 16.1, 16.5, 16.9, 17.2, 21.1; selected step: theta=0.6, metric_floor=0, c_metric=0.25
    - SAGA-Muon (joint)  [group 'spectral': orthogonalized]
        soft-cond median 29.00 (digest format: 29.0), min 26.9, max 32.3, reached 10/10; sorted seeds: 26.9, 28.6, 28.7, 28.9, 29.0, 29.0, 30.2, 30.6, 31.1, 32.3; selected step: gamma=0.5/R2_op
        ls-cond   median 43.55 (digest format: 43.5), min 29.5, max inf, reached 9/10; sorted seeds: 29.5, 30.2, 31.0, 31.9, 32.0, 55.1, 57.2, 171.3, 203.2, inf; selected step: gamma=0.125/R2_op
                  -> 1 seed(s) do not reach 1e-06 within 300 passes (final relative squared distance 3.3e-06): the whisker runs to the right edge of the axis (300 passes = the budget)
    - soft SAGA-Muon  [group 'spectral': orthogonalized]
        soft-cond median 23.85 (digest format: 23.9), min 22.1, max 28.8, reached 10/10; sorted seeds: 22.1, 23.1, 23.2, 23.4, 23.7, 24.0, 24.1, 25.6, 26.8, 28.8; selected step: eps_innov=0.1, gamma=2/R2_op
        ls-cond   median 29.80 (digest format: 29.8), min 26.9, max 30.6, reached 10/10; sorted seeds: 26.9, 29.4, 29.5, 29.7, 29.8, 29.8, 29.8, 29.9, 30.0, 30.6; selected step: eps_innov=0.03, gamma=0.5/R2_op
    - one-shot polar-metric B-SAGA  [group 'spectral': orthogonalized]
        soft-cond median 22.05 (digest format: 22.1), min 20.8, max 25.5, reached 10/10; sorted seeds: 20.8, 21.1, 21.4, 21.9, 22.0, 22.1, 22.2, 22.7, 23.3, 25.5; selected step: theta=0.3, metric_floor=0.3, c_metric=4
        ls-cond   median 24.35 (digest format: 24.4), min 23.4, max 25.8, reached 10/10; sorted seeds: 23.4, 23.5, 24.2, 24.2, 24.3, 24.4, 24.9, 25.2, 25.8, 25.8; selected step: theta=0.3, metric_floor=0.3, c_metric=2
digest check (muon/results/digest.md): 56 cells compared, 0 disagreement(s).
    (a) M3 table of soft-mem, columns 'reached from W_0 = 0' and 'stationary level': 8/8 cells equal
    (b) M6 table 'softmax, kappa/n = 1', columns 'passes to target' and 'final rel. sq. distance': 6/6 cells equal
    (c) M1 overview table and M1 tables of soft-cond and ls-cond, columns 'passes to 1e-06' and 'hit': 42/42 cells equal
layout checks (legends inside the axes and away from the data, titles apart): ok
   6.82 x 2.57 in; included at 6.5 in: scale 0.95, height 2.45 in, smallest text 7.5 pt -> 7.2 pt
saved figures/figP2_geometry.{png,pdf}
```

### paper/scripts/make_figP3_noise.py

- Output files: `paper/figures/figP3_noise.pdf`, `paper/figures/figP3_noise.png`
- Data read: muon/results/M3_summary.json, M6_summary.json, muon/theory_checks/paper_figures_data.json (cache, keys present), muon/results/digest.md
- Status: **OK**
- md5 before -> after:
- `paper/figures/figP3_noise.pdf`: 4371aa87a7a440e7e7894ddb2b9c0529 -> 2eb16140bcc16639cc3c1396ffa48c92 (CHANGED)
- `paper/figures/figP3_noise.png`: da1befdcccd66c51f0ffb3f5e0624e78 -> da1befdcccd66c51f0ffb3f5e0624e78 (UNCHANGED)
- Figure content: (a) Relative squared distance against passes on softmax soft-mem: SAGA estimator with fixed length stalls near 5e-7, nuclear-scaled length goes to 1e-27, while Muon and the minibatch nuclear-scaled run stay at 1e-2 to 1e-1. (b) Least squares with skewed residuals: minibatch polar steps converge to the LAD solution (distance stays 0.17 from LS), SAGA estimator to LS (~2e-4). (c) b times the nuclear norm of the gradient at the limit point rises from 0.17 to 0.30 for minibatch runs and is 0 for SAGA estimator.
- Internal checks: PASSED: digest check 56 cells compared, 0 disagreements; SAGA-Muon run of (b) equals the 'nuclear-scaled' run of (a) (relative difference 0.0); largest relative gap runs vs mean-field zeros 0.046; layout ok.

Stdout (complete):

```
(a) two floors. Source: M3_summary.json, results['soft-mem'][<key>]['trace'] (runs from W_0 = 0, 60 passes, algorithm seed 0; the experiment has seeds [0, 1, 2]).
    instance: softmax, n = 1000, d = 50, K = 10, kappa = 1000, alpha = 1, data seed 0; minibatch methods use b = 32.
    y = ||W - W_*||_F^2 / ||W_*||_F^2, x = passes (per-sample gradient evaluations / n). Values at the recorded point nearest to the pass named.
    - SAGA est., fixed length  [key 'SAGA est., fixed length 1e-2', est=saga,len=fixed; blue, solid line; 240 points, first at pass 1]
        pass 9.90: 2.90e-05; pass 29.90: 5.44e-07; pass 60.00: 4.75e-07; largest value 1.00 at pass 1
        final level (median over passes 50.4-60): seed 0: 4.61e-07; 3 seeds, median [min, max]: 4.6e-07 [4.6e-07, 4.6e-07]
        stationary level (run started 1e-14 from W_*, not drawn), median [min, max]: 4.6e-07 [4.5e-07, 4.6e-07]
    - SAGA est., nuclear-scaled  [key 'SAGA est., nuclear-scaled', est=saga,len=sharp; orange, solid line; 240 points, first at pass 1]
        pass 9.90: 2.44e-05; pass 29.90: 2.00e-15; pass 60.00: 2.21e-29; largest value 1.98 at pass 1.5
        final level (median over passes 50.4-60): seed 0: 6.60e-28; 3 seeds, median [min, max]: 2.0e-27 [6.6e-28, 5.1e-27]
        stationary level (run started 1e-14 from W_*, not drawn), median [min, max]: 4.4e-26 [8.1e-27, 1.6e-25]; below 1e-24 (bottom of the axis) from pass 48.6
    - Muon, b = 32  [key 'Muon b=32, lr 1e-2', muon; magenta, broken line; 240 points, first at pass 0]
        pass 10.08: 5.79e-01; pass 29.86: 1.37e-01; pass 60.00: 1.27e-02; largest value 1.00 at pass 0
        final level (median over passes 50.2-60): seed 0: 1.67e-02; 3 seeds, median [min, max]: 1.7e-02 [1.6e-02, 1.7e-02]
        stationary level (run started 1e-14 from W_*, not drawn), median [min, max]: 5.7e-03 [5.1e-03, 6.0e-03]
    - minibatch, nuclear-scaled  [key 'minibatch b=32, nuclear-scaled', est=sgd,len=sharp; red, broken line; 240 points, first at pass 0]
        pass 10.08: 1.19e-01; pass 29.86: 1.20e-01; pass 60.00: 1.29e-01; largest value 1.00 at pass 0
        final level (median over passes 50.2-60): seed 0: 1.26e-01; 3 seeds, median [min, max]: 1.3e-01 [1.2e-01, 1.3e-01]
        stationary level (run started 1e-14 from W_*, not drawn), median [min, max]: 1.2e-01 [1.2e-01, 1.3e-01]
(b) SAGA-Muon and MISO. Source: M6_summary.json, results['softmax, kappa/n = 1']['rows'][<key>]['trace'] (fixed untuned parameters, 40 passes, same sampled indices, algorithm seed 0; the experiment has seeds [0, 1, 2]).
    instance: softmax, n = 1000, d = 50, K = 10, kappa = 1000, alpha = 1, data seed 0 (the instance of (a)); same axes as (a).
    - SAGA, c = 1/4  [key 'SAGA (Euclidean), c = 1/4'; 240 points, first at pass 1]
        passes to 1e-06: seed 0: 20.1 (first point of the drawn trace below 1e-06: 20.1); 3 seeds, median [min, max]: 20.2 [20.1, 20.2]
        at pass 40: 3.90e-12 (seed 0); final value, 3 seeds, median: 4.1e-12; largest value 1.00 at pass 1
    - MISO  [key 'MISO (delta = 1)'; 240 points, first at pass 1]
        passes to 1e-06: seed 0: 12.0 (first point of the drawn trace below 1e-06: 12.1); 3 seeds, median [min, max]: 11.9 [11.5, 12.0]
        at pass 40: 3.24e-19 (seed 0); final value, 3 seeds, median: 6.5e-20; largest value 4.68 at pass 1.2
    - SAGA-Muon, c = 1/4  [key 'joint SAGA-Muon, c = 1/4'; 240 points, first at pass 1]
        passes to 1e-06: seed 0: 11.8 (first point of the drawn trace below 1e-06: 11.8); 3 seeds, median [min, max]: 11.8 [11.7, 13.2]
        at pass 40: 1.46e-20 (seed 0); final value, 3 seeds, median: 1.5e-20; largest value 1.98 at pass 1.5
    MISO against SAGA-Muon on the 240 common recorded passes (ratio of the two traces, >= 1):
        largest ratio over the run: 59.7 at pass 24.0 (MISO 2.36e-10, SAGA-Muon 3.96e-12; relative difference |a - b| / max(a, b) = 0.983)
        passes (0, 2]: largest ratio 6.73 at pass 1.2 (MISO 4.68e+00, SAGA-Muon 6.95e-01); median ratio 1.73
        passes (2, 12]: largest ratio 1.83 at pass 8.5 (MISO 2.33e-04, SAGA-Muon 1.28e-04); median ratio 1.10
        passes (12, 20]: largest ratio 7.26 at pass 15.8 (MISO 1.16e-07, SAGA-Muon 1.60e-08); median ratio 1.76
        passes (20, 40]: largest ratio 59.68 at pass 24.0 (MISO 2.36e-10, SAGA-Muon 3.96e-12); median ratio 17.00
        from pass 2 to the crossing of 1e-06: largest ratio 1.83 at pass 8.5; median ratio 1.11
        SAGA-Muon is below MISO at every recorded pass from 19.9 on.
    the SAGA-Muon run of (b) and the 'SAGA est., nuclear-scaled' run of (a): largest relative difference on the 98 passes recorded in both traces = 0.0e+00 (same run).
digest check (muon/results/digest.md): 56 cells compared, 0 disagreement(s).
    (a) M3 table of soft-mem, columns 'reached from W_0 = 0' and 'stationary level': 8/8 cells equal
    (b) M6 table 'softmax, kappa/n = 1', columns 'passes to target' and 'final rel. sq. distance': 6/6 cells equal
    (c) M1 overview table and M1 tables of soft-cond and ls-cond, columns 'passes to 1e-06' and 'hit': 42/42 cells equal
(c) batch one: 25 checkpoints from 200 to 100000 iterations; at the last one: minibatch to LS 0.1689, minibatch to LAD 0.002609, SAGA to LS 0.0002147
(d) b, zero of the mean field, runs, SAGA estimator (nuclear norm of the gradient at the limit point):
    b =   1: root 0.1683 (b x 0.168), runs 0.1659 (b x 0.166), SAGA 2.13e-15
    b =   2: root 0.1202 (b x 0.240), runs 0.1176 (b x 0.235), SAGA 1.91e-15
    b =   4: root 0.06894 (b x 0.276), runs 0.06797 (b x 0.272), SAGA 1.91e-15
    b =   8: root 0.0356 (b x 0.285), runs 0.03517 (b x 0.281), SAGA 1.96e-15
    b =  16: root 0.01895 (b x 0.303), runs 0.01823 (b x 0.292), SAGA 1.84e-15
    b =  32: root 0.009622 (b x 0.308), runs 0.009176 (b x 0.294), SAGA 2.37e-15
    largest relative gap between the runs and the zero of the mean field: 0.046
layout checks (legends inside the axes and away from the data): ok
   6.82 x 2.57 in; included at 6.5 in: scale 0.95, height 2.44 in, smallest text 7.5 pt -> 7.1 pt
saved figures/figP3_noise.{png,pdf}
```

### paper/scripts/make_figP4_recipe.py

- Output files: `paper/figures/figP4_recipe.pdf`, `paper/figures/figP4_recipe.png`
- Data read: muon/results/M9_summary.json, M5b/M9b results (loaders in script; ran without error so all present)
- Status: **OK**
- md5 before -> after:
- `paper/figures/figP4_recipe.pdf`: 02e3e92f27dced76dd3654c48f2e3ba3 -> 7620dd29e49286caa8ac25fb8854a893 (CHANGED)
- `paper/figures/figP4_recipe.png`: 8216fbf1425f390f5bdfa7c9ef9f9032 -> 05ceab4e298727cca3909fdb91e25ca6 (CHANGED)
- Figure content: (a) ls-cond, b=1: with a SAGA table, exact polar reaches ~1e-29 and Muon's ns5 reaches 1e-18 (4e-30 with eps=1e-30), while minibatch and MARS-M without a table stall at 8-15 % of the initial squared distance. (b) Passes to 1e-6 for b=1,16,32: spectral map is fastest (ratio to SAGA/B-SAGA 0.41-0.84), control map in between. (c) Passes to 1e-9 vs batch size for independent vs permutation sampling on soft-mem, ls-mem and the model.
- Internal checks: No digest comparison printed by this script; only the layout/size check (smallest text 7.1 pt).

Stdout (complete):

```
(a) ls-cond, batch one, median over the seeds; lowest and final relative squared distance per seed
  exact polar factor                 {"estimator": "saga", "batch": 1, "orth": "svd", "schedule": "geometric", "lr_decay": 0.8, "lr": 0.3}
      lowest: 3.8e-29, 2.4e-29, 1.4e-29, 2.3e-29, 1.7e-29; final: 3.79e-29, 2.37e-29, 1.43e-29, 2.27e-29, 1.7e-29
  Muon's recipe (ns5)                {"estimator": "saga", "batch": 1, "orth": "ns5", "nesterov": true, "schedule": "geometric", "lr_decay": 0.8, "lr": 0.1}
      lowest: 1.3e-18, 1e-18, 1.1e-18, 1e-18, 1.4e-18; final: 1.32e-18, 1e-18, 1.09e-18, 1.04e-18, 1.43e-18
  the same, eps = 1e-30              {"estimator": "saga", "batch": 1, "orth": "ns5", "nesterov": true, "orth_kw": {"eps": 1e-30}, "schedule": "geometric", "lr_decay": 0.8, "lr": 0.1}
      lowest: 4.6e-30, 3.2e-30, 4.3e-30, 4e-30, 4.1e-30; final: 4.57e-30, 3.25e-30, 4.37e-30, 4.03e-30, 4.07e-30
  minibatch gradient                 {"estimator": "sgd", "batch": 1, "orth": "ns5", "nesterov": true, "schedule": "geometric", "lr_decay": 0.75, "lr": 0.3}
      lowest: 0.083, 0.081, 0.078, 0.091, 0.088; final: 0.083, 0.0807, 0.0778, 0.0912, 0.0878
  MARS-M                             {"batch": 1, "lr": 0.3, "orth": "ns5", "schedule": ["geometric", 0.75, 100.0]}
      lowest: 0.15, 0.11, 0.098, 0.14, 0.13; final: 0.149, 0.112, 0.0979, 0.136, 0.129
(b) passes to 1e-06: median (seeds reaching the target / seeds)
  soft-cond b =  1: spectral polar+N 21.4 (7/10); control frob 22.9 (10/10); euclid B-SAGA 27.1 (10/10); spectral/control 0.94, spectral/euclid 0.79
  soft-cond b = 16: spectral polar 22.4 (10/10); control frob+N 27.8 (10/10); euclid B-SAGA 31.0 (10/10); spectral/control 0.80, spectral/euclid 0.72
  soft-cond b = 32: spectral polar 25.7 (10/10); control frob+N 30.5 (10/10); euclid B-SAGA 36.4 (10/10); spectral/control 0.84, spectral/euclid 0.71
  ls-cond   b =  1: spectral polar+N 26.8 (10/10); control frob 29.0 (10/10); euclid B-SAGA 31.9 (10/10); spectral/control 0.92, spectral/euclid 0.84
  ls-cond   b = 16: spectral polar 27.7 (9/10); control frob+N 38.9 (10/10); euclid B-SAGA 51.2 (10/10); spectral/control 0.71, spectral/euclid 0.54
  ls-cond   b = 32: spectral polar 30.8 (10/10); control frob+N 53.2 (10/10); euclid B-SAGA 75.4 (10/10); spectral/control 0.58, spectral/euclid 0.41
(c) passes to 1e-09 at the fastest rho: median [min, max]; rho_star
  soft-mem  b =  1 iid      : 18.2 [17.6, 19.6] at rho 0.368; rho_star 0.43
  soft-mem  b =  1 reshuffle: 11.2 [11.1, 11.2] at rho 0.368; rho_star 0.32
  soft-mem  b =  5 iid      : 17.7 [17.5, 17.9] at rho 0.43; rho_star 0.368
  soft-mem  b =  5 reshuffle: 10.4 [10.3, 11.1] at rho 0.22; rho_star 0.22
  soft-mem  b = 20 iid      : 17.9 [16.9, 19.0] at rho 0.32; rho_star 0.32
  soft-mem  b = 20 reshuffle: 9.1 [9.1, 9.1] at rho 0.1; rho_star 0.1
  soft-mem  b = 50 iid      : 16.7 [16.0, 18.3] at rho 0.27; rho_star 0.27
  soft-mem  b = 50 reshuffle: 10.4 [10.4, 10.5] at rho 0.135; rho_star 0.135
  ls-mem    b =  1 iid      : 23.3 [22.6, 23.7] at rho 0.43; rho_star 0.61
  ls-mem    b =  1 reshuffle: 19.8 [19.8, 19.8] at rho 0.32; rho_star 0.32
  ls-mem    b =  5 iid      : 20.7 [20.2, 22.1] at rho 0.43; rho_star 0.43
  ls-mem    b =  5 reshuffle: 16.7 [16.6, 16.7] at rho 0.27; rho_star 0.43
  ls-mem    b = 20 iid      : 20.0 [18.7, 22.6] at rho 0.368; rho_star 0.368
  ls-mem    b = 20 reshuffle: 11.3 [11.3, 11.4] at rho 0.18; rho_star 0.18
  ls-mem    b = 50 iid      : 19.1 [19.0, 19.7] at rho 0.368; rho_star 0.32
  ls-mem    b = 50 reshuffle: 12.2 [12.1, 12.2] at rho 0.18; rho_star 0.18
  model     b =  1 iid      : 10.5 [9.3, 11.9] at rho 0.5; rho_star 0.32
  model     b =  1 reshuffle: 7.1 [7.1, 8.4] at rho 0.27; rho_star 0.18
  model     b =  5 iid      : 9.4 [8.4, 12.0] at rho 0.368; rho_star 0.32
  model     b =  5 reshuffle: 9.1 [8.2, 10.1] at rho 0.27; rho_star 0.18
  model     b = 20 iid      : 8.7 [7.2, 12.8] at rho 0.18; rho_star 0.22
  model     b = 20 reshuffle: 9.4 [9.4, 11.2] at rho 0.22; rho_star 0.22
  model     b = 50 iid      : 7.0 [5.2, 15.2] at rho 0.32; rho_star 0.22
  model     b = 50 reshuffle: 9.1 [6.3, 13.2] at rho 0.27; rho_star 0.22
   6.88 x 2.82 in; included at 6.5 in: scale 0.95, height 2.66 in, smallest text 7.5 pt -> 7.1 pt
saved figures/figP4_recipe.{png,pdf}
```

### paper/scripts/make_figP5_mnist.py

- Output files: `paper/figures/figP5_mnist.pdf`, `paper/figures/figP5_mnist.png`
- Data read: muon/results/SVRG_mnist.json (present)
- Status: **OK**
- md5 before -> after:
- `paper/figures/figP5_mnist.pdf`: 9e12f2a0f4e737d74890f88c5c34efce -> 179cfa5cc69a2b99b4e6d8df315cffe4 (CHANGED)
- `paper/figures/figP5_mnist.png`: 83b99dd48fd522cebcde2013f3d6a703 -> 83b99dd48fd522cebcde2013f3d6a703 (UNCHANGED)
- Figure content: Optimality gap F(W)-F_ref (median, IQR band) against gradient passes on ridge softmax MNIST (n=60000, b=128) for SVRG, L-SVRG, SAGA, L-SVRG-Muon and SAGA-Muon. SAGA-Muon is far fastest (reaches 1e-6 at 23 passes, below the reference error bound 1.9e-11 at 56 passes, final gap 7.6e-13) while SAGA reaches 3.8e-7 at 65 passes and the SVRG variants stay near 1e-4 to 1e-3.
- Internal checks: No digest check; the script prints the numbers quoted in the paper text.

Stdout (complete):

```
n = 60000, b = 128, lambda = 0.0001, passes = 65, inner steps of SVRG m = 469, reference bound = 1.94e-11
cost of an update in gradients: SAGA 128; SVRG 2b + n/m = 383.9 on average
SVRG         rule {'rate': 1.25, 'decay': 1.0}  updates 10078  refreshes 21  seconds 5.27  us/update 523  final gap 0.0002
      to 0.001: passes 39.0, updates 6094, seconds 3.04
      to 0.0001: 0/5 seeds
      to 1e-06: 0/5 seeds
      to ref: 0/5 seeds
L-SVRG       rule {'rate': 1.25, 'decay': 1.0}  updates 9843  refreshes 22  seconds 4.85  us/update 493  final gap 0.00023
      to 0.001: passes 41.0, updates 6094, seconds 3.07
      to 0.0001: 0/5 seeds
      to 1e-06: 0/5 seeds
      to ref: 0/5 seeds
SAGA         rule {'rate': 1.25, 'decay': 1.0}  updates 30000  refreshes 0  seconds 8.24  us/update 275  final gap 3.8e-07
      to 0.001: passes 14.0, updates 6094, seconds 1.72
      to 0.0001: passes 27.0, updates 12188, seconds 3.28
      to 1e-06: passes 58.0, updates 26719, seconds 7.32
      to ref: 0/5 seeds
L-SVRG-Muon  rule {'rate': 0.04, 'decay': 0.85}  updates 9843  refreshes 22  seconds 6.44  us/update 654  final gap 3.3e-05
      to 0.001: passes 24.0, updates 3750, seconds 2.44
      to 0.0001: passes 48.8, updates 6749, seconds 4.60
      to 1e-06: 0/5 seeds
      to ref: 0/5 seeds
SAGA-Muon    rule {'rate': 0.04, 'decay': 0.85}  updates 30000  refreshes 0  seconds 13.51  us/update 450  final gap 7.6e-13
      to 0.001: passes 11.0, updates 4688, seconds 2.17
      to 0.0001: passes 14.0, updates 6094, seconds 2.85
      to 1e-06: passes 23.0, updates 10313, seconds 4.72
      to ref: passes 56.0, updates 25782, seconds 11.49
memory SVRG         state kept between updates 0.18 MiB
memory L-SVRG       state kept between updates 0.18 MiB
memory SAGA         state kept between updates 4.70 MiB
memory L-SVRG–Muon  state kept between updates 0.18 MiB
memory SAGA–Muon    state kept between updates 4.70 MiB
images and labels 359 MiB
   4.51 x 3.11 in; included at 6.5 in: scale 1.44, height 4.48 in, smallest text 7.5 pt -> 10.8 pt
saved figures/figP5_mnist.{png,pdf}
```

### paper/scripts/make_figE3_polar_median.py

- Output files: `paper/figures/figE3_polar_median.pdf`, `paper/figures/figE3_polar_median.png`
- Data read: none external (toy simulated in the script)
- Status: **FAILED**
- Error: AttributeError: 'QuadContourSet' object has no attribute 'collections' (line 463, panel_plane; matplotlib in the BIOEC249 env is newer than the script expects). The script printed its numbers (below) and then died before saving; the existing files were not touched.
- md5 before -> after:
- `paper/figures/figE3_polar_median.pdf`: d0e3e6ff0023d13a9fc1726cddc365e5 -> d0e3e6ff0023d13a9fc1726cddc365e5 (UNCHANGED)
- `paper/figures/figE3_polar_median.png`: 8980dddb96488019f0d2b7d6f929be56 -> 8980dddb96488019f0d2b7d6f929be56 (UNCHANGED)
- Figure content: Existing figure (Nov 28): planar toy of Theorem 2. (a) plane of W: level sets, SAGA-table path reaching the mean W* while the no-table averaged path ends at the geometric median W^dagger, with a zoom of the limits for b=1..16. (b) distance to W*/W^dagger against passes: table with cooldown goes to 1e-8, no-table runs freeze at 0.29 from W*. (c) b x offset rising 0.30 to 0.43, SAGA table at 0.
- Internal checks: Prints Weiszfeld-Newton agreement 6.7e-15 and |mean field at W^dagger| 6.5e-15 and the Monte Carlo / enumeration check at b=2 (0.3313 vs 0.3313); these passed, but the figure was not drawn.

Stdout (complete):

```
population: n = 200 (seed 0), mean W* = (+0.0514, +0.1501), geometric median W_dagger = (-0.0417, -0.1334); Weiszfeld - Newton 6.7e-15; |mean field at W_dagger| = 6.5e-15; mean field at W* = (+0.0953, +0.2236)
   offset |W_dagger - W*| = 0.2984  (Proposition 3(b): at most E|xi| = 0.9797); F(W_dagger) - F* = 0.0445 (Theorem 2(c) with L_op = 1: equality); Lambda(W*) - Lambda(W_dagger) = 0.0395; 162 of the 200 points are in the window [-1.28, 1.44] x [-1.0, 0.92]
(a) level sets of Lambda - min Lambda: 0.01, 0.05, 0.12, 0.22, 0.35; W_0 = (1.3, 0.45), |W_0 - W*| = 1.2841; paths of seed 0: averaged iterate without a table ends 0.0078 from W_dagger, iterate with the table 5.8e-08 from W*
(b) 60 passes, seeds (0, 1, 2, 3, 4); eta_t = 0.03 (1 + t/n)^(-3/4), lr_t = 0.03 * 0.8^(t/n); total path: no table 43.09, cooldown 26.90 (= 21.0 x |W_0 - W*|); last length: eta 1.37e-03, lr 4.60e-08
    no table, averaged iterate, to W_dagger: at the end, per seed: 0.00782, 0.0116, 0.0138, 0.00819, 0.0127; median 0.0116
    no table, averaged iterate, to W* (not drawn): at the end, per seed: 0.295, 0.292, 0.311, 0.295, 0.304; median 0.295
    SAGA table, to W*: at the end, per seed: 5.79e-08, 6.09e-08, 2.69e-08, 2.01e-08, 1.91e-08; median 2.69e-08
    cooldown without a table, to W*: at the end, per seed: 0.285, 0.294, 0.301, 0.29, 0.316; median 0.294
    cooldown without a table, distance to W_dagger at the end, per seed: 0.0185, 0.0167, 0.012, 0.0102, 0.0178; no table, last iterate (not averaged), to W_dagger: 0.0213, 0.0257, 0.0414, 0.0294, 0.0252
    label of the cooldown without a table: frozen 0.29 from W* (median of the seeds; 4.9 % to 6.0 % of the initial squared distance; |W_dagger - W*| = 0.30: it stops next to W_dagger)
    run with the table: the SAGA estimator W - phi_j + mean_i phi_i - ybar does not involve the sampled y_j; in exact arithmetic the iterate stays on the line through W_0 and W*. Computed, per seed: distance to that line during the first pass at most 8e-15, 4e-14, 1e-15, 3e-15, 6e-16; above 1e-9 from pass 5.9, 3.9, 5.5, 4.9, 4.9 (rounding, amplified by the normalization); at most 5.7e-03, 7.6e-03, 3.8e-03, 7.0e-03, 4.6e-03
    first crossing of W* at pass 1.14, 1.23, 1.15, 1.07, 1.30; largest overshoot beyond W*: 0.33 (pass 2.2), 0.25 (pass 2.3), 0.31 (pass 2.2), 0.39 (pass 1.9), 0.33 (pass 2.0)
    the same run in exact arithmetic (sign iteration on the line): distance to W* at the end, per seed: 2e-08, 4.21e-08, 6.39e-08, 4.8e-08, 3.49e-09; median 4.21e-08 (in the plane: 2.69e-08, whose digits depend on the rounding; last length lr 4.60e-08)
(c) check of the sampler, b = 2: Monte Carlo b x offset 0.3313 (+- 0.0006), enumeration 0.3313
    b: b x |zero of the mean field - W*| (standard error; method); averaged runs (standard error); SAGA estimator (last length lr)
    b =  1: 0.2984 (+- 0.0000; exact, n atoms; zero at (-0.0417, -0.1334)); runs 0.2975 (+- 0.0009); SAGA 4.0e-12 (6.1e-12)
    b =  2: 0.3313 (+- 0.0000; exact, n(n+1)/2 pairs; zero at (+0.0100, -0.0103)); runs 0.3335 (+- 0.0018); SAGA 3.2e-11 (1.2e-11)
    b =  4: 0.3683 (+- 0.0008; 16 x 500,000 sampled batch means; zero at (+0.0335, +0.0598)); runs 0.3721 (+- 0.0027); SAGA 2.0e-11 (2.4e-11)
    b =  8: 0.4226 (+- 0.0010; 16 x 500,000 sampled batch means; zero at (+0.0435, +0.0979)); runs 0.4242 (+- 0.0039); SAGA 8.5e-11 (4.9e-11)
    b = 16: 0.4346 (+- 0.0016; 16 x 500,000 sampled batch means; zero at (+0.0478, +0.1232)); runs 0.4345 (+- 0.0061); SAGA 1.4e-09 (9.8e-11)
    b = 32: 0.4305 (+- 0.0025; 16 x 500,000 sampled batch means; zero at (+0.0497, +0.1368)); runs 0.4329 (+- 0.0087); SAGA 1.7e-09 (2.0e-10)
    largest relative gap between the averaged runs and the zeros: 0.010  (64 chains of 20000 iterations, average over the second half; SAGA: lr_t = 0.03 b * 0.8^(t b / n), 100 passes)
    with lr_0 = 0.03 at b = 32 the SAGA run stops 0.429 from W*: its total path is at most 0.86, shorter than |W_0 - W*| = 1.28
```

### paper/scripts/make_figE4_recipe_pipeline.py

- Output files: `paper/figures/figE4_recipe_pipeline.pdf`, `paper/figures/figE4_recipe_pipeline.png`
- Data read: none external (inset computed with numpy default_rng(0))
- Status: **OK**
- md5 before -> after:
- `paper/figures/figE4_recipe_pipeline.pdf`: 2adad31be688cd1030043a3ed38fe7b9 -> 0a8c5fd64b095324d564c7d3ec421404 (CHANGED)
- `paper/figures/figE4_recipe_pipeline.png`: e652d3462f3980a84a44187c1b88fabf -> 386ba7c398a30ca8c86dedc5905f3ceb (CHANGED)
- Figure content: Three-lane pipeline diagram estimator -> map -> step for SAGA, Muon and the recipe of Eq. (4), with an inset of the singular values of an 8x40 Gaussian matrix before and after the polar map and ns5 (0.74 to 1.13). It adds no result.
- Internal checks: PASSED (printed): ns5 range 0.7374-1.1319 matches the printed label '0.74 to 1.13'; matrix routine against scalar map gap 2.2e-15.

Stdout (complete):

```
inset: one 8 x 40 matrix with i.i.d. N(0, 1) entries (numpy default_rng(0))
    singular values s_k:                 8.525, 7.779, 7.173, 6.804, 5.666, 5.321, 5.078, 4.153
    before the map, s_k / s_1:           1.000, 0.913, 0.841, 0.798, 0.665, 0.624, 0.596, 0.487
    after the exact polar factor:        1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000
    after ns5 (eps = 1e-07), direction k: 1.020, 1.132, 1.069, 1.047, 1.124, 0.993, 0.805, 0.737
    range after ns5 on this draw: 0.7374 to 1.1319 -> printed 0.74 to 1.13; matrix routine against scalar map: largest gap 2.2e-15
    for comparison, image of [0.01, 1] under the five quintic steps: [0.682, 1.134]
   6.90 x 2.75 in; included at 6.5 in: scale 0.94, height 2.59 in, smallest text 7.5 pt -> 7.1 pt
saved paper/figures/figE4_recipe_pipeline.{pdf,png}
```

### slides/new_figures/scripts/make_figM1_saga_vs_sgd.py

- Output files: `slides/new_figures/figM1_saga_vs_sgd.pdf`, `slides/new_figures/figM1_saga_vs_sgd.png`
- Data read: simulated in-script via paper/scripts/make_figT02_saga_table.py functions (no data file)
- Status: **FAILED**
- Error: RuntimeError: Failed to process string with tex because latex could not be found. main_style.py sets text.usetex=True and no LaTeX is installed on this machine.
- md5 before -> after:
- `slides/new_figures/figM1_saga_vs_sgd.pdf`: 988588f138304e46d8014fc25e3a24f7 -> 988588f138304e46d8014fc25e3a24f7 (UNCHANGED)
- `slides/new_figures/figM1_saga_vs_sgd.png`: 39cd6663cc7d11560be8ddf827aa048a -> 39cd6663cc7d11560be8ddf827aa048a (UNCHANGED)
- Figure content: Existing figure (Nov 30): squared distance to the minimizer against passes (0-40) for SGD with a constant step, which stalls near 1, and SAGA with the same step, which falls to ~1e-24 (bands = range over 20 seeds).
- Internal checks: None reached.

Stdout (complete):

```
(empty)
```

### slides/new_figures/scripts/make_figM2_bias_law.py

- Output files: `slides/new_figures/figM2_bias_law.pdf`, `slides/new_figures/figM2_bias_law.png`
- Data read: results/bias_law/figure_data/fig_digits.json, fig_digits_largeb.json (present)
- Status: **FAILED**
- Error: RuntimeError: latex could not be found (usetex). Data present.
- md5 before -> after:
- `slides/new_figures/figM2_bias_law.pdf`: 38a5810d208d9e62af7a245a143b13e7 -> 38a5810d208d9e62af7a245a143b13e7 (UNCHANGED)
- `slides/new_figures/figM2_bias_law.png`: 003ddb16b55c3ced132d4bdd5994db62 -> 003ddb16b55c3ced132d4bdd5994db62 (UNCHANGED)
- Figure content: Existing figure (Dec 1): excess loss against effective batch size b_eff (log-log) for Muon-type steps on digits, with and without momentum 0.9, against the dashed no-fit prediction <g,H^-1 g>/(2 b_eff^2); points follow the line closely for large b_eff and lie above it for b_eff below ~512.
- Internal checks: None reached (the docstring promises factor 1.4 for b_eff>=1800).

Stdout (complete):

```
(empty)
```

### slides/new_figures/scripts/make_figM3_table_floor.py

- Output files: `slides/new_figures/figM3_table_floor.pdf`, `slides/new_figures/figM3_table_floor.png`
- Data read: muon/results/M9_summary.json via make_figP4_recipe.data_a (present)
- Status: **FAILED**
- Error: RuntimeError: latex could not be found (usetex).
- md5 before -> after:
- `slides/new_figures/figM3_table_floor.pdf`: b416407c60487d018d3df464e0cba1db -> b416407c60487d018d3df464e0cba1db (UNCHANGED)
- `slides/new_figures/figM3_table_floor.png`: 4d8864a0424f685283ce05b20436a4ad -> 4d8864a0424f685283ce05b20436a4ad (UNCHANGED)
- Figure content: Existing figure (Nov 30): relative squared distance against passes (0-300) on ls-cond: with a SAGA table, exact polar goes to ~1e-29 and Newton-Schulz plateaus at ~1e-18, while Muon without a table stalls near 8-15 % of the initial squared distance.
- Internal checks: None reached.

Stdout (complete):

```
(empty)
```

### slides/new_figures/scripts/make_figM4_passes.py

- Output files: `slides/new_figures/figM4_passes.pdf`, `slides/new_figures/figM4_passes.png`
- Data read: muon/results/M9_summary.json (present)
- Status: **FAILED (after printing its numbers)**
- Error: RuntimeError: latex could not be found (usetex); the numbers were printed before drawing.
- md5 before -> after:
- `slides/new_figures/figM4_passes.pdf`: 0a1bf47ff2cc6086095666c275327dcc -> 0a1bf47ff2cc6086095666c275327dcc (UNCHANGED)
- `slides/new_figures/figM4_passes.png`: ccdf40f60b7cb61d3a7132cb2bdda049 -> ccdf40f60b7cb61d3a7132cb2bdda049 (UNCHANGED)
- Figure content: Existing figure (Dec 1): horizontal bars of data passes of the best spectral SAGA variant relative to the faster of SAGA/B-SAGA (=1) for four instances, b=32 (bars 0.41-0.84) and b=16 (circles 0.54-0.89).
- Internal checks: Printed ratios are consistent with the docstring range 0.41-0.89 ('11-59 % fewer').

Stdout (complete):

```
ls-cond    b=16: spectral polar     27.72 (9/10) / B-SAGA  51.16 = 0.54
ls-cond    b=32: spectral polar     30.76 (10/10) / B-SAGA  75.40 = 0.41
soft-cond  b=16: spectral polar     22.40 (10/10) / B-SAGA  31.04 = 0.72
soft-cond  b=32: spectral polar     25.72 (10/10) / B-SAGA  36.44 = 0.71
soft-sq    b=16: spectral ns5       13.58 (10/10) / B-SAGA  16.79 = 0.81
soft-sq    b=32: spectral polar     13.22 (10/10) / B-SAGA  17.67 = 0.75
ls-orth    b=16: spectral ns5       16.65 (10/10) / B-SAGA  18.81 = 0.89
ls-orth    b=32: spectral polar     17.35 (10/10) / B-SAGA  20.58 = 0.84
range 0.41-0.89 -> 11-59 % fewer
```

### slides/new_figures/scripts/make_figS1_bias_mechanism.py

- Output files: `slides/new_figures/figS1_bias_mechanism.pdf`, `slides/new_figures/figS1_bias_mechanism.png`, `slides/new_figures/figS1_bias_mechanism_s1.pdf`, `slides/new_figures/figS1_bias_mechanism_s1.png`, `slides/new_figures/figS1_bias_mechanism_s2.pdf`, `slides/new_figures/figS1_bias_mechanism_s2.png`, `slides/new_figures/figS1_bias_mechanism_s3.pdf`, `slides/new_figures/figS1_bias_mechanism_s3.png`
- Data read: none (Monte Carlo toy, 4e5 draws)
- Status: **OK**
- md5 before -> after:
- `slides/new_figures/figS1_bias_mechanism.pdf`: e4299453174974914f9142aab6ac9639 -> d39713cf51933ad15e732ede05e265fc (CHANGED)
- `slides/new_figures/figS1_bias_mechanism.png`: fa4099c0184cfaf36c799af298739626 -> c284803594519323d3f60249c0d53208 (CHANGED)
- `slides/new_figures/figS1_bias_mechanism_s1.pdf`: 72b0e913a78db174fd32b73571e4a80f -> 4907079c5c3872aabd32e5f91cf47585 (CHANGED)
- `slides/new_figures/figS1_bias_mechanism_s1.png`: fd0b9f536b30bc4f8a42967c1e19fbf7 -> ae69246aefb01c53536e4b2224e96400 (CHANGED)
- `slides/new_figures/figS1_bias_mechanism_s2.pdf`: 85ab324f2da0fb657fea4fe7782e242c -> ce8500f0efd0ff086dd34961d38cc568 (CHANGED)
- `slides/new_figures/figS1_bias_mechanism_s2.png`: 7690c4290b27a20c94e8cc866cfb9e64 -> 09a8af19abdc7d45c894ee8325edded1 (CHANGED)
- `slides/new_figures/figS1_bias_mechanism_s3.pdf`: e4299453174974914f9142aab6ac9639 -> 30577ad4cc67a562244ee9b8cf2822f0 (CHANGED)
- `slides/new_figures/figS1_bias_mechanism_s3.png`: fa4099c0184cfaf36c799af298739626 -> c284803594519323d3f60249c0d53208 (CHANGED)
- Figure content: Planar toy with skewed zero-mean noise: (a) SGD steps at W* average to zero, (b) the normalized Muon steps average to a nonzero vector, (c) |grad F(W_inf)| at which Muon stops decays like 1/b. Three build states s1-s3 are written.
- Internal checks: Printed: mean of xi ~ 1e-3 (zero) against mean of o(xi) = -0.188; geometric-median norms scale ~1/b (0.2415 at b=1, 0.0047 at b=64). No assert.

Stdout (complete):

```
mean of xi (400k): [0.0001157  0.00099568]  mean of o(xi): [-0.18808212  0.00091655]
b=  1  geometric median of the minibatch noise = [-0.24148989 -0.00029166],  |.| = 0.2415
b=  2  geometric median of the minibatch noise = [-0.13148554 -0.00114166],  |.| = 0.1315
b=  4  geometric median of the minibatch noise = [-0.06851345  0.00031438],  |.| = 0.06851
b=  8  geometric median of the minibatch noise = [-0.03360236 -0.00026935],  |.| = 0.0336
b= 16  geometric median of the minibatch noise = [-0.01779183  0.00025318],  |.| = 0.01779
b= 32  geometric median of the minibatch noise = [-0.00850086  0.00032814],  |.| = 0.008507
b= 64  geometric median of the minibatch noise = [-0.0046942   0.00025044],  |.| = 0.004701
   5.90 x 2.55 in on a 6.3 x 3.54 in slide; smallest text 8 pt
saved slides/new_figures/figS1_bias_mechanism.{pdf,png} (+ 3 states)
```

### slides/new_figures/scripts/make_figS2_bias_curvature.py

- Output files: `slides/new_figures/figS2_bias_curvature.pdf`, `slides/new_figures/figS2_bias_curvature.png`, `slides/new_figures/figS2_bias_curvature_s1.pdf`, `slides/new_figures/figS2_bias_curvature_s1.png`, `slides/new_figures/figS2_bias_curvature_s2.pdf`, `slides/new_figures/figS2_bias_curvature_s2.png`, `slides/new_figures/figS2_bias_curvature_s3.pdf`, `slides/new_figures/figS2_bias_curvature_s3.png`
- Data read: none (simulation, 2e5 steps x 8 seeds)
- Status: **OK**
- md5 before -> after:
- `slides/new_figures/figS2_bias_curvature.pdf`: d3f9383342e84fa7391c89fc4aa68a5d -> 272c8be24033f51209803e317525e5ef (CHANGED)
- `slides/new_figures/figS2_bias_curvature.png`: 943b7a150e44ef2611ee84eb970ee86e -> c7c4242697f77f1778eb33fa721f973f (CHANGED)
- `slides/new_figures/figS2_bias_curvature_s1.pdf`: 3c4589f9a9ad5a89ff55c3c7986b3e6e -> b885e242a812efc667f5ae36ab53bc04 (CHANGED)
- `slides/new_figures/figS2_bias_curvature_s1.png`: 5230413da2dea0cf738f00ff77adfb13 -> 6373655f7ce0378640dade71320234e9 (CHANGED)
- `slides/new_figures/figS2_bias_curvature_s2.pdf`: 5314729e89b14f76d8ccd7f5031e0b18 -> d8a0892143e276a45a19903c32a91a92 (CHANGED)
- `slides/new_figures/figS2_bias_curvature_s2.png`: b18145c6e0e0608a3e43d42575e2af1e -> 9e6724119cd958f69f11b1368ea97110 (CHANGED)
- `slides/new_figures/figS2_bias_curvature_s3.pdf`: d3f9383342e84fa7391c89fc4aa68a5d -> 272c8be24033f51209803e317525e5ef (CHANGED)
- `slides/new_figures/figS2_bias_curvature_s3.png`: 943b7a150e44ef2611ee84eb970ee86e -> c7c4242697f77f1778eb33fa721f973f (CHANGED)
- Figure content: Same gradient offset g costs more in flat directions: the limit point of Muon-type runs is offset 0.07 for lambda=1 and 0.68 for lambda=0.1 from W*, matching the predicted W*+H^-1 g (diamond). Excess loss against lambda follows <g,H^-1 g>/2 over a decade.
- Internal checks: Printed comparison of simulated and predicted excess loss: within 1.6 % for lam=1 (2.335e-3 vs 2.297e-3), 2.7 % (0.3), 1.5 % (0.1), 0.9 % (0.03). No assert.

Stdout (complete):

```
gradient at the limit, g = -Med(xi_b): [ 6.77839775e-02 -5.16387773e-05]
lam= 1.00: limit (mean of seeds) [ 6.81335969e-02 -4.35010766e-05], predicted [ 6.77839775e-02 -5.16387773e-05]; excess loss 2.335e-03 (predicted 2.297e-03)
lam= 0.30: limit (mean of seeds) [ 0.22683827 -0.00030084], predicted [ 2.25946592e-01 -5.16387773e-05]; excess loss 7.866e-03 (predicted 7.658e-03)
lam= 0.10: limit (mean of seeds) [ 6.69590574e-01 -4.39587014e-05], predicted [ 6.77839775e-01 -5.16387773e-05]; excess loss 2.262e-02 (predicted 2.297e-02)
lam= 0.03: limit (mean of seeds) [ 2.26016777e+00 -2.87014297e-04], predicted [ 2.25946592e+00 -5.16387773e-05]; excess loss 7.728e-02 (predicted 7.658e-02)
   5.90 x 2.60 in on a 6.3 x 3.54 in slide; smallest text 8 pt
saved slides/new_figures/figS2_bias_curvature.{pdf,png} (+ 3 states)
```

### slides/new_figures/scripts/make_figS3_cost.py

- Output files: `slides/new_figures/figS3_cost.pdf`, `slides/new_figures/figS3_cost.png`
- Data read: none (formulas)
- Status: **OK**
- md5 before -> after:
- `slides/new_figures/figS3_cost.pdf`: e9995d3b28f2771c2501ad9cc65cd65b -> 52b4e28009801a2e54755edfb4b574d0 (CHANGED)
- `slides/new_figures/figS3_cost.png`: e359663eff41725eac6a28286b9ebffe -> af0d77d49dfa6041fd9c9b3ba7e0b149 (CHANGED)
- Figure content: (a) Memory in floats against n for K x d = 10 x 1000: naive table nKd, data nd, rank-one table nK, Muon state 2Kd. (b) Flop ratio of ns5 (and exact SVD, dashed) to the batch gradient against b for three matrix sizes; the ratio falls below 1 around b~100 for 8x40 and b~1e4 for 1024x1024.
- Internal checks: None (formula-only figure).

Stdout (complete):

```
n=1e+06: naive table 80.0 GB, rank-one table 80 MB, data 8.0 GB
8x40: ns5/grad at b=1: 44, b=32: 1.4; svd/grad at b=1: 17
20x20: ns5/grad at b=1: 150, b=32: 4.7; svd/grad at b=1: 130
1024x1024: ns5/grad at b=1: 7680, b=32: 240.0; svd/grad at b=1: 6656
   5.90 x 2.60 in on a 6.3 x 3.54 in slide; smallest text 8 pt
saved slides/new_figures/figS3_cost.{pdf,png}
```

### slides/new_figures/scripts/make_figP2a_constants.py

- Output files: `slides/new_figures/figP2a_constants.pdf`, `slides/new_figures/figP2a_constants.png`
- Data read: same as make_figP2_geometry (M7_summary.json, digest.md)
- Status: **OK**
- md5 before -> after:
- `slides/new_figures/figP2a_constants.pdf`: db46a12a1276a6ec4893f8c7533be82f -> 21acfe03c4247490693d6ca926a791d1 (CHANGED)
- `slides/new_figures/figP2a_constants.png`: 3544377ba77538a5c5644981e39b3f3b -> df5861ce7d12cb3311bf9271ed61685a (CHANGED)
- Figure content: Panel (a) of the paper's Figure 2 alone in the talk colours: per-sample condition numbers of SAGA in the identity, one-shot polar and covariance metrics, global against local, on three softmax and three least-squares instances.
- Internal checks: PASSED: 36 values compared with digest, 0 disagreements; layout check ok.

Stdout (complete):

```
(a) per-sample condition number R_P^2/mu_P: global (certified) / local (at the optimum); for the two fixed metrics the best value over the floors of the gains, with the floor that attains it
    soft-mem  identity: 1000 / 863; one-shot polar metric: 1419 / 547 (f=1 / f=0.3); covariance metric: 1000 / 362 (f=1 / f=0.1)
    soft-cond identity: 10000 / 9659; one-shot polar metric: 10680 / 2634 (f=1 / f=0.3); covariance metric: 10000 / 551 (f=1 / f=0.01)
    soft-sq   identity: 10000 / 9214; one-shot polar metric: 10013 / 1327 (f=1 / f=0.03); covariance metric: 10000 / 1166 (f=1 / f=0.03)
    ls-mem    identity: 476 / 476; one-shot polar metric: 300 / 300 (f=0.3 / f=0.3); covariance metric: 62 / 62 (f=0 / f=0)
    ls-cond   identity: 7297 / 7297; one-shot polar metric: 1614 / 1614 (f=0.3 / f=0.3); covariance metric: 45 / 45 (f=0 / f=0)
    ls-orth   identity: 4364 / 4364; one-shot polar metric: 42 / 42 (f=0 / f=0); covariance metric: 39 / 39 (f=0 / f=0)
    softmax: smallest ratio (best certified constant of a fixed metric) / (Euclidean certified constant) = 1.0000 (Theorem 1 predicts >= 1)
    soft-mem: best local constant 362 against Euclidean global 1000 (factor 2.8)
    soft-cond: best local constant 551 against Euclidean global 10000 (factor 18.2)
    soft-sq: best local constant 1166 against Euclidean global 10000 (factor 8.6)
    ls-mem: best certified constant of a fixed metric 62 against Euclidean 476 (factor 7.6)
    ls-cond: best certified constant of a fixed metric 45 against Euclidean 7297 (factor 163.2)
    ls-orth: best certified constant of a fixed metric 39 against Euclidean 4364 (factor 110.8)
digest check of (a) (tables 'Conditioning in the frozen polar metric'): 36 values compared, 0 disagreement(s)
colours: identity #2166ac, one-shot polar metric #d95f02, covariance metric #4393c3
layout check (legend inside the axes and away from the data): ok
   5.70 x 2.51 in; included at 6.5 in: scale 1.14, height 2.86 in, smallest text 7.5 pt -> 8.6 pt
saved figures/figP2a_constants.{png,pdf}
```

### slides/new_figures/scripts/make_figR1_classical_talk.py

- Output files: `slides/new_figures/figR1_classical_talk.pdf`, `slides/new_figures/figR1_classical_talk.png`
- Data read: results/B3_summary.json (present), results/B3.pkl (MISSING: the script recomputed the five panel-(a) runs in memory, nothing written to results/), muon/results/digest.md
- Status: **OK (via in-memory recomputation)**
- md5 before -> after:
- `slides/new_figures/figR1_classical_talk.pdf`: 09f3df8f8ef8787c4d38c8a9023ba1b5 -> cb6a25da109c5eb2138ec371a311b4fb (CHANGED)
- `slides/new_figures/figR1_classical_talk.png`: d1cc82aa6da73974b40f39ed87a2d5fe -> edd3ad3b352cd298a8373fdbe024e629 (CHANGED)
- Figure content: The paper's Figure 1 with the talk notation (y-label W_*): SAGA bound vs exact distance at kappa=1e4, exact/certified rate ratio against kappa, and the share of the log-gap per inequality I1-I5.
- Internal checks: PASSED: 91 numbers agree with digest/B3_summary; recomputed end point 7.1123102623e-09 against stored 7.1123102637e-09 (relative 1.9e-10, within the 1e-9 tolerance); R^2 differs by one ulp. Note: this is the only script that rebuilt the missing B3.pkl data on the fly (by design of the script, as its docstring states).

Stdout (complete):

```
   seed 0: final D 7.179e-09
   seed 1: final D 6.858e-09
   seed 2: final D 7.271e-09
   seed 3: final D 7.202e-09
   seed 4: final D 7.052e-09
recomputed runs: end point 7.112310262329067e-09 against 7.112310263710565e-09 (relative 1.9e-10); R^2 0.25002500250025 against 0.2500250025002501, mu 2.5002500250025003e-05 against 2.5002500250025003e-05
digest check: 91 numbers agree (panel (a) end point 7.112310e-09, recomputed runs)
layout check: the three legends are inside their axes and cross no curve
   6.81 x 2.41 in; included at 6.5 in: scale 0.95, height 2.30 in, smallest text 7.5 pt -> 7.2 pt
saved figures/figR1_classical_talk.{png,pdf}
```

## Summary table

| script | status | files changed? | data present? |
|---|---|---|---|
| paper/scripts/make_figR1_classical.py | FAILED | no | partial: B3.pkl missing |
| paper/scripts/make_figP2_geometry.py | OK | PDF only (metadata) | yes |
| paper/scripts/make_figP3_noise.py | OK | PDF only (metadata) | yes |
| paper/scripts/make_figP4_recipe.py | OK | PDF+PNG md5 changed (render differences, same content) | yes |
| paper/scripts/make_figP5_mnist.py | OK | PDF only (metadata) | yes |
| paper/scripts/make_figE3_polar_median.py | FAILED | no | yes |
| paper/scripts/make_figE4_recipe_pipeline.py | OK | PDF+PNG md5 changed (render differences, same content) | yes |
| slides/new_figures/scripts/make_figM1_saga_vs_sgd.py | FAILED | no | yes |
| slides/new_figures/scripts/make_figM2_bias_law.py | FAILED | no | yes |
| slides/new_figures/scripts/make_figM3_table_floor.py | FAILED | no | yes |
| slides/new_figures/scripts/make_figM4_passes.py | FAILED (after printing its numbers) | no | yes |
| slides/new_figures/scripts/make_figS1_bias_mechanism.py | OK | PDF+PNG md5 changed; PNG differs by 13 pixels of 1 grey level (negligible) | yes |
| slides/new_figures/scripts/make_figS2_bias_curvature.py | OK | PDF+PNG md5 changed, pixel-identical (metadata only) | yes |
| slides/new_figures/scripts/make_figS3_cost.py | OK | PDF+PNG md5 changed, pixel-identical (metadata only) | yes |
| slides/new_figures/scripts/make_figP2a_constants.py | OK | PDF+PNG md5 changed (render differences, same content) | yes |
| slides/new_figures/scripts/make_figR1_classical_talk.py | OK (via in-memory recomputation) | PDF+PNG md5 changed (render differences, same content) | partial: B3.pkl missing, recomputed in memory |

Notes on 'files changed': figS1 (main, s3) PNG md5 differ from HEAD by 13 pixels of 1 grey level; figS1_s1/s2, all figS2 and figS3 PNGs are pixel-identical to HEAD (md5 changed by embedded metadata); figP2_geometry/figP3_noise/figP5_mnist PNGs have unchanged md5.

## Figures that cannot currently be regenerated

- `paper/figures/figR1_classical` (pdf, png): needs `results/B3.pkl`, which is git-ignored and absent; the script has no fallback. (The talk version `figR1_classical_talk` rebuilds the runs in memory and works.)
- `paper/figures/figE3_polar_median` (pdf, png): script crashes with the installed matplotlib (`QuadContourSet.collections`); fixable only by editing the script (not done) or using an older matplotlib.
- `slides/new_figures/figM1_saga_vs_sgd`, `figM2_bias_law`, `figM3_table_floor`, `figM4_passes` (pdf, png): need LaTeX (`text.usetex=True` in `main_style.py`); `latex`/`pdflatex` are not installed. Their data files are present.

Everything else (figP2, P3, P4, P5, E4, S1, S2, S3, P2a, R1_classical_talk) regenerated without error, and every digest check that the scripts perform passed (0 disagreements).
