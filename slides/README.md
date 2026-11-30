# Project talk (10-minute slot including questions)

`project_talk.pdf` (16:9 beamer, built from `project_talk.tex`): **12 main slides for about 8:20** of talk, then 23
backup slides for the remaining 1:40 of questions. One idea per slide, the frame title states the takeaway, no progressive
reveals, and seven figures in the main talk.

Build from `slides/`: `pdflatex project_talk && pdflatex project_talk`.

| File | Content |
|---|---|
| `project_talk.tex` / `.pdf` | the talk |
| `speaker_script.md` | speaking notes timed per slide |
| `qa_prep.md` | 24 likely questions with answers, each pointing to a backup slide |
| `old/project_talk_v1.*` | the previous 12-slide version |

## Main talk

| # | Title (takeaway) | Time | Graph |
|---|---|---|---|
| 1 | From SAGA to Muon: can variance reduction remove Muon's optimization bias? | 0:20 | |
| 2 | SAGA eliminates the gradient noise that stalls SGD | 0:45 | `figM1_saga_vs_sgd` |
| 3 | Synthetic data and models | 0:25 | `fig_data_alpha` |
| 4 | SAGA converges faster than Bach’s bound | 0:30 | Paper Figure 1 |
| 5 | Preconditioning changes local curvature and speed | 0:25 | Paper Figure 2 |
| 6 | Muon changes the geometry of gradient descent | 0:45 | (math only) |
| 7 | An unbiased gradient can still produce a biased Muon step | 1:05 | (scalar example) |
| 8 | We can predict how large Muon's bias is | 0:55 | `figM2_bias_law` |
| 9 | Our solution: give Muon a SAGA estimator | 0:55 | (pipeline diagram) |
| 10 | The SAGA table removes the error floor | 1:10 | `figM3_table_floor` |
| 11 | Spectral geometry can also accelerate SAGA | 0:45 | `figM4_passes` |
| 12 | What have we learned? | 0:20 | |

Colours are the same on every slide: **grey** means no variance reduction (SGD, Muon without a table, MARS-M), **blue**
is Euclidean SAGA, **orange** is the SAGA table with Muon's polar step (ours; solid = exact polar, dashed =
Newton–Schulz), and **black** is text and theoretical predictions. Backup figures taken from the lecture
(`paper/talk/figures/figT*`) keep their older palette; slide B5 says so.

The data figure can be rebuilt with `python slides/new_figures/scripts/make_fig_data_alpha.py` from the repository root.

## The four result graphs (`new_figures/figM*`, scripts in `new_figures/scripts/`)

Each script reads existing project data or reuses the paper's own loader, and prints every number it plots.
Run them from the project root with the project's virtualenv; LaTeX must be installed, because text is set with
`usetex` to match the slide fonts:
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python slides/new_figures/scripts/make_figM1_saga_vs_sgd.py`.

| Graph | Data | Script |
|---|---|---|
| `figM1_saga_vs_sgd` | panel (b) of lecture fig. T02: ridge logistic, n = 50, same constant step 1/(4R²), 20 seeds (re-simulated, a few seconds) | `make_figM1_saga_vs_sgd.py` (imports `paper/scripts/make_figT02_saga_table.py`) |
| `figM2_bias_law` | panel (b) of `figures/bias_law/fig_digits`: `results/bias_law/figure_data/fig_digits*.json` | `make_figM2_bias_law.py` |
| `figM3_table_floor` | panel (a) of the paper's Figure 4 (M9 part C, `muon/results/M9_law.pkl`) | `make_figM3_table_floor.py` (imports `paper/scripts/make_figP4_recipe.py`) |
| `figM4_passes` | M9 part A, all 8 (instance, b) cells: `muon/results/M9_summary.json` | `make_figM4_passes.py` |

`main_style.py` holds the shared style and colours. The older `figS*` figures (made for v1) are now used only in the
backup.

## Backup slides

| Group | Slides |
|---|---|
| A: the bias | A1 median theorem (full statement and assumptions), A2 third-cumulant coefficient and two-moment theorem, A3 momentum and b_eff, A4 Muon vs. sign descent, A5/A5′ gradient-cloud picture and curvature |
| B: the fix | B1 fixed point in the plane, B2/B2′ Prop. 5 with proof, B3 estimator error, B4 Newton–Schulz, ε and spectral geometry, B5/B5′ matched schedules and the schedule law |
| C: experiments | C1 paper's Figure 4, C2 all eight minibatch ratios, C2′ tuning sensitivity, C3 sampling order, C4 memory and compute (rank-one storage) |
| D: SAGA theory | D1 Lyapunov proof vs. observed rate, D2 local vs. global curvature, D3 no-free-lunch theorem |
| E: outlook | E1 applications and future directions |

## What is proved, what is measured (as stated on the slides)

* **Proved:** the median limit of Muon-type steps (strongly convex smooth F, i.i.d. noise with finite variance, decaying
  steps); the 1/b_eff law as b → ∞, which relies on a quoted classical Edgeworth theorem; the fixed point of SAGA/SVRG
  estimators; linear convergence of SAGA–Muon for ridge GLMs with the exact polar factor, no momentum, bounded table
  ages and a slow cooldown; the no-free-lunch theorem.
* **Measured:** the real-data bias-law check (within 15 % for b_eff ≥ 2048, up to 5× off at small batches); the
  floors 8–15 %, about 10⁻¹⁸ and about 10⁻²⁹ (least squares, batch 1, 5 seeds, each method at its own tuned cooldown);
  0.41–0.89 of the passes of the best Euclidean SAGA at b = 16 and 32. These are data passes, not wall-clock time.
* **Illustrative only:** the scalar example on slide 7, and the toy figures in the backup.
