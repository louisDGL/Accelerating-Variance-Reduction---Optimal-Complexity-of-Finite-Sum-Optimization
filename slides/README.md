# Project talk (10-minute slot including questions)

`project_talk.pdf` (16:9 beamer, built from `project_talk.tex`): **11 main slides for about 7:45** of talk (title, outline, three
parts, conclusion), then 27 backup slides for the remaining 2:15 of questions. One idea per slide, the frame title states the takeaway, no progressive
reveals, and five figures in the main talk (the data figure is backup C0, the geometry figure backup D4).

Build from `slides/`: `pdflatex project_talk && pdflatex project_talk`.

| File | Content |
|---|---|
| `project_talk.tex` / `.pdf` | the talk |
| `speaker_script.md` | speaking notes timed per slide |
| `qa_prep.md` | 40 likely questions with answers, most of them pointing to the backup slide to show; the three numbers to know and the wordings to avoid |
| `old/project_talk_v1.*` | the previous 12-slide version |

## Main talk

The talk is centred on the fix. Three parts, listed on the outline slide (slide 2) and named above the title of every
main slide: **1 SAGA and its bound** (slides 3–4), **2 Muon's bias** (5–7), **3 Our fix** (8–10); slide 11 concludes.
Main slides are numbered n / 11; backup slides carry "Backup" and their page number. Two slides of earlier versions
are in the backup and linked from the main talk: the data slide (C0, from the caption of slide 4) and the geometry
slide (D4, no-free-lunch theorem and three fixed metrics, from slide 10).

| # | Title (takeaway) | Time | Graph |
|---|---|---|---|
| 1 | From SAGA to Muon: can variance reduction remove Muon's optimization bias? | 0:20 | |
| 2 | Three steps from SAGA to Muon (outline) | 0:15 | |
| 3 | SAGA eliminates the gradient noise that stalls SGD | 0:45 | `figM1_saga_vs_sgd` |
| 4 | SAGA beats Bach’s bound, which uses global curvature | 0:30 | Paper Figure 1 (data: backup C0, `fig_data_alpha`) |
| 5 | Muon replaces the gradient by its polar factor | 0:45 | (math only) |
| 6 | An unbiased gradient can still produce a biased Muon step | 1:05 | (scalar example) |
| 7 | We can predict how large Muon's bias is | 0:55 | `figM2_bias_law` |
| 8 | Our solution: give Muon a SAGA estimator | 0:55 | (pipeline diagram) |
| 9 | The SAGA table removes the error floor | 1:10 | `figM3_table_floor` |
| 10 | With minibatches, the fix also saves data passes | 0:45 | `figM4_passes` |
| 11 | What have we learned? | 0:20 | |

Colours are the same on every slide: **grey** means no variance reduction (SGD, Muon without a table, MARS-M), **blue**
is Euclidean SAGA, **orange** is the SAGA table with Muon's polar step (ours; solid = exact polar, dashed =
Newton–Schulz), and **black** is text and theoretical predictions. Backup figures taken from the lecture
(`paper/talk/figures/figT*`) keep their older palette; slide B5 says so.

The data figure can be rebuilt with `python slides/new_figures/scripts/make_fig_data_alpha.py` from the repository root.

## The result graphs made for the talk (`new_figures/figM*`, `figP2a_constants`, `figR1_classical_talk`; scripts in `new_figures/scripts/`)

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
| `figP2a_constants` | panel (a) of the paper's Figure 2 (`muon/results/M7_summary.json`, checked against the digest), in the talk's colours (backup D4) | `make_figP2a_constants.py` (imports `paper/scripts/make_figP2_geometry.py`) |
| `figR1_classical_talk` | the paper's Figure 1 (slide 4), minimizer written $W_\ast$ instead of η*: (b), (c) from `results/B3_summary.json`; (a) from `results/B3.pkl`, or, that cache absent, its 5 runs re-simulated in memory (about 10 s), equal to the summary up to rounding | `make_figR1_classical_talk.py` (imports `paper/scripts/make_figR1_classical.py`) |

`main_style.py` holds the shared style and colours. The older `figS*` figures (made for v1) are now used only in the
backup.

## Backup slides

| Group | Slides |
|---|---|
| A: the bias | A1 median theorem (full statement and assumptions), A2 third-cumulant coefficient and two-moment theorem, A3 momentum and b_eff, A4 Muon vs. sign descent, A5/A5′ gradient-cloud picture and curvature |
| B: the fix | B1 fixed point in the plane, B2/B2′ Prop. 5 with proof, B3 estimator error, B4 Newton–Schulz, ε and spectral geometry, B5/B5′ matched schedules and the schedule law, B6 advantages and disadvantages of the method (one table, each number with the slide it comes from), B7 comparison with the closest single-machine method (Li, Tang and Zou 2026: an SVRG anchor in the same fixed-length step; one table, FedMuon named in its note; Q&A 38–40) |
| C: experiments | C0 synthetic data and models (moved from the main talk), C1 paper's Figure 4, C2 all eight minibatch ratios, C2′ tuning sensitivity, C3 sampling order, C4 memory and compute (rank-one storage) |
| D: SAGA theory | D1 Lyapunov proof vs. observed rate, D2 local vs. global curvature, D3 no-free-lunch theorem, D4 three fixed metrics on the benchmark instances (the geometry slide of an earlier version) |
| E: outlook | E1 applications and future directions (listed with group D on the index slide) |

## What is proved, what is measured (as stated on the slides)

* **Proved:** the median limit of Muon-type steps (strongly convex smooth F, i.i.d. noise with finite variance, decaying
  steps); the 1/b_eff law as b → ∞, which relies on a quoted classical Edgeworth theorem; the fixed point of SAGA/SVRG
  estimators; linear convergence of SAGA–Muon for ridge GLMs with the exact polar factor, no momentum, bounded table
  ages and a slow cooldown; the no-free-lunch theorem.
* **Measured:** the real-data bias-law check (within 15 % for b_eff ≥ 2048, up to 5× off at small batches); the
  floors 8–15 %, about 10⁻¹⁸ and about 10⁻²⁹ (least squares, batch 1, 5 seeds; the runs without a table use a cooldown tuned for Newton–Schulz with the table, not one of their own);
  0.41–0.89 of the passes of the faster of SAGA and B-SAGA at b = 16 and 32. These are data passes, not wall-clock time.
* **Illustrative only:** the scalar example on slide 6, and the toy figures in the backup.
