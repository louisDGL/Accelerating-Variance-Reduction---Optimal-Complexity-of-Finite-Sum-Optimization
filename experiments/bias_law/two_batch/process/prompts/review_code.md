# Code review of the two-batch study (read-only on everything except `process/reviews/code_review.md`)

Context: a feasibility study of a "two-batch" correction of the bias of Muon's polar step. Read first
`experiments/bias_law/two_batch/process/BRIEF.md` (the plan and the idea) and `process/DECISIONS.md`.
Repository root: /users/eleves-b/2023/louis.darrigol/projetSTATS. The numerical jobs are running on this shared
machine: use at most 2 CPU cores for your own checks (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`), system python3,
no `-I`. Do not edit any file except your report; do not run git commands that change state; do not start the phase
scripts with their full settings (tiny settings only).

Files to review, in `experiments/bias_law/two_batch/`: `tb_lib.py`, `phaseA_mean_field.py`, `phaseB_dynamics.py`,
`phaseC_cooldown.py`, `analyze.py`. Functions they reuse or imitate: `muon/theory_checks/make_paper_figures.py`
(`ls_problem`, `length`, `run_minibatch`, `run_saga`, `mean_field_root`), `muon/theory_checks/check_minibatch_offset_exact.py`,
`muon/experiments/exp_M9_schedule.py` and `muon/lab/vrmuon.py` (conventions of the geometric cooldown), `muon/lab/problems.py`.

Find every bug or mismatch with the brief that would change a number or a conclusion. Check in particular:
1. Phase A: the nested pair (xi_2b = (xi_b + xi_b')/2 with exact Gamma batch means), the closed-form projections
   `Proj1`, `Proj2` (redo the algebra of the 2 x 2 inverse square root and of the sum of the entries; test them
   against an SVD on random inputs), the four fields and their zeros, the secant solver (could it return a spurious
   zero of the non-monotone corrected field?), the exact 1 x 1 formulas (`f_exact`, brackets), `summarize` (standard
   errors, the ratio naive/plain), `fit_slope`, and the claim that the zero is a multiple of the all-ones matrix.
2. `tb_lib.polar2` (rank-two closed form, rank-one flag, SVD fallback) and `direction` (R1, R2, naive; when is the
   rank-one flag legitimate?).
3. Phase B `run_task`: sampling laws, half-batch gradients, the tail-average bookkeeping (`saved`, `halves`, `cps`),
   the SAGA estimator and table update against the paper's `run_saga`, the three SAGA steps and their constants;
   `zero_task`: the fields, the cache keyed on the bytes of w, the root finder and what is stored.
4. Phase C `run`: the gradient and polar factor against the lab's (see `process/smoke_C.py`), passes accounting
   (g gradients per step, cooldown q^(t g / n)), whether the table's initial full gradient is charged (say what the
   code does), the grids, and `summary` ("best median").
5. `analyze.py`: `pooled_bias` (jackknife), the scale sqrt(K d) of the nuclear norm of c 11^T, each macro's
   definition against its name and its provenance string (ratios, percentages, which batch size, signed or not),
   the tables' columns (is "last iterate" a median or a mean? does the caption that will describe it match?), the
   figure (what each marker shows; upper limits).
6. Anything in the design that makes a comparison unfair (equal gradient cost, tuning grids, sampling law).

Write your findings to `experiments/bias_law/two_batch/process/reviews/code_review.md` as a numbered list, each with:
severity (must fix / should fix / optional), file:line, what is wrong, the evidence (a quoted line, or the output of
a check you ran), and the exact fix you propose. End with the list of what you checked and found right. Your final
message: the must-fix and should-fix items in two lines each, and the path of the file.
