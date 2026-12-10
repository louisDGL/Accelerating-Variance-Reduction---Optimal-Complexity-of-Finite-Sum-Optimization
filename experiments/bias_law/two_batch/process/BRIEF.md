# Brief for the detached session "twobatch" (written 2026-12-09, 07:50 CET, by the VSCode session)

You are a fork of the VSCode session, running in tmux: you have the whole conversation. The user is closing VSCode and
will not answer. Do the task below to the end, alone, and deliver the report.

## The request (user, 2026-12-09, verbatim)

"Est-ce que tu peux étudier la faisabilité de l'idée que tu avais eu auparavant : 4. Piste non publiée (mon calcul).
Une correction sans table : prendre comme pas √2·polar(G_2b) − polar(G_b), avec deux batchs emboîtés de tailles b et
2b. À l'ordre dominant, le terme en 1/b s'annule, par 0-homogénéité de polar et développement d'Edgeworth. Le poids
est √2 et non 2, car la pente du champ moyen croît en √b. Je vais devoir éteindre VSCode donc dans la mesure du
possible, fais des agents détachés de cette session. J'aimerais que tu me fasses un rapport Latex d'une ou deux pages
qui compare les résultats (précision, biais...) avec ton idée, avec SAGA+MuON et MuON, SAGA seuls."

Deliverable: a LaTeX report of ONE OR TWO PAGES (PDF built), in English like every document of the repository,
comparing the idea with SAGA+Muon, Muon alone and SAGA alone, on bias and precision (and cost).

## Rules for an unattended session

- Never wait for the user. Decide, and write each decision in `process/DECISIONS.md` (one line each).
- Do NOT call the Workflow tool (its confirmation dialog can only be answered by the user). For independent checks use
  the Agent tool, `effort: 'high'`, at most 6 agents in total, narrow briefs written to `process/prompts/*.md`
  (reviewers on `model: 'opus'` for a less correlated read). Ultracode's "use a workflow" does not apply here.
- If a permission prompt appears, do not fight it: find another way or record it and continue.
- Machine: shared, 16 cores. At most 8 worker processes, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. System python3
  (numpy 1.22, scipy 1.9, matplotlib 3.7; no `-I`). `cp`, `mv`, `rm` are aliased to `-i`: use `command cp -f` etc.
- Git: stay on `main`. No commit, no push, no branch, no stash. Do not edit any tracked file. Only ADD files, in:
  `experiments/bias_law/two_batch/` (scripts, `process/`), `results/bias_law/two_batch/` (JSON, logs),
  `figures/bias_law/` (files named `fig_twobatch_*`), `theory/bias_law/notes/two_batch_correction.tex` and `.pdf`.
  Build LaTeX with `-output-directory` in your scratchpad, then copy the PDF next to the `.tex`.
- Budget: aim to finish within about 2 hours of wall-clock. If something fails, deliver what is established and say
  what is missing; a smaller honest report beats a late complete one.
- When done: (1) write `process/STATUS.md` (what was run, what was not, where the files are); (2) send the PDF to the
  user with SendUserFile and a PushNotification if those tools exist in your session; (3) final message in French,
  short: verdict, the three numbers that matter, the path of the PDF, what is not established.

## The idea, and what is known before any new run

Per step, draw 2b samples, split in two halves: G1, G2 (half-batch gradients), Gbar = (G1 + G2)/2. Steps compared:
- Muon(b): polar(G1). Muon(2b): polar(Gbar)  [same gradient cost as the idea].
- R1 (as first stated): sqrt(2) polar(Gbar) - polar(G1).            2b gradients, 2 polar factors.
- R2 (both halves, same mean field, less variance): sqrt(2) polar(Gbar) - (polar(G1) + polar(G2))/2.   3 polar.
- Control with the naive weight: 2 polar(Gbar) - polar(G1).
Why sqrt(2): with Phi_b(G) = E polar(G + xi_b), 0-homogeneity gives Phi_b(G) = E polar(sqrt(b) G + sqrt(b) xi_b), and
the lemma of `theory/bias_law/proofs/p_fourier.tex` (lines 45-58: grad Psi(x) = J(x - xhat) + e(x), xhat = O(eps),
e = O(eps^3), eps = b^(-1/2)) gives Phi_b(G) = sqrt(b) J G - b^(-1/2) J xhat_1 + O(b^(-3/2)) for |G| <= A/b. Then
alpha Phi_2b - Phi_b has constant term (alpha/sqrt(2) - 1) b^(-1/2) J xhat_1: zero iff alpha = sqrt(2), and the slope
is then sqrt(b) J (that of Muon(b)): the zero moves from g*/b to O(b^(-2)). With alpha = 2 the zero is predicted at
(sqrt(2)-1)/(2 sqrt(2)-1) = 0.2265 times the zero of Muon(b): a parameter-free test of the theory.
Checked on 2026-12-01 in dimension one only (sign steps, noise Exp(1)-1, exact Gamma cdf): plain zero 1/(3b);
alpha = sqrt(2): 8e-6 at b = 4 and about 1/b^2 decay; alpha = 2: ratio 0.229. Nothing in matrices, nothing dynamic.
Not a variance reduction: the noise of the step does not vanish at W*, so no linear rate is expected, and on a
geometric cooldown (finite total length) it should freeze like Muon. The combined step has operator norm between
sqrt(2)-1 and sqrt(2)+1, and its potential sqrt(2) Psi_2b - Psi_b is a difference of convex functions (in 1-D Gaussian
the field keeps the right sign everywhere; in matrices this is to be looked at numerically).
Status words to use: "derived from the lemma (leading order)", "checked numerically", "measured on these instances".
The idea is the session's own derivation; literature searches of 2026-11/12 found no multilevel or Richardson
debiasing of a sign, normalized or polar step (see `muon/literature_check.md`, query S5): say "not found", not "new".

## Experiments (write one script per phase in `experiments/bias_law/two_batch/`, results as JSON)

A. Mean field, static (no dynamics). Additive noise with i.i.d. entries Exp(1)-1, whose batch mean is exactly
   Gamma(b,1)/b - 1 (see `muon/theory_checks/check_minibatch_offset_exact.py`); nested pair: xi_2b = (xi_b + xi_b')/2.
   Sizes: 1x1 (exact, gamma cdf), 1x3 (normalized step, closed form), 2x3 (the paper's instance; use the closed form
   polar(M) = (M M^T)^(-1/2) M with the 2x2 inverse square root, so that 1e8-1e9 samples are cheap), and one generic
   size by SVD (3x3, fewer samples, small b). By exchangeability the zero is c 11^T: solve the scalar equation with
   common random numbers. For b = 1, 2, 4, ..., 256: zero of Phi_b, of sqrt(2) Phi_2b - Phi_b, of 2 Phi_2b - Phi_b;
   report b |G|_*, b^2 |G|_*, fitted log-log slopes, and Monte-Carlo error bars from independent replications.
   Expected: plain b |G|_* -> 0.464 for 2x3 (paper); corrected slope about -2; naive ratio -> 0.2265.
   Also look at the direction and sign of the corrected field away from the zero (|G| from 0.1/sqrt(b) to 10/sqrt(b)):
   is <field(G), G> > 0 everywhere sampled? Report any region where it is not.
B. Dynamics, decaying steps, on the finite sum of the paper's Figure 3(b)-(c): reuse `ls_problem`, `length`,
   `run_minibatch`, `run_saga`, `mean_field_root`, `weighted_lad` of `muon/theory_checks/make_paper_figures.py`
   (import them; do not edit that file). n = 2000, K = 2, d = 3, eta_t = 0.3 (1 + t/200)^(-3/4), same horizon, chains
   and tail averaging as the paper's panel (c). Methods: Muon(b), Muon(2b), R1, R2, the alpha = 2 control,
   SAGA-Muon with the same fixed lengths, nuclear-scaled SAGA-Muon (existing), Euclidean SAGA at its textbook constant
   step. b in {1, 2, 4, 8, 16, 32}. Per method and b: bias = nuclear norm of the full gradient at the tail-averaged
   iterate (mean and standard error over chains), times the batch size; distance of the averaged and of the last
   iterate to W_LS; gradient evaluations and polar factors per step; memory. Add the zero of the corrected mean field
   on this instance (extend `mean_field_root`'s idea) to compare runs with theory. Same sampling law as the existing
   runs (check whether it is with replacement) for every method.
C. Muon's recipe, geometric cooldown, the deck's benchmark (least squares 8x40, n = 200, the instance of slide 9 and
   of `muon/experiments/exp_M9_schedule.py`): exact polar factor, no momentum, b = 1 and b = 16, 300 passes, 5 seeds.
   Methods: Muon, R1, R2, SAGA-Muon, Euclidean SAGA (constant step). For the methods without a table, tune (q, eta_0)
   on the same small grid as the table (say q in {0.75, 0.8, 0.9, 0.95}, eta_0 in {0.03, 0.1, 0.3}) and report the
   best final relative squared distance of each, with the grid stated. This is the "precision" comparison in the
   regime where SAGA-Muon reaches 1e-29: the expected, honest outcome is that R1/R2 freeze like Muon.
D. Only if A-C are done and checked: momentum (two EMA buffers, beta = 0.9) on the instance of B.

## Rigor (lessons of this project; see the memory notes on the thesis-defense standard)

- Equal cost: always put Muon(2b) next to R1/R2 (same gradients per step). State polar factors per step and memory.
- Every number in the report comes from a JSON file through a script that writes LaTeX macros or the table
  (`numbers.tex`); no number typed by hand. Figures from the same JSON.
- Standard errors over chains/seeds on every measured quantity; say when a difference is inside them.
- Controls tuned on the same grid; say when something is untuned. Run long enough to tell a floor from a transient.
- One sentence per claim on its status (derived / checked numerically / measured on which instance). No claim on deep
  networks, on other noise laws, or on momentum unless D was run.
- Before writing the report, have the code and the numbers reviewed by independent agents (code against this brief;
  each number of the report against the JSON; the derivation; fairness of the comparison). Then have the FINAL text
  reviewed once more: condensation errors appeared at that stage every time in this project.

## Report (`theory/bias_law/notes/two_batch_correction.tex`, at most 2 pages, 10pt, standard packages)

Title; a three-line verdict first. 1. The idea and why sqrt(2) (formula, four lines, status). 2. What is compared
(small table: step, gradients and polar factors per step, memory, what its limit is). 3. Results: one figure of the
bias against the batch size in log-log (Muon slope -1, corrected about -2, table methods at their floor), one table
or figure of precision (decaying steps: B; geometric cooldown: C) for the idea, SAGA+Muon, Muon, SAGA. 4. Verdict on
feasibility: when it helps (no table, streaming data, large batches), what it costs (twice the gradients of Muon(b),
2-3 polar factors, more step noise, no linear rate), what is not established, next steps. One line on reproducibility
(scripts, seeds, runtime).
