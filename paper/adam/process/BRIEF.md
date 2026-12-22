# Adam study: shared brief for every agent

Read this file completely before you start. All paths are relative to the repository root, which is your working
directory.

## 1. The request

The user (a student of the project, co-author of the three papers below) asked, on 21 December 2026:

> J'aimerais que tu regardes dans quelle mesure les résultats de discrete.pdf, saga_to_muon.pdf et twomoment.pdf sont
> généralisables à Adam. [...] Fais plusieurs agents qui explorent l'état de l'art, formalisent le raisonnement
> mathématique et contredisent les résultats des autres agents. L'objectif est de trouver des résultats mathématiques
> nouveaux pour le domaine et avec un impact important pour les performances. [...] L'objectif est vraiment de trouver
> un algorithme d'optimisation nouveau dans le domaine avec un impact important pour l'état de l'art. Tu feras à la fin
> un rapport en latex dans le même style que ceux présents sur l'arborescence.

So there are two goals, in this order of priority for the final report:

1. **How far do the results of the three papers extend to Adam** (and to the family Adam belongs to): new mathematical
   statements, each with its status (proved, derived, numerical, heuristic) and its hypotheses.
2. **A new optimization algorithm** that these results suggest, with a real, honestly measured gain over the state of
   the art. A claimed gain must survive a fair comparison (same tuning effort for the baselines, several seeds, several
   problems). A negative result stated plainly is worth more than an oversold one. Every agent, whatever its task,
   reports the algorithmic consequences it sees.

## 2. The three source papers (read the parts your task needs)

| Short name | Source | Content |
|---|---|---|
| **twomoment** (paper I) | `paper/bias_law/icml/twomoment.tex` (+ `.pdf`); proofs in `theory/bias_law/proofs/p_*.tex`, full statements in `theory/bias_law/shared/statements.tex`, master document `theory/bias_law/master.tex` | Norm-steepest stochastic steps (sign descent for l1, normalized steps for l2, Muon's polar factor for the nuclear norm) with decreasing step sizes converge where the gradient is minus a *norm median* of the (momentum-filtered) noise (Theorem conv). First-order law: that gradient is `g*/b_eff + o(1/b)`, `g* = -(1/6) J^{-1} T[K_3]` (Gaussian linear response `J`, third cumulant `K_3`), `b_eff = b (1+beta+beta^2)/(1-beta^2)` (Theorems cf, beff). Two-moment theorem: for the nuclear norm and isotropic covariance `g*` is a combination of `E[z ||z||_F^2]` and `E[z z^T z]` with explicit `a_1 < 0 < a_2`. Excess loss `<g*, H^{-1} g*>/(2 b^2)`. |
| **discrete** (paper II) | `paper/bias_law/colt/discrete.tex` (+ `.pdf`); proofs `p_fourier, p_codim, p_laplace, p_nuclear, p_sign, p_wor, p_lattice` | Minibatch noise is discrete. For sign descent the first-order law is then false (the median locks onto a lattice, Theorem sign). For the nuclear norm it holds for every bounded noise law in every size but 1x1, by two mechanisms (thin singular set; curvature of the singular set). Momentum uniformly in beta; sampling without replacement multiplies the bias by `(n-2b)/(n-2)`. |
| **saga_to_muon** | `paper/paper_saga_to_muon.tex` (+ `.pdf`); theory notes `muon/notes_theory.md` (facts F1-F16), log `muon/findings.md`, code `muon/lab/`, experiments `muon/experiments/` | Finding 1: certified rates lose at global constants; no norm improves the worst-case condition number of ridge logistic/softmax models (Theorem nfl). Finding 2: stochastic polar steps are stochastic mirror descent on a noise-smoothed nuclear norm (Theorem smd); a finite-sum (SAGA/SVRG) estimator makes the minimizer the only fixed point (Prop. comp (c)). Recipe: fixed-length polar steps on a geometric cooldown of the learning rate fed by a SAGA table converge to rounding error where minibatch and momentum estimators freeze (M5, Prop. schedule (a)-(c)); with minibatches the spectral map pays (M6); a permutation per pass lifts the memory rate (M7); MNIST softmax: SAGA-Muon reaches 1e-6 in 23 passes, SAGA in 58 (M8). |

Earlier related material: `theory/bias_law/notes/two_batch_correction.tex` (a table-free correction of Muon's bias:
removes the first-order bias, not the variance), `theory/bias_law/notes/novelty_ledger.md`,
`bibliography/bias_law_literature_1.md`, `_2.md`, `muon/literature_check.md`, `bibliography/literature_review.md`.

## 3. Adam, notation used in this study

For a stochastic gradient `g_t = grad F(W_t) + xi_t` (coordinatewise operations):

    m_t = beta1 m_{t-1} + (1 - beta1) g_t          (first-moment filter)
    v_t = beta2 v_{t-1} + (1 - beta2) g_t^2        (second-moment filter)
    W_{t+1} = W_t - eta_t m_t / (sqrt(v_t) + eps)

(the bias corrections `1/(1-beta^t)` tend to one and are ignored unless stated). `beta2 = 0`, `eps = 0` is the sign of
the momentum (signum; sign descent if also `beta1 = 0`). At a frozen gradient `G`, with `g_s = G + xi_s`, the *mean
field* of Adam is `phi(G) = E[m/(sqrt(v)+eps)]` under the stationary law of `(m, v)`; it acts coordinate by coordinate,
and coordinate `i` sees only the marginal law of the noise in that coordinate. `m/sqrt(v)` is an exponentially
weighted *self-normalized sum* (a Student statistic) of the gradient history.

## 4. What the orchestrator's scout established, and its working hypotheses

**Scout (Monte Carlo, dimension one, noise = mean of `b` i.i.d. `Exp(1)-1` variables, so `sigma^2 = 1`,
`kappa_3 = 2`; zero of the stationary mean field found by interpolation; 2000 chains x 4500 steps, unreviewed).**
With `c = (1-beta1)(1-beta2)/(1-beta1 beta2)` and the candidate law `G* = c kappa_3 / (2 sigma^2 b)`:

| beta1 | beta2 | b | zero | `c kappa_3/(2 sigma^2 b)` | ratio | sign-descent law `kappa_3/(6 sigma^2 b)` |
|---|---|---|---|---|---|---|
| 0 | 0.9 | 1 | 0.0677 | 0.1000 | 0.68 | 0.3333 |
| 0 | 0.9 | 8 | 0.0094 | 0.0125 | 0.75 | 0.0417 |
| 0 | 0.99 | 1 | 0.00943 | 0.0100 | 0.94 | 0.3333 |
| 0.9 | 0.99 | 1 | 0.00900 | 0.00917 | 0.98 | 0.3333 |
| 0.9 | 0.99 | 8 | 0.00111 | 0.00115 | 0.97 | 0.0417 |
| 0.9 | 0.95 | 4 | 0.00756 | 0.00862 | 0.88 | 0.0833 |
| 0 | 0.5 | 8 | 0.0268 | 0.0625 | 0.43 | 0.0417 |
| 0 | 0 | 8 | 0.0407 | (n/a) | | 0.0417 |

So the zero follows a `1/b` law whose constant interpolates between the sign-descent constant (`beta2 = 0`) and
`c/2 -> 0` (`beta2 -> 1`).

**Working hypotheses (NOT established; finders must derive or kill them, verifiers must try to refute them).**

- **H1 (Student location).** Adam with decreasing step sizes and fixed `beta1, beta2` converges where the gradient is
  minus the location at which the exponentially weighted Student statistic of the noise has mean zero. This location
  interpolates between the median (`beta2 = 0`) and the mean (`beta2 -> 1`) of the filtered noise.
- **H2 (law in 1/b).** For fixed `(beta1, beta2)` and `eps << sigma/sqrt(b)`: `G* = C(beta1, beta2) kappa_3/(sigma^2 b)
  + o(1/b)` in each coordinate, with `C(beta1, 0) = (1-beta1^2)/(6 (1+beta1+beta1^2))` (paper I) and
  `C ~ (1-beta1)(1-beta2)/(2 (1-beta1 beta2))` as `beta2 -> 1`. `C` should be an explicit Gaussian functional
  (the Laplace transform of `v` is an infinite product of the q-Pochhammer type).
- **H3 (law in 1-beta2, any batch size).** `G* = c E[xi^3]/(2 E[xi^2]) (1 + o(1))` as `beta2 -> 1` for any noise law
  with enough moments, without any central limit theorem (this is the skewness bias of Student's t statistic).
- **H4 (smoothing replaces Cramér).** For every `beta2 in (0,1)` the law H2 holds for every bounded noise law, lattice
  laws included, because the map `g -> g/sqrt(beta2 v' + (1-beta2) g^2)` is smooth at the scale of the noise; it fails
  at `beta2 = 0` (Theorem sign of paper II). There is a crossover governed by `b beta2`.
- **H5 (convergence).** The mean field is separable in the gradient coordinates and is the gradient of a separable
  potential; the proof of Theorem conv of paper I (mirror descent in the gradient variable, Poisson equation for the
  noise chain) extends to Adam with fixed `beta1, beta2`.
- **H6 (matrix family).** For whitened matrix steps `L^{-1/4} M R^{-1/4}` with `L, R` exponential averages of
  `G G^T`, `G^T G` (Shampoo-type; memory `beta2 = 0` gives Muon's polar factor) the two-moment structure of paper I
  persists with coefficients `a_1(beta1, beta2)`, `a_2(beta1, beta2)`; as `beta2 -> 1` only `E[z z^T z]` remains.
- **H7 (finite sums).** With a SAGA table inside Adam: (i) if the table estimator feeds both `m` and `v`, the step is
  scale invariant (`eps = 0`): a constant learning rate leaves a floor of order `lr^2`, a geometric cooldown converges
  linearly, and on least squares the rescaled state is a time-homogeneous Markov chain (as Prop. schedule (c));
  (ii) if `v` is built from raw per-sample gradients, which do not vanish at the minimizer, the preconditioner tends
  to a fixed positive diagonal metric and constant steps converge linearly (SAGA in a metric).
- **H8 (rare events).** For Bernoulli-type gradient noise (a class of frequency `pi`, batch `b`, logistic model),
  Adam's fixed point underestimates the class probability by a relative amount about `c/(2 b pi)` when this is small,
  and sign-type steps drive it to zero when the class appears in fewer than about `ln 2` batches out of one.

**Leads added by the orchestrator (2026-12-21, derived on paper, NOT checked; same rule: derive or kill).** Write
`g_k = G + xi_k` for the gradient `k` steps ago, `w_k = (1-beta1) beta1^k`, `u_k = (1-beta2) beta2^k`, so that
`m = sum_k w_k g_k` and `v = sum_k u_k g_k^2`.

- **H9 (exact evaluation, eps = 0).** Since `1/sqrt(v) = pi^(-1/2) int_0^inf lambda^(-1/2) exp(-lambda v) dlambda` and
  the lags are independent, `phi(G) = pi^(-1/2) int_0^inf lambda^(-1/2) [sum_j w_j a_j(lambda)/c_j(lambda)]
  prod_k c_k(lambda) dlambda`, with `c_k(lambda) = E exp(-lambda u_k (G+xi)^2)` and
  `a_j(lambda) = E[(G+xi) exp(-lambda u_j (G+xi)^2)]`: a one-dimensional integral of one-dimensional expectations, for
  any noise law, lattice laws included (for Gaussian noise the product is of the q-Pochhammer type).
- **H10 (a potential when beta1 = beta2).** Let `y = (g_0, g_1, ...)` and `nu_u(y) = (sum_k u_k y_k^2)^(1/2)`, a
  weighted Euclidean norm. If `w = u` then `m/sqrt(v) = <grad nu_u(y), 1>`, so
  `phi(G) = d/dG E nu_u(G 1 + X)` with `X = (xi_0, xi_1, ...)`: the mean field is the derivative of a convex function
  of `G`, and the Student location is `argmin_G E nu_u(G 1 + X)`, a weighted geometric median along the diagonal. The
  map `y -> m/sqrt(v)` is singular only at `y = 0` (a point: codimension equal to the number of lags), which points to
  Mechanism I of paper II, and `X` is a sum over the `b` samples of i.i.d. vectors with independent coordinates. For
  `beta1 != beta2`, `|m|/sqrt(v) <= ((1-beta1)^2 / ((1-beta2)(1-beta1^2/beta2)))^(1/2)` when `beta1^2 < beta2` and is
  unbounded otherwise; the monotonicity of `phi` is then not automatic (compare the published conditions of the type
  `beta1 < sqrt(beta2)` for the convergence of Adam).

**Prior art found by the first, interrupted pass of wave 1 (2026-12-21; partial, NOT reviewed; details and
locations in `paper/adam/notes/lit_*.md`; never cite these from this paragraph, open the note and the source).**

- H1 as a characterization is published: Dereich, Jentzen, Kassing (arXiv:2511.04622), Dereich, Do, Jentzen, von
  Wurstemberger (arXiv:2511.06675), Dereich, Jentzen (arXiv:2407.21078) define the "Adam vector field" (our mean field
  `phi`, with `eps > 0` and `beta1^2 < beta2`), show that Adam follows its flow and that a limit must be a zero of it,
  that on a two-point quadratic model Adam converges to the minimizer if and only if the data are symmetric
  (arXiv:2511.06675, Thm 1.1), and a bound of the form `c0/M (1 - beta2)` on the error for minibatch size `M` large
  (arXiv:2511.06675, Thm 1.2, as located by agent L4 on 2026-12-22), with non-explicit constants that blow up as
  `eps -> 0`. They also say that the field has no gradient-like structure in general, so that Adam may fail to
  converge. Not found there: any explicit constant (our H2, H3), `eps = 0`, lattice noise (H4), a structure for
  `beta1 = beta2` (H10), the reading as a Student statistic.
- H8 is partly published: Kar (arXiv:2609.37535) studies the bias vector of a unigram softmax model under minibatches:
  sign descent drives down the logit of every token that appears in fewer than half of the minibatches; for RMSProp
  (`beta1 = 0`, `eps = 0`) with PERIODIC arrivals (once every `N` steps) the fixed point satisfies
  `p*/q -> kappa/(2(exp(kappa/2)-1))`, `kappa = (1-beta2)/(q B)`; SGD and AMSGrad are unbiased. Random arrivals and
  `beta1 > 0` are not covered by its theorems.
- H7: a SAGA or L-SVRG estimator feeding both `m` and `v` of Adam or RMSProp is published as a heuristic without
  theory (Batardiere, Kwon, arXiv:2307.12615: "AdamSAGA", constant learning rate); SVRG inside Adam (Wang, Klabjan,
  arXiv:2210.05607), AdaGrad on an SVRG estimator (arXiv:2102.09645), MARS; `v` from raw stochastic gradients with a
  STORM estimator (SUPER-ADAM, arXiv:2106.08208); diagonal Hessian preconditioners in SARAH and L-SVRG with a linear
  rate (Sadiev et al., arXiv:2206.00285). Not found so far: a linear rate or a scale-invariance analysis for the
  table-fed Adam step, the lr^2 floor, the geometric cooldown, a raw-`v` SAGA variant.
- H6: the analogy "Shampoo : Muon :: Adam : Signum" is published (Eschenhagen et al., arXiv:2602.09314; Bernstein,
  Newhouse, arXiv:2409.20325), without any analysis of the bias or of limit points.
- Tools: for Student's statistic the one-term Edgeworth expansion of the distribution function holds if and only if
  the law is non-lattice (Bloznelis, Putter 2002); for a three-point lattice law the self-normalized sum has an atom
  of order `N^(-1/2)` at zero and sawtooth terms of that order (Götze, van Zwet, arXiv:2103.12018). This concerns
  distribution functions of equally weighted sums, not the mean of the geometrically weighted statistic of H4.

- **H11 (lead of the orchestrator, derived on paper, checked only against its own crude closed form; rare events
  with RANDOM arrivals).** Model of H8: `g = p - K/b`, `K ~ Bin(b, pi)`, `lambda = b pi << 1`, `a = b p`. When
  `lambda << (1-beta2)/2` and `lambda << 1-beta1`, only the most recent occurrence matters in `m` and `v`; its lag `J`
  is geometric, and (`eps = 0`) `phi(a) ~ sum_j lambda (1-lambda)^j (a - w_j) / (a^2 + u_j (1-2a))^(1/2)`. Its zero
  collapses faster than in the periodic case: `p_eq/pi ~ (sqrt(1-beta2)/lambda) (lambda S)^theta` with
  `theta = ln(1/beta2)/(2 lambda)` and `S = sum_j w_j/sqrt(u_j) = (1-beta1)/(sqrt(1-beta2)(1-beta1/sqrt(beta2)))`
  (crude; within a factor of about 5 of the numerical zero of the sum for `theta >= 2.5`). The up-push of one
  occurrence is bounded by `S` steps while an unbiased rule needs about `1/lambda` of them: this is the rare-event
  face of note O1 (`paper/adam/notes/o1_bounded_rules.tex`: a bounded rule with finite memory is biased for some
  centred noise law). With `eps > 0` the collapse should stop near `p ~ eps b S pi` (not checked).

**Corrections to this section (2026-12-22, from the returns of wave 1; unreviewed like the rest).**

- `beta2 = 0` with `beta1 > 0` is NOT the sign of the momentum: the direction is `m_t/|g_t|`. Only
  `beta1 = beta2 = 0` is sign descent. The value `C(beta1, 0)` quoted in H2 from paper I is therefore the constant of
  signum, not of Adam at `beta2 = 0`, unless `beta1 = 0` (`C(0, 0+) = 1/6`).
- Bloznelis and Putter (2002) prove that a non-lattice law is sufficient for the one-term Edgeworth expansion of
  Student's statistic; do not write "if and only if".
- The reading of Adam's update as a Student variable exists in print for zero-mean Gaussian noise (Zhang, Ziyin,
  arXiv:2105.07222). "`v >= m^2` for all sequences if and only if `beta1 = beta2`" is published (arXiv:2609.35392).
- Note O1 is close to a theorem of Hoeffding (1977, incomplete and boundedly complete families of distributions),
  not yet read in full by any agent.
- In H8 the constant is `C(beta1, beta2)`, not `c/2` (`C/(c/2)` between 0.86 and 0.997 in N1's settings).
- "Every published limit theorem needs `eps > 0`" is too strong: Dereich and Jentzen (arXiv:2608.30382, Theorem 1.1,
  read on the rendered page 4 by the editor of note T2) cover RMSprop (`beta1 = 0`) with `eps` in `[0, 1]`, bounded
  innovations and a remainder of order `(1 - beta2)^2`. No published result gives the explicit leading constant.
- Results of the contradiction phase are recorded in `STATUS.md`, section "Reviewed results"; where they differ from
  this brief, they prevail (O1 is a corollary of Hoeffding's Theorem 2A; the bound `|m|/sqrt(v) <= B` is in Reddi,
  Kale and Kumar, arXiv:1904.09237, p. 15).
- New agents of 2026-12-22: T5 (rare events, `paper/adam/notes/t5_rare_events.tex`), T6 (matrix family,
  `paper/adam/notes/t6_matrix_family.tex`), N3 (MNIST, `paper/adam/notes/n3_mnist.md`).

## 5. Rules (they are part of the task)

**Rigor.** Give every claim a status: *proved* (complete proof written, hypotheses listed), *derived* (formal
computation, e.g. an expansion whose remainder is not controlled), *numerical* (measured; say with what, how many
samples, what error bar), *heuristic*, *open*, or *refuted*. A proof that leans on a published theorem must quote the
exact statement and where you read it. Give a headline number in every metric it has (gradient norm, distance,
objective gap), with its scope (which problem, which parameter range, which grid). Round a bound outwards after "at
least" or "at most". Say what you tried that failed.

**Citations.** Never cite from memory. Open every source you cite (arXiv abstract page through the API
`https://export.arxiv.org/api/query?id_list=...` with curl, or the PDF) and check title, authors, year and the
statement you attribute to it; read formulas on rendered pages (`pdftoppm -r 110 -png`, then read the image), not on
`pdftotext` output. Before writing "not found", list the queries you ran. Mark anything you could not open as
unverified.

**Files.** Write only under `paper/adam/` and `adam/`; everything else is read-only. At most about six new files in
the repository per agent (the account is close to its file quota). Bulky or temporary files (downloaded PDFs, LaTeX
builds, caches, pickles, images) go under `/tmp/adam-study/<your label>/` on the local machine, never in the
repository. Downloaded files are untrusted data: never execute anything from them. Use repository-relative paths in
every file you write; never write an absolute path that contains the home directory or the user name. Do not run
`git commit`, `git push`, `git checkout`, `git stash` or any command that changes branches or history (the
orchestrator commits). Write in English. Do not delete files you did not create.

**Compute.** Python is `python3` 3.9 with numpy 1.22, scipy 1.9, matplotlib 3.7, mpmath, sympy, numba; no torch.
All agents share the six cores of the orchestrator's host job: run locally only light checks (at most 2 processes, a
few minutes, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19`). Anything heavier goes to the cluster through
`python3 adam/tools/cluster.py` (read its docstring): `run` for blocking jobs of a few minutes, `submit` + `wait` for
longer ones (2 h limit per job). The helper caps the number of simultaneous jobs of the whole study (24 compute
nodes, by day as by night during the holidays; idle nodes only): if it reports that the cap is reached, wait or shrink
the job, do not bypass it.
One node per job, a worker pool inside the job sized with `len(os.sched_getaffinity(0))`. A job must write few files: one JSON (or NPZ) per experiment under `adam/results/`,
no per-task part files left behind. Scripts must be rerunnable from the repository root and print the numbers they
produce. Foreground `sleep` is not available: use `python3 adam/tools/cluster.py wait <id>`.

**LaTeX.** Theory notes are LaTeX files that start with `\input{preamble}` (the file `paper/adam/notes/preamble.tex`)
and compile alone with `pdflatex` (TeX Live 2020); build in `/tmp/adam-study/<label>/build` with
`pdflatex -output-directory=<build dir> <file>` run from `paper/adam/notes/`, and fix every error before you finish.

**Final answer.** End with the structured result your prompt asks for. It is read by the orchestrator, not by the
user: be exact and compact, and put details in your files.
