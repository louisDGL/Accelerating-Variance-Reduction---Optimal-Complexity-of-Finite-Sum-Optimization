# Adam study: status

Kept current by the orchestrator. The request, the notation, the working hypotheses H1-H10 and the rules common to all
agents are in `BRIEF.md` (same folder). Branch: `adam-generalization`.

## Questions for the user

None open. For information: the cluster limits jobs during teaching hours; the exact hours were not given, so the
study assumes that its jobs may run from 18:45 to 07:00. Say so if the real window differs.

## State (2026-12-22, 19:15 CET)

- **Resumed on 2026-12-22 at 19:25, at the user's request, inside the user's interactive session** (no detached
  orchestrator for now: the study advances only while that session stays open). The two stops of 2026-12-21 are
  explained: the cluster limits jobs during teaching hours. Since 2026-12-22 every compute job of the study runs
  between 18:45 and 07:00 only (`adam/tools/cluster.py` enforces it). Wave 1 is launched for the third time (eleven
  agents, asked to return before 20:45), from the partial outputs listed below. Nothing is proved and nothing is
  reviewed.
- **Stopped from 2026-12-21 16:40 to the evening of 2026-12-22.** Wave 1, relaunched at 16:30, was interrupted again at 16:40:46: every process of the study
  on the host machine was terminated from outside, before any agent had returned. Nothing has been relaunched. The
  files written up to 16:41 are saved as they were (unreviewed, possibly incomplete): the literature notes
  `paper/adam/notes/lit_*.md`, the notes `t4_finite_sums.tex`, `n2_screening.md`, `o1_bounded_rules.tex`, the checks
  in `adam/checks/`, `adam/experiments/n2_screen.py` and `n3_mnist.py`, and the result files in `adam/results/`
  (among them `t2_mc.json`, from a compute job that finished at 16:41; the part file `n2_part_fb.json` and the raw
  screening output `n2_screen.json` stay local, outside the repository). The bullets below
  describe the state before that interruption.

- Scaffold in place: `adam/` (`lab/`, `checks/`, `experiments/`, `results/`, `tools/cluster.py`) and `paper/adam/`
  (`notes/preamble.tex`, `process/BRIEF.md`, this file).
- One scout has run (`adam/checks/scout_meanfield_1d.py`, Monte Carlo, dimension one, unreviewed; table in `BRIEF.md`,
  Section 4): the zero of Adam's stationary mean field follows a `1/b` law whose constant goes from the sign-descent
  constant of paper I at `beta2 = 0` to `(1-beta1)(1-beta2)/(2(1-beta1 beta2))` as `beta2 -> 1`.
- Two leads were added to the brief (H9: exact one-dimensional integral for the mean field; H10: for
  `beta1 = beta2` the mean field is the derivative of a convex potential). Derived on paper, not checked.
- **Wave 1 was interrupted at 15:43** (ten agents, launched at 15:30): every process of the study on the host
  machine was terminated from outside, the orchestrator and its watchdog included. At the user's request of 16:17 the
  orchestrator was restarted at 16:23.
- **Wave 1 was relaunched at 16:30** (ten new agents, same tasks, each told to read, check and complete the partial
  files of its predecessor; asked to return before 17:50; the host job of the orchestrator ends at 18:23). The
  interrupted agents could not be continued with their context (their transcripts belong to the previous session).
- What the partial literature notes already report (unreviewed; summarized in `BRIEF.md`, end of Section 4): the
  characterization of Adam's limit as a zero of its mean field is published for `eps > 0` (Dereich and coauthors,
  2024-2026), with a non-explicit bound `O((1-beta2)/M)` on the bias; the underestimation of rare tokens by adaptive
  methods is published for RMSProp with periodic arrivals (Kar, 2026); "AdamSAGA" is published as a heuristic
  (Batardiere and Kwon, 2023); the analogy Shampoo : Muon :: Adam : Signum is published. Still not found: an explicit
  leading term of the bias, `eps = 0`, lattice noise, a structure for `beta1 = beta2`, any analysis of table-fed Adam.
- Two notes of the orchestrator, unreviewed: `paper/adam/notes/o1_bounded_rules.tex` (a bounded update rule with
  finite memory is biased for some centred noise law, or blind: three-page proof) and the lead H11 of the brief
  (rare events with random arrivals: the equilibrium probability collapses faster than in the periodic case).
- Nothing is proved by a reviewed proof and no number is reviewed yet.

## Plan

Each phase is one or two waves of agents (at most about ten at a time), followed by a commit. A result enters the
report only after a second agent, briefed to refute it, has failed to do so; its status (proved, derived, numerical,
heuristic, open, refuted) is recorded here.

**Phase 1: state of the art, formalization, first numerics (wave 1, ten agents).**

| Label | Task | Output |
|---|---|---|
| L1 | Literature: where Adam, RMSProp and sign-type steps with memory converge; bias and limit points; non-convergence and conditions on `beta2`; decorrelation fixes (delayed or independent second moment); stationary analyses; Adam as sign descent with variance adaptation; heavy-tailed class imbalance. Verdict on the novelty of H1-H3, H8. | `paper/adam/notes/lit_adam_limit.md` |
| L2 | Literature: variance reduction inside adaptive, sign and normalized steps (SVRG/SAGA with Adam or AdaGrad, momentum-based variance reduction, preconditioned SVRG/SAGA), linear rates, geometric step decay. Verdict on the novelty of H7 and of table-based Adam variants. | `paper/adam/notes/lit_vr_adaptive.md` |
| L3 | Literature: Edgeworth and Cornish-Fisher expansions for self-normalized sums and Student's statistic, lattice summands, expansions of smooth functionals without Cramér's condition, weighted sums. Tools for H2-H4, with exact statements. | `paper/adam/notes/lit_selfnormalized.md` |
| L4 | Literature: Muon, Shampoo, SOAP and whitening as one family; theory of Muon near optima published since the papers; the strongest published methods for strongly convex finite sums (what a new algorithm must beat, and on which benchmarks). | `paper/adam/notes/lit_matrix_family_sota.md` |
| T1 | Theory (session model): H1 and H5. Statement and proof that Adam with fixed `beta1, beta2` and decreasing steps converges to the zero of its mean field; monotonicity of the scalar mean field (prove it or find a counterexample); the chain `(m, v)`; `eps >= 0`. | `paper/adam/notes/t1_convergence.tex` |
| T2 | Theory: H2 and H3. The constant `C(beta1, beta2)` as an explicit Gaussian functional, its expansion as `beta2 -> 1` with a remainder, its limit at `beta2 = 0` (consistency with `b_eff` of paper I), a table of values; the law in `1 - beta2` at any batch size. | `paper/adam/notes/t2_first_order_law.tex` |
| T3 | Theory (session model): H4. Discrete noise: for `beta2` in `(0,1)` the `1/b` law for bounded lattice noise, with rates; failure at `beta2 = 0`; the crossover in `b beta2`. | `paper/adam/notes/t3_discrete.tex` |
| T4 | Theory: H7 and the transfer of the SAGA-to-Muon paper. Which statements hold for sign and Adam steps (no-free-lunch theorem, mirror-descent theorem, fixed point with a table, staleness bound, linear rate with bounded ages, scale-invariant Markov chain with `(m, v)`), with proofs, and what fails. | `paper/adam/notes/t4_finite_sums.tex` |
| N1 | Numerics: an accurate solver of the stationary mean field in dimension one (simulation with common random numbers; exact enumeration for lattice noise and short memories); tests of H2, H3, H4, H8 on the cluster. | `adam/lab/meanfield.py`, `adam/checks/`, `adam/results/` |
| N2 | Numerics: SAGA and L-SVRG estimators inside Adam-type steps on the instances of the SAGA-to-Muon paper (reusing `muon/lab`): table feeding `m` and `v`, `v` from raw gradients, frozen table-based diagonal metric, cooldown against constant steps; baselines SAGA, the SAGA-Muon recipe, Adam, the sign control. First screening on the cluster. | `adam/lab/vradam.py`, `adam/experiments/`, `adam/results/` |

**Phase 2: contradiction (wave 2).** One refuter per theory note (numerical attack and audit of the proof), one
novelty verifier per result claimed new (opens the sources, looks for closer prior art), one reviewer per numerics
script (bugs, statistics, fairness of comparisons). Notes are corrected or their claims downgraded.

**Phase 3: the algorithm (waves 3 and 4).** A panel of three independent designs (from the bias law: a normalization
whose mean field has no bias; from the finite-sum recipe: table, scale-invariant steps, schedule or automatic length;
from the matrix family H6: whitened matrix steps with memory), two judges, implementation, then a fair benchmark on
the cluster (protocol of Section 2.3 of the SAGA-to-Muon paper: same tuning budget for every method, tuning seeds
separate from confirmation seeds, step grids of ratio `2^(1/4)`; the paper's instances and MNIST softmax), and an
adversarial review of the protocol. A negative outcome is reported as such.

**Phase 4: the report.** `paper/adam/report_adam.tex` in the style of `paper/paper_saga_to_muon.tex`: overview first,
findings with status tags and hypotheses, limitations, where each number comes from; figures drawn by scripts of
`adam/experiments/`; two reviewers of the text against its sources and one verifier; final message for the user.

## Next step

1. Collect wave 1 (relaunched at 16:30). For each label of the table above: the output file exists and the agent
   returned a summary (record it in a section "Results of wave 1" below, with its status "unreviewed"). **If the
   orchestrator was restarted while the wave was running**, the agents died with it: look at which output files exist
   (`ls paper/adam/notes adam/lab adam/checks adam/experiments adam/results`), and relaunch only the labels whose
   output is missing or visibly unfinished (prompts: `process/ops/wave1/<label>.prompt.txt`, local, plus the
   instruction to read, check and complete the existing files and the brief's paragraph on prior art).
2. Commit; relay if less than 60 minutes are left on the host job; then launch Phase 2 (contradiction): one refuter
   per theory note (T1-T4, O1) and per numerical result (N1, N2), one novelty verifier per result claimed new, and
   two explorations that wave 1 did not cover: a theory note on the rare-event regime (H11, against Kar's periodic
   formula and N1's numbers) and a first design panel for the algorithm (Phase 3) informed by the prior art.

## Compute jobs

None.

## Log

- 2026-12-21 15:30. Scaffold, brief, plan; scout script saved. Orchestrator launched in a detached session.
- 2026-12-21 15:30. Wave 1 launched (L1-L4, T1-T4, N1, N2). Leads H9 and H10 added to the brief.
- 2026-12-21 15:43. Interrupted (all processes of the study terminated from outside); partial outputs saved.
- 2026-12-21 16:23. Orchestrator restarted at the user's request. 16:30: wave 1 relaunched on the partial files; prior art and lead H11 added to the brief.
