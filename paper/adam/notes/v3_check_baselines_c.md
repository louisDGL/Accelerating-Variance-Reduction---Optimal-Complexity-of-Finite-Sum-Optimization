# Reading of four published baselines by the orchestrator (25 December 2026)

For the reader who asks whether a method to beat was implemented fairly. The four files below were written by other agents; the orchestrator read them line by line. Nothing was run
for this note, and the papers were not reopened for the last three (their pages are cited in `v3_check_baselines_a.md`).

| file | verdict | remarks |
|---|---|---|
| `newton_exact` | faithful to Algorithms 9.5 and 9.2 of Boyd and Vandenberghe as its docstring quotes them | Charges: 1 pass per trial of the line search, K(K-1)/2 matrix passes per Hessian, nothing for the gradient at an accepted point. The trial at the last iterate costs one full pass that a method without line search would not pay (the remark made on sub-sampled Newton): its figures could be lower by at most 1. Its best figures are not within 1 of any figure to beat at 1e-6 or 1e-9 in the counts of 25 December, 00:20. |
| `bp_ssn_unit`, `bp_ssn_unit_c20` | faithful to what they announce: `bp_ssn_bns` without its line search, unit steps | c tuned (centre 20), or c = 20 fixed. The rest of the engine is that of `bp_ssn_bns`, read by two other agents. |
| `bp_nim_pub` | faithful to what it announces: NIM with inexact conjugate gradients | The tolerance rule is that of the authors' public code as described in the docstring; the orchestrator did not open that code. |
