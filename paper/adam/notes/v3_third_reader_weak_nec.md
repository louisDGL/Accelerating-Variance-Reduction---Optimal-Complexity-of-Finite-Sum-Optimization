# Third reading: Propositions `prop:weak` and `prop:nec` (note T9, Section 14.1), 25 December 2026

## Verdict
- **`prop:weak` is right**, formula and constants included. Tag "p". Four steps of the proof or hypotheses were implicit; they are now written.
- **`prop:nec` is right.** Tag "p". The blocks must have equal size and gamma > 0 (added). The conclusion drawn from it for the softmax was an extrapolation
  from quadratics; it now has its own argument, for beta1 = 0. With beta1 = 1/2 it is computed only.
- **The numbers drawn from `prop:weak` are right**, under conditions that must be quoted with them: beta1 = 1/2, no row read again, 0 <= theta_t U_i <= 2 C_i.

Both were derived again before reading the note of the second reader.

## Line by line, `prop:weak`
| Point | Result |
|---|---|
| gradient error, norm of H* at the solution, factor e^(a/2) from the table points | right |
| split of (1 - c_i)^2: 1, 0, (c_t - 1)^2 | right; c_t >= 1 is used (added) |
| Minkowski with an instant that depends on the row; curvature C_i of different instants | right: the comparison C_i against C(W* x_i) is row by row |
| last reading of a new row in the previous pass | right; read again before its turn, a row is no longer new (also in the engine) |
| table points of the start | they leave the sums only from update Q on: "T >= Q" added |
| weights r^-t in the sum over a pass | needs no bound on the length of a pass, because only the last Q moves enter (added) |
| division by 1 - q | q < v_- / (v_- + v_+) <= 1/2 by the condition on the step (added); sums are finite |
| metric: symmetric for H*, eigenvalues in [1/v_+, 1/v_-], gamma <= v_- | right |
| first moment, sum of j (1 - beta1) beta1^j, bias correction | right |
| beta2 | enters only through the bounds on V_t |
| order of the quantifiers | "errors that vanish": the update and the neighbourhood must not depend on the start (added in "How to read the hypotheses"; also used by `thm:tol`) |
| incomplete last block | N = ceil(n/b), the formula for Sigma^2 becomes an upper bound (added) |
| "does not depend on S, n, D" | true of the step without re-reading; false of the neighbourhood, and of Sigma when rows are read again before their turn (added) |

## Line by line, `prop:nec`
Recursion of a pass, roots, conditions at 1 and -1: right. Added: the meaning of f in the first pass; divergence from every start with the table filled there.
Without the visit weight (weight 1 instead of N for the first block) the same computation gives gamma < 2/N, still below 5/N (not in the note).

## Numbers recomputed (`adam/checks/t9_third_reader.py`)
| N | 1/kappa, exact metric | 1/kappa, eigenvalues 0.79 to 1.35 | step of `prop:nec` / step of `prop:weak`, beta1 = 0 |
|---|---|---|---|
| 24 | 74.6 | 128.0 | 10.2 |
| 50 | 100.3 | 172.1 | 13.5 |
| 100 | 134.6 | 230.7 | 18.1 |
| 150 | 160.7 | 275.5 | 21.5 |

- Inequalities of the proof, hill climbing, 140 problems, incomplete blocks and rows read again included: 0.9992 of the bound (one update), 1.0000 (one pass, excess
  1e-15), 0.42 (sum over the updates).
- Greedy adversary at 0.98 of the step, linear iteration: distance smaller after 400 passes in 270 of 270 runs (slowest: 0.83 of the start), peak 1.03.
- `prop:nec` on rows, N = 2 to 64: factor per pass equal to the root to five digits at 0.98 and 1.02 of the threshold; same for the softmax.
- Default step, heavy block: 9.2 to 9.5 per pass (beta1 = 0), 8.9 to 9.4 (beta1 = 1/2). At a random place I find 0.90 to 0.95 for theta = 0.5 (was 0.91 to 0.94) and
  0.24 to 0.26 for theta = 0.8 (was 0.25 to 0.26): ranges widened, Monte Carlo.

## Also changed
"For every problem there is a value of kappa": the condition "the bound on the travel does not shorten the steps" was missing; the size of the neighbourhood depends on kappa.

## Not checked
`thm:tol`, `thm:avg`, `prop:row`, `prop:whole` were used, not checked again line by line; the measured S, A, eigenvalues (0.79 to 1.35) and the engine runs; the full softmax
iteration for `prop:weak` (mine is linear; the second reader ran the full one). Open: the factor sqrt(N) between the two propositions; divergence for every N with beta1 = 1/2.
