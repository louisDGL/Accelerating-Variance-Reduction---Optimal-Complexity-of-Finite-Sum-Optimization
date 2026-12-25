# Check of sec_algo.tex and app_algo.tex against the engine `_ct_adam10.py` (by reading, no run)

## Errors corrected in the text (a reader would have inherited them)
1. Refreshes in the first pass: updates 1, 2, 3, 5, 9, ... (the text said 1, 2, 4, ...).
2. `3/t` is not a cap on an update: it RAISES the limit in the first pass. The cap is min(1, max(min(expiry limit, 5b/n if wide), 3/t)). The absolute cap 1 was missing.
3. Wide shape: the limit is 5b/n per update in every pass; the first pass may exceed 5 in total because of 3/t. Rows read again: 1/5, then 1/2 (the table said 1/5 only).
4. Learning rate: min(1/2, kappa min(1/2, 5b/n)); the outer cap was missing. First-pass step: min(1, 5/(t+2D/b)), used only when above eta.
5. Exponent p counts the rows READ (tb), not the distinct rows seen; w and the ridge use the distinct rows.
6. Long rows: law 0.1 uniform + 0.45 curvature x length^2 + 0.45 length^2 (text: curvature only); unseen rows can be drawn; weight 1/n; this share is on top of the half.
7. A batch may have fewer than b rows (skipped rows are not replaced); the mean in the formula of g is over the new rows only.
8. Path T: factor 2 inside the root was missing; the rows looked for are those that will expire before the next search.
9. Own-row step (wide, diagonal): the corrected residual also enters g, not only the table. Both formulas are now given.
10. Diagonal: P at the start is (S + lambda)^(-1/2) (lambda was missing); u counts the rows of the thinned pass.
11. Curvature threshold, dense shape: also a floor, 0.3 times the smaller of n lambda and a tenth of the mean curvature.
12. Wide shape: conjugate gradients only after the first pass (the first-pass step is exact, by eigendecomposition).
13. NIM as a special case also needs eta = 1 and curvature paid at every update.
14. Charge of a curvature: one row of a matrix pass PER PAIR of classes (main text).

## Statements weakened
- Validity radius: the bound is not guaranteed with two classes either (the move is a path length times a fitted ratio).
- "Every curvature written once the table is filled is exact": true of the second payment rule only (wide draws once after the first pass).

## Constants added
Start of the table (R=0, l=-log K, C=0), theta (start 1, factor 0.8, weights |x|^2), ratio (start 1, factor 0.95), sampling law of the
second moment, draw probability raised to keep weights nonnegative, preconditioner (0.02), recomputation of G every 10 passes, memory, free row lengths and feature mean squares.

## Docstring of the engine (not edited)
- "eta = kappa min(1/2, c b/n), at most 1/2" is right; the absolute cap 1 on the length of an update and `start` = 3 (3/t) are not stated.
- The comment of `second_moment` says "at updates 1, 2, 4, ...": the code refreshes at 1, 2, 3, 5, 9, ...
- "p = 1 - 1/2/(1 + rows seen/(ramp D))": rows read, t b. "The path of a pass is at most 5" (wide): false in the first pass.
- Long rows "drawn by curvature x squared norm": see 6. Wide shape: the term 1e-7 tr(A)/d in the preconditioner is not stated.
- `note_memory` counts 6n; the order, the cumulative law and three boolean arrays are not counted (at most about 3n more).

## Not checked
- Every measured figure (passes, seconds, failures) and the statements on beta1, beta2; no run was made.
- "400 updates, two problems, two seeds": v3_audit_ct_adam.md lists four problems (phishing, px_shuttle2k, px_connect2k, rcv1).
- Novelty claims and the citations of Section "Closest published methods" (only the algebra of the NIM case was checked).
- `_ct_adam11.py` differs in the wide shape (first pass ends after n gradients, own-row step from the start, long share 1/2): the text describes 10.
