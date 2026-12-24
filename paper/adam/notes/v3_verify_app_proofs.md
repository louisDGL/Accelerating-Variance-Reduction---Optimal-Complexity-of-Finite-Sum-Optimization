# Independent reading of `report/app_proofs.tex` (11 statements), 25 December 2026

Every proof was derived again line by line before it was compared with notes T8 and T9. Code read, in
`adam/dev2/integration/prototypes`: `_ct_adam6.py` (random draw at all times) and what changes in `_ct_adam7.py`, `_ct_adam8.py`, `_ct_adam9.py`. Checks: `adam/checks/v3_app_proofs.py` (ten seconds).

## Verdict per statement
| Statement | Proof | Text around it |
|---|---|---|
| `thm:alg-floor` | right | "pushed back to a distance of order eta" was two-sided; now "at least a constant times eta" |
| `thm:alg-global` | right, all constants | source of the argument (delayed gradients) added, from T8 |
| `prop:alg-row` | right, bounds attained numerically | - |
| `prop:alg-whole` | right | - |
| `cor:alg-radius` | right for every K, with the largest move over the pairs | now stated for every theta in [0, 1] (convexity) |
| `thm:alg-half` | right, Steps 1 to 6 | an upper bound only: title, "Meaning" and "Limits" said more |
| `thm:alg-local` | right; 3.34 and 1.35 are 3.332 and 1.349 rounded up | - |
| `prop:alg-avg` | right | one inequality made explicit |
| `thm:alg-tol` | right, including the order of the quantifiers | - |
| `cor:alg-method` | right under its hypotheses | item (3) contained a false bound, corrected (below) |
| `prop:alg-nec` | right | - |

## The error found
Item (3) after `cor:alg-method` said that a curvature written after the first pass is exact, "hence at most I/2". The method pays **pair of classes by
pair of classes**: the weights of one row can date from different visits, and U_i is then not the curvature at any point. Each weight is at most 1/4,
so the right bound is U_i <= (K/4) I. Example with K = 3: largest eigenvalue 0.747 > 1/2. For K = 2 the two bounds agree. The corollary itself only
needs some constant, so it stands.

## The rules for paying curvature
- The corollary assumes 0 <= U_i <= u I at every update and is true for both rules; it now says so, and u and P are fixed before kappa.
- Exact payments after the first pass: u is the larger of K/4 and what the first pass leaves.
- Random draw at any later time: u has to be assumed at every update; the corollary holds for the runs in which it does.
- Engine 7 (exact after the first pass, once something was paid): first case. Engine 8 (draw again when more than 4 budgets wait): second case, but for
  K = 2 the draw never comes back, since the share is at least 1/4. Engine 9 (exact, V fed with H times a factor in [1, 3]): first case; the factor
  changes only the bound on V, and the proof now says so.
- For one refresh by random draw, the largest weight times squared length grows at most by the factor 1 + 2K(K-1) (derived here from the function
  `thinned`, share at least 1/4; 3000 random cases agree). So the first pass leaves a finite but uselessly large bound; the text says "no useful bound".
- The draw keeps the weights nonnegative (the code raises the probability of a decrease where needed): checked.

## Method against hypotheses
- (H1) holds in the code: a row read out of turn is skipped later; an update advances by at least one row, so P = n always serves (added to the proof).
- (H3) holds whatever the times at which V is refreshed; the ridge is lambda from the first update of the second pass on.
- Travel bound: assumed inactive. Added: it is inactive near the minimizer if the ratios q_i stay bounded (longest step >= b log 2 / (n max q_i)).
- First pass: not covered, and said so.
- Radius: the formula is the one of the code for eta = 1/2, log(1 + 1/sqrt(min(1, 2k))). For K = 2 the corollary is true for the real move; the method
  only estimates that move. For K > 2 the estimate is an average over the pairs, the corollary needs the largest: the text says it.

## For the owner of the other files (not changed)
- `app_algo.tex`, "Which curvature is paid": the convergence result does not need exact payments, it needs bounded weights. Also, by the rule as written,
  the first payment after the first pass can still be a random draw if nothing was paid before.
- `sec_algo.tex`, "When is an entry out of date?": the radius is written without min(1, .). It is then smaller than the one of the method when
  2k > 1 (possible for K > 2 only). The sentence is true but is not the formula of the method.

## Not checked
- The published sources (Paiva, Bock and Weiss, Fong and Yang, Gurbuzbalaban et al.): taken from T8. Fong and Yang and the last one were added here.
- The measured numbers tagged "n", except the zeros of phi_N (recomputed, increasing up to N = 3000) and the limits of kappa (recomputed: 74.6, 100.3, 134.6, 160.7).
- The claims "note T8 / T9 proves ..." (null set, averaged V, softmax version of `prop:alg-nec`): the statements exist there; their proofs were not derived again.
- Engines 7 to 9 were read, not run.
