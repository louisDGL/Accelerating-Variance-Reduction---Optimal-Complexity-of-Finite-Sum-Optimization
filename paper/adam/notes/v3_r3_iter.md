# Third round, agent "iter": why the shape for D > 1024 fails, and the smallest set of repairs

Status of every figure: numerical, development data. "(2 seeds)" = seeds 0 and 1. Passes are gradient passes to a relative gap of 1e-6 unless "counted" is written (gradient + matrix passes).
Work in progress; the last section says what is not finished.

## How the cause was found

An instrument (`_ct_iterx.py`, not a method) replaces one ingredient of the failing runs by an exact one, computed outside the counted primitives, and leaves the rest unchanged:
exact solve (Cholesky of the D x D matrix), exact curvature of every stored row, full gradient at W, true Hessian at W, no own-row step, no limit on the path.

| variant (2 seeds, lam = 1e-2/n) | sx_w_few | st_mc_wide | sx_w_onehot |
|---|---|---|---|
| ct_adam10 as is, or in double precision | miss, gap 3e-2 to 1e-1 | miss, 3e-2 | miss, gap climbs to 1.4 |
| + exact solve | miss, same gap | miss | miss, but 1e-5 at 25 passes |
| + exact curvature | miss | miss | miss |
| + no own-row step | 21, 30 | miss, 2e-4 to 6e-4 at the limit on seconds | miss |
| exact solve and curvature, no limit on the path | miss | miss | miss, gap 3 |
| exact solve and curvature, EXACT GRADIENT | 7, 7 | gap 3e-6 to 7e-6 at the limit on seconds | 5, 5 |

So the estimate g_t is what is wrong in all three cells. On sx_w_onehot the approximate solve is a second, separate cause.

## The five changes (engine `_ct_iter2.py`, 6 seeds, against `ct_adam10` on the same seeds)

1. Weight of the new rows in g_t. The unbiased weight u / (n nb) multiplies a row that is alone in its direction (d > n, rare category) by u / nb, 4 to 47 times its share. New weight
   (1 + s (u - nb) / nb) / n with s = max(0, 1 - sum |e_i x_i|^2 / |sum e_i x_i|^2) in the metric of the step, averaged over about ten updates. s = 1 is the old weight, s = 0 is that of SAG. No data read.
2. Solve: preconditioner made of the K diagonal blocks of the curvature, conjugate gradients to a tolerance of 0.1, double precision. The old Kronecker preconditioner with 3 steps lets the
   gap climb on sx_w_onehot; with the new one a tolerance of 0.1 took about 1 step per update there and on sx_w_logn, 4 on st_mc_k46, 7 to 13 on st_mc_k20.
3. Damping in the metric of the path when the limit on the path shortens the steps. On sx_w_onehot, after pass 1, a direction almost without curvature made the Newton step 1e5 times too long: the
   learning rate fell to 1e-5 and two passes were lost although g_t was then right within 4 to 7 %.
4. First pass: ridge at least (mean square of a feature) / (rows seen); threshold of the ignored changes 0.1 instead of 1. Both are already so for D <= 1024. The own-row step is removed.
5. D <= 1024: the share of the curvature that is paid is at least 2 x learning rate. Cause of the divergence of sx_off1e4: the first pass draws one weight in four and multiplies it by 4; the second pays
   "the largest changes in full", that is it lowers the inflated weights and leaves the zeros, so H falls towards a quarter of its value and the step is up to 4 times too long. This changes nothing for n > 5,120 at b = 128.

Seeds at 1e-6: 155 runs of 156 on the 26 cells of group W (25 cells complete, sx_w_onehot at 1e-2/n 5 of 6, last gap 1.8e-6 at 60 passes); ct_adam10: 13 cells complete of 26.
