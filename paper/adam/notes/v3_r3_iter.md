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
