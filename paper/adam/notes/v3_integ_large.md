# Integrator "large": branch L (dense data, many updates per pass)

Development note, 24 December 2026, written while the work goes. Every figure is a development result. Cost = passes + matrix passes
to a relative gap of 1e-6, lambda = 1/n, batch 128, interpolated between checkpoints 1/8 pass apart (the registered grid gives up to half a pass more).
"8 seeds" = seeds 0 to 7, one run each. Code: `adam/dev2/integ_large/`.

## Ready to take (for integrator "one")

1. **Solve the own-row problem exactly** (`own_row` in `_al.py`, 8 lines, no data access). sd_lean takes one Newton step from D = 0 for
   D = softmax(l - rho D) - T. A saturated row that flips has zero curvature at the present point, so that step does not damp anything and the row kicks the
   iterate by its whole residual. The exact solution is q = T + D with rho q_k = omega(a_k - nu), omega the Wright omega function (`scipy.special.wrightomega`), nu by a
   monotone Newton iteration (at most 6 steps on extreme inputs).
2. **Measure the sensitivity of the rows** (`q2` in `_al.py`). In the visiting law and in rho, replace |x_i|^2 by
   q_i = max(|x_i|^2, q_i/2, mean|x|^2 s_i^2 / mean s^2), s_i = change of the logits of row i between its last two visits / travel meanwhile. Free. On w8a the rows that
   matter are short rows with rare features (true leverage 5 to 60 times what the length says); without this w8a fails at c = 0.12, with it 8 seeds of 8 at about 10.
3. **Cap the step**: lr = min(c b / tr(V P), 1 / max eig(V P)). No direction of V is overshot; shuttle and codrna become insensitive to c.
