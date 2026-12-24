# Integrator "one": the candidate `at_table` (night of 24 to 25 December 2026)

Working note, written as the work goes. All figures on stages A and P are **development results** (the constants are chosen on
these data). "Cost" = passes + matrix passes to a relative gap of 1e-6, b = 128, lambda = 1/n. "Fine" figures: interpolated between
checkpoints every 1/8 pass (`work/grid.py`); registered figures (checkpoints every half pass) are up to half a pass higher.

## 0. Overview (to be completed)

**Asked.** One strict Adam-type method with one tuned hyperparameter and a default that works, better than the best published
method on as many of the 13 stage A datasets as possible and on the six solvable problems of stage P.

## 1. Log

- 22:03. The engine `_ig4.py` rewritten without dead code (`_at_dev.py`, every part has a switch): same iterates to 4e-13 and same
  charges on px_connect2k, px_w8a2k, px_shuttle2k, mushrooms (`work/eq.py`; status: numerical).
- 22:17. Version 1, `at_table1`, submitted: second-order table when the data are dense, (K-1)d <= 1024 and (K = 2 or n <= 150 b);
  `sd_lean` elsewhere; one hyperparameter kappa, the multiplier of the step law (default 1): lr = kappa min(1/2, 10 b/n), beta1 = 1/2.
- beta1 = 0.9 on large problems (c = 10): faster on codrna (2.0 against 2.8), ijcnn1, seismic, but w8a fails on 3 seeds of 4 and connect4 on
  1 of 4. Hence beta1 = 1/2.
