# Dense data with (K-1) d above 1024: the linear system solved to a tolerance (third design round, "exact")

Draft, written as the work goes. All figures are development results (status: numerical); common measure `r3.py`, seeds 0 to 5, b = 128, medians.

- Engine: `_ct_exact7.py` (one class for the table, one for the method), it replaces `WideTable` of `_ct_adam10.py`.
- Principle: the wide shape follows exactly the rules of the matrix shape, with p = 1 from the first update; V stays as one d x d matrix per pair of classes and the system is solved by
  conjugate gradients, warm started, down to a relative residual of 0.01, with a block Jacobi preconditioner over the classes.
