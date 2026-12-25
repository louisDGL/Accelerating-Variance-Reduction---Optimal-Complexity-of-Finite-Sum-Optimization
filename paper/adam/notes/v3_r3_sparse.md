# Third design round, agent "sparse": the shape for sparse data on rows of unequal lengths

Provisional state, saved while the runs go on (25 December 2026). Every figure is a development result.

- ct_adam10 fails on raw word counts and on 0/1 word presence (20 newsgroups, 10,000 words, two classes): it diverges or stays above a gap of 0.1 in 40 passes. Tuned Adam reaches 1e-3.
- Cause 1: one Newton step for the implicit entry sends a long row, on the wrong side, far beyond the solution. Cause 2: a long row must be read several times
  per round, and also when its curvature is zero because it is badly fitted. Cause 3: the size of a row is x'Px, not |x|^2.
- Repaired in `_ct_sparse11.py` to `_ct_sparse17.py` (private copy r3_sparse). ng presence, lam = 1/n: 1e-3 in 4.5 passes, 1e-6 in 8 to 15 (4 seeds); Adam 21.5 and not reached in 60.
