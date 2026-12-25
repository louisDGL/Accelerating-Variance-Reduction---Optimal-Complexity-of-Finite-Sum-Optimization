# State of the Adam study

Written on 25 December 2026. This page is short on purpose: the day-by-day record of how the study was conducted is Appendix F of the report, and the rules that every measurement follows are in `BENCH_PROTOCOL.md` (ten amendments, each written before the runs that it concerns).

- **Question.** How far do the results of the three papers of the project carry over to Adam, and which method comes out of the answer?
- **Round one (21 to 23 December).** Five findings on Adam (report, Section 2 and Appendices H and I). The first frozen candidate (`wcs_polar_strat`, Amendment 2 of `BENCH_PROTOCOL.md`) did not hold its registered claim: several datasets with a ratio above 1.25 in passes, failures on three datasets, not applicable to sparse data (Amendment 4, A4.1; report, Appendix F).
- **Round two (since 23 December).** The design was opened again on opened data only. Two methods are registered for the final test: a method that keeps one model of the loss of every row (`adam/recognized/grit.py`, rules in `adam/recognized/grit_rules.md`) and a matrix method (`adam/recognized/ct_adam12c.py`).
- **Theory.** `paper/adam/report/theory/*.tex`, each file read by a second reader, each statement with its status; the checks by computation are `adam/dev2/theory/check_*.py`.
- **Final test.** Not run yet. The design page and Amendment 10 are committed before the freeze, the freeze before any download of the test data.
- **Open point for the owner of the study.** Four commits of 22 December carry names of workstations in one result file. The files have been clean since then; the history has not been rewritten.
