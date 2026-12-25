# Check of sec_intro, sec_results and sec_discussion against their sources (25 December 2026, about 01:05)

Reading only; the medians and geometric means of the ablation were recomputed from the nine JSON files. All figures are development results.

## Figures
- Every ablation figure quoted in the text agrees with the recomputation: 1.39 (max 1.83), 1.58, 2.66, 1.83, 1.34, 1.47, 1.45, 0.96 and 1.04; failures 10, 10, 10 and 2 of 10 without rereading.
- The macros used in the text are defined in `numbers.tex`, and the counts match the last lines of `tab_dev` and `tab_dev_ill`.

## Errors corrected
1. Averages over time: "less than 10 % in either direction" held at 1e-6 only (at most 8 %). At 1e-9 w8a costs 10 % more. "Nothing" became "almost nothing", on nine dense datasets.
2. "Four seeds of eight failed on w8a at the small ridge" without the extra ridge: no source found in the notes. Replaced by the figure of `v3_audit_ct_adam.md` (worst seed 7.3 to 9.5).
3. "Harder for every method" at the small ridge: false (the best figure falls on mushrooms, codrna and ijcnn1).
4. Convergence proof: the dense shape (D <= 1024), bounded stored curvatures and a table close to its limit were missing. The counterexample is proved without momentum only.
5. Rereading rule "proved for two classes": the bound holds for any K, but the move of a row is estimated even for K = 2.
6. Discussion: "replacing the squared gradient by the curvature is what made the difference" is not tested by the ablation (no arm uses the squared gradient). Rewritten; "Without the curvature in the table, the method stops converging fast" became "slower, one dataset lost at 1e-9".
7. Square root and averages "play no role": true on dense data only; the sparse shape keeps the square root at every update.
8. Cost: matrix passes are not added for the first list of methods; a curvature matrix is charged per pair of classes; the D x D matrix is factored, not solved, twenty times per pass.
9. Smaller scopes: "versions" -> "submitted candidates"; NIM: four forms and a fifth with the inexact solver; "someone" -> "an agent"; wide dense failures occur near D/n = 0.2, not at "comparable" sizes; steps 75 to 280 times shorter: five problems, most favourable case (note T9).

## To reread after regeneration
- `sec_intro`: title "Fewer passes than the published methods tried" (true at 13 of 13; the small ridge gives 10 of 12).
- `sec_results`: "Tuning matters little for this ridge"; "The advantage is smaller there" (1e-3); 6.1 and 7.1 for connect-4 in `sec_discussion`.
- All ablation figures are typed by hand, not macros. The ablation ran on engine version 11, `tab_dev` holds version 1: the reference costs differ (sensorless 8.19 against 9.19, mushrooms 3.75 against 3.15). They must come from the same version in the end.
- Fresh branch (`\RanFreshMain` > 0): "frozen before the download", "run once" and "five of eight" describe the protocol (Amendment 8, A8.2); check that they happened. A count below five needs another sentence.
- At the small ridge realsim reaches 1e-6 on 7 seeds of 10 and is not counted as better; rcv1 fails at 1e-9. The text does not say it.

## Not checked
- The published papers themselves (only our prior-art notes); the proofs line by line (only their statements); `sec:res-time`, still to be written.
- The reason given for the smaller advantage at 1e-3 is a guess and is now worded as one.
