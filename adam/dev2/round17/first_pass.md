# A first pass that linearizes at the running average (tried, confirmed in reads, not adopted)

25 December 2026, 19:30 to 20:05. Development figures on opened data. Reads of the data to the relative gaps 1e-2 / 1e-3 / 1e-6, as ratios to the final rules of RampSAGA (`adam/dev2/round15/final_rules.md`): medians over the seeds, geometric means over the problems.

## The rule

In the first pass no row has a table entry yet. RampSAGA solves the equation of the row at its iterate W and returns the average A of the iterates (weight of visit t: 3 / (t + 3)). That average is biased, because the loss of a row is not quadratic, and
because the implicit step damps large residuals. The variant removes both biases. At the visit of row x, with v = W x, a = A x and s = step x |x|^2 in the metric:

1. R = p(a - s R) - e, the implicit residual **at the average**;
2. r = R + (I + s C)^-1 C (v - a), its first-order prolongation to the iterate, with C = diag(p) - p p' at p = R + e; the prolongation is shortened so that r + e stays a probability vector;
3. W moves by -step r x' in the metric, and r is the entry of the table;
4. what the damping took, f = p(a) - e - R, limited to a quarter of |R|, is averaged with the weights of A into a matrix G (mean of f x'), and the drift, once per eight visits, moves W along G.

Points 1 and 2 are the averaged Newton step at a support point of Bach and Moulines (2013), applied to the Moreau envelopes of the rows instead of the rows: this makes every step stable. Without point 4 the fixed point is the minimizer of the mean of the envelopes; with it,
as long as the limit of a quarter is not active, the fixed point is the minimizer of F for every step. Program: `psa_r9.{c,py}` (option `first=1`); the figures below come from the version before it, `fst2` (same rule; the curvatures at the end of the pass were computed again without being charged).

## The figures

| list | reads | runs that arrive | wins over tuned Adam at 1e-2 / 1e-3 / 1e-6 |
|---|---|---|---|
| 32 subsamples, ridge 1/n, 10 seeds | .941 / .976 / .987 | 320 of 320 | 32 / 32 / 32 of 32 |
| the same, ridge .01/n | .971 / .987 / .981 | 297 of 320 (before: 299) | |
| 17 full sets, 5 seeds | .937 / .892 / .923 | 80 of 85 (before: 80) | 10 / 17 / 16 of 17 (before: 9 / 14 / 16) |
| 10 hard synthetic problems, 20 seeds | .935 / .934 / .965 | 200 of 200 | |
| cc18_3573, 6,444 unknowns, 3 sizes | .989 / .992 / .996 | 15 of 15 | |

The gain is on easy problems with many rows per unknown: codrna reaches 1e-3 in .25 read instead of .76, ijcnn1 in .78 instead of 1.25, mushrooms in .81 instead of 1.26. Without point 4 the gain disappears on the subsamples (.993 / 1.016 / .993). Without the shortening
of point 2, 4 to 10 runs of 20 are lost on the problem with one very long row. Weights s^1 instead of s^2 in the averages, or a limit of a tenth instead of a quarter: the same within 3 percent.

## Why it is not adopted

A visit costs two dot products and two updates instead of one and one, and the averages must be updated at each group of eight rows: about 1.3 times the time of the pass with 70 columns, twice with 250 or more. Most problems need two to four passes to 1e-3, so 2 to 6 percent
fewer reads do not pay for it. The problems where it wins have few columns, and there a method with one quadratic model per row is several times better still, in reads and in seconds (same evening, agent *first*).
