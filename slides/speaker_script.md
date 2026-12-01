# Speaking script: From SAGA to Muon (7 minutes 45 seconds)

Target: about 7:45 of talk at 115–120 words per minute.
Times are cumulative. If you are running long, cut the sentences marked *(optional)*; do not speed up.

---

## Slide 1: From SAGA to Muon (0:00–0:20)

Muon is a new optimizer for matrix-shaped parameters, and it is popular because it trains fast. Our question is
simple: can variance reduction, the classical idea behind SAGA, remove the optimization bias that Muon has?

## Slide 2: Three steps from SAGA to Muon (0:20–0:35)

We go in three steps: SAGA and its guarantee; why Muon's steps can be biased; and our fix, a SAGA table inside Muon.
Let me start with SAGA.

## Slide 3: SAGA eliminates the gradient noise that stalls SGD (0:35–1:20)

We minimize an average of n losses, one per data point. SGD steps along the gradient of one random sample. Even at
the minimizer those individual gradients are not zero, so the noise never goes away: with a constant learning rate,
the grey curve, SGD stalls at a floor.

SAGA keeps a table with the last gradient of every sample. It takes the current gradient, subtracts the stored one,
and adds back the table average. Still unbiased, but the noise cancels as we converge. Same learning rate, blue
curve: straight down.

## Slide 4: SAGA beats Bach’s bound, which uses global curvature (1:20–1:50)

We run SAGA on synthetic logistic data, where alpha sets the anisotropy (the data are in the backup). Bach’s guarantee
is slow when the condition number is large. The left panel shows SAGA and the bound at the same step. The middle panel
measures their gap across condition numbers. The right panel traces most of that gap at large kappa to the two
inequalities that use global curvature constants.

## Slide 5: Muon replaces the gradient by its polar factor (1:50–2:35)

Now Muon. Write the gradient matrix with its singular value decomposition, U Sigma V transpose. Muon replaces it with
the polar factor, U V transpose. In the example, the singular values four and one both become one. So the directions
are kept, and the magnitudes are discarded: every direction gets the same step. In practice Muon computes this with a
few Newton–Schulz iterations, which only need matrix multiplications. Without momentum, the update is simply: W minus
the learning rate times the polar factor of the stochastic gradient.

## Slide 6: An unbiased gradient can still produce a biased Muon step (2:35–3:40)

The stochastic gradient is unbiased. But the polar map is nonlinear, so the expectation of the polar factor is not
the polar factor of the expectation. At the minimizer the true gradient is zero, yet the average Muon step need not be.

Take one parameter, where the polar factor is just the sign; this is an illustration, not an experiment. The gradient
is minus one with probability three quarters, plus three otherwise. Its mean is zero. But its sign averages to minus
one half, so on average every step pushes the parameter the same way: away from the optimum. The noise has mean zero;
its direction does not.

## Slide 7: We can predict how large Muon's bias is (3:40–4:35)

Our first contribution makes this precise. We prove that with decaying steps, Muon converges to a point where the
gradient is minus a median of the noise, not its mean.

And we compute how far that is: to leading order, the gradient there is g-star over the effective batch size. g-star
comes from the skewness of the noise; symmetric noise gives no bias. Momentum enters only through the effective batch
size. *(optional) It helps the bias less than it helps the variance.*

On real data the measurements follow the prediction with no fitted constant, within fifteen percent at large batches.
So bigger batches shrink the bias like one over b, but never remove it.

## Slide 8: Our solution: give Muon a SAGA estimator (4:35–5:30)

Our fix: keep Muon's transformation and its schedule, but feed it SAGA's estimator instead of the minibatch
gradient. Stochastic gradients, SAGA correction, Muon's polar map, update, with a geometric cooldown of the learning
rate.

Why does this remove the bias? At the minimizer, once the table is refreshed, the SAGA estimate is exactly zero for
every batch. No noise is left for the nonlinear map to bias, so the minimizer is a fixed point. Converging to it is a
separate question: we prove linear convergence for the exact polar factor without momentum, when table entries are not
too old and the cooldown is slow enough.

## Slide 9: The SAGA table removes the error floor (5:30–6:40)

This is our main experimental result: least squares, distance to the optimum against passes over the data. The
cooldowns are not the same: the runs without a table use the one that was tuned for the table version.

In grey, Muon without a table, and MARS-M, which reduces variance with momentum. Both freeze: eight to fifteen percent
of the initial squared distance remains after three hundred passes.

In orange, Muon with a SAGA table. With Newton–Schulz it reaches about ten to the minus eighteen; that floor comes from
a normalization constant inside Newton–Schulz, and lowering it also reaches rounding precision. With the exact polar
factor: ten to the minus twenty-nine, rounding error.

So in these experiments the table removes the persistent stochastic error. *(optional) A comparison at exactly the
same schedule is in the backup.*

## Slide 10: With minibatches, the fix also saves data passes (6:40–7:25)

Second, speed. Here every bar compares data passes with Euclidean SAGA, plain or damped, whichever is faster: that
reference is set to one. With minibatches
of sixteen or thirty-two, our spectral variants need between 0.41 and 0.89 of the passes: eleven to fifty-nine percent
fewer.

Caveats. These are tuned least-squares and softmax problems, and at batch size one a simple normalized step does just
as well. We count data passes, not wall-clock time, so the cost of computing the polar factor is not included.
*(optional) And our tuning grid cannot resolve differences below about ten percent.*

## Slide 11: What have we learned? (7:25–7:45)

To sum up: Muon's nonlinear map creates a predictable bias. Variance reduction restores the right fixed point, with
proved convergence under stated conditions. Together they improved accuracy and data efficiency, so far on convex
problems. Thank you; questions?

---

## Timing check

The SAGA results slide (4) adds about 30 seconds to the main talk; the data slide is in the backup (C0).

Words per slide against the time budget (at 115 wpm):

| Slide | Budget | Words | Spoken time |
|---|---|---|---|
| 1 Title | 0:20 | 35 | 0:18 |
| 2 Outline | 0:15 | 28 | 0:15 |
| 3 SAGA | 0:45 | 91 | 0:47 |
| 4 SAGA rate | 0:30 | 69 | 0:36 |
| 5 Muon | 0:45 | 87 | 0:45 |
| 6 Bias | 1:05 | 108 | 0:56 (pause on the example) |
| 7 Bias law | 0:55 | 103 (+10) | 0:54–0:59 |
| 8 Our method | 0:55 | 105 | 0:55 |
| 9 Main result | 1:10 | 109 (+11) | 0:57–1:03 (point at each curve) |
| 10 Speed | 0:45 | 79 (+11) | 0:41–0:47 |
| 11 Conclusion | 0:20 | 38 | 0:20 |

Without the optional sentences: about 7:25 in total.

If a rehearsal runs long, cut in this order:
1. the *(optional)* sentences;
2. slide 5: the Newton–Schulz sentence (it is on the slide);
3. slide 10: say only the first caveat (data passes, not wall-clock time).
