# Speaking script: From SAGA to Muon (7 minutes)

Target: about 800 words at a calm 115–120 words per minute, leaving 3 minutes for questions.
Times are cumulative. If you are running long, cut the sentences marked *(optional)*; do not speed up.

---

## Slide 1: From SAGA to Muon (0:00–0:20)

Muon is a new optimizer for matrix-shaped parameters, and it is popular because it trains fast. Our question is
simple: can variance reduction, the classical idea behind SAGA, remove the optimization bias that Muon has? Let me
start with SAGA.

## Slide 2: SAGA eliminates the gradient noise that stalls SGD (0:20–1:05)

We minimize an average of n losses, one per data point. SGD steps along the gradient of one random sample. Even at
the minimizer those individual gradients are not zero, so the noise never goes away: with a constant learning rate,
the grey curve, SGD stalls at a floor.

SAGA keeps a table with the last gradient of every sample. It takes the current gradient, subtracts the stored one,
and adds back the table average. Still unbiased, but the noise cancels as we converge. Same learning rate, blue
curve: straight down.

## Slide 3: Muon changes the geometry of gradient descent (1:05–1:50)

Now Muon. Write the gradient matrix with its singular value decomposition, U Sigma V transpose. Muon replaces it with
the polar factor, U V transpose. In the example, the singular values four and one both become one. So the directions
are kept, and the magnitudes are discarded: every direction gets the same step. In practice Muon computes this with a
few Newton–Schulz iterations, which only need matrix multiplications. Without momentum, the update is simply: W minus
the learning rate times the polar factor of the stochastic gradient.

## Slide 4: An unbiased gradient can still produce a biased Muon step (1:50–2:55)

The stochastic gradient is unbiased. But the polar map is nonlinear, so the expectation of the polar factor is not
the polar factor of the expectation. At the minimizer the true gradient is zero, yet the average Muon step need not be.

Take one parameter, where the polar factor is just the sign; this is an illustration, not an experiment. The gradient
is minus one with probability three quarters, plus three otherwise. Its mean is zero. But its sign averages to minus
one half, so on average every step pushes the parameter the same way: away from the optimum. The noise has mean zero;
its direction does not.

## Slide 5: We can predict how large Muon's bias is (2:55–3:50)

Our first contribution makes this precise. We prove that with decaying steps, Muon converges to a point where the
gradient is minus a median of the noise, not its mean.

And we compute how far that is: to leading order, the gradient there is g-star over the effective batch size. g-star
comes from the skewness of the noise; symmetric noise gives no bias. Momentum enters only through the effective batch
size. *(optional) It helps the bias less than it helps the variance.*

On real data the measurements follow the prediction with no fitted constant, within fifteen percent at large batches.
So bigger batches shrink the bias like one over b, but never remove it.

## Slide 6: Our solution: give Muon a SAGA estimator (3:50–4:45)

Our fix: keep Muon's transformation and its schedule, but feed it SAGA's estimator instead of the minibatch
gradient. Stochastic gradients, SAGA correction, Muon's polar map, update, with a geometric cooldown of the learning
rate.

Why does this remove the bias? At the minimizer, once the table is refreshed, the SAGA estimate is exactly zero for
every batch. No noise is left for the nonlinear map to bias, so the minimizer is a fixed point. Converging to it is a
separate question: we prove linear convergence for the exact polar factor without momentum, when table entries are not
too old and the cooldown is slow enough.

## Slide 7: The SAGA table removes the error floor (4:45–5:55)

This is our main experimental result: least squares, distance to the optimum against passes over the data, each
method at its own tuned cooldown.

In grey, Muon without a table, and MARS-M, which reduces variance with momentum. Both freeze: eight to fifteen percent
of the initial squared distance remains after three hundred passes.

In orange, Muon with a SAGA table. With Newton–Schulz it reaches about ten to the minus eighteen; that floor comes from
a normalization constant inside Newton–Schulz, and lowering it also reaches rounding precision. With the exact polar
factor: ten to the minus twenty-nine, rounding error.

So in these experiments the table removes the persistent stochastic error. *(optional) A comparison at exactly the
same schedule is in the backup.*

## Slide 8: Spectral geometry can also accelerate SAGA (5:55–6:40)

Second, speed. Here every bar compares data passes with the best Euclidean SAGA, which is set to one. With minibatches
of sixteen or thirty-two, our spectral variants need between 0.41 and 0.89 of the passes: eleven to fifty-nine percent
fewer.

Three caveats. These are tuned least-squares and softmax problems, and at batch size one a simple normalized step does
just as well. We count data passes, not wall-clock time, so the cost of computing the polar factor is not included.
And our tuning grid cannot resolve differences below about ten percent.

## Slide 9: What have we learned? (6:40–7:00)

To sum up: Muon's nonlinear map creates a predictable bias. Variance reduction restores the right fixed point, with
proved convergence under stated conditions. Together they improved accuracy and data efficiency, so far on convex
problems. Thank you; questions?

---

## Timing check

Spoken words: 772, plus 21 in the two *(optional)* sentences (793 in all). At 115 words per minute that is 6:43
(6:54 with the optional sentences); add about 2 s per slide change (16 s) and the talk lands at 7:00–7:10. At 130 wpm,
a common pace for a rehearsed talk, it is 6:05, which leaves room for pauses on slides 4 and 7.

Words per slide against the time budget (at 115 wpm):

| Slide | Budget | Words | Spoken time |
|---|---|---|---|
| 1 Title | 0:20 | 40 | 0:21 |
| 2 SAGA | 0:45 | 91 | 0:47 |
| 3 Muon | 0:45 | 87 | 0:45 |
| 4 Bias | 1:05 | 108 | 0:56 (pause on the example) |
| 5 Bias law | 0:55 | 103 (+10) | 0:54–0:59 |
| 6 Our method | 0:55 | 105 | 0:55 |
| 7 Main result | 1:10 | 109 (+11) | 0:57–1:03 (point at each curve) |
| 8 Acceleration | 0:45 | 91 | 0:47 |
| 9 Conclusion | 0:20 | 38 | 0:20 |

The first draft of this script had 939 words (8:10 at 115 wpm); content was cut, not pace raised. If a rehearsal still
runs long, cut in this order:
1. both *(optional)* sentences;
2. slide 3: the Newton–Schulz sentence (it is on the slide);
3. slide 8: say only the first caveat (data passes, not wall-clock time).
