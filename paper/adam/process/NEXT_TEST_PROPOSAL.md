> Proposal written by an agent on 29 December 2026 (night session) for the user to decide. Nothing in it has been run; no fresh data were opened.

# Proposal, for the user to decide: a final test of ramp_v2 against Ramp as tested, and tuned Adam

**Status.** This page proposes a test. Nothing on it is a result. The figures quoted to motivate it are development figures on opened tasks (41 dev tasks, ten seeds), labelled *dev*. They were chosen among about 30 variants tried during the night of 28 December, so part of their size is luck.

**The method, frozen as one file.** `harness/ideas/ramp_v2.py`. It keeps Ramp's own switch and runs RampNewton verbatim where the switch picks it. On the RampSAGA part it adds two steps, taken at the end of each pass from the third on. With D_T the displacement of the pass and the inner product taken in diag(M)^-1:
- if <D_T, D_{T-1}> > 0, the weights move on: W += 0.5 D_T;
- if <D_T, D_{T-1}> < 0, the pass count that sets the step's growth is halved, but never below half the number of passes done.

On RampNewton tasks it equals Ramp by construction. *Dev* reads against Ramp to 1e-6: 0.959 at ridge 1/n (26 won, 3 lost, 12 tied) and 0.958 at 1e-2/n (24 won, 4 lost, 13 tied). On the RampSAGA tasks alone, about 0.92.

## 1. Hypotheses, to be written down and committed before any download

Before the freeze, a compiled port of ramp_v2 in the test's program (`adam/recognized/grit.py` and its C files) must give the same reads as the numpy file on the 41 dev tasks.

- **H1 (primary, decides the claim).** At the ridge 1/n, on the fresh tasks where Ramp's switch picks RampSAGA, ramp_v2 needs fewer reads than Ramp to reach the gap 1e-6.
  - Test: a one-sided sign test over tasks (ties dropped), level 0.05. With 17 untied tasks this means at least 13 wins; with 20 tasks, at least 15.
  - Also report the median ratio, the one-run figure and the worst task.
  - RampNewton tasks are listed as ties and left out of the count.
- **H2.** The same at the ridge 1e-2/n.
- **H3.** Seconds to 1e-6, compiled, on a machine kept free of other work, at both ridges: the geometric mean over tasks of the per-task median ratio ramp_v2 / Ramp is below 1, with a sign test.
- Multiplicity: a fixed sequence. H1 is tested first, at 0.05. Only if H1 holds are H2 and H3 tested, with Holm's correction at 0.05 between the two.
- **Against tuned Adam** (reads and seconds, 1e-3 and 1e-6): descriptive only, reported in the tables of the earlier test. *Dev* gives no reason to expect a change at 1e-3 in seconds (0.70 against 0.71 for Ramp).
- **What refutes.** Any of these refutes:
  - H1 not significant, or a median ratio at or above 1;
  - more than one task where ramp_v2 fails to reach 1e-6 in six seeds of ten while Ramp reaches it;
  - in seconds, a geometric mean at or above 1.

  A refutation is published as it is.

## 2. Opponents

- **Ramp** with the frozen code of the earlier test (same seeds and grid). It is run anew on the fresh tasks.
- **Adam**, tuned per task and per gap (step, batch, momenta) as in the earlier test.
- Optional, since they do not enter H1 to H3: L-BFGS, Newton, SAGA and the published methods of `adam/bench/methods/`, tuned as before.

## 3. Fresh data

`harness/closed.json` lists 40 tasks of the OpenML AutoML benchmark (study 271) that are not in OpenML-CC18 (names and sizes only; the data were not opened here):
- **3 are already opened** (covertype, shuttle, satimage): excluded.
- **7 are too large for numpy** (albert, guillermo, riccardo, robert, porto-seguro, KDDCup99, KDDCup09-Upselling): excluded.
- **16 are plain "closed"** (e.g. yeast, wine-quality-white, Diabetes130US, Australian, APSFailure, MiniBooNE, Higgs, kick, airlines, okcupid-stem): usable.
- **14 are anonymous challenge data** (christine, jasmine, madeline, philippine, sylvine, ada, arcene, gina, dilbert, fabert, volkert, dionis, jannis, helena): their source must be checked first, since it may be a set the study already opened.

`adam/recognized/cc18.py` must be extended to code them.

Which form runs depends on the sizes after coding: the routing rule and a size cap must be written before the download. Several two-class tasks with few columns will likely go to RampNewton and tie. The tasks that bear H1 are mostly those with more classes or more than 100 columns.

Not fresh, and not for this claim:
- the 20 tasks of the guard: asked once already, and Ramp's results on them are printed in the report;
- the 64 tasks of the earlier test.

Still closed and available: the sentence tasks of SentEval (prepared, never run).

## 4. If the guard is used again

It would be question 2, at the level 0.05 × 2^(1−4) ≈ 0.0063. The question is written and committed first: "ramp_v2 reads less than Ramp to 1e-6 at the ridge 1/n".

This is close to question 1, which got a yes for ramp_mr, the version without the floor and with the slope test. So a yes would add little, and its answer gives no figure.

If it is asked, the rule must say beforehand that a "no" stops the final test.

## 5. Risks found tonight (dev, made-up problems)

- **Restart tails.** Halving without a floor trapped the step:
  - cylinder-bands at 1e-2/n: 88 passes against 65.5;
  - a made-up problem with long rows at conditioning 1e5: 1 run of 10 reaches 1e-3;
  - conditioning 1e8: 5 runs of 10 reach 1e-2.

  The floor removes the first two, but reaches 1e-2 in only 7 runs of 10 at conditioning 1e8.
- **The extrapolation fails on its own on some long-row made-up problems**, even with the floor:
  - conditioning 1e3: 52 passes against 31.5;
  - conditioning 1e5, data seed 5: 6 runs of 10 arrive, against 9 of 10 for Ramp.

  Fresh tasks with very uneven row lengths (sparse or text-like, e.g. amazon-commerce-reviews, dilbert) could show this. Proposal: report max/median of |x|² per task as a declared covariate.
- **kc2 at 1e-2/n.** The floor gives up ramp_mr's rescue: 2 runs of 10 reach 1e-6, against 10 for ramp_mr and 0 for Ramp. In the harness neither ramp_v2 nor Ramp arrives there.
- **The descent test was idle and is dropped.** The slope read from the table is 1 to 3 orders of magnitude off and has the wrong sign in more than 4 of 5 accepted jumps. Dropping it changes no *dev* figure (41 of 41 tied). The only filter left is the sign of <D_T, D_{T-1}>, which is close to a coin flip below 1e-3 on long-row problems. Convergence is derived only in a linear model of a pass (m < 1); there is no proof for the method as run.
- **The effect is small.** It is about 4 % overall at 1e-6, because RampNewton tasks tie. ramp_v2 still reads more than the best published method of each task (*dev* 1.47 and 1.35 at 1e-6): that is no claim to make.

## 6. Rough cost (a guess, from the plan of the earlier test)

The earlier test's plan expected, on 64 tasks:
- 368 core-hours for the reads of the row methods and of Adam;
- 636 core-hours for the timings, of which 16 machine-hours on machines alone;
- 992 core-hours for the published methods.

For about 25 to 30 fresh tasks, several of them large (Higgs 1M rows, sf-police 2.2M, dionis with 355 classes):
- **H1 and H2 alone** (Ramp and ramp_v2, 10 seeds, two ridges, plus reference values): about 50 to 150 core-hours. A reference value can fail: three of them failed after 3,000 s each in the earlier test.
- **Tuned Adam:** the main cost, about 200 to 600 core-hours. One tuning took about 340 core-hours on news20.
- **Timings for H3:** about 10 to 20 machine-hours alone.

In all, about 300 to 1,000 core-hours, i.e. about 1.3 to 4 hours of wall time on ten machines of 28 cores, without the published methods. Allowed nights only.

Work before any run: the compiled port and its bit check, the extension of cc18.py, the source check of the anonymous tasks, and the frozen page with the list, the rule and the size cap.
