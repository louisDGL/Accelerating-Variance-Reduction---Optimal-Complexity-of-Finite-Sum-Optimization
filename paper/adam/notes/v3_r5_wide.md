# Round 5, the shape for dense data with many unknowns: class Wide2

Scope: softmax regression with ridge, dense data, D = (K - 1) d > 1,024 unknowns (class `Wide` of the engine ct_adam12). Unless said otherwise a number is
a count of reads (gradient passes plus matrix passes), the median over the seeds of the cell, a seed that misses counting as infinite; "(k/n)" is the number
of seeds that reach the gap. All runs were made on shared machines, on development data and on the one opened task. "Tuned Adam" is the best configuration
of the grid, median of the two seeds used to choose it, in passes, 100 passes at most.

## In short

1. **The stall on the opened image task does not come from the batch rule.** It comes from the scaling of the columns to unit variance. A feature that is
   zero on nearly all the rows becomes very large on the few others; once these rows are classified with confidence the model has only the ridge as curvature
   along the column, its step there is hundreds of logit units long, and ct_adam12 shortens the whole step: more than nine updates in ten, to a sixteenth
   of its length in the median (one traced run).
2. **One added rule repairs it with the ridge 1/n** (class `Wide2`, file `adam/bench/methods/_ct_wide2.py`): through a column that a few rows hold, no row
   moves its logits by more than one unit per update, and only that column of the step is shortened. Image task, six seeds: 1e-3 in 6.6 reads and 1e-6
   in 16.5 reads, six seeds of six. Class Wide: 12.0 reads and never 1e-6 (0 of 3). Tuned Adam: 48 passes, and no 1e-6 within 100 passes.
3. **Elsewhere with the ridge 1/n the rule helps or does nothing** (section 4): fewer reads on the subsamples of the image task with 1,000 and 7,000 rows,
   on the 3,000-row image cell and on the cell with one-hot columns; the same reads on the cells where no column is held by a few rows. No seed is lost on
   the 22 cell-ridges run with six seeds.
4. **With the small ridge 1e-2/n on image-like data the rule makes the runs unstable, and this is not solved.** Class Wide goes down slowly there: on the
   full image task, three seeds, the gap is 2e-2 to 3e-2 after 10 reads and 6e-4 to 7e-3 after 40, and one seed reaches 1e-3 (28.8 reads). Wide2 is first
   much faster (2e-3 after 10 reads on the three seeds; two of them reach 1e-3, after 8.5 and 10.5 reads) and then its gap RISES again, to 0.1 to 0.2
   on each seed between 15 and 25 reads. On the subsamples of the task and on the 3,000-row image cell it rises without ever reaching 1e-3. An option that gives the
   cap up when it would cut more than a quarter of the columns removes most of the rise but loses seeds with the ridge 1/n, so it is off. Tuned Adam
   reaches 1e-3 on the small image cells in 7.5 to 43.5 passes (not run on the full task). **Use Wide2 with the ridge 1/n only**, until the cut is replaced
   by a consistent step (section 8).
5. **Also not solved.** *Seconds*: a pass costs 9 to 30 seconds in numpy on the image task, a few hundred times more than compiled Adam; no claim in
   seconds. *Memory*: single precision for the pair matrices is not safe (0 of 6 at 1e-6 on two cells) and no representation with fewer matrices was
   found. *More columns than rows*: unchanged, the rule does not act there; with the small ridge tuned Adam reaches 1e-3 sooner (5.0 and 8.4 passes against
   13.5 and 13.2 reads) and never 1e-6 within 100 passes.
6. **The batch rule is kept**: b = max(128, min(n/40, D/4)). With the cap, batch 128 needs about as many reads as the rule's batch (6.5 / 14.2, two seeds,
   against 6.6 / 16.5) and several times more seconds per pass (76 against 9 to 30, shared machines).

## 1. The trouble on the opened image task comes from the scaling of its columns, not from the batch

The task (10 classes, 63,000 rows, 716 columns, D = 6,444 unknowns) is the same data as the harness's image set, with one difference: its columns are
scaled to unit variance. A pixel that is zero on nearly all the images then becomes very large on the few others: the largest entry is 251, about n^(1/2);
94 columns have an entry above 100. Counted as the share of the sum of squares of a column held by one row, 36 rows hold more than half of a column, 190
more than a tenth, 404 more than a twentieth (computed on the opened data). The harness's scaling (pixels divided by 255) has the same shares, but there
the largest squared entry is at most n times the ridge, so the ridge holds these columns; after scaling to unit variance it is up to 63,000 times
that bound.

Numbers (opened data, shared machines, 14 gradient passes, that is about 28 reads; a seed that misses a gap counts as infinite in a median):

| scaling | batch | reads to 1e-3 | reads to 1e-6 | kind |
|---|---|---|---|---|
| pixels / 255 (harness) | rule, 1,500 | 4.2 | 6.6 | one run (seed 0), read on a trace: gaps 1.1e-3 and 2.6e-6 |
| pixels / 255 (harness) | 128 | 4.2 | 6.6 | one run (seed 0), read on a trace: gaps 1.1e-3 and 2.8e-6 |
| unit variance (opened task) | rule, 1,575 | 12.0 (12.0, 15.9, 11.5) | not reached, 0 of 3 (last gaps 9e-4, 2e-4, 1e-3) | three seeds |
| unit variance (opened task) | 128 | 8.5 (8.5, miss, 6.5) | not reached, 0 of 3 (last gaps 2e-2, 2e-2, 1e-2) | three seeds |

So the batch rule b = max(128, min(n/40, D/4)) is not the cause: on the harness's scaling the two batches need the same reads, and on the opened task
both fail to reach 1e-6. The figures "5 reads to 1e-3 and 7.5 to 1e-6 with batch 128" belong to the harness's scaling.

## 2. The cause, read on a trace

A trace (one run, seed 0, ct_adam12, an instrument that reads the data without counting) shows, after the first pass:

- every update is shortened by the path limit: the step length is 0.008 in the median, and down to 0.00007, where the rule gives 0.125;
- in each of the 253 traced updates after the third read, the column that carries most of the step has an entry above 50; in 124 of them one single
  column carries more than half of the step; the change of weight that the model proposes there is 92 in the median, that is thousands of logit units
  for the row that holds the column;
- example, update 61: one column (largest entry 247) carries 82 % of the step; the model holds there 1.02 times the ridge; the true curvature at the
  current point is 484 times larger; the model proposes to change the weight by 648; the whole step is cut to a length of 0.0003.

The mechanism: along a column that a few rows hold, the model is the loss of these rows plus the ridge. When these rows are classified with confidence,
rightly or wrongly, their curvature p_a p_c is about zero. The quadratic model along the column then has the slope of a few rows and the curvature of
the ridge alone, and its minimum is hundreds or thousands of logit units away, where the model of a row is good for about one. ct_adam12 protects itself
with one number for the whole step (at most b rows may go out of date per update): a few columns make every direction wait.

## 3. The rule added: a cap on the columns that a few rows hold

Class `Wide2` is the class `Wide` of ct_adam12 with one rule, in the function `step`:

> Through a column that a few rows hold, no row met moves its logits by more than `cap` x `radius` in one update. Where the step of the model would do
> more, that column of the step is shortened, and only that column.

- The move through column j is the step length, times the largest entry of the column over the rows met, times the largest difference between two classes
  of the step in that column.
- "A few rows hold the column" means: its largest entry, squared, is at least `far` = 50 times its mean square over the rows met, that is, the largest
  entry is 7 times the root mean square. A feature present on fewer than 2 % of the rows qualifies; a column shaped like a bell does not, whatever n.
- `radius` is the constant of ct_adam12 beyond which an entry of the table is held out of date (1.0); `cap` = 1 counts in that unit.
- After a cut the predicted gradient is computed again from the table (one product with the pair matrices, no data read).
- The largest entry and the mean square of each column are collected when a row is read in the first pass (2 d numbers).

Nothing else changes: the first pass, the batch rule, the payments of the curvature, the rules that say which entries are out of date, and the limit on the
path of the whole step are those of ct_adam12. The rule adds two constants (`cap`, `far`) and removes none. An option, off by default, gives the cap up in an
update where it would cut more than a share `many` of the columns (section 4 says why it exists and why it is off).

**Why the condition on the column is needed.** The simplest rule, the cap on every column, repairs the image task (six seeds: 6.6 reads to 1e-3 and 15.3 to
1e-6, 6 of 6) but DIVERGES on sx_w_offset and sx_w_rank with the small ridge (0 of 6 each; class Wide: 6 of 6). Shortening the columns of a step one by
one changes its direction, and on these cells the long step is right: a local test (one seed) shows that on sx_w_offset the rows with the largest entries
really move their logits by more than one unit per update, in 113 columns of 121. There every row carries every column, so the model of a column rests on all
the rows; the cap is meant for the columns where it rests on a few.

**Why not "one row holds 2 % of the column".** That first form of the condition keeps the generated cells (six seeds, no seed lost) but leaves out columns
that matter on the image task: 1e-3 in 6.6 reads (6 of 6) but 1e-6 for 1 seed of 6 only. It also depends on n: with fewer than about 600 rows every
bell-shaped column passes it.

## 4. Results

Wide is the class of ct_adam12; Wide2 is the class delivered here with its default options; the next column is Wide2 with the option `many` = 0.25. Each
entry is "reads to 1e-3 / reads to 1e-6" with the seeds that reach each gap. Six seeds per cell-ridge, except the image task and its subsamples (three
seeds for Wide; six for Wide2 on the full task with the ridge 1/n, three elsewhere). "ridge 1/n" and "ridge 1e-2/n" are the two ridges of the study. Time
caps: 240 to 420 seconds per run; a run stopped by the cap counts as a miss, and the cells where that decides are named below.

| cell | n, d, K | Wide | Wide2 | Wide2 with the option `many` = 0.25 | tuned Adam, passes |
|---|---|---|---|---|---|
| cc18_3573, ridge 1/n | 63,000, 716, 10 | 12.0 (3/3) / - (0/3) | 6.6 (6/6) / 16.5 (6/6) | 7.3 (6/6) / 18.0 (4/6) | 48.0 / - |
| cc18_3573, ridge 1e-2/n | 63,000, 716, 10 | - (1/3) / - (0/3) | 10.5 (2/3) / - (0/3) | 15.9 (2/3) / - (0/3) | not run |
| cc18_3573@1000, ridge 1/n | 1,000, 716, 10 | 18.3 (3/3) / 26.2 (3/3) | 14.7 (3/3) / 21.4 (3/3) | 14.2 (3/3) / 21.3 (3/3) | 20.5 / - |
| cc18_3573@2000, ridge 1/n | 2,000, 716, 10 | 14.3 (3/3) / 19.7 (3/3) | 13.8 (3/3) / 21.6 (3/3) | not run | 24.0 / - |
| cc18_3573@7000, ridge 1/n | 7,000, 716, 10 | 20.2 (3/3) / - (1/3) | 12.2 (3/3) / 18.3 (3/3) | 11.7 (3/3) / 18.2 (3/3) | 55.5 / - |
| cc18_3573@1000, ridge 1e-2/n | 1,000, 716, 10 | - (1/3) / - (0/3) | - (0/3) / - (0/3) | - (0/2) / - (0/2) | 7.5 / - |
| cc18_3573@2000, ridge 1e-2/n | 2,000, 716, 10 | - (0/3) / - (0/3) | - (0/3) / - (0/3) | - (0/2) / - (0/2) | 12.0 / - |
| cc18_3573@7000, ridge 1e-2/n | 7,000, 716, 10 | - (0/3) / - (0/3) | not run | - (0/3) / - (0/3) | 43.5 / - |
| st_mnist3k, ridge 1/n | 3,000, 645, 10 | 19.0 (6/6) / 34.1 (4/6) | 12.5 (6/6) / 18.6 (5/6) | 12.5 (2/3) / 18.6 (2/3) | 45.5 / - |
| st_mnist3k, ridge 1e-2/n | 3,000, 645, 10 | - (0/6) / - (0/6) | - (0/3) / - (0/3) | - (0/3) / - (0/3) | 23.5 / - |
| st_mc_k20, ridge 1/n | 2,000, 301, 20 | 24.3 (6/6) / 28.9 (6/6) | 24.3 (6/6) / 29.4 (5/6) | same runs | 19.0 / - |
| st_mc_k20, ridge 1e-2/n | 2,000, 301, 20 | - (0/6) / - (0/6) | - (0/3) / - (0/3) | same runs | 20.0 / - |
| sx_w_onehot, ridge 1/n | 6,000, 151, 15 | 10.6 (6/6) / 28.0 (6/6) | 9.6 (6/6) / 23.0 (6/6) | 9.6 (6/6) / 23.1 (6/6) | 43.0 / - |
| sx_w_onehot, ridge 1e-2/n | 6,000, 151, 15 | 15.8 (5/6) / 87.8 (5/6) | 15.1 (6/6) / 66.9 (6/6) | 17.5 (6/6) / 68.9 (6/6) | 10.0 / - |
| sx_w_logn, ridge 1/n | 4,000, 151, 12 | 18.5 (6/6) / 26.0 (6/6) | 18.0 (6/6) / 25.0 (6/6) | 17.0 (6/6) / 25.0 (6/6) | 51.5 / - |
| sx_w_logn, ridge 1e-2/n | 4,000, 151, 12 | 22.0 (6/6) / 31.4 (6/6) | 25.9 (6/6) / 34.4 (6/6) | 23.0 (6/6) / 29.5 (6/6) | 37.5 / - |
| sx_w_few, ridge 1/n | 600, 1,501, 2 | 10.9 (6/6) / 15.3 (6/6) | 10.9 (6/6) / 15.3 (6/6) | not run | 21.5 / - |
| sx_w_few, ridge 1e-2/n | 600, 1,501, 2 | 13.2 (6/6) / 22.2 (6/6) | 13.2 (6/6) / 22.2 (6/6) | not run | 8.4 / - |
| st_mc_wide, ridge 1/n | 800, 2,001, 2 | 11.5 (6/6) / 16.5 (6/6) | 11.5 (6/6) / 16.5 (6/6) | same runs | 13.0 / - |
| st_mc_wide, ridge 1e-2/n | 800, 2,001, 2 | 13.5 (6/6) / 24.0 (6/6) | 13.5 (6/6) / 24.0 (6/6) | same runs | 5.0 / - |
| sx_w_offset, ridge 1/n | 3,000, 121, 12 | 3.6 (6/6) / 6.1 (6/6) | 3.6 (6/6) / 6.1 (6/6) | same runs | - / - |
| sx_w_offset, ridge 1e-2/n | 3,000, 121, 12 | 9.6 (6/6) / 16.1 (6/6) | 9.6 (6/6) / 16.1 (6/6) | same runs | - / - |
| sx_w_rank, ridge 1/n | 3,000, 121, 12 | 6.1 (6/6) / 10.6 (6/6) | 6.1 (6/6) / 10.6 (6/6) | same runs | 81.0 / - |
| sx_w_rank, ridge 1e-2/n | 3,000, 121, 12 | 9.2 (6/6) / 14.4 (6/6) | 9.2 (6/6) / 14.4 (6/6) | same runs | - / - |
| sx_w_zipf, ridge 1/n | 2,655, 81, 26 | 4.7 (6/6) / 9.2 (6/6) | 4.7 (6/6) / 9.2 (6/6) | same runs | 2.3 / 41.5 |
| sx_w_zipf, ridge 1e-2/n | 2,655, 81, 26 | 6.7 (6/6) / 17.2 (6/6) | 6.7 (6/6) / 17.2 (6/6) | same runs | 0.9 / 45.0 |
| sx_w_scales, ridge 1/n | 3,000, 121, 12 | 11.1 (6/6) / 19.2 (6/6) | 11.1 (6/6) / 19.2 (6/6) | same runs | - / - |
| sx_w_scales, ridge 1e-2/n | 3,000, 121, 12 | 12.6 (6/6) / 19.6 (6/6) | 12.6 (6/6) / 19.6 (6/6) | same runs | - / - |
| sx_w_sep, ridge 1/n | 1,500, 151, 12 | 4.3 (6/6) / 11.3 (6/6) | 4.3 (6/6) / 11.3 (6/6) | same runs | 0.2 / 9.0 |
| sx_w_sep, ridge 1e-2/n | 1,500, 151, 12 | 5.1 (6/6) / 15.9 (6/6) | 5.1 (6/6) / 15.9 (6/6) | same runs | 0.1 / 23.0 |
| st_mc_k26, ridge 1/n | 5,000, 101, 26 | 10.1 (6/6) / 15.0 (6/6) | 10.1 (6/6) / 15.0 (6/6) | same runs | 12.0 / - |
| st_mc_k26, ridge 1e-2/n | 5,000, 101, 26 | 10.1 (6/6) / 15.0 (6/6) | 10.1 (6/6) / 15.0 (6/6) | same runs | 12.0 / - |
| st_mc_k46, ridge 1/n | 3,000, 51, 46 | 12.6 (6/6) / 25.1 (6/6) | 12.6 (6/6) / 25.1 (6/6) | same runs | 11.0 / - |
| st_mc_k46, ridge 1e-2/n | 3,000, 51, 46 | 13.1 (6/6) / 26.6 (6/6) | 13.1 (6/6) / 26.6 (6/6) | same runs | 12.0 / - |

How to read it.

- **Image task, ridge 1/n.** Wide2 reaches 1e-3 in 6.6 reads (6 of 6: 6.5, 6.6, 6.6, 6.6, 6.6, 10.5) and 1e-6 in 16.5 reads (6 of 6: 15.0, 15.5, 16.0,
  17.0, 18.0, 18.9). Wide needs 12.0 reads to 1e-3 (three seeds) and never reaches 1e-6 (last gaps 9e-4, 2e-4, 1e-3 after 28 reads). The updates shortened
  as a whole fall from more than nine in ten to one in three; about 70 of the 716 columns are cut per update. With `far` = 100 instead of 50, two seeds:
  6.3 / 15.5.
- **Subsamples of the image task, ridge 1/n, three seeds.** Fewer reads with 1,000 rows (14.7 / 21.4 against 18.3 / 26.2) and with 7,000 rows (12.2 / 18.3,
  3 of 3, against 20.2 and 1 of 3 at 1e-6); no difference that three seeds can decide with 2,000 rows (13.8 / 21.6 against 14.3 / 19.7).
- **st_mnist3k, ridge 1/n.** 12.5 reads to 1e-3 against 19.0 (6 of 6 each), 18.6 against 34.1 to 1e-6 (5 of 6 against 4 of 6; the seeds that miss go
  back up to 1e-2 after reaching 1e-3, for both classes).
- **Cells where a few rows hold some columns.** sx_w_onehot: 9.6 / 23.0 against 10.6 / 28.0, and with the small ridge 15.1 / 66.9 (6 of 6) against
  15.8 / 87.8 (5 of 6). sx_w_logn: 18.0 / 25.0 against 18.5 / 26.0, but WORSE with the small ridge: 25.9 / 34.4 against 22.0 / 31.4 (five seeds of six
  need more than 23 reads to 1e-3, against one of six for Wide).
- **Cells where no column is held by a few rows** (sx_w_offset, sx_w_rank, sx_w_zipf, sx_w_scales, sx_w_sep, st_mc_wide, st_mc_k26, st_mc_k46, st_mc_k20;
  on sx_w_few 4 columns of 1,501 are cut per update): the reads are those of Wide to the first decimal. On st_mc_k20 the seed that misses 1e-6 was stopped
  by the time cap at a gap of 1e-5 after 27.4 reads, on a slower machine; Wide reached 1e-6 for that seed at 28.4 reads.
- **Small ridge on image-like data: the cap makes the runs unstable.** Full image task with the ridge 1e-2/n, three seeds, 40 reads or a time cap of 420 seconds (about 26 reads): Wide goes down slowly (gap 3e-2 after 5 reads, 2e-2 to 3e-2 after 10, 3e-3 to 1e-2 after 25; one seed of three reaches 1e-3, at 28.8 reads; last gaps 1.2e-3, 6.4e-4, 7.4e-3). Wide2 is first much faster: 1e-2 after 5 reads and 2e-3 after 10 on the three seeds, and 1e-3 for two of them (8.5 and 10.5 reads; the third stops at 1.0e-3). Then the gap RISES again: 2e-2 to 1e-1 after 15 reads, 8e-2 to 2e-1 after 20; last gaps 2e-2, 3e-3, 2e-1 after 25 reads. So the table counts two seeds at 1e-3 for Wide2 and one for Wide, but Wide2 does not stay there. The earlier form of the cap ("one row holds 2 % of the column", section 7; three seeds, same job as Wide) never reaches 1e-3 and ends at 0.25, 0.57, 1.4. The smaller image cells rise without reaching 1e-3 (earlier form, three seeds, same job as Wide): after 20 reads 3e-2 for Wide against 3e-1 with 1,000 rows, 2e-2 against 3e-1 with 2,000, 1e-1 against 1 with 7,000; with the delivered form one seed with 2,000 rows ends at a gap of 3 after 41 reads (its other runs on these cells were stopped by the time cap before 15 reads, on a busy machine). On st_mnist3k the gap after 10 to 14 reads is 5e-2 for Wide and 1e-1 with the cap (six seeds, earlier form). A quarter to a third of the columns are cut in every update on these cells, against a tenth to a fifth where the cap helps. On st_mc_k20 no column is cut and both classes miss within 240 seconds (Wide: 1e-2 after 21.7 reads).
- **The option `many` = 0.25** (the cap is given up in an update where it would cut more than a quarter of the columns). With the small ridge it removes the rise on the small image cells: last gaps 3e-2 and 6e-2 after 41 reads with 1,000 rows, 8e-3 and 2e-2 after 40 reads with 2,000 (two seeds each), 8e-3 to 4e-2 after 24 to 40 reads with 7,000, 1e-2 to 3e-2 after 27 to 33 reads on st_mnist3k (three seeds each): about where Wide is. On the full image task two seeds of three reach 1e-3 (15.5 and 15.9 reads) and the third rises to 0.6 after 10 reads; last gaps 3e-2, 4e-3, 3e-2. It also removes the loss on sx_w_logn with the small ridge (23.0 / 29.5 against 22.0 / 31.4 for Wide). But with the ridge 1/n it loses seeds: on the image task 1e-6 is reached by 4 seeds of 6 (7.3 reads to 1e-3, 18.0 to 1e-6; the two others end at 7e-5 and 2.5e-5 after 28 reads), and on st_mnist3k one seed of three never reaches 1e-3 (gap 8e-2 after 41 reads; Wide and Wide2 reach it on six seeds of six). The cap is given up in 13 to 19 % of the updates on the image task. This is why the option is off.
- **Against tuned Adam.** Adam reaches 1e-3 in fewer passes than Wide2 needs reads on sx_w_zipf and sx_w_sep (0.1 to 2.3 passes), on st_mc_k46 (11 and 12
  against 12.6 and 13.1), on st_mc_k20 with the ridge 1/n (19.0 against 24.3), and, with the small ridge, on sx_w_onehot (10.0 against 15.1), sx_w_few
  (8.4 against 13.2), st_mc_wide (5.0 against 13.5) and every image-like cell. Everywhere else Wide2 needs fewer reads to 1e-3; on sx_w_offset, sx_w_scales
  and, with the small ridge, sx_w_rank, Adam does not reach 1e-2 in 100 passes. Adam reaches 1e-6 within 100 passes on sx_w_zipf and sx_w_sep only (9.0
  passes against 11.3 reads on sx_w_sep with the ridge 1/n; later than Wide2 on the three other cell-ridges).

## 5. The batch rule for large D

No change is proposed: b = max(128, min(n/40, D/4)), stated in one place (`Wide2.batch`).

- On the harness's scaling of the image set the rule's batch (1,500) and batch 128 need the same reads (4.2 to 1e-3, 6.6 to 1e-6; one seed each).
- On the opened task the batch was not the cause (section 1), and batch 128 is not a repair: class Wide with batch 128 reaches 1e-3 for 2 seeds of 3 and
  1e-6 for none; a pass costs 2 to 2.5 times more seconds (25 to 52 seconds against 14 to 22, shared machines) because there are twelve times more solves.
- With the cap (in its 2 % form, section 7), batch 128 on the opened task: 6.5 reads to 1e-3 and 14.2 to 1e-6 (two seeds), against 6.6 and 16.5 for Wide2
  with the rule's batch (six seeds), at 76 seconds per gradient pass against 9 to 30. Two seeds cannot decide the difference in reads to 1e-6.

## 6. Seconds and memory

**Seconds: the wide shape is slow, and this round did not change that.** Measured on a machine used by this run alone, one thread, generated data, class
Wide of ct_adam12, one run of 1.5 passes each (the added rule costs one comparison per column and per update, not measured apart):

| rows n | columns d | classes K | unknowns D | first pass | then, per gradient pass | peak memory |
|---|---|---|---|---|---|---|
| 7,000 | 618 | 26 | 15,450 | 12.4 s | 17.4 s | 1.19 GB measured |
| 82,800 | 1,025 | 46 | 46,125 | 143.8 s | 160.5 s | 10.91 GB measured (9.86 GB counted by the method) |
| 54,000 | 3,073 | 10 | 27,657 | 149.0 s | 171.3 s | 4.34 GB counted by the method, plus 1.33 GB of data (the peak was not measured apart) |

These generated data are easy (3 to 7 steps of conjugate gradients per solve); on the opened image task (n = 63,000, d = 716, K = 10) a gradient pass took
9 to 30 seconds on shared machines. Compiled Adam needs about 0.7 millisecond per pass at 1,000 rows of that task, that is about 0.05 second per pass on the
full task (extrapolated, not measured): per pass the wide shape in numpy is a few hundred times slower, and Wide2 needs about seven times fewer reads to 1e-3 than Adam needs
passes (6.6 against 48).
No claim is made in seconds.

**Memory.** The method holds K(K-1)/2 pair matrices, K blocks of the preconditioner and two matrices of the data, each d x d, plus the table of n rows:
about 8 (K(K-1)/2 + K + 2) d^2 + 8 n (K(K-1)/2 + 2K + 6) bytes, plus the data. The count agrees with the measure above (9.86 GB counted, 10.91 GB measured with
0.68 GB of data).

**Largest sizes on a machine with 64 GB** (computed from the formula with about 50 GB for the matrices, NOT run): about d = 10,600 columns with 10 classes,
4,200 with 26, 2,400 with 46, 1,100 with 100. The largest size really run is the second line of the table (11 GB). At the limit a pass would take roughly
half an hour (estimate from one nanosecond per matrix element and per product; not measured).

**Single precision for the pair matrices (option `single`) is not safe.** It halves the main term and gives the same reads on 20 of the 22 cell-ridges where it
was run (six seeds, with an earlier form of the cap), but on sx_w_offset and sx_w_rank with the small ridge it never reaches 1e-6 (0 of 6; the gap stalls at 2e-4 to 4e-4; in double
precision 6 of 6 in 16.1 and 14.4 reads). The predicted gradient is a difference of large terms there, and the rounding of the matrices is enough to bias it:
with the matrices stored in single precision and the products done in double precision the gap still stalls (4e-5 and 7e-5; one seed, local test). The option
stays in the file, off. No representation with fewer matrices was found: the variants that replace pair weights by a common weight (versions b, c, d below)
lose reads.

## 7. What was tried and did not work

Each line is a development file of the private copy (`adam/bench/methods/_ct_wide2X.py`), with what the runs showed. Reads to 1e-3 / 1e-6 are medians.

| version | idea | what the runs showed | status |
|---|---|---|---|
| a | a new row speaks for fewer rows when a sketch says its leverage is high | image task, two seeds: stalls near 1e-3, 0 of 2 at 1e-6 | dropped |
| b | one pair of classes per visit, and a common weight for the others set to an upper bound | six seeds: sx_w_zipf 33.0 reads to 1e-6 against 9.2 (39.3 against 17.2 with the small ridge); sx_w_logn 53.0 reads to 1e-3 against 18.5 and 0 of 6 at 1e-6 (small ridge: 0 of 6 at 1e-3); st_mc_k26 0 of 6 at 1e-6; image task, three seeds: best gap 2e-2 to 4e-2 in 21 to 28 reads, and one seed ends at a gap of 9 | refuted |
| c "must" | weights that a row holds nearly alone are always paid | six seeds: equal to ct_adam12 within a few percent on the W cells; image task, three seeds: last gaps 1e-2, 3e-4, 1e-3 after 28 reads | no effect |
| c "level" | a common weight for the pairs not held one by one, equal to their mean | six seeds: better to 1e-3 with many classes (st_mc_k26 7.9 against 10.1, st_mc_k46 8.8 against 12.6), worse to 1e-6 (sx_w_logn 37.8 against 26.0, sx_w_onehot 46.7 against 28.0, st_mc_k26 20.0 against 15.0) | mixed, dropped |
| d "mix" | level during the first pass, then the largest changes first | six seeds: worse to 1e-6 on most cells (st_mc_k26 26.6 against 15.0; sx_w_zipf, small ridge, 260 against 17.2) | refuted |
| e | "must" measured on what the matrix really holds | image task, three seeds: 11.1 reads to 1e-3, 0 of 3 at 1e-6; the first pass costs 1.6 reads more | no repair |
| f, g | rows that hold a column: they speak for fewer rows, their payments are mandatory, their weights are means along the segment to where the model with their true loss is stationary ("secant"), and they are left out of the common speed | image task, three seeds: 7.3 (f) and 8.1 (g) reads to 1e-3 against 12.0, but 0 of 3 at 1e-6 and a gap that bounces between 2e-5 and 5e-3; f loses sx_w_few with the small ridge (0 of 6 at 1e-6) and costs 13 to 29 % more reads to 1e-3 on sx_w_logn and sx_w_onehot | partial, not kept |
| h | g plus the cap of section 3, at 3 per update | image task, three seeds: 6.1 / 13.6 with the rules of g, 6.0 / 14.0 with the cap alone: the cap does the work | led to Wide2 |
| cap on every column | the cap without the condition on the column | image task, six seeds: 6.6 / 15.3, 6 of 6; but sx_w_offset and sx_w_rank with the small ridge DIVERGE (0 of 6; ct_adam12 6 of 6): with correlated columns the step is made of large moves that cancel, and a cap column by column breaks the cancellation | replaced by the condition |
| cap on the full step of the model | the cap counted on the step with lr = 1 instead of one update | 1,000-row subsample, three seeds: 37.4 / 45.5 at 8 units against 14.3 / 22.5 for 1 unit per update | dropped |
| cap at 3 per update | a looser cap | 2,000-row subsample, three seeds, development file h: 1 of 3 at 1e-6 (two seeds end at 2e-2 and 6e-2 when the time cap stops them); ct_adam12 3 of 3 | dropped |
| "one row holds 2 % of the column" | first form of the condition on the column | six seeds: the generated cells are kept (no seed lost), but on the image task 1e-6 is reached by 1 seed of 6 (1e-3 in 6.6 reads, 6 of 6), and sx_w_onehot with the small ridge needs 22.5 reads to 1e-3 against 15.8; the test also depends on n | replaced by the condition on the largest entry |
| cap decided on the real move of a row | the row with the largest entry of a column must not move by more than one unit; no condition on the column | one seed, local test: sx_w_offset with the small ridge diverges, 113 columns of 121 cut per update: these rows really move that far | dropped |
| batch 128 with the cap | the cap in its 2 % form, batch 128 instead of the rule's 1,575 | image task, two seeds: 6.5 / 14.2 reads, 76 seconds per gradient pass | not adopted |
| guard `many` = 0.25 | the cap is given up in an update where it would cut more than a quarter of the columns | see section 4: it removes the rise with the small ridge, and loses seeds with the ridge 1/n | kept as an option, off |

## 8. Not checked, and limits

- **The next thing to try, not done: a consistent step instead of a cut.** Cutting columns one by one changes the direction of the step. The failures of this
  round have that in common: the divergence with the cap on every column, the rise with the small ridge, the slower sx_w_logn. Solving the step again with
  extra curvature on the columns where the cap binds would keep the step a descent direction of the model; it costs one more solve per update and no read.
- The runs of the table were made with two test files of the private copy that hold the same rule (`_ct_wide2s.py` with its rule "tail", `_ct_wide2t.py`)
  and, for the option, `_ct_wide2u.py`. The delivered file adds the option to the second one; it was run on one cell and one seed only (sx_w_onehot, small
  ridge), where it gives the reads of the test files with and without the option (15.05 / 65.88 and 12.61 / 69.84).
- All runs of Wide2 were made on shared machines: its seconds are indicative only. The timing table of section 6 is for the class Wide; Wide2 itself was not
  timed on a machine alone.
- The largest sizes for 64 GB are computed from the memory formula, not run; the largest run used 11 GB.
- The evidence that the cap is harmless with the ridge 1/n is the table of section 4 and nothing more; the condition on the column was found after two
  generated cells diverged. The constants `far` = 50 and `cap` = 1 were not tuned: `far` = 100 was run on the image task only (two seeds), `cap` = 3 only
  with the cap on every column (six seeds on the image task: 6.0 / 14.7, 6 of 6; but on the 2,000-row subsample one seed of three reaches 1e-6).
- The option `many` and the runs with the small ridge on the full image task come from the last half hour of the round: few seeds (the table says how
  many), one value of the constant.
- Tuned Adam: its figures are the median of the best configuration on the two seeds used to choose it (favourable to Adam), 100 passes at most; it was not
  run on the full image task with the small ridge.
- The final test tasks were not opened. Every number is on development data or on the opened task.
- The first pass and the batch rule for small n are those of ct_adam12, untouched.
- One idea was written and not run: taking the common speed of the logits only from the rows read in their turn (re-read rows are the fast ones and may
  bias it).

## 9. Files

- `adam/bench/methods/_ct_wide2.py`: the class `Wide2` (it imports `_ct_adam12.py` and changes `meet`, `step`, and, for the option `single`, `pay` and
  `product`). `Wide2.batch` is the only statement of the batch rule; the function `gradient` of ct_adam12, where the first pass represents the rows not read
  yet, is not overridden. `run(prob, cfg, seed, rec)` returns the iterate and the report of the table; `shape(prob)` gives `Wide2` for D > 1,024 and the
  class `Dense` of ct_adam12 otherwise.
- This note.
- Not in the repository (private copy of this agent for the round, `r5_wide`): the runner `work/w5.py`, every run in `work/out/*.jsonl`, the traces in
  `work/trace/`, the tuned Adam reference `work/adam_ref.py` with its results, the timing script `work/scale.py`, and the development versions
  `adam/bench/methods/_ct_wide2[a-v].py`.
