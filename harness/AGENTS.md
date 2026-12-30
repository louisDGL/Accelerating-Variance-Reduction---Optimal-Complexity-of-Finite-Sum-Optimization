# Searching with agents

For whoever sends AI agents (or students) to look for a new method with this harness, and for the agents themselves. The guide of the tool is [README.md](README.md); what was tried before is in
[TRIED.md](TRIED.md).

## For the agent

**The task.** Find an update rule that reaches a given gap with fewer readings of the data than the best known one, without paying for it in arithmetic. A result is worth reporting when, on the
development set (`score`), one of these holds against **Ramp**, at the gap 1e-3 or 1e-6: a median ratio below 0.95 with a difference that chance does not explain; or the same reads for clearly less
time per pass. On networks (`nets`), the reference is **Muon v3**, tuned for each network and level (README.md, Networks), then the best tuned Adam; check a gain in passes on held-out
loss and in seconds too (TRIED.md, night of 29 to 30 December).

**The loop.**

1. Read README.md and TRIED.md. Choose one direction and write it in one sentence: what is wrong today, what you change, what should happen. If the idea is in TRIED.md, say what is different.
2. Look for the closest published method, by its formula and not by its name. If it exists, run that one first: it is probably in `adam/bench/methods/`. If the idea changes one ingredient of Ramp, start
   from [methods/ramp_plain.py](methods/ramp_plain.py).
3. `new`, then `try NAME --json --why "the sentence"`. A run costs seconds: try the simplest version first, without tuning anything.
4. `why NAME` on the worst task. It says whether noise or slowness is left, and in which directions. Change the one thing that this points at, then `try` again. One change at a time, else nothing is learnt.
5. `sweep` only when the idea works on some tasks. Believe the figure "chosen on all tasks but one", not the best one.
6. `check` before you report any figure. Then `score`.
7. Three changes in a row without progress: stop this idea. Write down what was learnt, take another one that attacks something else.

**What you may not do.**

* Ask the `guard`: only the person who coordinates decides that. Every question makes the next one harder to pass, for everybody.
* Open the results of the guard's tasks in the folders of the study, or fetch a data set listed in [closed.json](closed.json).
* Read the data around the counters (rows taken with `np.asarray` must be declared, `prob.charge`; `prob.along` is for a direction made from the data, never from the weights), use an optimal value, choose a setting by hand for one task, or drop a task where the method fails. If something in the harness is wrong, say so; do not work around it.
* Change `engine.py`, `meter.py`, `judge.py`, `sets.json`, the files of `adam/bench` and `adam/recognized`, or the files of another agent. Your files are `ideas/<your prefix>_*.py`.
* Start more than one command at a time on a shared machine. If a command refuses to start, it has a reason: do not go around it.

**What to hand back.** The files, and for each idea one entry:

```
{"idea": "one sentence", "file": "ideas/xyz.py", "version": "label@sha", "closest_published": "name, year, what differs",
 "try": {"adam 1e-3": 0.41, "ramp 1e-3": 1.12}, "score": null, "time_of_a_pass": 1.6,
 "what_limits_it": "from `why`", "failed_variants": ["what was changed -> what happened"], "verdict": "promising | no gain | fails"}
```

Copy figures from the commands, never from memory. A clean negative result is useful: it goes into TRIED.md.

## For the person who coordinates

* **Spread the directions.** Agents with the same brief find the same idea. Give each one a different lever: the estimator (what is remembered of each row), the length of the step, the metric, the
  order of the rows, the momentum, the use of the curvature, a different formulation (dual, proximal, message passing), or a class of problems (`--lam ill`, `nets`).
* **Three to six agents are enough**: beyond, they repeat one another. A second round starts from the three best results, with the instruction to combine or to break them.
* **Set one agent to contradict**: it receives a file and a figure, not the story, and looks for the mistake: something that is read and not counted, a setting that was tuned on the tasks, a published
  method that does the same.
* `journal` and `board` show everybody's runs, failures included. Read the number of variants that were tried before you believe the best one.
* **The guard** is for the one or two methods that survive all this. Write the question first (`--why`): against whom, at which gap, what do you expect.
* A yes of the guard is still not a proof for a paper. That takes the final test: README.md, last section.
