# Second round, lineage zoo_vr: variance-reduced estimators inside Adam (round 1 of the lineage)

Written on 23 Dec 2026 from 22:50, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Kinds of figures: "one run"; "seeds below 10"; "ten-seed median of the
registered procedure, mine" (`run.py tune` through the driver of the private copy of zoo_vr: tuning on seeds 0 and 1,
then seeds 10 to 19; printed by `python3 adam/tools/dev_score.py --methods <m>` from the root of that copy);
"evaluator's" (the scoreboard of the shared evaluation folder). Status labels: proved, derived, numerical,
heuristic, open, refuted.

## 0. Overview

(Being written; see the sections below for the evidence as it comes.)

## 1. Files

All under `adam/dev2/zoo_vr/` (copies of the files of the private copy of zoo_vr, where they sit in
`adam/bench/methods/` and `work/`):

- `_zv_est.py`: the engine of the estimator comparison. The step, the second moment and the constants of
  `adam_visit` (lineage design_adam_sparse, engine `_tas.py`), with the estimator `g_t` as the only switch (`est`):
  `visit`, `saga_rr0`, `sag`, `avrg`, `saga`, `lsvrg`, `page`, `storm`, and two attempts to improve the visit
  weights, `visit_lin` and `visit_u`. `PLAIN` is the setting that is minibatch Adam (`adam.py`).
- `zv_e_<est>.py`: one thin method file per estimator (same box centred on `(lr, eps_rel) = (0.4, 1)`, same
  default rule as `adam_visit`).
- `zv_mars.py`, `zv_vradam.py`, `zv_vradam_sr.py`: published variance-reduced variants of Adam, role
  `published`, submitted to the evaluator.
- `work/check_zv.py`, `work/smoke_pub.py`: checks.

## 2. Checks (numerical)

Command, from the root of the private copy: `python3 adam/tools/cluster.py run -c 4 -t 9 -n zoo_vr-q -- bash -c
"python3 work/check_zv.py mushrooms 600 10; python3 work/check_zv.py rcv1 600 6"` (seed 3, b = 128).

- `est = "visit"` against `adam_visit.py` (engine `_tas.py` of design_adam_sparse), `(lr, eps_rel) = (0.4, 1)`,
  600 updates: largest difference of the iterates **0** on mushrooms and on rcv1, same gradients charged (76188 and
  76470), gaps identical at every checkpoint.
- `PLAIN` against `adam/bench/methods/adam.py`, `lr = 0.02`, 600 updates: largest difference of the iterates **0**
  on mushrooms and rcv1, same gradients charged (76800). This is requirement (a) of A5.1 for every file of the
  engine.
- Gradients charged per update (10 passes on mushrooms, seed 3): 127.0 for the reshuffled table estimators (the
  last block of a pass is shorter), 142.2 for `saga` (the initial pass spread over the updates), 218.8 for `lsvrg`
  (b plus n with probability b/n, plus the initial pass), 317.7 for `page`, 255.6 for `storm` (2b).
- `zv_vradam_sr` against `zv_vradam` (`python3 work/smoke_pub.py mushrooms`, seed 3, `(lr, gamma) = (1e-2, 0.8)`,
  300 updates): iterates identical (difference 0), 79020 against 117420 gradients charged.
