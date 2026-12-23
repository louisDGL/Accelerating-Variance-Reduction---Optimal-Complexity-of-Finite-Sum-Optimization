# Second round: why the round-one candidate and its arms lose at stage A (agent diag_losses)

Started 23 Dec 2026, 09:28. Status of the whole note: development results (Amendment 4, A4.2); every number is
numerical unless labelled otherwise. Written as the work goes; sections marked "pending" are not done yet.

## 0. Overview (filled at the end)

pending

## 1. Sources and commands

- Stored cells: `adam/results/bench/scaled/main/<dataset>/<method>.json` (ten reporting seeds 10 to 19, tuning
  record under "tuned"); full table `python3 adam/bench/headline.py table --lam main --group all`.
- Reference solutions `W_ref`: `adam/results/bench/ref/<dataset>__scaled__main.npz` (L-BFGS then Newton-CG,
  certified, harness README Section 6).
- Diagnostic scripts: `adam/dev2/diag_losses/` (copied from the private copy of the harness).

pending
