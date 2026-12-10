# Complementary runs asked by the jury read (10 December 2026)

Six runs, one script each in `extra/` (`x_<name>.py`), one or two Slurm jobs each on the four nodes of the study, after
the main phases. Results: `results/bias_law/two_batch/extra/<name>.json` and `<name>_macros.json`; one sheet per run in
`process/reviews/extra/<name>.md` (design, validation, table, reading, caveats). Macros for the note:
`from extra.extra_macros import collect` (385 macros `\tbX...`, checked 09:54). Total cost: about 11 core-hours.
Every run validated itself on a known answer before reading anything new (see each sheet).

## What each run found (status: measured, one instance each)

| run | question | finding | changes the note? |
|---|---|---|---|
| `cdiag` | Is Muon's cooldown floor on the 8 x 40 instance its bias? Does the correction act there (b = 16, K d = 320)? | Chains started at the optimum settle at a relative squared bias of (7.67 +- 0.02)e-3 for Muon(2b), against a cooldown floor of 1.03e-2: the floor is mostly bias. R2: (1.26 +- 0.01)e-3, a factor 6.10 +- 0.04 at equal gradients (R1: 6.29 +- 0.06). In gradient norm 0.30 of Muon(2b)'s remains, in another direction; along Muon's bias direction the residue is not resolved (below 3 %). The cooldown floors of R1 and R2 (9.3e-3, 6.5e-3) are 5 to 8 times their squared bias: noise or schedule. | Yes: "the 8 x 40 benchmark tests a cooldown, not the bias" is no longer true; Table 2 can be read. |
| `heavy` | Does the cancellation need a third moment? | Standardized Lomax noise, 1 x 3: the corrected zero is 0.3253 +- 0.0006, 0.1665 +- 0.0012, 0.0883 +- 0.0019 of Muon(2b)'s at b = 64 for tail indices 2.5, 3.5, 4.5 (control Exp(1) - 1: not resolved, 0.002 +- 0.005). No gain in order when the third moment is infinite; a slowly growing gain otherwise, asymptotic orders not reached at b = 64. | Yes: bounds claim (i) of the verdict. |
| `sgd` | Why not plain averaged SGD? | Finite sum, c = 1/4, b = 8: pooled bias (5.1 +- 5.9)e-5 inside its noise floor 8.7e-5; one-run averaged error (2.37 +- 0.08)e-3, 6.6 times below R2 and 19 times below Muon(b). With c = 1/16 it has not converged at T = 240000. Cooldown instance: tuned SGD 2.0e-3, 3.2e-3, 5.1e-3 at b = 8, 16, 32, below every table-free polar method at b = 8 and 16. | Yes: the bias, and the interest of the correction, are specific to the polar step. |
| `ns` | Does the weight survive Muon's five Newton-Schulz iterations? | 2 x 3, paired with the exact polar factor: weight-2 ratio 0.22666 +- 0.00064 at b = 32 (prediction 0.2265); corrected zero below 0.34 %, 0.38 %, 0.34 % of Muon(2b)'s at b = 8, 16, 32 (not resolved), resolved at b = 2, 4 (1.62 %, 0.66 %, above the exact polar's 0.92 %, 0.44 %). The Newton-Schulz map has its own bias, 11 % larger. | Yes: removes one "not established" item. |
| `eta` | Is the bias of the runs the zero of the field or a step-size offset? | Constant steps, b = 2, 8, 32: stationary mean = zero of the mean field + c eta for the five methods (15 intercepts within 1.5 combined s.e. of the zeros). For R1 and R2 c sqrt(b) is constant: -0.37 and -0.23. At the tail step of the main runs (1.87e-3) and b = 8 the offset is -0.27 (R1) and -0.16 (R2) of the corrected zero along Muon's bias: the runs measure the zero shifted by the offset, not the offset alone. | Supports "the runs go to the zeros"; quantifies the O(eta b^-1/2) term. |
| `wor` | Sampling without replacement (reshuffled epochs)? | Dimension one, n = 200 and 2000: the shift of the corrected zero from with to without replacement is 0.968 +- 0.007 of the predicted -(3/2) g_*/n (n = 200). Against Muon(2b): 0.7 % at n = 2000, b = 8, but -16 % at n = 200, b = 8 and -127 % at b = 32: the gain is lost when 2b/n reaches 0.3. The weight alpha_n of the review removes the shift for b >= 16. | Yes: replaces "derived in the review, not tested". |

## Proposed text for Section 3 (replaces the items of "Not established" that are now measured)

Long form (about 190 words; every macro exists):

    \textbf{Complementary checks} (\texttt{extra/}, one instance each). \emph{Larger matrices:} on the $8\times40$
    instance at $b=16$, chains started at the optimum settle at a relative squared bias of $\tbXcdiagBiasMuonTwoB$ for
    Muon($2b$), most of its cooldown floor (Table~2), and $\tbXcdiagBiasRtwo$ for R2: a factor $\tbXcdiagGainRtwo$.
    \emph{Newton--Schulz} (five iterations, $2\times3$): weight-2 ratio $\tbXnsNaiveRatio$ at $b=\tbXnsNaiveB$;
    corrected zero below $\tbXnsCorrBoundEight\,\%$ of Muon($2b$)'s at $b=8$. \emph{Heavy tails} (standardized Lomax,
    $1\times3$, $b=64$): the corrected zero is still $\tbXheavyRatioLowSixtyFour$, $\tbXheavyRatioMidSixtyFour$,
    $\tbXheavyRatioHighSixtyFour$ of Muon($2b$)'s for tail indices $2.5$, $3.5$, $4.5$: no gain in order without a
    third moment. \emph{Without replacement} (dimension one): the zero moves by $\tbXworShiftOverPredSmall$ times the
    predicted $-\tfrac32 g_\ast/n$ ($n=200$): negligible for $b\ll n$ ($\tbXworRatioLarge$ of Muon($2b$)'s at
    $n=2000$, $b=8$), but the gain is lost when $2b/n$ reaches $0.3$. \emph{Step offset:} at constant $\eta$ the
    stationary mean is the zero of the field plus a term linear in $\eta$: $\tbXetaOffsetRtwo$ for R2 at the tail step
    of our runs, against a zero of $\tbXetaZeroCorrected$ (components along Muon's bias). \emph{Averaged SGD}
    ($c=1/4$, $b=8$) has no measurable bias ($\tbXsgdBiasQuarterEight$, noise floor $\tbXsgdFloorQuarterEight$) and a
    one-run error of $\tbXsgdAvgQuarterEight$, below every polar row of Table~1: the bias, and the interest of the
    correction, are specific to the polar step.

Short form if the two pages are full (about 95 words; keeps what changes the reading):

    \textbf{Complementary checks} (\texttt{extra/}). On the $8\times40$ instance at $b=16$ the squared bias is
    $\tbXcdiagBiasMuonTwoB$ for Muon($2b$), most of its cooldown floor, and $\tbXcdiagBiasRtwo$ for R2 (factor
    $\tbXcdiagGainRtwo$). Under Lomax noise ($1\times3$, $b=64$) the corrected zero is still
    $\tbXheavyRatioLowSixtyFour$ of Muon($2b$)'s when the third moment is infinite. With Newton--Schulz the weight-2
    ratio is $\tbXnsNaiveRatio$. Without replacement the zero moves by about $-\tfrac32g_\ast/n$ (measured over
    predicted: $\tbXworShiftOverPredSmall$). Averaged SGD has no measurable bias and a one-run error of
    $\tbXsgdAvgQuarterEight$ at $b=8$, below every polar row of Table~1.

"Not established" then keeps: convergence of the iteration; the order $b^{-2}$ beyond dimension one (asymptotic
orders not reached at $b=64$ under heavy tails); non-quadratic objectives; momentum beyond one instance; the
dynamics with Newton--Schulz and without replacement (mean fields only were tested).

## Consequences for the verdict box

- (i) can add the second instance: on the 8 x 40 instance at b = 16 the squared bias is divided by 6.1 at equal
  gradients (chains started at the optimum).
- (i) must carry its condition: light tails. With an infinite third moment the correction only divides the bias by
  about 3 (b = 64, 1 x 3).
- (ii) "on Muon's geometric cooldown the corrected step ends between 0.63 and 1.16 times the error of Muon": the
  `cdiag` run says why: after correction the floor is noise or schedule (5 to 8 times the squared bias of R1 and R2),
  while Muon's own floor is mostly its bias.
- (iii) or the feasibility section should say that on these quadratics plain averaged SGD is unbiased without a
  table and more precise than every polar method: the correction matters only where Muon's step is wanted.

## Operational notes

- Wording of the macros: `XnsCorrBound*` are PERCENT bounds (|ratio| + 2 s.e.); `XworResidOverPred` must not be quoted
  (heterogeneous, see the sheet): use `XworShiftOverPred*`; `XheavyExpo*` are effective exponents, prefer
  `XheavyLastExpo*`.
- `eta_firstpass*.json` is a first, smaller pass kept for the record; `collect()` ignores it.
- One job (120, third submission of `wor`, not needed) was held by Slurm itself: `SystemComment=slurm_cred_create
  failure, holding job` during an outage of the directory service; it was cancelled. Not an action of a person.
