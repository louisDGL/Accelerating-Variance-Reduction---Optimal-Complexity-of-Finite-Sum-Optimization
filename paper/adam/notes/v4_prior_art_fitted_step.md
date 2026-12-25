# Prior art of the own step of a row, the lag of permutations, the growing step, and the name (agent prior2, 25 Dec 2026)
This note completes `v4_prior_art_row_method.md` and does not repeat it. GRIT is Point-SAGA with a growing step. Its newest rule: when a row is visited, its own step is
`theta(y)` times the common step, `y` = common step times curvature `L` of the row. **Rule A**, fitted: `theta(y) = 1/(1-exp(-y)) - 1/y`. **Rule B**, which may replace it
(message of 18:43): `theta(y) = max(1/2, 1 - 1/y)`, that is, own step = common step minus `1/L`, and at least half of it.

Reading labels: **[r pN]** read on page N of the PDF file, rendered as an image; **[t pN]** extracted text; **[abs]** title and abstract only; **[2nd]** through another paper;
**[v3]**, **[v4]** taken from our earlier notes. *Derived here* = by hand; **(num)** = also checked numerically. "Not found" = by the searches of Section 6.

## 0. Verdicts
| point | verdict | closest statement in print |
|---|---|---|
| (1) rule A | **already published, at least three times, outside optimization** | "exponential fitting" of the theta method (1969-1970); alpha-QSS, chemistry (2000); Chang and Cooper (1970) |
| (1) rule B | **already published, the same formula, outside optimization** | Weller et al. 2024, eq. (36) [ax2406_08640]; 2023, eq. (26) [weller2023adaptively] |
| (1) a row follows its own gradient flow | **published without a table** | Karampatziakis, Langford [ax1011_1576]; Merkulov, Oseledets [ax2004_08981] |
| (1) rule A or B in a method with a table of gradients; several rows under `(1-theta) y <= 1` | **not found** | SPDHG with extrapolation below 1, Thm 6.1 [ax1706_04957]; SVAG (explicit) [ax1903_09009] |
| (2) factor per pass of a table method with fresh permutations, and its cap `exp(-1/theta)` (`theta` from 1/2 to 1) | **not found**; the facts around it are observed in print | Defazio's thesis, Sec. 5.2 [ax1510_02533]; Lemma 1 of [ying2017variance]; Lee, Wright [ax1607_08320] |
| (3) "drift and ridge first, then the row alone" | **already published** | BS-Point-SAGA, Alg. 3 [ax2005_12061] |
| (3) rate `1/T^2` without strong convexity | **already published, on the objective too**, for another method working row by row | Tran-Dinh, Liu, Thm 3.2 [ax2003_01322] |
| (3) Point-SAGA or SPDHG with an increasing step, 2024-2026 | **not found**; the 2017 result (DA-SPDHG, [v4]) is still the closest | |
| (4) the name GRIT | **no optimizer of this name found, but the name is much used**, once for a training procedure; other names in Section 4 | GRIT, LoRA with K-FAC [ax2601_00231] |

Consequences.
1. Call rule A by its known name, *exponential fitting*, and rule B the smallest weight, at least 1/2, that keeps the explicit part bounded. What may be ours: their use for the
   own step of a row in a table method, and a theorem for several rows (Section 1.4).
2. **Correction to the previous note (Section 0, consequence 2).** A bound on the objective at the rate `1/T^2` would be new only *for Point-SAGA with a growing step*, see 3.2.
3. **For the theory:** one row at a time, no ridge: our rule is SPDHG with extrapolation `theta` (Section 1.3). One row and constant `theta > 1/2`: convergence is published.
4. "Independent draws have no delay" is true for the mean of the point only (Section 2.2): write it with this restriction.

## 1. The fitted own step
### 1.1 The formula
| source | what is printed | relation to `theta(y)` |
|---|---|---|
| Barclay, Griffiths, Higham 2000 [barclay2000theta] [r p2] | "Exponential fitting [6, 7], the technique whereby theta is chosen so that the numerical and exact solutions coincide when g(u) = lambda u ... leads to theta in [1/2, 1]"; they cite Lambert's book and Liniger (1969) | same definition; the formula is not written |
| Liniger, Willoughby 1970 [liniger1970efficient] | origin usually cited; **not read** (no open copy found) | cite as origin only |
| Miniati 2010 [ax1001_4794] [r p5], eq. (14), after Mott, Oran, van Leer 2000 [mott2000quasi] [2nd] | alpha-QSS: `alpha(x) = (1 - (1-e^-x)/x) / (1-e^-x)`, `x` = own rate of the equation times the step | **identical** (num) |
| Morii, Shima 2019 [ax1910_05567] [r p7], eq. (18); Karney 2005 [ax0501066] [r p23], eq. (69), after Chang, Cooper 1970 [chang1970practical] [2nd] | `((1-e^-g) - g e^-g) / ((1-e^-g) g)`, weight of the *old* slope; `g(w) = 1/w - 1/(exp(w)-1)`, in space instead of time | both `1 - theta` (num) |

Alpha-QSS even has our structure: each equation gets its own weight from its own rate. Our approximation `(3+y)/(6+y)` has the same value and slope at 0 and the same limit; it is
at most 0.090 away (num). We did not see it in print; it is too simple to claim.

### 1.2 Exact flows in stochastic optimization
- **Karampatziakis, Langford** [ax1011_1576]: Theorem 1 [r p3], gradient flow of one example; closed form for the squared loss, eq. (6) [r p3], and for the logistic loss [r p4].
  The ridge is applied afterwards by one proximal step [r p4]. No table: the method follows the flow of the drawn row, not of the mean.
- **Merkulov, Oseledets** [ax2004_08981]: one epoch of SGD is a first-order splitting scheme for the gradient flow [t p2]; each batch is integrated by an ODE solver, Alg. 1,
  closed form for least squares, Thm 1 [r p3]; softmax regression among the tests. No table.
- **SVAG** (Morin, Giselsson) [ax1903_09009] [r p2]: explicit step with weight `theta'/n` on the correction, SAG for `theta' = 1`, SAGA for `theta' = n`; our `theta` is
  `theta'/n`, constant.
- Implicit SGD (Toulis, Airoldi; [v3]) is `theta = 1` without a table. RandProx [ax2207_12891] [t p6] under-relaxes the dual update.

### 1.3 Our rule in the language of primal-dual methods (derived here, num)
One row at a time, no ridge, `v_i = 1`: GRIT is **exactly** Algorithm 1 of SPDHG with primal step `tau = eta`, extrapolation `theta`, and dual step
`sigma_i = 1/(n theta eta |x_i|^2)`. With `p_i = 1/n`: `tau sigma_i |x_i|^2 = p_i/theta`. What is known for these values:

| result | condition | does it cover `1/2 < theta < 1`? |
|---|---|---|
| SPDHG, convex case, Thm 4.3 [ax1706_04957] [r p7] | extrapolation 1, `tau sigma_i abs(x_i)^2 < p_i` | no: own step above the common step |
| SPDHG, strongly convex, Thm 6.1 [r p13] | extrapolation `theta < 1`, `tau sigma_i abs(x_i)^2 < p_i/theta` | the coupling is ours (limit case), but (29) forces `theta > 1 - p_i` |
| **one row (n = 1)**: Banert, Upadhyaya, Giselsson [ax2309_03998], Thm 2 [r p4] | `theta > 1/2`, `tau sigma abs(L)^2 < 4/(1+2 theta)` | **yes**: `1/theta < 4/(1+2 theta)` holds exactly when `theta > 1/2` |
| Upadhyaya 2026 [ax2604_06423] [abs] | `theta <= 1/2` with a smaller product (12/7 at 1/2, we would need 2) | no |

So the theta method on a gradient flow is the Chambolle-Pock method with `f = 0`, `L = I` and `sigma = 1/(theta tau)` (num). **Not found:** any theorem for several rows with
`theta` well below 1, or with a weight that changes from row to row and from visit to visit.

### 1.4 Rule B and the condition `(1 - theta) y <= 1`
- **The formula is in print** for advection, with the local Courant number `c` in the place of `y`. Weller et al. 2023 [weller2023adaptively] [r p9, p22 of the file]: the theta
  scheme is "stable and bounded when" `theta >= max(1 - 1/c, 0)`, eq. (26), one `theta` per face. Weller et al. 2024 [ax2406_08640] [r p11], eq. (36):
  `alpha = max(1/2, 1 - 1/c)`, **exactly rule B** (the sentence before it prints `<` for `>`); again in [ax2610_08166] [r p9]. Same reason: `(1-theta) c <= 1`.
- **One row, general convex loss** (*derived here, num*): the theta method is an explicit gradient step of length `(1-theta) eta`, then an implicit step of length `theta eta`;
  the condition says that the explicit step is at most `1/L`. Thms 1 and 2 of Banert et al. need no `L`, but **rule B for `y <= 2` is just outside them** (equality).
- **Several rows. Closest: SVAG, Thm 3.1** [ax1903_09009] [r p10] (independent draws, any constant weight), in our notation: `(2 + n(1-theta)) eta L < 1`, the same product but
  `n` times stricter (Thm 3.2, for gradients: same order in `n`, num). SPDHG, Thm 6.1: `theta > 1 - p_i`, again a factor `n`. Without this factor: not found.
- Rule A has `(1-theta) y < 1` for every `y`; rule B has equality from `y = 2` on; `(3+y)/(6+y)` only for `y <= 3` (num). Rule B is below rule A by at most 0.157, at `y = 2`.

## 2. The lag of a table with random permutations
### 2.1 What is printed
| source | content |
|---|---|
| Defazio's thesis [ax1510_02533], printed p. 91-93 [r p105-107] | observations by method. Permuted against independent: Finito "always faster"; SAGA "similar", "sometimes 50% slower or faster"; SAG "extremely slow, sometimes diverging". "Unfortunately, there is no general pattern". Thms 5.7, 5.8 [t p111-112]: for MISO the bound for permutations is no worse |
| Ying, Yuan, Sayed [ying2017variance] | Lemma 1 [r p2]: rows not yet visited hold a point drawn uniformly from the previous pass; SAGA is biased under permutations [r p3]; Thm 1 [r p4]: linear rate, step of order `nu/(delta^2 N)` |
| Prox-DFinito [ax2104_12112], Thms 1-3 [r p6] | step up to `2/L` for the damped scheme; rates per pass of gradient descent. Their `theta` is a damping between passes, not ours |
| Zhu, Heath, Mitra [ax2602_05304] [r p7] | SAG and SAGA as delayed gradient descent; the loss of a factor `tau` in the exponent "is unavoidable" for a constant delay `tau`. Upper bounds; no permutations |
| IAG [ax1506_02081], Thm 3.3 [r p8]; PIAG [ax1608_01713], Thm 3.9 [t p14]; cyclic SAGA [ax1810_11167], Thm 1 [t p3] | bounded delays, steps of order `1/(nL)` or smaller; no exact factor |
| Lee, Wright [ax1607_08320], Thm 3.3 [r p16] | coordinate descent on `delta I + (1-delta) 11'`, where all coordinates share one direction: a two-variable recurrence per epoch gives the factor `1 - 2 delta + 4 delta^2`. **Closest technique**, another method |
| Li, Sun, Dec 2026 [ax2612_09654] [abs]; Kim et al. [ax2505_23152] [abs]; [ax1803_08200] [r p3] | permuted coordinate descent has the worst-case order of independent draws; it is faster on some classes of quadratics |

Delay equations: `v3_prior_art_theorems.md`, Section 1. SPDHG or Point-SAGA with permutations: no analysis found.

### 2.2 The cap, by hand (derived here, num)
One direction shared by many rows, small own steps, `a = n eta lambda`, time in passes; `w` = coordinate, `m` = mean of the table. By Lemma 1 of Ying et al., the rows not yet
visited hold on average the value `m_0` of the start of the pass. Hence `m' = w - m_0` and `w' = -a m - theta a (w - m_0)`. For large `a`, `m = -theta (w - m_0)`, so
`m' = -m/theta`: **the factor per pass tends to `exp(-1/theta)`**. For `theta` = 0.5, 0.6, ..., 1 no step does better on a grid of `a` from 0.01 to 10,000 (num). **Below 1/2 it
is not a cap:** 0.012 at `theta = 0.3`, `a = 30`; limit 0.036. Independent draws: `m' = w - m`; with `theta = 1`, `w' = -a w`, no delay in `w` (only in the table).
- Simulation, 20,000 rows, `a = 30`: 0.376 for `theta = 1` (cap 0.368), 0.149 for `theta = 1/2` (cap 0.135). The fitted step therefore weakens the cap.
- **Restriction:** with independent draws and `theta = 1/2` the simulation gives 0.52, not the 0.11 of the mean equation. Our reading: a row is missed in a pass with probability
  `1/e` and keeps its old value; Song et al. [ax2102_13643] [r p9] call the growth limit `1 + 1/(n-1)` per draw "intrinsic" to such sampling.
- SAG (`theta` near 0): mean equation unstable for `a > 5.44` with permutations, stable for every `a` with independent draws. This may explain Defazio's observation.

## 3. The growing step without strong convexity
### 3.1 The two papers of the brief
- **Panahi, Chehreghani, Dubhashi 2020** [panahi2020accelerated] **[abs]: the full text could not be read** (no open copy found). MP-SAGA, "a slight modification" of Point-SAGA,
  has the rate `O(1/k)` "without strong convexity, but for smooth functions"; SP-SAGA is a simplification for sparse relations. Our rate is `1/T^2`, on the error of the table.
  **Unknown:** whether their step grows, on which quantity the rate holds, with which constants. To be read before the report compares.
- **Zhou, So, Cheng** [ax2005_12061], Alg. 3 [r p9]: the ridge is put in each row (`f_i = loss_i + (mu/2)|x|^2`). *Derived here (num):* their step is **exactly** "drift and ridge
  as one proximal step of length `g = 1/alpha`, then the row alone", with own step `g/(1+g mu)`; ours is `theta g`. Thm 3 [r p10]: factor `(1+mu/alpha)^(-2)` per visit; `alpha`
  solves a cubic. *Derived here (num):* for `L/mu` much larger than `n`, `g` is close to `1/sqrt(n mu L)`: **our limit of the step**, with `L` in place of our measured mean.

### 3.2 Rates 1/T^2, and what is new since
- **Tran-Dinh, Liu** [ax2003_01322]: randomized primal-dual method with changing parameters, Alg. 1 [r p7]. Thm 3.2 [r p8-9]: if every block is strongly convex, primal and dual
  objective errors are at most `C/(k/n + 2)^2`, independent draws, known constants. *Derived here:* applied to the dual of our problem (blocks = conjugates of the row losses,
  strongly convex because the losses are smooth; losses Lipschitz, true for softmax; a minimizer must exist), its dual error is **our objective** at an averaged point, without
  strong convexity. Two sequences and momentum: it is not Point-SAGA.
- **VRPDA^2** [ax2102_13643], Alg. 2 [r p8], Thm 2 [r p9]: rows by proximal steps, increasing weights; without a strongly convex regularizer the weight stops at `n/(2R')`.
- Aggregated gradients: `O(1/k)` [ax1910_05093, Thm 4, t p7]. SAGA with *decreasing* steps [ax2410_03760, abs]. Doubly stochastic PDHG: `O(1/K)` [ax2605_17883, abs].

## 4. The name
- **GRIT. Closest conflict:** "GRIT: Geometry-Aware PEFT with K-FAC Preconditioning ..." (1 Jan 2026) [ax2601_00231] [t p1], a training procedure for LoRA: a reader who searches
  "GRIT" and "optimizer" finds it first. Other uses, all [abs]: [ax2305_17589], [ax2402_09906] (GritLM), [ax2505_24843], [ax2505_15879], [ax2204_13653], [ax2207_09666],
  [ax2610_41629] (gradient *masking*), MGRIT [ax1906_06672]; the title query on arXiv returns 32 papers.
- **GRIST:** a tool that finds numerical bugs of deep-learning programs by back-propagation (2021) [yan2021exposing] [abs]; also a weather model. **To avoid.**
- **CRESCENDO:** a well-known jailbreak attack on language models [ax2404_01833] [abs], a network [ax1710_11176] [abs]; no optimizer, but found first. **To avoid.**
- **RIGS:** no acronym found in optimization; a common word in graphics; near "RigL", a sparse *training* method [ax1911_11134] [abs]. **Usable.**
- **TRIGS:** "Trojan Identification from Gradient-based Signatures" [ax2306_04877] [abs], security of networks; no optimizer. **Usable, but taken in machine learning.**
- **Proposal:** *RampSAGA* (a SAGA whose step ramps up): no result on arXiv or the web for RampSAGA, Ramp-SAGA, GrowSAGA. It says the origin and what is new.

## 5. Sentences for the report
**May be used**
1. Rule A: "The own step of a row is chosen by exponential fitting, a classical device for stiff differential equations (Liniger and Willoughby, 1970)." Rule B: "The weight
   max(1/2, 1 - 1/c) is used for the implicit part of advection schemes, with the Courant number c (Weller et al., 2024); here c is step times curvature."
2. "Following the exact flow of one example was proposed, without a table, by Karampatziakis and Langford (2011) and Merkulov and Oseledets (2020)."
3. "For one row and a constant weight above 1/2, convergence follows from Banert, Upadhyaya and Giselsson (2023, Theorem 2). For several rows, the published conditions we found
   become stricter as the number of rows grows (Morin and Giselsson, Theorem 3.1)."
4. "Applying the drift and the ridge first and then the row alone is the scheme of Zhou, So and Cheng (2020, Algorithm 3), up to the length of the own step."
5. "With a fresh permutation per pass, a weight theta between 1/2 and 1 and many rows sharing one direction, each with a small own step, the mean error shrinks by a factor
   exp(-1/theta) per pass at best." (with "a mean equation indicates that", not "we prove that")

**May not be used**
- "a new implicit rule", "a new weight" (A or B), "a new splitting", "the first method that follows the exact flow of each example"; "faster than MP-SAGA" (not read);
- "no row method reaches `1/T^2` on the objective without strong convexity"; "independent draws have no lag" without "on average";
- "proved" for the cap, or the cap for `theta < 1/2`; Figure 5 of [ax2406_06342] on SAGA with and without replacement, for either side: its text and its legend disagree [r p48].

## 6. Searches and limits (25 Dec 2026, evening)
- **arXiv API**, about 120 queries on titles and abstracts. No result for: "exponential integrator" + "stochastic gradient descent"; "theta method" + "gradient descent" or
  "gradient flow" in optimization; "stochastic proximal point" + "shuffling"; "finite-sum" + "increasing step sizes"; "SAGA" + "growing step". Read by title: "Point-SAGA" (5),
  "SPDHG" (9), "SAGA" since 2024 (23), "Chambolle-Pock" since 2024 (25 of 34). **Web**, 26 searches; **SciSpace**, 2.
- About 70 papers downloaded, 23 with at least one page read as an image. Not read in full: Liniger-Willoughby, Mott et al., Chang-Cooper, MP-SAGA. Sections 1.4 and 4 (names)
  were completed last, after a search of about ten minutes: older origins of rule B are likely, and no register of trademarks or packages was searched for the names.
- Derivations: reviewed by nobody. The identities marked (num) agree to 1e-10 on small examples, the mean equation of Section 2.2 with a simulation to about 3%. Not run: the
  transposition of Thm 3.2 of Tran-Dinh and Liu to our problem.
