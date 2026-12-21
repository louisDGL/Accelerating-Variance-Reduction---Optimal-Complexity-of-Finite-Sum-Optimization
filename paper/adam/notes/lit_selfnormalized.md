# Literature: self-normalized sums, Student's t, smooth functionals without Cramér (agent L3)

Status: v2 (2026-12-21, 16:45 CET; second agent L3, completing the unreviewed draft of the first, interrupted one).
Tags: **[R]** formula read on a rendered page of the source; **[T]** read on extracted text only; **[S]** secondary
(quoted by another paper, original not opened); **[M]** memory, unverified; **[own]** my computation (status given).
Notation: `S_N = X_1+...+X_N`, `V_N = (X_1^2+...+X_N^2)^(1/2)`, `W_N = S_N/V_N` (`W_N = 0` if `V_N = 0`),
`gamma = E(X-mu)^3/sigma^3`.

## S2/S3. Student's t and the self-normalized sum: one-term Edgeworth expansion of the distribution function

**Bloznelis, M. and Putter, H. (2002), "Second order and bootstrap approximation to Student's t statistic",
Teor. Veroyatn. Primen. 47(2) 374-381 (in English; transl. Theory Probab. Appl. 47 (2003) 300-307).** Opened:
mathnet.ru full text. [R] p. 375 (re-read by me):

> `H_N(x) = Phi(x) + kappa_3/(6 sqrt N) (2x^2+1) Phi'(x)`, `kappa_3 = E(X_1-mu)^3/sigma^3`, `Delta_N = sup_x |G_N(x) - H_N(x)|`,
> `G_N(x) = P{T_N <= x}`, `T_N = sqrt(N) (Xbar_N - mu)/sigma_N`, `sigma_N^2 = N^-1 sum (X_i - Xbar_N)^2`.
> "The minimal smoothness condition which allows one to prove the validity of one-term Edgeworth expansion, i.e., to
> prove the bound `Delta_N = o(N^-1/2)`, is that F is nonlattice."
> **Theorem 1.1.** Assume that `E|X_1|^3 < inf` and the distribution of `X_1` is nonlattice. Then `Delta_N = o(N^-1/2)`.
> **Remark.** If `mu = 0`, Theorem 1.1 remains valid for the self-normalized sum `T~_N = (X_1+...+X_N)/(X_1^2+...+X_N^2)^(1/2)`.

WARNING: the paper proves sufficiency only. "Non-lattice is necessary" is a sentence of the introduction, not a
theorem; necessity is visible on examples (two-point laws: `W_N` is a monotone function of a binomial count, atoms of
order `N^-1/2`; the three-point law of Götze-van Zwet below). Do not write "if and only if (Bloznelis-Putter)".

Same page, their account of **Hall (1987)** [S]: k-term Edgeworth expansion for t with remainder `o(N^-k/2)` if
`E|X_1|^(k+2) < inf` and F is nonsingular (Hall, P., Ann. Probab. 15 (1987) 920-931; not opened). Also [S]: Slavova
(1985) Berry-Esseen `O(N^-1/2)` for t under `E|X|^3 < inf`; Bentkus-Götze (1996) `sup_x |G_N(x)-Phi(x)| <= c N^-1/2 beta_3/sigma^3`.

**Hall, P. and Wang, Q. (2004), "Exact convergence rate and leading term in central limit theorem for Student's t
statistic", Ann. Probab. 32, 1419-1437 (arXiv:math/0410148).** `T = sum X_i / {sum X_i^2 - n^-1 (sum X_i)^2}^(1/2)`.
[T] p. 3, Thm 2.1: X in the domain of attraction of the normal law, `E X = 0`: `sup_x |P(T <= x) - {Phi(x) + L_n(x)}|
= o(delta_n) + O(n^-1/2)`. [R] p. 4, Thm 2.2, (2.6): if moreover `E|X|^3 < inf`, `E X^2 = 1`, `E X^3 = gamma`, then
`sup_x |n^(1/2) L_n(x) - (1/6) gamma (2x^2+1) phi(x)| -> 0`; (2.7): the `n^-1/2` term "may be replaced by `n^-1` if
Cramér's condition is satisfied".

**Lattice summands.** Götze, F. and van Zwet, W. R., "An expansion for a discrete non-lattice distribution",
arXiv:2103.12018 (manuscript of 2005, posted 2021). [R] p. 3 (re-read by me), model (1.3)-(1.4):
`P(X=-1) = P(X=0) = P(X=1) = 1/3`, `W_N = S_N/V_N` (0 if `V_N = 0`). For `w >= 0`, `Psi_N(w) = Phi(w) + N^-1/2 Lambda_N(w)`,
`Lambda_N(w) = -(3/2)^(1/2) phi(w) sum_{0<=n<=N} 3 (pi N)^-1/2 exp(-(9/N)(n-N/3)^2) (frac(w sqrt(2n)) - 1/2)`,
`Psi_N(-w) = 1 - Psi_N(w-)`. **Theorem 1.1**: `P(W_N = 0) ~ (3/(4 pi N))^(1/2)`, `P(W_N = w) = O(1/N)` for `w != 0`,
`sup_w |F_N(w) - Psi_N(w)| = O(1/N)`; Theorem 1.2 (p. 4, [T]): `sup_w |F_N(w) - Phi(w)| >= c/sqrt(N)` for N divisible
by 3. So for this SYMMETRIC lattice law the distribution function has no expansion `Phi + o(N^-1/2)`: an atom of order
`N^-1/2` at 0 and a sawtooth (continuity-correction) term of order `N^-1/2`.

## S2'. The MEAN `E[S_N/V_N]`: what the lattice obstruction implies (priority (a))

**What Götze-van Zwet imply for the mean: nothing.** Their law is symmetric, so `E W_N = 0` exactly for every N.
More generally, for a mean the two obstructions disappear at order `N^-1/2`: the atom sits at `w = 0` and contributes
`0 * P(W_N = 0)`; the sawtooth term contributes `-N^-1/2 int Lambda_N(w) dw`, and `phi(w)(frac(w sqrt(2n)) - 1/2)`
integrates to `O(n^-1/2)` (a periodic mean-zero function of period `n^-1/2` against a smooth weight), hence
`O(N^-1)` in total [own, derived]. Conversely a uniform bound `sup|F_N - Psi_N| = O(1/N)` does not by itself give the
mean to `O(1/N)` (one needs tails: `|W_N| <= sqrt(N)` only gives `O(N^-1/2)`); the mean must be treated directly.

**The mean has a regular expansion for every law with enough moments, lattice or not** [own, derived; the standard
"delta method for moments", no Edgeworth expansion, no Cramér condition]. Write `W_N = sqrt(N) H(Zbar)` with
`Z = (X, X^2)`, `H(a, b) = a b^(-1/2)`, `E X = 0`, `E X^2 = sigma^2`. Taylor-expand H around `(0, sigma^2)` on the
event `{V_N^2 >= N sigma^2/2}`; off it use `|W_N| <= sqrt(N)` and the lower-tail bound for sums of non-negative
variables, `P(V_N^2 < N sigma^2/2) <= exp(-N sigma^4/(8 E X^4))`. Only terms with exactly one derivative in `a` survive
(H is linear in a and vanishes at a = 0); with the central moments of `Zbar`:

    E W_N = -gamma/(2 sqrt N) + a_2 N^(-3/2) + O(N^(-5/2)),
    a_2 = (3/8) sigma^-5 (E X^5 - 2 sigma^2 E X^3) - (15/16) sigma^-7 E X^3 (E X^4 - sigma^4).

The leading term equals the mean of Bloznelis-Putter's `H_N`: `-kappa_3/(6 sqrt N) int (2x^2+1) phi = -kappa_3/(2 sqrt N)`.

**Exact check on skewed lattice laws** [own, numerical, exact sums over the multinomial counts in double precision;
script `/tmp/adam-study/L3/scripts/mean_sn_vn.py`, not in the repository]:

| law | gamma | `sqrt(N) E W_N` at N = 10 / 100 / 1000 / last N | `N^1.5 (E W_N + gamma/(2 sqrt N))` at N = 100 / 1000 / last N | `a_2` (formula) |
|---|---|---|---|---|
| A: `B - 0.2`, `B ~ Bernoulli(0.2)` (two points) | 1.5 | -0.983 / -0.7698 / -0.75191 / -0.750019 (N = 1e5) | -1.977 / -1.9060 / -1.89840 (N = 1e5) | -1.898438 |
| B: `{-1, 0, 2}` w.p. `(0.4, 0.4, 0.2)` | 0.912871 | -0.511 / -0.4619 / -0.45698 / -0.456616 (N = 3000) | -0.549 / -0.5428 / -0.54227 (N = 3000) | -0.542016 |

So `sqrt(N) E W_N -> -gamma/2` for both lattice laws, and the next coefficient converges monotonically to the formal
delta-method value (no oscillation in N, no lattice term at orders `N^-1/2` and `N^-3/2`). The zero `G*_N` of
`G -> E[sum(G+X_i)/(sum(G+X_i)^2)^(1/2)]` (law A): `N G*_N` = 0.4618, 0.3085, 0.30081, 0.300081 at N = 10, 100, 1000,
10^4, against `E X^3/(2 sigma^2) = 0.3`: the equal-weight analogue of H3 (`c = 1/N`) holds for this lattice law.

## S1. Smooth functions of normalized sums without Cramér

**Götze, F. and Hipp, C. (1978), "Asymptotic expansions in the central limit theorem under moment conditions",
Z. Wahrsch. verw. Gebiete 42, 67-87, DOI 10.1007/BF00534208.** Full text not opened (Springer login). Abstract
[T, publisher's abstract page, formulas in its markup], verbatim up to notation:
> Let `X_1, X_2, ...` be independent k-dimensional random vectors with mean 0, covariance matrix I, and finite
> absolute moments of order `s >= 3`. Let `s_0` be the integral part of s, `Psi` the formal Edgeworth expansion of
> `S_n = n^-1/2 sum_{j<=n} X_j` of length `s_0 - 2`, and `Q_n` the distribution of `S_n`. Under a Lindeberg type
> condition: (i) `int f d(Q_n - Psi) = o(n^-(s_0-2)/2)` for smooth functions f; (ii) `int ||x||^r d(Q_n - Psi) =
> o(n^-(s-2)/2) + O(n^-(r+k)/2)` for `0 <= r <= s` [printed "0≦r≧s"]; (iii) `int ||x||^s 1{||x|| > ((s-2) log n)^1/2} dQ_n
> = o(n^-(s-2)/2)`. We do not assume that the distributions are lattice or satisfy a Cramér condition; hence the
> results hold also for discrete nonlattice distributions.

The main statement is located as "Theorem 3.6, p. 71" by He and Cheng (arXiv:2609.06358, [T] p. 25 of the PDF), who
add that it concerns FIXED smooth test functions and does not give remainders uniform over indicators or
n-dependent ramps. Not verified: the exact smoothness class of f (number of derivatives, growth). [M, unverified]:
`s_0 - 2` or `s_0 - 1` derivatives of polynomial growth. So for one correction term (`s = 3` gives a remainder
`o(n^-1/2)`, `s = 4` gives `o(n^-1)`): first term `n^-1/2 P_1(-Phi : {chi_3})`, i.e. for `k = 1`, `E f(S_n) = E f(Z) +
(E X^3/(6 sqrt n)) E f'''(Z) + o(n^-1/2)`, independent of the dimension in form; dimension enters the constants.
Item (ii) is the published precedent of "thin singular set": `||x||^r` is singular only at the origin and the
singularity costs only `O(n^-(r+k)/2)` in dimension k, lattice laws included.

**Hipp, C. (1977), "Edgeworth expansions for integrals of smooth functions", Ann. Probab. 5, 1004-1011.** Not
opened (Project Euclid refused automated download). [S, search-engine summary of the abstract only]: remainder
`o(n^-1)` for f with bounded uniformly continuous derivatives of order 4; valid for purely discrete nonlattice laws.

**Barbour, A. D. (1986), "Asymptotic expansions based on smooth functions in the central limit theorem", PTRF 72,
289-303, DOI 10.1007/BF00699108.** Abstract [T]: "Stein's method is used to derive asymptotic expansions for
expectations of smooth functions of sums of independent random variables, together with Lyapounov estimates of the
error in the approximation." (Independent, not identically distributed: explicit in the weights; statement not read.)

**Bhattacharya-Rao (book).** Not opened. The project already recovered Theorems 20.6 (non-i.i.d., uniform Cramér,
bounded Borel f, error `M_s'(f) delta_1(n) + c omegabar_f(2 e^-dn : Phi)`) and 20.8 (strongly nonlattice, one term)
from papers quoting them, and Breuillard (2005) Thm 3.2 (C^k functions with L^1 derivative norms, Diophantine laws)
through Weber's survey: see `bibliography/bias_law_literature_1.md` Section 7 and `_2.md` Sections 1-2 ([S]).
None of these is a "smooth f, lattice allowed" theorem except Götze-Hipp.

**Comparison with the project's own Lemma test** (`theory/bias_law/proofs/p_fourier.tex`, `lem:test`): for `X` in the
class `X(eps)` and `f in C_c^inf`, `|E f(x+X) - int f(x+y) psi_eps(y) dy| <= C(eps^3 ||f||_L1 + sum_{j != 0} sup_{Q_j}
|f^|) <= C_m(eps^3 ||f||_L1 + eps^m ||D^m f||_L1)` for every `m > N`. Differences with Götze-Hipp: (1) explicit and
quantitative in f (L^1 norms of `D^m f`, `m > N`), hence usable for f depending on n or with a cut-off near a
singular set, which Götze-Hipp's `o(.)` for fixed f is not; (2) the lattice is handled by the dual-lattice cells
`Q_j` (Poisson summation), like Breuillard's L^1 version but without his Diophantine condition; (3) it needs more
derivatives (`m > N`, dimension-dependent) and compactly supported f. My reading: no published statement found that
covers lem:test as stated; Götze-Hipp (i) is the qualitative ancestor for fixed smooth f.

## S4. Weighted sums

- **Götze, Naumov, Ulyanov (2015), "Asymptotic analysis of symmetric functions", arXiv:1502.06267**, (3.2) [R] p. 13:
  for `sum_k eps_k X_k` with `sum eps_k^2 = 1`, X_k i.i.d., `E X^2 = 1`, `beta_3 = E X^3`, `beta_4 = E X^4`:
  `E exp(it sum eps_k X_k) = E e^(itG) + (eps^3/6)(it)^3 e^(-t^2/2) beta_3 + R_4`, `|R_4| <= C |t|^4 sum eps_k^4`, with
  `eps^3 = sum eps_k^3`. No Cramér, uniform in the weights. Integrating against `f^` [own, derived]:
  `E f(sum eps_k X_k) = E f(G) + (beta_3 sum eps_k^3/6) E f'''(G) + O(sum eps_k^4 int |t|^4 |f^(t)| dt)`.
- **Decrouez, G. and Hall, P. (2013), "Normal approximation and smoothness for sums of means of lattice-valued
  random variables", Bernoulli 19, 1268-1293 (arXiv:1309.7752).** Theorem 1 [T] p. 5: `S = sum_j Xbar_j`, k
  independent means of `n_j` lattice variables (span `e_j`), `E|X|^3 < inf`, `min liminf n_j/n > 0`,
  `rho_{j1 j2} = (e_{j2} n_{j1})/(e_{j1} n_{j2})`. (i) If for some pair `n^1/2 |sin(l rho pi)| -> inf` for every integer
  `l >= 1` (e.g. rho tends to an irrational), the one-term Edgeworth expansion of the distribution function holds
  uniformly; (ii) if every rho is a fixed rational and the lattice centres can be taken equal, it fails (a
  discontinuous term of size `n^-1/2` is missing). Relevance [my reading, by analogy: they vary sample sizes, not
  weights]: in `m = sum_k w_k xi_k` the span ratios are `beta1^(j-k)`, fixed and rational for `beta1 = 0.9`; so the
  DISTRIBUTION of m (what signum, `beta2 = 0`, sees) keeps lattice terms of the order of the skewness term, for every
  `beta1`. This concerns distribution functions, not the mean of `m/sqrt(v)`.
- **Self-normalized, non-identically weighted.** If `beta2 = beta1^2`, then `u_k = w_k^2 (1+beta1)/(1-beta1)` and
  `m/sqrt(v) = ((1-beta1)/(1+beta1))^(1/2) sum Y_k/(sum Y_k^2)^(1/2)` with `Y_k = w_k g_k` independent, not identically
  distributed [own, exact]: Adam at `beta2 = beta1^2` is a constant times the CLASSICAL self-normalized sum of
  independent summands. But `max_k w_k^2/sum_k w_k^2 = 1 - beta1^2`: the Feller negligibility condition holds only as
  `beta1 -> 1`, so the non-i.i.d. self-normalized limit theorems (leads not opened: Bentkus-Bloznelis-Götze 1996 for
  Student's t in the non-i.i.d. case; Jing-Shao-Wang 2003; Shao-Wang 2013 survey) need `beta1 -> 1`; for fixed
  betas the only CLT is in the batch size b.
- Bhattacharya-Rao Thm 20.6 (independent, uniform Cramér) [S, see S1]; Barbour 1986 (Lyapunov errors, smooth f) [T
  abstract]. Not found: an expansion uniform in the weights for lattice summands and non-smooth f, or for a
  self-normalized sum with DIFFERENT weights in numerator and denominator (Adam with `beta2 != beta1^2`).

## S5. Exact formulas for Gaussian sequences with geometric weights

Nothing exact found for `E[m/sqrt(v)]` (queries below). What exists:
- The law of `v` is a positively weighted infinite sum of `chi^2_1` variables, `v/sigma^2 = sum_k u_k Z_k^2` at G = 0
  (a perpetuity, `v = beta2 v' + (1-beta2) g^2` in law). Statistical process control uses it as the EWMS/EWMV
  statistic of MacGregor and Harris (1993) [S, named by the next item] and approximates its law: Huwang et al. 2009,
  "On the exponentially weighted moving variance", Naval Res. Logistics 56(7) 659-668 [S, search-engine summary of the
  RePEc record]: normal approximation of the logarithm of the weighted sum of chi-squares. Bodenham, D. A. and
  Adams, N. M., "A comparison of efficient approximations for a weighted sum of chi-squared random variables", Stat.
  Comput. (DOI 10.1007/s11222-015-9583-4), abstract [T]: "there is no known closed-form solution" for the cdf of a
  positively weighted sum of N i.i.d. chi-squared variables; four approximations compared (Satterthwaite-Welch gamma
  and Solomon-Stephens named in the search summary [S]). None gives `E[m/sqrt(v)]`.
- Closed forms [own, derived; standard calculus, Gaussian `g_k = G + xi_k` i.i.d. `N(G, sigma^2)`, eps = 0]:
  `E exp(-lambda v) = prod_k (1+2 lambda sigma^2 u_k)^(-1/2) exp(-lambda u_k G^2/(1+2 lambda sigma^2 u_k))`; at G = 0 this is
  `(-2 lambda sigma^2 (1-beta2); beta2)_inf^(-1/2)` with `(a; q)_inf = prod_{k>=0} (1 - a q^k)`. Cumulants of `v/sigma^2` at G = 0:
  `kappa_r = 2^(r-1) (r-1)! sum_k u_k^r = 2^(r-1) (r-1)! (1-beta2)^r/(1-beta2^r)`. Slope of the mean field at G = 0 (from H9):
  `phi'(0) = sigma^-1 pi^-1/2 int_0^inf s^-1/2 [sum_j w_j/(1+2 s u_j)] prod_k (1+2 s u_k)^-1/2 ds`. Checks: `beta1 = beta2 = 0`
  gives `2/(sigma sqrt(2 pi))` (derivative of `E sign(G+xi)`); `beta2 -> 0` with `beta1 > 0` diverges (`E[m/|g_0|] = inf`
  for a density positive at 0), consistent with the bound of H10 needing `beta1^2 < beta2`.
- Leads checked and found NOT applicable: Chhaibi, arXiv:1406.5695 (q-deformed Dufresne identity: Mellin transform of
  a Poissonian exponential functional, law = inverse q-gamma; a functional of a random walk, not of Gaussian squares)
  [T abstract]; Bertoin-Yor 2005 survey of exponential functionals (math/0511265) [T, first page only].

## Sources opened

| Source | What was checked | Rendered |
|---|---|---|
| Bloznelis-Putter 2002 TVP 47(2) (mathnet.ru) | Thm 1.1, Remark, def. of H_N, account of Hall 1987 | p. 375 yes (re-read) |
| Hall-Wang 2004 (arXiv math/0410148) | Thm 2.2, (2.6), (2.7); Thm 2.1 on text | p. 4 yes (re-read) |
| Götze-van Zwet arXiv:2103.12018 | model (1.3)-(1.6), Thm 1.1; Thm 1.2 on text | p. 3 yes (re-read) |
| Beckedorf-Rohde arXiv:2207.14402 | Thm 1.1: symmetric X only, non-singular law, non-uniform bounds | text only |
| Slavova CWI MS-R8608 | abstract | text |

## Could not open
Hall 1987 (Project Euclid: bot wall); Götze-Hipp 1978, Barbour 1986 (Springer login); Johnson 1978 (JSTOR);
Bhattacharya-Rao book.
