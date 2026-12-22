# Literature: self-normalized sums, Student's t, smooth functionals without Cramér (agent L3)

Status: v3 (2026-12-22, third agent L3; v1-v2 by two interrupted agents on 2026-12-21). Every [R] item below was read
or re-read on a rendered page on 2026-12-22. Not yet reviewed by an independent agent.
Tags: **[R]** formula read on a rendered page of the source; **[T]** extracted text only; **[S]** secondary (quoted by
another source, original not opened); **[own]** my computation, with its status. Notation: `S_N = X_1+...+X_N`,
`V_N = (X_1^2+...+X_N^2)^(1/2)`, `W_N = S_N/V_N` (0 if `V_N = 0`), `gamma = E(X-mu)^3/sigma^3`.

**Summary.** S1: Götze-Hipp 1978 Thm 3.6 (one correction term needs only `f in C^1`, no Cramér, lattice allowed, `o(.)`
for fixed f) and Barbour 1986 (dimension one, explicit Lyapunov error, weights allowed). S2: the mean of t is
`-gamma/(2 sqrt n) + O(n^-3/2)` (Gerlovina-Hubbard 2021, formal cumulant expansion; our delta-method derivation and
exact lattice sums agree, next coefficient included). S3: one-term expansion of the distribution of t holds for
non-lattice laws (Bloznelis-Putter 2002, sufficiency only) and fails for the lattice laws examined. S4: Barbour 1986,
Götze-Naumov-Ulyanov 2015, Decrouez-Hall 2013. S5: nothing exact published for `E[m/sqrt(v)]`. Assessment (mine):
H3 follows from the delta method (lattice and b = 1 included) and its first correction matches N1's exact values;
H2 for Cramér noise and finite memory follows from Bhattacharya-Rao Cor. 20.5 via convex level sets; H4 needs the
codimension method of paper II (Prop. `prop:field`), not a published theorem.

## S2/S3. Student's t and W_N: one-term Edgeworth expansion of the distribution function

**Bloznelis, M. and Putter, H. (2002), "Second order and bootstrap approximation to Student's t statistic",
Teor. Veroyatn. Primen. 47(2) 374-381 (in English).** mathnet.ru full text, [R] p. 375:
> `H_N(x) = Phi(x) + kappa_3/(6 sqrt N) (2x^2+1) Phi'(x)`, `kappa_3 = E(X_1-mu)^3/sigma^3`, `Delta_N = sup_x |G_N(x) - H_N(x)|`,
> `G_N(x) = P{T_N <= x}`, `T_N = sqrt(N)(Xbar_N - mu)/sigma_N`, `sigma_N^2 = N^-1 sum (X_i - Xbar_N)^2`. "The minimal
> smoothness condition which allows one to prove the validity of one-term Edgeworth expansion, i.e., to prove the bound
> `Delta_N = o(N^-1/2)`, is that F is nonlattice." **Theorem 1.1.** Assume that `E|X_1|^3 < inf` and the distribution
> of `X_1` is nonlattice. Then `Delta_N = o(N^-1/2)`. **Remark.** If `mu = 0`, Theorem 1.1 remains valid for the
> self-normalized sum `(X_1+...+X_N)/(X_1^2+...+X_N^2)^(1/2)`.

WARNING: sufficiency only. "Non-lattice is necessary" is a sentence of the introduction, not a theorem; do not write
"if and only if (Bloznelis-Putter)". Failure is visible on examples: for every two-point law `W_N` is a function of a
binomial count, with atoms of order `N^-1/2` [own, elementary]; the three-point law of Götze-van Zwet below.
Same page, their account of **Hall (1987)** [S]: k-term expansion for t with remainder `o(N^-k/2)` if `E|X_1|^(k+2) <
inf` and F nonsingular (Ann. Probab. 15, 920-931; not opened); Slavova (1985) Berry-Esseen under `E|X|^3 < inf` [S];
Bentkus-Götze (1996) `sup_x |G_N(x)-Phi(x)| <= c N^-1/2 beta_3/sigma^3` [S].

**Hall, P. and Wang, Q. (2004), Ann. Probab. 32, 1419-1437 (arXiv:math/0410148).** `T = sum X_i/{sum X_i^2 -
n^-1(sum X_i)^2}^(1/2)`. [R] p. 4, Thm 2.2, (2.6): X in the domain of attraction of the normal law, `E X = 0`, and if
`E|X|^3 < inf`, `E X^2 = 1`, `E X^3 = gamma`, then `sup_x |n^(1/2) L_n(x) - (1/6) gamma (2x^2+1) phi(x)| -> 0` (`L_n` the
leading term of Thm 2.1, [T] p. 3); (2.7): the `n^-1/2` in the rate "may be replaced by `n^-1` if Cramér's condition is
satisfied".

**Lattice summands: Götze, F. and van Zwet, W. R., "An expansion for a discrete non-lattice distribution",
arXiv:2103.12018 (manuscript of 2005).** [R] p. 3: `P(X=-1) = P(X=0) = P(X=1) = 1/3`; their `T_N` = number of non-zero
`X_i`, `S_N` = number of `+1`, `D_N = 2S_N - T_N` (the sum), `W_N = D_N/sqrt(T_N)` (0 if `T_N = 0`); "Obviously W_N has
expected value `E W_N = 0` and variance 1". For `w >= 0`, `Psi_N(w) = Phi(w) + N^-1/2 Lambda_N(w)`,
`Lambda_N(w) = -(3/2)^(1/2) phi(w) sum_{0<=n<=N} 3(pi N)^-1/2 exp(-(9/N)(n-N/3)^2)(frac(w sqrt(2n)) - 1/2)`,
`Psi_N(-w) = 1 - Psi_N(w-)`. **Theorem 1.1**: `P(W_N = 0) ~ (3/(4 pi N))^(1/2)`, `P(W_N = w) = O(1/N)` for `w != 0`,
`sup_w |F_N(w) - Psi_N(w)| = O(1/N)`. **Theorem 1.2** ([R] p. 4): for N divisible by 3,
`sup_{w>0} |F_N(w) - Phi(w)| >= sup_{w>=1} N^-1/2 |lambda_N(w)| + O(N^-1 (log N)^5) > c/sqrt(N)`, c absolute. So for this
symmetric lattice law the distribution function has no expansion `Phi + o(N^-1/2)`, and not only because of the atom
of order `N^-1/2` at 0: the sawtooth (continuity-correction) term is of order `N^-1/2` on `w > 0` too, although the
law of `W_N` is not lattice (their title).
No general theorem on t for all lattice laws was found.

## S2'. The MEAN `E[W_N]` and `E[t]`, lattice laws included

**What Götze-van Zwet imply for the mean: nothing** (symmetric law, `E W_N = 0`). In general the atom at `w = 0`
contributes nothing to a mean, and the sawtooth term contributes `-N^-1/2 int Lambda_N`, where
`int phi(w)(frac(w sqrt(2n)) - 1/2) dw = O(n^-1/2)`, hence `O(N^-1)` [own, derived]. A bound `sup|F_N - Psi_N| = O(1/N)`
alone does not give the mean to `O(1/N)` (tails: `|W_N| <= sqrt(N)`); the mean must be treated directly.

**Delta method for moments** [own, derived; no Edgeworth expansion, no Cramér condition; remainder bounded by the
standard argument, details not written]. `W_N = sqrt(N) H(Abar, Bbar)`, `H(a, b) = a (s+b)^(-1/2)`, `s = sigma^2`,
`A = X`, `B = X^2 - s`, `E X = 0`. Expand on `{V_N^2 >= Ns/2}`; off it use `|W_N| <= sqrt(N)` and
`P(V_N^2 < Ns/2) <= exp(-N s^2/(8 E X^4))` (lower tail of a sum of non-negative variables, see H3 below). With the
exact moments `E[AB] = E X^3/N`, `E[AB^2] = (E X^5 - 2s E X^3)/N^2`, `E[AB^3] = 3 E X^3 (E X^4 - s^2)/N^2 + O(N^-3)`,
`E[AB^4] = O(N^-3)` (re-derived by hand in v3):

    E W_N = -gamma/(2 sqrt N) + a_2 N^(-3/2) + O(N^(-5/2)),
    a_2 = (3/8) sigma^-5 (E X^5 - 2 sigma^2 E X^3) - (15/16) sigma^-7 E X^3 (E X^4 - sigma^4).

The leading term is the mean of Bloznelis-Putter's `H_N`: `-(kappa_3/(6 sqrt N)) int (2x^2+1) phi = -kappa_3/(2 sqrt N)`.

**Published form (the "skewness bias of t" asked for under Johnson 1978).** Gerlovina, I. and Hubbard, A. E., "General
order adjusted Edgeworth expansions for generalized t-tests", arXiv:2105.07406 (2021), [R] pp. 9-11: cumulants of
`theta = sqrt(n) Xbar/s` (true mean 0, central moments `mu_j`) are `kappa_{theta,j} = n^(-(j-2)/2)(k_{j,1} + n^-1 k_{j,2} +
n^-2 k_{j,3} + ...)`; for the one-sample statistic with `s^2 = A + B(Xbar_s - Xbar^2)`: `k_{1,2} = -B mu_3/(2A^(3/2))`,
`k_{1,3} = -[6(8 mu_2 mu_3 - mu_5) A B^2 - 15(mu_2^2 mu_3 - mu_3 mu_4) B^3 - 8 A^2 B mu_3]/(16 A^(7/2))`,
`k_{3,1} = -(3B mu_2 - A) mu_3/A^(5/2)`; Table 1: biased variance `n^-1 sum (X_i - Xbar)^2` is `A = sigma^2`, `B = 1`;
unbiased is `A = C sigma^2`, `B = C`, `C = n/(n-1)`. Hence `E t = -lambda_3/(2 sqrt n) + k_{1,3} n^(-3/2) + ...`,
`lambda_3 = kappa_3/sigma^3` (a formal cumulant expansion; they refer to Hall's book). Cross-check [own, derived]:
`t_b = W_N(1 - W_N^2/N)^(-1/2)` exactly, so `E t_b - E W_N = E[W_N^3]/(2N) + O(N^-5/2) = -(7/4) lambda_3 N^(-3/2)` (with
`kappa_3(W_N) ~ -2 lambda_3/sqrt(N)` from `k_{3,1}`), and indeed `k_{1,3}(sigma^2, 1) - a_2 = -(7/4) lambda_3`.
Johnson (1978) itself was not opened.

**Exact sums on skewed lattice laws** [own, numerical: exact sums over multinomial counts in double precision; script
`/tmp/adam-study/L3/scripts/mean_sn_vn.py`, outside the repository; its printed output matches the table]:

| law | gamma | `sqrt(N) E W_N` at N = 10 / 100 / 1000 / last N | `N^1.5 (E W_N + gamma/(2 sqrt N))` at N = 100 / 1000 / last N | `a_2` |
|---|---|---|---|---|
| A: `B - 0.2`, `B ~ Bernoulli(0.2)` | 1.5 | -0.983 / -0.7698 / -0.75191 / -0.750019 (N = 1e5) | -1.977 / -1.9060 / -1.89840 (N = 1e5) | -1.898438 |
| B: `{-1,0,2}` w.p. `(0.4,0.4,0.2)` | 0.912871 | -0.511 / -0.4619 / -0.45698 / -0.456616 (N = 3000) | -0.549 / -0.5428 / -0.54227 (N = 3000) | -0.542016 |

`sqrt(N) E W_N -> -gamma/2` and the next coefficient tends to `a_2` (monotonically from N = 20 on): no lattice term
at orders `N^-1/2`, `N^-3/2`. Zero `G*_N` of `G -> E[sum(G+X_i)/(sum(G+X_i)^2)^(1/2)]` for law A: `N G*_N` = 0.4618,
0.3085, 0.30081, 0.300081 at N = 10, 100, 1000, 10^4, against `E X^3/(2 sigma^2) = 0.3` (equal-weight H3, `c = 1/N`).

## S1. Smooth functions of normalized sums without Cramér

**Götze, F. and Hipp, C. (1978), "Asymptotic expansions in the central limit theorem under moment conditions",
Z. Wahrsch. verw. Gebiete 42, 67-87, DOI 10.1007/BF00534208.** Publisher PDF, [R] pp. 68-73. Setting (p. 70):
independent k-dimensional `X_j`, mean 0, covariance I, `rho_sj < inf` for some `s >= 3`; `s_0` = integral part of s;
`S_n = n^-1/2 sum X_j` with law `Q_n`; `Psi = sum_{m=0}^{s_0-2} n^-m/2 P_m(-Phi : {chi_nu})` (p. 68);
`M_r(f) = sup (1+||x||^r)^-1 |f(x)|`; `Lambda_ns` a Lindeberg-type quantity which tends to 0 for i.i.d. summands
("In the identically distributed case (3.7), (3.11) and (3.12) follow from (1.2)", p. 72).
> **(3.6) Theorem** (p. 71). Let `f: R^k -> R`. Assume (i) `M_s(f) < inf`, (ii) `f in C^(s_0-2)(R^k)`, (iii) for
> `|alpha| <= s_0 - 2` and some `p in N`, `M_p(D^alpha f) < inf`. If (3.7) `lim_n Lambda_ns = 0` then (3.8)
> `int f d(Q_n - Psi) = o(n^-(s_0-2)/2)`. (Remark 3.9: (iii) is needed only for `|alpha| = s_0 - 2`.)
> **(3.13)** (p. 72), f Borel, `M_2p(f) < inf`: error `c(p) M_2p(f) Lambda_ns n^-(s-2)/2 + c(p) w*_g(rho_3 n^-1/2 : |Psi'|_2p)`
> (`w*_g`: averaged oscillation of `f/(1+||x||^2p)` at scale `rho_3 n^-1/2`). **(3.17)** (p. 73), `f in C^r` with a Hölder-type
> condition of order `sigma > -1` on shifts of `D^r f`: error `c[M_s(f)+w(f)] Lambda_ns n^-(s-2)/2 + c w(f) rho_3^(r+k+sigma) n^-(r+k+sigma)/2`.
> **(3.20) Theorem** (p. 73). If `0 <= r <= s`: `|int ||x||^r d(Q_n - Psi)| <= c Lambda_ns n^-(s-2)/2 + c rho_3^(r+k) n^-(r+k)/2`.
Consequences. One correction term (`s = 3`) needs only `f in C^1` with `f, f'` of polynomial growth:
`E f(S_n) = E f(Z) + n^-1/2 int f dP_1 + o(n^-1/2)`, lattice laws included (p. 68: without Cramér "(1.4) will not hold
in general. It is, however, well known that the asymptotic expansion for Q_n is valid in the sense that (1.6)"); for
k = 1, `int f dP_1 = (E X^3/6) E[f(Z) He_3(Z)]`. The remainder is `o(.)` for FIXED f, not explicit (He and Cheng,
arXiv:2609.06358, p. 25 [T], make the same point). 3.13 is useless at order `n^-1/2` for a bounded f with a jump (its
oscillation term is `O(n^-1/2)`). 3.20 is the published precedent of a thin singular set: the point singularity of
`||x||^r` costs `O(n^-(r+k)/2)`, no Cramér. The Adam map F of H2 (bounded, 0-homogeneous, discontinuous at 0) fits none
of 3.6, 3.17 (not continuous; mixed derivatives of order k not integrable at 0), 3.20.
Hipp (1977), Ann. Probab. 5, 1004-1011: not opened; described by Götze-Hipp p. 69 [R] as the case "k = 1, s = 4, and f
having a bounded uniformly continuous derivative of order 4".

**Barbour, A. D. (1986), "Asymptotic expansions based on smooth functions in the central limit theorem", PTRF 72,
289-303, DOI 10.1007/BF00699108.** Publisher PDF, [R] pp. 293-294. Real independent `X_1..X_N`, mean 0, `sum E X_i^2 = 1`,
`W = sum X_i`, `L(g; p, alpha) = sup_{x != y} |g(x)-g(y)|/(|x-y|^alpha (1+|x|^p+|y|^p))`.
> **Theorem** (p. 294). Suppose that, for some `2 <= k <= K` (K defined earlier, not read) and some `0 <= alpha <= 1`,
> (i) h is k-2 times differentiable and `H_1 = L(D_{k-2} h; p, alpha) < inf`, or (ii) h is k-1 times differentiable and
> `H_2 = L(D_{k-1} h; p+1, alpha) < inf`. Then, if `E|X_i|^(k+p+alpha) < inf`, `E h(W) = E h(N) + [sum over r >= 1,
> s_j >= 1, sum s_j <= k-2 of products of kappa_{s_j+2}(W)/(s_j+1)! times Gaussian expectations] + eta`,
> `|eta| <= C_j H_j sum_i E{|X_i|^(k+alpha) + |X_i|^(k+p+alpha)}`, `C_j = C_j(p, k, alpha)` universal.
The following Remark shows the expansion equals the Edgeworth one to k-2 terms. For k = 3: h in `C^(1,alpha)` (weighted),
one term in `kappa_3(W) = sum E X_i^3`, explicit Lyapunov error, no Cramér, lattice allowed, non-identical summands:
for `W = sum eps_i Y_i` the error is `O(sum |eps_i|^(3+alpha))`, uniform in the weights.

**Bhattacharya-Rao (book): not opened** (SIAM edition behind a browser check). Corollary 20.5 (convex sets, Cramér) is
quoted by Götze-Hipp p. 68 [R of the quotation]: if `X_1` satisfies (1.1), (1.2) and Cramér's condition, then
`sup_C |Q_n(C) - Psi(C)| = o(n^-(s_0-2)/2)` over all convex measurable C. Theorems 20.6 and 20.8 are [S] in
`bibliography/bias_law_literature_2.md` Section 1; 20.1 is still unverified.

**Project's Lemma `test`** (`theory/bias_law/proofs/p_fourier.tex`; X in `X(eps)`, `f in C_c^inf`):
`|E f(x+X) - int f(x+y) psi_eps(y) dy| <= C_m(eps^3 ||f||_L1 + eps^m ||D^m f||_L1)`, `m > N`: quantitative in f (unlike
Götze-Hipp 3.6), any dimension (unlike Barbour), at the price of more derivatives. No published equivalent found.

## S4. Weighted sums

- **Barbour 1986** (above): dimension one, weights allowed, explicit error.
- **Götze, Naumov, Ulyanov (2015), arXiv:1502.06267**, Section 3.1, [R] pp. 12-13: `X, X_j` i.i.d., `E X = 0`,
  `E X^2 = 1`, `S_eps = sum eps_k X_k`, `|eps|_2 = 1`, `h_n(eps) = E exp(it S_eps)`; (3.2) `h_n(eps) = E e^(itG) +
  (eps^3/6)(it)^3 e^(-t^2/2) beta_3 + R_4`, `|R_4| <= C|t|^4 sum eps_k^4`, `eps^3 = sum eps_k^3`, `beta_3 = E X^3`. No Cramér.
  Hypotheses of their Theorem 2.2 (source of (3.2)) and the dependence of C not checked. Integrated against `f^`
  [own, derived]: `E f(S_eps) = E f(G) + (beta_3 sum eps_k^3/6) E f'''(G) + O(sum eps_k^4 int |t|^4 |f^(t)| dt)`.
- **Decrouez, G. and Hall, P. (2013), Bernoulli 19, 1268-1293 (arXiv:1309.7752)**, Theorem 1 [R] p. 5: `S = sum_j Xbar_j`,
  k independent means of `n_j` lattice variables (maximal span `e_j`), `E|X_j1|^3 < inf`, `min_j liminf n_j/n > 0`,
  `rho_{j1j2} = e_{j2} n_{j1}/(e_{j1} n_{j2})`. (i) If for some pair `n^1/2 |sin(l rho pi)| -> inf` for every integer
  `l >= 1`, the one-term expansion of the distribution function holds uniformly; (ii) if every rho is a fixed rational
  and the lattice points `x_j` can all be taken equal, it fails (a discontinuous term of size `n^-1/2` is missing).
  By analogy [my reading]: in `m = sum_k w_k xi_k` the span ratios `beta1^(j-k)` are fixed rationals (`beta1 = 0.9`),
  so the DISTRIBUTION of m, which signum sees, keeps lattice terms of the order of the skewness term.
- **`beta2 = beta1^2`** [own, exact]: `u_k = w_k^2 (1+beta1)/(1-beta1)`, so `m/sqrt(v) = ((1-beta1)/(1+beta1))^(1/2)
  sum Y_k/(sum Y_k^2)^(1/2)`, `Y_k = w_k g_k` independent: a classical self-normalized sum of non-identical summands;
  but `max_k w_k^2/sum_k w_k^2 = 1 - beta1^2`, so Feller negligibility needs `beta1 -> 1` (non-i.i.d. self-normalized
  theorems: Bentkus-Bloznelis-Götze 1996, Jing-Shao-Wang 2003, Shao-Wang 2013: leads, not opened).
- Not found: an expansion for a self-normalized sum with different weights in numerator and denominator.

## S5. Exact formulas for Gaussian sequences with geometric weights

Nothing exact found for `E[m/sqrt(v)]`. What exists: (a) the law of `v/sigma^2 = sum_k u_k Z_k^2` (G = 0) is the EWMS/EWMV
statistic of process control (MacGregor-Harris 1993 [S]; Huwang et al. 2009, Naval Res. Logistics 56(7) 659-668 [S:
search summary], log-normal approximation); Bodenham-Adams, Stat. Comput. (DOI 10.1007/s11222-015-9583-4), abstract
[T]: "there is no known closed-form solution" for the cdf of a positively weighted sum of chi-squares. (b) The
Gamma-integral representation of negative moments of quadratic forms is classical (Magnus 1986, Annales de l'INSEE;
Bao-Kan 2013, JMVA 117; [S]: search summaries only); H9 is this device applied lag by lag.
Closed forms [own, derived; `g_k` i.i.d. `N(G, sigma^2)`, eps = 0]: `E exp(-lambda v) = prod_k (1+2 lambda sigma^2 u_k)^(-1/2)
exp(-lambda u_k G^2/(1+2 lambda sigma^2 u_k))`, at G = 0 equal to `(-2 lambda sigma^2 (1-beta2); beta2)_inf^(-1/2)`,
`(a;q)_inf = prod_{k>=0}(1 - a q^k)`; cumulants of `v/sigma^2` at G = 0: `2^(r-1)(r-1)! (1-beta2)^r/(1-beta2^r)`; slope
`phi'(0) = sigma^-1 pi^-1/2 int_0^inf s^-1/2 [sum_j w_j/(1+2s u_j)] prod_k (1+2s u_k)^-1/2 ds` (re-derived in v3; at
`beta1 = beta2 = 0` it gives `2/(sigma sqrt(2 pi))`). Not applicable: Chhaibi arXiv:1406.5695 (q-deformed Dufresne
identity, a random-walk functional) [T]; Bertoin-Yor math/0511265 [T].

## Assessment for H2, H3, H4 (mine, agent L3; NOT published statements)

Setting (eps = 0, stationary): `g_k = G + xi_k` i.i.d., `phi(G) = E[m/sqrt(v)]`. [own, proved, Cauchy-Schwarz]
`|m| <= B sqrt(v)`, `B^2 = sum_k w_k^2/u_k = (1-beta1)^2/((1-beta2)(1-beta1^2/beta2))` if `beta1^2 < beta2`; on finitely
many lags the map is always bounded.

**H3 (beta2 -> 1; beta1, noise law, b fixed): the delta method gives it, lattice laws and b = 1 included; no CLT, no
Edgeworth expansion, no Cramér condition** [own, derived: all steps identified, not written as a full proof].
`sigma^2 = E xi^2`, `s = E g^2`, `Y_k = g_k^2 - s`, `D = v - s = sum_k u_k Y_k`, `d = 1-beta2`,
`c = sum_k w_k u_k = (1-beta1)(1-beta2)/(1-beta1 beta2)`, `S_2 = sum u_k^2 = d/(1+beta2)`,
`S_wu2 = sum_k w_k u_k^2 = (1-beta1) d^2/(1-beta1 beta2^2)`. Exact identities (lags independent, `sum w_k = sum u_k = 1`):
`E m = G`; `E[mD] = c(E g^3 - G s) = c(E xi^3 + 2G sigma^2)`; `E[mD^2] = G Var(g^2) S_2 + S_wu2 E[xi Y^2]`;
`E[mD^3] = 3 sum_k w_k u_k E[xi Y] sum_{l != k} u_l^2 Var(Y) + O(d^3)`; `E D^(2p) <= C_p S_2^p` (Rosenthal, or direct
expansion). On `{v >= s/2}`: `s^(1/2) v^(-1/2) = 1 - D/(2s) + 3D^2/(8s^2) + R`, `|R| <= C|D|^3`. Off it: `|m/sqrt(v)| <= B`
and `P(v < s/2) <= exp(-s^2(1+beta2)/(8 d E g^4))`, from: for independent `X_i >= 0`, `P(S <= ES - t) <=
exp(-t^2/(2 sum E X_i^2))` [proved: Chernoff with `e^(-x) <= 1 - x + x^2/2` for `x >= 0`; published as Maurer 2003, JIPAM
4(1) Art. 15, S: PDF not served]. Remainder `<= (E m^2)^(1/2)(E D^6)^(1/2) = O(d^(3/2))` (needs `E xi^12 < inf`). Hence,
uniformly for `|G| <= 1`,

    phi(G) = G/sqrt(s) - c (E xi^3 + 2 G sigma^2)/(2 s^(3/2)) + O(|G| d) + O(d^(3/2)),
    every zero in [-1, 1] satisfies  G* = c E xi^3/(2 sigma^2) + O(d^(3/2)),

i.e. H3 (for b samples `E xi^3/sigma^2 = kappa_3/(sigma_1^2 b)`). The formal expansion is in integer powers of d (at G = 0,
`E[mD^j] = O(d^(floor(j/2)+1))`, checked for j <= 4), with next term [own, derived, formal; `mu_j = E xi^j/sigma^j`]:

    G* / (c E xi^3/(2 sigma^2)) = 1 + c - (3/4)(S_wu2/c)(mu_5 - 2 mu_3)/mu_3 + (3/2) S_2 (mu_4 - 1) + O(d^2).

**Numerical check** against agent N1's exact mean-field values (`adam/results/n1_laws.json`, part h3; batch size 1;
`d` in {0.1, 0.03, 0.01, 0.003, 0.001}; `beta1` in {0, 0.9}; their evaluator, not reviewed by me): for the lattice law
`{-1, 2}` w.p. `(2/3, 1/3)` and the mixture `0.8 N(-0.4, 0.36) + 0.2 N(1.6, 0.36)`, exact minus formula equals `c_2 d^2`
with `c_2` = +0.63 (two-point) and -1.5 (mixture) at every `d <= 0.03` and both `beta1` (two-point, `beta1 = 0`,
`beta2 = 0.999`: exact 1.0010008, formula 1.0010002). For every two-point law the bracket at `beta1 = 0` is `1 + d`
(`mu_4 = mu_3^2 + 1`, `mu_5 = mu_3(mu_3^2 + 2)`). For `Exp(1)-1` noise at b = 1, `beta1 = 0`: about `1 - 8d`, i.e. 0.92 at
`beta2 = 0.99` (scout's Monte Carlo: 0.94, no error bar); at `beta2 = 0.9` the correction exceeds the leading term, so
H3 says nothing there (scout: 0.68).

**H2 (b -> infinity; beta1, beta2 fixed).** Exact reduction [own, proved]: by scale invariance
`phi(G) = E F(sqrt(b) G 1 + Y)`, `F(y) = <w,y>/|y|_u`, `|y|_u^2 = sum_k u_k y_k^2`, `Y = b^(-1/2) sum_{i<=b} Z_i` with
`Z_i` i.i.d. sequences with i.i.d. coordinates: the S1 object in dimension = number of lags, with F bounded, odd,
0-homogeneous, smooth off 0 (`|D^j F(y)| <= C_j |y|^(-j)`), no limit at 0. Formal Edgeworth term [own, derived; Z
standard Gaussian coordinates after scaling by `sigma_1`]: `J = sum_k E[d_k F(Z)]`, `T = sum_k E[F(Z) He_3(Z_k)]`,
`G* = C kappa_3/(sigma_1^2 b) + o(1/b)`, `C(beta1, beta2) = -T/(6J)`; checks: `F = sign(y_0)` gives `J = 2 phi(0)`,
`T = -2 phi(0)`, `C = 1/6` (paper I); `beta2 -> 1` gives `T ~ -3c`, `J ~ 1`, `C ~ c/2` (H3). By H9 and
`E[Z He_3(Z) e^(-a Z^2)] = -6a(1+2a)^(-5/2)`: `C = int lam^(1/2) sum_k w_k u_k (1+2 lam u_k)^-2 P dlam / int lam^(-1/2)
sum_k w_k (1+2 lam u_k)^-1 P dlam`, `P(lam) = prod_l (1+2 lam u_l)^(-1/2) = (-2 lam (1-beta2); beta2)_inf^(-1/2)` [own,
derived]. Same quantity as T2's table (`adam/results/t2_constants.json`): my own quadrature
(`/tmp/adam-study/L3/scripts/c_gauss_check.py`) reproduces its C at (beta1, beta2) = (0, 0.1), (0, 0.5), (0, 0.9),
(0.9, 0.99) to 1e-8 relative (0.151129, 0.109622, 0.0380745, 0.00444979).
(a) Noise with Cramér's condition, K lags: `{F > t}` and `{F < -t}` (`t >= 0`) are convex cones (superlevel sets of
the concave `+-<w,y> - t|y|_u`), so by the layer-cake formula `|E F(x+Y) - int F(x+y) Psi(dy)| <= 2B sup_{C convex}
|Q_b(C) - Psi(C)| = o(b^-1/2)` by Bhattacharya-Rao Cor. 20.5 (quoted above); Cramér for the scalar noise gives it
for the vector of lags [own, derived, complete short argument]. (b) Lattice or other non-Cramér noise: no published
theorem; route H4. Memory: a fixed-dimension theorem on `K ~ log b` lags is not usable (paper II's constants grow like
`log^(K/2) b`); instead condition on the lags `>= K` (independent of the first K), K = 2 or 3 fixed: for a fixed tail,
`y_(<K) -> F` is smooth off `y_(<K) = 0`, its level sets are still convex, and its derivative bounds
`C_j |y_(<K)|_u^(-j)` are uniform in the tail if `beta1^2 < beta2` [own, derived]; the tail lags must then be replaced
by Gaussians (smooth step, not written).

**H4 (lattice noise, beta2 > 0).** No published theorem found. Mechanism I of paper II applies: Proposition
`prop:field` (`theory/bias_law/proofs/p_codim.tex`) is stated for the dual map o of a norm (an odd, 0-homogeneous
selection of the subdifferential, `paper/bias_law/colt/discrete.tex` l. 43) under Assumption R (smooth off a closed
cone V, `|D^k o| <= C_k dist(.,V)^(-k)` for k >= 0, `vol{dist <= r} <= C r^c`, c >= 2), but its proof uses only
Assumption R, boundedness, Lemma `test` and Lemma `ball` (`P(X in B(y,r)) <= C max(r,eps)^N`), so it applies verbatim to
F on K lags [own reading of the proof]: `sup_{|x|<=1} |E F(x+X) - int F(x+y) psi_eps(y) dy| <= C(eps^c + eps^3)
L_eps^(N/2)` for X in `X(eps)`, lattice laws included (means of b bounded samples are in the class with `eps ~ b^(-1/2)`,
no condition on the characteristic function). With `V = {0}`, `c = K >= 2`: error `O(b^-1 log^(K/2) b) = o(b^-1/2)`, so,
if `J != 0`, `G* = C kappa_3/(sigma_1^2 b) + O(b^-3/2 log b)` (K = 2), `O(b^-2 log^(K/2) b)` (K >= 3; F odd, so the even
`eps^2` part of `psi_eps` does not move the zero at first order) [own, derived]. Missing for a proof: the infinite
memory (above), `J != 0`, and the constants: on two lags (`beta1 = 0`) `F ~ y_0/(u_0 y_0^2 + u_1 y_1^2)^(1/2)` is a sign
smoothed at scale `sqrt(beta2)|y_1|` while `y_0` lives on a lattice of spacing `~ b^-1/2`, so `C_k ~ beta2^(-k/2)` and
the expansion parameter is `1/(b beta2)`: the crossover of H4 [heuristic]. At `beta2 = 0` one lag (`c = 1`): Theorem
sign of paper II (failure). Numerical support (N1's exact values, `adam/results/n1_laws.json` part h2, lattice law
`{-1, 2}`, b in three residue classes mod 3; not reviewed by me): `b G* sigma^2/kappa_3 -> C` at every tested
`(beta1, beta2)` with `beta2 >= 0.5`; at `(0, 0.5)` the spread between residue classes is 7% of C at b = 16-18, 0.2%
at b = 64-66, under 0.01% at b >= 256, and the mean excess (1.8%, 0.4%, 0.1%, 0.03% at b ~ 16, 64, 256, 1024) decays
like 1/b; at `(0, 0.9)` the spread is already 0.16% at b = 16-18.
Verdict: H4 needs paper II's codimension method; H3 needs only the delta method; H2 for Cramér noise follows from BR
Cor. 20.5 (book wording to be read).

## Sources opened (v3)

| Source | What was checked | How |
|---|---|---|
| Bloznelis-Putter 2002 (mathnet.ru) | H_N, Thm 1.1, Remark, account of Hall 1987 | [R] p. 375 |
| Hall-Wang 2004 (math/0410148) | Thm 2.2, (2.6), (2.7); Thm 2.1 | [R] p. 4; [T] p. 3 |
| Götze-van Zwet (2103.12018) | model (1.3)-(1.8), Thm 1.1, `E W_N = 0`, Thm 1.2 | [R] pp. 3-4 |
| Gerlovina-Hubbard (2105.07406) | `k_{1,2}`, `k_{1,3}`, `k_{3,1}`, Table 1 | [R] pp. 9-11 |
| Götze-Hipp 1978 (publisher PDF) | Thms 3.6, 3.13, 3.17, 3.20, Rem. 3.9-3.10, quotation of BR Cor. 20.5 | [R] pp. 68-73 |
| Barbour 1986 (publisher PDF) | Lemma 2, Theorem, Remark | [R] pp. 293-294 |
| Götze-Naumov-Ulyanov (1502.06267) | Section 3.1, (3.2) | [R] pp. 12-13 |
| Decrouez-Hall (1309.7752) | Theorem 1, (2.3)-(2.5) | [R] p. 5 |
| He-Cheng (2609.06358) | location and scope of G-H Thm 3.6 | [T] p. 25 |
| Beckedorf-Rohde (2207.14402); Slavova CWI MS-R8608 | Thm 1.1 (symmetric X); abstract | [T] |
| Chhaibi (1406.5695); Bertoin-Yor (math/0511265); Bodenham-Adams | abstracts | [T] |
| N1 data `adam/results/n1_laws.json`; paper II `p_codim.tex`, `statements.tex` | part h3; Prop. field, Ass. R | read |

## Queries (v3; the queries of v1-v2 were not recorded)

WebSearch: Maurer "A bound on the deviation probability for sums of non-negative random variables" JIPAM; Götze Hipp
1978 Theorem 3.6 smooth function derivatives; Johnson 1978 "Modified t tests and confidence intervals for asymmetrical
populations" Cornish-Fisher mean of t; exact moments ratio of quadratic forms normal variables integral representation
(Magnus, Bao-Kan); bias of the sample Sharpe ratio under skewness (Bao 2009, Pav 2021: not opened). arXiv API:
ti:"deviation probability" AND ti:"non-negative" (none). Direct downloads: Springer PDFs of Götze-Hipp 1978 and
Barbour 1986 (served); EMIS JIPAM PDF of Maurer, SIAM chapter of Bhattacharya-Rao, Taylor & Francis PDF of Johnson,
author's PDF of Bao-Kan (not served).

## Could not open

Hall 1987 and Hipp 1977 (Project Euclid bot wall); Johnson 1978 (publisher browser check); Bhattacharya-Rao book
(SIAM browser check); Maurer 2003 (mirrors served HTML); Magnus 1986, Bao-Kan 2013, Bao 2009; not attempted in v3:
Bentkus-Bloznelis-Götze 1996, Jing-Shao-Wang 2003, Shao-Wang 2013, Bentkus-Götze-van Zwet 1997, Putter-van Zwet 1998.
