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

(in progress)

## S4. Weighted sums (in progress)

## S5. Exact formulas for Gaussian sequences with geometric weights (in progress)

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
