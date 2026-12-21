# Literature: self-normalized sums, Student's t, smooth functionals without Cramér (agent L3)

Status: DRAFT v1 (2026-12-21 ~16:00 CET), being completed. Tags: **[R]** formula read on a rendered page of the source;
**[T]** read on extracted text only; **[S]** secondary (quoted by another paper, original not opened); **[M]** memory,
unverified. Notation: `S_n = X_1+...+X_n`, `V_n = (X_1^2+...+X_n^2)^(1/2)`, `gamma = E(X-mu)^3/sigma^3`.

## S2/S3. Student's t and the self-normalized sum: one-term Edgeworth expansion

**Bloznelis, M. and Putter, H. (2002/2003), "Second order and bootstrap approximation to Student's t statistic",
Teor. Veroyatn. Primen. 47(2) 374-381 (English text in the Russian edition; transl. Theory Probab. Appl. 47 (2003)
300-307).** Opened: mathnet.ru full text (8 pp). [R] p. 375:

> `H_N(x) = Phi(x) + kappa_3/(6 sqrt N) (2x^2+1) Phi'(x)`, `kappa_3 = E(X_1-mu)^3/sigma^3`, `Delta_N = sup_x |G_N(x) - H_N(x)|`,
> `G_N(x) = P{T_N <= x}`, `T_N = sqrt(N) (Xbar_N - mu)/sigma_N`, `sigma_N^2 = N^-1 sum (X_i - Xbar_N)^2`.
> "The minimal smoothness condition which allows one to prove the validity of one-term Edgeworth expansion, i.e., to
> prove the bound `Delta_N = o(N^-1/2)`, is that F is nonlattice."
> **Theorem 1.1.** Assume that `E|X_1|^3 < inf` and the distribution of `X_1` is nonlattice. Then `Delta_N = o(N^-1/2)`.
> **Remark.** If `mu = 0`, Theorem 1.1 remains valid for the self-normalized sum `T~_N = (X_1+...+X_N)/(X_1^2+...+X_N^2)^(1/2)`.

Same page, their account of **Hall (1987)** [S]: "Hall [12] proved the validity of a k-term Edgeworth expansion for
Student's t statistic with remainder `o(N^-k/2)`, for every integer k, provided that `E|X_1|^(k+2) < inf` and the
distribution F is nonsingular" (Hall, P., Ann. Probab. 15 (1987) 920-931; Project Euclid refused the download).
Also [S] same page: Slavova (1985) Berry-Esseen `O(N^-1/2)` for t under `E|X|^3 < inf` (CWI report MS-R8608 opened,
abstract [T]); Bentkus-Götze (1996) `sup_x |G_N(x) - Phi(x)| <= c N^-1/2 beta_3/sigma^3`.

**Hall, P. and Wang, Q. (2004), "Exact convergence rate and leading term in central limit theorem for Student's t
statistic", Ann. Probab. 32, 1419-1437 (arXiv:math/0410148).** [R] p. 3-4: `T = sum X_i / {sum X_i^2 - n^-1 (sum X_i)^2}^(1/2)`;
Thm 2.1: if X is in the domain of attraction of the normal law and `E X = 0`, then
`sup_x |P(T <= x) - {Phi(x) + L_n(x)}| = o(delta_n) + O(n^-1/2)`, and `O(n^-1/2)` may be replaced by `O(n^-1)` under
Cramér's condition. Thm 2.2, (2.6): if `E|X|^3 < inf`, `E X^2 = 1`, `E X^3 = gamma`, then
`sup_x |n^(1/2) L_n(x) - (1/6) gamma (2x^2+1) phi(x)| -> 0`. (No moment beyond the domain of attraction; without
Cramér the remainder is only `O(n^-1/2)`.)

**Lattice summands (S3).** Götze, F. and van Zwet, W. R., "An expansion for a discrete non-lattice distribution",
arXiv:2103.12018 (written 2005, posted 2021). [T, to be rendered] For `P(X=-1)=P(X=0)=P(X=1)=1/3` and
`W_N = S_N/V_N` (W_N = 0 if V_N = 0): `P(W_N = 0) ~ (3/(4 pi N))^(1/2)`, `P(W_N = w) = O(1/N)` for `w != 0`, and
`sup_w |F_N(w) - Psi_N(w)| = O(1/N)` with `Psi_N(w) = Phi(w) + N^-1/2 Lambda_N(w)`, `Lambda_N` a bounded oscillating
(sawtooth, continuity-correction type) term of exact order one. So for lattice summands the distribution function of
the self-normalized sum has NO Edgeworth expansion of the usual form with error `o(N^-1/2)` (even with three support
points, even for a symmetric law); the obstruction is an atom of order `N^-1/2` at 0 plus `N^-1/2` sawtooth terms.

## S1. Smooth functions of normalized sums without Cramér

(in progress: Götze-Hipp 1978 not openable (Springer); secondary statements and Zhilova 2020 being checked)

## S4. Weighted sums (in progress)

## S5. Exact formulas for Gaussian sequences with geometric weights (in progress)

## Sources opened

| Source | What was checked | Rendered |
|---|---|---|
| Bloznelis-Putter 2002 TVP 47(2) (mathnet.ru) | Thm 1.1, Remark, def. of H_N, account of Hall 1987 | p. 375 yes |
| Hall-Wang 2004 (arXiv math/0410148) | Thms 2.1, 2.2, (2.6), def. of T | p. 4 yes |
| Götze-van Zwet arXiv:2103.12018 | Thm 1.1 (lattice W_N) | text only so far |
| Beckedorf-Rohde arXiv:2207.14402 | Thm 1.1: symmetric X only, non-singular law, non-uniform bounds | text only |
| Slavova CWI MS-R8608 | abstract | text |

## Could not open
Hall 1987 (Project Euclid: bot wall); Götze-Hipp 1978, Barbour 1986 (Springer login); Johnson 1978 (JSTOR);
Bhattacharya-Rao book.
