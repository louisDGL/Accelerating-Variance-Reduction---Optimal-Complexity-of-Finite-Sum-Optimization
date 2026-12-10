# Independent check of `prior_art.md` (2026-12-10)

"Rendered" = PDF downloaded, page turned into an image with `pdftoppm`, image read. "Text" = `pdftotext` output only. Page numbers are PDF pages unless "printed" is written.

## Verdict
- The three citations are right; one item could not be verified (the equation number in the 2010 journal version of Gordy and Juneja), one is improved (Blanchet and Glynn 2015 is now read and can be cited as the origin).
- "Not found" **stands for the narrow object**: a combination of sign, normalized, clipped or polar maps at batch sizes b and 2b (extrapolation in the batch size, half-sample jackknife, multilevel difference), and the weight sqrt(2).
- "Not found" **does not stand as worded** ("we found none for ... polar steps"): DP-Muon (item N1 below) applies a weight-2 extrapolation in the noise level to the orthogonalization map of a Muon step. The first search missed it.

## Part 1. Citations checked on the sources
### 1. He and Kasiviswanathan
- Authors, title: CONFIRMED. Lie He, Shiva Prasad Kasiviswanathan, "Debiasing Conditional Stochastic Optimization", arXiv:2304.10613v3 (v1 2023-04-20, v3 2023-12-03). arXiv API and p. 1 (text).
- Venue: CONFIRMED. Advances in Neural Information Processing Systems 36 (NeurIPS 2023), pp. 78846-78893, DOI 10.52202/075280-3449 (BibTeX and meta tags of proceedings.neurips.cc; the proceedings print the second author as "Shiva Kasiviswanathan").
- Definition 4: CONFIRMED, rendered p. 6 (and a 220 dpi crop). L^(2)_{D_m} q : s -> 2 q(s + (d1+d2)/2) - (q(s+d1) + q(s+d2))/2, d1, d2 i.i.d. from D_m; "(d1+d2)/2 is same as sampling from D_2m". Stated for q : R -> R; the vector form is Eq. (4), rendered p. 7.
- Hypotheses and order: CONFIRMED, rendered p. 6. Assumption 1 (moments up to order 2k finite), Assumption 2 (q in C^2k, sup |q^(l)| finite for l = 1..2k), k = 2. Proposition 1: |E L^(2) q(s) - q(s + E d)| <= (4 a3 s3 + 9 a4 s2^2)/(48 m^2) + (5 a4/96)(s4 - 3 s2^2)/m^3, hence O(m^-2).
- Non-smooth q: CONFIRMED, with one addition. Remark 1 (rendered p. 6): smoothness is required by the Taylor argument, relaxing it "is a direction for future work". Appendix E.3 (rendered p. 51): ReLU and x^2/2 + TriangleWave(x) + 1, s = 0, d ~ N(10, 100), m = 1; "Our theoretical framework does not address the behavior of extrapolation in the absence of these smoothness constraints". Both test maps are continuous. Addition missed by the first search: footnote 3 (rendered p. 7), a q that is only Lipschitz has a first-order error bounded by L_q sqrt(s2) m^(-1/2), the only m^(-1/2) rate in the paper.
### 2. Gordy and Juneja
- Bibliographic data: CONFIRMED by Crossref. Management Science 56(10), 1833-1848, October 2010, DOI 10.1287/mnsc.1100.1213.
- Eq. (15): CONFIRMED in the working paper FEDS 2008-21 (8 April 2008), Section 4, rendered printed pp. 17-18 (PDF 19-20). a_dagger = I a_N - (I-1)(1/I) sum_i a_N(-i), with a_N = 1[Ytilde_xi > u] and a_N(-i) the same with section i of the N inner draws left out. With I = 2: 2 a_N - (a_N(-1) + a_N(-2))/2 (my substitution).
- Bias: CONFIRMED. Proposition 1 (rendered printed p. 6): alpha_N = alpha + theta_u/N + O(N^-3/2) under Assumption 1 (smooth joint density of (Y, Ztilde_N)); bias of a_dagger: O(N^-3/2) (printed p. 18). Bias-variance trade-off discussed on printed p. 19.
- Equation number in the 2010 journal version: COULD NOT VERIFY (publisher PDF returns 403, no open copy). Cite the formula as "Eq. (15) of the 2008 working paper".
### 3. Blanchet, Glynn and Pei
- Authors, title, date: CONFIRMED (arXiv API). Jose H. Blanchet, Peter W. Glynn, Yanan Pei, "Unbiased Multilevel Monte Carlo: Stochastic Optimization, Steady-state Simulation, Quantiles, and Other Applications", arXiv:1904.09929v1, 2019-04-22.
- Antithetic difference: CONFIRMED, rendered p. 5. Delta_n = g(S_{2^(n+1)}/2^(n+1)) - (g(S^O_{2^n}/2^n) + g(S^E_{2^n}/2^n))/2, Z = Delta_N/p(N) + g(X_1) (Eq. (9)).
- Theorem 1: CONFIRMED, rendered pp. 5-6. Linear growth of g; g continuously differentiable in a neighbourhood of E[X] with Dg locally Holder of exponent alpha > 0; finite 3(1+alpha) moments.
- CORRECTED (improvement): Blanchet and Glynn, WSC 2015, pp. 3656-3667, DOI 10.1109/WSC.2015.7408524 (Crossref), marked "NOT OPENED" by the first search, is now read in the conference archive. Rendered p. 3658, Eq. (4): the same Delta_n. Rendered p. 3661: Assumption 2 (g twice continuously differentiable near E(X)), Assumption 3 (E|X|^6 finite), Theorem 1. The 2015 paper is the origin and can be cited.

## Part 2. The gap: citing works, then web

Sources: OpenAlex (`filter=cites:`) and Semantic Scholar Graph API, merged by title. Screening: keywords on title and abstract, then all titles read by eye.

| cited work | records | unique | with abstract | match |
|---|---|---|---|---|
| He and Kasiviswanathan 2023 | OpenAlex 10, S2 7 | 11 | 11 | 0 |
| Gordy and Juneja 2010 + 2008 working paper | OpenAlex 235 + 29, S2 41 | 245 | 197 | 0 |
| Blanchet and Glynn 2015 + Blanchet, Glynn, Pei 2019 | OpenAlex 85 + 39, S2 79 + 34 | 117 | 109 | 0 |
| second degree, not asked: citing Asi et al. 2021, Hu-Chen-He 2021, Dorfman-Levy 2022, Ghazi et al. 2024 | OpenAlex 43, 50, 39, 7 | 124 | 120 | 0 |

No citing work applies an extrapolation in the batch size, a half-sample jackknife or a multilevel difference to a sign, normalized, clipped or polar step, and none uses sqrt(2). Candidates opened:
- arXiv:2404.10881 (Ghazi, Guzman, Kamath, Kumar, Manurangsi, NeurIPS 2024), rendered p. 13, Algorithm 3: the Blanchet-Glynn difference (1/p_N)(G(B) - (G(O) + G(E))/2) + G_0 with G a private l1-recovery (an argmin followed by a hard threshold) of the batch-mean gradient, inside projected SGD. Non-smooth map of a batch gradient, weight 1 over random levels; not a sign, normalization or polar factor.
- arXiv:2402.02951 (Dorfman, Yehya, Levy), rendered p. 4, Eq. (3): g^0 + 2^J (g^J - g^(J-1)), g^j a robust aggregate (coordinate-wise or geometric median) of worker batch means of size 2^j. A multilevel difference in the batch size of a median-type map; standard weights; the aggregate has a mean squared error bounded by c^2/N (Eq. (2)) and nothing is rescaled.
- arXiv:2607.25785 (Peng), rendered p. 7, Algorithm 1: the multilevel estimator debiases the Markov gradient; clipping and the LMO come after it. arXiv:2611.21844 (Nie, Shyam, Bullins) and arXiv:2610.33477 (Dong, Wang, Cui; Muon-type actor): text, no such combination. "A FAST Method for Nested Estimation" and the Sobol-index jackknife: abstracts, no optimizer.

Web, 8 queries (7 extended): Muon bias and batch size on blogs and GitHub; two half-batches and msign; sign descent at two batch sizes; OpenReview, Muon under noise; extrapolation for clipping; GitHub split-batch Muon; multilevel on normalized or LMO steps; weight sqrt(2). No blog post or repository with the step. Two papers matter:
- **N1. arXiv:2605.12994v2, Jihwan Kim, Chenglin Fan, "DP-Muon: Differentially Private Optimization via Matrix-Orthogonalized Momentum", 2026-05-13 (rendered pp. 3-4).** DP-MuonBC, Eq. (14): O = (1+lambda) Q(M_t) - lambda Phat_nu Q(M_t), Phat_nu Q(X) the mean of Q(X + nu U_j) and Q(X - nu U_j) over fresh Gaussian probes, M_t = A_t + nu E_t. Theorem 3.1: the bias goes from nu^2 M_2/2 to nu^4 M_4/4 at lambda = 1 (experiments use 1.25). Its mean is (2 P_nu - P_{sqrt(2) nu}) Q(A_t): weight 2, noise variances nu^2 and 2 nu^2, the analogue of batches 2b and b. Differs: the noise is the injected privacy noise of known scale, not the sampling noise (the target Q(A_t) keeps the mini-batch randomness); Q is a smooth Newton-Schulz map with bounded derivatives, not the polar factor; one batch; nothing on the stationary point; no sqrt(2).
- **N2. arXiv:2611.16560v1, Wang, Li, Wang, Wang, Wang, Wu, "When and How SignSGD Outperforms SGD: A Functional Scaling Law Perspective", 2026-11-12 (rendered p. 12):** "The additional sqrt(B) factor is from the local response E[sgn(g_j)] ~ c sqrt(B) lambda_j delta_j / a_j". The sqrt(b) growth of the slope of the sign field is therefore published; the paper combines no batches (its "batch-size extrapolation" is a fit tested on held-out batch sizes).
- arXiv:2608.22994 (text): two half-batch gradients, used only to measure the noise (G_A - G_B)/2.

Limits. Title and abstract screening only: a use inside the body of a citing paper would be missed; 56 of the 373 records of the three works have no abstract. The indexes are incomplete (Semantic Scholar lists 41 citing works for Gordy and Juneja, OpenAlex 235); Google Scholar was not queried. N1 cites none of the three works: a citation graph cannot find such papers, and others may exist.

## Part 3. The sentence, and the bibliography
Clause by clause, for the 45-word sentence of `prior_art.md`:
- "half-sample jackknife ... of b^(-1/2) Phi_b": algebra, exact up to a positive factor. With T_b = b^(-1/2) Phi_b, 2 T_2b - T_b = b^(-1/2) (sqrt(2) Phi_2b - Phi_b). Not a citation; supported.
- "the extrapolation operator of He and Kasiviswanathan (2023)": supported (Definition 4), with the reservation that their q does not depend on m; "reweighted" covers it.
- "the antithetic multilevel difference of Blanchet et al. (2019)": supported; better attributed to Blanchet and Glynn (2015), now read.
- "we found none for sign, normalized or polar steps": NOT supported as worded, because of N1.

Corrected sentence (44 words):

> It is the half-sample jackknife of $b^{-1/2}\Phi_b$: the extrapolation operator of He and Kasiviswanathan (2023) or the antithetic difference of Blanchet and Glynn (2015), reweighted for 0-homogeneity. For sign, normalized or polar steps we found only a noise-level extrapolation, DP-Muon (Kim and Fan, 2026).

The paragraph now in `two_batch_correction.tex` ("For sign, normalized or polar steps, and for the weight $\sqrt2$, we found nothing") needs the same exception; "the slope of the field grows like $\sqrt b$" can cite N2 for the sign case.

```latex
\bibitem{HeKasiviswanathan2023} L.~He and S.~P.~Kasiviswanathan. Debiasing conditional stochastic optimization. In \emph{Advances in Neural Information Processing Systems 36 (NeurIPS 2023)}, pages 78846--78893, 2023. arXiv:2304.10613.
\bibitem{GordyJuneja2010} M.~B.~Gordy and S.~Juneja. Nested simulation in portfolio risk measurement. \emph{Management Science}, 56(10):1833--1848, 2010. doi:10.1287/mnsc.1100.1213. Working paper: Finance and Economics Discussion Series 2008-21, Federal Reserve Board, 2008.
\bibitem{BlanchetGlynnPei2019} J.~H.~Blanchet, P.~W.~Glynn and Y.~Pei. Unbiased multilevel Monte Carlo: stochastic optimization, steady-state simulation, quantiles, and other applications. arXiv:1904.09929, 2019.
\bibitem{BlanchetGlynn2015} J.~H.~Blanchet and P.~W.~Glynn. Unbiased Monte Carlo for optimization and functions of expectations via multi-level randomization. In \emph{Proceedings of the 2015 Winter Simulation Conference}, pages 3656--3667. IEEE, 2015. doi:10.1109/WSC.2015.7408524.
\bibitem{KimFan2026} J.~Kim and C.~Fan. DP-Muon: differentially private optimization via matrix-orthogonalized momentum. arXiv:2605.12994, 2026.
```
