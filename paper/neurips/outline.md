# Outline of the 5-page NeurIPS 2026 version

Working title (from `slides/project_talk.tex:85-86`): **From SAGA to Muon: can variance reduction remove Muon's
optimization bias?**

Storyline (imposed): SAGA and its certified bound -> Muon's bias -> our fix (a SAGA table inside Muon's polar step) ->
experiments. The talk follows the same order (`slides/README.md:18-19`; parts named in `slides/project_talk.tex:50-52`).

## 0. Conventions for the writers

- `P:a-b` = `paper/paper_saga_to_muon.tex`, lines a-b (the long paper, primary source). `T:a-b` =
  `slides/project_talk.tex`. `SR:` = `slides/README.md`. `SS:` = `slides/speaker_script.md`. `QA:` = `slides/qa_prep.md`.
  `PR:` = `paper/README.md`. `NT:` = `muon/notes_theory.md`. `MN[key]` = `muon/results/SVRG_mnist.json`, JSON key path.
- Status tags of the long paper (P:145-146): [p] proved, [m] measured exactly along runs, [e] experiment, [f] formal
  expansion checked by simulation. Keep the status of every claim; never upgrade [e]/[f] to "proved".
- Template: `paper/neuroips_template/neurips_2026.tex` (its limit is nine pages, line 130; the authors impose five).
  References and appendix do not count (template lines 456, 486).
- LaTeX macros used in every block below: copy P:49-73 (`\R, \E, \norm, \nop, \nnuc, \nF, \inner, \polar, \Med, \Lop,
  \muop, \etas, \muEff, \LEff, \lmax, \ones, \kF ...`) into the preamble.
- Vocabulary to keep / avoid (QA:382-393): say "SAGA and B-SAGA at the same batch size", not "the best Euclidean
  method"; say "a geometric cooldown" (the geometric form and momentum 0.9 are the authors' choices, QA:185-193), not
  "Muon's own schedule"; the gain is in data passes, not compute; $10^{-29}$ is a diagnostic that no floor is left
  (QA:212-217); do not say "the first variance-reduced Muon" (QA:391-393); do not say "the bias law predicts the
  freeze of the recipe without a table" (QA:107-113). Keep "We propose no method that beats the state of the art"
  (P:107).

## 1. Budget

Target: 5.0 content pages, about 2,900 words of body text, 4 figures, 1 small table.

| Section | Pages (incl. floats) | Words of text | Floats |
|---|---|---|---|
| Abstract | (on page 1, in Intro budget) | 150 | |
| 1 Introduction | 0.60 | 430 | |
| 2 SAGA and its certified bound | 0.85 | 430 | Fig. 1 (about 0.30 p) |
| 3 Muon's bias | 1.10 | 650 | Fig. 2 (about 0.30 p) |
| 4 Our fix | 1.35 | 800 | Fig. 3 (about 0.30 p) |
| 5 Experiments | 0.85 | 400 | Fig. 4 (about 0.28 p, 0.62 textwidth as in P:738), Table 1 (about 0.15 p) |
| 6 Conclusion and limitations | 0.25 | 170 | |
| **Total** | **5.00** | **about 3,030** | 4 figures, 1 table |

If over length, cut in this order: Section 4 M7 paragraph -> Section 2 C3 sentence -> Section 3 numerical-check
sentence -> Section 5 timing sentence.

## Abstract (150 words)

Claims, in order (all repeated in the body):
1. Along runs of SAGA, the exact contraction exponent is 3.2-220 times the certified one, and for $\kappa\ge10^4$,
   77-96% of the gap comes from the two inequalities that use global constants. (P:94-96; P:385-389)
2. With decreasing deterministic lengths, stochastic polar steps are stochastic mirror descent on a noise-smoothed
   nuclear norm and converge to a point where the gradient is minus a nuclear median of the noise, an offset formally
   of order $1/b$. (P:98-101)
3. A SAGA estimator makes the minimizer the only fixed point; steps of fixed length on a geometric cooldown fed by a
   SAGA table reach rounding error (exact polar factor) or about $10^{-18}$ (Newton-Schulz), where minibatch and
   momentum-based estimators freeze; linear rate proved for tables of bounded age at slower cooldowns. (P:101-105)
4. With minibatches of 16 or 32 the spectral variants need 0.41-0.89 of the passes of SAGA/B-SAGA (P:689-691; T:380-383);
   on MNIST SAGA-Muon reaches $10^{-6}$ in 23 passes against 58 for SAGA (P:759-760; numbers in Section 5 below).

---

## Section 1. Introduction (0.60 page, 430 words)

Content, in order:

1. Finite sums and variance reduction: for $F=\frac1n\sum_if_i$, SVRG and SAGA converge linearly with a constant step;
   Proposition 5.9 of Bach proves it for SAGA with a Lyapunov function and global constants. (P:112-115) Cite
   `johnson2013accelerating`, `defazio2014saga`, `bach2024learning`.
2. SAGA's mechanism in one sentence (talk wording): SGD stalls at a noise floor with a constant step because sampled
   gradients do not vanish at the minimizer; SAGA corrects the sampled gradient with a table of past gradients, stays
   unbiased, and its noise cancels as it converges. (SS:20-26; T:127-138)
3. Muon steps along an approximation (Newton-Schulz) of the polar factor of the momentum of the gradient of each
   weight matrix; without momentum this is steepest descent for the spectral norm. (P:116-118; T:169-199) Cite
   `jordan2024muon`, `bernstein2024old`.
4. The problem: the polar map is nonlinear, so an unbiased gradient gives a biased step,
   $\E[\polar(G_t)]\ne\polar(\E[G_t])$, and at the minimizer Muon "keeps moving". (T:203-219; P:484)
5. Prior variance-reduced Muon is mostly momentum-based (`liu2025marsm`); an SVRG anchor in fixed-length polar steps
   exists for the max-margin problem (`li2026implicit`). (P:120; P:812-813; QA:286-297) Muon theory under gradient
   noise: `xie2026muon`, `chen2026when`. (P:119)
6. Contributions (4 bullets; wording from P:126-134 and the talk conclusion T:398-401):
   - **Where the SAGA certificate loses** [m]: measured exactly along runs, the certified rate loses at the two
     inequalities that replace the curvature met along the run by global constants. (P:126-128; P:385-389)
   - **Muon's bias** [p]/[f]: with decreasing deterministic lengths, polar steps are stochastic mirror descent on a
     noise-smoothed nuclear norm and converge to minus a nuclear median of the noise (Theorem thm:smd); for minibatches
     the offset is of order $1/b$ and set by the skewness of the noise (Proposition prop:offset, formal). (P:129-131;
     P:544-553; T:398)
   - **The fix** [p]+[e]: a SAGA (or SVRG) estimator makes the minimizer the only fixed point (Proposition
     prop:comp(c)); Muon's fixed-length step on a geometric cooldown, fed by a SAGA table, converges to rounding error
     where other estimators freeze, with a proved linear rate for tables of bounded age at slower cooldowns
     (Proposition prop:schedule). (P:131-133; T:399)
   - **Experiments** [e]: with minibatches the spectral map pays (0.41-0.89 of the passes of SAGA/B-SAGA); on MNIST the
     table pays in updates per pass and, with the polar step, in rate. (P:133-134; P:689-691; P:746)
7. One sentence of scope/honesty: "We propose no method that beats the state of the art." (P:107)

---

## Section 2. SAGA and its certified bound (0.85 page, 430 words + Fig. 1)

### Claims, in order

1. Setting: $F=\frac1n\sum f_i$ on $\R^d$, $f_i$ convex and $R^2$-smooth, $F$ $\mu$-strongly convex, $\kappa=R^2/\mu$;
   costs in component gradients. (P:196-197)
2. SAGA update and table (verbatim block 2.B below). (P:197-198; P:220-226)
3. Textbook rate: with $\gamma=1/(4R^2)$, $V=D+\delta M$ contracts in expectation by
   $1-\min\{1/(3n),3\mu/(16R^2)\}$ per iteration (Proposition 5.9 of `bach2024learning`). (P:199-201; P:301-306)
4. The proof is an exact identity plus six inequalities I1-I6 (square norm, cocoercivity, variance, strong convexity,
   max of two factors, initialization), each of which can be evaluated along a run by enumerating the $n$ draws at
   each recorded state. (P:226-312; P:315-317) Body: name I1-I6 in one line each; full derivation to the appendix.
5. Protocol: ridge logistic regression, $n=1000$, $d=50$, $\kappa\in[10,10^5]$, covariance spectra $j^{-\alpha}$,
   $\alpha\in\{0,1,2\}$, exponents over passes 2-20, five seeds. (P:318-319; data generation P:137-140)
6. (C1) The exact contraction exponent is 3.2-3.7 times the certified one for $\kappa\le10^2$ and 19-220 times at
   $\kappa=10^5$. [m] (P:385-386)
7. (C2) For $\kappa\ge10^4$, I2 and I4, which replace an iterate-dependent quantity by a global constant, carry 77-96%
   of the logarithmic gap; I3 is nearly tight (at most 0.6%). [m] (P:387-389)
8. (C2, mechanism) I1 and I2 together contribute at most a factor 8/3 (cocoercivity gives $\LEff\le R^2$), whereas
   $\muEff/\mu$ is bounded only by a condition number (reaches 81 along the runs). (P:389-392)
9. (C3, optional, one sentence) Effective constants explain, they do not certify: rewritten with $\muEff,\LEff$,
   Proposition 5.9 recovers 59-96% of the gap for $\kappa\ge10^4$, an a-posteriori reading. (P:395-399)
10. **No-free-lunch (renamed 2026-12-12: "no norm improves the conditioning"), ONE sentence** (statement and proof to the appendix): when the loss curvature of a ridge model
    vanishes along a sequence (logistic, softmax), no norm, the spectral one included, improves the global or
    per-sample condition numbers, so any advantage of another geometry is a property of the trajectory. [p]
    (P:96-98; P:429-435; P:446-448; talk wording T:819-829)
11. Transition sentence to Section 3: the second ingredient of SAGA's rate is the estimator, unbiased with an error
    that vanishes at the minimizer; Muon's polar map changes it. (P:91-93; P:122-125)

### Mathematical objects (verbatim from P)

**2.A Assumptions and constants** (P:196-201):
```latex
$F=\frac1n\sum_{i=1}^nf_i$ on $\R^d$, each $f_i$ convex and $R^2$-smooth, $F$ $\mu$-strongly convex with
minimizer $\etas$, $\kappa=R^2/\mu$; costs are counted in component gradients. SAGA keeps a table $z_i$ of past component
gradients, draws $i$ uniformly, steps along $\omega=f_i'(\theta)-z_i+\frac1n\sum_jz_j$ with step $\gamma$ and sets
$z_i\leftarrow f_i'(\theta)$. Proposition~5.9 of \cite{bach2024learning}: with $\gamma=1/(4R^2)$ and
$z_i^{(0)}=f_i'(\theta_0)$, the function $V=D+\delta M$, $D=\norm{\theta-\etas}^2$, $M=\sum_i\norm{z_i-f_i'(\etas)}^2$,
$\delta=3\gamma^2$, contracts in expectation by $1-\min\{1/(3n),3\mu/(16R^2)\}$ per iteration.
```

**2.B SAGA update** (P:221-225):
```latex
\[
\bar z=\frac1n\sum_{j=1}^n z_j,\qquad
\omega_i=f_i'(\theta_t)-z_i+\bar z,\qquad
\theta_{t+1}=\theta_t-\gamma\omega_i.
\]
```

**2.C Certified bound** (P:301-306, label `eq:saga-cert`; for the body keep only its last line):
```latex
&= \Big(1-\min\Big\{\frac{3}{16\kappa},\frac{1}{3n}\Big\}\Big)V_t . \label{eq:saga-cert}
```
Initialization I6: $V_0\le(1+3n/16)D_0$ (P:311-312). See Open question 1 on the prefactor printed on the slide.

**Appendix copies:** exact recursions and I1-I6 with their derivations P:217-312 (equations `eq:saga-D-step`,
`eq:saga-M-step` at P:227-236); measurement protocol P:314-319; C1-C3 P:384-402.

**Notation clash to resolve:** the paper writes the SAGA iterate $\theta$, minimizer $\etas$ (P:196-201); the talk and
Sections 3-4 use $W$, $W_\ast$ (T:132-136). Suggest: $\theta,\etas$ only in Section 2 (vector case), $W,W_\ast$ from
Section 3 on, stated once.

### Numbers to quote (Section 2)

| Number | Source | Data |
|---|---|---|
| 3.2-3.7 (κ≤10²), 19-220 (κ=10⁵) | P:385-386 | `results/B3_summary.json` (PR:30, PR:86) |
| 77-96% of the gap at I2+I4 (κ≥10⁴) | P:387-388 | same |
| I3 ≤ 0.6% | P:389 | same |
| 8/3 bound; µ_eff/µ up to 81 | P:390-391 | same |
| 59-96% recovered a posteriori (optional) | P:398-399 | same |

---

## Section 3. Muon's bias (1.10 pages, 650 words + Fig. 2)

### Claims, in order

1. Matrix setting and the polar step: $W\in\R^{K\times d}$, polar factor $UV^\top$ of the compact SVD; the step
   $W^+=W-\eta\,\polar(\omega)$ with a fixed length $\eta$ as in Muon. (P:203-213; T:169-199) Optional one-line
   example from the talk: $\Sigma=\diag(4,1)\mapsto I$, "directions kept, magnitudes discarded". (T:183-186; SS:37-39)
2. Models: ridge-regularized GLMs (GLM), softmax and multi-output least squares. (P:208-210)
3. Polar steps are steepest descent in the spectral norm: $\polar(G)=\arg\max_{\nop O\le1}\inner GO$ and
   $\inner G{\polar(G)}=\nnuc G$. (T:599-601; P:117-118 with `carlson2015stochastic`, `bernstein2024old`)
4. Unbiased gradient, biased step: $\E\,\polar(G+\xi)\ne\polar(G)$ in general, so at $W_\ast$ the mean step need not
   vanish. (P:484; T:206-219)
5. Scalar example (talk, illustration only, SR:83): one parameter, $\polar=\operatorname{sign}$; gradient $-1$ w.p. 75%,
   $+3$ w.p. 25%: $\E[G]=0$ but $\E[\operatorname{sign}(G)]=-0.5$, so the mean step is $+0.5\eta$, away from the
   optimum. "The noise has mean zero; its direction does not." (T:247-266; SS:48-51) Its median is $-1$, so sign
   descent stops where $\nabla F=+1$. (T:490; QA:55-56)
6. Definitions: noise-smoothed nuclear norm $\psi_\xi$, mean field $\Phi_\xi$, nuclear medians $\Med(\xi)$; $\psi_\xi$
   is convex and 1-Lipschitz, $\Phi_\xi(G)\in\partial\psi_\xi(G)$, no moment required. (P:339-344; block 3.B) Cite
   `duchi2012randomized`, `minsker2015geometric`.
7. $\arg\min\psi_\xi=-\Med(\xi)$ is nonempty, convex, compact and contains every zero of $\Phi_\xi$. (P:486-487)
8. **Theorem thm:smd** [p]: stochastic polar steps with i.i.d. additive noise and deterministic lengths are stochastic
   mirror descent (mirror map $F^\ast$, in the space of gradients) on $\psi_\xi$; with $\sum\eta_t=\infty$,
   $\sum\eta_t^2<\infty$, $G_t\to$ a point of $-\Med(\xi)$ a.s.; if $0\notin\Med(\xi)$ the excess loss stays
   $\ge\min_{C\in\Med(\xi)}\nnuc C^2/(2\Lop)>0$. (P:490-502) Proof sketch in the body, 3-4 lines from P:504-510.
9. Reading: the theorem replaces $\E\xi=0$ by $\Med(\xi)=\{0\}$; otherwise the limit gradient is an offset that no
   schedule of this class removes; scalar/coordinatewise analogues are published (sign methods, geometric median).
   (P:513-515; cite `chen2020distributed`, `cardot2013efficient`) Talk wording: "Muon converges to a point where the
   gradient is minus a median of the noise, not its mean." (SS:55-56)
10. When is there an offset (Proposition prop:comp(a)-(b), one sentence): symmetric noise gives $0\in\Med(\xi)$; for
    centred noise every median has $\nnuc C\le\E\nnuc\xi$. [p] (P:518-521)
11. **Bias law** (Proposition prop:offset, [f]): for minibatch noise with skewed i.i.d. entries, the offset is
    $\frac{\kappa_3}{6\sigma^2b}\frac{a_{K,d}}{c_{K,d}}\ones\ones^\top+o(1/b)$: the scalar median-of-a-mean offset times
    a dimension factor; it is the skewness that matters, and an intercept suffices to create it. (P:544-558; cite
    `cornish1938moments`) Talk takeaway: "Larger batches shrink the bias, but never remove it." (T:287)
12. Per entry the offset is a factor of order $\max(K,d)$ below that of sign descent: $a_{K,d}/c_{K,d}=3/(d+2)$ for
    $K=1$; $\max(K,d)\,a_{K,d}/c_{K,d}\in[1.4,2.8]$ over ten sizes. (P:559-561)
13. Numerical check of the law [f checked]: $2\times3$ matrices with entries $\mathrm{Exp}(1)-1$: predicted
    $b\nnuc{G_b^\dagger}\to0.464$; zeros of the mean field give 0.450-0.498 for $b=2..256$. (P:577-579)
14. On a finite sum with an intercept and skewed residuals (Fig. 2(b)-(c)), averaged batch-one polar steps end
    $2.6\cdot10^{-3}$ from the least-distances solution $W_{\mathrm{LAD}}$ ($\nF{W_{\mathrm{LAD}}-W_{\mathrm{LS}}}=0.170$);
    for $b\le32$ the runs end within 5% of the zero of the mean field, $b\times$offset rising from 0.17 to a plateau
    near 0.3. (P:579-583) (The SAGA half of this experiment is quoted in Section 4.)
15. Related: for Muon in dimension one non-convergence under skewed bounded data is proved (`do2026muon`). (P:560-562)
16. Optional (only if the authors choose, see Open question 2): the talk's momentum version
    $\nabla F(W_\infty)=g_\ast/b_{\mathrm{eff}}+o(1/b)$, $b_{\mathrm{eff}}=b(1+\beta+\beta^2)/(1-\beta^2)$, and its
    real-data check (sklearn digits, $4\times16$ least squares: within 15% for $b_{\mathrm{eff}}\ge2048$, up to 5x off
    at small batches). (T:277-287; T:519-528; QA:17-20; QA:47-48; SR:76-80; data
    `results/bias_law/figure_data/fig_digits.json`, `fig_digits_largeb.json`) This law is NOT in the long paper and its
    bib; it comes from the companion bias-law study (`paper/bias_law/README.md:7`).

### Mathematical objects (verbatim from P)

**3.A Matrix notation and polar step** (P:203-213):
```latex
For $W\in\R^{K\times d}$, $\nF\cdot$, $\nop\cdot$, $\nnuc\cdot$ are the Frobenius, spectral
and nuclear norms, and $\polar(\omega)=UV^\top$ for a singular value decomposition $\omega=U\diag(s)V^\top$ with $s>0$
($\polar(0)=0$). For a norm $N$, $\mu_N$ and $L_N$ are the best constants in
$\mu_NN(\Delta)^2\le D^2F(W)[\Delta,\Delta]\le L_NN(\Delta)^2$ for all $W,\Delta$, and $\kappa_N=L_N/\mu_N$ (subscripts
``op'' and $F$ for the spectral and Frobenius norms); variance-reduced methods are governed by the per-sample ratios
$L_N(f_i)/\mu_N(F)$. The models are ridge-regularized generalized linear models, (GLM):
$F(W)=\frac1n\sum_i\ell_i(Wx_i)+\frac\lambda2\nF W^2$ with convex $C^2$ losses, $c_i=\sup_z\lmax(\nabla^2\ell_i(z))<\infty$
and $f_i(W)=\ell_i(Wx_i)+\frac\lambda2\nF W^2$ (softmax regression and multi-output least squares). A \emph{polar step}
is $W^+=W-\eta\,\polar(\omega)$, $\omega$ an estimate of $\nabla F(W)$; its length $\eta$ is fixed, as in Muon, or
\emph{nuclear-scaled}, $\eta=\gamma\nnuc\omega$ (with exact gradients and $\gamma=1/\Lop$, stochastic spectral descent
\cite{carlson2015stochastic} or PolarGrad \cite{lau2025polargrad}).
```
(The 5-page version may drop the nuclear-scaled clause and the $\mu_N,L_N$ sentence; both are needed only by the
appendix theorem thm:nfl.)

**3.B Smoothed nuclear norm, mean field, nuclear medians** (P:340-344):
```latex
For a random $K\times d$ matrix $\xi$ (the gradient noise),
$\psi_\xi(G)=\E[\nnuc{G+\xi}-\nnuc\xi]$ is the noise-smoothed nuclear norm and $\Phi_\xi(G)=\E\,\polar(G+\xi)$ the
\emph{mean field} of a stochastic polar step. No moment is required: $\psi_\xi$ is convex and $1$-Lipschitz for
$\nnuc\cdot$, and $\Phi_\xi(G)\in\partial\psi_\xi(G)$ \cite{duchi2012randomized,jiang2026adaptive}, with equality to
$\nabla\psi_\xi(G)$ when $G+\xi$ has full rank almost surely. $\Med(\xi)=\arg\min_C\E[\nnuc{\xi-C}-\nnuc\xi]$ is the set of
\emph{nuclear medians} of $\xi$ \cite{minsker2015geometric}.
```

**3.C Theorem thm:smd** — statement P:490-502, proof sketch P:503-511. Statement (verbatim):
```latex
\begin{theorem}[stochastic polar steps are stochastic mirror descent]\label{thm:smd}
Let $F$ satisfy $0<\muop\le\Lop<\infty$, let $\xi_t$ be i.i.d.\ copies of $\xi$ independent of the past, $\eta_t\ge0$
deterministic lengths, and $W_{t+1}=W_t-\eta_t\,\polar(\nabla F(W_t)+\xi_t)$, $G_t=\nabla F(W_t)$. For every
$G^\dagger\in\arg\min\psi_\xi$, with $W^\dagger=\nabla F^\ast(G^\dagger)$ and $D_F$ the Bregman divergence of $F$:
\begin{enumerate}[label=(\alph*),itemsep=0pt,topsep=2pt]
\item $\E[D_F(W_{t+1},W^\dagger)\mid W_t]\le D_F(W_t,W^\dagger)-\eta_t(\psi_\xi(G_t)-\min\psi_\xi)+\frac{\Lop}2\eta_t^2$,
hence $\E\,\psi_\xi(\bar G_T)-\min\psi_\xi\le\big(D_F(W_0,W^\dagger)+\frac{\Lop}2\sum_{t<T}\eta_t^2\big)/\sum_{t<T}\eta_t$
with $\bar G_T=\sum_{t<T}\eta_tG_t/\sum_{t<T}\eta_t$, whatever the lengths;
\item if $\sum_t\eta_t=\infty$ and $\sum_t\eta_t^2<\infty$, $G_t$ converges almost surely to a point of $-\Med(\xi)$;
\item hence, for such lengths, almost surely: $W_t\to W_\ast$ if $\Med(\xi)=\{0\}$, and if $0\notin\Med(\xi)$ then
$\lim_tF(W_t)-F_\ast\ge\min_{C\in\Med(\xi)}\nnuc C^2/(2\Lop)>0$.
\end{enumerate}
\end{theorem}
```
Body sketch (3-4 lines, condense P:504-510): $\nabla F$ is a bijection, so $W^+=W-\eta O$ is mirror descent in gradient
space with mirror map $F^\ast$ (`maddison2021dual`); the three-point identity plus
$\E\inner{O_t}{G_t-G^\dagger}=\inner{\Phi_\xi(G_t)}{G_t-G^\dagger}\ge\psi_\xi(G_t)-\psi_\xi(G^\dagger)$ gives (a);
Robbins-Siegmund gives (b); (c) from $2\muop(F-F_\ast)\le\nnuc{\nabla F}^2\le2\Lop(F-F_\ast)$ (`balles2020geometry`).
Appendix: copy P:503-511 (the long paper itself has only a sketch; see Open question 5).

**3.D Proposition prop:comp** — statement P:517-527, proof P:528-535, remarks P:537-542. Body: parts (a), (b) in one
sentence (Section 3) and part (c) verbatim (Section 4, block 4.B). Part (d) to the appendix.

**3.E Proposition prop:offset** — statement P:544-553, label `eq:offset` at P:547-550; derivation paragraph P:555-558
(formal: no proof in the long paper). One-line version for the body:
```latex
G_b^\dagger=\frac{\kappa_3}{6\sigma^2b}\cdot\frac{a_{K,d}}{c_{K,d}}\;\ones\ones^\top+o\Big(\frac1b\Big),\qquad
a_{K,d}=-\E\big[\polar(Z)_{11}(Z_{11}^3-3Z_{11})\big],\quad c_{K,d}=\frac{\E\nnuc Z}{Kd},
```
with the hypothesis sentence from P:545-546 ("$\xi_b$ the mean of $b$ i.i.d. centred matrices with i.i.d. entries of
variance $\sigma^2$ and third cumulant $\kappa_3$, non-lattice law; one-term Edgeworth expansion") and "$Z$ a standard
Gaussian $K\times d$ matrix" (P:551). Mark it "(formal)" as in its title.

### Numbers to quote (Section 3)

| Number | Source | Data |
|---|---|---|
| scalar example: −1 w.p. 75%, +3 w.p. 25%; E sign = −0.5 | T:251-266 | illustration (SR:83) |
| $a_{K,d}/c_{K,d}=3/(d+2)$ ($K=1$); 1.4-2.8 over ten sizes | P:559-560 | `muon/theory_checks/` (PR:87) |
| predicted 0.464; measured 0.450-0.498, $b=2..256$, $1.5\cdot10^6$ batch means | P:577-579 | `muon/theory_checks/` (PR:87) |
| $\nF{W_{LAD}-W_{LS}}=0.170$; batch-one polar ends $2.6\cdot10^{-3}$ from $W_{LAD}$ | P:580-581 | `muon/theory_checks/paper_figures_data.json`, key `noise_trace` (PR:32) |
| $b\le32$: within 5% of the mean-field zero; $b\times$offset 0.17 → plateau near 0.3 | P:581-582 | same file, key `noise_offsets` |
| (optional) digits bias law within 15% for $b_{\mathrm{eff}}\ge2048$; up to 5x at small batches | SR:80; QA:17-20 | `results/bias_law/figure_data/fig_digits*.json` |
| (optional) β=0.9: variance ÷19, bias ÷14.3 | T:527; QA:47-48 | bias-law study |

---

## Section 4. Our fix: Muon's fixed-length step fed by a SAGA table (1.35 pages, 800 words + Fig. 3)

### Claims, in order

1. Idea (talk wording): keep Muon's transformation and its steps of fixed length, but feed it SAGA's estimator instead
   of the minibatch gradient. (SS:67-69; T:328-352) Pipeline: stochastic gradients -> SAGA correction -> polar map ->
   update. (T:330-341)
2. The recipe, eq. `eq:recipe`: fixed length on a geometric cooldown $\mathrm{lr}_t=\mathrm{lr}_0q^{tb/n}$; map $o$ =
   exact polar factor or Muon's five Newton-Schulz steps (ns5, $\epsilon=10^{-7}$), with or without Nesterov momentum
   0.9; controls $\omega/\nF\omega$ and sign. (P:603-611) Say that the geometric form and momentum 0.9 are the
   authors' choices (QA:185-193).
3. Why the bias disappears, **Proposition prop:comp(c)** [p]: for a SAGA or SVRG estimator, with the memory at $W_\ast$
   the estimate is 0 for every index; the minimizer is a fixed point without offset and the only one. Talk wording:
   "no noise is left for polar to bias" (T:355-356). It identifies a fixed point, not its attraction (P:537-538).
4. The same holds with momentum or ns5 (a zero buffer stays zero; both maps send 0 to 0) — NOT written in the long
   paper (QA:115-118); either omit or flag as a remark from QA:115-118.
5. Bias then fix on the same finite sum (Fig. 2(b)): with decreasing lengths at batch one, the minibatch iterate goes
   to $W_{\mathrm{LAD}}$ and the SAGA estimator to $W_{\mathrm{LS}}$, ending $2.1\cdot10^{-4}$ from it; with the
   nuclear-scaled length the SAGA estimator ends at rounding level. (P:570-572; P:580-583; QA:255-260)
6. A fixed length alone keeps a floor: with a constant spectral length $\eta$, variance reduction does not remove the
   length floor (iterates settle at $3.8\eta^2$ softmax / $6.0\eta^2$ least squares); only a finite-sum estimator with
   a vanishing length, or fixed lengths cooled geometrically, reaches rounding precision. (P:586-593; cite
   `jawanpuria2026constant`) Keep to 1-2 sentences (M1).
7. **Proposition prop:schedule** [p]: (a) staleness bound in nuclear norm without rank factor; (b) linear rate
   $D_t\le D_0\rho^t$ on the cooldown $\eta_t=\eta_0\rho^{t/2}$ for tables of bounded age, with age bounds for cyclic,
   reshuffled and independent batches; (c) on least squares the rescaled state is a time-homogeneous Markov chain.
   (P:643-662) Proof sketch (block 4.D). Full proof: `NT:525-739` (F12-F14) (P:670-671).
8. Limits of the proposition (must accompany it): it certifies the mechanism, not the speed; certified cooldown
   $3.3\cdot10^4$-$8.9\cdot10^4$ times slower in $\log(1/q)$ than the $q=0.8$ runs (cyclic/reshuffled ages),
   $6\cdot10^5$-$9\cdot10^5$ times (independent batches, used by the runs); estimator error 2.3-3.5 times the
   gradient along the runs, so part (a) cannot explain the decrease; no critical $q$, no momentum. (P:674-682)
9. **(M5)** [e] With a table the cooldown converges; without one it freezes the iterate: the squared distance follows
   $C\,\mathrm{lr}_t^2$ until a floor $2.8\cdot10^{-29}$ (softmax) / $2.3\cdot10^{-29}$ (least squares) for the exact
   polar factor, near $10^{-18}$ for ns5 (its constant $\epsilon$ breaks the scale invariance of prop:schedule(c);
   with $\epsilon=10^{-30}$: $1.5\cdot10^{-29}$ / $4.1\cdot10^{-30}$); without a table the schedule selected for
   Muon's recipe freezes at 8%-34% of the initial squared distance, for the minibatch gradient, MARS-M and STORM-Muon.
   (P:628-636; cite `liu2025marsm`, `cutkosky2019momentum`) Caveat to state: the runs without a table use the point
   tuned for ns5+Nesterov with the table, not their own (QA:122-132; SR:81). Talk title: "The SAGA table removes the
   error floor" (T:361).
10. (M5, batch-one speed, one sentence) At batch one the recipe needs 13.4-25.5 passes to $10^{-6}$ on the four
    conditioning-limited instances, about as many as damped SAGA in a frozen polar metric and more than SAGA in the
    covariance metric except for a tie; tuned points sit near a stability cliff in $q$. (P:636-640)
11. **(M6)** [e] Minibatches, where the spectral map pays: at batch one the mechanism is not specific to Muon (fastest
    spectral variant 0.92-1.06 of the passes of the fastest control on the same cooldowns); with $b=16,32$ the fastest
    spectral variant needs 0.58-0.93 of the passes of the fastest control, 0.41-0.89 of those of the faster of SAGA and
    B-SAGA, and 0.81-1.04 of those of nuclear-scaled SAGA-Muon. (P:685-691; cite `driggs2019biased` for B-SAGA) Talk
    wording: "11-59% fewer data passes" (T:380-383); passes count gradients, not factorizations (P:698; QA:150-155).
12. **(M7)** [e] (if space) Sampling order: on memory-limited instances the fastest followed cooldown is
    $\rho_\star=0.27$-$0.43$ per pass with independent batches, close to the table's memory factor $e^{-1}$; a fresh
    permutation per pass gives $\rho_\star=0.10$-$0.18$ and cuts passes to $10^{-9}$ from 16.7-20.0 to 9.1-12.2
    ($b=20,50$; 36-49% fewer). (P:699-704; P:106-107; cite `mokhtari2018surpassing`, `ying2017variance` optional)
13. Relation to prior work (2 sentences): the geometric-schedule law for fixed lengths is published for exact
    gradients, also for Muon (`goffin1977convergence`, `ma2026preconditioning`); without a table, Muon with momentum
    under shuffling fails for every fixed coefficient on some finite sum (`huang2026muon`); the SAGA-table version with a
    linear rate was not found. (P:815-821)

### Mathematical objects (verbatim from P)

**4.A The recipe, `eq:recipe`** (P:605-611):
```latex
\begin{equation}\label{eq:recipe}
W_{t+1}=W_t-\mathrm{lr}_t\,o(\omega_t),\qquad \mathrm{lr}_t=\mathrm{lr}_0\,q^{tb/n},
\end{equation}
where $b$ is the batch size and $o$ is the exact polar factor or Muon's five Newton--Schulz steps (ns5, normalization
constant $\epsilon=10^{-7}$), with or without Nesterov momentum $0.9$ (\emph{Muon's recipe}: ns5 with momentum), or one of
two controls that are not orthogonalizations, $\omega/\nF\omega$ and the coordinatewise sign; $q$ and $\mathrm{lr}_0$ are
tuned.
```
Minibatch SAGA estimator to display next to it (from the statement of prop:schedule, P:647-648; the talk's boxed form
T:345 is the case $\vartheta=1$):
```latex
\omega_t=\bar z+\lambda W_t+\frac\vartheta b\sum_{j\in B_t}(\nabla g_j(W_t)-z_j)
```

**4.B Proposition prop:comp, part (c)** (P:521-523; full statement P:517-527, proof of (c) P:531-533):
```latex
(c) For a SAGA or SVRG estimator, the stochastic gradient at $W_\ast$, with
its memory (table or reference point) also at $W_\ast$, is $0$ for every index: such estimators have a fixed point without
offset (iterate and memory that no index moves), and it is the only one.
```
Proof of (c), verbatim (P:531-533): "With $z_i=f_i'(W_\ast)$, $\omega_j=\nabla F(W_\ast)=0$ and $\polar(0)=0$;
conversely a table that no index changes has $z_i=f_i'(W)$, hence $\omega_j=\nabla F(W)$, which vanishes only at
$W_\ast$."

**4.C Proposition prop:schedule** — statement P:643-662 (copy verbatim, all three parts):
```latex
\begin{proposition}[fixed lengths fed by a table]\label{prop:schedule}
Consider (GLM) with losses whose gradient in $z$ is $c_\ell$-Lipschitz, $L_i=c_\ell\norm{x_i}^2$, $L_{\max}=\max_iL_i$,
$\bar L=\frac1n\sum_iL_i$, and $F$ $\muop$-strongly convex and $\Lop$-smooth for the spectral norm; $f_i=g_i+\frac\lambda2\nF\cdot^2$.
A SAGA table stores $z_i=\nabla g_i(\phi_i)$, $\phi_i$ the iterate at which entry $i$ was last replaced; at iteration $t$ a
batch $B_t$ of $b$ distinct indices is chosen by any rule, $\omega_t=\bar z+\lambda W_t+\frac\vartheta b\sum_{j\in
B_t}(\nabla g_j(W_t)-z_j)$ with $\vartheta\in[0,1]$, the entries of $B_t$ are replaced by their gradients at $W_t$, and
$W_{t+1}=W_t-\eta_t\polar(\omega_t)$. Denote $D_t=F(W_t)-F_\ast$.
\begin{enumerate}[label=(\alph*),itemsep=0pt,topsep=2pt]
\item For all $W$ and all batches, $\nnuc{\omega-\nabla F(W)}\le(\vartheta L_{\max}+\bar L)\max_i\nop{W-\phi_i}$.
\item If all the entries are at most $A$ iterations old and $\muop\le L_{\max}$, then with $\LEff=\Lop+10AL_{\max}$,
$\rho=1-\muop/\LEff$ and $\eta_t=\eta_0\rho^{t/2}$, where $\eta_0=(2\muop D_0)^{1/2}/\LEff$, we get $D_t\le D_0\rho^t$ for
all $t$. The ages are at most $n/b$ for a fixed cyclic ordering of the $n/b$ batches and $2n/b-1$ for a fresh permutation
at each pass (where $b$ divides $n$), surely, and at most $\lceil(n/b)\log(nT/\delta)\rceil$ up to iteration $T$ with
probability at least $1-\delta$ for independent batches.
\item For least squares and a map $o$ such that $o(sM)=o(M)$ for $s>0$ (the polar factor; ns5 without $\epsilon$) in place
of $\polar$, the state $u_t$ composed of $W_t-W_\ast$ and the errors $z_i-\nabla g_i(W_\ast)$ evolves as
$u_{t+1}=\eta_t\Phi(u_t/\eta_t;B_t)$ for a map $\Phi$ independent of $t$: for steps $\eta_t=\eta_0r^t$, the rescaled state
$u_t/\eta_t$ is a time-homogeneous Markov chain when the batches $B_t$ are i.i.d.
\end{enumerate}
\end{proposition}
```
If space is short, keep (a) and (b) in the body and move (c) to the appendix (it is used only to explain the ns5 floor,
P:632-633).

**4.D Proof sketch of prop:schedule** (body, 3-5 lines; condensed from P:664-670, wording also in T:575-582):
(a) $\omega-\nabla F(W)=\sum_iw_ic_i$ with $\abs{w_i}\le\vartheta/b+1/n$ and rank-one $c_i$, so
$\nnuc{c_i}\le L_i\nop{W-\phi_i}$. (b) $\inner{\nabla F}{\polar(\omega)}\ge\nnuc{\nabla F}-2\nnuc{\omega-\nabla F}$,
spectral smoothness, the dual Polyak-Łojasiewicz inequality and (a) give
$D_{t+1}\le D_t-\eta_t(2\muop D_t)^{1/2}+\frac{\LEff}2\eta_t^2$, and this map sends $[0,C\eta^2]$ into $[0,C\rho\eta^2]$,
$C=\LEff^2/(2\muop)$; ages by counting and a union bound. (c) $\omega$ is linear in $u$ and $o(s\omega)=o(\omega)$.
Appendix: copy P:663-672 and the full proofs of F12 (NT:525-563), F13 (NT:565-693), F14 (NT:695-739).

### Numbers to quote (Section 4)

| Number | Source | Data (per the paper / READMEs) |
|---|---|---|
| SAGA estimator ends $2.1\cdot10^{-4}$ from $W_{LS}$ (decreasing lengths, batch one) | P:580-581 | `muon/theory_checks/paper_figures_data.json`, key `noise_trace` |
| constant length floors $3.8\eta^2$ / $6.0\eta^2$ | P:589-590 | `muon/results/M3_summary.json` (PR:32, PR:87) |
| $C\,\mathrm{lr}_t^2$ ratio varies 3.2-5.7 | P:630 | `muon/results/M9_summary.json` (part C), `M9_law.pkl` (PR:33) |
| floors $2.8\cdot10^{-29}$, $2.3\cdot10^{-29}$; ns5 about $10^{-18}$; ε=10⁻³⁰: $1.5\cdot10^{-29}$, $4.1\cdot10^{-30}$ | P:631-633 | same |
| freeze 8%-34% without a table (Muon, MARS-M, STORM-Muon) | P:634-635 | same (talk's narrower 8-15%: least squares only, QA:377-378) |
| batch one: 13.4-25.5 passes; 12.9-24.4; 13.5-16.1; seeds 7/10, 9/10, 9/10; 21.3-26.4 at q=0.8, lr₀=0.1 | P:636-640 | `muon/results/M5b_summary.json`, `M9_summary.json` (PR:88) |
| certified cooldown $3.3\cdot10^4$-$8.9\cdot10^4$ / $6\cdot10^5$-$9\cdot10^5$ times slower | P:676-678 | `paper/audit/` per T:624-625 |
| estimator error 2.3-3.5 × gradient; one-step mean 0.990-1.005 | P:679-681 | QA:90-94 |
| M6: 0.92-1.06 (b=1); 1.16-1.36 (polar vs Frobenius, no momentum); 0.58-0.93; 0.41-0.89; 0.81-1.04 | P:686-691 | `muon/results/M9_summary.json`, keys `A.<instance>.cells.<b>.compare.ratios` (`spectral/control`, `spectral/euclid`, `spectral/nuclear_scaled`); instances `soft-cond, ls-cond, ls-orth, soft-sq` |
| "11-59% fewer passes" (= 1 − 0.89 .. 1 − 0.41) | T:380-383 | same |
| M7: ρ⋆ 0.27-0.43 → 0.10-0.18; passes 16.7-20.0 → 9.1-12.2; 36-49% fewer | P:700-704; P:798 | `muon/results/M9_summary.json` key `D`, `M9b_summary.json` (PR:33, PR:88) |

---

## Section 5. Experiments (0.85 page, 400 words + Fig. 4 + Table 1)

### 5.1 Synthetic instances (summary, about 120 words)

Claims:
1. Data: Gaussian features with covariance eigenvalues $j^{-\alpha}$, rotated and rescaled to max feature norm 1;
   softmax labels sampled from a random coefficient matrix, least-squares targets with Gaussian noise. (P:137-140;
   T:699-737)
2. Six instances, $n\in\{200,500,1000\}$, $K\times d\in\{8\times40,10\times50,20\times20\}$, exact minimizers and
   constants: two memory-limited ($R^2/\mu$ of order $n$), four conditioning-limited ($R^2/\mu$ from $9n$ to $50n$, two
   square). (P:355-357)
3. Protocol: costs in passes (factorizations not counted); target relative squared distance $10^{-6}$ ($10^{-9}$ where
   memory limits); each family tuned on five seeds, run on ten fresh ones; differences below about 10% not resolved;
   recipe step grids of ratio $2^{1/4}$. (P:357-360)
4. Pointer to the results already given in Section 4 (M5-M7, Fig. 3). Keep this subsection to setup only.

### 5.2 MNIST benchmark (Section 3.4 and M8 of the long paper; about 280 words)

Claims, in order:
1. Setup: convex MNIST benchmark of `johnson2013accelerating` (their Figure 2): ridge softmax regression on the
   $n=60{,}000$ training images (`lecun1998gradient`), $d=784$ pixels in $[0,1]$, $K=10$, no intercept,
   $\lambda=10^{-4}$. (P:723-726)
2. Reference $F_{\mathrm{ref}}$ by L-BFGS, certified to within
   $\nF{\nabla F(W_{\mathrm{ref}})}^2/(2\lambda)=1.9\cdot10^{-11}$. (P:726-727)
3. Five methods, batches $b=128$, budget 65 passes: SVRG ($m=n/b=469$), L-SVRG (`kovalev2020dont`), SAGA with constant
   steps; the recipe eq:recipe with exact polar factor, no momentum, fed by L-SVRG (L-SVRG-Muon) or a SAGA table
   (SAGA-Muon). (P:727-730)
4. Tuning: constant steps on $\{0.025,\dots,5\}$, cooldowns on $\mathrm{lr}_0\in\{0.01,0.04,0.12\}\times
   q\in\{0.65,0.85,0.95\}$, by median gap after 16 passes over two seeds; selected 1.25 (Euclidean) and
   $\mathrm{lr}_0=0.04$, $q=0.85$ (polar); five fresh seeds, one BLAS thread. (P:731-734)
5. (M8a) The table pays in updates per pass: an SVRG update costs $3b=384$ evaluations on average against $b=128$; 65
   passes give SAGA-type methods 30,000 updates, SVRG 10,078, L-SVRG 9,375-10,513. Measured in updates the three
   Euclidean methods are close; in passes SAGA reaches $10^{-3}$ after 14 passes, SVRG and L-SVRG after 39 and 41,
   which end at $2.0\cdot10^{-4}$ and $2.3\cdot10^{-4}$; SAGA reaches $10^{-4}$ after 27 passes, $10^{-6}$ after 58,
   ends at $3.8\cdot10^{-7}$. (P:747-755)
6. (M8b) With the same estimator, the polar recipe is faster: SAGA-Muon reaches $10^{-4}$ after 14 passes, $10^{-6}$
   after 23 (58 for SAGA), the certified error of the reference after 56; L-SVRG-Muon reaches $10^{-4}$ after 48.8
   passes and ends at $3.3\cdot10^{-5}$. (P:759-762)
7. Cost: the polar factor of a $10\times784$ matrix raises an update from 275 to 450 µs on one thread, yet SAGA-Muon
   reaches $10^{-6}$ in 4.7 s against 7.3 s for SAGA. (P:762-763)
8. Memory: the table holds $n\times K$ residuals, 4.7 MiB of state against 0.18 MiB for SVRG (images: 359 MiB).
   (P:755-757)
9. Caveats (must be kept): cooldown vs constant step, so tuned recipes are compared, not maps at equal schedules; rules
   tuned on 16 passes and run for 65; one dataset, one $\lambda$, one batch size; why L-SVRG-Muon lags is not
   established. (P:763-767)

### Table 1 (proposed; the only table): MNIST, median of five seeds

Columns: method | passes to $10^{-3}$ | to $10^{-4}$ | to $10^{-6}$ | final gap | updates in 65 passes | state (MiB).
All values below are from `muon/results/SVRG_mnist.json` (printed by `paper/scripts/make_figP5_mnist.py`,
function `print_all`, P5 script lines 60-85). Passes = column 1 of a checkpoint / `problem.n` (60,000); checkpoint
columns are `protocol.checkpoint_columns` = [steps, component_gradients, seconds, F_minus_F_ref]. Method keys use an
en dash: `"L-SVRG–Muon"`, `"SAGA–Muon"`.

| Method | to 1e-3 | to 1e-4 | to 1e-6 | final gap | updates | MiB |
|---|---|---|---|---|---|---|
| SVRG | 39.0 | — (0/5) | — | 2.0e-4 | 10,078 | 0.18 |
| L-SVRG | 41.0 | — (0/5) | — | 2.3e-4 | 9,843 (9,375-10,513) | 0.18 |
| SAGA | 14.0 | 27.0 | 58.0 | 3.8e-7 | 30,000 | 4.70 |
| L-SVRG-Muon | 24.0 | 48.8 | — (0/5) | 3.3e-5 | 9,843 | 0.18 |
| SAGA-Muon | 11.0 | 14.0 | 23.0 | below ref. bound | 30,000 | 4.70 |

Keys: to 1e-3 / 1e-4 = `summaries.<m>.targets["0.001"|"0.0001"].median_among_hits[1]` / `problem.n` (e.g. SAGA
840032/60000 = 14.0; L-SVRG–Muon 2927744/60000 = 48.8); count of seeds = `...targets.<t>.count`. To 1e-6 and to the
reference bound: not stored in `summaries`; computed by `print_all` from `confirmed.<m>[*].points` (first checkpoint
with gap ≤ target, median over the five seeds): SAGA 58.0 passes / 7.32 s, SAGA–Muon 23.0 passes / 4.72 s, SAGA–Muon
to `reference.gap_upper_bound` 56.0 passes. Final gap = `summaries.<m>.final_checkpoint_median[3]` (SAGA–Muon
7.6e-13 is below `reference.gap_upper_bound` = 1.94e-11, hence "not resolved", P:741-742). Updates =
`summaries.<m>.final_checkpoint_median[0]`; L-SVRG range from `confirmed["L-SVRG"][*].steps`. MiB =
`memory.<m>.persistent_bytes` / 2^20 (4925440 → 4.70; 188160 → 0.18); images = `problem.dataset_bytes` / 2^20 = 359.
µs/update = median `confirmed.<m>[*].elapsed` / `steps`: SAGA 275, SAGA–Muon 450. Selected rules: `selected.<m>`
(`rate` 1.25, `decay` 1.0 for the Euclidean methods; `rate` 0.04, `decay` 0.85 for the polar ones). Updates at first
gap below 1e-3 for the three Euclidean methods: `summaries.<m>.targets["0.001"].median_among_hits[0]` = 6094.
Reference: `reference.gap_upper_bound` = 1.94e-11 (P:727 rounds to 1.9e-11); `reference.objective`,
`reference.gradient_frobenius`.

---

## Section 6. Conclusion and limitations (0.25 page, 170 words)

Claims:
1. Summary in the talk's three lines: Muon's nonlinear map can introduce a systematic bias; variance reduction restores
   the desired fixed point, with convergence proved under stated conditions; in our experiments it improved accuracy
   (to $10^{-29}$) and data-pass efficiency (11-59% fewer passes). (T:398-401; P:835-840)
2. Limitations: strongly convex objectives, synthetic data of moderate size plus one real dataset; M5-M7 rest on two to
   four instances and one to three draws; counts are in gradients, not factorizations. (P:825-828)
3. Theorem thm:smd assumes additive noise, deterministic lengths and no momentum; Proposition prop:offset is formal;
   the fastest cooldowns sit next to a cliff, nothing explains the critical $q$. (P:829-831)
4. Prop:schedule holds at cooldowns $10^4$-$10^6$ times slower than those used. (P:805-807)
5. Memory: an $n\times K$ table for a GLM layer; $n\times K\times d$ when gradients are not rank one; needs a fixed,
   revisited dataset; deep networks not covered. (T:639-640; T:652; T:404; QA:364-372)
6. NeurIPS checklist items (template `paper/neuroips_template/checklist.tex`): reproducibility and AI-use statement
   from P:842-849. (2026-12-12: checklist removed for the preprint; the statement is Appendix K.)

---

## Figures

### Recommended for the body (4)

| # | File | Script | What it shows | Supports |
|---|---|---|---|---|
| Fig. 1 | `paper/figures/figR1_classical` (or the talk variant `slides/new_figures/figR1_classical_talk`, minimizer written $W_\ast$) | `paper/scripts/make_figR1_classical.py` (talk variant: `slides/new_figures/scripts/make_figR1_classical_talk.py`) | SAGA at the textbook step, ridge logistic, $n=1000,d=50$: (a) certified bound, a-posteriori bound and run; (b) exact/certified exponent vs κ; (c) share of the gap per inequality (caption P:378-381) | Section 2, claims 6-8 (C1-C2). Data `results/B3_summary.json`, `results/B3.pkl` (PR:30) |
| Fig. 2 | `paper/figures/figP3_noise` | `paper/scripts/make_figP3_noise.py` | (a) constant-length floors (M1); (b) batch one on a skewed finite sum: minibatch polar steps → $W_{LAD}$, SAGA estimator → $W_{LS}$; (c) $b\times$offset vs $b$: mean-field zeros, runs, SAGA (caption P:567-574) | Section 3 claims 11-14 (bias and its $1/b$ size) and Section 4 claims 5-6 (fix). Data `muon/results/M3_summary.json`, `M6_summary.json`, `muon/theory_checks/paper_figures_data.json` (PR:32) |
| Fig. 3 | `paper/figures/figP4_recipe` | `paper/scripts/make_figP4_recipe.py` | (a) recipe with/without table, floors $10^{-29}$/$10^{-18}$ vs freeze; (b) passes to $10^{-6}$ vs $b$: spectral, control, SAGA/B-SAGA; (c) passes to $10^{-9}$, independent vs permutation (caption P:616-624) | Section 4 claims 9-12 (M5, M6, M7). Data `M9_summary.json`, `M5b_summary.json`, `M9b_summary.json`, `M9_law.pkl` (PR:33) |
| Fig. 4 | `paper/figures/figP5_mnist` | `paper/scripts/make_figP5_mnist.py` | MNIST: gap vs passes, five methods, median and IQR, certified error of $F_{\mathrm{ref}}$ (caption P:739-742) | Section 5.2 claims 5-7 (M8). Data `muon/results/SVRG_mnist.json` (PR:34) |

Alternatives if the authors prefer the talk figures: replace Fig. 2 by `slides/new_figures/figM2_bias_law`
(`slides/new_figures/scripts/make_figM2_bias_law.py`; digits, excess loss vs $b_{\mathrm{eff}}$ against the
$g_\ast/b_{\mathrm{eff}}$ prediction; requires adopting the companion bias law, Open question 2), and Fig. 3 by
`slides/new_figures/figM3_table_floor` + `figM4_passes` (`make_figM3_table_floor.py` = panel (a) of Fig. 3 in talk
colours; `make_figM4_passes.py` = all eight $b=16,32$ ratios to SAGA/B-SAGA from
`M9_summary.json` `A.<instance>.cells.<b>.compare`). Fig. 3 as recommended already contains both.

### Appendix figures

| File | Script | What it shows | Supports |
|---|---|---|---|
| `slides/new_figures/figM1_saga_vs_sgd` | `slides/new_figures/scripts/make_figM1_saga_vs_sgd.py` | SGD stalls at a floor, SAGA does not, same step $1/(4R^2)$, ridge logistic $n=50$, 20 seeds (re-simulated) | Intro claim 2 (T:127-146) |
| `slides/new_figures/figM2_bias_law` | `slides/new_figures/scripts/make_figM2_bias_law.py` | real-data check of $g_\ast/b_{\mathrm{eff}}$ (digits, $4\times16$) | Section 3 claim 16 (optional) |
| `slides/new_figures/figM3_table_floor` | `slides/new_figures/scripts/make_figM3_table_floor.py` | = Fig. 3(a), larger | M5 |
| `slides/new_figures/figM4_passes` | `slides/new_figures/scripts/make_figM4_passes.py` | all eight minibatch ratios to SAGA/B-SAGA | M6 |
| `slides/new_figures/figS1_bias_mechanism` | `slides/new_figures/scripts/make_figS1_bias_mechanism.py` | planar toy ($1\times2$, polar = normalization): noise averages to zero, its directions do not; offset ~ $1/b$ | Section 3 claims 4, 9, 11 (illustration) |
| `slides/new_figures/figS2_bias_curvature` | `slides/new_figures/scripts/make_figS2_bias_curvature.py` | same gradient offset costs more in flat directions: $F(W_\infty)-F_\ast=\frac12\inner g{H^{-1}g}$ | Section 3, consequence of thm:smd (T:543-547) |
| `paper/figures/figE3_polar_median` | `paper/scripts/make_figE3_polar_median.py` | plane ($K\times d=2\times1$): polar steps → geometric median, with a SAGA table → minimizer; offset vs $b$ (vector case only) | thm:smd, prop:comp(c),(d), M1, M5 (PR:65) |
| `paper/figures/figE4_recipe_pipeline` | `paper/scripts/make_figE4_recipe_pipeline.py` | SAGA, Muon, recipe on one skeleton estimator → map → step | eq:recipe (PR:66) |

Not recommended: `paper/figures/figP2_geometry` (M3/M4 geometry; dropped with C5/M4).

### NEW figures (proposals, NOT yet drawn)

- **N1. "Where the spectral map pays": ratio vs batch size.** From `muon/results/M9_summary.json`, keys
  `A.<instance>.cells.<b>.compare.ratios` with `<instance>` in `soft-cond, ls-cond, ls-orth, soft-sq` and `<b>` in
  `1, 16, 32`; plot `spectral/control` (all three $b$) and `spectral/euclid` ($b=16,32$; `None` at $b=1$, part A did not
  rerun SAGA at $b=1$) against $b$, one line per instance. Shows in one panel that the ratio to the control is about 1
  at $b=1$ (0.92-1.06) and drops to 0.58-0.93 with minibatches. Supports M6 (P:685-691). Values checked: e.g.
  `ls-cond`, b=32: control 0.58, euclid 0.41.
- **N2. MNIST against wall-clock time.** From `muon/results/SVRG_mnist.json`, `confirmed.<m>[*].points`, column 2
  (seconds) on x and column 3 (gap) on y (`protocol.checkpoint_columns`), median over the five seeds as in
  `median_curve` of `paper/scripts/make_figP5_mnist.py`. Supports P:762-763 (SAGA-Muon reaches $10^{-6}$ in 4.7 s vs
  7.3 s for SAGA despite 450 vs 275 µs per update) and answers the "passes, not compute" caveat on real data.
- **N3. Bias and fix on one finite sum.** From `muon/theory_checks/paper_figures_data.json`, keys `noise_trace`
  (`mb_to_lad`, `mb_to_ls`, `saga_to_ls`, `dist_lad_ls`, `checkpoints`) and `noise_offsets` (`rows`): left, distance
  to $W_{LS}$ and $W_{LAD}$ vs iterations for minibatch polar steps and the SAGA estimator; right, $b\times$offset vs $b$
  with and without the table. This is a 2-panel recut of Fig. 2(b)-(c) that drops panel (a) and makes the
  bias -> fix storyline a single figure (QA:255-260 notes it is the only experiment with both on the same finite sum).

---

## Bibliography keys for the 5-page version (25; all in `paper/paper_saga_to_muon.bib`)

- **Intro (10):** `johnson2013accelerating`, `defazio2014saga`, `bach2024learning`, `jordan2024muon`,
  `bernstein2024old`, `liu2025marsm`, `li2026implicit`, `xie2026muon`, `chen2026when`, `kovalev2020dont`.
- **Section 2 (0 new):** `bach2024learning`, `defazio2014saga` (already listed).
- **Section 3 (8):** `duchi2012randomized`, `minsker2015geometric`, `maddison2021dual`, `balles2020geometry`,
  `chen2020distributed`, `cardot2013efficient`, `cornish1938moments`, `do2026muon`.
- **Section 4 (6):** `jawanpuria2026constant`, `cutkosky2019momentum`, `driggs2019biased`, `ma2026preconditioning`,
  `huang2026muon`, `mokhtari2018surpassing`.
- **Section 5 (1):** `lecun1998gradient` (+ `johnson2013accelerating`, `kovalev2020dont`).
- **Appendix only (not counted):** `hird2025quantifying`, `sidford2018coordinate`, `dragomir2021fast` (no-free-lunch
  theorem and remarks, P:444-449); `na2023hessian` (eight data sets, P:392-394); `goffin1977convergence`,
  `ying2017variance`, `zhu2026short`, `qin2023convergence` (prior work, P:815-818); `jiang2026adaptive` (in block 3.B,
  P:342: keep it if block 3.B is copied verbatim, or drop it from the citation); `lau2025polargrad`,
  `carlson2015stochastic` (in block 3.A, P:212-213: same rule).

---

## Dropped from the long paper (one line each)

- Table `tab:sota` (P:144-190): a full-page state-of-the-art table; its content is reduced to Intro item 5 and Section 4
  item 13.
- Table `tab:link` (P:774-801): replaced by the storyline itself; Table 1 slot goes to MNIST.
- Status-of-claims section (P:362-369): replaced by inline [p]/[e]/[f] wording.
- Polar-step anatomy, eq. `eq:polar-repr` and its paragraph (P:321-327, P:404-410): a second geometry result, off the
  bias storyline.
- (C4) analysis cannot repair the worst case and the lower bound (P:413-419): off storyline.
- (C5) and Theorem thm:nfl in the body (P:420-449): one sentence only, statement and proof to the appendix (imposed).
- Geometries paragraph, (M3), (M4), Figure P2 (P:331-337, P:451-480): geometry/metric comparisons, not the bias fix.
- Katyusha comparison in (C3) (P:399-401) and the eight Na et al. data sets (P:392-394): secondary measurements.
- Proposition prop:comp(d), least-distances limit (P:522-527, P:533-534, P:538-542): appendix; body uses only its
  numerical consequence (Fig. 2(b)).
- (M2) MISO in disguise (P:594-598): batch-one nuclear-scaled step, not the recipe; appendix at most.
- Nuclear-scaled length rule and clipped length (P:211-213, P:351-353, P:591-593): the fix uses fixed lengths; one
  clause in Section 4 claim 6.
- Second paragraph of (M6), nuclear-scaled SAGA-Muon at resolved steps (P:693-698): secondary.
- Linear-SAGA sampling-order model in (M7) (P:706-718): explanation of M7, appendix.
- Prior-work paragraph details (P:812-821): condensed to two sentences.
- Reproducibility paragraph (P:842-849): moves to the checklist / appendix (Appendix K; checklist removed 2026-12-12).

---

## Appendix plan (no page limit)

A. SAGA proof as exact identity + I1-I6 (P:217-312), protocol (P:314-319), C1-C3 (P:384-402).
B. No-free-lunch theorem thm:nfl (renamed 2026-12-12: "no norm improves the conditioning"): statement P:429-435, proof P:436-442, remarks P:444-449 (+ optionally `figE2_nfl_plane`,
   `paper/scripts/make_figE2_nfl_plane.py`).
C. Theorem thm:smd: statement P:490-502, proof sketch P:503-511, remarks P:513-515, example P:486-488.
D. Proposition prop:comp: statement P:517-527, proof P:528-535, remarks P:537-542.
E. Proposition prop:offset: statement P:544-553, derivation P:555-562, checks P:577-583.
F. Proposition prop:schedule: statement P:643-662, sketch P:663-672, limits P:674-682, full proofs NT:525-739 (F12-F14).
G. Extra experiments: M1, M2 (P:586-598), M5 batch-one details (P:636-640), M6 second paragraph (P:693-698), M7 model
   (P:706-718), protocol (P:348-360).
H. Extra figures (list above).

---

## Open questions for the authors

1. **SAGA bound prefactor.** Slide 4 prints $(1+\frac n4)$ in Bach's bound (T:156) while its own caption and the paper
   use the proof's $1+3n/16$ (T:163; P:311-312). Which goes in Section 2? The outline uses the paper's.
2. **Which bias law?** The long paper states only the formal i.i.d.-entries law (prop:offset, no momentum, P:544-553);
   the talk presents $g_\ast/b_{\mathrm{eff}}$ with momentum as proved, with a real-data check (T:277-287, T:493-528,
   SR:76-77), from the companion bias-law study (`paper/bias_law/`), which is not in `paper_saga_to_muon.bib`. Use
   prop:offset + Fig. P3 (outline default), or adopt the companion law + figM2 (needs a citation to an anonymous
   companion submission)?
3. **Freeze level without a table.** The paper says 8%-34% (P:634, two instances, three estimators); the talk says
   8-15% (QA:377-378, least squares only). The outline uses the paper's with its scope; confirm.
4. **"Muon's recipe" naming.** The imposed storyline says "Muon's recipe", but QA:185-193 warns that the geometric
   cooldown and momentum 0.9 are the authors' choices (Muon's reference runs decay linearly). Keep the paper's
   "Muon's own recipe" heading (P:601) or rename to "Muon's fixed-length step on a geometric cooldown"?
5. **"Full proofs in the appendix".** The long paper contains only proof sketches for thm:smd (P:503-511) and
   prop:schedule (P:663-672); full proofs are in `muon/notes_theory.md` F12-F14 (NT:525-739, Markdown) and, for thm:smd,
   in the archived `archive/muon/notes_spectral_theory.pdf` (P:364, P:6), which was not read for this outline. Should
   the appendix transcribe those notes (and who checks the transcription), or keep the sketches?
