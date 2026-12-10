# Brief: the bias law of Section 3 (thm:beff, eq:biaslaw)

For the writer of `sections/` Section 3 ("Muon's bias"). Pointers: `TM:a-b` = `paper/bias_law/icml/twomoment.tex`
(the companion, cited `\citet{companionI}`); `ST:` = `theory/bias_law/shared/statements.tex`; `PF/<file>:` =
`theory/bias_law/proofs/<file>.tex`; `EX:` = `paper/bias_law/icml/exp_section.tex`; `NB:` =
`results/bias_law/NUMBERS_twomoment.md`; `P:`, `T:`, `QA:`, `SR:`, `SS:` as in `outline.md:11-13`;
`M2:` = `slides/new_figures/scripts/make_figM2_bias_law.py`; `RN:` = `theory/bias_law/notes/polar_bias.tex`.

Macros: `paper/neurips/main.tex:29-54` defines `\polar`, `\nnuc`, `\nF`, `\E`, `\inner`, `\ones`, `\Med`
(= `\operatorname{Med}_\ast`) but NOT the companion's `\gs`, `\beff`, `\cref`, `\He` (TM:26 loads them from
`theory/bias_law/shared/macros.tex:25-26`). Rule 6 forbids new macros: write `g_\ast` and `b_{\mathrm{eff}}` in full and
use `\ref`.

Theorem numbers in the companion (inferred from the LaTeX order, shared counter TM:12-21, PDF not checked):
thm:conv = Theorem 1, Assumption A = ass:N, thm:cf = 2, thm:beff = 3, thm:state = 4, thm:two = 5, thm:a1 = 6,
cor:dim = Corollary 7.

---

## 1. The statements (verbatim from twomoment.tex)

### Theorem thm:conv, TM:141-150
```latex
\begin{theorem}[convergence to a norm median]\label{thm:conv}
Let $F$ be strongly convex with Lipschitz gradient, $\nu$ any norm, $(\xi_t)$ i.i.d.\ with $\E|\xi_t|^2<\infty$,
$\beta\in[0,1)$, and $\eta_t=\eta_0(t+t_0)^{-\theta}$ with $\frac12<\theta\le1$. Let
$M_t=\beta M_{t-1}+(1-\beta)(\nabla F(W_t)+\xi_t)$ and $W_{t+1}=W_t-\eta_tO_t$ with $O_t\in\partial\nu(M_t)$ any
non-anticipating measurable choice. Then, almost surely,
\[
\nabla F(W_t)\longrightarrow G_\infty\in\arg\min\psi_{N_\beta}=-\Med_\nu(N_\beta),
\]
where $N_\beta=(1-\beta)\sum_{j\ge0}\beta^j\xi'_j$ for i.i.d.\ copies $\xi'_j$ of the noise.
\end{theorem}
```
Definitions used: $\psi_\xi(G)=\E[\nu(G+\xi)-\nu(\xi)]$, $\Med_\nu(\xi)=-\arg\min\psi_\xi$ (TM:119-121); direction map
$o$ = odd, 0-homogeneous Borel selection of $\partial\nu$ (TM:117-118).
- Hypotheses: $F$ strongly convex, Lipschitz gradient; any norm (so nuclear norm with $O_t=\polar(M_t)$); noise i.i.d.,
  additive, independent of $W$, finite second moment, no other condition (discrete, lattice, degenerate allowed:
  ST:155-156); momentum $\beta\in[0,1)$ (EMA buffer); steps $\eta_t=\eta_0(t+t_0)^{-\theta}$, $\theta\in(\frac12,1]$.
  The full statement adds $W_t\to(\nabla F)^{-1}(G_\infty)$ and "possibly random" limit (ST:150-153).
- Status: proved in the companion; proof `PF/p_conv.tex:3-81` (appendix C, TM:388-389). Needs no Cramér condition
  (TM:111-112). Exact polar factor only, not Newton-Schulz (TM:354-355).

### Assumption ass:N, used by thm:cf (TM:163 = `\StmtAssN`, ST:42-45)
```latex
$\xi_b=\frac1b\sum_{i\le b}\zeta_i$ with $\zeta_i$ i.i.d.\ in $E$, $\E\zeta=0$, $\E|\zeta|^3<\infty$, covariance
$\Sigma\succ0$, third cumulant tensor $K_3=\E\,\zeta^{\otimes3}$, and Cram\'er's condition
$\limsup_{|t|\to\infty}|\E e^{i\inner t\zeta}|<1$.
```

### Theorem thm:cf, TM:165-171
```latex
\begin{theorem}[Cornish--Fisher law for norm medians]\label{thm:cf}
Let $\nu$ be the $\ell_1$, Euclidean or nuclear norm and let \cref{ass:N} hold. Then
\begin{equation}\label{eq:cf-main}
\arg\min\psi_{\xi_b}=\frac{\gs}b+o\Big(\frac1b\Big),\qquad\gs=-\tfrac16J_\Sigma^{-1}T_\Sigma[K_3],
\end{equation}
in the sense that every minimizer is within $o(1/b)$ of $\gs/b$.
\end{theorem}
```
Definitions (TM:127-135): $\psi_\Sigma=\psi_{Z_\Sigma}$, $Z_\Sigma\sim N(0,\Sigma)$, $J_\Sigma=\nabla^2\psi_\Sigma(0)$,
$T_\Sigma[K_3]=\nabla^4\psi_\Sigma(0)[K_3,\cdot\,]$ ("three of the four slots are contracted with $K_3$");
$\gs=-\tfrac16J_\Sigma^{-1}T_\Sigma[K_3]$ (eq:gs, TM:134-135), "linear in $K_3$" (TM:137).
- Hypotheses: norm in {$\ell_1$, Euclidean, nuclear} only; ass:N (i.i.d. samples, mean 0, third moment, $\Sigma\succ0$,
  Cramér's condition). No momentum ($\beta=0$), no iteration: a statement on the minimizers of $\psi_{\xi_b}$.
  Full statement (ST:158-164): for every $\epsilon>0$ there is $b_0$ with $\arg\min\psi_{\xi_b}\subset B(\gs/b,\epsilon/b)$
  for $b\ge b_0$.
- Status: proved in the companion; proof `PF/p_cf.tex:39-51`, using lem:osc (`PF/p_cf.tex:2-21`), lem:edge
  (`PF/p_cf.tex:23-37`) and lem:gauss (`PF/p_gauss.tex:2-38`). lem:edge rests on a quoted theorem, "Theorem~20.1 of
  \citet{br} with $s=3$" (`PF/p_cf.tex:30`; TM:333-335). Caveat of the authors: "this proof quotes a classical
  Edgeworth theorem (Bhattacharya–Rao, Thm 20.1) whose exact form we have not re-read in the original" (QA:32-33).

### Theorem thm:beff, TM:180-186
```latex
\begin{theorem}[momentum: the skewness-effective batch size]\label{thm:beff}
Under the assumptions of \cref{thm:cf}, for the filtered noise $N_\beta=(1-\beta)\sum_k\beta^k\xi_b^{(k)}$,
\[
\arg\min\psi_{N_\beta}=\frac{\gs}{\beff}+o\Big(\frac1b\Big),\qquad\beff=b\,\frac{1+\beta+\beta^2}{1-\beta^2}.
\]
More generally, a linear filter with weights $w_k$ replaces $1/b$ by $\rho_3/(\rho_2b)$, $\rho_p=\sum_kw_k^p$.
\end{theorem}
```
- Hypotheses: those of thm:cf (norm in {$\ell_1$, Euclidean, nuclear}, ass:N incl. Cramér); independent batch means
  $\xi_b^{(k)}$; the body does not state the range of $\beta$; the full statement (ST:248-258) asks fixed real weights
  with $\sum_k|w_k|<\infty$, $w\ne0$, and gives the EMA case $w_k=(1-\beta)\beta^k$ (so $\beta\in[0,1)$ as in
  thm:conv). It also names the comparison: "not the variance-effective one $b\,\frac{1+\beta}{1-\beta}$" (ST:257).
- Status: proved in the companion; proof `PF/p_cf.tex:53-62` (regrouping into a batch mean of $Y_i=\sum_kw_k\zeta_{k,i}$,
  covariance $\rho_2\Sigma$, third cumulant $\rho_3K_3$, Cramér inherited; then thm:cf). Same quoted-theorem caveat.
- The combination with thm:conv is stated in prose only, not as a theorem: "Combined with \cref{thm:conv}:
  \emph{the gradient at the limit of \eqref{eq:muon} is $\gs/\beff$ to first order.}" (TM:190-191; also abstract
  TM:51-52). eq:muon (TM:68-73) is the EMA buffer + exact polar step.
- Factors (TM:188-190): "At $\beta=0.9$ the two factors are $19$ and $14.3$; at $\beta=0.95$, $39$ and $29.3$."

### Theorem thm:two (TM:225-243), one paragraph
For $K,d\ge2$, the nuclear norm and covariance $\sigma^2I$, $g_\ast$ depends on the third cumulant only through two
matrix moments: $\gs=\frac1{6\sigma^2}\big(a_1\E[\zeta\nF\zeta^2]+a_2\E[\zeta\zeta^\top\zeta]\big)$ (eq:two-main,
TM:238-240), with $a_1,a_2$ explicit rational functions of $K,d$ and of one Gaussian constant
$q_{K,d}=\E\sum_{i\ne j}s_is_j/(s_i+s_j)\,/\,\E\sum_is_i$ ($s_i$ singular values of a standard Gaussian $K\times d$
matrix; eq:q-main, eq:a-main, TM:228-236); also $q\in(0,\frac{\min(K,d)-1}2)$ and $\nabla^4\psi_I(0)[D,D,D,D]<0$
(TM:241-242). Isotropic covariance is required (limitation (1), TM:350-352). The sign $a_1<0<a_2$ is the separate
thm:a1 (TM:260-265). Status: proved; proof `PF/p_two.tex:2-47` (lem:count `PF/p_two.tex:49-60`); thm:a1 proof
`PF/p_a1.tex:2-47`, computer-assisted for $K\ge3$ (TM:271-273; limitation (5), TM:355).

### Corollary cor:dim (TM:281-288), one paragraph
For noise with independent entries of variance $\sigma^2$ and third cumulant $\kappa_3$,
$\gs=\frac{\kappa_3}{6\sigma^2}(a_1+a_2)\ones\ones^\top$ with $a_1+a_2=\frac{3(3+2q_{K,d})}{(K+2)(d+2)}$ and
$\frac3{K+d+1}<a_1+a_2<\frac3{\max(K,d)+2}$ (TM:282-287). Reading (TM:289-291): per entry, sign descent has offset
$\kappa_3/(6\sigma^2b)$; orthogonalization divides it by a factor between $(\max(K,d)+2)/3$ and $(K+d+1)/3$, "about
$\frac5{12}\max(K,d)$ for large square matrices"; "The bias of Muon per entry is small because the matrix is large, not
because the noise is symmetric." Hypotheses: $K,d\ge2$ (ST:218), plus those of thm:cf. Status: proved;
`PF/p_two.tex:62-66` (value from thm:two(c), upper bound from $q<\frac{r-1}2$, lower bound = thm:a1, hence
computer-assisted for $K\ge3$).

---

## 2. Recommended condensed statement (7 lines, label thm:beff)

```latex
\begin{theorem}[bias law, \citet{companionI}]\label{thm:beff}
Let $F$ be strongly convex with Lipschitz gradient, $\xi_t$ i.i.d.\ means of $b$ i.i.d.\ samples $\zeta$ with $\E\zeta=0$, $\E|\zeta|^3<\infty$, covariance $\Sigma\succ0$, third cumulant $K_3=\E\,\zeta^{\otimes3}$ and Cram\'er's condition,
$\beta\in[0,1)$, $\eta_t=\eta_0(t+t_0)^{-\theta}$ with $\frac12<\theta\le1$, $M_t=\beta M_{t-1}+(1-\beta)(\nabla F(W_t)+\xi_t)$ and $W_{t+1}=W_t-\eta_t\polar(M_t)$.
Then, almost surely, $\nabla F(W_t)\to G_\infty$, a point of $-\Med(N_\beta)$, $N_\beta=(1-\beta)\sum_{j\ge0}\beta^j\xi'_j$, and
\begin{equation}\label{eq:biaslaw} G_\infty=\frac{g_\ast}{b_{\mathrm{eff}}}+o\Big(\frac1b\Big),\qquad g_\ast=-\tfrac16J_\Sigma^{-1}T_\Sigma[K_3],\qquad b_{\mathrm{eff}}=b\,\frac{1+\beta+\beta^2}{1-\beta^2}, \end{equation}
with $J_\Sigma=\nabla^2\psi_\Sigma(0)$, $T_\Sigma[K_3]=\nabla^4\psi_\Sigma(0)[K_3,\cdot\,]$, $\psi_\Sigma$ the nuclear norm smoothed by $N(0,\Sigma)$.
\end{theorem}
```
Verbatim parts: hypotheses from TM:142-143 and ST:43-45; the recursion TM:144; $N_\beta$ TM:149; $g_\ast$, $J_\Sigma$,
$T_\Sigma$ TM:130, TM:135, TM:168; $b_{\mathrm{eff}}$ TM:183. "the nuclear norm smoothed by $N(0,\Sigma)$" is the talk's
wording (T:496); the companion writes $\psi_\Sigma=\psi_{Z_\Sigma}$, $Z_\Sigma\sim N(0,\Sigma)$ (TM:127-128).

Simplifications (say them, e.g. in a footnote or the sentence after the theorem):
- (S1) The theorem merges thm:conv, thm:cf and thm:beff; the companion states the merge only in prose (TM:190-191).
- (S2) Nuclear norm and $O_t=\polar(M_t)$ only (thm:conv: any norm and any subgradient selection; thm:cf/thm:beff:
  also $\ell_1$, Euclidean).
- (S3) "$G_\infty=g_\ast/b_{\mathrm{eff}}+o(1/b)$" stands for "every point of $\arg\min\psi_{N_\beta}$ is within
  $o(1/b)$ of $g_\ast/b_{\mathrm{eff}}$ as $b\to\infty$" (TM:170; ST:162, ST:252). $G_\infty$ may be random (ST:151).
- (S4) The noise is additive and independent of $W$ (TM:356); Cramér excludes minibatch noise of a finite data set
  (TM:108-111). The discrete case is in `companionII`, which is NOT a citable key here (WRITER_BRIEF rule 5).
- Status word: "proved in \citet{companionI}" (with a quoted Edgeworth theorem: QA:32-33); not proved in this paper.
- The neurips `\Med` is $\operatorname{Med}_\ast$ (main.tex:41) = the companion's $\Med_\nu$ for $\nu=\nnuc\cdot$ (TM:125).
- If 8 lines are too many: drop the last line and write "$g_\ast$ depends only on $\Sigma$ and $K_3$, linearly in
  $K_3$ (TM:137)"; then define $J_\Sigma,T_\Sigma$ in the appendix.

---

## 3. Relation to Proposition prop:offset (P:544-562)

- prop:offset hypotheses (P:545-546): mean of $b$ i.i.d. centred matrices with i.i.d. entries of variance $\sigma^2$,
  third cumulant $\kappa_3$, "non-lattice law"; result $G_b^\dagger=\frac{\kappa_3}{6\sigma^2b}\cdot
  \frac{a_{K,d}}{c_{K,d}}\ones\ones^\top+o(1/b)$ (P:548-549), formal (P:557). $\beta=0$, no momentum.
- In twomoment.tex: NOT stated. TM never mentions prop:offset, $a_{K,d}$ or the long paper; cor:dim (TM:281-288) is the
  same i.i.d.-entries case but written with $a_1+a_2$.
- In the talk and Q&A (closest wording): "The 12-page paper states the i.i.d.-entries case as a formal expansion."
  (T:515-516 aside on A2; QA:33-34 identical.)
- Explicit identification, in a research note only (not the companion paper):
  `RN:349-356`: "For i.i.d.\ entries ... (the case of \cite[Proposition~4]{manuscript}), $\cA=\cB=\kappa_3\ones\ones^\top$
  and the constant $a_{K,d}/c_{K,d}$ of the manuscript is $\frac{a_{K,d}}{c_{K,d}}=a_1+a_2=\frac{3(3+2q_{K,d})}{(K+2)(d+2)}$"
  (also RN:65-66). Proposition 4 of the long paper is prop:offset (fourth numbered statement: thm:nfl P:429, thm:smd
  P:490, prop:comp P:517, prop:offset P:544; shared counter P:44-45).
- Caveats for the one clause "i.i.d.-entries special case": (a) it is the special case of thm:cf + cor:dim with
  $c_{K,d}=m_1/(Kd)$ (ST:170 = P:549) and $a_{K,d}=c_{K,d}(a_1+a_2)$; that last identity is stated only in RN:353;
  (b) prop:offset assumes "non-lattice", thm:cf assumes Cramér's condition, which is stronger: the special case holds
  under Cramér; (c) $c_{K,d}$ coincides (ST:170 vs P:549), consistent at $K=1$: $3/(d+2)$ (P:559-560 and ST:195).
  Suggested clause: "Proposition~\ref{prop:offset} of \citet{...} is its i.i.d.-entries case at $\beta=0$ (formal)"
  matches WRITER_BRIEF ("mentioned in one clause as the i.i.d.-entries special case (formal)").

---

## 4. Real-data check behind figM2_bias_law (talk slide 7, T:297-324; figure at T:317, caption T:319)

- Data set: sklearn `load_digits`, $n=1797$, $d=16$ leading principal components of standardised pixels (centred, not
  whitened), $K=4$ fixed random orthonormal projections (default_rng(0)) of the centred one-hot labels, $\lambda=0.001$
  (NB:84; EX:83-85: "ridge-regularized least squares on the \texttt{digits} data set"; $W\in\R^{4\times16}$, EX:75).
  So yes: ridge multi-output least squares, $4\times16$ (M2:7). Why $K=4$: NB:85.
- Runs: batches with replacement, exact polar (batched SVD), $\eta_t=0.02(1+t/300)^{-0.75}$, start $W=0$ (NB:89); no
  table, decaying steps (M2:8; QA:64). For $b>n$ "batches larger than the data set, drawn with replacement" (EX:90).
- Axes (M2:46-61): x = "effective batch size $b_{\mathrm{eff}}$" (log, 3 to $5\cdot10^4$); y = "excess loss" (log,
  $10^{-11}$ to 1). Dashed line: prediction $\inner{g_\ast}{H^{-1}g_\ast}/(2b_{\mathrm{eff}}^2)$, "no fitted constant"
  (M2:9-10, M2:46-47). Dots: no momentum; squares: momentum 0.9 (M2:48-51).
- Data files and keys (M2:33-42):
  - `results/bias_law/figure_data/fig_digits.json`: `pred_excess_coef` (coefficient of the dashed line $=\frac12
    \inner{g_\ast}{H^{-1}g_\ast}=1.6145$, NB:87); `rows[*]` with `beta` (0.0 or 0.9), `b_eff` (x), `excess` (y).
  - `results/bias_law/figure_data/fig_digits_largeb.json`: `state[*]` with `b > 512` (b = 2048, 8192, 32768), x = `b`,
    y = `all.loss_ratio * pred_excess_coef / b**2` (β = 0 only). Keys `frozen` (noise frozen at $W_\ast$) not used.
- Numbers:
  - "within 15 % for b_eff ≥ 2048": QA:18-19 ("the excess loss agrees with ⟨g*, H⁻¹g*⟩/(2 b_eff²) to within 15 % for
    b_eff ≥ 2048, with no fitted constant"); SR:80; SS:62 ("within fifteen percent at large batches"). Data:
    EX:90-91 ("the excess loss is $11$ to $15\%$ above ... over these batch sizes", $b=2048,8192,32768$); M2:12
    ("1.11-1.15 for b >= 2048"); `fig_digits_largeb.json` `state[*].all.loss_ratio` = 1.1475, 1.1127, 1.1485.
    NOT in NB: NB:111 and NB:115 say the $b=2048$ run was interrupted (NB is older than EX on this point).
    Only $\beta=0$; no $\beta=0.9$ point reaches $b_{\mathrm{eff}}\ge2048$ (largest 1825.7, ratio 1.397: NB:105).
  - "up to 5x off at small batches": QA:20 ("For small batches (b_eff between 32 and 512) it is off by up to a factor
    of 5"); SR:80; M2:12 ("2-5 times above the prediction for b_eff between 64 and 512"). Data NB:96-99 (β = 0,
    excess-loss ratio 2.577, 4.051, 4.816, 2.571 at b = 32, 64, 128, 512); EX:93-94 says "by a factor up to $2.2$ at
    $b=128$ ($4.7$ in excess loss)" -- 4.7 (EX:94) vs 4.816 (NB:98): discrepancy, unresolved. Below $b_{\mathrm{eff}}=32$
    the points are BELOW the prediction: ratio 0.160 at b = 4, 0.529 at b = 8 (NB:93-94), so "up to 5x" must keep the
    range "b_eff between 32 and 512".
  - β = 0.9 "divides variance by 19 and bias by 14.3": TM:188-190 ("At $\beta=0.9$ the two factors are $19$ and
    $14.3$"); T:527; QA:47-48; QA:380. Synthetic check: $b_{\mathrm{eff}}$-normalisation gives 1 "within ~1% for
    b >= 4" (NB:67), "within $2\%$ ... for $b\ge4$" (EX:63), frozen noise, $2\times3$, Exp(1)−1 entries (NB:50).
  - Direction on digits: cosine reaches 0.997 at large b (EX:91-92); $\nnuc{g_\ast}=3.80\pm0.01$ (EX:86; NB:87).
  - Status: measured [m] (SR:80; QA:4 rule). One problem only (QA:64).

---

## 5. Wordings the Q&A notes forbid or correct

- "The bias law predicts the 8–15 %" (QA:387; QA:113 "Do not say that the bias law predicts the 8–15 %"; outline:23).
  The freeze of slide 9 is "another effect" (QA:68), "not the freeze of slide 9" (QA:312), "Not as such" (QA:107-113).
- Do not call the law exact: "Is the bias law exact? No. It is a leading-order law" (QA:17-18). EX:102-103: "an
  asymptotic statement whose range of validity, on this problem, is $\beff\gtrsim2\cdot10^3$".
- Do not say the theorem covers finite sums / W-dependent noise as such: "The median theorem assumes additive noise"
  (QA:37); the W-dependent result is local, zeros of the mean field (QA:37-39).
- Do not say momentum fixes the bias: "Only partly" (QA:47).
- Do not present the proof without its caveat: quoted Bhattacharya–Rao theorem not re-read (QA:32-33); prop:offset
  stays "formal" (QA:33-34; P:544).
- Do not say the fix was tested on the digits problem (QA:255-256: "No").
- General rule: label each statement proved / measured / conjectured, do not go beyond the notes (QA:4-5).
- (Not specific to the law, QA:382-393: "the best Euclidean method", "Muon's own schedule", "each curve at its own
  tuned cooldown", "cheaper", "averaging over the indices explains the speed", "we need 10⁻²⁹", "the first
  variance-reduced Muon".)
- No hit for "freeze"/"predict" beyond QA:68, 107-113, 312, 387; no forbidden wording found for "bias law" beyond these.

---

## 6. Open points (talk vs companion)

1. Momentum in the figure's excess-loss prediction. Talk/figure use $\inner{g_\ast}{H^{-1}g_\ast}/(2b_{\mathrm{eff}}^2)$
   for β = 0.9 (M2:9, M2:46; EX:78). The companion proves the excess-loss formula only for the zero of the mean field
   without momentum (thm:state, TM:193-204; "locates zeros of the mean field without momentum", TM:356-357) and does
   not prove that the iteration converges to it for W-dependent noise (TM:216-218). For β>0 and W-dependent noise it is
   a conjecture tested numerically.
2. Digits noise is discrete and W-dependent: outside thm:cf (Cramér) and thm:conv (additive, W-independent)
   (TM:356-358; EX:87-88 "away from their idealizations"). Talk A2 claims "for the nuclear norm also for every bounded
   law, lattice included" (T:501-502; QA:31-32): this is companionII (TM:108-112), not companionI, and not citable here.
3. Collapse on $b_{\mathrm{eff}}$. M2:62-63 (code comment) says "the two series collapse on b_eff, which is the point
   of drawing both"; the companion says the opposite on digits: "the two curves do not collapse onto one function of
   $\beff$ in the transient regime" (EX:100-101; NB:111). Do not caption Fig. 2(a) with "collapse". (The collapse holds
   on synthetic frozen noise: T:527-528, NB:67.)
4. "Larger batches shrink the bias, but never remove it" (T:287 = T:313; SS:63): the companion has $g_\ast=0$ for
   symmetric noise (T:309; TM:78-79) and noise laws with nonzero skewness but $g_\ast=0$ to first order
   (cor:compare(iii), TM:308-309). "Never" holds only when $g_\ast\ne0$; the law is first order in $1/b$.
5. "$g_\ast$: noise skewness" (T:309): $g_\ast$ is linear in $K_3$ but sees it only through $a_1\cA+a_2\cB$ for
   isotropic $\Sigma$ (TM:305-310), and through $J_\Sigma,T_\Sigma$ in general; not "the skewness" as one number.
6. "With decaying steps, Muon stops where $\nabla F(W_\infty)=-\operatorname{median}(\text{noise})$" (T:300): with
   momentum it is a median of the filtered noise $N_\beta$, not of the noise (TM:147-149); steps must be
   $\eta_0(t+t_0)^{-\theta}$, $\theta\in(\frac12,1]$; "Muon" means exact polar with EMA momentum (TM:68-74; Newton-Schulz
   excluded, TM:354-355). Muon's fixed-length step on a geometric cooldown (the recipe) is NOT covered.
7. Quantitative status of 15 %: QA:18-19 says "agrees ... within 15 % for b_eff ≥ 2048"; the data are 11-15 % above,
   i.e. systematically above (EX:91), β = 0 only, 3 batch sizes, two of them $b>n$ with replacement.
8. Bib entry: `companionI` in `paper/neurips/refs.bib:584-589` is titled "Where {Muon}-type iterations converge: a
   two-moment law for the bias of normalized stochastic steps"; twomoment.tex's title is "Where Does Muon Converge? The
   Two-Moment Law of the Bias of Orthogonalized Stochastic Steps" (TM:31, TM:35). Title mismatch, for the authors.
9. Long paper vs companion on the dimension factor: P:559-560 gives $\max(K,d)\,a_{K,d}/c_{K,d}\in[1.4,2.8]$ (Monte
   Carlo, ten sizes); the companion gives exact $\max(K,d)(a_1+a_2)$ from 1.36528 (2×2) to 2.85655 (32×128) (NB:11-20)
   and the proved bounds of cor:dim. Not a contradiction, but the two sources quote different sizes.
10. Talk/QA say the law is "proved as b → ∞" (QA:18) and the median limit "proved" (SR:76-77) -- consistent with the
    companion, provided the Edgeworth caveat (QA:32-33) is kept.
