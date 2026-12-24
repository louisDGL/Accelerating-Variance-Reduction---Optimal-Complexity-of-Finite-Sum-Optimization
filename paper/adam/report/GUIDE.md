# Guide for the authors of the report of the Adam study

The report is `paper/adam/report_adam.tex`. It is the final deliverable of the study: one document, in the style of
`paper/paper_saga_to_muon.tex` (read its abstract, its introduction and one "Finding" subsection before writing). Each
section is written by one author in its own files, checked by another agent against the reviewed notes, and
assembled by the orchestrator.

## Who reads it

A student of statistics and machine learning at master's level, their co-authors and their teachers. They know
stochastic gradient descent, Adam and SAGA by name; they have not read the notes of this study. They will defend the
report in front of specialists, so every claim must carry its status and its scope, and every citation must be one
that somebody in the study actually read.

- Lead with the overview: what was asked, what was found, why it matters; details after.
- One idea per sentence. Define every term and symbol at its first use in your section. No chains of technical nouns.
- Say plainly when a result is negative, conditional, numerical only, or already published.

## Files of a section with key `<key>`

| file | content |
|---|---|
| `paper/adam/report/sec_<key>.tex` | the text of the section for the body of the report (no preamble, no `\begin{document}`) |
| `paper/adam/report/app_<key>.tex` | its part of the appendix: secondary results, proof ideas, numerical details |
| `paper/adam/report/refs_<key>.bib` | the BibTeX entries it cites |
| `paper/adam/report/figs/make_fig_<key>.py` | script of its figure; writes `figs/fig_<key>.pdf` and prints the numbers quoted in the text |

Generated files, never edited by hand: `numbers.tex` (macros) and `tab_*.tex`, written by `make_numbers.py` (its header explains
the options and the names of the macros; words on the published methods are in `roster.py`). In the final report the first round
(`app_setting.tex`, `sec_f1` to `sec_f5`, `app_f1` to `app_f5`) is in the appendix; the body is `sec_intro`, `sec_bench`, `sec_carry`,
`sec_algo`, `sec_results`, `sec_discussion`.

Shared files, not to be edited by section authors: `preamble.tex`, `section_test.tex`, `merge_bib.py`, `build.sh`,
`GUIDE.md`, `../report_adam.tex`. If you need a macro that is missing, define it with `\providecommand` at the top of
your section file and say so in your final message.

Test build of one section (from `paper/adam/report/`, into a folder outside the repository):

    pdflatex -interaction=nonstopmode -output-directory=<build> "\def\secfile{sec_<key>}\def\seckey{<key>}\input{section_test}"

## Shape of a "Finding" section

1. `\subsection{Finding k: <a title that states the result>}\label{sec:<key>}`.
2. One paragraph in plain words: the question, the answer, what changes for someone who uses Adam.
3. The setting this section needs, in a few lines (the common notation is below).
4. The main statements, as numbered `theorem` / `proposition` environments, each with its status tag in the heading,
   for example `\begin{theorem}[first-order law; \nat{p}]`. Every hypothesis is inside the statement. After each
   statement, one or two sentences: what it means, where it stops.
5. The evidence: one figure or one table, made from stored result files, with a caption that can be read alone.
6. A paragraph "Published, and what is new": what the prior-art review found, with the reading status of each source.
7. Where it applies, one or two sentences on what was refuted or withdrawn during the contradiction phase.

Length: at most 2.5 pages for `sec_<key>.tex` including its figure or table, at most 2 pages for `app_<key>.tex`.
Proofs stay in the notes. The appendix gives, for each proved statement, the idea of its proof in five to ten lines
and the exact pointer (note, statement). The notes are distributed with the report.

## Rules of rigor (checked by the verifier of your section)

- **Status tags**: `\nat{p}` proved (a complete written proof exists in a reviewed note), `\nat{d}` derived (formal
  computation whose remainder is not controlled), `\nat{n}` numerical, `\nat{h}` heuristic, `\nat{o}` open,
  `\nat{r}` refuted during the study. A statement keeps the tag of the reviewed note. Never raise a tag. A result that
  rests on another paper's unproved-here statement is "conditional on" it, and says so.
- **Source of truth**: the reviewed entry of your notes in `paper/adam/process/STATUS.md` (section "Reviewed
  results"), then the notes themselves (their review logs record what changed). Where they differ from the brief or
  from an earlier summary, the reviewed entry wins.
- **Hypotheses and scope**: copy them exactly (ranges of beta1 and beta2, eps = 0 or not, bounded or not, moments,
  lattice or not, which noise laws were tested, how many runs, which seeds). A numerical claim names its design.
- **Numbers**: copy them from the note or the result file, with the same precision. Round the ends of a range
  outwards. Next to a ratio pooled over runs, print the figure of one run. Give a headline number in every metric
  the section uses.
- **Citations**: cite only sources that a note records as read, and say in the BibTeX `note` field how it was read
  ("statement read on the rendered page 4", "abstract only", "as reported by the prior-art referee"). Do not cite
  from memory. Novelty is stated as "not found in print by the prior-art review of this study", never as "new" alone.
- **Words**: do not write "novel", "state of the art result" or "significant" without a number. No home path, login
  or machine name anywhere, including in scripts and figure metadata.

## Common notation (do not change)

| symbol | macro | meaning |
|---|---|---|
| beta1, beta2 | `\bo`, `\bt` | Adam's two memory parameters; `\delta = 1-\bt` |
| eta, eps | `\eta`, `\varepsilon` | step size (learning rate); Adam's epsilon |
| g_t, m_t, v_t | | stochastic gradient; `m_t = \bo m_{t-1} + (1-\bo) g_t`; `v_t = \bt v_{t-1} + (1-\bt) g_t^2`; step `\eta\, m_t/(\sqrt{v_t}+\varepsilon)`; no bias correction unless stated |
| G, xi | `G`, `\xi` | the true gradient, frozen; the noise, centred, variance `\sigma^2`, third cumulant `\kappa_3`; `g = G + \xi` |
| b | `b` | batch size (the noise of a batch is the mean of b samples) |
| phi | `\phi(G)` | mean field: expected step `\E[m/(\sqrt v+\varepsilon)]` under the stationary history at frozen `G` |
| G_* | `\Gs` | a zero of `\phi` (where Adam rests, in gradient space) |
| w_k, u_k | | `w_k = (1-\bo)\bo^k`, `u_k = (1-\bt)\bt^k` (weights of lag k) |
| c | `c` | `\sum_k w_k u_k = (1-\bo)(1-\bt)/(1-\bo\bt)` |
| C | `C(\bo,\bt)` | constant of the large-batch law `b\,\Gs \to C\,\kappa_3/\sigma^2` |
| n, d, K | | samples of a finite sum, features, classes |
| lambda | `\lambda` | ridge parameter. In the section on rare classes, the mean number of occurrences per batch is written `\nu` (the note writes lambda) |
| q | `q` | cooldown factor of the step size per pass |

The three source papers are called paper I (`paper/bias_law/icml/twomoment.tex`: the bias law of sign descent with two
moments), paper II (`discrete.pdf`: discrete noise) and paper S (`paper/paper_saga_to_muon.tex`).

## Labels, keys, figures

- Labels start with your key: `thm:<key>-...`, `prop:<key>-...`, `eq:<key>-...`, `fig:<key>`, `tab:<key>`.
- BibTeX keys: `ax` + the arXiv number with an underscore for arXiv papers (`ax2511_06675`); otherwise first author,
  year, first word of the title in lower case (`hoeffding1977asymptotic`). The same source then has the same key in
  every section.
- Figure: width 6.5 in, height about 2.4 in, fonts 8 to 9 pt, PDF, colours that survive greyscale (vary line styles
  and markers too). The script reads result files under `adam/results/` only (no heavy computation: under one
  minute on one core) and prints every number quoted from the figure.
