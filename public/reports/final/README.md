# Final report: source + build

Stage: stage-5-report · Plan: [`../final-report-outline.md`](../final-report-outline.md) · Stage
instructions: [`../../stages/stage-5-report/`](../../stages/stage-5-report/README.md)

This folder is the **source of the report draft**. The submitted report goes to
`public/submissions/` only with Baruh's or Michel's approval (🔒). Never build into it.

## Status (2026-11-22, coherence pass)
Build: Word COM page count, **body 18 pages** (pages 2–19; guideline 8–20 excluding references),
1 title page, 4 pages of references; 5,750 body words, 3 figures, 7 tables, 37 references (all
cited; same 37 keys in `references.md` and `references.bib`), no build warnings. All stage-2 and
stage-4 numbers are **PRELIMINARY** (stage-2 decisions 1–9 not yet team-approved); PPO is reported
in both evaluation modes.

| Section | Words* | State | Open `[[TBD]]` |
|---|---|---|---|
| 01 Overview | 525 | headline results filled (stage 2, stage 4); stages and "decisions" defined once | stage-3 main result, tuning result |
| 02 Background | 581 | done | — |
| 03 Problem formulation | 853 | done; pilot detail moved to 05 | decision 2 |
| 04 Methodology (incl. tuning plan) | 1,007 | as-run settings, all 6 main runs; bootstrap defined here | decisions 1–2, 8, 9; tuning grid; compute log stages 3–4; final commit |
| 05 Results | 1,423 | final preliminary data, 3 + 3 seeds, PPO both modes, stage 4 | team approval; stage-3 main runs + tuning |
| 06 Discussion | 937 | done, conditional on the unapproved settings | — |
| 07 Conclusion | 267 | done, preliminary | stage-3 main result |
| `meta.yaml` | — | title page | student IDs, DRAFT banner |
| `talk/slides.md` | — | numbers aligned with 05–07 | decisions, stage 3, tuning, clips, date, commit |

\* words outside `<!-- -->` comments, tables and headings included.

Figures embedded: `fig_eval_curves`, `fig_learning_curves`, `fig_generalization`. Made but not
embedded (page budget; their numbers are quoted in the text): `fig_baselines`, `fig_ddqn_pilot`,
`fig_ppo_stability`, `fig_shaping`. Room left: about 1–2 pages for the stage-3 main results.

## Layout
| Path | What |
|---|---|
| `meta.yaml` | title page (title, team, course, lecturer, date, repo, commit) + format settings |
| `sections/NN-name.md` | the report body, one file per section, assembled in file-name order (`00-abstract.md`, `10-overview.md`, `20-problem.md`, ...). Files starting with `_` are skipped (scratch). Files from `90-` on go **after** the references as the appendix (`meta.appendix_from`). |
| `references.md` | the reference list (author-year), one entry per line: `- [key] Surname, A., & Other, B. (2016). Title. *Venue*.` |
| `figures/` | PNGs used by the sections (< 1 MB each, made by `public/project/scripts/make_figures.py` from committed `metrics.csv`) |
| `build/` | build output (`report-draft.docx`, optional `.pdf`, `build-summary.json`); git-ignored |

## Build
From the repo root, with any venv that has the report requirements:

```
pip install -r public/project/requirements-report.txt      # python-docx, PyYAML (+ Pillow, optional)
python public/project/scripts/build_report.py               # -> public/reports/final/build/report-draft.docx
python public/project/scripts/build_report.py --pdf         # + report-draft.pdf (needs Word or LibreOffice)
python public/project/scripts/build_report.py --fail-on-tbd # final check: exit 1 while any [[TBD]] remains
```

On Baruh's machine: `A:\courses\reinforcement learning\project\venvs\mario-cu126\Scripts\python.exe`
(python-docx 1.2.0 is installed there).

The build prints:
- **page count**: exact from Microsoft Word (Windows, via COM; it opens a hidden Word, never your
  open documents) or LibreOffice (`soffice`, total pages only); otherwise an **estimate** (words/375 +
  0.42 page per figure + 0.045 per table row), labelled as such. The body count (first page after
  the title page up to the references) is checked against the guideline's **8–20 pages excluding
  references**;
- every `[[TBD ...]]` marker with file and line (they are also highlighted yellow in the docx);
- warnings: unknown citation keys or cross-references, missing figures, uncited references,
  figures over 1 MB.

The same summary is written to `build/build-summary.json`.

## Format (from `final_project_guideline.pdf`)
Arial 12, 1.5 line spacing, 1-inch margins (US Letter; `style.paper: a4` in `meta.yaml` if
needed), page numbers in the footer (none on the title page), Word heading styles
(Heading 1–4, so the Navigation pane and a TOC work), numbered captions as Word SEQ fields. Tables
use Arial 10 and captions Arial 11 (`meta.yaml: style`) so wide tables fit; set both to 12 if the
lecturer wants 12 everywhere.

## Writing the sections (Markdown subset)
| Write | Get |
|---|---|
| `# Overview {#sec:overview}` | numbered heading "1 Overview"; `{-}` = unnumbered (abstract) |
| `**bold**`, `*italic*`, `` `code` `` | bold, italic, Consolas |
| `- item` / `1. item` (2-space indent = nested) | bullet / numbered lists (each numbered list restarts at 1) |
| `![Caption.](../figures/f3.png){#fig:curves width=90%}` (own paragraph) | centred figure + "Figure N. Caption." below it |
| `Table: Caption. {#tbl:mdp}` right before a pipe table | "Table N. Caption." above the table |
| `@fig:curves`, `@tbl:mdp`, `@sec:overview` | "Figure 3", "Table 1", "Section 2.1" |
| `[@mnih2015]`, `[@mnih2015; @schulman2017]`, `[@sutton2018, ch. 6]` | (Mnih et al., 2015), (Mnih et al., 2015; Schulman et al., 2017), (Sutton & Barto, 2018, ch. 6) |
| `@vanhasselt2016 show ...` | van Hasselt et al. (2016) show ... |
| `$\gamma = 0.99$`, `$$ ... $$` | Unicode math text (Greek, sub/superscripts); not Word equation objects |
| `[[TBD: stage-2 main runs]]` | yellow highlighted placeholder, listed by the build |
| `<!-- note -->` | removed (authoring notes) |
| `\newpage` | page break |
| `[text](https://...)` / `[text](../relative.md)` | hyperlink / plain text (repo links mean nothing on paper) |

Rules for content (stage-5 exit criteria): every number comes from a committed record under
`public/experiments/` or a report under `public/reports/`, with the source named in a comment next
to it (`<!-- src: experiments/stage-2-.../summary.json -->`); anything not measured yet is a
visible `[[TBD: ...]]`. Cite author-year with keys from `references.md`, and check every
reference against the original before submission.

## Limits
- Math is rendered as text, which is fine for the MDP and update rules; for a complex derivation
  paste an equation in Word after the final build or use a figure.
- The Word page count reflects Word's pagination with the fonts on the building machine; LibreOffice
  can differ by a page. Check the final PDF.
- The docx is the hand-off format: edit text in `sections/*.md` and rebuild, not in the docx
  (changes in the docx are lost on the next build).
