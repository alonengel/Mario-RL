# Final report: source + build

Stage: stage-5-report · Plan: [`../final-report-outline.md`](../final-report-outline.md) · Stage
instructions: [`../../stages/stage-5-report/`](../../stages/stage-5-report/README.md)

This folder is the **source of the report draft**. The submitted report goes to
`public/submissions/` only with Baruh's or Michelle's approval (🔒). Never build into it.

## Status (2026-11-25: stage 3 on both algorithms, tuning section, imitation learning, contributions)
Build 2026-11-25: Word COM page count, **body 17 pages** (pages 2–18; guideline 8–20 excluding
references), 1 title page, 4 pages of references; 5,506 body words, 2 figures, 7 tables, 40
references (all cited), 1 build warning (feng2020 date format, see PAGE-PLAN.md). Page budget and
the no-appendix decision: [`PAGE-PLAN.md`](PAGE-PLAN.md).

Earlier (2026-11-23): body 19 pages, 6,351 words, 3 figures, 9 tables, 37 references. Stage 2 = the agreed node main result
(`reports/stage-2-dqn-vs-ppo/main-node-2026-11-22.md`). Stage 3 = shaped vs default on both algorithms, complete
(DDQN on the GTX 1080: `reports/stage-3-reward-shaping/main-gtx1080-2026-11-22.md`; PPO 1/15 on the
node: `reports/stage-3-reward-shaping/ppo-node-2026-11-24.md`). Stage 4 = the agreed checkpoints on
the node plus the GTX 1080 default and shaped DDQN (`reports/stage-4-generalization/main-node-2026-11-22.md`).
Reproducibility note (MIOpen fix, 13 node runs that share seeds and their early training, CUDA resume) in 04 §Reproducibility.

To stay at 19 pages the 2026-11-23 update tightened prose in 02–07: the stage-3 pilot is now one
paragraph, the stage-4 table merges all groups and drops the gap / best-on-1-1 detail, and some
discussion bullets were shortened. The detail is in the stage reports, which the sections cite in
their `src` comments.

| Section | State | Open `[[TBD]]` |
|---|---|---|
| 01 Overview | contributions shortened to one line each (2026-11-25) | — |
| 02 Background | done; imitation-learning paragraph added (BC, DAgger, IRL) | — |
| 03 Problem formulation | done | — |
| 04 Methodology | tuning section (sensitivity study + lr × batch screens); reproducibility wording per Alon | final commit |
| 05 Results | stage 2 (node), tuning (@tbl:alts), stage 3 on both algorithms (@tbl:stage3), stage 4 incl. shaped PPO (@tbl:gen, @fig:gen) | DDQN / PPO screen results, confirmation |
| 06 Discussion | updated with stage 3 and node stage 4 | — |
| 07 Conclusion | RQ2 on both algorithms; imitation learning as future work | — |
| 08 Contributions | draft (Baruh, Alon from git; option G) | agreed by all four; Michelle and Ori lines |
| `meta.yaml` | title page | student IDs, DRAFT banner |
| `talk/slides.md` | slides 9, 11, 13, 14, B5 updated | tuning, clips, diagrams, date, commit |

Figures embedded: `fig_stage2_node` (stage 2, by the node record's `analysis/node_stats.py`),
`fig_stage4_all` (stage 4, by `experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.py`).
These two are copies made by their records' scripts, not by `make_figures.py`, so they are not in
`figures_manifest.json`. Made by `make_figures.py` but not embedded: `fig_eval_curves`,
`fig_learning_curves`, `fig_baselines`, `fig_ddqn_pilot`, `fig_ppo_stability`, `fig_shaping`
(pilot), `fig_generalization` (earlier GTX 1080 checkpoints). `fig_stage3_gtx` (by
`experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/analysis/stage3_main_stats.py`) is no
longer embedded; it stays in the stage-3 report. Room left: 3 pages before the pending novelty and
tuning results, about 0.7 page after them (PAGE-PLAN.md).

## Layout
| Path | What |
|---|---|
| `meta.yaml` | title page (title, team, course, lecturer, date, repo, commit) + format settings |
| `sections/NN-name.md` | the report body, one file per section, assembled in file-name order (`00-abstract.md`, `10-overview.md`, `20-problem.md`, ...). Files starting with `_` are skipped (scratch). Files from `90-` on go **after** the references as the appendix (`meta.appendix_from`). |
| `references.md` | the reference list (author-year), one entry per line: `- [key] Surname, A., & Other, B. (2016). Title. *Venue*.` |
| `figures/` | PNGs used by the sections (< 1 MB each, made by `public/project/scripts/make_figures.py` from committed `metrics.csv`; `fig_stage2_node.png` by the stage-2 node record's `analysis/node_stats.py`) |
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
