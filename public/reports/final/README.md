# Final report: source + build

Stage: stage-5-report · Plan: [`../final-report-outline.md`](../final-report-outline.md) · Stage
instructions: [`../../stages/stage-5-report/`](../../stages/stage-5-report/README.md)

This folder is the **source of the report draft**. The submitted report goes to
`public/submissions/` only with Baruh's or Michel's approval (🔒). Never build into it.

## Status
Update 2026-12-20 (branch `baruh/report-december`): all 12 actions, the person's games, separate goals and all write-from-zero attempts are in. Moved out of the body: PPO + DDQN combined, random edits of the same size, the numbers of "edit, then train" (all in the talk's backup slides B8 and B9 and in the records). The Opus row is final with two sessions.

Update 2026-12-26: full fact-check (5 checkers + adversarial verifiers, 42 findings: 32 confirmed, 9 partly, 1 refuted) applied to sections 01-07, each fix re-checked against the records; no result changed, wording and attributions fixed (e.g. Q1 answer qualified, γ 0.9 is the tutorial's value, Machado et al. recommend sticky actions). Contribution drafts of 11-24 moved to a comment, lines back to [[TBD]] (written last). Word COM: **body 20 pages**, 6,944 words, 11 tables, 48 references.

Update 2026-12-15: the many-level study, object map, fresh seeds, weight editing and the network written from zero are in; @tbl:novelty, @tbl:enc and rows 5, 6, 8, T of @tbl:alts were cut (details in PAGE-PLAN.md). Older notes follow.

Update 2026-12-08: stage-7 innovation, later settings, practical impact and names added. Word count: **body 20 pages** (the last one has 6 lines, so about 0.8 page is free), 1 figure, 10 tables, 45 references. The longer 23-page text is in the previous commit of this branch. Open: object grid, weight editing, fresh seeds.

Build 2026-11-27: Word COM page count, **body 20 pages** (pages 2–21, the last about half full;
guideline 8–20 excluding references), 1 title page, 5 pages of references; 6,573 body words, 2
figures, 8 tables, 41 references (all cited), 0 build warnings. Margin ≈ 0.5 page. Page budget and
the no-appendix decision: [`PAGE-PLAN.md`](PAGE-PLAN.md).

New 2026-11-27: lr × batch tuning (04 §tuning, rows T of @tbl:alts; record
`experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/`, report
`reports/stage-3-reward-shaping/tuning-2026-11-27.md`) and stage-6 novelty A/B (04
§novelty-method, 05 §res-novelty with @tbl:novelty, 06 §disc-novelty; record
`experiments/stage-6-novelty/2026-11-26_node/`, report `reports/stage-6-novelty/main-node-2026-11-27.md`).
Decision (Baruh, 2026-11-27): the stage-2 main comparison stays as pre-registered; reward-normalised
PPO is the headline of novelty B and the best 1-1 agent, below random on 1-2 like all others.
New reference `vanhasselt2016popart` (PopArt), distinct from `vanhasselt2016` (Double DQN).

Earlier (2026-11-25): body 17 pages, 5,506 words, 2 figures, 7 tables, 40 references.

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
| 01 Overview | contribution 5 (novelty) added 2026-11-27 | — |
| 02 Background | done; imitation-learning paragraph added (BC, DAgger, IRL) | — |
| 03 Problem formulation | done | — |
| 04 Methodology | tuning as run (DDQN grid 3 seeds, PPO screen 1 seed); novelty A/B method (2026-11-27); reproducibility wording per Alon | final commit |
| 05 Results | stage 2 (node), tuning (@tbl:alts incl. rows T), stage 3 on both algorithms (@tbl:stage3), stage 4 incl. shaped PPO (@tbl:gen, @fig:gen), novelty A/B (@tbl:novelty) | — |
| 06 Discussion | stage 3, node stage 4, novelty reading (PopArt link); tuning limitation replaced by data caveats | — |
| 07 Conclusion | RQ1 + novelty B, RQ3 + novelty A; imitation learning as future work | — |
| 08 Contributions | draft (Baruh, Alon from git; option G) | agreed by all four; Michel and Ori lines |
| `meta.yaml` | title page | student IDs, DRAFT banner |
| `talk/slides.md` | rewritten 2026-12-15 to cover stages 1–8; clips recorded | talk date, speakers, commit |

Figures embedded: `fig_stage2_node` (stage 2, by the node record's `analysis/node_stats.py`),
`fig_stage4_all` (stage 4, by `experiments/stage-4-generalization/2026-11-22_node-stage4/analysis/node_stage4_stats.py`).
These two are copies made by their records' scripts, not by `make_figures.py`, so they are not in
`figures_manifest.json`. Made by `make_figures.py` but not embedded: `fig_eval_curves`,
`fig_learning_curves`, `fig_baselines`, `fig_ddqn_pilot`, `fig_ppo_stability`, `fig_shaping`
(pilot), `fig_generalization` (earlier GTX 1080 checkpoints). `fig_stage3_gtx` (by
`experiments/stage-3-reward-shaping/2026-11-22_main-gtx1080/analysis/stage3_main_stats.py`) is no
longer embedded; it stays in the stage-3 report. Not embedded for space (2026-11-27): `fig_stage6`
(by `experiments/stage-6-novelty/2026-11-26_node/analysis/stage6_stats.py`) and `fig_tuning` (by
`experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/analysis/tuning_stats.py`); both stay in
their stage reports and are not copied here. Room left: about 0.5 page (PAGE-PLAN.md).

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
