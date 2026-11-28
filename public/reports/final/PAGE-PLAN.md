# Page plan: final report (option D)

Owner: Baruh (agent draft 2026-11-24, applied and measured 2026-11-25). Source of the page counts:
`public/project/scripts/build_report.py --pdf` → `build/build-summary.json` (Word COM count).

## The rule, and the decision
- **Guideline:** 8–20 pages, "not including the reference list". Only the reference list is exempt.
- **Decided by Baruh 2026-11-24, from the guideline text:** an appendix would count towards the 20
  pages, so the report has **no appendix**. The body (title page excluded, references excluded) is
  at most **20 pages**. Detail that does not fit lives in the **linked stage reports and experiment
  records** (`public/reports/stage-*/`, `public/experiments/stage-*/`), which the sections cite.
- Consequence for the build: `meta.yaml` `appendix_from: "90"` stays as a build feature, but no
  `sections/90-*.md` file is created. `build_report.py` reports "references+appendix"; with no
  appendix that number is the reference list only.

## Measured now (build 2026-11-25, after the cuts below)
Word COM: **22 pages total = 1 title + 17 body (pages 2–18) + 4 references**. 5,506 body words,
2 figures, 7 tables, 40 references (all cited). Room to 20: **3.0 pages**.
Build warning (not from this branch): `[feng2020]` has "(2020, December 17)", which the citation
parser does not read as a year; the in-text citation falls back to the first sentence. The entry
came from PR #13 and is left as is here; fix it in the reference format or the parser later.

## Budget per section
"Now" = the Word count of 17 body pages split by the build's own estimate (words / 375 + 0.42 per
figure + 0.045 per table row, scaled by 17 / 15.4 for headings and captions). "Final" adds the
pending results.

| Section | Now | Pending additions | Final budget |
|---|---|---|---|
| 01 Overview | 1.1 | — | 1.1 |
| 02 Background (incl. imitation learning) | 1.9 | option C: longer "why these two", PG-pitfall link (≈ 0.2) | 2.1 |
| 03 Problem formulation (MDP) | 2.1 | — (never cut: graded directly) | 2.1 |
| 04 Methodology (incl. tuning, reproducibility) | 2.9 | novelty A/B method (≈ 0.3) | 3.2 |
| 05 Results | 5.8 | tuning results (≈ 0.3); novelty A/B results (≈ 1.2) | 7.3 |
| 06 Discussion | 1.8 | novelty A/B reading (≈ 0.3); option C practical impact (≈ 0.3) | 2.4 |
| 07 Conclusion (incl. future work) | 0.8 | — | 0.8 |
| 08 Contributions | 0.5 | Michelle's and Ori's lines (≈ 0.05) | 0.5 |
| **Body** | **17.0** (measured; the rounded rows add to 16.9) | **≈ 2.6** | **≈ 19.5** |

- **Novelty A/B ≈ 2 pages** in total (method 0.3, results 1.2, discussion 0.3, plus a figure inside
  the results share). Novelty A = "train for transfer" (DDQN, 12 runs), novelty B = "why PPO
  collapses" (PPO, 9 runs), both queued on the node (Baruh's message 2026-11-24T2000).
- **Tuning ≈ 1 page** in total: the 04 subsection and @tbl:alts are in already; the DDQN grid,
  the PPO screen and the confirmation on seeds 11–12 add ≈ 0.3 page of results ([[TBD]] now).
- **Margin ≈ 0.5 page.** Frame strips F7/F8 (option E, ≈ 0.3 page) go in only if the margin holds
  after novelty A/B; otherwise they go to the stage-4 report and the talk.

## Cuts applied (2026-11-24/25), and where the detail now lives
About 3 pages were freed against the content we would otherwise carry (the 2026-11-23 body was 19
pages without the PPO arm, the tuning section, imitation learning and the contribution statement;
it is now 17 with all of them).

| Cut from the body | Lives in |
|---|---|
| 03: default-reward term table (kept as one paragraph) | [`stage-1-baseline/pytorch-tutorial-reference.md`](../stage-1-baseline/pytorch-tutorial-reference.md), [`stages/stage-3-reward-shaping/README.md`](../../stages/stage-3-reward-shaping/README.md) |
| 03: luma weights, action/jump detail, truncation formula | stage-1 reports; `public/project/src/` |
| 04: evaluation-settings table, compute log per run, reproducibility detail | [`stage-2 protocol`](../../stages/stage-2-dqn-vs-ppo/README.md), `public/docs/agent-instructions/compute.md`, the experiment records' READMEs, [`stage-3 main-gtx1080 report`](../stage-3-reward-shaping/main-gtx1080-2026-11-22.md) §Reproducibility |
| 05: stage-2 per-seed sample-efficiency detail, PPO KL per seed, GTX 1080 replication CI | [`stage-2 main-node report`](../stage-2-dqn-vs-ppo/main-node-2026-11-22.md), [`GTX 1080 replication`](../stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md) |
| 05: per-seed stage-3 table and the stage-3 curve figure (`fig_stage3_gtx`) | [`stage-3 DDQN report`](../stage-3-reward-shaping/main-gtx1080-2026-11-22.md), [`stage-3 PPO report`](../stage-3-reward-shaping/ppo-node-2026-11-24.md) |
| 05: GTX 1080 default-DDQN row of the stage-4 table; per-seed 1-2 values | [`stage-4 main-node report`](../stage-4-generalization/main-node-2026-11-22.md) |
| 01/06/07: repeated headline numbers (contributions, interpretation, conclusion opening) | the results section itself |
| Figures at 80% width instead of 95% | — |

## If the body goes over 20 after novelty A/B
In this order: (1) drop panel (b) of @fig:eval or the figure itself (curves are in the stage-2
report); (2) the stage-4 table keeps only DDQN, PPO top, PPO sampled, 7-action DDQN, random and
right+jump (shaped rows to the stage-4 report, one sentence stays); (3) shorten @sec:disc-prior to
two sentences; (4) cut the pilot paragraph of @sec:res-shaping to one sentence. Never cut the MDP
section (03) or the tuning subsection.

## Check before submission
`build_report.py --pdf --fail-on-tbd` on the final commit; body ≤ 20 pages by the Word count, not
the estimate; every cut item still reachable through a link or a `src` comment.
