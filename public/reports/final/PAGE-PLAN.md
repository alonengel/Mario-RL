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

## Update 2026-12-15
**Body 20 pages** (limit 20), 1 figure, 11 tables, 46 references. Added: 22 training levels and the object map (@tbl:levels), fresh seeds, weight
editing with both random controls, the network written from zero, the corrected encoder numbers (9 networks per kind).
Removed for space: @tbl:novelty (now prose), @tbl:enc (now prose), rows 5, 6, 8 and T of @tbl:alts, compute detail. They are in the stage reports.
Open: Ori's ID, the contribution lines (last), the final commit hash, and the two new write-from-zero attempts. The sections below are history.

## Update 2026-12-08
Update 2026-12-08: stage-7 innovation, later settings, practical impact and names added. Word count: **body 20 pages** (the last one has 6 lines, so about 0.8 page is free), 1 figure, 10 tables, 45 references. The longer 23-page text is in the previous commit of this branch. Open: object grid, weight editing, fresh seeds.

Cut this time: the stage-4 figure and its shaped rows, two novelty-table rows, and prose in 02 and 04-08. The detail is in the stage reports.

## Measured earlier (build 2026-11-27, tuning + novelty A/B results in)
Word COM: **26 pages total = 1 title + 20 body (pages 2–21) + 5 references**. 6,573 body words,
2 figures, 8 tables, 41 references (all cited), 0 build warnings. Page 21 is about half full
(16 of ~31 lines), so the margin is **≈ 0.5 page**: enough for Michel's and Ori's contribution
lines, not for new content. The word-count estimate says 21.2; the Word count is what counts.
- Added 2026-11-27: tuning rows T in @tbl:alts + one paragraph (05), the tuning item rewritten and a
  novelty-method subsection (04), @tbl:novelty + four short paragraphs (05 §Novelty), a novelty
  subsection in 06, one line each in 01 and 07, the PopArt reference (`vanhasselt2016popart`).
- **Not embedded, for space:** `fig_stage6.png` (stage-6 per-seed bars). A first build with it and
  longer prose gave body 21 pages; the figure stays in the stage-6 report
  ([`../stage-6-novelty/main-node-2026-11-27.md`](../stage-6-novelty/main-node-2026-11-27.md)) and the talk.
- 2026-11-25 for reference: 22 total = 1 + 17 body + 4 references, 5,506 words, 2 figures, 7 tables.

## Budget per section
"Now" = the Word count of 20 body pages split by the build's own estimate (words / 375 + 0.42 per
figure + 0.045 per table row, comments excluded, scaled by 20 / 21.1). "2026-11-25" = the same split
of the earlier 17 pages.

| Section | 2026-11-25 | Now (2026-11-27) | Still pending |
|---|---|---|---|
| 01 Overview | 1.1 | 1.0 | — |
| 02 Background (incl. imitation learning) | 1.9 | 1.6 | option C (≈ 0.2): no room unless something is cut |
| 03 Problem formulation (MDP) | 2.1 | 2.3 | — (never cut: graded directly) |
| 04 Methodology (incl. tuning, novelty method, reproducibility) | 2.9 | 3.2 | final commit hash |
| 05 Results (incl. tuning rows T, @tbl:novelty) | 5.8 | 8.5 | — |
| 06 Discussion (incl. novelty reading) | 1.8 | 2.0 | option C practical impact (≈ 0.3): no room |
| 07 Conclusion (incl. future work) | 0.8 | 0.9 | — |
| 08 Contributions | 0.5 | 0.4 | Michel's and Ori's lines (≈ 0.05) |
| **Body** | **17.0** | **20** (measured; the rows add to 19.9) | margin ≈ 0.5 page |

- **Novelty A/B ≈ 1.8 pages, done 2026-11-27** (method ≈ 0.3, results ≈ 1.1 with @tbl:novelty,
  discussion ≈ 0.3; no figure). Novelty A = "train for transfer" (DDQN, 12 runs), novelty B = "why
  PPO collapses" (PPO, 9 runs); record `experiments/stage-6-novelty/2026-11-26_node/`.
- **Tuning ≈ 1 page, done 2026-11-27:** the 04 subsection, @tbl:alts with rows T (DDQN grid, PPO
  screen) and one paragraph; record `experiments/stage-3-reward-shaping/2026-11-26_tuning-gtx1080/`.
- **Margin ≈ 0.5 page.** Frame strips F7/F8 (option E, ≈ 0.3 page) go to the stage-4 report and the
  talk, not the body, unless something else is cut first.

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
