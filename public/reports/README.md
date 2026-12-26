# reports/ — findings per stage

One folder per stage (`reports/<stage>/`, same names as [`../stages/`](../stages/README.md)). A report
summarizes what a stage found, using the experiment records in
[`../experiments/`](../experiments/README.md) as evidence. These files are the raw material of the
final report (8–20 pages, see [project-background.md](../docs/agent-instructions/project-background.md)).
The final report itself goes to `public/submissions/` (🔒 Baruh or Michel approval only).

## What goes here
- Short summaries (what we did, what we found, what it means).
- Tables of metrics across seeds and configurations (completion rate, max x-progress, mean return,
  sample efficiency, variance across seeds).
- Small plots (PNG < 1 MB) copied from experiment folders.
- Reference notes (e.g. how our code differs from a tutorial or paper).
- Decisions and open questions for the next stage.

Not here: raw logs, checkpoints, videos (see
[ASSETS.md](../stages/stage-0-environment/ASSETS.md)).

## Current contents
| Stage | Files |
|---|---|
| `stage-1-baseline/` | [`pytorch-tutorial-reference.md`](stage-1-baseline/pytorch-tutorial-reference.md) — the tutorial DDQN and what changes on gym-super-mario-bros 9.x; [`smoke-run-2026-11-19.md`](stage-1-baseline/smoke-run-2026-11-19.md) — first smoke run of `public/project/src/baseline_ddqn/`; [`baselines-and-pilot.md`](stage-1-baseline/baselines-and-pilot.md) — the Random/Always-Right floor and the 100k-step DDQN pilot |
| `stage-2-dqn-vs-ppo/` | [`README.md`](stage-2-dqn-vs-ppo/README.md) — stage-2 index; [`main-node-2026-11-22.md`](stage-2-dqn-vs-ppo/main-node-2026-11-22.md) — **current main result**: DQN vs PPO (reward 1/15) with the agreed settings on Alon's node, all decision alternatives; [`main-gtx1080-prelim-2026-11-21.md`](stage-2-dqn-vs-ppo/main-gtx1080-prelim-2026-11-21.md) — GTX 1080 replication (PPO reward 1.0) |
| `stage-3-reward-shaping/` | [`README.md`](stage-3-reward-shaping/README.md) — stage-3 index; [`ppo-node-2026-11-24.md`](stage-3-reward-shaping/ppo-node-2026-11-24.md) — **main result, PPO arm** (PPO 1/15 shaped vs default on the node, 3 + 3 seeds × 1M, stability, hacking, 1-2); [`main-gtx1080-2026-11-22.md`](stage-3-reward-shaping/main-gtx1080-2026-11-22.md) — **main result, DDQN arm** (stage 3 complete on both algorithms 2026-11-24; no detectable gain from shaping with 3 seeds): DDQN shaped vs default reward on the GTX 1080, 3 + 3 seeds × 1M, noise check against 13 node DDQN runs, node second comparison, shaped models on 1-2; [`pilot-2026-11-20.md`](stage-3-reward-shaping/pilot-2026-11-20.md) — PPO 100k pilot, default vs shaped reward (3 seeds each): reward-independent comparison, hacking indicators, the shaped-s2 collapse, recommendations |
| `stage-4-generalization/` | [`README.md`](stage-4-generalization/README.md) — stage-4 index; [`main-node-2026-11-22.md`](stage-4-generalization/main-node-2026-11-22.md) — **main result**: agreed stage-2 checkpoints on the node (DDQN, PPO 1/15 both modes, 7-action DDQN) + stage-3 shaped DDQN (GTX 1080) and shaped PPO 1/15 (node), zero-shot 1-1 → 1-2; [`main-prelim-2026-11-21.md`](stage-4-generalization/main-prelim-2026-11-21.md) — earlier zero-shot 1-1 → 1-2 eval of the 6 stage-2 main checkpoints; [`evaluator-check-2026-11-20.md`](stage-4-generalization/evaluator-check-2026-11-20.md) — tooling check of the 1-1 → 1-2 zero-shot evaluator on the stage-1/2 pilot checkpoints (not a result) |
| `stage-6-novelty/` | [`README.md`](stage-6-novelty/README.md) — stage-6 index; [`main-node-2026-11-27.md`](stage-6-novelty/main-node-2026-11-27.md) — **main result**: novelty A (DDQN aug shift / random starts / sticky / all three) and novelty B (PPO reward normalisation, advantage normalisation), 3 seeds each on the node, 1-1 and zero-shot 1-2, bootstrap CIs, cross-check against Alon |

## Template
Name files `<topic>.md` or `<topic>-<YYYY-MM-DD>.md`.

```markdown
# <Title>

Stage: stage-N-... · Author: <member> · Date: YYYY-MM-DD · Commit: <sha>

## Summary
Three to five sentences: question, setup, main finding.

## Setup
Algorithm, reward, level, steps, seeds, machine. Link the experiment folders:
- ../../experiments/<stage>/<YYYY-MM-DD>_<slug>/

## Results
| Config | Completion rate | Max x-progress | Mean return (± std over seeds) |
|---|---|---|---|

![learning curve](<plot>.png)

## Findings
- ...

## Next
- ...
```

Commit with `docs:` or `exp:` on a branch `<you>/<topic>` and open a PR.

## Cross-stage
- [final-report-outline.md](final-report-outline.md) - section-by-section outline of the final report and the 15-minute talk, mapped to the grading criteria and to the stages that produce each piece of evidence.
