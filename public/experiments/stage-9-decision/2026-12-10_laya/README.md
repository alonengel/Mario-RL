# 2026-12-10_laya: a language model picks the buttons

| Field | Value |
|---|---|
| Stage | `stage-9-decision` (decision models, no training) |
| Author | Baruh |
| Date | 2026-12-10 (runs finished 2026-12-10) |
| Git commit | `8a4130d` (branch `baruh/decision-models`; the same commit in all 10 `summary.json`) |
| Machine | Baruh's PC, GTX 1080, torch 2.14.0+cu126, Python 3.13.13, `laya` 0.5.13 |
| Model | [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya): ModernBERT-large, 421M, Apache 2.0, run locally. **Zero-shot**: no training, no fine-tuning, no examples |
| Input | object grid (`--obs-type grid`) -> text (`decision_models/state_text.py`: a few sentences on what is ahead + the grid drawn as characters) |
| Output | one "choice" question per decision over the 7 options of `--actions simple7`, each option described in words (`decision_models/deciders.py`, `MEANING`) |
| Protocol | the stage-8 test: 30 episodes per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap |
| Levels | 1-1, 1-2, 1-3 (shown, not in the score) + the 7 stage-8 test levels 2-1, 3-3, 4-2, 5-1, 6-2, 6-4, 7-1 |
| Wall time | 1,246 s in total (20.8 min), sum of the 10 per-level runs |
| Heavy outputs | Baruh's PC: `runs/stage-9-decision/laya/<level>/{summary.json,episodes.csv}`, log `runs/stage-9-decision/laya_all.log` |

## Command
`run_laya_all.sh` (in this folder; one process per level, resumable). Per level:
```
python public/project/scripts/eval_decision_model.py --actions simple7 --decider laya --levels <L> --episodes 30 \
    --eval-seed 1000 --eps 0.05 --random-start-max 30 --max-steps-per-episode 2000 --out runs/stage-9-decision/laya/<L>
```
`results.csv` is built from the run folders by `python build_results.py [RUNS_ROOT]` (in this folder).

## Question
Can an off-the-shelf language model, asked in words which buttons to press, play unseen levels better than random play?
It is scored exactly like the stage-8 agents, so it sits in the same table.

**Why Laya.** The decision models we first looked at, Gemini Decision 1 and Jev, are closed paid services
(no open weights, billed per call). Laya is an open-weights model of the same kind (a question with fixed options
in, one option out) that runs on our own GPU, so it stands in for them.

## Results
Score as in stage 8: mean over the 7 test levels of (mean max x / random play's mean max x on that level),
both with the 7 buttons. Random reference: `runs/stage-8-levels/random-ref/simple7/metrics.csv`.

| Level | Laya mean max x | Random (7 buttons) | Ratio | Flags |
|---|---|---|---|---|
| 2-1 | 377.9 | 424.2 | 0.89 | 0/30 |
| 3-3 | 307.2 | 317.5 | 0.97 | 0/30 |
| 4-2 | 220.7 | 324.6 | 0.68 | 0/30 |
| 5-1 | 208.4 | 367.6 | 0.57 | 0/30 |
| 6-2 | 551.4 | 445.8 | 1.24 | 0/30 |
| 6-4 | 280.9 | 298.0 | 0.94 | 0/30 |
| 7-1 | 417.2 | 402.0 | 1.04 | 0/30 |
| **Score (7 test levels)** | | | **0.90** | |
| Score without 6-4 | | | 0.90 (0.897) | |
| 1-1 (not in score) | 399.7 | - | - | 0/30 |
| 1-2 (not in score) | 324.5 | - | - | 0/30 |
| 1-3 (not in score) | 319.8 | - | - | 0/30 |

**Decision latency** (one Laya call, timed in `LayaDecider.decide`): median 65.6-70.8 ms, p90 66.7-73.7 ms per level.
That is about 14 decisions per second, so the runs are slow mostly because of the model, not the game.

Per level: `results.csv` (median, SD, steps, wall time, latency median/p90/n, commit).

- **Laya plays at about random level: score 0.90, below 1.** It beats random on 6-2 and 7-1 and loses clearly on 4-2 and 5-1.
  No flag on any level.
- Zero-shot only: the question wording, the option descriptions and the text of the state were written once and not tuned;
  nothing was chosen using a test level.

## Notes
- **Latency n is smaller than steps:** random-start presses and eps presses do not call the model, so they are not timed.
- `laya` warns at load time that this checkpoint ships calibration temperatures outside [0.5, 5] and clamps one of them;
  that only affects its confidence values, which we do not use (only the chosen option).
- The decision is made on the object grid only (where solids, enemies and Mario are). The text has no speed, no timer and no
  power-up state, so a jump that needs a run-up is hard to describe in this form.
- 30 episodes per level and one deterministic model: the spread is from the protocol's randomness (start, eps presses), not from seeds.
- 1-1 has no 7-button random reference in `random-ref/simple7`, so it has no ratio.
- Gemini Decision 1 / Jev were not run (closed, paid). If one of them becomes available, it can be plugged in as another
  decider in `deciders.make` and scored with the same command.
