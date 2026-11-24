# 2026-11-23_videos

Videos of evaluation episodes (stage-3 protocol "Videos", plus the stage-4 1-2 test): DDQN default
reward (stage-2 GTX finals), DDQN shaped reward (stage-3 GTX finals + shaped s0 at 550k), PPO reward
scale 1.0 deterministic (stage-2 GTX finals) and the random reference, each on 1-1 and 1-2, the best
and the median episode of the 30-episode protocol. Observations and how to record:
[`public/stages/stage-3-reward-shaping/VIDEOS.md`](../../../stages/stage-3-reward-shaping/VIDEOS.md).

| Field | Value |
|---|---|
| Stage | `stage-3-reward-shaping` (and stage 4, level 1-2) |
| Author | Baruh (agent) |
| Date | 2026-11-23 (`recorded_at` in each manifest) |
| Git commit | `200f1a6` (`main`) on branch `baruh/videos-docs`, plus the then uncommitted `record_video.py` / `generalization/video.py` of this branch (the manifests' `commit` field shows `200f1a6`) |
| Machine | Baruh's PC, NVIDIA GTX 1080 (CUDA), venv `mario-cu126`; 4 recording processes in parallel |
| Protocol | `mario_common.evaluate`: eval seed 1000, ε 0.05, mixed random starts ≤ 30, cap 2,000 steps, PPO deterministic, DDQN greedy. Pool = the 30 rows of each checkpoint × level in `runs/stage-4-generalization/main-gtx1080-prelim/eval/eval_levels.csv` and `runs/stage-4-generalization/stage3-shaped-gtx1080/eval_levels.csv` |
| Check | every replayed episode equals its pool row (`max_x`, `length`, `flag_get`, `return`): `matches_eval = true` for all 44 |
| Heavy outputs (not in git) | `A:\courses\reinforcement learning\project\videos\<stage>\<run>\*.mp4` (44 files, 443 MB, mp4v, 512×524, 60 fps); logs in `...\videos\logs\` |

## Files here
`<stage>/<run>/<level>_<select>_ep<k>.png` — contact sheet: 8 frames spread over the episode
(the last is the final frame), each labelled with agent step and x.
`<stage>/<run>/<level>_<select>_ep<k>.json` — manifest (checkpoint, SHA-256, train step, commit,
episode, max_x, length, flag, return, end reason, stall / jump fractions, hack flags,
`matches_eval`, pool source and all 30 pool `max_x` values, frames, fps, protocol).
`<stage>/<run>/index.json` — all manifests of that run.

| `<stage>/<run>` | Checkpoint |
|---|---|
| `stage-2-dqn-vs-ppo/ddqn_default_1-1_s{0,1,2}` | `runs/stage-2-dqn-vs-ppo/main-gtx1080/ddqn_default_1-1_s*/checkpoint_final.pt` |
| `stage-2-dqn-vs-ppo/ppo_default_1-1_s{0,1,2}` | `runs/stage-2-dqn-vs-ppo/main-gtx1080/ppo_default_1-1_s*/checkpoint_final.zip` (reward scale 1.0) |
| `stage-3-reward-shaping/ddqn_shaped_1-1_s{0,1,2}` | `runs/stage-3-reward-shaping/main-gtx1080/ddqn_shaped_1-1_s*/checkpoint_final.pt` |
| `stage-3-reward-shaping/ddqn_shaped_1-1_s0_step550000` | `.../ddqn_shaped_1-1_s0/checkpoint_step550000.pt` (best training-eval point of s0) |
| `reference/random` | `generalization.loaders.make_reference("random")` |

## Command
The four commands in VIDEOS.md ("How to record"), from the repo root, with
`--levels 1-1,1-2 --select best,median --device cuda`, both `--eval-csv` files and
`--record-dir public/experiments/stage-3-reward-shaping/2026-11-23_videos`.
