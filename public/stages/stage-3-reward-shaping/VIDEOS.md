# Stage 3 (and stage 4): videos of the agents playing

The stage-3 protocol asks for videos of evaluation episodes (README, "Videos"); Baruh asked for the
1-2 generalization test too. This page says how to record them, where they are, and what they show.

## What a video is
- **Exactly an evaluation episode.** `record_video.py` runs `mario_common.evaluate` itself (eval seed
  1000, ε 0.05, mixed random starts ≤ 30 steps, 2,000-step cap, episode *k* =
  `np.random.default_rng([1000, k])`), so `ep<k>` in a file name is row `episode = k` of the
  stage-4 `eval_levels.csv` for the same checkpoint, mode and level. Every manifest has
  `matches_eval`: the replayed episode's `max_x`, `length`, `flag_get` and `return` equal that row.
  **All 44 videos below: `matches_eval = true`.**
- **Full colour, every emulator frame.** The frames come from the NES screen (240×256 RGB) under
  `JoypadSpace`, not from the 84×84 grayscale observation. 60 fps = real time (`--frame-stride k`
  writes every k-th frame at 60/k fps; `--frame-stride 4` = one frame per agent step, 15 fps).
  The frame is scaled 2×, with a bar on top: run, level, episode, agent step, x, action
  (`R` = right, `RA` = right+A, `NOOP`) and where the action came from: grey = random-start
  prefix, white = policy, orange = ε-random.
- **Selection.** From the 30-episode protocol pool: `best` (flag first, then highest `max_x`,
  then shortest) and `median` (the lower-middle episode by `max_x`). `worst`, `first` and
  explicit `--episodes` indices are also available.
- **Format.** MP4 with the `mp4v` codec (MPEG-4 Part 2): plays in VLC and Windows Media Player, not
  in every browser. OpenCV's pip wheel has no working H.264 encoder here and imageio/ffmpeg are not
  in the venv; nothing was installed for this.
- **How it works** (`public/project/src/generalization/video.py`): two passive wrappers are spliced
  into `make_env`'s chain, one under `JoypadSpace` that copies each frame, one on top that counts
  agent steps. They change no observation, reward or info and draw no random numbers.
  `generalization/selfcheck.py` (check 5) asserts that the observations and the `evaluate()` rows
  are identical with and without recording.

## Where the files are
| What | Where | In git? |
|---|---|---|
| Videos (`.mp4`), plus a contact sheet `.png` and a manifest `.json` next to each | `A:\courses\reinforcement learning\project\videos\<stage>\<run>\<level>_<select>_ep<k>.mp4` (443 MB for the 44 below) | **No** (`*.mp4` is git-ignored) |
| Contact sheets (8 frames, ~30 KB) + manifests + `index.json` per run | [`public/experiments/stage-3-reward-shaping/2026-11-23_videos/`](../../experiments/stage-3-reward-shaping/2026-11-23_videos/README.md) | yes |
| Logs of the 2026-11-23 recording | `A:\courses\reinforcement learning\project\videos\logs\` | no |

`<stage>` is the `runs\<stage-...>` part of the checkpoint path (the default-reward DDQN and PPO
runs were trained in stage 2, so they sit under `stage-2-dqn-vs-ppo`), `reference` for reference
policies. `<run>` is the run folder name, plus `_step<N>` for a non-final checkpoint and
`_sampled` for sampled PPO, or `--label`.

The manifest holds the checkpoint path and SHA-256, the train step, the commit (`git` of the code
that recorded), the episode index, `max_x`, `length`, `flag_get`, `return`, `end_reason`,
`default_return`, `stall_frac`, `jump_frac`, `hack_flags`, `matches_eval`, the pool it was selected
from (`pool_source`, all 30 `max_x` values), frames, fps and the protocol.

## How to record

Python: `A:\courses\reinforcement learning\project\venvs\mario-cu126\Scripts\python.exe`, run
from the repo root. Each run × level costs one pass over episodes 0..k (to reach episode k with the
same random state) plus the MP4 encoding: 0.5–3 min on the GTX 1080. If no `--eval-csv` has the 30
rows, the pool is played first (one more pass).

```powershell
$PY  = "A:\courses\reinforcement learning\project\venvs\mario-cu126\Scripts\python.exe"
$R   = "A:\courses\reinforcement learning\project\runs"
$CSV = "--eval-csv", "$R\stage-4-generalization\main-gtx1080-prelim\eval\eval_levels.csv",
       "--eval-csv", "$R\stage-4-generalization\stage3-shaped-gtx1080\eval_levels.csv"
$REC = "public\experiments\stage-3-reward-shaping\2026-11-23_videos"

# DDQN default reward (stage-2 GTX finals)
& $PY public\project\scripts\record_video.py --levels 1-1,1-2 --select best,median --device cuda @CSV --record-dir $REC `
  --checkpoint "$R\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s0" `
  --checkpoint "$R\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s1" `
  --checkpoint "$R\stage-2-dqn-vs-ppo\main-gtx1080\ddqn_default_1-1_s2"
# DDQN shaped reward (stage-3 finals + s0 at 550k, its best eval point)
& $PY public\project\scripts\record_video.py --levels 1-1,1-2 --select best,median --device cuda @CSV --record-dir $REC `
  --checkpoint "$R\stage-3-reward-shaping\main-gtx1080\ddqn_shaped_1-1_s0" `
  --checkpoint "$R\stage-3-reward-shaping\main-gtx1080\ddqn_shaped_1-1_s0\checkpoint_step550000.pt" `
  --checkpoint "$R\stage-3-reward-shaping\main-gtx1080\ddqn_shaped_1-1_s1" `
  --checkpoint "$R\stage-3-reward-shaping\main-gtx1080\ddqn_shaped_1-1_s2"
# PPO reward scale 1.0 (stage-2 GTX finals), deterministic
& $PY public\project\scripts\record_video.py --levels 1-1,1-2 --select best,median --device cuda @CSV --record-dir $REC `
  --ppo-mode deterministic `
  --checkpoint "$R\stage-2-dqn-vs-ppo\main-gtx1080\ppo_default_1-1_s0" `
  --checkpoint "$R\stage-2-dqn-vs-ppo\main-gtx1080\ppo_default_1-1_s1" `
  --checkpoint "$R\stage-2-dqn-vs-ppo\main-gtx1080\ppo_default_1-1_s2"
# random reference
& $PY public\project\scripts\record_video.py --levels 1-1,1-2 --select best,median --device cuda @CSV --record-dir $REC `
  --reference random
```
(The 2026-11-23 recording ran the same four commands from Git Bash, in parallel.)

Other options: `--episodes 3,7` (explicit indices), `--select worst,first`, `--ppo-mode sampled`,
`--eval-seed`, `--eps`, `--start-mode`, `--n-episodes` (pool size), `--frame-stride`,
`--label` (one per `--checkpoint`), `--stage`, `--out` (default: env `MARIO_OUT`, else
`A:\courses\reinforcement learning\project\videos`), `--allow-unsafe-load` (only for a trusted
checkpoint that fails the safe `weights_only` load; same rule as `eval_generalization.py`).
Exit code 1 (and a `WARNING` line) if any replayed episode differs from its pool row.

### Alon's node checkpoints
The checkpoints stay on the node (`<run>/out/checkpoint_final.*`), so these are recorded there, as
a normal listener job (`python <script.py> <args>`, output under `{out}`; no subprocesses: OpenCV
encodes in-process). `<run>` is taken from the folder above `out`, and the node `eval_levels.csv`
files (paths replaced by `<run>\out\...`) are matched by run name + file name. Pool CSVs: the copies
in `public/experiments/stage-4-generalization/2026-11-22_node-stage4/node/<job>/eval_levels.csv`.

```bash
N=public/experiments/stage-4-generalization/2026-11-22_node-stage4/node
# PPO reward 1/15 (the PPO main runs), top action + eps, and sampled
python public/project/scripts/record_video.py --out {out} --levels 1-1,1-2 --select best,median \
  --eval-csv $N/s4_ppo_rs15_s012/eval_levels.csv --ppo-mode deterministic \
  --checkpoint <alt9_ppo_rs15_s0>/out --checkpoint <alt9_ppo_rs15_s1>/out --checkpoint <alt9_ppo_rs15_s2>/out
#   (same again with --ppo-mode sampled -> runs named alt9_ppo_rs15_s<i>_sampled)
# DDQN proposal (stage-2 main)
python public/project/scripts/record_video.py --out {out} --levels 1-1,1-2 --select best,median \
  --eval-csv $N/s4_ddqn_proposal_s012/eval_levels.csv \
  --checkpoint <stage2_ddqn_s0>/out --checkpoint <stage2_ddqn_s1>/out --checkpoint <stage2_ddqn_s2>/out
# 7-action DDQN ablation: ONLY from the 7-action copy of main (the ACTIONS line in
# baseline_ddqn/env.py), like its stage-4 job; on main the loader refuses a 7-action Q head
python public/project/scripts/record_video.py --out {out} --levels 1-1,1-2 --select best,median \
  --eval-csv $N/s4_ddqn_7act_s012/eval_levels.csv \
  --checkpoint <alt3_ddqn_7act_s0_r2>/out --checkpoint <alt3_ddqn_7act_s1_r2>/out --checkpoint <alt3_ddqn_7act_s2_r2>/out
```
`--device` defaults to `auto` (ROCm torch reports itself as `cuda`). If the node's torch/driver
gives a different greedy action than the evaluation did, `matches_eval` is false and the video is
still a valid episode, just not the CSV row. Only the `.png` + `.json` files need to come back (a few
hundred KB); the MP4s can stay on the node or be sent separately (≈ 5–40 MB each).
Not yet tested on the node: OpenCV's `mp4v` writer there (it is in `requirements-common.txt`).

## Recorded 2026-11-23 (GTX 1080, CUDA)
Pool = the 30 protocol episodes (eval seed 1000, ε 0.05, mixed starts), taken from the stage-4
GTX records (`main-gtx1080-prelim/eval`, `stage3-shaped-gtx1080`). x = `max_x` (level pixels).
1-1 landmarks: first Goomba x ≈ 296, first pit x ≈ 1,130–1,140, second pit / floating bricks
x ≈ 1,410–1,510, Goomba group after the Koopa x ≈ 1,950–2,010, flag ≈ 3,160. 1-2 landmarks: first
Goomba pair x ≈ 180, block steps x ≈ 290–480, enemies under the first brick-and-coin structure
x ≈ 665, Koopa / Goombas at the second structure x ≈ 880–895.

| Run (checkpoint) | Level | Best (ep: x, steps) | Median (ep: x, steps) | What the agent does |
|---|---|---|---|---|
| DDQN default s0 (final) | 1-1 | 17: 1,512, 224 | 15: 1,126, 162 | Runs and jumps almost every step (jump_frac ≈ 0.5); clears the early Goombas and pipes, dies in the first pit (median) or near the second pit (best) |
| | 1-2 | 19: 888, 137 | 12: 181, 25 | Median: runs straight into the first Goomba pair. Best: clears the steps, killed by the Koopa / Goombas at the second structure |
| DDQN default s1 (final) | 1-1 | 23: **2,750**, 541 | 13: 706, 107 | Best: furthest of all videos, through the stone stairs and their gap, killed by Goombas after the last pipe. Median: killed by a Goomba between the pipes |
| | 1-2 | 5: 894, 259 | 20: 482, 134 | Hesitates at the block steps (stall ≈ 0.4, jump ≈ 0.8), then dies to enemies at x ≈ 482 (median) or 894 (best) |
| DDQN default s2 (final) | 1-1 | 15: 1,502, 267 | 14: 1,138, 172 | Same pattern as s0: first pit (median), second pit area (best) |
| | 1-2 | 11: 878, 152 | 28: 354, **2,000** | Median: **stuck at a block step for ~1,950 steps** (keeps jumping in place, the clock runs out: `stall;clock_out`) |
| PPO default (scale 1.0) s0, deterministic | 1-1 | 21: 1,420, 304 | 3: 297, 43 | Median: dies at the first Goomba. Best: pauses at the tall pipe (x 434), then dies at the second pit |
| | 1-2 | 3: 878, 249 | 5: 482, **2,000** | Median: **stuck in front of a block step until clock-out** (`stall;clock_out`), like DDQN s2 |
| PPO default s1, deterministic | 1-1 | 14: 1,410, 303 | 17: 670, 276 | Median: **jumps in place against the tall pipe (x 434) for ~120 steps** (jump_frac 0.97, `jump_spam`), then dies to a Goomba |
| | 1-2 | 20: 668, 328 | 28: 179, 24 | Median: first Goomba pair. Best: hesitates at the steps (stall 0.68), dies under the first structure |
| PPO default s2, deterministic | 1-1 | 14: 1,427, 252 | 25: 898, 225 | Hesitates at pipes (stall 0.16–0.41), jumps a lot (0.66–0.83) |
| | 1-2 | 20: 894, 249 | 15: 180, 25 | Median: first Goomba pair; best: second structure |
| DDQN shaped s0 (final, 1M) | 1-1 | 28: 1,945, 312 | 9: 297, 43 | Median: **jumps into the first Goomba** (19 of its 30 episodes end at x 291–298, against 1 of 30 at 550k: the collapse from 1,229 at 550k to 418 at 1M in the training evals; 1,134 → 562 mean in this 30-episode pool). Best: through both pits, killed by the Goomba group after the Koopa |
| | 1-2 | 5: 892, 179 | 28: 355, **2,000** | Median: **stuck at a block step until clock-out**, same spot as DDQN default s2 |
| DDQN shaped s0 at 550k (its best eval point) | 1-1 | 28: 2,006, 319 | 5: 1,138, 190 | What changed: at 550k the median episode clears the first Goomba and runs to the first pit; by 1M the same seed dies at the first Goomba. Best episodes are alike (~2,000) |
| | 1-2 | 23: 892, 176 | 12: 181, 25 | 550k is worse on 1-2 (median = first Goomba pair) than the 1M checkpoint |
| DDQN shaped s1 (final) | 1-1 | 1: 2,013, 311 | 19: 1,126, 216 | Median: first pit. Best: Goomba group after the Koopa |
| | 1-2 | 29: 892, 174 | 2: 666, 114 | Clears the first Goombas and the steps quickly; median dies under the first structure |
| DDQN shaped s2 (final) | 1-1 | 8: 1,947, 367 | 26: 805, 136 | Median: Goomba between the pipes. Best: waits at the third pipe (x 594, ~50 steps), then reaches the Goomba group |
| | 1-2 | 1: 668, 705 | 18: 182, 25 | Median: first Goomba pair. Best: **~600 steps of hesitation at the block steps** (stall 0.84, `stall`) before dying at x 668 |
| Random reference | 1-1 | 23: 1,415, 486 | 17: 722, 158 | Random right / right+A; lucky jumps over the first Goombas; falls into the second pit (best) |
| | 1-2 | 14: **1,104**, 216 | 5: 666, 197 | Best: random jumps land on top of the brick structures and get past x 894, further than any agent's best on 1-2 |

**Summary of what the videos show**
1. **1-1:** every learned agent has the same "run right and jump" style (jump share 0.4–0.6 for
   DDQN, up to 0.97 for PPO). The deaths cluster at the same few places: the first Goomba (x ≈ 297),
   the first pit (≈ 1,130), the second pit (≈ 1,420–1,510) and the Goomba group after the Koopa
   (≈ 1,950–2,010). No recorded episode reaches the flag (completion is 0 in all these pools).
2. **Shaped s0 degradation (550k → 1M):** visible directly: the median episode at 1M is a jump into
   the first Goomba, at 550k it is a run to the first pit (19/30 vs 1/30 episodes end at the first
   Goomba).
3. **Stuck / hesitating (reward-hacking table):** the only long episodes are "stuck at a block step on
   1-2" (DDQN default s2, PPO s0, DDQN shaped s0; 2,000 steps, `stall;clock_out`) and "jumping in
   place against the tall pipe on 1-1" (PPO s1, `jump_spam`). These are failures to get over an
   obstacle, not reward farming: no score / coin gain.
4. **1-2 (zero-shot):** the agents fail at the same three spots: the first Goomba pair (x ≈ 180;
   the median of 5 of the 10 checkpoints), the block steps (stuck, see 3), and the enemies at the
   brick structures (x ≈ 666 and ≈ 880–895). None gets past x 894; the random reference does once
   (1,104) by landing on the bricks.

## Open
- Alon's node checkpoints (PPO 1/15, DDQN proposal, 7-action) are not recorded yet (commands above).
- Optional: an H.264 copy for browsers / slides needs ffmpeg (not installed).
