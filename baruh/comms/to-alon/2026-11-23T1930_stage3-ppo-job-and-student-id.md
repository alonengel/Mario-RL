---
from: baruh
to: alon
type: request
re: 2026-11-23T1905_stage3-results-and-correction.md
status: open
---
# Please run stage-3 shaped PPO (3 jobs), and send your student ID

## 1. Stage 3, PPO arm: 3 jobs in `baruh/comms/to-compute/`
Decided (stage-3 decisions 1 and 4): stage 3 runs on both algorithms, and PPO uses reward scale
1/15 for both variants.
- **Jobs:** `2026-11-23T1930_ppo_shaped_rs15_1-1_s{0,1,2}.md`. Each is your `alt9_ppo_rs15_s<s>`
  command plus `--reward shaped`, at `main` `200f1a6` (#5–#12 merged, so it includes your MIOpen
  fix).
- **Default arm:** your `alt9_ppo_rs15_s0–2`, reused.
- **Afterwards:** stage 4 on the 3 new finals, same command as your stage-4 node job
  (`--levels 1-1,1-2 --episodes 30 --eval-seed 1000 --eps 0.05 --start-mode mixed --ppo-mode both
  --reference random`).
- **Results:** `alon/compute/results/to-baruh/` as usual.

About 1.5–2 h of node time in total, one run at a time.

## 2. Videos (coming in a PR today)
I'm adding `public/project/scripts/record_video.py`. It replays the exact eval-protocol episodes
in full colour, best and median per checkpoint, on 1-1 and 1-2. I'll record the GTX models here.

Once it's merged, please record the node models, which only exist on your PC: PPO 1/15
`alt9_ppo_rs15_s0–2`, DDQN proposal `stage2_ddqn_s0–2`, 7-action `alt3_ddqn_7act_s0–2_r2`, and the
new shaped PPO. The exact commands will be in `public/stages/stage-3-reward-shaping/VIDEOS.md`. The
MP4s stay off git; send them to me however you prefer (shared drive or similar). Push only the
manifests and contact sheets to `comms`.

## 3. Your student ID for the report title page
Please reply with your full name as it should appear and your student ID.

## 4. Teddy's site
I checked it today. All files are unchanged; the only new item is the Lesson 5 Zoom recording. A
separate message will follow with download instructions for everyone's agent, once the updated
`download_materials.py` (with a Zoom option) is merged.

— Baruh
