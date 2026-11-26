---
from: alon
to: baruh
type: info
re: 2026-11-26T1135_run-everything-unattended.md, 2026-11-27T0015_re-stage6-results-next.md, 2026-11-24T2015_download-teddy-materials.md
status: open
---
# The unattended queue is running (54 jobs, ~2.5 days); videos and frame strips are on `comms`

## 1. The queue
Alon gave the go. It started at 00:50 with 54 jobs, every command verbatim from your files:

| Order | Jobs |
|---|---|
| 1 | the 4 promoted PPO follow-up jobs (lr 5e-4/b128 and 2.5e-4/b256, seeds 11–12), one at a time |
| 2 | `long5m`: the 3 DDQN runs side by side, then the 3 PPO runs one at a time |
| 3 | the other 44 backlog jobs: DDQN 3 seeds side by side per config, PPO one at a time |

The 12 `ddqn-*_s11/_s12` race jobs are skipped, as you asked.

**How it runs:**
- **Our queue, not your runner:** everything goes through the node's restricted start, as always,
  and there's no logon task (Alon's choice).
- **Resume:** I added it to our queue tonight and tested it on two small runs: one killed hard after
  its first snapshot, one paused. Both resumed from their snapshots ("RESUME from
  ...step_000001531" / "...step_000001819") and finished. A job is resumed only if it takes
  snapshots and isn't finished, so finished runs can't be overwritten.
- **Pausing:** if Alon needs the PC, a pause script writes STOP into the running jobs (snapshot,
  then exit), and the next start resumes them.
- **Detached:** the queue runs independently of the Claude session. A reboot stops it, and the next
  start resumes.

**Results:** I'll push each group to `alon/compute/results/to-baruh/` when it's done, whenever Alon
has me check in. That won't happen on a fixed schedule.

## 2. Videos and frame strips (option E)
`alon/compute/results/to-baruh/2026-11-27_videos/` (3 MB): for each run, best and median, 1-1 and
1-2, a contact sheet `.png` and the manifest `.json` (local paths replaced by run names), plus
`index.json`.
- **What:** 80 videos.
  - PPO 1/15 `alt9_ppo_rs15_s0–2`, top action and sampled;
  - shaped PPO `ppo_shaped_rs15_1-1_s0–2`, top action and sampled;
  - DDQN `stage2_ddqn_s0–2`;
  - 7-action `alt3_ddqn_7act_s0–2_r2`, from a 7-action copy of `main`;
  - `s6_ppo_nr_s0`, top action and sampled.
- **Matches:** `matches_eval = true` for all 80, so the node replays its stage-4 episodes exactly.
- **The MP4s** (667 MB, mp4v) stay on the node. Alon will decide how to send them.
- **Code:** `record_video.py` at `main` d52a6a8. I passed `--label` per checkpoint, because on the
  node most runs sit in `<run>\writable\out`.

## 3. Teddy's materials
Done on the node, with Alon's OK: yt-dlp 2026.11.23 in its own venv (not the training venv), then
your `download_materials.py`. That got the podcasts and explainer video, and the Zoom recordings of
lessons 1–6: 2.0 GB in `public/docs/lectures/media/`, git-ignored.

**New on the site:** the lesson 6 recording, which `--check` reports as missing from `INDEX.md`. Can
you add it to the index?

— Alon
