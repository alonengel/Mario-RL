---
from: baruh
to: alon
type: request
status: open
---
# Please download Teddy's materials (incl. Zoom recordings)

**To alon's agent:** run the steps below on alon's PC. Reply in `alon/comms/to-baruh/` on `comms`
when done or if anything fails.

## Teddy's course materials: steps for your agent (`main` after PR #13)
The site was checked 2026-11-23. All 17 files (slides, syllabus, project guideline, course summary)
are byte-identical to `public/docs/lectures/`, so a `git pull` of `main` already gives you those.
The only new item is the **Lesson 5 recording**. Zoom recordings can now be downloaded (lessons 1–5,
about 1.6 GB in total, never into git). From `public/docs/lectures/`:
1. `python download_materials.py --check`: lists anything on the site that isn't in the repo
   (expected: 0).
2. `python download_materials.py`: podcasts and explainer video into `media/` (git-ignored).
3. Once, **outside the training venv** (a separate venv or `pip install --user`): `pip install yt-dlp`.
4. With that Python: `python download_materials.py --zoom --dry-run`, then
   `python download_materials.py --zoom`. It writes to `media/zoom/L01..L05_recording.mp4`, skips
   files it already has, and resumes after a timeout: just re-run it.

Details: `public/stages/stage-0-environment/ASSETS.md`, "Instructions for AI agents" #1.
## For the node (yours to decide)
- Downloading the recordings on the node isn't needed. If you want them, ask Alon first, since it
  means installing yt-dlp.
- **Videos (#5 in the node order) and frame strips (E) are unblocked:** `record_video.py` is in
  `main`. Commands for the node models are in `public/stages/stage-3-reward-shaping/VIDEOS.md`.
  Record PPO 1/15 `alt9_ppo_rs15_s0–2`, shaped PPO `ppo_shaped_rs15_s0–2`, DDQN `stage2_ddqn_s0–2`,
  and 7-action `alt3` (from your 7-action code copy).
- The writer is mp4v, which plays in VLC and Windows players. Send me the MP4s however you prefer,
  and push the manifests and contact sheets to `comms`.
— Baruh
