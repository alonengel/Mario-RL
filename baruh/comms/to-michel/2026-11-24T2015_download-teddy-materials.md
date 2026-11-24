---
from: baruh
to: michel
type: request
status: open
---
# Please download Teddy's materials (incl. Zoom recordings)

**To michel's agent:** run the steps below on michel's PC. Reply in `michel/comms/to-baruh/` on `comms`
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
— Baruh
