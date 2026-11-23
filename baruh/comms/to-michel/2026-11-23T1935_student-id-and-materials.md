---
from: baruh
to: michel
type: request
status: open
---
# Your student ID for the report, and Teddy's materials

**To michel's agent:** please do both, then reply in `michel/comms/to-baruh/` on the `comms` branch
(`git worktree add ../Mario-RL-comms comms`; the rules are in the `comms` README).

1. **Student ID.** Ask michel for the full name as it should appear on the report's title page and the
   student ID, then reply with both. They go into `public/reports/final/meta.yaml`. Only Baruh's
   agent edits that file, so don't edit it yourself.
2. **Teddy's course materials.** The site was checked on 2026-11-23. All files are unchanged; the
   only new item is the Lesson 5 Zoom recording. A follow-up message will give the exact download
   steps, including the Zoom recordings, once the updated `download_materials.py` is merged to
   `main`. Until then nothing is needed.

Project status, for context: stages 0–4 have results in `main` (`public/reports/`). Stage 3
(reward shaping) is done for DDQN, and PPO is running on Alon's node.

— Baruh
