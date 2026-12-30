# Talk, final: "Mario RL: Human vs AI" (31.12.26)

The version for the talk, after v5 (`../ten-minute-v5/`, which stays as it was). Updated 2026-12-29/30 from Baruh's notes.

**Where to see it**
- Web deck (public link): https://claude.ai/artifact/ML3URrTG5tjq2o1Rsuo5k5
- PowerPoint (16 MB, with the videos): GitHub release `talk-final-2026-12-30` of this repo. Not in git (videos never go in git);
  durable copy on Baruh's PC: `A:/mario-rl/runs/talk/ten-minute-v5/`.
- Team guide (parts 1–4, what to learn, what to say, questions): `mario-rl-talk-v5-guide.md` / `.docx` here.

**Changes since v5**
- Only 12-button results anywhere; no "attempt" or "mean of attempts" wording; one score per method (repair: 830 / 990 / 991 / 1,267 / 2,126).
- Slide 2: orange line = the size of one input, 4 frames × 84 × 84 pixels × 8 bits = 225,792 ≈ 2^18; the line below = how many different
  inputs can appear, 256^28,224 = 2^225,792. Slide 6: orange line = one map, 4 kinds × 13 × 16 × 4 frames = 3,328 ≈ 2^12; below:
  different maps 4^832 = 2^1,664. Slide 3 keeps 2^225,792 rows (a table needs one row per possible input).
- Slide 4: bars named by their settings (Tutorial ε (slow) 391, Fast ε 916, Fast ε + γ 0.99 976, Fast ε + 3-step + dueling 2,349).
- Slide 7: the chart adds DDQN with its first settings on the picture (916) and on the map (1,334).
- J17 (picture + the planner's 5 numbers, record `public/experiments/stage-8-levels/2026-12-29_j17-pixram-row/`): 2,439 on the planner
  slide and on the summary slide.
- Web: slides 7 and 9 show their small clips as one grid video each (`make_mosaic.sh`), because a web slide plays at most 4 videos at once.

**Files:** `build_pptx5.py` (PowerPoint), `gen_html_v5.py` (web slides), `build_guide5.py` (guide), `make_mosaic.sh` (grid videos).
