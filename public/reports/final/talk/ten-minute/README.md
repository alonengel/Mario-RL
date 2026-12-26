# 10-minute talk (12 slides)

Stage: stage-5-report · Author: Baruh (agent) · Date: 2026-12-25

A short version of the talk: the RL story on level 1-1 first (MDP, DDQN and PPO, what each
change did and why), then our innovation (the object grid, the planner, and networks written by a
language model). About 50 s per slide. The 15-minute version in [`../slides.md`](../slides.md) stays as it was.

| File | What it is |
|---|---|
| [`slides.md`](slides.md) | Text of every slide plus its speaker notes, exported from the built deck (`slide_text.py`) |
| [`build_pptx.py`](build_pptx.py) | Builds `mario-rl-talk.pptx` (python-pptx, 16:9, Arial). Every number on the slides is in this script |
| [`img/`](img/) | Small images the script draws: four game screens, the black-sky pair, the object-grid frame + `grid.json`, `edits.json` (the 7 model edits vs 420 random edits). `grab.py` made the grid frame |

## Build
```
python -m venv .venv && .venv\Scripts\pip install python-pptx
set MARIO_TALK_MEDIA=<folder with img\p_*.jpg posters and clips\*.mp4>
.venv\Scripts\python build_pptx.py out.pptx
```
The four clips (random play, PPO on 1-1, PPO on 1-2, the model-written network through the warp
pipe) and their posters are **kept off git** with the other videos. The built `.pptx` embeds them,
so it stays off git too.

## Where the numbers come from
All numbers were checked against the records on 2026-12-25 (training score = mean of the last 3
evaluations; final networks = 30 games, ε 0.05, starts 0–30, seed 1000). The main sources are
`@tbl:all`, `@tbl:zero` and the stage-6/7/9/10 records under `public/experiments/`. If the report's
numbers change, change `build_pptx.py`, rebuild, and re-export `slides.md`.

Open: talk date, speakers per slide. The final deck goes to `public/submissions/` only with
Baruh's or Michel's approval.
