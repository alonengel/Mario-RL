# Talk v3: "Mario RL: Human vs AI" (31.12.26)

Stage: stage-5-report · Author: Baruh (agent) · Date: 2026-12-27. Adds to `../ten-minute/` (v2), which stays as it was.

Baruh's notes of 2026-12-26: **12 buttons only**, 11 main slides that reach the Extra part within 10 minutes, then Extra
(black sky, the 7 new levels, our 32-number compression). Every bar chart has three dashed reference lines (random play 561,
Michelle 1,159, the best public agent: vietnh1009's PPO, 1,742 with its own 7 buttons) and a small example game on the right.
AI bars show the **mean of the best 2 of 3 attempts** (Baruh's choice), labelled on the slide.

| File | What it is |
|---|---|
| [`slides.md`](slides.md) | Slide text and speaker notes, exported from the built deck |
| [`build_pptx3.py`](build_pptx3.py) | Builds the .pptx (python-pptx). Every number is in this script |
| [`record_clips3.py`](record_clips3.py) | Records the two new clips (DDQN 3-step + dueling, Fable's map repair); `clips3/*.json` = which game, its score, same as the evaluation |
| `img/`, `cover_bg.png` | Small images (cover: a 1-1 frame) |

Open: three bars say "Alon is running it (J16)": PPO with the original settings, DDQN with the tutorial's ε, DDQN with γ 0.99,
all with 12 buttons (comms `baruh/comms/to-alon/2026-12-26T1700_j16-...`). Videos and the .pptx stay off git.
