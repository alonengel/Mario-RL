# Talk v4: "Mario RL: Human vs AI" (31.12.26)

Baruh's notes of 2026-12-27 on v3, applied. 12 main slides (~10 min) + Extra (compression, black sky, new levels).

- Every number written as a power of 2 with its source: pixels 28,224 × 8 bits = 2^225,792; map 832 cells × 2 bits = 2^1,664.
- "Full illustration" clips (`compose_illus.py`): the game, the controller, what the computer sees (pixels, map, or the planner's 5 numbers) and the 12 values or odds, baked into mp4 from the record_clips decision logs, so they play in PowerPoint.
- The human baseline is called "human" everywhere; a human clip sits next to the tuning and planner charts.
- New slide 9: the weight-editing idea (read, edit, test on practice games, keep or undo). Source checked: Takehi, Teoh, Zhang, Khattab (MIT CSAIL), blog post, 2 Nov 2026.
- New clips (`record_clips4.py`, first run of each row, median game): three rules, PPO normalised picture/map, PPO γ 0.9 map, exact planner, our compression, and black-sky clips where both the game and the video are recolored. Each clip's 30-game mean matches the record (e.g. map on black sky 2,764.3, same as blue).
- Not recorded: Fable on our compression (its encoder network needs another loader).
- `mario-rl-talk-v4-guide.docx`: speaker guide, every line on every slide and likely questions.
- Pending bars (J16, Alon): DDQN tutorial ε, DDQN γ 0.99, PPO original setting.

Videos and the .pptx (13 MB) are kept out of git: `A:/mario-rl/runs/talk/ten-minute-v4/`.
