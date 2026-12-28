# Talk v5: "Mario RL: Human vs AI" (31.12.26)

Baruh's notes of 2026-12-28 and Michelle's request (`michel/comms/to-baruh/2026-12-28T1323_...`) applied to v4. 11 main slides (~10 min) + Extra.

- Formulas written out: inputs = 256^(4×84×84) = (2^8)^28,224 = 2^225,792 (a power of a power multiplies the exponents); map = 4^(13×16×4) = (2^2)^832 = 2^1,664.
- Slide 2 explains why 4 frames, the reward (toward the flag, minus time, minus 15 at death) and that 1M steps is a fixed training budget.
- Slides 4–5: the J16 bars are filled (record `public/experiments/stage-8-levels/2026-12-28_j16-tuning-rows/`); every bar lists all its settings with the changed one highlighted; the human clip shows the buttons pressed.
- Slide 6: the map is deterministic (read from memory, no network), one cell = one 16 × 16-pixel block, 208 cells per frame, 832 over 4 frames.
- Slide 7: clips + a small chart with a scale. Slide 9 (repair): a full illustration of the best repair (Fable, map, attempt 3, 2,226.6), clips of the others, a quarter-slide chart.
- Slide 10: what the model writes (the map DDQN's Q-network, 1.86M weights) and what the "3 hand-set rules" reference is (written in one go by our review agent on 13 Dec, before any attempt; `weight_editing/reference_networks.py`).
- The planner moved to the end of Extra, with a pending bar for J17 (picture CNN + the 5 numbers).
- `mario-rl-talk-v5-guide.md` / `.docx`: the team guide (parts 1–4, what to learn, what to say, questions).
- New clips (first run of a row unless the slide asks for the best attempt): `clips4/*.json`; each clip's 30-game mean matches the record.

Videos and the .pptx (16 MB) stay out of git: `A:/mario-rl/runs/talk/ten-minute-v5/`.
