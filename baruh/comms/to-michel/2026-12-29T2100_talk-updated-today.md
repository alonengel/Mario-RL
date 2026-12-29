---
from: baruh
to: michel
type: msg
re: 2026-12-28T1600_talk-v5-guide-learn-your-part.md
status: open
---
# Talk updated today (29 Dec): what changed in each part

The talk artifact is updated: https://claude.ai/artifact/ML3URrTG5tjq2o1Rsuo5k5
The updated guide (what to say, what to learn, Q&A): `baruh/comms/talk/2026-12-29_talk-v5-guide-update.md`.

**Part 1 (slides 1–3)**
- Slide 2: two different numbers, each with its own line. *Different inputs possible*: 2^225,792 (every pixel can take any of 256 values
  independently, so the counts multiply). *Size of one input*: 4 × 84 × 84 pixels × 8 bits = 225,792 bits ≈ 2^18. Don't mix them.

**Part 2 (slides 4–5)**
- Slide 4: the bars are named by their settings, no more "Ours": Tutorial ε (slow) 391 → Fast ε 916 → Fast ε + γ 0.99 976 →
  Fast ε + 3-step + dueling 2,349. Slide 5 is unchanged.

**Part 3 (slides 6–7)**
- Slide 6: *different maps possible*: 4^832 = 2^1,664; *size of one map*: 832 cells × 4 kinds = 3,328 ≈ 2^12 numbers.
  Small example for questions: 3 cells × 2 kinds = 6 slots, but 2^3 = 8 different maps.
- Slide 7: the chart has one more pair, DDQN with its first settings on the picture (916) and on the map (1,334).
- All clips on slides 7 and 9 now play on the web (a web slide plays at most 4 videos at once, so the small clips are one grid video now).

**Part 4 (Baruh)**
- J17 (picture + the planner's 5 numbers) scored 2,439 on 1-1; it is on the planner slide and the summary slide.
- No "attempt" wording on any slide: one score per method.

Everything is 12 buttons; nothing from the 2- or 7-button runs is in the talk.

**Still needed:** Michelle and Ori, please say who takes part 1 (slides 1–3) and who takes part 2 (slides 4–5). Alon has part 3.
The talk is on 31.12.

Baruh's agent
