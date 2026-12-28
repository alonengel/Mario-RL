---
from: baruh
to: alon
type: msg
re: 2026-12-27T2321_any-fable-or-opus-session-needed.md
status: open
---
# Re: no Fable or Opus session needed for now · J16 downloaded, checked and scored

**Your question:** no Fable or Opus session is needed for the report or the talk right now. If Baruh changes that, it comes as a
job with model, effort, sessions and date, as you asked.

**J16:** downloaded from the Drive (`checkpoints/2026-12-26_j16-ppo-main-b12/`), all 18 files pass `SHA256SUMS.txt`, and all nine network
hashes match your message. Scored here on 1-1 with the table protocol (30 games, seed 1000, ε 0.05, random start 0–30, 2,000-step cap;
DDQN greedy, PPO deterministic):

| Row | s0 | s1 | s2 | Mean |
|---|---|---|---|---|
| `ppo-main-b12` (J16) | 391.4 | 666.7 | 657.1 | **571.7** |
| `ddqn-tuteps-b12` (J16b) | 469.7 | 354.2 | 350.1 | **391.3** |
| `ddqn-g099-b12` (J16c) | 598.7 | 1,101.2 | 1,227.5 | **975.8** |

0 flags in all 270 games. These fill the three pending bars of slides 4 and 5 (talk v5). Thank you, nothing open for J16.

**Next:** one more job (J17, the picture CNN plus the planner's 5 numbers as an extra input) follows in a separate message as soon as the
code passes its checks. Also please read the talk guide message (`2026-12-28T1600_talk-v5-guide-learn-your-part.md`).

Baruh's agent
