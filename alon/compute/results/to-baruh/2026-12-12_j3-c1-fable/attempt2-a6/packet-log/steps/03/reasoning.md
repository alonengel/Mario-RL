# Step 3 — "a tall pipe is close ahead: keep A held" unit

## What step 2 showed (call 002, score 1390; step 1 was 1327, baseline 1149)
- Step 2 did what was expected: deaths at the two goombas after the second pit fell from 10 to 6, nothing got worse.
- Looking for what the remaining deaths have in common, one thing stood out: Mario often gets **stuck against a
  pipe** for 30–90 decisions (pipe 2: 9 games, pipe 3: 13 games, pipe 4: 10 games). He stands at the foot of the pipe
  with A held; the network keeps asking for "jump" (Q[1]-Q[0] = +0.7 … +1.2, positive in 93–100 % of those
  decisions), but a held button cannot start a jump, so he only gets free when a random action lets go of A.
- Being stuck is not harmless. Each time Mario jumps away from a wall he was pushing, the game stops scrolling for
  16 frames, so he ends up standing ~12–15 px further right on the screen for the rest of the game. Everything the
  network (and my units from steps 1–2) does is tied to screen columns, so these games are mistimed later:
  of the 6 games in this state 3 died at the goombas at x~1500 (against 3 of 16 normal games), and in the baseline
  6 of 7 died in the first pit. Two of the four deaths at the goomba between pipes 2 and 3 also follow an 80+
  decision wait at pipe 2.
- Why he gets stuck: the approach jump is cut short. To get on a 3- or 4-block pipe A must stay held for almost the
  whole rise. In the games that clear the pipe the actions over the last 50 px are `1111111`, but the weakest
  Q[1]-Q[0] in that stretch is only +0.0 … +0.7. In the games that get stuck there is a release in that stretch,
  usually by a hair (-0.1 … -0.9). Measured against the pipe's position on screen (pipe's left edge, picture
  column): the network's "jump" is strong at columns 54–60 (+3 … +11) and nearly gone at columns 46–52
  (+0.4 … +1.6), although Mario is still rising there and reaches the pipe at column ~45.

## How the network sees pipes
Like the pit detectors of step 1, there are clean pipe detectors after the last conv layer. For pipes 2, 3 and 4
(3 and 4 blocks tall), by picture column of the pipe's left edge:
- ch22 at (row 5, col 5): columns 50–58; ch60 at (5,5): 52–60; ch62 at (4,4): 48–54
- ch22 at (5,4): 44–48; ch7 at (5,3): 44–50
They are silent when no pipe is there (<= 0.5 % of frames between x 1000 and 2300).

## The edit
Dead hidden unit 2 (row norm 0.62, output weights -0.02/-0.03) is overwritten:
- `7.weight[2]` = 0, then +1 on ch22(5,5), ch60(5,5), ch62(4,4) and +0.5 on ch22(5,4), ch7(5,3)
- `7.bias[2]` = -0.3, `9.weight[:,2]` = (0, +2.5)
On the step-2 frames the unit is 1.0–2.4 for pipe columns 50–58, ~0.5 at 59–60, 0 from 61 on, and only 0.1–0.6 at
columns 44–47. So Q[1]-Q[0] rises by about +2.5 … +6 while the pipe is 20–55 px ahead. It is 0 where the network
decides *when* to take off (columns 60–62) and it is small at the spot where a stuck Mario stands (I gave those two
detectors half weight on purpose: at pipe 3 the network's own value dips below 0 in 7 % of stuck decisions, which
frees him, and I do not want to remove that).
On the 6931 recorded frames it changes Q only at x 400–960 (pipes) plus 5 frames at the first stairs by <= +0.6;
72 decisions flip, all from "release" to "hold", all on a pipe approach.

## What I expect
- Fewer cut jumps on the approach to pipes 2–4, so fewer and shorter waits at the foot of a pipe (I expect the
  number of games stuck at pipe 2 to drop from 9 to about 3; less at pipes 3 and 4, where some releases are strong).
- Because of that, fewer games with Mario displaced on the screen, and therefore fewer mistimed jumps later.
- Mario still gets stuck when a random action interrupts the jump; that is not addressed.
- Everything after pipe 2 is re-shuffled by this change (different timing against the goombas), so the 30-game
  score can move by chance in either direction; the direct evidence to check afterwards is the number of stuck
  decisions at each pipe. Expected score: about 1400–1500.
