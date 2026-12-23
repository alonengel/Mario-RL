# Step 7 — second pit, last Goomba pair, final stairs (score of step 6: 1677, one game at the flag)

What step 6 showed:
- The valley cells work: nobody stayed at x=2226 (step 5: three games until the time limit).
- A Mario on the single brick now jumps from it (4 of 4), runs along the high bricks and lands behind both Goomba
  pairs. Side effect of the earlier zone start: one ground Mario pressed at x=1892 and landed at 2042 in front of the
  fourth Goomba; one jump was still cut by the look-alike at s 278-290.
- Second stairs, 7 games: the 4 that crossed the pit all got onto the top with A released (three by a one-decision
  random hop from the last step, one flying in) and pressed on the top at x 2423-2428. The 3 that died jumped up
  from the last step with A held, landed at the far end of the top (x 2430-2447) with A still held and walked off.
  The camera lag there was 134 to 161 px, much more than the 134-140 I had assumed, so my "no A" cell sat at
  different places of the 44-px top for different games.
- Last Goomba pair (met at x~2750): the 3 games that died hopped at x 2680-2708, bumped under the low bricks
  (x 2688-2752) and came down in front of the Goombas. The game that finished pressed again at x=2748, after the
  bricks, and flew over them; on the final stairs it needed ~300 decisions of random one-decision hops because the
  look-alike places said "no A" where it stood against a step.

Changes:
| what | step 6 | step 7 |
|---|---|---|
| J11 cells that resemble s 278-290 | vote 2.5x | vote 4x |
| second stairs | A up to s 2266, "no A" cell 2266-2280, A from 2280 | A only for the first step (s 2190-2222); "no A" from 2222 to 2270, so that Mario standing against the last steps (s = 2386 or 2402 minus lag) never holds A and gets up by a short hop; A from 2270 on the top. Replay of the 7 recorded passages: "no A" at every standing position; on the top A first at x 2412-2418 for the 5 games with lag 134-146, at 2439 for lag 155, at 2449 (too late) for lag 161 |
| s 2334-2530 | (end of the table) | deliberately no cells: the look-alikes from the start of the level did the right thing there |
| last Goomba pair | look-alikes only | "no A" for s 2530-2588 (x~2673-2731, under the low bricks), A from 2588: replay gives the first press at x 2724-2744 for the 4 recorded games |
| last pipe and final stairs (s 2681-2900) | look-alikes only | A, one cell per 16 px (replay of the finishing game: A at 43 of its 44 positions from x=2844 to 3055) |
| valley cells | 40 (5 stays) | 32 (4 stays; the dropped one was the same game as another) |
| stripe units for unknown level | 2 | removed (there is no unknown stretch left where they act) |
250 of the 256 units of layer 2 are used. Replay over the proven part (s<1400): 100 of 33654 recorded decisions change,
99 of them to A, 96 of those with Mario standing at the foot of pipe 1 or pipe 3, where A is what he needs.

Not solved: the Goomba pair at x~1790 (8 deaths again; decided by the blink phase of the ?-blocks) and the ~12
games lost before x=1550 to random actions.

Expected: 1-2 more games across the second pit, most of those over the last Goombas, and several at or near the
flag (x 2900-3160) if the standing jumps on the final stairs are quick enough. Mean maybe 1720-1800.
