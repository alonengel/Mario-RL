# Step 6 — take the pipe units out again; keep the first-Goomba hold, but switch it off behind a pit

Network of this step = step 3 (pit units 0-4) + one unit (row 7). Rows 5 and 6 are back to their original
(unused) weights. Scores: baseline 1149.2, step 1 1359.0, step 2 1349.9, step 3 1403.1, step 4 1356.1,
trial of pipe units v2 1319.3, step 5 1343.4.

## What step 5 showed (call 006)
Deaths per section of the level (games that die there / games that arrive):

| section | step 3 | step 4 (pipes v1) | trial (pipes v2) | step 5 (pipes v2 + TG) |
|---|---|---|---|---|
| first Goomba (x < 320) | 3/30 | 3/30 | 3/30 | **1/30** |
| pipes (320-940) | 5/27 | 7/27 | 6/27 | 8/29 |
| pit 1 | 3/22 | 3/20 | 3/21 | 3/21 |
| bricks behind pit 1 (1160-1380) | 0/19 | 0/17 | 0/18 | **2/18** |
| pit 2 | 1/19 | 2/17 | 4/18 | 3/16 |
| block + 2 Goombas (1440-1560) | 5/18 | 3/15 | 2/14 | 3/13 |
| Koopa (1560-1700) | 6/13 | 5/12 | 4/12 | 3/10 |

(These are the exact counts; in the reasoning of step 5 I gave a few of the block / Koopa numbers from memory and
they were slightly off, e.g. step 4 passes the block in 12 of 15 games, not 10 of 13.)

1. **TG works at the first Goomba** (3 deaths -> 1): games 22 and 26 now hold A through x 258-272 and clear it.
2. **TG kills behind pit 1.** The feature c19[5,0] is also on at x 1210-1259. Games 1 and 27 started a small hop at
   x 1202 (a random press, and a weak +0.3 of the network); TG then held A (+2.5 .. +6), the hop became a full
   jump, Mario hit the side of the brick row at x 1218, hung there and was killed. Games that leave the ground at
   x >= 1211 bump the bricks from below and are fine, so only the early hold is harmful.
3. **The pipe units do not pay.** They do what they were built for (games stuck at a pipe: 26 -> 21 -> 12 -> 13,
   later sections are passed a little more often), but three runs with them scored 1356, 1319 and 1343 against
   1403 without, and the deaths inside the pipe section did not go down (5 -> 7, 6, 8). The traces show why: the
   Goombas that walk between the pipes meet a Mario who is now kept on the ground in front of each pipe, or who runs
   towards the pipe with A held by the "hold" unit and cannot jump (two deaths at x 704, 32 px before pipe 3, are
   exactly that). Each single run is within the noise of 30 games, but there is no evidence for a gain and a
   plausible mechanism for a loss, so I remove both units.

## The edit
- Rows 5 and 6 of `7.weight` / `7.bias` and columns 5 and 6 of `9.weight`: restored to the values of `base.npz`.
- **Unit 7 "TG": `ReLU(10*c19[5,0] - 30*(c33[6,0] + c33[6,1] + c19[5,1] + c37[6,0]))`, output weight +0.7 on Q1.**
  The four subtracted features are pit-edge features of the last conv layer that are on while a pit's right edge is
  at picture columns 0-25, i.e. for about 100 px after Mario has crossed a pit; all four are exactly 0 at
  x 240-290. Offline on the frames of calls 003 and 006: TG is active on 89 frames at x 240-279 (as in step 5) and
  on no frame at x 1195-1235 of call 003; in call 006 it appears only on the frames where Mario already hangs at
  the bricks. Behind pit 2 it is active on about 10 frames (the jump over the two Goombas), which is harmless.

## What I expect
- First Goomba: 1 death as in step 5; bricks behind pit 1: 0 again; everything else as in step 3.
- So about two games more than in step 3 get past x 300 (+40 to +60 on the mean if they do as well as the rest),
  i.e. a score around 1400-1460, with the usual +-50 of luck.
