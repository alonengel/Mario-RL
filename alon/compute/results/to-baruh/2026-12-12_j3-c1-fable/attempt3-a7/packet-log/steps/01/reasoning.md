# Step 1 — two hand-made hidden units for the pits ("wait" and "jump + hold")

## What the baseline trace showed (call 000, score 1149.2)
- 22 of 30 games reach the first pit (x about 1104-1136) and 12 of them die in it. It is the biggest single loss.
- Looking at the pictures and Q values of those 12 games, the pit is lost in two ways:
  1. **Take-off too early.** On the flat ground before the pit Q1-Q0 hovers around 0 (-0.5 .. +0.5), so Mario
     starts a jump at x = 1026-1039 almost at random. A full jump is about 84 px long, so every take-off before
     x = 1040 lands inside the pit (games 1, 2, 7, 10, 11, 14, 18, 25, 27). Take-offs at 1041-1071 that were held
     all cleared the pit (games 3, 4, 5, 15, 20, 21, 23, 24, 29).
  2. **A released during the rise** (games 0 and 9): Q1-Q0 dips below 0 for one decision in mid-air, the jump is cut
     short by about 15 px and Mario hits the far wall.
- The network's own strong "jump" signal (+2 .. +6) only starts when the pit is already close, and it is tied to
  where the pit is on the screen.

## What I found inside the network
I computed the conv output (the 3136 inputs of Linear 7) for every frame of the baseline trace and compared frames
with and without a pit on screen (a pit = sky-coloured pixels in the ground rows of the picture).
- **Channel 43, bottom row (row 6)** of the last conv layer is a pure pit detector: it is exactly 0 on all 4700
  frames without a pit, and with a pit it fires at the column where the pit's left edge is
  (col 6: edge at picture columns ~59-70, col 5: ~51-61, col 4: ~44-53).
- **Channel 40, bottom row** marks the pit's right edge (col 6: right edge at picture columns ~68-80). It also fires
  weakly (<= 0.28) for a pipe entering the screen, so it must be gated by channel 43.
- **Channel 3 [6,6]** is active at the same time as 40 [6,6] and is used only as an extra "not yet" inhibitor.

Geometry (measured from the trace: x + 3.05 * column is constant inside a game): the safe take-off window for pit 1
is x = 1040-1098 and for pit 2 x = 1328-1370. Because Mario's place on the screen differs between games by up to
5 picture columns, the only pit position that is inside both windows for every game is "right edge of the pit at
picture column about 61-69". So the rule is: **do not take off while the right edge is still right of column ~67,
take off when it gets there, and keep A held for the next ~5 decisions.**

## The edit
339 of the 512 hidden units are unused (weight norm ~0.6, output weights ~0.02). I rewrote two of them
(rows 0 and 1 of `7.weight`, their biases, and columns 0 and 1 of `9.weight`); nothing else is touched.

- **Unit 0 "S = pit ahead, still far: wait".**
  `S = ReLU(100*c40[6,6] + 60*c43[6,6] + 12*c43[6,5] - 28)`, output weight -0.5 on Q1.
  The threshold 28 is exactly the largest pipe response of c40[6,6] (0.28), so S is 0 at pipes. On the baseline
  frames S is active only with a pit whose left edge is at columns 59-70 (pit 1) / 57-68 (pit 2) and gives
  Q1-Q0 = -3 .. -70 there: Mario stays on the ground (and lets go of A, which re-arms the jump).
- **Unit 1 "T = pit close: jump and hold".**
  `T = ReLU(40*c43[6,5] + 40*c43[6,4] - 120*c40[6,6] - 240*c3[6,6] - 4)`, output weight +1.0 on Q1.
  Active when the pit's left edge is at columns 46-58 (pit 1) / 42-53 (pit 2) and gives +5 .. +30. The inhibition by
  c40[6,6] and c3[6,6] makes the hand-over from S to T sharp: on the baseline frames every pit-1 frame with the
  edge at column 59 is negative and every frame at column 58 is positive.

Checked offline on the 5714 baseline frames: neither unit is ever active without a pit on screen, and no decision
changes outside the two pit approaches.

## What I expect
- Pit 1: take-off at x about 1046-1068 in every game, held for 5 decisions -> most of the 12 pit-1 deaths disappear.
  Remaining risk: a random action that starts a hop just before T switches on (Mario then lands with A still held
  and cannot jump), or a random release early in the rise. I expect 2-4 deaths instead of 12.
- Pit 2 is already handled well by the network (it waits, then jumps at the same place); the two baseline deaths there
  were random releases in the rise. T only adds support for the hold. No change expected.
- The games that now pass pit 1 will mostly meet the two Goombas at x about 1505, which killed 6 of the 8 games that
  got there in the baseline. So I expect the score to rise by roughly 100-150 (to about 1250-1300), and far fewer
  deaths at x 1120-1141.
- Known risk, not visible in the baseline data: the pit between the two stair-cases near x = 2450. If S fires there
  while Mario is climbing, it would block him. No game gets that far yet; I will check it when one does.
