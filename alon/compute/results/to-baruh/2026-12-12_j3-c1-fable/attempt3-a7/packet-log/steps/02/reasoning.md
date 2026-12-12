# Step 2 — pits: take off a little later and hold longer; after a pit: stay on the ground

Built on step 1 (score 1359.0; baseline 1149.2). Same idea as step 1: new hand-made hidden units in unused rows of
Linear 7, driven by the pit-edge channels of the last conv layer. Rows 2 and 3 are new, row 1 (T) is extended.

## What the step-1 trace showed (call 001)
- Pit 1: deaths went from 12 to 2. Both remaining deaths were caused by a random action (game 2: random release two
  decisions after take-off; game 25: a random jump press while waiting, Mario landed with A still held).
- Pit 2 (x 1376-1424): 19 games arrived, 4 died. Two were random releases in the rise (games 4, 24). Game 7: random
  release. **Game 11 took off at x = 1327 with a full hold and still hit the far wall** — so the network's own
  take-off point at pit 2 (pit edge at picture column ~55-56, which S from step 1 does not cover) is right at the
  limit: 1327 dies, 1328 survives. Pit 2 needs the same "wait a bit longer" as pit 1.
- **The two Goombas at x about 1505, right after pit 2, are now the biggest loss: 8 of the 15 games that got past
  pit 2 died there.** Comparing the 8 deaths with the survivors:
  - survivors (games 5, 10, 21, 27) stayed on the ground after landing from the pit and jumped at x = 1478-1495
    (Q1-Q0 = +0.3 .. +1.8 at take-off, then +2.4 .. +5 while rising): they stomp or clear both Goombas;
  - the deaths hopped earlier, at x = 1443-1453 (Q1-Q0 = +1.2 .. +2.5 in the games where Mario stands further right
    on the screen, or a weak +0.1 .. +1 hop in the others), came down at x about 1490-1500 right in front of the
    Goombas and could not jump again in time.
  So the rule "after landing behind the pit, stay on the ground until the pit has scrolled ~60 px behind Mario" turns
  the losing pattern into the winning one; the network's own jump signal then fires at the right place.

## The edit
1. **Unit 2 "SB = pit edge still in the middle zone: keep waiting"** (new).
   `SB = ReLU(400*c43[6,5] - 176)`, output weight -2 on Q1. Channel 43 is the pit-only channel (0 on every frame
   without a pit, also in the step-1 trace). c43[6,5] > 0.44 means the pit's left edge is still at picture column
   >= 56 (pit 1) / >= 53 (pit 2). SB overrides T (max +30) there, so take-off moves from column 58 to column 55 for
   pit 1 (x about 1054-1077 instead of 1046-1068; safe window 1040-1098) and from column 55-56 to column 52-53 for
   pit 2 (x about 1335-1362; safe window 1328 to ~1368). Offline on the step-1 frames: every frame with the edge at
   columns 56-61 (pit 1) / 54-59 (pit 2) is strongly negative, every frame one or two columns later is positive.
2. **Unit 1 "T = jump and hold"** (extended): added `+30*c19[5,6]` and bias -4 -> -7. c19[5,6] is another pit
   feature (pit edge at columns ~43-53, max 0.16 without a pit, removed by the bias). T now stays on for ~6
   decisions after take-off at both pits (down to edge column 43 / 40) instead of ~4-5, which covers the whole
   rise, so a dip of the network's own Q difference in mid-air cannot release A.
3. **Unit 3 "S2 = a pit is just behind Mario: stay on the ground"** (new).
   `S2 = ReLU(60*(c43[6,0] + c43[6,1] + c40[6,0] + c40[6,1]) - 36)`, output weight -0.2 on Q1.
   The same edge channels as in step 1 but in the two left-most columns of the feature map: active while the pit's
   right edge is at picture columns ~25-42, i.e. from landing until about 55-60 px behind the pit; gives
   Q1-Q0 = -3 .. -18, enough to cancel the early hops (+0.1 .. +2.5). It ends at x about 1466-1484 after pit 2; the
   network's own signal there is slightly negative until x about 1478-1495 and then turns positive, which is exactly
   the take-off of the surviving games.
   The threshold 36 needs both channel 43 (pit only) and channel 40 (edge) to respond.

Offline check on all 12 700 frames of calls 000 and 001: units 0-3 are never active on a frame without a pit; the
decision changes only at x 1000-1200 and 1280-1500 (the two pits and the stretch behind them).

## What I expect
- Pit 2: the "1327" type of death disappears; random releases in the rise remain (about 10 %).
- Goombas at 1505: most of the 8 deaths should disappear (I expect 2-3 instead of 8). Those games then run into the
  next group of Goombas at x about 1940-2030, where 4 of 6 died in step 1, so the gain per rescued game is roughly
  400-500 px.
- After pit 1 the same unit keeps Mario on the ground for x about 1140-1190. There is nothing to jump over there, so
  I expect no harm; the one risk is the Goomba that drops from the bricks at x about 1230 (it killed game 15 in
  step 1) — the waiting changes the timing there in an unknown direction.
- Overall: score about 1450-1550.
