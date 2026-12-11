# Step 1: time the jumps over the pits (two hand-built hidden units)

## What I found
- Baseline (call 000): score 1149, all 30 games die. 12 of 30 die in the first pit (x about 1108-1136),
  2 in the second pit (x about 1378-1422).
- From the saved pictures I estimated Mario's height (scroll-compensated frame difference). A full jump
  (A held) lasts about 12 decisions and carries Mario about 84 px. Landing needs x >= far edge - 12
  (pit 1: x >= 1124; pit 2: x >= 1410). So the take-off must be at most ~96 px before the far edge.
- The network takes off too early: pit 1 at x = 1026-1054 (91-110 px before the far edge), pit 2 at
  x = 1326-1337 (85-96 px). Many pit-1 deaths are take-offs at 1026-1039 that land at 1110-1123, just short.
  The other pit-1 deaths are A released in the middle of the jump (mostly unit 489, which pushes Q1-Q0 down
  by up to 3.6 when the pit is near), so the jump is cut short.
- Conv feature channel 40, bottom row (row 6), is a clean pit detector: it is ~0 everywhere in the level
  except at the two pits (max 0.28 elsewhere). Its active column tracks the FAR edge of the pit, the same
  way for both pits: column 6 when the far edge is ~110 px ahead, column 5 at ~83 px, column 4 at ~56 px.

## The edit (only two dead hidden units are reused; nothing else changes)
Units 59 and 76 never fire in the baseline (pre-activation < 0 on all 5714 recorded states) and their
weights are tiny, so I rewrote them. cN = conv feature (channel 40, row 6, column N), flat index 40*49+42+N.
- Unit 59 "wait": h = ReLU(c6 + 0.3*c5 - 0.3), adds -8*h to Q1-Q0 (9.weight[0,59] = +4, [1,59] = -4).
  It is on while the far edge is more than ~80 px ahead, so Mario does not take off too early.
  The threshold 0.3 is above the largest value c6 takes outside the pits (0.28), so it never fires elsewhere.
- Unit 76 "jump/hold": h = ReLU(c5 + c4 - 1.5*c6 - 0.3), adds +4*h to Q1-Q0 (9.weight[0,76] = -2, [1,76] = +2).
  It is on when the far edge is ~55-85 px ahead: on the ground it makes Mario jump, in the air it keeps A
  held so the jump is not cut short (it outweighs the dip from unit 489).
- A first trial with only the 'wait' idea plus zeroing unit 489 (call 001) scored 1209. It showed that unit
  489 is also useful (on the ground at the pit edge it makes Mario release A so a new jump can start), so I
  left 489 alone. A trial with these two units but without the 0.3*c5 term in unit 59 (call 002) scored 1272;
  its remaining pit-1 deaths were a hop just before the wait zone that pressed A while still in the air and
  then held it. The 0.3*c5 term extends the wait zone by ~1 decision so such hops land first.

## What I expect
Offline on the recorded states, the first changed decision in every affected game is a suppressed early
take-off at pit 1 (x 1026-1054), and nothing changes outside the pit regions.
Take-off should move to about x 1050-1060 at pit 1 (lands ~1135-1145) and about x 1336-1345 at pit 2
(lands ~1420-1430), both with a safe margin. Expect fewer pit deaths and a score around 1270-1350.
Deaths from random actions in mid-jump and the Goombas near x 1500 remain.
