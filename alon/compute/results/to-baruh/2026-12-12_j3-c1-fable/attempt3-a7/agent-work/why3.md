# Step 3 — behind a pit: keep waiting one or two decisions longer (one new unit)

Built on step 2 (score 1349.9; step 1 1359.0; baseline 1149.2). One new hidden unit (row 4), nothing else changed.

## What the step-2 trace showed (call 002)
- Pit 2: 1 death instead of 4 (the remaining one is a random release in the rise). The later take-off works.
- Pit 1: 3 deaths, all three started by a random action (a random jump press during the wait, or a random release
  right after take-off). Nothing in the network can undo those.
- The "wait behind the pit" unit S2 does what it was built for: after pit 2 every game now stays on the ground
  until x about 1470 and then makes one clean jump. **But 7 of 17 games still die at x 1504-1532.** With the clean
  jumps the reason became visible: a brick block hangs at x about 1504-1520, three tiles above the ground, exactly
  where Mario meets the two Goombas. Outcome against take-off x (17 games, all single take-offs):

  | take-off x | 1477 | 1478-1488 | 1492-1493 | 1495-1497 |
  |---|---|---|---|---|
  | result | 3 of 3 die | 8 of 8 survive | 3 of 3 die | 3 of 3 survive |

  At 1478-1488 Mario bumps the block from below and drops onto the Goombas (stomp); from 1495 on he passes the block
  and jumps over both; at 1477 he clips the block's left corner, at 1492-1493 its right corner, loses his speed and
  lands beside a Goomba.
- When S2 ends, the network's own Q difference is weakly positive (+0.1 .. +0.4) one decision too early for the
  games whose screen is scrolled the furthest: they leave at 1477 (pit edge at picture column 20.3-20.9).

## The edit
**Unit 4 "W2": `ReLU(10 * c19[5,2])`, output weight -0.6 on Q1.**
c19[5,2] is another pit-edge feature of the last conv layer: it is on while the right edge of a pit that Mario has
just crossed is at picture columns 20-30 and switches off between column 20 and 19. So it prolongs the wait of S2
(which ends at column ~24) down to column ~20: Q1-Q0 gets -1 .. -3 for columns 21-24 and about -0.5 at column 20.3.

Checked offline on the step-2 frames (decision at each game's take-off frame):
- the three "1477" games get a negative Q difference there (+0.38 -> -0.14, +0.37 -> -0.98, +0.14 -> -1.8) and
  will leave one decision later, at 1484, inside the good window;
- a game that left at 1478 moves to 1485 (still good); the games that left at 1480-1484 are untouched (unit = 0),
  except game 21 (left at 1483, pit edge at column 19.9): its Q difference goes from +0.24 to -0.06, so it will
  probably leave at 1490 instead, a take-off point I have no data for (between the good 1488 and the bad 1492).
  That is the price of the stronger weight: with -0.4 game 21 stays but game 3 (+0.38 -> +0.03) is not rescued;
- of the games further right on the screen, the one at 1488 moves to 1495 and one of the three at 1492 moves to
  1499 (both in the second good window); the two others at 1492/1493 are not reached by this unit and will
  probably still die.
Without a pit the feature is silent except at x 120-220 (start of the level, values <= 0.8 on frames where the
network already says "do not jump", plus weak hops at x about 160 that it will now suppress) and 3 frames at
x 720 with value 0.07 against a Q difference of +3.8. It never fires on a frame where Mario is stuck.

## What I expect
- Deaths at x 1504-1532 go from 7 to about 3-4 (games 3, 7, 20 and 6 should now pass); those games then face the
  Koopa at x about 1650 and the four Goombas at x about 1950-2030, so each rescued game gains 150-500 px.
- After pit 1 the same unit delays the first hop by one decision (x about 1200 instead of 1193); the bricks at
  x 1232 make that region risky either way (one death per call so far), so I expect no clear change there.
- Slightly fewer weak hops before the first Goomba (x 120-240), which should help rather than hurt.
- Overall: about +30 to +60 on these 30 games (score roughly 1380-1420).
