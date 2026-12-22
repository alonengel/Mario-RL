# Step 5 — "a pit is coming up further ahead": do not hold A yet

Starts from step 4 (2157.8, 8 flags). Adds one new unit (hidden unit 4, unused until now). Nothing else changes.

## What step 4 showed (call 006)
The largest remaining loss is the pit inside the second staircase: 9 of the 17 games that reached it died there
(x 2466-2478), all in the same way (also 8 of 12 in call 005 and 9 of 15 in call 003).
Decision-by-decision comparison of victims and survivors:
- victims take off on the flat ground 2-3 tiles before the first step (x 2334-2346) at full running speed. The flight
  peaks in row 5 and comes down on the last tile of the two-tile top; at the decision where Mario appears on the top
  he is still a few pixels in the air, at the next decision (12 px further) he is already past the edge. There is no
  decision in which a jump could start: pressing A at touch-down failed in 4 of 4 cases.
- survivors start their jump only when they touch the first step (x ~ 2355), bump into the steps, climb them one by
  one, arrive on the top slowly, stay on it for 3-5 decisions and jump over the pit from its edge.
The early take-off is the network's general habit for tall obstacles (unit 482 fires when a wall is 2-4 tiles ahead and
when a pit is 1-3 tiles ahead; A is greedy in 83 % of the decisions with a tall wall 3 tiles ahead). I cannot remove
that habit in general (the same unit triggers the jumps over the pits), and a full jump is the right thing at pipes.
What is special about this staircase is the pit behind it, which is already on the screen at take-off
(map columns 14-15, i.e. 6-7 tiles ahead of Mario).

A second, smaller problem with the same signature: jumps that are still in the air when a pit scrolls in tend to come
down into it (deaths at x 1126 and 1433-1443 in call 006).

## The network's own pit feature
In the bottom row of conv-3 cells, cell (6,7) sees map columns 12-15 and rows 10-12. On 24 000 recorded states
(calls 003-006), with "pit" = both ground rows empty in some column 12-15 of the newest map:

| feature | P(active, pit in view, picture scrolling) | P(active, no pit) | P(active, pit in view, picture motionless) |
|---|---|---|---|
| ch 52 @ (6,7) | 0.49 | 0.000 | 0.00 |
| ch 58 @ (6,7) | 0.45 | 0.000 | 0.00 |
| ch 23 @ (6,7) | 0.38 | 0.000 | 0.00 |
| ch 0 @ (6,7)  | 0.30 | 0.000 | 0.00 |
| ch 34 @ (6,7) | 0.25 | 0.000 | 0.00 |

Each one answers to a different position of the pit edge inside the cell; together (sum > 0.5) they are on in 69 % of
all pit-in-view states, in 100 % of them at the two ordinary pits when the pit begins in columns 12-15, and in not one
of 21 800 states without a pit there. They are silent when nothing moves, so the unit cannot block a jump while Mario
stands against a step.

## The edit
unit 4 = ReLU(ch52 + ch58 + ch23 + ch0 + ch34, all at cell (6,7), - 0.5), output weight -15 on the five A-actions.
Typical activation 1.2-6, so -18 or more: larger than the wish to take off (+14 median at the staircase) and larger
than the "keep A while rising" bonus.

Recomputed on the recorded states with the whole network:
- second staircase: with the pit in map column 15, A on the ground 65 % -> 0 %, in the air 89 % -> 17 %;
  pit in column 14: in the air 94 % -> 23 %. Pit in columns <= 13: unchanged (the jumps from step to step and the
  jump from the top, where the pit is in columns 9-11, are untouched).
- ordinary pits: on the ground nothing changes (the network does not jump there anyway; its take-off happens with
  the pit in columns 8-9 where the unit is off: A 92 % and 100 % as before). In the air with a pit in columns 11-15:
  A 23-81 % -> 0-14 %, i.e. a flight that approaches a pit is cut short and ends in front of it.
- everywhere else: no state changes (unit never active).

## What I expect
- Fast arrivals at the second staircase turn into slow ones (no take-off, or a hop that is cut and ends on the first
  steps): clearly fewer than 9 deaths in the staircase pit, more flags.
- Fewer landings in the two ordinary pits.
- Risk: an enemy that has to be jumped while a pit is 4-8 tiles ahead (did not occur in the 4 traces); a flight that
  would have cleared a pit completely is cut and ends in it (I found no such flight: the long ones from the fourth
  pipe ended in the pit, not behind it).
