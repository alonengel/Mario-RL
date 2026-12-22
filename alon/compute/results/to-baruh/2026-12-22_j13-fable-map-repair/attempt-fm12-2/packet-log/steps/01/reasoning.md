# Step 1: give the network a sensible default when its hidden layer is silent

## What I saw in the baseline (call 000, score 1496.37)
- In 3527 of 9380 decisions almost the whole hidden layer is off (4 units or fewer above 0.05, usually 1 or 2),
  and all 12 Q values are within about 0.4 of each other (Q near -2 ... +1 instead of the usual 50 ... 110).
  This happens when Mario stands still or creeps in a place the network does not know: the valley between the
  two stair pyramids (x about 2206-2226), the first step of the last staircase (x about 2894), the foot of a
  pipe, the screen's left edge after he walked back. With fast movement at the usual column 7 it never happens
  (x change >= 8 per decision: 0.1 % silent; x change 0: 90 % silent).
- In these states the action is decided by leftovers: the policy takes `left+A+B` (1960 times) or `A` (1262).
  Both keep A held, so no new jump ever starts, and `left` moves Mario further away from the part of the screen
  the network knows. Episodes 17 and 19 spent about 1600 decisions each like this and ended by the 2000-decision
  limit (x 2227 and 2905); the same drift to the left shows up before several deaths (episodes 12, 21, 16, 28).
- Hidden unit 487 is the marker of this condition: it is on in 99 % of the silent states with Mario at column 5,
  96 % at column 7, 77-91 % at columns 1-4 and 6, with a large activation (median 14.9), but in only 6 % of the
  fully awake states (60+ units on; mean activation 0.23, 95th percentile 0.84). Its output weights are flat
  (-0.14 ... -0.18 for all 12 actions): it lowers the value of the state and has no opinion about the action.

## The edit (4 numbers in `8.weight`, column 487)
`W8[right+A+B, 487] += 0.30`, `W8[right+A, 487] += 0.18`, `W8[right+B, 487] += 0.18`, `W8[right, 487] += 0.09`.

Reason for the direction: when the network has no opinion, the safe default in this level is to keep going right
and to jump (a wall, a pipe or a stair step is what usually stopped Mario). With A held all the time a jump
starts right after any decision in which A happened to be released (a random action), and it is then held to
full height - enough to leave the valley or to get over a pipe. Moving right also brings Mario back to the
column and speed at which the network is awake.

Reason for the size: in the silent states with unit 487 on, the weight that `right+A+B` needs to win is below
0.05 in 95 % of them and below 0.26 in 99 %. In awake states the unit is nearly off, so the edit should not
touch normal play.

## Check on the recorded baseline states (forward pass only, no game)
- silent states: the chosen action changes in 55 %; `left` actions fall from 56 % to 8 %; `right+A+B` is chosen
  in about 1940 of them (the rest, about 1500, are states at the screen's left edge where unit 487 is off).
- half-silent states (5-39 units on): 33 % of the decisions change, `left` 31 % -> 16 %.
- awake states (40+ units on): 0.9 % of the decisions change.

## What I expect
- No more endless `left+A+B` in the valley / at the last staircase: those games should move on within some tens
  of decisions (after a random release of A) instead of timing out. Fewer games that end by the time limit.
- Less drifting to the left in front of pipes and enemies.
- The score should go up, but only 2 of the 30 games were clearly lost to this, so I expect a modest gain
  (roughly +50 to +150); one call has a noise of about +-150, so I will judge the edit mostly by the trace:
  number of silent decisions, number of time-limit games, behaviour at x 2206-2226 and x 2894.
