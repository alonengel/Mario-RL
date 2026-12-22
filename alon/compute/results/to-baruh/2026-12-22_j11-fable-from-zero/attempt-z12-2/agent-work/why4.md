# Step 4 - keep accidental jumps short

Built by `work/build2.py okg2=1 ledge2=1 blk=1 sky=1 stair2=1 float1=1 noreason=1`; `work/check2.py` passes (0
failures); `work/replay.py` confirms that the builder with the step-3 options still reproduces step 3 exactly and
that the new options change recorded decisions only where intended (listed below). Nothing was fitted. Trials 005
and 006 were used to see the effect in the game.

## What step 3 showed (2758.9, 22 of 30 at the flag)
Without a random action at the wrong moment Mario now reaches the flag. 5 of the 8 deaths followed a random action:
* twice a random A press while Mario walked over a single "?" block: my "hold A while rising" turned it into a full
  jump from the block, which came down just in front of the next Goombas;
* once a random A press on the ground next to a brick: full jump, same end;
* once, on the third stair step, the random action fell exactly on the decision where A must be released for the
  short stair hop, so the hop became a full jump into the pit;
* once a random B on a pipe (long jump into the first pit; not addressed).
A random action takes A away from me for one decision, but what happens after it is my own choice.

## Changes (all are vetoes on "keep A held"; Q[2] and Q[4] get -10 from these units)
1. **No reason, no long jump (noreason).** New conv-1 detector FLAT1 (centred one cell below Mario): Mario in the
   air one row above flat ground that continues one cell ahead, nothing in front of him. Linear 6, per Mario
   column: FLAT1 with Mario in row 9 AND no enemy in row 10 from 1 column behind to 6 ahead AND no pit within 3
   columns -> release A. One decision after a take-off from flat ground this is true exactly when none of my own
   triggers can have started the jump (enemy jumps have an enemy near, wall and pit jumps do not have flat ground
   ahead, block climbs always have an enemy 3-5 columns ahead). So a jump started by a random action stays a hop
   of 42 px and lands on ground the map already showed to be free.
2. **A jump from a single floating block is a hop (float1).** I never jump from such a block (I walk off). Seen one
   decision after take-off: Mario in the air with a one-cell gap below, and a solid cell two below (or two below
   and one left) that has nothing solid under, left or right of it (conv 1: MAIR and SFB; conv 3: AND of the two
   at vertically / diagonally adjacent cells).
3. **Second chance for the stair hop (stair2).** In the air, pit within 3 columns ahead (not under Mario), the top
   of the next column 2 rows below him and his own column lower: he is already above the step, so release A even
   if the first release was lost.

Places where these change a decision on the recorded maps of step 3: (1) 31 decisions, 28 of them within 3
decisions after a random action, the other 3 during a bounce off a stomped enemy (A has no effect there);
(2) exactly the 3 random jumps from single blocks, among them the two deaths; (3) only at the third stair step.

## Trials
* 005 (as here but the no-reason rule also excused "a block ahead"): 2792.5, 23 of 30. Two games died after a
  random jump next to a brick: the excuse let it become a climb onto the brick and a drop in front of Goombas.
* 006 (this network, excuse removed): 2809.1, 24 of 30.

## Expectation
2809.1 (same network as trial 006). All 6 remaining deaths follow a random action at a moment where one decision
decides: 2 when the jump off the second pipe is cut short, 1 at the landing in front of the Goombas after the
3-cell pit, 1 running jump over the double pair cut short, 1 random B before a block climb, 1 landing at the Koopa.
