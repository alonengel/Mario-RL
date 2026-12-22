# Step 5 - come down slowly when an enemy is ahead; no long jump from a high ledge without a reason

Built by `work/build2.py okg2=1 ledge2=1 blk=1 sky=1 stair2=1 float1=1 noreason=1 ledge6=1 brake=2 d3=1`;
`work/check2.py` passes (0 failures); the builder with the step-4 options still reproduces step 4 exactly
(`work/replay.py`). Nothing was fitted. Trials 008, 009, 010 were used; before each, the places where a new rule
changes a decision on recorded maps were listed and read.

## What the earlier runs showed
Step 4 (2809.1, 24 of 30): every death followed a random action at a moment where one decision decides. Counting
such deaths over the last five runs (150 games), one place stood out: the jump off the second pipe (10 deaths, 5
of them in trial 009 alone). The jump must be a full one to pass the Goomba in the valley; when a random action
takes A away in its first two decisions it becomes a hop that comes down 12-20 px in front of that Goomba, and on
the ground there is no time left. It is also the most expensive death (x about 690).
Second: a random jump 3-4 columns before the 3-column pit (4 deaths in about 300 games). I had decided "hold or
release" from Mario's column, but the decision is made one decision after take-off, 7 px later, so a take-off 3.4
columns before the pit was read as "3 columns: hold" and the full jump of 5.25 columns ended in the pit.
Measured for this step (statistics only): one decision of LEFT in the air takes about 1 px per decision off
Mario's speed (7 -> 6); with no direction pressed the speed does not change.

## Changes
1. **Air brake (brake).** New detector STALL (conv 1, on Mario's feet): in the air, nothing solid below, below-left,
   below-right or right of him, and neither of the two previous maps shows him one row lower: the jump is over and
   he is not next to something to land on. Linear 6, per Mario column: STALL in rows 5-7 with an enemy on the
   ground 3-5 columns ahead, or in rows 8-9 with an enemy 2-4 columns ahead; no pit from 7 columns behind to 4
   ahead (not after the running jump over a pit); no enemy from 4 columns behind to 1 ahead (not in the middle of
   a jump over a group). Then action 6 (left) gets +10. Mario comes down about 8 px shorter and at less than half
   his speed. On the decision of landing, with an enemy 1-2 columns ahead, left once more (LAND: stands now, did
   not one decision ago). The normal rule then jumps one decision later, with room to spare.
   A full jump is not affected: while Mario still rises STALL is 0, and on its way down the enemy is already under
   or behind him.
2. **3-column pit, 3 columns ahead: release (d3).** Rising, bottom row empty in columns c+3, c+4, c+5 and not in
   c+2 -> no A. The hop ends before the pit and the normal pit jump follows.
3. **High ledge without a reason: walk off (ledge6).** At the end of a platform with Mario in row 6 (4 cells above
   the ground), no enemy on the ground 1-7 columns ahead and no pit within 3 columns -> no A. Such a jump is long
   and serves nothing; with a random B before it, it reached the first pit. Pipes 2 and 3 keep their jump (there
   is a Goomba below), the stairs before the pit too (pit).

Dropped: "wait at a wall while the enemy behind it is 6-7 columns away" (trial 008, 2761.5). The trace showed the
Goomba walks away from the wall at that moment, so the wait only delayed Mario and changed nothing at the top.

## Trials
* 009 (change 3 only): 2595.8, 22 of 30; 5 deaths at the second pipe (all cut jumps), 2 in the 3-column pit.
* 010 (this network): 2945.1, 26 of 30. The same 5 cut jumps happen again: 4 are now survived (brake for 3-4
  decisions, left on landing, jump one decision later); the 5th had the Goomba already 2-3 columns ahead when the
  cut came, too close for the brake. Both pit games are survived.

## Expectation
2945.1 (same network as trial 010). The 4 deaths left all follow a random action: the cut jump just mentioned, a
random A exactly on a landing in front of the Koopa, the running jump over the double pair cut short, and the
climb onto the "?" block cut short.
