# Step 2 - undo the "jump when stalled" default; in the normal regime no left, and A only to start a jump or while rising

Starts from `base.npz` again (step 1 is not kept, except its left-action penalty).

## What step 1 taught me (call 001, score 1254.8 vs baseline 1496.4)
* Good: no game ran into the 2000-decision limit standing still, and with braking removed 8 of 9 crossings of the
  second pit succeeded (baseline: 13 of 17; the one failure was a random action).
* Bad: making right+A+B the default in the silent regime removed a behaviour I had not understood. Constructed scenes
  (Mario static next to a 4-high pipe at column 5, 6, 7, 8) show that when Mario stands blocked at column 6-8 the
  network prefers left+A+B: it backs off about two cells, turns round (releasing A) and takes a fresh run-up jump.
  With my default it instead held right+A+B against the pipe. A jump only starts when A goes from released to pressed,
  so with A already held nothing happens until a random action releases it (about 3 % per decision). Result: 11 deaths
  at x 680-723 (the Goomba between pipes 2 and 3 reaches the waiting Mario) and 6 at pipe 4 (x 898).
  So the first part of step 1 (flattening units 487/204/457 and the right+A+B bias) is dropped.

## The underlying problem: A is pressed while Mario is still falling
In the baseline trace 263 of 605 landings (43 %) happen with A already held, and in 164 of them the network asks for A
again on the ground, where it cannot produce a jump. 11 of the 24 deaths come within 8 decisions of such a landing
(Mario runs into a Goomba "wanting" to jump, or arrives at a pipe unable to jump). The network is almost indifferent
about A when it is not on the ground: for airborne falling states in the normal regime the margin best-A minus
best-non-A has median -1.1 and A is still chosen 33 % of the time. Real jump starts are decisive: fresh A presses on
the ground have a median margin of 8.4 (15 with an enemy ahead, 25 at a wall, 9 at a pit); the weak ones (45 % below 3)
are jumps with nothing ahead.

## The edit (only `8.weight`)
BB = the 14 units that are on (sum about 300) while Mario advances at his normal column.
ASC = units 318, 277, 402, 158, 254, 289, 95, 503, 469, 189, 286, 386, 263, 113: they fire while Mario rises (sum:
median 54 rising, 2 falling, 1 on the ground in the recorded states; 25-83 rising and exactly 0 falling / landed /
standing in my constructed pipe scenes).
1. `8.weight[A-actions 2,4,5,7,9, BB]` -2.5/300 each: pressing A costs about 2.5 while Mario is advancing.
2. `8.weight[A-actions, ASC]` +0.05 each: the cost is given back (and a little more) while he is rising, so a started
   jump is held. In a constructed scene of a jump right beside a pipe at column 7 the baseline picks no-button / up on
   the way up (a jump cut short); the edited network picks right+A+B.
3. `8.weight[left actions 6,7,8,9, BB]` -2/300 each (as in step 1): no braking / turning back while advancing.
Nothing changes when the BB units are silent, so the back-off behaviour at walls stays as in the baseline.

## What I expect
* Offline on the baseline states (normal regime): A-actions while falling drop from 31 % to about 11 %, at the apex from
  31 % to 16 %, on the ground from 20 % to 15 %; while rising they go from 55 % to 63 %.
* Fewer landings with A held, so more jumps that actually start: fewer deaths at the Goombas (x 300, x 690) and fewer
  arrivals at pipe 4 unable to jump. No braking before pit 2.
* Risk: a needed jump whose margin is below about 2.5 comes one decision later.
