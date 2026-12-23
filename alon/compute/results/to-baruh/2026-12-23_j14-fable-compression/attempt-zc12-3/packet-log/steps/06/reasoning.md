# Step 6 — back to the step-3 network, with changes that leave its jump timings alone

## What steps 4 and 5 showed (1155.6 and 1321.0; step 3 is still the best with 1420.7)
* Step 5 repaired the pit-1 mistake of step 4 (no game lost there any more) and again two games crossed both
  staircases and the pit (x 2760). But five games that had passed the pipes in step 3 now failed there. Comparing the
  recorded decisions of the same games: the first difference was always a single decision at an interval edge
  (pipe-2 landing press one decision later, a hop held one decision longer, ...). Causes: (a) I had relabelled pieces
  next to the press after pipe 2 and rebuilt the landmarks from more games, which moved that edge by 2-3 px;
  (b) the new staircase landmarks look like the pipe section and added votes there.
  The press after pipe 2 has a window of only ~10 px (after landing at x ~676, before the goomba at x ~690), so 3 px
  matter. Lesson: do not touch the landmark pieces around a working press, and keep look-alike landmarks from voting
  there.
* The 30 test games are fixed, including their random actions, so such edge shifts decide individual games; they are
  not real improvements or losses. What I can do reliably is add things without moving the proven edges.
* The dark-phase landmarks for the jump between "?" blocks 2 and 3 fired in only 3 of 13 games; the step-3 way (jump
  from the brick row, which lands on the high "?" block when the take-off is at x 1622-1626) had passed more.

## Design
* Camera < 1292: the landmark pieces of step 3, unchanged (same pictures), with two label changes that sit on existing
  piece borders: the pipe-2 interval ends one piece earlier (492.7), and 506-538.4 becomes "A". In the normal case
  Mario is high above pipe 2 there and A does nothing (the recorded x positions are identical with and without it).
  If he reached the top of pipe 2 by a standing jump (after being stopped at its foot) it is a new press on the top:
  he jumps from there over goomba 2 towards pipe 3 instead of walking off into the goomba.
  Check on step 3's own pictures: 0 changed decisions at the edges 142, 466, 560, 762, 916, 1204.
* Camera >= 1292 (rebuilt from all games):
  - 1378-1462 and 1498-1584: the jump over goombas 7/8 and, 120 px later, the jump from the brick row. Both are 4 px
    later than in step 3, so that the second take-off falls at x 1622-1634 instead of 1618-1630: the early third
    (hits the side of the "?" block, then dies at goombas 9/10) is avoided, the window for landing on the high "?"
    block (1622-1626) is kept; a later take-off means no jump, a fall onto the koopa (stomp) and then the next item.
  - 1617-1716 with the dark-phase landmarks of step 5, as a second chance for those games.
  - 1765-1850 as before.
  - Staircases: they look like the pipe section (camera - 1540), so they get the same actions: A at the stuck
    positions on the steps of staircase 1 (= foot of pipe 2), A on its top (= top of pipe 2: jump over the gap),
    no A at the foot and steps of staircase 2 (random one-decision hops climb the 16-px steps), A on its top (= foot
    of pipe 4: after "no A" this is a new press, over the pit). Their landmarks get only 0.3 of the normal vote and
    there are none in the gap of staircase 1, so they do not move the edges of the pipe section.

## What I expect
The same behaviour as step 3 up to x ~1500 (apart from a few px at two uncritical edges), somewhat more games past
the "?" blocks, and the staircase games crossing the pit more often. Expected 1400-1600.
