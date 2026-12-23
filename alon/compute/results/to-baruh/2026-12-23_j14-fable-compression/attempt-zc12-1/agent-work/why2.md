# Step 2 — same place table, corrected with what step 1 showed

Step 1 scored 840 (probe 413). What happened in its 30 games (from the trace, Mario's height tracked in the pictures):
- First Goomba: 29/30 passed (press at x 250-269, full jump onto the brick row). The one death was a random A press.
- 21 games died at x 679-699: the full jump over pipe 2 came down 10-15 px in front of the corridor Goomba and ran
  into it. The 7 games that pressed at x >= 536 (536, 536, 537, 545, 553, and 2 of 5 at 533-535) came down ON it
  (heights ...29, 9, then 17, 14 = the stomp bounce) and went on; all presses at x <= 532 died.
- After that the table worked as designed: wall jump at pipe 3, flight over pipe 4, pit 1, pit 2.
  2 of 7 died in pit 1 because a random A press 30-50 px before the take-off made a short hop into the pit.
  5 of 5 that crossed pit 2 died at x 1507-1526: the full jump lands 11 px in front of the first of two Goombas
  (measured in the last pictures: Goombas at 1538 and 1562 when Mario is at 1513).
- One game stood 440 decisions at the foot of pipe 3: its standing position (s=597) was 1.5 px from the edge of the
  jump zone (596), the action flipped between A and no A and every jump was cut before reaching the pipe top.
- Camera lag (x - s) is not 112 after walls: 109-118 at pipe 1, 115-128 at pipe 3, 125-131 at the pits.

Changes to the table (network construction unchanged: 117 place cells from s=0 to s=1390, templates now averaged
over both recorded calls, same radius rule, same two stripe units for unknown level):
| zone (camera s) | step 1 | step 2 | why |
|---|---|---|---|
| J2 foot of pipe 1 | 302-328 | 296-332 | standing positions measured at s 312-325; keep them well inside |
| J3 pipe 2 | 408-512 | 425-521 | press one decision later: x 540-553 instead of 521-537, where 6 of 6 presses >= 536 stomped the Goomba; x <= 553 still clears pipe 2 (one game pressed at 553 and cleared) |
| J4 foot of pipe 3 | 596-626 | 588-626 | standing positions measured at s 594-610; no more flipping at the edge |
| J7 pit 2 | 1229-1290 (full jump) | 1225-1239 (one decision of A) | a short hop lands at x~1430-1445, three decisions before the Goombas, instead of right in front of them |
| J8 new | - | 1354-1450 | press at x~1478-1496: either Mario bumps his head under the low brick at x 1504-1520 and comes down on the first Goomba (the same thing saved a game at the first Goomba), or (press after 1491) he rises freely and flies over both |

Checked with forward() on the recorded stacks: the code is reproduced (1e-6) and the network gives the table's
action on all 5633 recorded decisions except 117; 110 of those lie within 8 px of a zone edge, 6 are one probe game
standing at pipe 3 with the live Goomba walking next to Mario (the Goomba shifts the code there), 1 is at s=130.

Expected: most of the 21 deaths at 680 should become stomps, so the median should move from 682 to somewhere
between pipe 3 and the pits (900-1400). Pit 1 and pit 2 each cost roughly 10% through random A presses, which I
cannot prevent without seeing Mario. Whether J8 works is a guess (timing estimated from 5 games); if it does, games
enter unknown level beyond x=1550, where the default rule (hold A, release on a stripe) takes over and records
new places for the next step. Mean maybe 1100-1300.
