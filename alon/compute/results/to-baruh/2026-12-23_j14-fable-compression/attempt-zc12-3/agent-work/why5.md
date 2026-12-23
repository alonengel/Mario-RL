# Step 5 — undo the mistake of step 4 (interval after pipe 4), keep its gains

## What step 4 showed (score 1155.6, worse than step 3's 1420.7; best game x 2760)
* **My error:** I had made camera 846-892 an "A" interval because it looks like the place of the new "?" block jump, and
  argued that Mario is in the air there (dropping off pipe 4) so that A would be held when he lands. In fact he lands
  at camera 842-868 (his place on the screen varies by up to 30 px), and with the small landmark radius the interval
  effectively began at ~855. In 9 games the first A came just after landing: an unplanned jump, then the pit-1 press
  came while he was in the air, and he ran into pit 1 (x 1126-1129).
* The rest of step 4 behaved as designed where it could be seen: the jump between "?" blocks 2 and 3 saved 3 of 7 games;
  one game jumped onto staircase 1, from its top over the gap, climbed staircase 2 by a random release, released A
  while drifting onto the top, pressed again and crossed the pit (x 2760, lost to the last goomba pair); another one
  fell into the pit after 1200 decisions.
* Why the "?" block jump is only partly reliable: its pictures differ from the look-alike place after pipe 4 only
  through the "?" blocks, and only while these are in the dark phase of their blinking (difference 2.2-2.7 along one
  fixed direction: c20 -0.9, c5 +0.8, c7 +0.65, c24 +0.6, ...). In the bright phase the two places have the same code.

## Changes (everything else is identical to step 4: 0 of 5506 decisions differ on step 4's own pictures outside the
## two changed places)
* Camera 846-892 is "no A" again. On the recorded pictures no game gets an A between pipe 4 and the pit-1 interval
  (0 of 51).
* The landmarks of the "?" block jump (1617-1716) are now the mean codes of the dark-phase pictures only (those more
  than 1.2 along the blink direction away from the look-alike place), radius 1.8. They vote A only when the place can
  really be told apart; in the bright phase Mario keeps running. So the jump starts at the first dark-phase decision
  in its window (x 1739-1776); I expect it in roughly half of the games.

## What I expect
The 9 games lost at pit 1 should continue as in step 3 (they reached x 1417-2473 there). With the gains at the "?"
blocks and the staircases: about 1500-1650.
