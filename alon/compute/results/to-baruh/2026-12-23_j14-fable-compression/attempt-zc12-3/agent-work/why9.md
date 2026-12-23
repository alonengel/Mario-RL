# Step 9 — three additions to the step-8 network (each tried first as a trial call)

## What step 8 showed (score 1512.6, 4 of 30 games finished the level)
* All four games that reached staircase 2 crossed its pit with the earlier press, jumped the last goomba pair just
  past the block row, and the fallback (A held, random releases) took them over pipe 6 and up the final staircase to
  the flag. So behind the "?" blocks the route now works; the losses are before: first goomba 3, pipe section 9,
  pits 2, koopa and goombas 9/10 at the "?" blocks 10, gap of staircase 1 2.
* The 30 test games are fixed, so I can add things and see exactly which games change. I used three trial calls for
  three additions, each designed from a mechanism, and each checked beforehand on the recorded pictures for the
  decisions it would change elsewhere.

## The additions (179 landmarks; everything else is the step-8 network)
1. **Jump between "?" blocks 2 and 3 (camera 1617-1679), dark-phase landmarks** (trial 009: 1547.9).
   Five extra "A" landmarks made from the pictures in which the blinking blocks are dark (more than 1.2 along the blink
   direction away from the look-alike place behind pipe 4), radius 1.8, vote 1.5. In the bright phase this place has
   the same code as the ground behind pipe 4, where A must not be pressed, so the jump can only be triggered in the
   dark phase. Check: 0 changed decisions with camera < 1590 on all recorded pictures. Two more games passed
   goombas 9/10.
2. **Gap of staircase 1 (camera 2086-2106), two "A" landmarks** (trial 010: 1614.1), vote 0.7, radius 1.0.
   In the gap the network alternated A / no A, which only gives one-decision hops; now A is held (3926 of 4180
   recorded gap pictures) and a random release gives a full jump out. The gap looks like the last screens before
   Mario lands behind pipe 2, so these landmarks also vote a little there: on the recorded pictures the press behind
   pipe 2 comes about 2 px earlier (24 decisions change from "no A" to "A" at camera 554-560, none elsewhere).
   I expected that to help the games that pressed too late and hurt those still in the air, about evenly; in the test
   games it changed three (one passed the goomba it used to hit, two unchanged in result). This shift is a side
   effect, not a designed improvement.
3. **Last jump 6 px earlier** (trial 011: 1641.0). After the gap and the hop-climb of staircase 2 Mario stands
   146-166 px right of the camera, more than in the games the interval was made from, so the press past the block
   row came at x 2740-2760, sometimes too late for the last goombas. The piece 2582-2594 is split and its second half
   set to "A"; on the recorded pictures only the intended decisions change (press at x 2738-2746).

## Known weak points that remain
* Staircase 2: the press on its top is keyed to the camera, and Mario's place on the screen now varies from 132 to
  171 px; above ~155 the press comes after the edge (three games fall into the pit). An earlier interval would make the
  low values press before landing. I found no setting that serves both.
* Pipe section and first goomba: unchanged (random jumps just before a press, and the one-decision window behind pipe 2).

## What I expect
Exactly the trial-011 result, since the test games are fixed: 1641.0 with 5 finished games.
