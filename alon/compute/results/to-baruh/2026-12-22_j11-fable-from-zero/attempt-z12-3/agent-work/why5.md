# Step 5 — pass the 3-high pipe by waiting on it, never fly over the pipes

## What the step-4 trace showed (score 2861, 25 flags)
Every game that stood on the 4th pipe entered it and reached the exit. The 5 lost games:
* 3 before the 4th pipe, all because of the Goomba that walks between the 3-high pipe and the next one.
  Mario flew over the 3-high pipe with one long jump (A held 7 decisions) and landed just past the Goomba,
  which then followed him to the next pipe. A random action that cut the hold (2 games) put him down right
  behind the Goomba; a random A at the landing (1 game) left him standing at the next pipe with A "stuck"
  until the Goomba arrived. The long hold is the weak point: 6 decisions, each with a 3 % chance to be cut.
* 1 game: a random jump 4 cells before the 4th pipe was stretched by the "keep A" rule into a flight over the
  pipe, so the pipe was missed and the game continued (and died) on the normal route.
* 1 game: a random action on the exit pipe made the jump onto the block row start from a standstill; it fell
  short by a few pixels.

## Change
1. **No flight over the 3-high pipe or the 4th pipe.**
   * INH3 (on the ground, left column of a 3-high pipe 2-3 cells ahead): Q[4] -300, so no early take-off,
     also not for the Goomba seen behind the pipe. Mario runs into the pipe and jumps from a standstill,
     which lands him on the pipe's left part at walking speed (as measured for the 4th pipe).
   * RINH3 / RINH4 (feet rows 8-9, the pipe's left column 2-4 cells ahead, for the 4-high pipe only if it is
     the 4th): Q[4] -300, so a random jump is not stretched; it ends in front of the pipe.
2. **P2: wait on the 3-high pipe (feet row 7) while a Goomba is in the 6 cells behind it.**
   * in the air above the pipe: no button over the left tile, left (brake) over the right tile;
   * left tile: stand until he has stood there 3 frames, then walk right (no B);
   * right tile: stand while the Goomba is in the first 5 cells behind the pipe (brake first if he has just
     arrived); when the Goomba is in the 6th cell only (at the far end, about to turn or just turned): walk
     off, slowly. He then lands about 1 cell behind the pipe with the Goomba 3-4 cells ahead and coming
     towards him, hops over it on open ground (the case that works best), and reaches the next pipe with
     the Goomba walking away.
   * no enemy visible: nothing changes (run on).
   The ledge rule (LE) no longer makes him jump from this pipe.
   These units cover screen columns 3-11: his column drops when he steps back on the pipe. In a first trial
   they covered 6-11 only and he ran off at column 5 (5 deaths there, trial call 006).
3. Trimming to stay within 512 hidden units (511 used): "keep A" units at columns 3-11 (plus column 2 for rows
   7-9, needed for the jump onto the platform of the bonus room), RP rows 7-9, ROOM rows 7-8, pipe units at
   columns 6-11.

Two earlier versions of the waiting idea failed in trial calls (004: he left the pipe running and landed
3 cells further, next to the Goomba; 006: the column gap). Trial call 007 of exactly this network gave
3068.4 with 28 flags, so this step should give the same.

## Checks
`work/test5.py work/try7.npz ref7 0 1 2 3 4 5 6`: 0 mismatches between the weights and the plain-Python rules
(`work/ref7.py`) on 50000 made-up maps and on all 45826 recorded maps of calls 000-006. Compared with the
step-4 rules on the recorded maps of step 4, the decisions differ only at the 3-high pipe, at the one random
jump before the 4th pipe, and nowhere else.

## What I expect
The same as trial 007: 3068, 28 flags. The two remaining losses are a random jump at the 3rd pipe and a
random action on the exit pipe.
