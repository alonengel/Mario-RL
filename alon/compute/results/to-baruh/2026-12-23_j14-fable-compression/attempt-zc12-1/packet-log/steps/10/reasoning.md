# Step 10 — one release cell before the last pipe; two other ideas tested as trials and rejected

Step 9 scored 2058 (9 games at the flag). Reading its trace, three things looked repairable; I built each change on
top of step 9 with the same recorded data (so that nothing else moves) and scored variants as trial calls.

1. Kept — last pipe (x=2864). In step 9 one game came down on the last Goomba pair, bounced, and reached the foot of
   the last pipe with A still held from the jump; it stood there with A held (nothing happens until A is released)
   until the surviving Goomba walked into it from behind (pictures of its last decisions). Change: one "no A" cell at
   s 2672-2684 (x~2806-2842 for the camera lags of 134-158 seen there), vote 3x, between the Goomba jump J15 and
   the pipe/stairs zone J16. A Mario on the ground releases A there and presses again 1-2 decisions later, at the
   pipe; a Mario flying over the pipe passes the cell near the top of his jump, where a release no longer matters.
   Replay against step 9: 145 of 99346 recorded decisions change, all at s >= 2650. In trial 013 (this cell plus
   change 2) that game reached the flag and all 8 games that got to the last section finished.
2. Rejected — "no A" cells for the dark/medium blink phases just before the Goomba pair (x 1705-1752), meant to stop
   too-early presses there. Trial 013: 1994, 8 at the flag. The cells also silenced the phase-8 presses, which are
   held for four decisions and carry Mario over the ?-block; two former finishers died at the Goomba pair.
3. Rejected — starting the pipe-4 zone 48 px later, so that a Mario who bounces off a Goomba after dropping from
   pipe 3 does not press A in the air (2 games per call end standing at pipe 4 with A held until the other Goomba
   arrives). Trial 014: 1742, 4 at the flag. Pressing late keeps every Mario on the ground between the two Goombas
   for longer and replaces the flight over pipe 4 by a climb, which shifts the camera lag for everything after it.

So step 10 is step 9 plus change 1 only: 242 units of layer 2 in use, everything before s=2650 identical to step 9.
Expected: the 21 games that do not reach x~2780 play exactly as in step 9; one more game should finish (2058 -> ~2068).

What remains unsolved, in order of cost: the Goomba pair at x~1790 when the ?-blocks are in their light phase during
all 3-4 decisions available (about a quarter of the games that get there; the code then equals two "no A" places);
random actions before x=1500 (early or cut jump at pipe 2, random hop before a pit: ~7 games); the pit behind the
second stairs when the camera lag is below ~128 or above ~150 (2 games).
