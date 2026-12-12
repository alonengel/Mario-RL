# Step 4 — pipes 2, 3 and 4: wait just before the pipe, then keep A pressed while rising

Built on step 3 (score 1403.1, one game reached the flag; step 2 1349.9, step 1 1359.0, baseline 1149.2).
Two new hidden units (rows 5 and 6); nothing else changed.

## What the traces showed
- Step 3 worked as predicted at the Goombas behind pit 2: the three "take-off at 1477" games and game 6 now pass;
  deaths there went from 7 to 5 (the new take-off table also confirms that 1490-1494 is the losing zone).
- **Mario gets stuck in front of the tall pipes.** In every call so far about a third of the games that reach pipe 2
  (x 608), pipe 3 (x 736) and pipe 4 (x 912) stand pressed against the pipe for 10-90 decisions: Q1-Q0 is a constant
  small positive number there (+0.3 .. +1.5), so A stays held, and with A held Mario cannot start a new jump. He only
  gets free when one of the random actions happens to release A.
- Being stuck is not harmless:
  - of the games stuck at pipe 2, 3 of 9 die at the Goomba that walks between pipes 2 and 3, against 1 of 19 of the
    games that cleared the pipe at once (the Goomba's position is then random instead of fixed);
  - the same for pipe 3 and the two Goombas behind it (2 of 11 against 0);
  - a game that was stuck ends up standing about 5 picture columns further right on the screen for the rest of the
    level. The network's own triggers depend on screen position, so these games react later: 4 of the 6 games that
    now die at the Koopa (x about 1650) and most deaths in the 1490-1494 zone are such games.
- Why he gets stuck: the network's jump signal in front of a pipe is right (+4 .. +10 when the pipe's left edge is
  63-69 px ahead), but it fades to +0.4 .. +0.8 for the next five decisions while Mario is still rising, so a small
  dip releases A, the jump is too low for a 3- or 4-tile pipe, and he lands at its foot holding A.

## What I found inside the network
Looking for conv features (inputs of Linear 7) that depend on the distance dx to the next pipe and are silent
elsewhere, on all frames of calls 000-003:
- c60[5,6]: on when the left edge of a tall pipe is 70-90 px ahead (0.6-0.8); off otherwise (0.04 % of other frames).
- c60[5,5]: on at dx 42-69 (0.7-1.0); c22[5,5]: dx 35-62; c62[4,4]: dx 28-48. Each is active on less than 0.15 % of
  the frames outside the pipe section, and **all three are exactly 0 on the 1900 frames where Mario stands stuck
  against a pipe**, so a unit built from them cannot freeze him there.
(The low first pipe, 2 tiles, does not excite these features; it is also not where the long stops happen.)

## The edit
- **Unit 5 "WP = pipe just ahead: wait".** `ReLU(10 * c60[5,6])`, output weight -0.3 on Q1: Q1-Q0 gets about
  -2 for dx 70-90. This only cancels weak hops (the network itself is at -1 .. -2.4 there for pipes 2 and 4, but at
  +0.5 for pipe 3); a strong signal, e.g. for a Goomba, still gets through. It makes sure Mario is on the ground with
  A released when the jump signal comes.
- **Unit 6 "TP = rising towards the pipe: hold".** `ReLU(c60[5,5] + c22[5,5] + c62[4,4] - 0.3)`, output weight +8
  on Q1: Q1-Q0 = +8 .. +20 for dx 35-62 and still about +3 at dx 28-34, i.e. for five decisions after the
  network's own take-off at dx 63-69. With a full hold Mario reaches the top of a 4-tile pipe.

Offline on the frames of calls 002 and 003: TP is never active on a static frame; WP on 2 static frames (value 1.4,
i.e. -0.4). Outside the pipes both are active on about 0.1 % of the frames (near the stair-cases at x > 2100, where
a tall block column looks like a pipe edge).

## What I expect
- Far fewer and shorter stops at pipes 2-4 (now 5-9 games per pipe; I expect 1-3).
- Fewer deaths at x 660-840 (now 5), and fewer "late" games at the Koopa and at the block behind pit 2.
- Risk: the Goombas walk exactly where WP asks Mario to stay on the ground; a few games may now be caught there.
- Because almost every game changes its course after x 550, the result on 30 games will be noisy. My estimate is
  +50 to +150 (score about 1450-1550).
