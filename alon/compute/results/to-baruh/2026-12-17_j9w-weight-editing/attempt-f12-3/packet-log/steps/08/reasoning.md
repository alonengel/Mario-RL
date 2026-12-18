# Step 8 — keep the first jump of slow starters (the unit I dropped in step 7, now for a checked reason)

## Why I look at this again
In step 6 a unit meant for the flight over pipe 2 turned out to be useless there, but episodes 8 and 27 passed the
first goomba for the first time. In step 7 I dropped it because I had not understood that effect.
Since then I measured Mario's height in the opening of every game (top non-sky row in picture columns 35-43).

## What the heights show about the first goomba
- The network presses A for the goomba jump at x 244-250, whatever Mario is doing. The jump only starts if he is
  on the ground at that moment.
- In a normal opening he jumps once before (take-off x ~125, held 3-4 decisions) and lands at x 240-244 —
  just in time. Seven of the 30 games have no slack at all here.
- Three of the seven games that die at the first goomba are "slow starters" (0, 8, 27): the random start leaves
  them slow, the first jump starts at x 108-122 and the network itself cuts it after one or two decisions
  (noop / L+B, preference under 1). They come down early, run, and jump a second time at x ~182 — and are in
  the air at x 244. A is pressed in the air, held on landing, and no jump is possible at the goomba.
- In exactly these cut-short states unit 329 is slightly active (4-9; it is the pipe-2 flight unit, and almost
  silent in normal openings). A unit relu(pre329 - 2) with +0.3 on R+A, R+A+B and A is enough to keep the first
  jump held (it adds 0.6-2), after which the opening runs like a normal one.
- The other four first-goomba deaths (7, 11, 16, 29) are caused by a random action or by a first jump held one
  decision too long; this unit does not touch them.

## The edit
Step 7 plus one spare hidden unit: `7.weight row = row329`, `7.bias = bias329 - 2`,
`9.weight` column +0.3 for R+A, R+A+B, A. (Same unit as in step 6; everything else is step 7.)
I also tried offline to deepen the take-off band from 3.5 to 5 because episode 8 took off early (preference +4.1):
it would have cut two good jumps (episodes 3 and 6, second decision at sigma 14), so I left the band alone.

## What the trial of exactly this network showed (call 009, a `score` call: 970.3; step 7: 969.9)
- First goomba: 4 deaths instead of 7. Episodes 0, 8 and 27 pass it (0 and 8 then die between pipes 2 and 3,
  27 reaches x 1412). None of the other games whose opening the unit touches (4, 10, 12) fails there.
  This is the second run in which 8 and 27 pass with this unit (step 6 was the first).
- Flight over pipe 2: A is now held to the top of the jump; flights are 10-20 pixels longer. No clear effect.
- The total score did not move, because four games that passed the first pit in step 7 fell into it this time
  (2, 10, 23, 26; 8 pit deaths instead of 4). I looked for a cause and found none: unit 329 is silent after
  x 670, and these games reach the pit on different paths than before. With 14 games arriving at a pit that
  kills about a third to a half of them, a swing of four is within what chance does.

## Why I log it although the score is the same
The final result is measured on other games. Three more games passing the first obstacle, for a reason I can
point to in the pictures, should carry over; four extra deaths 800 pixels later, with no mechanism, should not.
If I am wrong about the second half of that sentence, this step is worth nothing, and step 7 is the fallback.

## What I expect from logging it
The same 970.3 (fixed test games, deterministic game).
