# Step 7 — the pit-edge jump again, with a cleaner detector (step 6 withdrawn)

Network = step 5 plus one new unit (hidden unit 7, unused until now). The step-6 edit is NOT included.

## Why step 6 is withdrawn (call 008: 1974.6, 7 flags; step 5 had 2257.1, 13 flags)
Step 6 did what it was meant to do - no game ran over the edge of a pit any more - but it also changed 0.9 % of all
decisions, a third of them far away from any pit: unit 462, to which I had given a vote for jumping, is also active
(3.7-6.5) on the flat ground at x 140-160 and between the pipes, and made Mario jump there
(17 changed decisions before x = 400, 13 between x = 400 and 900 on the step-5 states). The games then met the first
Goomba and the pipe-2 Goomba in a different rhythm; one died at x 296, four at x 678-694.
I cannot tell from one run of 30 games whether those deaths were caused by the extra jumps or are scatter, but
the extra jumps are a real, unintended side effect, so that edit goes.
(A trial, call 009, that additionally narrowed the "pit further ahead" unit to map columns 14-15 lost three games at
the second staircase that step 6 had won; it is discarded too. The step-5 version of that unit stays.)

## The same goal with a feature that never fires without a pit
Goal (unchanged): at the last tile before a pit the greedy action must be a jump to the right. In call 007, 3 of 30
games chose "R+B" there and fell in; the wish to jump was between -3.8 and 0 in those decisions.

Conv-3 feature channel 62 at cell (6,4) (bottom cell row, map columns 6-10), on 29 000 recorded states of calls 005-008:

| situation | P(active > 0.3) |
|---|---|
| no pit on the screen: standing, touching down, in the air (16 400 states) | 0.000 (0.005 at touch-down) |
| on the ground, pit in the next column | 0.90 |
| on the ground, pit two columns ahead | 0.27 |
| on the ground, pit three or more columns ahead | 0.00 |
| standing on the top of the second staircase, last 8 px before its pit | 0.72 |
| in the air above a pit | 0.10-0.17 |
| a pit behind Mario | 0.10 |

## The edit
unit 7 = ReLU(ch62@(6,4) - 0.2), output weight +25 on R+A (2) and R+A+B (4).
Activation at a pit edge is about 0.2-0.5, i.e. +5..+12.

Recomputed on the step-5 states with the whole network:
- pit in the next column, on the ground: A greedy 90 % -> 100 %; the three decisions that failed in call 007
  (unit value 0.42, 0.22, 0.38) all become R+A+B.
- pit two columns ahead: 11 % -> 30 % (a take-off 1-2 tiles early, which a full running jump clears);
  three columns ahead: 0 % -> 0 %.
- no decision changes before x = 900 (step 6: 30); 0.6 % of all decisions change, all of them with a pit under,
  next to or just behind Mario.

## What I expect
The step-5 behaviour everywhere except at pit edges, where the three "ran over the edge" deaths per 30 games should
disappear. A score at the step-5 level or above (the 30 games re-shuffle after the first changed decision, so the
difference to step 5 can go either way by chance).
