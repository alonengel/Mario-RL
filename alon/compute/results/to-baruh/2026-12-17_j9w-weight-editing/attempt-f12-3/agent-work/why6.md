# Step 6 — hold the jump button through the flight over pipe 2

## What step 5 showed (call 005, score 945.0; step 4: 896.4; baseline 758.8)
- The brakes over pipe 2 are gone, as intended (0 left-decisions at x 596-630; three remain at x 634-636).
- But the result was not what I predicted. I expected about 4 of the 7 "two brakes" games to be saved.
  Three were (0, 12, 22 — they now reach x 1133, 1521, 1518), four still die (5, 13, 15, 23), and two that
  passed before now die (19, 21). Deaths between pipes 2 and 3: 11 -> 10. The score rose because the games that
  pass go far, not because many more pass.
- My explanation in step 5 was incomplete. Speed was not the whole story: the flights that die land *beside*
  the goomba that walks between the pipes, the ones that live land *on* it or come down before it.
  I looked at the pictures: episode 12 comes down on the goomba (the "100" score mark appears) and goes on;
  episode 5 comes down a few pixels to its left and dies.

## What decides it: how long A is held in that flight
Jump start at x 561-570 in all fast flights. A jump at running speed goes about 107, 118, 128, 138, 147 pixels
for a hold of 4, 5, 6, 7, 8 decisions (from the game's jump physics: rise slows by 0.156/frame while A is held,
0.5625/frame after it is let go). The goomba is at about x 685-695 when Mario comes down.
| hold (decisions) | lands at about | games in step 5 |
|---|---|---|
| 4 | 677, i.e. before the goomba, then a fresh jump at 663-673 over it | 3, 4, 10, 18, 26: all pass |
| 5 | 681: at its left side | 5, 15: both die |
| 6 | 691: on it or at its side | 0, 12, 22 pass; 13, 19, 23 die |
| 7-8 | 701-710: on it or beyond it | none yet |
The middle holds are the deadly ones. During the flight the choice between "A held" and "A released" is nearly a
tie at every decision (A actions minus no-A actions: +1.5, 0.0, -0.6, -0.4 at x 611, 623, 635, 647), so which
hold a game gets is an accident.

## The edit (on top of step 5)
One more spare hidden unit (306): `7.weight row = row329`, `7.bias = bias329 - 2`, so it computes
relu(pre329 - 2). Unit 329 is the pipe-2 flight unit (about 12-16 at x 600-625, 8 at 635, 4-6 at 647,
0 after x 670). Its `9.weight` column is +0.3 for R+A, R+A+B and A (the actions that hold A without going left).
That is +3 at x 623, +1.8 at 635, +0.6 to +1.2 at 647, and nothing from x 670 on, so A is released again well
before he comes down (a full jump from x 563 lands near x 710).

## Offline check on the recorded step-5 states
- 53 of 3,182 choices change. 46 are in the flight (x 594-656): noop / up / R+B / L+A -> A, R+A or R+A+B.
- 6 are early in the level (x 117-149, episodes 4, 8, 10, 27: L+B or noop -> A or R+A), where unit 329 is
  slightly active (up to 8.6). I could not exclude them: no threshold separates them from the flight (needs
  down to 4), and a veto built from a second unit fired in a new place (x 313-400) when I tried it offline.
  Episodes 8 and 27 die at the first goomba anyway; episodes 4 and 10 pass it now, so this is a real risk.

## What I expect
- Every fast flight holds A for 7-8 decisions and lands at x 700-710, on the goomba or beyond it.
  Deaths between pipes 2 and 3 should fall from 10 to about 5 (the three slow passes 2, 20, 25 are not helped).
- The five "hold 4" games that pass now get a longer flight too. If my table is right they still pass.
  If they start dying, the table is wrong and this step should be undone.
- Score: +40 to +100 if it works; a loss of one of episodes 4 / 10 at the start would cost about 40.
