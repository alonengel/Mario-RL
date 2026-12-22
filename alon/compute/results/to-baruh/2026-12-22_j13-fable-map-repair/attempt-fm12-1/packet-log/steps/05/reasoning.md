# Step 5 - release A just before landing in front of an enemy (units 37 and 178)

Starts from step 4 (score 1756.1, 6 flags). Step 4 did what was predicted: in games 1, 6, 12 and 19 the hop towards
pipe 2 now tops out on the pipe (right instead of left+A at row 8) and Mario jumps on from there; games 6 and 12 went
on to the flag, deaths at x 675-702 dropped from 6 to 3.

## The fatal decision
A jump starts only when A goes from released to pressed while Mario stands on something. The network often presses A
during the last decision of a fall; A is then still held when he lands, and the jump it asks for on the ground never
starts. Two places where this kills in a repeatable way:
* x 1774 (Koopa zone): every game that jumps at x 1727 comes down at row 9 at x 1774 and picks "A" there (margin +3.2
  to +6.8 over the best action without A), lands at x 1784, asks for left+A+B (margin +6), nothing happens, and dies
  at x 1793-1796 (games 0 and 9). Games 1 and 4 are in the identical state but a random action replaces the "A" at
  x 1774; their A at x 1783 is then a real jump and they get through.
* x 271-280 (first Goomba): games 20 and 29 press right+A(+B) while falling at row 9 (margin +2.5 / +0.2), cannot jump on
  landing and walk into the Goomba. Games that pick "down" in that fall (11, 23) jump normally at x 278-282.

## The units
I looked for hidden units that are on in these falling states and almost nowhere else.
* Unit 37: 16.8-17.4 at x 1774 and 9.2 before the first Goomba. Over the whole trace it is on (>3) in 27 % of the
  "one cell above the ground and falling" states, 11 % of just-landed states, 5 % of other falling states and 2 % of
  ground / rising states. Its job in the network is a value drop (all its output weights are negative).
* Unit 178: 10-12 at x 1774, 14-16 before the first Goomba, 17 in the landing states there; on in about 1 % of all
  other states. It currently makes A the least-bad action (A -0.23, others -0.3 to -0.64).

## The edit
`8.weight[a, 37]` -0.2 and `8.weight[a, 178]` -0.1 for the five actions that hold A (2, 4, 5, 7, 9). Ten numbers.

## What I expect
* Offline on the 10068 recorded decisions of step 4, 62 change, all from an A-action to a non-A action: 36 in falling
  states, 11 at the apex, 9 on the ground, 5 rising, 1 just landed.
* The targets: game 9 at x 1774 (margin +3.2 -> -1.3, "up"), game 20 at x 280 (+2.5 -> -0.9) and game 29 at x 271
  (+0.2 -> -3.0) release A; the landing decisions right after still choose A with margins +3.3 to +12.8, so the jump
  should now start. Game 0 at x 1774 (margin +6.8 -> +2.1) is not flipped; I did not push harder because unit 37 is also
  on in a few ground states where a real jump starts (e.g. against pipe 4, margin 4.6 at activation 12.7).
* Risk: the 9 ground decisions that lose a weak jump start (margins 0.04-1.7, e.g. x 889 at pipe 4, x 1090 before
  pit 1) and 5 rising decisions at row 3 that release A near the top of a high jump.
