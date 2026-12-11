# Step 2: tighten the pit timing, and wait before jumping at the bricks + Goombas (x ~1430-1475)

Built on step 1 (log/steps/01/network.npz, score 1319). Three hidden units change; nothing else.

## Findings from step 1's games (call 003)
- Pit 1 deaths fell from 12 to 2 (both from random actions in the middle of the jump).
- Pit 2: 5 deaths. Three are random actions that cut a jump. Two (games 1 and 11) took off at x=1326/1327,
  i.e. 95-96 px before the far edge, and landed at x=1410, 2 px short (landing needs x >= ~1412).
  At those decisions unit 76 (jump/hold) was already on (0.17-0.20) and cancelled unit 59 (wait): at pit 2
  column 5 of channel 40 lights up while column 6 is still 0.2. So unit 76 starts too early at pit 2.
- 10 games die at x ~1500 (the two Goombas under the low brick after pit 2). Comparing all games of calls
  000-003 in x 1428-1530: every game that passes stays on the ground until x ~1476-1483 and then jumps
  (it bumps the brick and lands on the Goombas). Every game that dies is in the air somewhere in
  x 1435-1470 (a weak hop with Q1-Q0 just above 0, or a random jump) and keeps A held (Q1-Q0 +0.4..+2.5),
  so it lands at x ~1490-1500 right in front of the Goombas.
- Conv channel 25, row 3 follows the low brick across the screen: column 2 at x ~1425-1455, column 1 at
  x ~1445-1475, column 0 at x ~1470-1500 (the good take-off point). Outside this stretch c1+c2 is at most
  0.35 (0.47 at x ~2000, mean 0.06 there).

## The edit
- Unit 59 (wait at pits): ReLU(c6 + 0.5*c5 - 0.3) (was 0.3*c5): stays on while column 5 is strong and
  column 6 has not yet died out, covering the 95-96 px case at pit 2.
- Unit 76 (jump/hold at pits): ReLU(c5 + c4 - 3*c6 - 0.3) (was 1.5*c6): starts only after column 6 is gone.
  Expected take-off: pit 1 ~x 1059-1066 (window 1040-1100), pit 2 ~x 1333-1345 (window 1328-1372).
- Unit 285 (dead in all recorded games, max pre-activation -0.06, tiny weights) becomes 'wait under the brick':
  h = ReLU(d2 + d1 - d0 - 0.3) with dN = conv feature (channel 25, row 3, column N); adds -8*h to Q1-Q0
  (9.weight[0,285] = +4, [1,285] = -4). It is ~0.2-0.43 at x 1430-1470 (Q1-Q0 lowered by 1.6-3.4),
  turns off at x ~1472-1475 when column 0 takes over, and is ~0 elsewhere (max 0.013 before x 1400,
  max 0.17 near x 2000). On the ground it stops the early hops; in the air it makes Mario release A so an
  early jump stays short and he is back on the ground before the Goombas arrive.

## What I expect
Offline on the recorded states the first changed decisions are exactly: early pit take-offs (x 1041-1060 at
pit 1, x 1327-1341 at pit 2) and the early hops / in-air holds at x 1442-1449. Expect pit 2 deaths to drop
to the random ones, and several of the ~10 deaths at x ~1500 to pass, moving to x ~1650-2050.
Score expected ~1350-1450. The early Goomba deaths (x 298, 663-703, 794-836) are unchanged.
