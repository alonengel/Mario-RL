# Step 2: no hopping right after crossing a pit (fixes the Goomba pair + ?-block trap at x~1500)

Built on step 1 (log/steps/01/network.npz, score 1401.0).

## What I saw (step 1, call 001)
- 9 of 30 games now die at x 1502-1511. Using a ground-level Goomba locator (dark feet on picture row 72,
  work/goomba_pos.py) and Mario's height: two Goombas walk left and reach Mario right under a lone ?-block
  (x~1504, 4 tiles up). In 7 of the 9 deaths Mario hops early, at x~1435-1465, right after landing from pit 2,
  while the Goombas are still 80-110 px away (marginal dq +0.1..+2.3). The arc of that hop meets the ?-block's
  side or underside, Mario stalls/drops and the Goombas walk into him.
- The games that got through (eps 1, 5, 10) walked on the ground from the pit-2 landing to x~1477, then jumped
  when the Goombas were ~35-45 px ahead (the network's own response there is strong, mean dq +3.1 at 30-50 px).
- After pit 1 the same reflex (re-hop right after landing) exists, but there is nothing to jump at for ~100 px.

## The signal
The same gap detectors as in step 1 (conv channels 40 and 43, bottom feature row) light up in feature columns 0
and 1 when the pit is BEHIND Mario: from the pit's far edge to ~55 px after it (x 1424-1475 for pit 2,
1136-1195 for pit 1). Over the pit they are exactly 0 (the pit is then in columns 2-4), so this cannot cut short a
jump that is still crossing the pit. Away from pits it is ~0 (one recorded state at 0.08). At the pit-3 staircase
it stays 0.

## The edit
Dead hidden unit 76 (never active, pre-activation -0.18 +- 0.05, tiny weights) becomes
W = ReLU(S0 + S1 - 0.5) with S_k = ch40(r6,c_k) + ch43(r6,c_k):
- `7.weight[76]`: +1 on ch40/ch43 at (r6,c0) and (r6,c1)  (4 weights); `7.bias[76]` += 0.18 - 0.5
- `9.weight[0,76]` += 1.5, `9.weight[1,76]` -= 1.5  (adds -3*W to Q1-Q0)
W is ~0.8-1.1 for x 1428-1467, ~0.2 at 1468-1475 and 0 from ~1476 on.

Exact forward() on the 7105 recorded states of call 001: dq changes only at x 949 (one state) and 1134-1483;
107 jump->no-jump flips, none the other way; the first change in each game is the re-hop right after pit 1.

## What I expect
- After pit 2 Mario walks to ~x 1476 and then jumps at the Goombas like eps 1/5/10 did: a good part of the
  9 deaths at ~1500 should go away (the spot stays timing-sensitive because of the ?-block, so not all of them).
- After pit 1 Mario walks instead of hopping; nothing there needs a jump, so neutral.
- Games that die before x 1130 are unchanged. Expected score ~1450-1550.
