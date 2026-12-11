# Step 4: trust the network's own "obstacle close ahead -> jump" unit more (hidden unit 375 x2)

Built on step 3 (log/steps/03/network.npz, score 1390.6; units 59, 76, 418 unchanged).

## What I saw
- Most remaining deaths are enemies (in step 3: ~25 of 30). The conv features have no clean Goomba or Koopa
  channel for most of the level, so I cannot build a new detector like the pit/pipe ones.
- But the network already has hidden units that respond to "obstacle close ahead". Profiling them over calls 001-003
  (by Goomba distance from my pixel locator, pit and pipe distances from the level layout, and Mario's height):
    unit 375 (output weight difference d = +2.11):  Goomba 20-50 px ahead on the ground 0.34 | pipe 35-55 px ahead
    1.10 | far Goomba 0.00 | any pit zone 0.00 | pipe 56-100 px 0.02 | flat ground 0.01 | in the air 0.09.
  It is a clean "jump now" unit: active only at the right moment, silent when the obstacle is still far (where
  early takeoffs cause pipe/pit failures), silent over pits (no conflict with step 1/2 units) and nearly silent in
  the air (so it barely adds A-presses during descents, which cause the "A still held" lock).
- On the ground with a Goomba 25-50 px ahead the network's dq has median only +0.86 and is negative 20% of the time,
  i.e. it often walks into the Goomba; at pipe 1 it often walks into the pipe and waits with dq slightly negative.
- I rejected amplifying unit 376 (similar, but 0.18 at 56-100 px before a pipe: it would trigger the too-early
  pipe-2 takeoffs, 38 flips at x 524-533) and unit 374 (it also fires 25-50 px before pits and would undo step 1).

## The edit
`9.weight[1,375]` += 1.057 and `9.weight[0,375]` -= 1.057: d of unit 375 goes from +2.11 to +4.23 (x2); the sum
Q0+Q1 is unchanged. No other weight changes.

Checks with the exact forward() on recorded states: calls 002/003 have 25/18 decisions that flip no-jump -> jump,
none the other way. They are takeoffs 41-51 px before pipes 1 and 4 (the window where pipe jumps succeed), the
"standing at pipe 1 doing nothing" states, and Goombas 30-40 px ahead between pipes 2-3 and after pit 2.
Unit 375 is exactly 0 at the pipe-2 lock, so the step-3 release mechanism is unaffected (156 releases before
and after). A x3 factor adds only a few more flips of the same kinds, so x2 is the conservative choice.

## What I expect
- Fewer "walked into the Goomba" deaths and fewer stalls at pipe 1; pipes 1/4 jumped from the right distance more often.
- Small number of changed decisions, so the rest of the behaviour stays as in step 3 (with the usual reshuffling of
  later encounters). Expected: similar or somewhat better than step 3 (~1390-1450).
