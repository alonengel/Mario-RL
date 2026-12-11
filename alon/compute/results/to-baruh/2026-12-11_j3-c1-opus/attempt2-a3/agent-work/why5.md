# Step 5: revert step 4 (back to the step-3 network)

This network is exactly log/steps/03/network.npz (units 59 "pit far -> don't jump yet", 76 "pit just behind ->
don't hop", 418 "standing at pipe 2 -> one release to break the A-held lock"; everything else as in base.npz).

## Why
Step 4 doubled the output weight of hidden unit 375 ("obstacle close ahead -> jump"). It changed only 3 of the 30
test games, all for the worse (1325.0 vs 1390.6). Two were later-timing reshuffles, but one shows a real mechanism:
in ep 25, Mario was in the last decision of a descent with a Goomba 30 px ahead; unit 375 is weakly active there,
and the amplified push flipped the network's correct release (dq -1.1) into a press (+1.8). Mario therefore landed
with A still held, and the following strong jump outputs (+29.3, +1.2, +3.3, +2.6) could not start a jump: he walked
into the Goomba. In step 3 the same moment was a release followed by a successful jump.

This is the general lesson of my analysis: the network cannot tell rising from falling (no conv feature or hidden
unit separates them; best selectivity < 0.8 std), so any extra "jump" push that is even slightly active in the air
risks holding A through a landing. All edits I keep are "don't jump / release" pushes that are silent while rising
(checked: no flips during fast rises), which cannot cause that lock.

I also checked a second lock-breaker for pipe 2 on conv channel 10 (r5,c3), which would cover the alignment that
step 3 misses (ep 19, stuck 78 decisions then always dies at x 675), but it exceeds its threshold in 2-6% of
in-air states near pipes, so it could cut real pipe jumps; not used.

## What I expect
Exactly the step-3 behaviour on the test games: score 1390.63 (the games are deterministic for a given network).
