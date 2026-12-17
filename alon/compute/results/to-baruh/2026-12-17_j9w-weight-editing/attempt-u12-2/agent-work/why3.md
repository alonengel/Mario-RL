# Step 3: two place-specific jump units for pit 1, pit 2 and the goomba pair after pit 2

Built on step 2 (log/steps/02/network.npz). Two hidden units that were never active in calls 000-002 (401 and 246; max
pre-activation below 0 in every recorded state) become new detectors. Nothing else changes.

## What I saw (calls 000-002; 32 distinct pit approaches, 5 approaches to the goomba pair after pit 2)

Pits (pit 1 at about x 1104-1136; pit 2 at about x 1376-1424). Pit 1 was crossed 15 of 19 times, pit 2 only 6 of 13.
- Unit 37 is the network's own "pit close" unit: pre-activation 13-23 within about 40 px of the pit-2 edge. But its
  W9 column works against jumping (R+A+B -0.50, every other action +0.14 to +0.26).
- At the decisive ground decisions it is the largest term against R+A+B. So with A released, Mario chooses L / noop /
  R+B on his last ground decision and walks off the edge (4 deaths: calls 002 game 8, 001/002 game 18, 001 games 10
  and 22).
- Over pit 2 the network holds A for only 2-3 decisions and then steers left (L, L+A) or releases (noop) while rising.
  - That costs 3-5 px per decision of speed, so Mario comes down short or just barely over (call 000 game 17).
- The Q pattern is useful:
  - On the ground near an edge, R+A+B is 0-4 below the best action, and R+A is 4-24 below.
  - While rising it is the reverse: R+A is 0-2 below, and R+A+B 6-21 below.
  - A unit that pushes both therefore means "jump if standing, keep A and steer right if rising".
    No height detector is needed.

Goomba pair after pit 2 (about x 1500-1520):
- 3 of 5 recorded approaches die there (calls 001/002 games 2, 20; call 001 game 26).
- Mario arrives with A released and plays noop / R+B while every A action is 0.5-13 behind, so he runs into the pair.
- The two survivors jumped at gaps of 7-20 px.

## The change
- Unit 401 (pits): h = relu(z37 - 4*(f781 + f2692 + f2693) - 13), output +1.0 to Q[R+A] and +2.0 to Q[R+A+B].
  - z37 is the pre-activation of unit 37 (copied row).
  - f781, f2692 and f2693 are intact-ground features: exactly 0 in all 21 recorded "standing at a pit edge" states,
    about 1 on intact ground. They switch the unit off at the level start, where z37 reaches 16.
  - Threshold 13: outside the pit zones the gate never exceeds 12.7, except one state at x 451 (13.4, no flip).
    At the pit-1 ground decisions it is 13.9; at pit-2 ground decisions 15.6-18.6; in the air over pit 2 18-23.
  - Weight 2.0 on R+A+B: the measured R+A+B deficit per unit of activation at the four "should jump" ground
    decisions is 0.20-1.66. It stays below 4.7, the value that would break a correct ground release at pit 1.
  - Weight 1.0 on R+A: it overrides in-air releases and left steering near pit 2 (they need 0.07-0.54 per unit).
    It stays below 1.23, the value that would turn a ground decision into R+A.
- Unit 246 (goomba pair): h = relu(f114 + f2517 + f2752 + f2778 - 12.5), output +6.0 to Q[R+A+B].
  - The four conv features (ch2 r2 c2, ch51 r2 c4, ch56 r1 c1, ch56 r4 c6) see the brick/block layout above Mario at
    x 1487-1523.
  - Their sum is 11.8-19.4 in all 5 recorded approaches, at most 10.2 before x 1483 and at most 11.3 anywhere else up
    to x 1771. The only other recorded high value, 15.8, is at x 1782, where the next goomba pair is.
  - Threshold 12.5 sits above every value outside the zone.
  - Weight 6: on the first in-zone decision the unit gives about 1.5-2.7, against an R+A+B deficit of 7.9-13.2.

## Offline check (Q recomputed on all recorded states, against step 2)
- Call 000: 9 greedy decisions change; call 001: 28; call 002: 29.
- All changes are at x 1088-1101 (pit 1), 1356-1402 (pit 2), 1490-1522 (the pair) and one at x 1782 (the next pair).
- No decision changes before x 1088, so the step-1 and step-2 behaviour (pipes, goomba 1) is untouched.
- Changes, by place:
  - Pit 1: L / noop -> R+A+B or R+A.
  - Pit 2: L / L+A / noop -> R+A (hold A, steer right), and noop -> R+A+B on the ground.
  - The pair: noop / R+B / L+A -> R+A+B.

## What I expect
- Pit deaths caused by walking off with A released or by short, left-steered jumps should mostly go.
- Most games that reach x 1500 should jump the goomba pair.
- Since only about 8-12 of 30 games get that far at present, the expected gain is modest: about +15 to +40 on the mean.
- The gain grows if later steps get more games past pipe 3.
- Not addressed:
  - Landing near a pit with A already held (pressed in the air), which cannot start a jump.
  - Random actions that cut a jump.
  - Pipe 3, which is still the main loss (13 of 30 games end there).
- Risk: if a hop comes down just before the pit-2 edge after a release, the pit unit makes Mario press A in the air,
  so he lands with A held. Both recorded cases of this died anyway.
