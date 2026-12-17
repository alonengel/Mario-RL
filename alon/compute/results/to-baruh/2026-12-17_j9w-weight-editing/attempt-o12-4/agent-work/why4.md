# Step 4: one more +1 for the four right actions (vs NOOP and plain A)

Built on step 3 (score 1035.2). Only `9.bias`: +1.0 on R (1), R+A (2), R+B (3), R+A+B (4).
Relative to the original network the right actions are now +2 (R, R+A, R+B) / +1 (R+A+B), NOOP and A are unchanged,
left/up/down are -3.

## Reasoning
- Each move toward "always push right" has helped so far: +1 on right actions (trial 002: 786 -> 842),
  step 2 (911), step 3 removing left/up/down (1035). The remaining non-right choices are NOOP (stop / release all
  buttons) and A (jump or hold the jump with no direction).
- In step 3 (call 004) NOOP is greedy in ~9% of decisions with max Q >= 20: 134 of 216 are in the air (70 of them while
  Mario is still rising, which also cuts the jump), 82 on the ground. Of the 73 ground NOOPs, only 9 are followed by a
  death within 8 decisions and those are at spots where Mario dies anyway (the goomba pair at x ~1500-1520, pit 2);
  most of the others are idling near the start. Stopping is not what keeps Mario alive.
- Plain A in the air keeps speed but adds none; R+A keeps the jump and accelerates to the right.
- Offline on the step-3 states: +1 changes ~8.7% of decisions: NOOP -> R+B / R / R+A, A -> R+A / R / R+B. During
  rises it is about neutral for holding A (16-20 holds lost, 14-15 gained), and almost no ground releases are lost
  (NOOP mostly becomes R+B, which also releases A). Stuck states still choose R+A+B.

## Expected
- Less stopping and less "coasting" in the air: faster arrival at obstacles, longer forward jumps (e.g. over the
  goomba between pipes 2 and 3, over pit 2). The first-goomba timing changes for games that idled near the start,
  which may move a few games either way. The goomba pair at x ~1520 (under the bricks, where unit 447 suppresses
  jumping) is not addressed and will still stop the best games there.
