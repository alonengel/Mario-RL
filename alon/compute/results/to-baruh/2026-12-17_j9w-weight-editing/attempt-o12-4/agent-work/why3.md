# Step 3: remove left, up and down from the network's choices (bias -3)

Built on step 2 (score 910.97). Only `9.bias` changes: -3.0 for L (6), L+A (7), L+B (8), L+A+B (9), Down (10), Up (11).

## What step 2 still did wrong (call 003)
- 12 of 30 games die at x 678-694, on the goomba that walks between pipe 2 (x 608) and pipe 3 (x 736).
  The trajectories are strikingly uniform (4 games are identical): a big jump over pipe 2 at x ~551-599 holding A,
  then at x ~607-625, in the air above/past pipe 2, the greedy action is **L+A** twice; Mario brakes backwards, then
  dithers (NOOP, L, NOOP) and comes down on the goomba.
- 3 more games die at x 805-826 the same way after clearing pipe 3: L+A pressed 3-4 times in the air at x 744-793,
  so Mario lands short, on the two goombas at x ~816-840.
- At those decisions L+A beats R+A by only 0.3-3.4 (and beats A by ~0.7). The preference comes from the general
  running units (230, 170, 267, 310, 79, 89), active everywhere, so there is no single unit to fix.

## Why removing these actions is safe
- In 1-1 nothing requires moving left. Mid-air, SMB keeps Mario's horizontal speed when no direction is pressed, so
  pressing left only brakes him (towards the goomba he was jumping over).
- Up only climbs vines (none in 1-1). Down only crouches (small Mario cannot) or enters the bonus pipe, which this
  network never does. They are useless, and when chosen they release A (cutting a jump).
- -3 is larger than nearly all the observed margins, so these actions basically leave the policy, except where the
  network prefers them by more than 3.
- Offline on all recorded states: 5-7.5% of decisions with max Q >= 20 change vs step 2; the replaced L+A goes mostly
  to R+A, A (both keep A held, so jumps are not cut) or R+B. Stuck states still choose R+A+B in 97-99%.

## Expected
- Fewer deaths on the goomba between pipes 2 and 3 and on the pair after pipe 3: Mario keeps his forward momentum in
  the air and lands past them (or on them). I expect a clear gain over 911; the risk is that some of the dithering was
  accidentally useful for timing, which would show up as new deaths around x 650-700.
