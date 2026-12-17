# Step 1: escape the tall-pipe trap to the right (E1) + hold A in the run-up jump to a tall pipe (C1)

## What the baseline does wrong (call 000, score 758.8, median 722, 0/30 finished)
- 80% of all decisions are "stuck" states (max Q < 5). Mario arrives at the base of the 4-block pipe 3 (x 722) or
  pipe 4 (x 898) with A still held, so he cannot start a jump. A family of "blocked" hidden units (349, 322, 367,
  379, 432) fires there (unit 367: 8-13 when stuck, ~0.1 in normal running). Every one of their 9.weight columns
  ranks the left actions highest and R+A+B lowest. So the network walks left holding A (L+A+B / A) until the screen
  edge stops it: on top of pipe 2 at x 611 (games 3, 4, 15, 28) or on the ground at x 812 (game 24). It stays
  there until the 2000-decision limit. A is released 50-185 times per game, but the next press is always A or L+A+B,
  so Mario only hops in place.
- The data shows what does escape. Mario stands against the pipe pressing R+A. A random non-A action releases A
  (2.9% of decisions). The next R+A starts a standing jump, which the network itself holds (R+A+B, Q climbs back to
  ~90), and Mario lands on the pipe. This worked 4 out of 4 times (games 5, 18, 24 at pipe 3, game 17 at pipe 4).
- In the run-up jump towards pipe 3/4 (take-off at x 660-675), the network releases A one decision after the
  take-off in 6 of 20 first arrivals (noop with a small gap, e.g. game 13 at x 678). The cut jump is too low, and
  Mario lands at the pipe base holding A. The network cannot tell "1 decision after take-off" from "just before a
  landing", so the A choice there is close to a coin flip. Unit 153 fires strongly (17-28) only when Mario is
  airborne in the run-up to a tall pipe. It is below 12 on the ground near the pipes and in the falling states
  before the first Goomba, and 0 in every stuck or base state.

## The edit
- **E1:** `9.weight[2, 367] += 0.20`. The stuck unit 367 now votes for R+A.
  - Size: the gap to the top action divided by h367 is at most 0.09-0.17 (99th percentile) in the traps and 0.15
    (95th percentile) at the pipe-3 base. 0.20 covers them with a margin.
  - In normal play h367 is ~0, so 0.20 x h367 changes almost nothing there.
- **C1:** dead unit 0 (never active in any recorded decision) becomes a thresholded copy of unit 153:
  - `7.weight[0,:] = 7.weight[153,:]`, `7.bias[0] = 7.bias[153] - 12`, so h0 = relu(pre153 - 12).
  - Its output only pushes R+A+B: `9.weight[:,0] = 0`, `9.weight[4,0] = 0.35`.
  - It is active only where Mario is high in the air in the run-up to a tall pipe.

## Expected effect
Offline replay on the 13,053 recorded observations, exact forward():
- No decision changes from holding A to releasing it, so no jump is cut.
- Stuck states: 99% now choose a right action (R+A) instead of backing off to the left.
- First-Goomba area (x 200-330): 0 changes.
- The fatal early releases in the pipe run-ups now hold A: games 1, 13, 23 and 17/24 (k3) at pipe 3, game 5 at pipe 4.
- Expected in the game:
  - The 5 games that sat at the time limit (max x 722/898) walk right to the pipe base and jump at the first random
    release (mean wait ~34 decisions), then continue to pipe 4 and beyond.
  - Several pipe-3 run-up jumps should now clear instead of dropping Mario at the base.
- Risks:
  - Some of the network's own releases near the pipe bases now become R+A. Those escapes wait for a random release
    instead.
  - The Goomba that bounces between pipes 2 and 3 can still kill a Mario who waits at the base.
  - Games whose first changed decision comes before their max x (e.g. the high scorers 2, 12 and 26) will play out
    differently.
- I expect the mean max x to rise (fewer games end at 722/898). The main thing to check is whether the trapped games
  now cross pipe 3.
