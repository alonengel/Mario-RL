# Step 2: three narrow "thresholded copy" units on top of step 1 (pipe-4 base, pit 2, first Goomba)

Built on step 1 (log/steps/01/network.npz = work/try1.npz, score 848.9). Each change places a thresholded copy of an
existing trained unit into a dead hidden unit: `7.weight[d] = 7.weight[u]`, `7.bias[d] = 7.bias[u] - T`, so
h_d = relu(pre_u - T). Each copy gets a new 9.weight column that pushes only the actions named below. Dead units
1, 2, 7 and 10 were 0 in every recorded decision of calls 0 and 1, so nothing else changes. Thresholds and sizes come
from the recorded activation distributions and Q gaps. Nothing was searched or fitted.

## Why (analysis of calls 0 and 1)
The common root of most deaths is "F2": the network presses A while falling, lands with A held, and cannot start the
jump it wants. No unit separates rising from falling, so F2 cannot be fixed directly. Three places have a clean handle:

1. **Pipe-4 standing jumps.** In call 1, E1 worked: Mario pushes R+A at a base, a random release gives a standing
   jump, and pipe 3 was crossed in 16 games (11 before). But 3 of 7 standing jumps at pipe 4 were cut by the
   network's own R+B at take-off+1..+3, with gaps of only 0.22-0.31. Ep 23 also walked left from the pipe-4 base
   into a Goomba. Unit 367 ("blocked by a tall pipe") is above 6 in 28 of 30 such rows. In normal play it exceeds 6
   in only 64 of ~4,470 rows.
   - Edit: unit 7 = relu(pre367 - 6), pushes R+A by +0.35.
   - Needed push per unit: 0.09-0.16 for the cuts and 0.34 for ep 23's first back-off step.
2. **Pit 2** (gap x 1376-1424, 4 of the 5 games that reached it died).
   - Hops started 81-108 px before the edge land short. A is re-pressed while falling, so Mario arrives at the edge
     holding A (F2). Both successful crossings took off from the ground with A released, 24-27 px before the edge.
   - Unit 189 (overhead brick row) is above 20 in 50 of 53 outer pit-2 run-up rows and in 0.2% of other rows.
     Edit: unit 1 = relu(pre189 - 20), pushes R+B by +0.5, so Mario runs to the edge with A released and the
     network's own jump trigger fires close to the edge.
   - Left steering in the air over the gap killed another game. Unit 37 is above 16.5 only at the pit edges, never in
     the other 16,109 recorded rows. Edit: unit 2 = relu(pre37 - 16.5), lowers L, L+A, L+B, L+A+B by 1.0.
3. **First Goomba** (7 deaths, identical in both calls).
   - In games 11 and 16 a high early hop lands at x 258-259 with A held, and the network keeps A.
   - Unit 139 has a strong landing transient there: 13.3-14.0, against at most 11.66 in every other recorded
     decision of both calls.
   - Edit: unit 10 = relu(pre139 - 12), pushes R+B by +2.0. This gives one release at that landing; the next
     decision's own A press then starts the jump.

## Expected effect
Offline replay of the combined file on all 16,444 recorded observations, exact forward(), against step 1:
- 107 decisions change.
- Pipe-4 standing-jump cuts are fixed (ep 5, ep 21); back-offs from the pipe-4 base become R+A (ep 23, ep 4).
- In the pit-2 run-up, the far hops and the presses while falling become R+B, and left steering at the pit edges is
  removed. The first fatal decision flips in 4 of 5 pit-2 deaths.
- Games 11 and 16 release A at the landing and start a new jump at x 270-271.
- No pivotal step-1 decision changes, nothing changes at pit 1 or at the mid-block group, and no stuck behaviour
  returns.

Expectations and risks:
- I expect a modest gain: about +5..+15 from pipe 4, +10..+30 from pit 2, and up to ~+45 if both first-Goomba games
  survive.
- A jump from x 270 at the first Goomba has never been observed. It may hit the side of the brick row.
- Games 5 and 28 change two non-A decisions on the ?-brick row, so they re-roll.
- Games that reach the pipe-2/pipe-4 bases re-roll as well, which adds noise.
- What to check: pipe-4 base jumps cleared, pit-2 crossings, games 11 and 16.
