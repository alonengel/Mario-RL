# Step 3: jump at the Goomba pair after pit 2, and no left braking in the descent behind a tall pipe

Built on step 2 (log/steps/02/network.npz = work/try2.npz, score 950.8). Two edits, each derived from the recorded
games of calls 0-3. Call 3 was a trial of step 2 with all Left actions vetoed by bias; it scored 834.3 and was
rejected, but it showed where left steering helps and where it hurts.

## Why
1. **Goomba pair after pit 2** (x ~1510-1560).
   - It killed 4 games in call 2 and 6 in call 3: 11 of 14 arrivals in calls 0-3 died there.
   - Mario runs on the ground at full speed with A released and simply never jumps (R+B / noop, A-preference -1.5 to
     -8.6). The 3 passes were a random R+A+B, a marginal L+A and a lucky bonk-and-stomp.
   - The pair spawns with the camera, so its distance is a fixed function of Mario's x. Geometry from the recorded
     jumps: a jump with any hold taken 31-48 px before the first Goomba (x 1490-1504) clears both.
   - In that window the network's own "Goomba ahead on the ground" unit 122 becomes active (pre-activation crosses 0
     at ~40 px). The cheapest jump there is A alone: it lies only 1.7-5.3 below the greedy action. R+A+B is vetoed by
     the running unit 447, and A with no direction keeps the running speed.
   - Edit: `9.weight[5, 122] += 0.6`. The needed push per unit of h122 at the window rows was 0.34-0.52.
   - Unit 122 is much stronger at the first Goomba (14.5-17.2), where step 2's release unit 10 must win. So unit 10's
     R+B push is raised from 2.0 to 10.0: `9.weight[3, 10] = 10.0`. The needed push was at most 6.2, so 10.0 covers
     it with a margin of about 2.3 at the tightest landing.
2. **Descent from pipe 3 into the gap 3-4.**
   - In call 2, 4 of the 7 deaths between pipes 3 and 4 (games 12, 15, 16, 28) came after the network braked with
     L+A 3-4 times while coming down from pipe 3. The braking drops the speed from 12 to 4-7 px/decision, and Mario
     lands right in front of the gap's two Goombas.
   - Without braking (call 3), 8 of 9 games crossed the gap, against 12 of 19 in call 2. The Goombas pass under a
     full-speed descent.
   - Unit 230 ("in the air behind a tall pipe") exceeds 31 only in the descents after pipes 3 and 4. Its maximum
     before pipe 3 is 29.4, so it never touches the essential L+A braking above pipe 2.
   - Edit: dead unit 4 = relu(pre230 - 31) (`7.weight[4] = 7.weight[230]`, `7.bias[4] = 7.bias[230] - 31`). It lowers
     L, L+A, L+B and L+A+B by 2.0 per unit; the needed push had quartiles 0.18 / 0.76 / 1.67.

## Expected effect
Offline replay of the combined file, exact forward() on all recorded observations of calls 0-3, against step 2:
- 80 / 83 / 105 / 55 decisions change.
- No decision changes from non-Left to Left, and no step-1/2 copy-unit decision changes.
- All 98 braking decisions above pipe 2 are kept.
- The block-group and pit-2 pivots are unchanged, and no early ascent of a jump is cut, except at a jump apex where
  releasing A has no effect.
- At the pair, in-window jumps appear in games 10 and 26 (call 2) and games 6 and 23 (call 3). Game 21's pass is
  kept, as the same jump without braking.
- In the gap 3-4, L+A braking in the descent becomes A or a release, and game 15 gets a jump at the pair there.

Expectations and risks:
- I expect a moderate gain: about +15 from the post-pit-2 pair, and a likely positive effect from more crossings of
  the gap 3-4 (call 3 evidence, p ~0.17).
- Unit 122 also fires in some descents, where A pressed at the last falling decision means A held at the landing
  (6-9 rows per call). That cost is a pipe-4 base wait.
- Most games re-roll from the pipe-3 descent onwards.
