# Step 1 — a position-keyed route for the first 720 px, random hopping beyond

## What I learned from the trial call (call 000, a blind exploratory network, score 389)
I tracked Mario and the enemies in the recorded pictures (background panorama + difference) and compared with the codes.

* The 32 code numbers describe **the scenery, i.e. where the camera is in the level**. Pictures taken at the same camera
  position have almost the same code (spread 0.1-0.6 per code vector where nothing blinks), while the code moves by
  about 2 units (vector length) for every 12 px of camera travel (0.6-1.2 between the pipes).
* **Mario himself is practically invisible in the code.** Standing next to pipe 1, a jump of 30 px changes no code
  number by more than 0.15; the blinking "?" blocks change some numbers by 0.7. Scene-matched statistics over all
  pictures agree: slope of any code number against Mario's height is < 0.03 per 10 picture rows.
  So the network cannot know whether Mario is on the ground, rising or falling. Feedback control of the jump is
  impossible; what the network can do is recognise the place and press the buttons that the place requires.
* The first goomba is at a nearly fixed place for a given camera position (343 px when the camera is at 105, 325 px at
  191), so a jump keyed on the camera position also works for it.
* Mario runs 12 px per decision; when he runs, his x is the camera position + 110.

## Design
Layer 1 (256 units): for each code number c_i the eight units relu(c_i - j) and relu(-c_i - j), j = 0..3. They give
c_i exactly and a piecewise-linear |c_i|^2.
Layer 2: one unit per "scene landmark" k: relu(R_k^2 - |c - g_k|^2). g_k is the measured mean code of the recorded
pictures whose camera position lies in a 12-px piece of the level (a statistic of the code, no fitting), R_k is 1.5 x
the code distance between neighbouring landmarks (between 1.3 and 3.0). A unit is on only when the screen shows that
piece of the level. 52 landmarks cover camera positions 0..622.
Output: Q[4] (right+A+B) = sum of the landmark units of the places where I want A held, Q[3] (right+B) = sum of the
others, each scaled to peak at 1. The action is therefore "the nearer kind of landmark".
One more layer-2 unit is a pseudo-random function of six code numbers (a triangle wave of each). It only matters
where no landmark is active (scenery never seen so far): there the default is right+A+B (small bias on Q[4]) and this
unit switches to right+B about a fifth of the time. A new press of A after such a release makes Mario jump, so beyond
the known part he hops at random; if he is stopped by a pipe the scene is static and most likely "A held", which a
random action releases sooner or later. The purpose is to see the next part of the level.

## The route (decided from the level and the recorded games, not from recorded actions)
Camera intervals in which A is held (Mario's x in brackets):
1. 142-224 (x 252-334): one long jump that starts just after the first "?" block, passes over the first goomba and
   lands on the brick row. In the trial, both games that jumped at x 248-266 landed on the bricks.
2. 274-292 (x 384-402): a short hop off the brick row, to fly over pipe 1 and land at about x 505-545.
3. 314-342: the foot of pipe 1, in case Mario came along the ground (he then jumps against the pipe and gets over it).
4. 468-490: the foot of pipe 2 (he stops at x 594): jump up its face. The scene does not change while he rises, so A
   stays held and the jump is full.
5. 560-622: after he has walked off pipe 2 and landed at x ~660: jump over the second goomba and up pipe 3 (stops at 722).
Everywhere else in 0..622: right + B.

## Checks (forward() on recorded pictures; no value was chosen by a script)
On the recorded pictures the network takes the intended action in 98.7 % of the frames; all errors are within a few
px of an interval's edge. Building the landmarks without one game and testing on it gives the same picture.

## What I expect
Most games should now pass the first goomba (it killed 23 of 30) and pipe 1. Known weak points: a random A just before
interval 1 makes Mario miss the jump (about 1 game in 8); the timing after pipe 2 is a guess, so many games may end at
the second goomba or pipe 3 (x 650-730). Expected score 550-750, and the random hopping should show me the level
beyond x 720.
