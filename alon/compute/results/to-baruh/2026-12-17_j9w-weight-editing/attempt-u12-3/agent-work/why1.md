# Step 1: stop the retreat-and-hop loop at tall pipes; release A when a Goomba is close and Mario stands

## What I saw (baseline, call 000: mean max x 758.8, 0/30 finished)
- Only 67 of the 512 hidden units ever fire. When Mario's way is blocked by a tall pipe whose top is above him, a
  group of "blocked by pipe" units switches on (349, 367, 322, 432, 379; they look at a tall pipe at screen centre
  with Mario below its lip) and the ~20 "running" units switch off. Q collapses from ~60 to ~0 (the "stuck regime").
- In that regime the output weights of 349 / 367 / 322 / 432 / 379 push hard AGAINST R+A+B (centred W9 of R+A+B:
  -1.05, -0.73, -0.38, -0.38, -0.23) and slightly for L+A+B, while R+A, A, L+A+B and up are within ~0.4 of each other.
  So at the pipe base the net picks L+A+B, runs back to the left screen edge (the camera never scrolls back, so the pipe
  stays at screen centre and the same units stay on), and then hops in place (A / L+A+B / up) for the rest of the game.
  This is all 5 time-outs (games 3, 4, 15, 28 at pipe 3; game 24 at pipe 4; 9131 of 13143 decisions).
- Separately, the net cannot see whether A is held. It often lands with A still held and keeps choosing A-actions, so no
  new jump can start (a jump needs one decision without A). At the first Goomba this explains all 7 deaths (x 305-313):
  Mario is airborne when the net's usual take-off cue fires, lands with A held and walks into the Goomba.

## The change (2 entries of 9.weight, nothing else)
1. `9.weight[4, 367]` (R+A+B, unit 367): -0.806 -> +0.094 (+0.90).
   Unit 367 fires only when Mario is pressed against / beside a tall pipe below its lip (pre-activation ~8 at the left
   edge, ~12 at the pipe base, mostly <= 0 while running and in the approach until ~16-24 px from the pipe face; it fires
   in only 4% of normal running decisions). With +0.9 its contribution turns R+A+B from 2-4.5 behind the best action
   into the clear argmax of the stuck regime (offline: edge 9306/9306 rows, pipe base 209/222, retreat 827/854; median
   winning margin ~5-7). I used 367 rather than 349 because 349 already fires at 4-6 in the approach to pipe 2
   (x 509-536), where boosting R+A+B would remove the release the net makes before its running jump.
2. `9.weight[4, 122]` (R+A+B, unit 122): -0.596 -> -0.776 (-0.18).
   Unit 122 fires when a Goomba is within ~20 px ahead while Mario stands (14-24 there; <= 7.8 at all 23 normal
   take-offs; active in 0-6% of rows elsewhere). Penalising only R+A+B there makes the first standing row release A
   (R+B) and lets the next row press (R+A, or R+A+B once its lead has grown), i.e. a real jump over the Goomba. The size
   0.18 lies inside the margin window computed from the recorded rows (releases need >= 0.16; presses and normal take-offs
   survive up to 0.21 and 0.41).

## What I expect
- No more retreat / edge hop loops: at a blocked pipe Mario keeps pushing right with R+A+B. If A is still held he waits
  for a non-A action (random actions give one ~3% per decision, ~34 decisions on average), then the R+A+B press starts a
  full standing jump, which the net holds (rising rows already prefer R+A+B by a median of ~5). In the baseline every
  base stall without a live Goomba escaped this way and standing jumps held >= 9 decisions cleared pipes 3 and 4 (8/8).
  So the 5 time-outs should mostly turn into passes of pipe 3 / pipe 4 (+370 to +460 each if they then behave like other
  games).
- First Goomba: release-then-press in about 4-5 of the 7 deaths (offline replays: eps 7, 8, 11, 27, probably 16).
- Offline, only 17 of 1974 high-value decisions change. Risks: deaths from a Goomba walking in from behind while Mario
  waits at a pipe base are not fixed (A is still held there); ep 17 (the only game past the Goomba pair) has a few
  changed decisions at x 763-787; random-release waiting is slow. Expected score roughly 850-950.
