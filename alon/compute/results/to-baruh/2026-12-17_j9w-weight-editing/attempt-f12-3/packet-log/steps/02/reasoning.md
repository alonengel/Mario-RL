# Step 2 — when the screen does not scroll, keep the jump button down (R+A)

## What step 1 showed (call 001, score 782.0, baseline 758.8)
- The time-limit endings are gone (5 -> 0): Mario now stays pressed against a pipe instead of walking back.
- But he stands at the pipes for a very long time: 20-485 decisions at pipe 3 (x = 722), 41-580 at pipe 4 (x = 897).
  Reasons, read from the trace:
  1. Step 1 raised all four right actions equally, so the choice between "jump" and "no jump" in this regime is
     still the network's own, and there it is noise (gaps 0.1-0.5):
     - Pipe 3, one camera position (episode 2): R and R+A(+B) alternate every decision. A is pressed for one
       decision, released, pressed again in the air (no effect). Mario does 37-pixel hops for 485 decisions;
       the pipe is 64 pixels high.
     - Pipe 3, other camera positions: R+A is held (A already down, so no jump). When a random action releases
       the button, the next R+A does start a jump, but the network itself picks R+B on the 4th decision of the
       rise (it wins by 0.09) and the jump is cut. Seen twice in episode 18 and twice in episode 4.
     - Pipe 4: plain R wins (by 0.4-1.1), so he never jumps: 369 decisions of R in episode 1; episode 2 died there.
  2. A jump is cut for good the moment A is released during the rise, so only an uninterrupted hold clears a
     4-block pipe (a standing jump held to the top reaches 64+ pixels: baseline episode 5 cleared pipe 3 that way).

## The edit
On top of step 1: `9.weight[R+A, 349] += 0.05` and `9.weight[R+A, 322] += 0.05`
(totals: +0.12 for R+A, +0.07 for R, R+B, R+A+B, on the two "no scroll" units).

Size: in standing and in-air states at the pipes h349 + h322 is 22-66, so R+A gains a further 1.1-3.3 over the
other right actions; the gaps it has to beat are 0.1-1.1. In normal running the two units are ~0 (90 % of
states below 2.2), so the gain there is ~0.1.

## Offline check on the recorded step-1 states
- No-scroll states: R+A becomes the choice in 1,611 of 1,656 (before: 748).
- Normal running: 0.4 % of choices change; x < 400: 0.1 %.

## What I expect
- At a pipe Mario holds R+A. A is usually already down when he arrives, so he waits until one of the 5 % random
  actions has no A in it (7 of 12 actions, so 2.9 % per decision, ~34 decisions on average); the next decision
  starts a jump that is now held to the top and clears the pipe.
- So: standing time per pipe drops from hundreds of decisions to tens; fewer deaths to goombas while waiting
  (episode 2 at pipe 4), no change to the deaths in normal running (first goomba 7/30, goomba between pipes 2
  and 3, the second pit).
- Score: a small gain, perhaps +20 to +60; this step is mostly a clean base for a faster release of the button.
