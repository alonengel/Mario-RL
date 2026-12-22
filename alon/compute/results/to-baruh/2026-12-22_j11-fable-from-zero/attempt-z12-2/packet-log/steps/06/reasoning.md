# Step 6 - no air brake for an enemy that is behind a wall

Built by `work/build2.py okg2=1 ledge2=1 blk=1 sky=1 stair2=1 float1=1 noreason=1 ledge6=1 d3=1 brake=3`;
`work/check2.py` passes (0 failures); the builder with the step-5 options reproduces step 5 exactly
(`work/replay.py`). Nothing was fitted.

## What step 5 showed (2945.1, 26 of 30)
I listed every decision in which the air brake of step 5 acted, with its surroundings. All were of the intended
kind (coming down in the valley behind the second pipe after a cut jump, the drop from the bricks towards the
Koopa, landings after a failed climb) except one: in game 6 Mario was still in the air *before* the second pipe and
braked for the Goomba that walks on the other side of it. That delayed him, the Goomba was 2-3 columns from the
pipe instead of 5 when he jumped off, and when a random action then cut that jump the brake could not act any more
(it only reacts to an enemy 3-5 columns ahead while Mario is in rows 5-7, so that a full jump is never shortened).
He died there; the four other cut jumps at this place were survived.

## Change
The air brake needs, in addition, no solid in the ground row (row 10) one or two columns ahead of Mario: if a pipe
or stair stands there, the enemy seen 2-5 columns ahead is behind it and braking only spoils the approach.
(Linear 6: weight -4 from "solid at (10, c+1)" and "solid at (10, c+2)" to the two brake units of Mario column c.)

On the recorded maps of step 5 this changes exactly two decisions: game 6, steps 108 and 109, the brake described
above. The other 29 games are therefore played exactly as in step 5 (the game is deterministic for fixed weights
and the changed rule is never active in them).

## Expectation
At least the 29 other results of step 5. Game 6 now reaches the second pipe as it did in trial 009, where the
random action cut its jump with the Goomba 5 columns ahead - the situation in which the brake saved the other four
games. If it survives the valley, the score rises by up to 82 points (one more flag); if not, it stays at about
2945.
