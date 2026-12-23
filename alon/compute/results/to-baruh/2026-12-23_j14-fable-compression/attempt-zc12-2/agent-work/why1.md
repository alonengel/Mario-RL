# Step 1 - a first network written without any knowledge of the code

## What I know and do not know
- Nothing is known about what the 32 code numbers mean, and I have no pictures of the game yet (pictures only come
  from scoring calls). So this network cannot react to anything in a meaningful way. Its two purposes are:
  1. move Mario to the right as far as a "blind" policy can, and
  2. produce varied play (ground, jumps of different heights, pipes, enemies) whose trace I can study to find out
     what the code numbers react to.

## Reasoning about the game
- Progress needs "right"; B (run) makes jumps longer and higher. So only actions 3 (right+B) and 4 (right+A+B) are used.
- A constant action 4 jumps once and then never again (A stays held), so Mario would run into the first Goomba or stand
  at the first pipe. A jump needs A released for one decision and then pressed on the ground, and a high jump needs A
  held for about 8 decisions while rising.
- Without knowing where Mario is, the best I can do is: hold A most of the time and release it for single decisions
  at pseudo-random moments. Then Mario keeps jumping, mostly high.  With P(A) = 0.8 the wait on the ground is about
  5 decisions, and about 1 jump in 6 is a full jump (enough for the tall pipes, after a few attempts).

## The weights
- z = sum of the code numbers with a fixed sign pattern (+ for even index, - for odd index); no data was used.
- Layer 1: 200 units ReLU(z - b_j), b_j = -20, -19.8, ...; layer 2 combines them with weights +1, -2, +2, -2, ... into a
  triangle wave of z (teeth 0.2 high) and its 8 units ReLU(u - 0.025 m) fold it again; `5.weight` combines those into a
  triangle wave T2 with period 0.05 in z and height 0.025.
- Q[4] = 0, Q[3] = 100 * (T2 - 0.02): right+B wins on the top 20% of every tooth, right+A+B elsewhere.
  All other actions have Q = -10 and are never chosen.
- Because the teeth are narrow compared with how much the code changes from one decision to the next, the choice is
  practically random per decision while the picture moves, and constant when the picture stands still (then the 5%
  random actions and the clock digits change it).

## What I expect
- Mean x somewhere between 400 and 900: Mario passes the first Goomba in a good part of the games, needs several attempts
  at the tall pipes, and dies at Goombas or in the first pits. No game finishes the level.
- The main value is the trace: pictures + codes of on-ground / rising / falling states along the first part of the level.
