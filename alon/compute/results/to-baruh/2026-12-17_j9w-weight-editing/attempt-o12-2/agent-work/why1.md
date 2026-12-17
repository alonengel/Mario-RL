# Step 1: 9.bias[1] (action R = right only) += 1.0

## What I saw in the baseline (call 000, score 758.8, median 722)
- 18 of 30 games end at the two tall pipes (x 681-723 and x 800-899); 7 end at the first Goomba (x ~310).
- 5 games run out of time and others die while Mario stands still. The still spots are:
  x 610-619 (on top of pipe 2 at the left screen edge, 6611 decisions), x 810-819 (left screen edge
  between pipes 3 and 4, 1578 decisions), x 720-722 (base of pipe 3).
- In those still states the network presses `A` or `L+A+B` over and over (or alternates them with `up`).
  Both hold A, so a new jump can never start, and `L+A+B` walks Mario back to the left edge, where he stays.
- In still states all Q values are near 0 (mean best Q 0.18), and the gaps between actions are tiny.
  `R` is only 0.57 below the best (median, p75 0.73); at x 810-819 it is 0.75 below.
- In moving states (Q ~ 80) the network almost never picks `R` (0.1%) and `R` is a median 3.1 below the best.

## Why this edit
Plain `R` is the action that unsticks Mario. It releases A, so the next A press can start a jump. It also walks him
off pipe 2 or away from the left edge, back toward the pipe, so the network's normal approach-and-jump runs again.
That gives a new attempt at the pipe instead of standing still until the clock or a Goomba ends the game.
Because the network practically never uses `R` while running, a constant bonus for `R` mainly changes the low-value
"stuck" states, where every action has about the same Q.

Checked on the 13053 recorded baseline states: with +1.0, 97% of still decisions switch to `R`, and 6% of moving ones
do. Nearly all of those are low-value states in the pipe region (best Q < 5). Only 44 decisions with best Q >= 30 change,
and most of those are `R+B`/`noop`/`up` -> `R`, which only changes running speed. The climbs that cleared pipe 3
(eps 2, 12, 26) keep their A presses. Only a non-A action before ep 26's jump changes (`R+B`->`R`).

## What I expect
No more time-limit games stuck at x 612 or x 812. Those games and some of the Goomba deaths at the pipe base should get
more tries at pipes 3 and 4, so the mean x should go up (maybe 800-950). It is a constant shift, so it may slightly
change timing at the first Goomba (`R+B` -> `R` at a few points). Some games may now stand at the pipe base pressing `R`
(A released) and need a random action to start a jump, which is still better than holding A.
