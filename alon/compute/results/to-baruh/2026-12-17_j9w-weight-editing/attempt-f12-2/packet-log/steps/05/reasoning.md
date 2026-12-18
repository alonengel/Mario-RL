# Step 5 - keep A held while rising along a tall pipe (refine the step-3 wave)

## What step 4 did (call 004, score 1060.4; step 3: 1034.2)
Exactly as predicted: episodes 0 and 8 now jump the first Goomba (x 305 -> 722 and 309 -> 680); the other
28 games replay identically. All 6 "A held at the first Goomba" games are now saved; the remaining death
there (29) is a random action in mid-jump.

## The failure addressed now
Jumps from the foot of pipes 3 and 4 are often cut after one or two decisions. Episodes 7 and 24 die at
x = 898 (pipe 4) hopping in front of the pipe while the Goombas arrive; episode 16 needs 364 decisions and 7
needs 358, most of them at the pipes (sequences like "3 4 3 3 3 | 3 4 4 3 3 3 | ..." with Mario going
ground - up 10 rows - down again).
Measured on call 004 (Mario's height read from the pictures): of 168 decisions made while Mario was rising
next to pipe 3 or 4, 64 chose action 3 (A released) - a cut jump.
Why: in step 3 I measured the level of unit 349 during a rise on 4 take-offs (14-19) and put the first
"release" band of the wave at 20.75-23. With Goombas near, all the stuck units are higher: the ground level
is 27-39 and the rise level 20-23, inside that band. 171 rising decisions: level 13.5-23.1, median 19.4;
35 % are above 20.5. The network's own Q[4]-Q[3] while rising there is -2.4 (10 % below -5.7), so the +3 of
step 1 does not always keep A held either. On the ground at the same level (20.5-23) its own value is
-5.3 (-6.6 to -3.7): it does tell a rise from standing by about 3.

## The edit: replace the function of pre349 that is added to Q[4] (the 16 units of step 3 plus units 113, 209)
old:  0 below 20.25 | -3 on 20.75-23 | +10 on 23.5-25.5 | -3 on 26-28 | +10 | -3 | +10 | -3 | +10 above 38.5
new:  0 below 16.5 | +5 on 17-20.25 | +1 on 20.75-23 | +12 on 23.5-25.5 | -3 on 26-28 | +16 on 28.5-30.5 |
      -3 on 31-33 | +19 on 33.5-35.5 | -3 on 36-38 | +23 above 38.5
- +5 on 17-20.25: rising there becomes -2.1 + 3 + 5 = +5.9 (10 % point: +2.6) -> A stays held.
  I start it at 17, not lower, because below 17 the rise already holds (own value +0.4) and because the
  ground level at pipe 2 is about 16.7: the "3 3 4 4 4 4" that works at pipe 2 must stay.
- +1 instead of -3 on 20.75-23: standing there gives -5.3 + 3 + 1 = -1.3 (action 3, A released, as before),
  rising gives -2.4 + 3 + 1 = +1.6 (action 4, A held). The network's own distinction decides.
- Higher "press" bands grow with the level (+12, +16, +19, +23) because the network's own value falls with
  it (-7 at 23-26, -10 at 26-36, -13 above 36): in episode 24 the old +10 left Q[4]-Q[3] at -1.0 ... -0.7
  on the ground, so it never pressed.

Offline check on the recorded states of call 004 (no decision with max Q >= 40 changes):
  rising at pipe 3: action 3 : action 4 = 42 : 71 -> 4 : 109;   rising at pipe 4: 22 : 33 -> 6 : 49
  ground at pipe 3: 44 : 40 -> 37 : 47;   ground at pipe 4: 60 : 17 -> 42 : 35  (still alternating)
  all 9 arrivals at pipe 2 still begin with a release ("3 4 4 4 4" or "3 3 4 4 4").

## What I expect
Pipes 3 and 4 are cleared at the first press far more often; episodes 7 and 24 should get past x = 898.
Games that pass the pipes earlier meet the Goombas and pits at other moments, so single results will move
both ways. Expected score about 1070-1110.
