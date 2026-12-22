# Step 6 — do not fly over the 3rd pipe either

## What the step-5 trace showed (score 3068, 28 flags)
All 30 games passed the 3-high pipe with the waiting rule. After walking off it Mario lands at x 655-666,
hops over the Goomba at the next decision, and - because the 3rd pipe is 4 cells ahead - the "keep A" rule
(obstacle at feet level, plus the Goomba pair in the landing zone) stretched that hop into a full jump
(A held 7 decisions) over the Goomba **and** over the 3rd pipe. It came down at x 800-816, exactly where the
pair of Goombas behind that pipe is at that moment, and killed them by landing on them. That worked in 25
games, but it is an accident of the geometry and it needs a landing accurate to about 8 px after a
12-decision flight: one game with a random "left + A" during the flight landed 7 px short, in front of the
pair, and died (x 809); another landed just as short and was saved only by a random jump.
(The second lost game was a random action on the exit pipe; not changed here.)

## Change (one condition removed)
The RINH4 units (feet rows 8-9, left column of a 4-high pipe 2-4 cells ahead: Q[4] -300, i.e. no "keep A")
applied only to the 4th pipe. The term that excluded the 3rd pipe is removed, so they now apply to **every
4-high pipe**. Consequence at the 3rd pipe: the hop over the Goomba stays a short hop (A for one decision,
which is all that is needed on open ground), ends in front of the pipe, and Mario gets onto the pipe with
a jump from a standstill - the same way as onto the 3-high pipe and the 4th pipe - and then leaves it
with the ledge rule over the pair. The Goomba he has just passed is walking away from him, so standing at
the pipe is safe now (in steps 3 and 4 that was where games were lost).
Nothing else is changed; 511 hidden units.

## Checks
`work/test5.py work/try8.npz ref8 5 8`: 0 mismatches between the weights and the plain-Python rules
(`work/ref8.py`) on 50000 made-up maps and on the recorded maps of calls 005 and 008. On the recorded maps
of step 5 the decisions differ from step 5 only at level columns 41-44 with the feet in rows 8-9 (the hold
of that one jump) - 49 decisions, all "keep A" -> "release".

A trial call (`score`, call 009) of exactly this network: 30 of 30 games reached the flag, score 3161.0.
What was uncertain before the trial was the timing of the pair behind the 3rd pipe (Mario now arrives on that
pipe about 10 decisions later than in steps 3-4); the trial shows the ledge jump still clears them.

## What I expect
The same as the trial: 3161.0, 30 flags. On other games I expect losses of a few percent from random
actions at the places that depend on one decision (the jump from the exit pipe, a random jump near an
enemy), not 100 %.
