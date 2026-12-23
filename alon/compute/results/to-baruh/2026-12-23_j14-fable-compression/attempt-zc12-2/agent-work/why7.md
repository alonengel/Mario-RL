# Step 7 - the stairs are crossed on foot: zone lines for that

Between step 6 and this step I used five trial scorings (`score`, calls 006-010) for networks 7-11; none beat
step 5 (2095.2), the last one (network 11) reached 2088.7 with 10 flags. This step is network 11 with three changes
that follow from reading the trace of that last trial decision by decision. The tables of network 11 (recorded
codes of calls 0-9) are kept unchanged on purpose, so that everything outside the three changes plays as in the trial.

## What the trace of trial 11 showed
I had believed that the stairs were crossed by the jumps I designed. They are not:
- **Stairs 1/2.** The single jump "over stairs 1 onto the top of stairs 2" works only for a take-off at x 2120-2124.
  Of 14 Marios: every take-off at x 2107-2123 came down in the gap and hit the wall of stairs 2 two to four rows below
  its top (1 exception, x 2122); every take-off at x >= 2128 (5 Marios, the ones who are further right on the screen)
  ran into the first step of stairs 1. All of them then stood at a wall with A held (the code is frozen there, so
  the action is constant) until a random action released A once - 10 to 180 decisions - and then made a standing jump.
- **Stairs 3.** 12 of 14 Marios arrived on foot and climbed wall by wall: at the first wall (x 2354) a standing full
  jump after a random release, at the walls x 2386 and x 2402 a small hop from a random A press, then the hop over
  the pit from the top, at 5-7 px per decision instead of 12.
- Every stop at a wall moves Mario about 10 px further right on the screen (x minus scroll grows), and all my lines
  are lines of scroll. So the Marios that hit one wall more arrive too late at the next line: x minus scroll was
  119-131 for most Marios on top of stairs 3, but 149-164 for the two that pressed A past the edge of the pit.
- The four losses in the pit of stairs 3: two too late (x minus scroll 149-164), one slow hop with A held only 4
  decisions (he hit the side of stairs 4), one standing full jump from the last wall.
- Over calls 3-10 (105 arrivals on top of stairs 3): a press at x 2423-2441 at 7 px per decision or faster passed
  in 57 of 59 cases; a slow press (4-6 px per decision) at x 2412-2420 with A held 4-5 decisions passed in 15 of 20;
  a standing full jump from the last wall (x 2402) fell into the pit in 6 of 7; a press at x >= 2443 always fell.
- Blinking cannot be used as a clock at the stairs: the blink direction has length 0.1 there (3-6 near the "?" blocks).

## Changes
1. **Take-off before stairs 1 16 px earlier** (scroll 1978 instead of 1994, x 2098-2110 for most Marios, up to
   x 2125 for those further right). Every take-off between x 2062 and x 2124 ends in the gap or better; only later
   ones hit the first step. Mario is back on the ground from scroll 1951-1959 after the jump over the Goombas, and the
   bricks at x 2064-2096 are passed before he is high enough to touch them.
   Expected: no more stops at stairs 1, so one stop (10 px) less before stairs 3.
2. **Stairs 3: the run zone begins at scroll 2238 instead of 2250.** The wall x 2386 of a Mario with x minus scroll
   136-148 was still inside the hold zone: a standing full jump from there lands on top with A held, and he walks
   into the pit. The hold zone before it now has precise cells (coarse ones at scroll 2198/2214 reached the codes
   of the last 20 px before pipe 3, where A must be released - seen in the check, not in a game).
3. **On top of stairs 3: A from scroll 2292 (was 2290) to 2334 (was 2320).** A slow Mario now holds A for 6 decisions
   instead of 4; a fast one for 3 instead of 2-3 (lands 12 px later at most). 2292: the Mario with the smallest
   x minus scroll (112) stood at the last wall exactly at scroll 2290 and made the fatal standing jump there in three
   calls.
4. Koopa hop 4 px later (take-off from x 1606): one take-off at x 1602 still touched the bricks at x 1600-1632.

Considered and rejected after checking on recorded pictures: a wider release band on pipe 3 (a missed press at x 759
drops Mario between the pipes on foot, worse than an early press at x 750); a broad weak A layer at the gap wall (it
leaked into its look-alike, the approach to pipe 3).

## Check on recorded pictures (forward() on the decisions of calls 0-10)
Network 13 and network 11 give a different action in 1250 of 97081 recorded decisions, all in the changed places:
scroll 1968-1996 (run -> A), 2240-2252 (A -> run), 2288-2292 (A 62% -> 16%), 2316-2334 (run -> A), 1484-1512 (Koopa).
Unchanged: wall of stairs 2 in the gap A in 99-100%, last 20 px before pipe 3 A in 0-8%, release stripe before pit 1 0%.

## Expectation
Fewer Marios lost in the pit of stairs 3 (2 instead of 4 of 14), the rest as in trial 11: about 2150, 11-13 flags.
The honest uncertainty is +-100: the same network family scored 2044-2095 with changes of this size.
