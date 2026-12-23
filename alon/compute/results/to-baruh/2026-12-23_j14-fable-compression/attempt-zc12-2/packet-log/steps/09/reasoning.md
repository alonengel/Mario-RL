# Step 9 - outcome tables per jump: where to take off and for how many decisions

This network (number 15) was first scored as a trial (call 013: 2376.67, 17 flags); this step logs it.

## What the trace of step 8 showed (score 2153.7, 12 flags - a little below step 7)
- The three Marios that are pushed back at the first bricks were pushed back again, although they now held A only
  twice. So my explanation in step 8 (a third decision of A) was wrong. Looking at the two neighbours settled it:
  a take-off at x 287 is pushed back, a take-off at x 288 with the same two decisions of A passes. It is the
  take-off position, to the pixel.
- The Koopa line 2 px earlier killed one Mario (take-off x 1602 with three decisions of A: bricks) and saved another.

## A better way of reading the traces
Instead of following single games I tabulated, over all recorded games of calls 3-12, every first press in the
stretch before a hazard: take-off x (4 px bins), number of decisions A was held, and what happened (lost / pushed
back by a block, i.e. x minus scroll grew by 5 or more / clean). This is counting, no fitting. The tables say:

**Goomba 1** (bricks at x 320): x 288-299 with 1 or 2 decisions of A: 266 hops, all clean; x 284-287: 30 of 30
pushed back; x 268-275: pushed back.

**Koopa** (bricks x 1600-1632 before it, "?" block x 1696 above it):
- 1 decision of A: x 1608-1643: 83 hops, 0 lost, 0 pushed back (x 1584-1599: lost or pushed back)
- 2 decisions: x 1600-1620: 53 clean; x 1621-1639: 14 of 22 pushed back
- 3 decisions: x 1608-1615: 9 of 9 pushed back; x 1584-1599: 7 of 7 lost
Since step 5 I asked for 2 decisions from a window that is 10-20 px wide; the one-decision hop has a window of
36 px. (A hop with A held once peaks at 14-15 rows and never touches the side of a block; held twice it peaks at
19 rows and does.)

**Goombas 11-14**: full jump from x 1912-1927: 83 clean; from x 1928-1939: 33 of 45 touched the side of the bricks
of x 2064 on the way down.

**Goombas 9/10**: x 1760-1787, any number of decisions: 137 of 143 clean; 15 deaths with no press at all and 7 with
a press at x 1788 or later (Marios further right on the screen: the pushed-back ones).

Other jumps (pipe 1, pipe 2, pit 2, Goombas 7/8, second chance before pit 1): the present take-off lines sit
inside their clean ranges; what is lost there are full jumps cut by a random action (pit 2: 17 of 17 with A held
3 decisions; a jump there needs 7).

## Changes
1. Goomba 1: the zone starts 1.5 px later (scroll 171.5): on 272 recorded passes the first press now falls on
   scroll 173.0-184.9 = x 288-300, never on 172.
2. Koopa: one A cell next to a boundary at scroll 1486. On 201 recorded passes every pass gets at least one
   decision of A; the first 5 px of the zone get two (take-off x 1605-1611 for a Mario at +119: clean for two), the
   rest one (x 1610-1619, up to x 1640 for Marios further right: clean for one).
3. Goombas 11-14: line 3 px earlier (scroll 1791, take-off x 1910-1922 at +119, up to x 1928 at +125).
Everything else is network 14 (step 8) unchanged.

## Check on recorded pictures (forward() on the decisions of calls 0-12)
Networks 14 and 15 differ in 207 of 108450 recorded decisions, all in the three places. No recorded pass is left
without a press at the Koopa or at Goomba 1.

## Result of the trial and expectation
Trial: 2376.67, 17 flags, median 3161. Compared with step 8 game by game: the Marios that were pushed back at the
first bricks or at the "?" block now mostly finish (games 1, 4, 5, 12, 16 reach the flag); one game is worse
(13: 2761 -> 2019, a full jump cut by a random action). The same network should score the same again.
What is left: 2 at Goomba 1 (random A press at x 216-219), 2 at pit 1, 3 at pit 2, 3 at Goombas 11-14 - nearly all
long jumps cut by a random action.
