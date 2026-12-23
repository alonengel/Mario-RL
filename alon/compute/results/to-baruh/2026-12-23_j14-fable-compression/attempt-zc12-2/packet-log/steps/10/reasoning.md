# Step 10 - pit 2 with a late one-decision hop instead of a full jump

This network (number 16) was first scored as a trial (call 015: 2379.77, 17 flags); this step logs it.
It is step 9 (network 15: 2376.67, 17 flags) with one change. On the 30 test games the two are equal; I log this one
because the change should lose fewer games on games I have not seen (reasons and numbers below).

## What the trace of step 9 showed
17 flags; the 13 losses: Goomba 1: 2 (a random A press at x 216-219), between pipes 3/4: 1, pit 1: 2, pit 2: 3,
Koopa: 1 (random jump before it), Goombas 9/10: 1, Goombas 11-14: 3. Nobody was lost after x 2100, nobody was pushed
back by a block any more (all 17 that passed Goombas 11-14 had x minus scroll 119-126 up to the stairs).
With the lines now inside their clean ranges, what is left is almost only this: **a full jump needs A for 6-7
decisions in a row, and a random action that releases A inside it ends the game** (pit 2: all 3; Goombas 11-14: all
3; pit 1: 1 of 2). Over calls 4-13: pit 2 killed 18 of 229 arrivals, 15 of them through a cut jump.

## Can the long jumps be replaced? (outcome tables again, calls 3-13)
- Goombas 11-14: full jumps from x 1904-1943: 105 of 105 passed; every cut jump died; no other recorded sequence of
  hops passes reliably (a single early hop at x 1896: 7 of 10). The two pairs leave 21 px to land between them.
  Stays a full jump.
- Pit 1: the first press there is forced by the look-alike of the Goomba 9/10 hop place (same codes 0.8 apart, both
  places sweep the same line of codes - I measured it again; not separable). Stays.
- **Pit 2 (x 1376-1424)** can be crossed differently. The full jump from x 1272 was chosen in step 4 so that Mario
  lands right behind the pit, in time for the next jump (which must start before x 1455 to pass the block of
  x 1504: recorded x 1424-1455 clean, x 1460 pushed back). A hop with A for ONE decision is 72 px long: from
  x 1352-1372 it lands at x 1424-1444 - the same place. It has no hold that a random action could cut.
  The ground in front of the pit is free: no enemy on the ground in 1187 recorded frames between pit 1 and pit 2
  (the two Goombas of that place walk on the bricks above).

## The change
Run cells from the landing behind pit 1 to scroll 1232, then two A cells next to a precise boundary (as at the
Koopa in step 9). Checked on 272 recorded passes: A is given on scroll 1231.3-1245; every pass gets at least one
decision of A; a first press on 1231.3-1232.9 (8% of the passes) gets two (hop of 96 px from x 1350-1352, lands
x 1446-1448). For a Mario at +119 the one-decision hop starts at x 1352-1364; at +125 6 px later; the last possible
take-off is still before the edge up to +130.

## What it costs (the new risk), and the balance
The hop can also be spoiled: a random A press while Mario runs towards the pit starts a hop too early. From
x 1293-1348 it comes down in the pit or behind the zone (about 4.7 decisions x 2.1%), and a random action without A
at the one decision of the press means no hop (2.9%). Together about 13% of the arrivals, against about 16% for the
cut full jump alone (5-6 decisions x 2.9%) plus the Marios whose random hop before x 1272 lands with A held.
From the recorded random actions of step 9 I expected: games 3, 9, 25 pass pit 2 now (their random action falls on
the run), games 2 and 27 are lost there (random A at x 1331 and x 1317).

## Result of the trial
2379.77, 17 flags. Exactly those five games changed: 3: 1428 -> flag, 9: 1432 -> 1816, 25: 1435 -> 1525,
2: flag -> 1415, 27: 1802 -> 1434. Pit 2: 2 lost of 23 (3 of 22 before). All 23 hops started at x 1352-1366
(one with two decisions at x 1352), all next jumps at x 1429-1454, the Koopa take-offs are unchanged.

## Check on recorded pictures (forward() on the decisions of calls 0-13)
Networks 15 and 16 differ in 1926 of 133533 recorded decisions, all on scroll 1152-1246 (the old hold zone is run
now, the new zone is A on 1231-1245).

This is the last step. What remains lost are random actions inside the three remaining long jumps and at the start.
