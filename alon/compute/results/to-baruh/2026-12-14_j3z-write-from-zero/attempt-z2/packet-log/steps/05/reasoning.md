# Step 5 - design 5 = design 4 + pre-hop before the double Goomba pair + "do not hold under a wide low ceiling"

Step 4 scored 2917.7 with 23 of 30 finishes. Both additions did what they were written for: the 21 earlier finishes
stayed, and the bounce press rescued episodes 0 and 4 (they then finished).

## The 7 deaths left
- episodes 11, 24: forced random A at x 1898 / 1899, when the first Goomba pair is 4-5 cells ahead. From there no
  jump length works: the held jump comes down on the pair's second Goomba, the fixed stomp bounce then drops Mario
  within one decision of the next pair (too late even for the bounce press).
- episodes 2, 9: forced random A at x 2712 / 2714 under the four blocks at x 2688-2751 with the last pair 3-5 cells
  ahead. My enemy hold kept A down, he hit his head on the 2nd decision and was down again after 5 decisions,
  right in front of the pair.
- episodes 5, 15 (3-wide pit) and 13 (pit 3): forced release on the take-off decision or the one after. No rule helps.

## Measured in the step-4 trace
- Random hops near x 1856 and 1875 (pair 7+ cells away) are harmless: a 1-decision hop, down 6 decisions later, the
  usual press at x 1924-1933 follows. Random hops from x 1889, 1898, 1899 give the fatal sequence. On the ground
  from about x 1906 on a random hop is fine again (the held jump then lands between the two pairs).
  So the lethal stretch is x 1882-1905, about 3 decisions = roughly 7 % of all games.
- A 1-decision hop passes under a low block without bumping (6 decisions in the air); a held jump under a block
  bumps and is down after 5.

## Changes
1. PRE-HOP 2 (11 units, gate GJ, ground row): start a 1-decision hop at the place 4 columns before the double pair,
   recognised by its blocks: a block 3 rows up in the next column but not above me and not in the column after,
   and bricks 7 rows up in columns +4, +5 and +6. On all recorded maps of calls 001 and 004 this pattern is true only
   for x 1864-1880 (2 maps per game). The hop starts at x 1864-1870 and is down at x 1906-1912, before the usual press
   (earliest seen: x 1924), so the timing of everything after it is unchanged (a jump does not change the horizontal
   speed), but Mario is in the air exactly during the lethal stretch, where a forced A does nothing. No hold rule
   extends it: at its first air decision the pair is still 6-7 cells away in every recorded game.
2. LOW CEILING (11 units, gate AH, Mario row 9, output weight -50): rising, solid 2 rows above me and 2 rows above the
   next column -> release. Under a ceiling at least two blocks wide a held jump only bumps; the 1-decision hop stays
   under the blocks and is in the air one decision longer, which is what decides between landing in front of an
   enemy and landing on it. Single blocks are excluded on purpose: under the single brick at x 1504 the planned jump
   slips past the brick in 20 of 20 games and must not be cut.
To make room, the pit-press units now exist only for rows 6 and 10 (the only rows from which a pit is jumped).

Units: 485 of 512. Checked with forward() against the boolean reference: 0 disagreements on recorded maps of calls
003 and 004 and on 140,000 made-up maps. On the recorded maps of step 4 the new network differs in 59 decisions:
57 pre-hop presses near x 1870 and the two releases under the ceiling in episodes 2 and 9.
I went through the forced actions of every game between x 1850 and 1940: with the pre-hop, the usual press at the
pair stays on the same decision in all of them.

## What I expect
Episodes 11 and 24 should now pass x 2012 (their forced A falls into the hop); whether they finish depends on the rest
of their games. Episodes 2 and 9 are about a coin flip (he comes down at almost the same moment the Goomba arrives).
Episode 4 changes too (its forced A at x 1889 no longer starts the jump it survived by luck), small risk.
Guess: 24-26 finishes, about 2960-3040.
