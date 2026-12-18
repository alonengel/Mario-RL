# Step 6 - design 6 = design 5 + pre-hop under the four low blocks before the last Goomba pair

Step 5 scored 2994.3 with 25 of 30 finishes. The pre-hop before the double pair did its job: episodes 11 and 24 got
their forced random A in mid-air and finished; the 23 earlier finishes stayed.

## The 5 deaths left
- episodes 2, 9 (x 2754/2756): forced random A at x 2712 / 2714 under the four blocks at x 2688-2751 while the last
  Goomba pair is 3-5 cells ahead. Step 5's low-ceiling release turned the bumped jump into a 1-decision hop, as
  intended, but that only moved the landing from "20 px in front of the Goomba" to "touching down just as it arrives".
- episodes 5, 15 (3-wide pit), 13 (pit 3): forced release on the take-off decision or right after it.

## Where a forced hop is lethal before the last pair (from the recorded positions)
With the pair's first Goomba reaching "2 cells ahead" when Mario is at x 2728-2735, a hop that starts at x0 lands
(bumped: 35 px, not bumped: 40 px later) with the Goomba about 2736 - 1.29*x0' px ahead; worked out for both hop
types the landing is "in front, no time to jump" for x0 between about 2695 and 2716, harmless before (lands with
45+ px to spare) and after (comes down on it = stomp). That is 3 decisions, again roughly 7 % of all games.

## Change: PRE-HOP 3 (22 units)
- press (gate GJ, ground row): Mario stands under the first of exactly four low blocks in a row (block above him and
  in columns +1, +2, +3; none in -1 and +4). On the recorded maps of calls 004 and 005 this is true only for
  x 2681-2695; the first such map is at x 2681-2686 in every game.
- hold (gate AH, row 9, same block pattern): on the next decision, still under the first block, keep A down. The
  jump then bumps and is down after 5 decisions (35 px, measured: 21 such jumps), i.e. at x 2716-2721, one decision
  before the usual press at the pair (x 2728-2735). With a plain 1-decision hop (42 px) the games whose maps fall on
  x 2686 would have landed exactly on their press decision and pressed one decision late.
- the low-ceiling release of step 5 now needs a block above the column behind Mario as well (inside a ceiling at
  least 3 wide), so that it does not cancel this hold under the first block.
So Mario is in the air from x ~2683 to ~2718 and the forced A does nothing there. Everything after is unchanged in
time; if the hop starts late (press replaced by a forced action, or he lands under the blocks only later), the
second decision is not held and he lands with about 26-28 px to the Goomba, still enough for the normal jump.

Units: 507 of 512. Checked with forward() against the boolean reference: 0 disagreements on recorded maps of calls
004 and 005 and on 140,000 made-up maps. On the recorded maps of step 5 the new network differs in 53 decisions:
52 pre-hop presses at x 2681-2693 and one hold. I went through the forced actions of all games between x 2672 and
2745: the press at the pair stays on the same decision for all 25 games that finish.

## What I expect
Episodes 2 and 9 should now get past the last pair (their forced A falls into the hop) and, with only one pipe and
the final staircase left, finish: 27 of 30, about 3020. The three pit deaths stay; they are forced releases on the
one decision that matters and I have no rule against that.
