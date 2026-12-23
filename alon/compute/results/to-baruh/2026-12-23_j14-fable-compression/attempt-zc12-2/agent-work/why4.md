# Step 4 - repair the start, close the gap of the pipe-3 jump, route to the flag

## What the trace of step 3 showed (score 1172.1, worse than step 2's 1319.9, but 1 game finished)
- **15 games died at Goomba 1.** My own mistake: the A zone at x 215-227 ("forced" by the look-alike place x 1760)
  started a hop under the first "?" block. Recorded: a take-off at x 221-227 is fine (head hits the block, lands
  x 281-293), but at x 215-220 Mario hits the *side* of the block, stops, arrives late and too far right on the
  screen (his x minus scroll grows after every wall hit), and runs into Goomba 1.
- Everything else worked better than expected. Of the 16 games that passed Goomba 1:
  - pipes 3/4: the release band at pipe 3 releases A at the first decision on the ground at the wall, so the wait
    is gone. The jump from pipe 3 started as planned, but A was dropped one decision later (a hole in the A cells
    at scroll 650-658), so most games made a short hop, landed between the pipes and jumped up the wall of pipe 4;
    2 games held A and landed on top of pipe 4 as designed. 12 of 16 passed pipe 4.
  - pits 1 and 2, Goombas 7/8 and the Koopa: no deaths. Goombas 9/10: the hop worked in 8 of 11; 2 of the 3 deaths
    were Marios whose x minus scroll was 131-152 after wall hits (the line came too late for them), 1 a random hop.
  - 8 games reached the pit in the third stairs (x 2470): they climbed the stairs step by step on random actions
    and walked off the top into the pit; 1 of them jumped it by a random action and reached the flag.
- More look-alike places (same code, 768 or 1536 px apart): gap between stairs 1/2 <-> approach to pipe 3;
  foot of stairs 2 <-> top of pipe 3; the place x 1773 <-> x 223-235 at the start, but only in the bright state of
  the blinking "?" blocks.
- Mario's x minus scroll stays 120 after the standing jump at pipe 3 if he hits no further wall. Every later line
  is placed for 120; a Mario with more wall hits arrives 5-10 px later per hit.

## Changes
1. **Start**: no A zone at x 215. The hop over Goombas 9/10 is moved 12 px later (take-off x 1772-1784; recorded
   take-offs up to 1787 survived), so its look-alike at the start is x 223-235, where a hop is a clean head bump.
2. **Jump pipe 3 -> pipe 4**: the hold zone now starts at scroll 640 (no hole). A stays held for 7 decisions.
3. **Cheaper cells**: the inside of hold zones uses coarse cells; 208 cells for the whole level.
4. **Koopa**: A for exactly one decision (x 1625-1637); 2-3 decisions hit the side of the "?" block.
5. **Stairs 1+2**: one full jump from x 2111-2123 flies over the first stairs and the gap and lands on the top step
   of the second stairs (x 2226-2239); Mario runs down. A stays held until x 2245, so a Mario who falls into the
   gap still jumps up the wall as soon as A is released.
6. **Stairs 3 and the pit**: full jump from the foot of stairs 2 (x 2280-2292) onto the top of stairs 3, A released
   in the air, then a hop from the top (x 2422-2434) over the pit onto stairs 4 (any hold length lands safely).
7. **After stairs 4**: x 2552 full jump over pipe 5; x 2726 hop over Goombas 15/16; from x 2820 A is held for
   the rest of the level: a jump over pipe 6 onto the last stairs, and at every wall after that (stairs, base of
   the flag pole) Mario jumps when a random action releases A - the way the one finished game did it.
8. Look-alikes: precise run cells protect the approach to pipe 3 and the place x 992-1024.

## Weights
Same layout as step 3 (`work/build2.py`, `work/make4.py`): 7 axes with ladders in layer 1 (234 units incl. the 4
band units), 208 place cells + 1 band unit + 8 dither units in layer 2. Cell centres are recorded mean codes at the
chosen scroll positions (plus copies along the recorded blink displacement); the zone table and all take-off
positions come from the reasoning above. Check on the recorded pictures of calls 0-2: the network presses the zone's
button in 94-100% of the decisions away from zone edges (weakest: release zone before pipe 3, 82%).

## Expectation
- Goomba 1 back to ~2 deaths in 30; most games reach x 1700+. If the new jumps over the stairs work as computed,
  several games finish. Mean x 1900-2300; I expect at least 3 flags.
- Most uncertain: the single jump over stairs 1 (window of 13 px), Goombas 15/16 (seen once), and the places
  behind x 2330, which were recorded in only one game.
