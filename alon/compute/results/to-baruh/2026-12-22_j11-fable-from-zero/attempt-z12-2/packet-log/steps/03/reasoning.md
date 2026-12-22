# Step 3 - use the blocks, run over groups in the open, press only after standing

Built by `work/build2.py okg2=1 ledge2=1 blk=1 sky=1`; checked with `work/check2.py` (0 failures) and with
`work/replay.py` (the builder with the step-2 options still reproduces every recorded action of step 2, so the
refactoring changed nothing by accident). Nothing was fitted: each rule below comes from reading the traces, and the
places where a rule changes a decision on recorded maps were listed to confirm they are the intended ones.
Two scoring trials (calls 002, 003) were used to see what the new rules do in the game.

## What step 2 showed (2499.3, 17 of 30 at the flag)
The staircase pit was solved; 11 of the 13 remaining deaths were Goombas, always the same three places:
* x about 1805: two Goombas arrive while Mario is under a "?" block. He jumps when they are 2 cells away, bumps his
  head on the block, comes down between them. Whether he lands on the second Goomba or just before it is luck.
* x about 2005: two pairs of Goombas 40 px apart. A full walking jump (84 px) over the first pair comes down on or
  just before the third Goomba. Again luck.
* x about 1520: the running jump over the 3-cell pit lands right before two Goombas (not addressed here).
One game died after standing on a single block with A still held from the jump that took him there: "same row one
decision ago" was true although he had been in the air, so the press was not a new one and he walked off the block.

## Changes
1. **Press only after standing (okg2).** A may start a jump only if Mario has solid below now *and* had solid below
   one decision ago (conv 1: three detectors for the older map, one per column shift; conv 3: AND with "stands
   now"). On the decision of arriving on any platform A is therefore released, and the next press is a real one.
2. **Single floating block: walk off (ledge2).** The "end of platform" jump now needs solid below-left or two cells
   below Mario, so pipes, stairs and rows of blocks still give it, a lone block does not.
3. **Get onto the block instead of meeting the enemy under it (blk).** On the ground (row 10): block 3 rows up, 2 or
   3 columns ahead, nothing above Mario or one column ahead, and an enemy 3-5 columns ahead in his row -> jump now.
   From that distance he reaches the side of the block high enough to be stopped by it instead of bumping his head,
   rises over it and lands on top; the enemies pass underneath. (Linear 6: one 3-way AND per Mario column, block
   position and enemy position.)
4. **Run over groups under open sky (sky).** On the ground, enemy 2-5 columns ahead, no solid 3 rows up within 5
   columns and no pit in view: hold B, and jump already when the enemy is 3 columns ahead. With one or two decisions
   of B the jump is a running jump (143 px instead of 84), long enough to clear both pairs. Under blocks or near
   pits nothing changes (a running jump would bump, or outrun what the map shows of the pits).

## Trials
* 002 (changes 1-3): 2513.5. The "?" block deaths disappeared (0 instead of 3), but 10 games then died at the
  double pair: the walking jump came down one cell before the third Goomba.
* 003 (changes 1-4, this network): 2758.9, 22 of 30 at the flag. The running jump passes all of them.

## Expectation
Same network as trial 003, the game is deterministic for fixed weights, so 2758.9. Remaining deaths in that trial:
2 at the Goombas after the 3-cell pit, 3 after a random jump from a block, 1 each at the stair pit, the pipe valley
and the first pit.
