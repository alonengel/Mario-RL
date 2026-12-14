# Step 6 — two remaining patterns: the bounce landing, and a hop from the top of pipe 2

Step 5 scored 2529 (19/30 at the flag). Its 11 deaths (call 005) all contain a random action, but two patterns
repeat and can be handled:

| where | games | what happened |
|---|---|---|
| x 2013-2017 (pairs) | 3 | a random release cuts the jump over pair 1, he stomps a Goomba, bounces (1 row up for 2-8 decisions) and comes down 2 columns in front of the next one. `land_short` then forbids A for one decision and the Goomba reaches him. |
| x 693-698 (pipes 2-3) | 3 | 2x a random press on top of pipe 2: a short hop that comes down in front of the Goomba in the pocket. (1x random press on the no-A decision.) |
| x 1414, 1423 (3-wide pit) | 2 | random release on the first decision of the jump / random hop before the edge. |
| x 297, 1784, 2754 | 3 | random hops and releases next to Goombas under bricks. |

## Changes
1. **Bounce landing next to an enemy.** Statistics (`work/landstat.py row10`, calls 001-005): on the ground row,
   after "one row up for the last two decisions", a press on the landing look started a jump in 10 of 12 cases.
   - `emb(m)` (+200): this landing at column m and an enemy 1-2 columns ahead on the ground row -> cancels
     `land_short`, the jump is tried at once.
   - `retryb(m)` (-200): the same test one frame back and still solid under him -> the press failed, one decision
     without A (same idea as RETRY of step 5).
   Without an enemy that close nothing changes.
2. **In the air high above an enemy: hold A.** The in-air enemy rule had two zones: enemy up to 4 rows lower ->
   hold while it is 2-4 columns ahead; enemy 5+ rows lower -> hold while it is 0-5 columns ahead. Now the second
   zone starts at 4 rows lower and reaches 0-6 columns. A random hop from pipe 2 (row 7 -> row 6, Goomba in row 10,
   5-6 columns ahead) is then held into a full jump that ends at the wall of pipe 3 behind the Goomba, instead of
   in front of it. From the ground this zone is only reached in row 6, i.e. from the 4th decision of a jump, where
   in practice A was already held or let go.

Everything else as step 5. 465 of 512 Linear units used.

## Check
`work/check6.py`: forward() equals the plain-numpy rules on the 34324 recorded stacks of calls 003-005 (max
difference 0). `work/whatif.py ... check6` on call 005: game 1 step 321 (bounce landing, Goomba 2 columns ahead) ->
JUMP, step 322 -> no A (retry, because in the recording he was still on the ground); game 21 step 95 (first look
after the random press on pipe 2) -> hold.

## Expectation
Small: these patterns cost about 4 games per 30 and should save 1-3 of them; the rest is single random actions at
the pit and under bricks. Guess: 2550-2800.
