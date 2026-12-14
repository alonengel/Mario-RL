# Step 2 — fix the four ways step 1 died

Step 1 scored 2222 (13/30 at the flag). I read the 17 deaths in the trace of call 001:

| where | games | what happened |
|---|---|---|
| x 2010 (two Goomba pairs) | 7 | a full jump over pair 1 comes down 0-1 cells in front of the third Goomba; the forced "LANDED" decision without A is exactly when it walks into him. The 13 winners did the same and survived by one decision. |
| x 696 (Goomba between pipes 2-3) | 4 | hop from the top of pipe 2 (Goomba 5 columns ahead -> jump, 6 columns -> let go), lands in front of the Goomba, same forced decision. |
| x 1410 (3-wide pit) | 4 | 2x: jump started 10-16 px before the edge and a random action released A on the next decision -> short hop into the hole. 2x: random hop 41 px before the edge, lands on the edge; A had been pressed again during the fall, so the jump at the edge could not start. |
| x 2750 (Goombas under bricks) | 1 | jump under low bricks hits them, comes down in front of the Goomba. |
| x 297 | 1 | A pressed during the fall + random press on landing: A stayed down, no jump at the Goomba. |

Common cause of most: (a) the rules pressed A while falling, (b) one decision was always lost after landing.

## Changes (all rules are still thresholds on 0/1 map features; no value was tried on games)
1. **FALLING** (weight -100): ReLU(row_now - row_prev + 13*(airv - 1)), rows read linearly from the feet maps of the
   two newest frames. "Clearly in the air (no solid under him nor down-left) and a row lower than a decision ago" ->
   never press A. So A is released during every fall, and a jump can start on the very first decision on the ground.
   The down-left exception keeps the last-chance jump when he stands on a pit edge with his centre past it.
2. **LANDED** now only fires when the fall was *not* seen one decision earlier (landing onto a step/pipe top while
   rising, or a fall of less than a row): landed1 = ReLU(10*(air_prev - air) - 9 - (row_prev - row_prev2)),
   landed2 = ReLU(air_prev - air - airv_prev). In those cases A may still be down and one decision without A is needed.
   After a normal fall there is no lost decision any more.
3. **Pit, late take-off**: PG(m, m2) = the ground is missing right of Mario's column in the newest frame *and* in the
   frame before -> jump on the 2nd look, 3-9 px before the edge instead of 10-16. A hop cut short by a random action
   then still clears a 2-wide pit, and the 3-wide pit has one dangerous decision instead of two. PA(m) = no solid
   under his cell and the hole is under him or 1-2 columns ahead: hold A / last-chance jump at the edge.
4. **Enemies, on the ground** EN_G(y, m): same row 1-2 columns ahead always; 3 columns ahead only when there are no
   bricks 3 rows up over the next 3 columns. Under bricks a jump lasts about 4 decisions and covers about 40 px
   relative to a Goomba, so it must start at 2 columns to come down on it instead of in front of it.
   Enemy lower than him (he is on a pipe): 0-3 columns ahead (was 0-5: at 5 it made the hop off pipe 2).
5. **Enemies, in the air** EN_A(y, m): hold A while an enemy at his row or lower is 2-4 columns ahead, let go when
   the enemies are only 0-1 columns ahead (already passing under him; from any height he stays up about 5 more
   decisions = 45 px relative, enough to clear them) or 5+ columns ahead. In step 1 he held A as long as any enemy
   was within 5 columns, which made every jump over pair 1 a full one that ends at the third Goomba; now he lets go
   about 2 decisions earlier and lands 2-3 columns in front of it, with a jump available at once.

## Check
`work/check2.py`: forward() equals the plain-numpy rules on all 18875 recorded stacks of calls 000 and 001 (max
difference 0). `work/whatif.py` on the recorded deaths shows the intended decisions (e.g. game 8: no A during the
fall at step 218, JUMP at the edge at step 219; game 1: let go at step 304, JUMP at step 311; game 21: no jump at 3
columns under the bricks).

## Expectation
Most of the 11 landing deaths and the 2 edge deaths should go; the random-release deaths at the 3-wide pit stay
possible (about 1 in 40 passes). New risk: shorter jumps over Goombas. Guess: 2500-2900, 18-24 of 30 at the flag.
