# Step 4 — landing next to an enemy; drop the "bricks overhead" rule

Step 3 scored 2227 (step 1: 2222, step 2: 1961). The A-button rules of step 3 worked: no more blocked jumps at walls,
no hop from the edge of pipe 2. The 21 deaths of call 003:

| where | games | what happened |
|---|---|---|
| x 2010 (two Goomba pairs) | 9 | the jump over pair 1 is a full one (the 3rd Goomba enters "2-4 columns ahead" just as the 2nd leaves it) and comes down 1-2 columns in front of the 3rd; LANDED takes one decision; dead. Step 2 landed in the same place and 11 of 12 survived because it jumped at once: after a long jump the first look on the ground row is after the touchdown. |
| x 1505-1530, 1805, 2750 (Goombas under bricks) | 5 | my step-2 rule "under bricks wait until the enemy is 2 columns ahead" (3 of them; 2 were random jumps). The recorded hops under bricks last 5 decisions = 47 px relative to a Goomba, not the 40 I assumed: started at 3 columns (40-63 px) the hop comes down ON the first Goomba (stomp); started at 2 columns it passes the first and lands in front of the second. Step 1 had no such rule and lost nobody at these places (26 passes). |
| x 1410-1423 (3-wide pit) | 3 | all random: a release on the 3rd decision of the jump, and two random hops 39-46 px before the edge. |
| x 695, 2472 | 3 | random presses at the worst moment (on the forced no-A decision). |

## Changes
1. **Remove the bricks-overhead exception**: on the ground, an enemy on his row 1-3 columns ahead -> jump (as step 1).
2. **Emergency jump after landing** (new units, ground row 10 only):
   - EM1(m) = ReLU(20*feet[10,m] + 20*air_prev - 20*air - 40 + enemy[10,m+1] + enemy[10,m+2]), weight **+200**:
     first look on the ground after a fall *and* an enemy 1-2 columns ahead -> cancels LANDED (-100): press at once.
     With the enemy 3 columns ahead nothing changes (waiting one decision is safe there).
   - EM2(m) = the same test on the previous frame (feet_prev, air_prev2, air_prev, enemy_prev) and still solid under
     him now, weight **-200**: the emergency press was made a decision ago and he is still on the ground, so it came
     before the touchdown and A is blocked -> one decision without A; the jump follows on the next one. If the
     emergency jump did start he is in the air now and EM2 is off.
   So after a long jump he jumps immediately (the step-2 behaviour that solved the pairs), and a press that came too
   early can no longer lock A (the step-2 failure).
3. The per-position enemy units now exist for columns 2-13 only (Mario was never outside 3-13 in 40000 recorded
   decisions); this frees units for EM1/EM2. 418 of 512 Linear units used.

Everything else is step 3 (LANDED, NOTASC, wall rules, pit rules, enemy zones in the air).

## Check
`work/check4.py`: forward() equals the plain-numpy rules on the 30374 recorded stacks of calls 001-003 (max difference
0). `work/whatif.py ... check4`: game 3 of call 003, step 308 (landing 1 column before the 3rd Goomba) -> JUMP, step
309 -> no A (EM2, because in the recording he was still on the ground); game 14 step 234 -> JUMP at 3 columns under
the brick.

## Expectation
The pairs should go back to the step-2 rate (1 death in 12), the brick places to the step-1 rate (0-1 death).
What stays: the 3-wide pit with random actions (about 2 per 30 games) and a few random hops. Guess: 2600-2900.
