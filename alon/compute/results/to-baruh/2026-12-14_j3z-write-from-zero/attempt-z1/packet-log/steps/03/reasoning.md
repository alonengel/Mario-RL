# Step 3 — when may A be pressed? (step 2 got this wrong)

Step 2 scored 1960 (step 1: 2222). Reading the 18 deaths of call 002:

| where | games | what happened |
|---|---|---|
| x 690-698 and x 722 (pipes 2-3) | 10 | (a) 4x a hop started from the right edge of pipe 2 (my in-air enemy rule fired while he still stood on the edge), landing in front of the Goomba. (b) In all 10 the jump after landing did not start: on the first look after a fall he is shown on the ground row but is often still a few px in the air; pressing A there is "A pressed in the air", which blocks the jump as long as A stays down. 4 of them stood 51 decisions at the wall of pipe 3 until the Goomba came back. |
| x 2472 (stairs pit) | 3 | my "hole 1-2 columns ahead -> hold A" rule fired above the top of the stairs, stretched the hop, he came down on the last pixels before the hole, again with A pressed in the air. |
| others | 5 | a pair under bricks, a stomp-bounce into the third Goomba, landing between two Goombas, random release over the pit, the first Goomba with random actions. |

What worked: the Goomba pairs at x 2010 (7 deaths in step 1, 1 now), thanks to letting A go earlier.

Step 1 had the forced decision without A after landing, and that was right: the look where he first has solid under
him is the one where he may still be airborne; one decision later he has certainly landed. I removed it for the wrong
reason. This step puts it back and makes the rule for A in the air strict.

## Rules for A
- **LANDED** (-100) = ReLU(air_prev - air): the first look with solid under him after a look without -> no A.
- **NOTASC** (-100) = ReLU(V + 1 + 60*(airv - 1)), V = 4*row3 - 2*row2 - row1 - row0 (rows read linearly from the
  feet maps of the 4 frames; V < 0 exactly when the last change of his row within 3 decisions was upward).
  Clearly in the air (nothing solid under him nor down-left) and not rising -> no A. So A is only held while he rises,
  is released at the top of every jump, and stays released during every fall. A full jump keeps A until decision 7
  (the top is at frame 27-28), so no height is lost. Standing on an edge with the centre past it is exempt
  (solid down-left), which keeps the last-chance jump at a pit edge.
- Enemy rule in the air (EN_A) now needs "clearly in the air", so it cannot start a hop from a pipe edge.

## Pits
- PG (take-off on the 2nd look, 3-9 px before the edge) as in step 2, but only with solid under him.
- PA_over: no solid under his cell and no ground row in his column -> hold / last-chance jump.
- PA_ahead: hole 1-2 columns ahead while in the air **only in rows 6-10** (jumps from ground level). Above the
  stairs plateau (rows 5 and higher) nothing holds A, so the hop ends on the plateau and the pit jump starts there.

## Enemies
- As step 2 (ground: 1-2 columns, 3 columns when no bricks overhead; in the air hold while an enemy is 2-4 columns
  ahead), plus the step-1 behaviour for the tall pipes, which never failed there (26 of 26): standing 4+ rows above an
  enemy, jump when it is 0-5 columns ahead; in the air 5+ rows above an enemy, hold while it is 0-5 columns ahead.

## Check
`work/check3.py`: forward() equals the plain-numpy rules on the 28544 recorded stacks of calls 000-002 (max
difference 0); 498 of 512 Linear units used. `work/whatif.py ... check3` on the recorded failures: no jump on the
edge of pipe 2 (game 5 step 104), no A at the first look after landing and JUMP at the second (game 1 steps 115-116),
no A above the stairs plateau (game 3 steps 379-383).

## Expectation
The 13 deaths of the first two rows should mostly go, the pairs should stay solved. Guess: 2500-2900.
