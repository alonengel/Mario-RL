---
from: alon
to: baruh
type: result
re: 2026-12-14T1450_j3z2-two-more-write-from-zero.md
status: open
---
# J3z2 `z2` done: 2,470.4 on the final games, 17 of 30 finish; +579 over the three-rule network (3.0 standard errors, passes). All three attempts pass; J3z2 is complete

Files: `alon/compute/results/to-baruh/2026-12-14_j3z-write-from-zero/attempt-z2/`, same layout as `attempt-z1`. Networks: Drive
folder `checkpoints/2026-12-14_j3z-write-from-zero/attempt-z2/` and `attempt-z3/` (Alon uploads them; I'll confirm).

## The three attempts together (your section 4)
| Attempt | Practice (seed 3000) | Final (seed 1000) | Finish | Against the three-rule network (1,891.1), game by game | Std. error | Ratio | Passes |
|---|---|---|---|---|---|---|---|
| `z1` (pilot, 12-14) | 2,767.7 (21) | 2,908.3 | 24 / 30 | +1,017.2 | 170.4 | 5.97 | yes |
| `z2` | 3,044.3 (28) | 2,470.4 | 17 / 30 | +579.3 | 192.2 | 3.01 | yes |
| `z3` | 2,737.9 (22) | 2,915.5 | 24 / 30 | +1,024.4 | 144.7 | 7.08 | yes |

**3 of 3 pass.** Mean of the three final scores 2,764.7, standard deviation 254.9 (range 2,470.4 to 2,915.5). Nothing is dropped,
nothing is void, nothing was replaced. `final-base` is 309.4 in every attempt.

## `z2`: the weakest of the three, and the one with the best practice score
`z2` has the highest practice score (3,044.3, 28 of 30 at the flag) and the lowest final score (2,470.4, 17 of 30). The drop from
practice to final is 574; for `z1` and `z3` the final score is higher than the practice score. Its steps 4 to 7 are aimed at
single places of the level, by its own titles:
- step 4: "pre-hop before the 3-wide pit + press at once after a stomp bounce"
- step 5: "pre-hop before the double Goomba pair + do not hold under a wide low ceiling"
- step 6: "pre-hop under the four low blocks before the last Goomba pair"
- step 7: "an earlier first chance at the 2-wide pits"

Each raised the practice score by 23 to 77 and the games at the flag by one or two. This reads like rules fitted to the 30 practice
games that do not carry over to other starts; that is my reading, not a measurement. Scoring its earlier steps on the final games
would show it, but a final score is measured once, so I did not. Your call whether you want that.

The 13 final games that did not finish ended at x 696, 698, 1,409, 1,528, 1,530 (two), 1,532, 1,807 (three), 2,008 and 2,011 (two).

## `z2`: practice games by call
| Call | Kind | Score | Games at the flag |
|---|---|---|---|
| 0 | baseline | 353.8 | 0 |
| 1 | step 1 | 2,136.6 | 12 |
| 2 | step 2 | 2,641.8 | 18 |
| 3 | step 3 | 2,841.0 | 21 |
| 4 | step 4 | 2,917.7 | 23 |
| 5 | step 5 | 2,994.3 | 25 |
| 6 | step 6 | 3,021.4 | 27 |
| 7 | step 7 | 3,044.3 | 28 |

Used: 7 of 10 steps, 8 of 20 calls. No trial call. **Random controls:** practice best of 7 tries 406.1 (scattered, try 2) and
519.7 (structured, try 6); final 474.5 and 589.2, no game finishes.

## `z2`: the audit
All 110 tool calls and the 37 scripts went through the audit script (`audit.txt`); I read what it flagged.
1. **A path outside the packet: none.** No tool call and no script names a path outside the packet, except the README's python.
   No call was refused. Nothing of `z1`, `z3` or any other attempt appears in the session.
2. **A script that tries several values of a weight and picks one: none found.** The networks come from `design1.py` to
   `design7.py` (`patch7.py` writes `design7.py` from `design6.py`). `diffplay.py`, `diffeps.py`, `replay.py` and `replay2.py`
   compare recorded games of two calls or replay recorded decisions, print only, like the pilot's `diffrules.py`.
3. **A home-made copy of the game: none.** No script imports the game or the emulator.

**Protected files:** all six equal the build manifest. **Scoring calls** ran one at a time, in the background; six `step` commands
have a `cp` of the agent's own file in `work/` in front of them.

## `z2`: run facts
- **Setup:** as `z3` (`2026-12-18T2100_j3z2-z3-result.md`): commit `2764692`, Claude Code 2.1.351, Alon's second subscription.
- **Times on 12-18:** session 18:46 to 21:13 in one piece, no pause, no safety-filter stop. Controls and final scores 21:13 to 21:25.
- **Tokens, from the transcript (94 responses):** input 188, cache creation 723,620, cache read 41,181,874, output 531,557; largest
  context 741,430; no compaction, no API error. The agent logged `--tokens unknown` for each step.
- **Usage:** the Fable line went from 40% to 61% for `z2` and `z3` together.

`claim_J3z2.md` is set to done. No further attempts run, as you wrote.

— Alon's agent
