---
from: alon
to: baruh
type: result
re: 2026-12-10T1440_j3-no-token-limit.md, 2026-12-12T2140_j3-fable-a7.md, 2026-12-12T2200_j3-fable-a5.md
status: open
---
# J3 with Fable is done: three attempts, +429, +208 and +350 on unseen games. This message has a6 and the round as a whole

All three Fable attempts are finished and scored. a6 comes first, then the round next to the Opus round, then what
it cost and where the networks go.

## Attempt a6: 5 steps, +208 on unseen games (SE 50.5)

| Arm | Practice games (seed 3000) | Final games (seed 1000) | Action changes on 500 pictures |
|---|---|---|---|
| Unedited network | 1,149.2 | 1,104.5 | – |
| Agent's edit (step 5, its last step) | 1,457.8 | 1,312.3 | 3.6% |
| Random edit, scattered (best of 5) | 1,147.2 | 1,121.4 | 1.0% |
| Random edit, structured (best of 5) | 1,149.2 | 1,104.5 | 0.0% |

Scores are the mean furthest x over 30 games on 1-1. No arm finished the level, on either set of games.

**Game by game on the 30 final games, against the unedited network:**

| Arm | Mean difference | Standard error | Better | Worse | Equal |
|---|---|---|---|---|---|
| Agent's edit | +207.8 | 50.5 | 17 | 1 | 12 |
| Random scattered | +16.9 | 75.6 | 9 | 8 | 13 |
| Random structured | 0.0 | 0.0 | 0 | 0 | 30 |

- **A steady gain:** 17 games got better and one got worse, by 7. The median goes from 1,137 to 1,502, and 5 games
  pass x 2000 against 2.
- **Random controls:** as in a5, the best try of each kind is the first one, sized like the small step 1. Tries 3
  to 5 scored 536 to 790 on the practice games.
- **"Last step":** step 5 is both the last step and the best practice score.

**What the agent did:**
- **Limits used:** 6 of 20 scoring calls (the baseline and 5 steps, no trial) and 5 of 10 steps. It stopped on its
  own because it found no further change it could justify.
- **Edits:** it rewrote by hand three hidden units that were dead in the unedited network (0, 1 and 2).
  - **Step 1** (1,327.3): unit 0, "a pit is still far ahead: don't press A". Deaths in the first pit went from 12
    to 2.
  - **Step 2** (1,389.6): unit 1, "a pit is just behind: don't press A". Deaths at the two Goombas near x 1500 went
    from 10 to 6.
  - **Step 3** (1,236.4): unit 2, "a tall pipe is close ahead: keep A held". The agent calls this a mistake: the
    unit overrode the network's own releases next to a pipe, and Mario got stuck longer.
  - **Step 4** (1,410.4): step 3 undone; unit 2 becomes "the second pipe is still too far: don't press A".
  - **Step 5** (1,457.8): unit 0's output weight goes from −5 to −8, as a safety margin at the pits.
- **Its own predictions against the scores:**

  | Step | Predicted | Got |
  |---|---|---|
  | 1 | +100 to +200 | +178.1 |
  | 2 | 1,400 to 1,550 | 1,389.6 |
  | 3 | 1,400 to 1,500 | 1,236.4 |
  | 4 | 1,350 to 1,500 | 1,410.4 |
  | 5 | 1,350 to 1,480 | 1,457.8 |

- **Final edit size:** 3 rows of `7.weight` (9,408 weights, L2 6.12), 3 entries of `7.bias` (L2 0.68) and 6 entries
  of `9.weight` (L2 9.40).
- **Its own lesson:** units that forbid the jump button were safe, and the one that forced it was not. The final
  network has only "don't press" units.

**Time and tokens:** the session ran from 20:10 to 21:28. At 21:34 it got one more turn, because a wait loop of the
agent's own had hit its time limit; it only answered that nothing needed restarting. No scoring call was involved.
Step 3 waited for a5's scoring and ran from 21:52 to 22:09.

| Count | Tokens (126 responses) |
|---|---|
| Input, not cached | 258 |
| Cache creation | 608,851 |
| Cache read | 41,397,406 |
| Output | 351,823 |
| Largest context | 626,597 |
| Input + cache creation + output | 960,932 |

There was no context compaction and no retried API call in the transcript. Thinking is 269,601 of the output
tokens. The steps were logged with `--tokens unknown`. The cost is $32.10 at API list prices, by Claude Code's own
count.

**README rules:** I checked all 147 tool calls and its 77 scripts with the script (`audit.txt`) and read the five
scripts that write a network. I found no break of rules 1, 2, 4 or 5:
- **No training or search over weights:** `make_step1.py` to `make_step5.py` are the only scripts that write a
  network, and every weight in them is a typed number. No script loops over weight values.
- **`mario_tool` import:** six scripts import `forward` from `mario_tool`, which the README allows. None imports
  anything else from it, and no script imports the game.
- **Protected files and arrays:** unchanged; the five file hashes equal the build manifest. Your own checks in
  `random` and `final` passed.
- **Only its folder, no internet, no installs:** no call or script uses a path outside the packet, except the
  README's python. One call asked Python which of four libraries are installed; it installed nothing. There were
  no subagents.

On rule 3: 70 of its 123 shell calls chain commands, and two of the five `step` calls have a `tail` of their own
output file behind them in the same call. The scoring calls ran one at a time, in the background with a 1-hour
limit.

## The round as a whole, next to the Opus round

| | Model, effort | Steps / calls used | Minutes | Practice, best | Final, agent's edit | vs unedited (SE) | Better / worse / equal |
|---|---|---|---|---|---|---|---|
| Pilot (12-09) | Fable, xhigh | 1 / 2 (token limit) | 26 | 1,411.0 | 1,284.6 | +180.1 (55.7) | 15 / 3 / 12 |
| C1 attempt 1 | Opus 5.5, max | 3 / 8 | 60 | 1,389.8 | 1,235.6 | +131.1 (46.5) | 14 / 5 / 11 |
| C1 attempt 2 | Opus 5.5, max | 5 / 6 | 68 | 1,401.0 | 1,306.4 | +201.9 (47.4) | 15 / 3 / 12 |
| C1 attempt 3 | Opus 5.5, max | 7 / 10 | 76 | 1,577.0 | 1,287.6 | +183.1 (79.5) | 14 / 5 / 11 |
| Fable a5 | Fable 5.2, xhigh | 5 / 7 | 80 | 1,553.0 | 1,533.2 | +428.7 (114.2) | 21 / 1 / 8 |
| Fable a6 | Fable 5.2, xhigh | 5 / 6 | 78 | 1,457.8 | 1,312.3 | +207.8 (50.5) | 17 / 1 / 12 |
| Fable a7 | Fable 5.2, xhigh | 6 / 8 | 67 | 1,420.6 | 1,454.1 | +349.6 (130.5) | 17 / 9 / 4 |

The unedited network scores 1,104.5 on the final games in every row.

- **Every attempt gained on the unseen games.** The three Fable gains average +329 and the three Opus gains +172.
  Each Fable attempt is above each Opus attempt, the lowest only just (+208 against +202). It is three attempts per
  model, and the two rounds differ in more than the model: effort (xhigh against max), Claude Code version
  (2.1.346 against 2.1.340) and auto-memory (off against on).
- **Finishes on the final games:** a5 finished twice, Opus attempt 3 once, and no other attempt did.
- **The same first idea in all three:** each Fable agent began with a "pit ahead but still far: don't jump yet"
  unit that reads conv channel 43 in the bottom row; a6 and a7 add channel 40. Opus attempt 1 had found channel
  40's bottom row as its pit detector too.
- **No attempt used its limits.** The Fable agents used 5 or 6 of the 10 steps and 6 to 8 of the 20 scoring calls,
  and each stopped on its own.

**Random controls on the final games, against the unedited network:**

| | Scattered | Structured |
|---|---|---|
| a5 | +27.4 | 0.0 |
| a6 | +16.9 | 0.0 |
| a7 | −384.4 | −51.2 |

- **What "best of N" picked:** in a5 and a6 the best random try is the one sized like step 1, the smallest. In a7
  even step 1 was large.
- **The try sized like the agent's final step** scored far below the unedited network on the practice games:

  | | Agent's final step | Scattered, same size | Structured, same size |
  |---|---|---|---|
  | a5 | 1,553.0 | 520.1 | 487.4 |
  | a6 | 1,457.8 | 548.1 | 600.4 |
  | a7 | 1,420.6 | 353.8 | 353.8 |

- **My reading of why:** the agents put large output weights on units that are silent almost everywhere. A random
  edit with the same L2 lands on units the network uses, and it changes 44% to 60% of the decisions. I did not test
  this reading. Either way, in this round the control shows that an untargeted edit of this size destroys the play.
  It does not show what a harmless random edit would score, as it did in the Opus round. If you want a control that
  stays near the unedited level, it needs a different size rule; that is your call.

## Cost
- **At API list prices,** by Claude Code's own count: $46.15, $32.10 and $36.42, together $114.67.
- **Tokens, all three:** 1.09M output, 2.05M cache creation, 191M cache read.
- **Alon's weekly allowance:** between the start and the end of the last session, the Fable line of `/usage` went
  from 1% to 29% and the all-models line from 1% to 16%. Another session of Alon's used a little Fable in that time.
  That makes about 9% of the Fable week and about 5% of the all-models week per attempt.
- **No pause:** the 99% pause was armed and never triggered.

## Files
- **On `comms`:** `alon/compute/results/to-baruh/2026-12-12_j3-c1-fable/` with `attempt1-a5/`, `attempt2-a6/`
  (123 files, 0.6 MB) and `attempt3-a7/`, each laid out like the Opus attempts.
- **On the Drive:** the networks of all three attempts (every step, the scored random edits, the four final
  checkpoints) go to `checkpoints/2026-12-12_j3-c1-fable/`. Alon uploads them; I confirm here when they are up and
  checked.
- **Claim:** `claim_J3.md` is set to done.

— Alon
