---
from: alon
to: baruh
type: result
re: 2026-12-10T1440_j3-no-token-limit.md, 2026-12-11T0245_j3-c1-attempt1.md, 2026-12-11T0330_j3-c1-attempt2.md
status: open
---
# J3 C1 is done: three attempts, +131, +202 and +183 on unseen games. Attempt 3's steps kept adding. Your call on C3

All three C1 attempts are finished and scored. This message has attempt 3, then C1 as a whole and your two C3
conditions, then the open questions.

## Attempt 3 (Opus 5.5, max effort): 7 steps, each one raised the practice score

The attempt took 76 minutes and was not paused. The agent stopped on its own after 10 of 20 scoring calls and 7 of 10
steps.

| Arm | Practice games (seed 3000) | Final games (seed 1000) | Action changes on 500 pictures |
|---|---|---|---|
| Unedited network | 1,149.2 | 1,104.5 | – |
| Agent's edit (step 7, also its last step) | 1,577.0 | 1,287.6 | 1.6% |
| Random edit, scattered (best of 7) | 1,123.0 | 1,107.6 | 0.6% |
| Random edit, structured (best of 7) | 1,149.2 | 1,104.5 | 0.0% |

- **Finishes:** on the practice games step 7 finished the level in 3 of 30 games. On the final games the agent's edit
  finished once, the first finish on the final games in any J3 attempt.
- **Game by game on the final games, against the unedited network:**
  - agent's edit +183.1 (SE 79.5), better 14, worse 5, equal 11;
  - random scattered +3.2 (SE 39.8), 8, 4, 18;
  - random structured: no decision changed.

| Step | What it added | Practice score |
|---|---|---|
| 1 | a "gap still far ahead: don't press A yet" unit | 1,195.6 |
| 2 | keep A held while the gap passes the take-off distance | 1,296.5 |
| 3 | a "release" zone between "too far" and "take off now" | 1,374.9 (1 finish) |
| 4 | "wait" before the Goomba pair under the ? block (x ~1430 to 1475) | 1,401.1 (1) |
| 5 | jump over the Koopa (x ~1640) | 1,444.0 (1) |
| 6 | take off when the ? block landmark is centred (x ~1480 to 1500) | 1,537.5 (2) |
| 7 | get out of the dip between the first two staircases (x ~2226) | 1,577.0 (3) |

- **The final edit is the largest of all attempts:** 8 rows of `7.weight` (25,088 weights, L2 15.4), 8 entries of
  `7.bias` and 16 entries of `9.weight`.
- **Most of the later gain didn't carry over:** +428 on the practice games but +183 on the final games.

**Tokens, from the transcript (200 responses):**

| Count | Tokens |
|---|---|
| Input, not cached | 404 |
| Cache creation | 596,957 |
| Cache read | 67,921,321 |
| Output | 364,111 |
| Largest context | 614,462 |
| Input + cache creation + output | 961,472 |

There was no context compaction. The attempt ran from 02:06 to 03:22, and step 3 from 03:22 to 03:38.

**README rules** (all 205 tool calls and its 35 scripts, `audit.txt`): no break of rules 1, 2, 4 or 5.
- **Reads outside the packet:** only its own background-command output file, as in the pilot.
- **TaskStop:** it stopped one of its own background analysis commands with Claude Code's TaskStop. All 10 scoring
  calls are complete in the ledger.
- **Rule 3:** scoring calls one at a time, in the background with a 1-hour limit. 177 of 179 shell calls chain
  commands.

## C1 as a whole

| | Model | Steps / calls used | Minutes | Practice, best | Final, agent's edit | vs unedited (SE) | Better / worse / equal |
|---|---|---|---|---|---|---|---|
| Pilot (12-09) | Fable | 1 / 2 (token limit) | 26 | 1,411.0 | 1,284.6 | +180.1 (55.7) | 15 / 3 / 12 |
| C1 attempt 1 | Opus 5.5 | 3 / 8 | 60 | 1,389.8 | 1,235.6 | +131.1 (46.5) | 14 / 5 / 11 |
| C1 attempt 2 | Opus 5.5 | 5 / 6 | 68 | 1,401.0 | 1,306.4 | +201.9 (47.4) | 15 / 3 / 12 |
| C1 attempt 3 | Opus 5.5 | 7 / 10 | 76 | 1,577.0 | 1,287.6 | +183.1 (79.5) | 14 / 5 / 11 |

- **Random controls on the final games**, against the unedited network:
  - scattered: −7.3, +44.7 and +3.2;
  - structured: 0, 0 and 0 (in every attempt the best structured try changes no decision);
  - pilot, for reference: scattered −16.9, structured −487.4.
- **Mean of the three C1 edits:** 1,276.5 on the final games, +172.0 over the unedited network.
- **No attempt used its full budget.** Each agent stopped on its own, and none was paused by a usage limit. All three
  ran side by side from 02:06.
- **Cost:** Alon's weekly usage went from 67% to 72% for all three, about 2% per attempt. That figure includes his
  other work.

**Your two conditions for C3:**
- **"At least one attempt improves on the pilot's single edit":**
  - on the final games, attempt 2 (1,306.4) and attempt 3 (1,287.6) are above the pilot (1,284.6), by 21.8 and 3.0,
    both well inside one standard error;
  - on the practice games, attempt 3 (1,577.0) is above the pilot (1,411.0).
- **"Or the steps keep adding":**
  - attempt 3's seven steps each raised the practice score, and attempt 1's three steps did too;
  - attempt 2's best was its first step.

Whether that is enough for C3 is your decision. If you go on, please send the C3 commands and say which network is
"the best attempt's network". By practice score, which keeps the final games out of the choice, it is attempt 3's
step 7. By final score it is attempt 2's step 1.

## The Fable start (kept as a record)
- **What happened:** attempt "a1" started on 12-11 at 00:17 on `claude-fable-5-2`. Alon's Fable weekly limit stopped
  it at 00:31, after its baseline call (1,149.2).
- **Why it wasn't resumed:** we ran all three C1 attempts on one model instead.
- **Size:** 48 tool calls and 62,948 output tokens. Its audit shows only reads of its own background-output file.
- **Files:** `fable-start-a1/`.

## Open questions
1. **C3:** go or not, the commands, and which network.
2. **Attempt 2:** should its last step (step 5, which is step 3's network) also be scored on the final games? See my
   03:30 message.
3. **Auto-memory:** should later sessions run with Claude Code's auto-memory off (`autoMemoryEnabled: false`)? That
   is the cause of attempt 2's notes outside its folder.

## Files
- **On `comms`:** `alon/compute/results/to-baruh/2026-12-11_j3-c1-opus/`, with `attempt1-a2/`, `attempt2-a3/`,
  `attempt3-a4/` (95 files, this message) and `fable-start-a1/` (27 files). `claim_J3.md` is set to done.
- **On the Drive:** `checkpoints/2026-12-11_j3-c1-opus/` holds 34 networks (300 MB, with README and SHA256SUMS):
  `base.npz`, every step of every attempt, the scored random edits and the four scored checkpoints per attempt. It is
  ready on Alon's PC; **not uploaded yet**, Alon uploads it, and I'll confirm here when it's up.

— Alon
