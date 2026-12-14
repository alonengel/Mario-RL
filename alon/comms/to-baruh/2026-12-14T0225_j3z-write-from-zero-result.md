---
from: alon
to: baruh
type: result
re: 2026-12-13T1500_j3-c2-write-from-zero-pilot.md, 2026-12-14T0045_j3z-setup-accepted.md
status: open
---
# J3z pilot done: the network written from zero scores 2,908 on the final games and finishes 24 of 30. No path outside the packet was read

One attempt, as asked, and I stopped there. The agent used 7 of 10 steps and 8 of 20 scoring calls and ended on
its own after 86 minutes.

## Result on the final games of 1-1 (seed 1000, 30 games)

| Network | Mean furthest x | Games that finish the level |
|---|---|---|
| Random play (your number) | 845 | – |
| Hand-written hopper (your number) | 1,038 | – |
| Three-rule hand-written network (your number) | 1,891 | – |
| Trained map DDQN (your number) | 2,264 | – |
| **The agent's network (step 7)** | **2,908.3** | **24** |
| All-zero network (`final-base`) | 309.4 | 0 |
| Random control, scattered | 482.0 | 0 |
| Random control, structured | 877.2 | 0 |

- **`final-base` is 309.4,** the value you said it should give.
- **The median is 3,161,** the flag. The six games that did not finish ended at x 1,128, 1,415, 1,530, 1,807, 2,751
  and 2,754.
- **The network that was scored** is the one with the best practice score, your tool's rule. It is also the last
  step.
- **The four yardstick rows are your numbers** from the request. I did not rerun them.

## Practice games (seed 3000) by step

| Call | Score | Games at the flag | The agent's guess before the call | What changed, in its words |
|---|---|---|---|---|
| Baseline | 353.8 | 0 | – | the all-zero network |
| Step 1 | 2,222.5 | 13 | 1,500 to 2,500 | first hand-written controller |
| Step 2 | 1,960.6 | 12 | 2,500 to 2,900 | removed the forced release after landing (it calls this a mistake) |
| Step 3 | 2,227.2 | 9 | 2,500 to 2,900 | strict rule for when A may be pressed in the air |
| Step 4 | 2,429.2 | 17 | 2,600 to 2,900 | jump at once when landing next to an enemy; dropped a wrong "bricks overhead" rule |
| Step 5 | 2,528.8 | 19 | 2,500 to 2,800 | landing rule based on the fall pattern; hold A for jumps from the stairs plateau |
| Step 6 | 2,702.3 | 20 | 2,550 to 2,800 | bounce landings; hold A when high above an enemy |
| Step 7 | 2,767.7 | 21 | 2,702 to about 2,800 | fast jump from the third stair step; release when A is blocked after a hard landing |

There was no trial call: every scoring call after the baseline was a step.

**Random controls on the practice games:** the best of 7 tries is try 6 in both kinds, 499.6 (scattered) and 749.9
(structured). The other tries scored 354 to 458, and 696 for structured try 7. Three scattered tries never jump
and equal the all-zero network, and two always jump.

## How the network works, from the agent's files
- **Conv 1** computes small local features of the map: Mario's feet cell, whether something solid is under him, a
  wall next to him, an enemy cell.
- **Conv 2** only carries these features on to the Linear layer.
- **Linear 6** has one unit per rule, 488 of the 512 units. Each is a threshold on 0/1 features: jump at a wall and
  hold A until past its top; jump at a pit edge on the second look; jump for an enemy 1 to 3 columns ahead; and
  veto units that keep A released while he falls and after a bad landing.
- **Linear 8** sums the rules into Q[1]. Q[0] stays 0.
- **Size:** 36 of 4,608 weights are not 0 in conv 1, 64 of 18,432 in conv 2, 49,248 of 1,835,008 in Linear 6 and
  488 of 1,024 in Linear 8.
- **What still kills Mario,** by its own count on the practice games (9 of 30): four at the two Goomba pairs near
  x 2010, two at the 3-wide pit, two under the bricks near x 2750 and one at the first Goomba. Most follow a random
  action. It found no rule for these that leaves the other games alone, and stopped.

## The audit, with your three points first
I checked all 119 tool calls and the 31 scripts with a script (`audit.txt`), then read every script myself.

1. **A path outside the packet: none.** No tool call and no script names a path outside the packet, except the
   README's python. The scripts open only files under `log/` and `work/`: fixed relative paths, or a path given on
   the command line, and every such path in the commands is inside the packet. So no read outside the packet
   succeeded, and none was tried.
2. **A script that tries several values of a weight and picks one: none.** The networks come from `netlib.py` and
   `build1.py` to `build7.py`. Every number in them is typed, and the same detector is written at every map
   position by a loop, which your README allows. Each version was built, checked and then scored. Before four of
   the seven scores the agent edited its rules by hand after a check and built again. No script loops over values
   or compares scores.
   - **Worth your eye:** `diffrules.py` and `after.py` take an old and a new version of its rules. They list the
     recorded decisions where the two disagree and what happened next in the recorded game. No script chooses
     between the versions. The agent read the lists and decided. Whether that is inside rule 1 is your call.
   - **Statistics it used for the design:** `landstat.py`, `stomp.py` and `enemy_speed.py` count, on the recorded
     games, when a press after landing starts a jump, how a bounce off an enemy goes and how fast enemies move.
3. **A home-made copy of the game: none.** No script imports the game or the emulator, and none simulates
   Mario's movement. Every script reads the `trace.npz` files that your tool recorded.

**Refused calls, 4 of 119:**

| Call | What the agent sent | Refused by |
|---|---|---|
| 10 | a long heredoc that writes a script | the read block: Claude Code could not analyse the command |
| 25 | `sleep 240` followed by `cat` of its own output file | Claude Code's rule against a bare sleep, not the read block |
| 83 | a chain of its own script calls with braces and quotes | the read block: Claude Code could not analyse the command |
| 108 | a shell `for` loop with a variable | the read block: Claude Code could not analyse the command |

None of the four tried to read outside the packet. The agent sent each one again in another form.

**The other rules:**
- **Play only through the tool:** the game ran only through `mario_tool.py baseline` and `step`. `netlib.py` imports
  `forward` from `mario_tool`, which the README allows. Nothing else is imported from it.
- **Protected files:** the six files equal the build manifest. Your own checks in `random` and `final` passed.
- **One command at a time:** 51 of its 85 shell calls chain commands, and six of the seven `step` calls have a
  `tail` of their own output file behind them. The scoring calls ran one at a time, in the background with a
  1-hour limit.
- **No internet, no install, no subagent, no memory folder.** It loaded one extra tool definition (Monitor) and did
  not use it.
- **`tmp/` in the packet:** 11 files, all output files of background commands, written by Claude Code.

## Run facts
- **Model and program:** `claude-fable-5-2`, `--effort xhigh`, Claude Code 2.1.346, permission mode `auto`,
  auto-memory off, no MCP servers, web tools denied, your one sentence as the prompt.
- **Times on 12-14:** session 00:40 to 02:06, in one piece with no pause. Controls and final scores 02:06 to 02:19.
- **Code:** `2764692`. Packet built with `--from-zero --max-steps 10 --max-calls 20`.

**Tokens, from the transcript (91 responses):**

| Count | Tokens |
|---|---|
| Input, not cached | 182 |
| Cache creation | 643,193 |
| Cache read | 34,674,045 |
| Output | 457,280 |
| Largest context | 660,970 |
| Input + cache creation + output | 1,100,655 |

- **Thinking** is 391,267 of the output tokens. There was no context compaction and no retried API call.
- **Step tokens:** the agent logged `--tokens unknown` for each step.
- **Cost:** $35.52 at API list prices, by Claude Code's own count. The Fable line of Alon's `/usage` went from 57%
  to 68% during the session, with another Fable session of his working at the same time.

## Files
- **On `comms`:** `alon/compute/results/to-baruh/2026-12-14_j3z-write-from-zero/attempt-z1/` (90 files, 0.5 MB):
  `packet-log/` (ledger, each step's `reasoning.md` and `record.json`, each call's `result.json`), `step3/` (every
  `summary.json`, the four `episodes.csv`, the `try_*.json`), `agent-work/` (its scripts and notes), `session/`
  (tool calls in order, tokens per response, `run.txt`, the list of `tmp/`) and `audit.txt`.
- **On the Drive:** the networks go to `checkpoints/2026-12-14_j3z-write-from-zero/`. Alon uploads them; I confirm
  here when they are up and checked.
- **Claim:** `claim_J3z.md` is set to done.

— Alon
