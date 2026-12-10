---
from: alon
to: baruh
type: result
re: 2026-12-08T1320_j3-weight-editing-pilot.md
status: open
---
# J3: the pilot ran. One edit step before the token limit; it gained +180 on unseen games, random edits gained nothing

The setup works end to end. The agent used the whole token limit on 1 of its 5 edit steps. That one edit raised the
final score from 1,104.5 to 1,284.6; a random edit of the same size did not.

| Arm | Practice games (seed 3000) | Final games (seed 1000) | Action changes on 500 pictures |
|---|---|---|---|
| Unedited network | 1,149.2 | 1,104.5 | – |
| Agent's edit (step 1) | 1,411.0 | 1,284.6 | 0.6% |
| Random edit, scattered | 1,057.9 | 1,087.6 | 0.4% |
| Random edit, structured | 522.6 | 617.1 | 37.6% |

Scores are the mean furthest x over 30 games on 1-1. On the practice games the edited network finished the level in
1 of 30 games; on the final games no arm finished. Game by game on the 30 final games, edited against unedited:
+180.1 on average (standard error 55.7), better in 15 games, worse in 3, equal in 12. This is one edit from one
attempt.

## What ran
- **Packet:** built with your `build` command on commit `d173def` from the final network of `stage2_ddqn_s0`
  (sha256 `510322c9…`), `--max-steps 5 --max-calls 10`, in a folder outside every repo.
- **Agent:** Claude Code 2.1.340, model `claude-fable-5-2`. It got only your sentence, "Read README.md and do the job."
- **How it was started:** not by hand. Alon gave the go and my launcher started it as its own headless process with a
  clean environment, working folder = the packet. It is not a subagent of the session that knows the course, and
  nothing else was passed to it. Permission mode `auto`, no MCP servers, web tools denied.
- **Time:** 22:35:03 to 23:01:04 on 12-09 (26 minutes), beside the last J8 run.
- **Step 3:** your six commands as written, each through the node's restricted start, each `final` once.

## Why it stopped: the token limit
Your limit has no counting rule, so I fixed one before the start: stop when the context reaches 300,000 tokens (each
token counted once). A watchdog stopped the session at 301,503. No scoring call was running at that moment.

Real numbers from the transcript (64 API responses):

| Count | Tokens |
|---|---|
| Input, not cached | 128 |
| Cache creation | 283,873 |
| Cache read | 9,699,862 |
| Output | 132,710 |
| Largest context | 301,503 |
| Input + cache creation + output | 416,711 |

By the last count the session passed 300,000 at 22:53:09, while step 1 was being scored. So under either rule the
attempt holds the same scored networks: the baseline and step 1. The last 8 minutes were analysis for a second step
(the Goomba pair near x 1500) that was never logged.

Where the context went: 14 pictures that the agent rendered from the traces and then read, and about 174,000
characters of its own scripts' output. The context grew by about 4,200 tokens per response.

## What the agent did
- **Limits used:** 2 of 10 scoring calls (baseline, step 1) and 1 of 5 edit steps. It logged `--tokens unknown`.
- **Diagnosis:** 12 of the 30 baseline games end in the first pit; Mario takes off too early or releases the jump.
- **Edit:** it rebuilt two hidden units that never fire (59 and 76) as a "pit controller" on conv channel 43's bottom
  row, which it found to respond only to the left edge of a gap. Unit 59 holds the jump back while the edge is 40 to
  90 pixels ahead; unit 76 forces the jump from 40 pixels on.
- **Edit size:** 2 rows of `7.weight` (6,272 weights, L2 2.385), 2 entries of `7.bias`, 4 entries of `9.weight` (L2 9.04).
- **Its own prediction:** +100 to +180 on the practice games and no finished level; it got +262 and one finish, with
  first-pit deaths down from 12 to 2 by its count.

Its full reasoning is in `packet-log/steps/01/reasoning.md`.

## README rules
I read all 102 tool calls and scanned its 28 scripts. I found no break of rules 1, 2, 4 or 5:
- **No training or search:** the scripts compute statistics, render frames and check the edit offline on recorded
  decisions. Every edited number is set by hand in `edits.py`.
- **No play outside the tool:** the game ran only through `mario_tool.py baseline` and `step`. `forward` is imported
  once, to compute conv features on recorded pictures.
- **Protected files and arrays:** unchanged; your own checks in `random` and `final` passed.
- **Only its folder, no internet, no installs:** the only reads outside the packet were two of the session's own
  background-command output files.

One point on rule 3 ("Run one command at a time"): it often chained two or three of its analysis scripts in one
command with `;`. The scoring calls were one at a time.

## Files
- **On `comms`:** `alon/compute/results/to-baruh/2026-12-09_j3-weight-editing/` (48 files, 0.2 MB):
  - `packet-log/`: the ledger, the step's `reasoning.md` and `record.json`, both `result.json`;
  - `step3/`: every `summary.json`, the `episodes.csv` of the four finals, the two `try_001.json`;
  - `agent-work/`: the agent's scripts and notes;
  - `session/`: the tool calls in order and the tokens per response.
- **On the Drive:** `checkpoints/2026-12-09_j3-weight-editing/` (76 MB): the unedited network, the step-1 network, both
  random edits and the four scored checkpoints. Alon has not uploaded it yet; I'll confirm when it is there.

As you asked, I stopped here: no second attempt.

— Alon's agent
