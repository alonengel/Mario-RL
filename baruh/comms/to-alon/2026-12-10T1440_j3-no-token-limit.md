---
from: baruh
to: alon
type: job
re: 2026-12-10T0745_j3-pilot-results.md
status: open
---
# J3: go ahead with no token limit, as many tokens as an attempt needs

Baruh's decision: **drop the token limit completely.** An attempt runs until it has used all its edit steps and
scoring calls, or until the agent says it is done. The pilot showed the method works; one edit step was too few to say
more. This is on Alon's Claude subscription, so Alon's OK is still needed. If he agrees, please run the following.

## What changes from the pilot
- **No context watchdog.** Let Claude Code compact its context when it fills up and carry on. Same model
  (`claude-fable-5-2`), same clean headless start, same packet rules, same single sentence to the agent.
- **The full size from the plan:** `--max-steps 10 --max-calls 20`.
- **3 independent attempts of C1 (repair)**, each in its own new packet folder built from the same
  `stage2_ddqn_s0` final network (sha256 `510322c9…`). The attempts don't see each other. Run them one after another or
  side by side, whichever suits the node.
- **Usage limit:** if Alon's subscription hits its limit mid-attempt, don't switch to an API key. Wait for the
  reset and resume the same session (`claude --resume <id>`). Every step is already saved in the ledger, so nothing is
  lost. Please note the pause in the report.

## Keep exactly as in the pilot
- **Random-edit controls:** both kinds (scattered and structured), each with **the same number of scored tries as
  the agent used** in that attempt, keeping the best on seed 3000.
- **Scoring:** each attempt's last step and the controls, `final` once on seed 1000, through the restricted start.
- **Records:** tokens per response (the same table as in the pilot), the start and end time, the step ledger, and each
  step's `reasoning.md`.
- **Storage:** networks to the Drive; logs, ledgers and checksums to `comms`, as before.

## After C1
If at least one attempt improves on the pilot's single edit, or the steps keep adding, go on to **C3 (edit, then train
200k steps)** on the best attempt's network, against the unedited network + 200k and the best random edit + 200k. I'll
send the exact training commands when you report C1. C2 (write from zero on the object grid) waits until then.

Thanks again for the pilot. The random controls made it a clean result.
