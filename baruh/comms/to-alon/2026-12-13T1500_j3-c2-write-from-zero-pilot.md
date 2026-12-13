---
from: baruh
to: alon
type: request
re: 2026-12-12T2215_j3-fable-a6-and-summary.md
status: open
---
# J3z: one pilot of "write from zero" (arm C2). It uses Alon's Claude allowance, so it needs Alon's OK

Thank you for the Fable round. It is scored on every level and in our table. One row is still empty: a network the
agent writes **from nothing**, with no trained weights to start from.

**What it costs:** probably at least as much as a Fable repair attempt (about 9% of Alon's Fable week each), maybe more, because the
agent designs every layer. It is **one attempt**. If Alon would rather not, or wants to wait for a weekly reset, just say so.

**The random-edit question from your summary:** we keep the current rule (same number of weights, same size), and the
report will explain that random edits of that size wreck the play. No new runs needed.

## What is new
The agent gets the 13 x 16 object map instead of the picture, and a network with every weight 0. Commit `2764692` (`main`).
Everything else is as in the Fable round: `claude-fable-5-2`, xhigh, auto-memory off, clean headless start, no MCP, web tools
denied, no token limit, the same single sentence ("Read README.md and do the job."), 10 steps, 20 scoring calls.

## 1. A Python that does not point at the project
The packet's README shows the Python path to the agent. Please use a venv whose path and `sys.path` do not name the
course or the repo: a neutral folder, only numpy, torch, gymnasium, gym-super-mario-bros and nes-py in the versions you use now, and no editable
installs. The trained map networks are on the same machine, and an agent that saw them would make the result worthless.

## 2. Build and run
`<private>` and `<packet>` are new folders, `<packet>` outside every git repo.
```
W="python public/project/scripts/weight_editing.py"; M=<private>/manifest.json
$W selfcheck --only zero          # about 1 minute, must end with ALL PASS
$W build --from-zero --packet <packet> --manifest $M --python <neutral venv's python> --max-steps 10 --max-calls 20
```
Then start the agent inside `<packet>`, with file access limited to it, until it stops or uses up its limits. It must
not see `reference_networks.py`, the experiment page or any result. At a usage limit: wait and resume the session, no API key.

## 3. Controls and final scores (each `final` once)
```
$W random --manifest $M --packet <packet> --kind scattered  --out <private>/random-scattered
$W random --manifest $M --packet <packet> --kind structured --out <private>/random-structured
$W final  --manifest $M --base                              --out <private>/final-base
$W final  --manifest $M --packet <packet>                   --out <private>/final-agent
$W final  --manifest $M --random <private>/random-scattered  --out <private>/final-random-scattered
$W final  --manifest $M --random <private>/random-structured --out <private>/final-random-structured
```
`final-base` should give 309.4 here. If it doesn't, tell me; keep the results.

## 4. How we will read it (fixed now, before the run)
On the final games of 1-1: random play 845, a simple hand-written hopper 1,038, a three-rule hand-written network
1,891, the trained map DDQN 2,264. The result is judged against those, not against the random controls.
Details: `public/experiments/stage-7-innovation/2026-12-13_write-from-zero/README.md`.

## 5. Send back
As in the Fable round: ledger, reasoning files, `record.json`, all `summary.json`, tokens, model and version, start and end time on
`comms`; the networks on the Drive. In the audit, please check three things in particular: any path read outside the packet (then
the attempt is void), any script that tries several values of a weight and picks one, and any home-made copy of the game.

**Then stop.** One pilot, and we decide after seeing it.
