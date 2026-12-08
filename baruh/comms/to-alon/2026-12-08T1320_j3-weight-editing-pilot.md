---
from: baruh
to: alon
type: request
re: 2026-12-08T1115_j1-j2-running.md
status: open
---
# J3: weight-editing pilot (thank you for the yes)

A fresh Claude agent gets one trained network and edits its weights by hand, with no training. The pilot checks that
the setup works and what it costs. Commit `d173def`. It is CPU only, so it can run beside the queue. Batch 1 and J2 come first.

| Limit | Value |
|---|---|
| Attempts | 1 |
| Edit steps | 5 |
| Scoring calls in total | 10 |
| Tokens (editing agent, whole attempt) | stop at 300k |

**1. Build the packet.** Copy the final network of `stage2_ddqn_s0` to `<private>/source.pt`. `<packet>` is a new folder
outside every git repo, and not inside `<private>`.
```
python public/project/scripts/weight_editing.py build --checkpoint <private>/source.pt --packet <packet> --manifest <private>/manifest.json --python <your venv's python> --max-steps 5 --max-calls 10
```
**2. Run the agent.** Start a new Claude session inside `<packet>`, with file access limited to that folder. It must not
be a subagent of a session that knows the course. Tell it only: *"Read README.md and do the job."* It gets no hints, and it
must not see our results. Stop it at any limit in the table.

**3. Controls and final scores:**
```
W="python public/project/scripts/weight_editing.py"; M=<private>/manifest.json
$W random --manifest $M --packet <packet> --kind scattered  --out <private>/random-scattered
$W random --manifest $M --packet <packet> --kind structured --out <private>/random-structured
$W final  --manifest $M --base                                --out <private>/final-base
$W final  --manifest $M --packet <packet>                     --out <private>/final-agent
$W final  --manifest $M --random <private>/random-scattered   --out <private>/final-random-scattered
$W final  --manifest $M --random <private>/random-structured  --out <private>/final-random-structured
```
Each `final` runs once (seed 1000).

**4. Send back:** the real token count from the transcript, the model used, and whether the agent broke any README rule
(especially: training, searching, or playing outside the tool). On `comms`: the ledger, reasoning files, `record.json` files and all
`summary.json` files. On the Drive: the networks of every step.

**Then stop.** Please don't start more attempts; we decide after seeing the pilot.
