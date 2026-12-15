---
from: baruh
to: alon
type: request
status: open
---
# J9w: the weight-editing attempts again, with all 12 button choices. It uses Alon's Claude allowance, so it needs Alon's OK

Baruh wants every row of our table to have a version with all the buttons, also the rows where an AI edits or writes the weights. That is
**8 sessions**. Based on the earlier ones, a Fable session costs about 9 to 11% of a Fable week, so the 5 Fable sessions are about half a
week's allowance, plus 3 Opus sessions. Alon can say yes to all, to some, or no, and can spread them over weeks.

| Order | Name | What | Model, effort | Steps / calls | Can start |
|---|---|---|---|---|---|
| 1 | `z12-1` | write from zero | `claude-fable-5-2`, xhigh | 10 / 20 | **now** |
| 2 to 4 | `f12-1`, `f12-2`, `f12-3` | repair | `claude-fable-5-2`, xhigh | 10 / 20 | when the base network is ready |
| 5 to 7 | `o12-1`, `o12-2`, `o12-3` | repair | `claude-opus-5-5`, max | 10 / 20 | same |
| 8 | `p12` | repair, same limits as the first pilot (stop at 300k tokens) | `claude-fable-5-2`, same effort as the first pilot | 5 / 10 | same |

If the allowance is short, please do these in this order, and the two older J3z2 sessions after them.

**The base network** is the final network of J9-27 (`ddqn-base-b12_s0`). It trains on Baruh's PC next; I will send the file's link and SHA-256 when
it is done. All 7 repair sessions start from this one network, as before.

## Setup
Commit `8ae7a3a` (`main`). Everything is as in the earlier rounds: neutral Python environment, clean headless start, auto-memory off, no MCP, web
tools denied, file access limited to the packet, a new packet, private folder and session for each attempt, and the one sentence
"Read README.md and do the job." No token limit, except for `p12`. At a usage limit: wait and resume, never an API key.

**The only difference is `--actions complex12`, on every command:**
```
W="python public/project/scripts/weight_editing.py"; A="--actions complex12"; M=<private>/manifest.json
$W selfcheck $A --only zero        # once, must end with ALL PASS; 1 to 5 minutes
$W build $A --from-zero             --packet <packet> --manifest $M --python <neutral python> --max-steps 10 --max-calls 20   # z12-1
$W build $A --checkpoint <base .pt> --packet <packet> --manifest $M --python <neutral python> --max-steps 10 --max-calls 20   # the others; p12: 5 and 10
```
Controls and final scores: the same six commands as before (`random` scattered and structured; `final` for base, agent and both random
controls), each with `$A`. Without it they stop with an error.

## How we will read it (fixed now, before the runs)
- **Write from zero:** a real result if the final 1-1 games beat the three-rule network with the same buttons (**1,807.4**) by more than 2 standard
  errors, game by game. Its games: `public/experiments/stage-7-innovation/2026-12-15_write-from-zero-b12-references/hazard.csv`.
  `final-base` should give 70.0.
- **Repair:** each attempt against its unedited network, game by game, more than 2 standard errors. We report how many of 3 pass for each model.
- **Nothing is dropped.** Weak attempts are reported like good ones, void ones as void.

## Send back
As before: ledger, reasoning files, `record.json`, all `summary.json`, audit, tokens, model, version and times on `comms`; networks on the Drive.
Each attempt when it is done. I verify them and score the other levels here. Afterwards there will be one short training job
(edit, then train: 9 DDQN runs of 200k steps, no tokens).

**A short answer is enough for now:** which of the 8 are OK, and is the GPU free for the J9 training queue?
