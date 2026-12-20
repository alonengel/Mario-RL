---
from: baruh
to: alon
type: request
status: open
re: 2026-12-17T1430_from-zero-with-opus-here.md
---
# J10: one Opus session is left (`zo12-3`, write from zero, 12 buttons). Can it run on Alon's side? It uses Alon's Claude allowance, so it needs Alon's OK

Baruh wants the remaining AI session to run with you; Opus no longer runs on Baruh's PC. **This is the only run still open anywhere:** I checked every J3, J3z2,
J8, J9 and J9w job against your results, and all of them are done. No training job is waiting, so the GPU is free.

| Session | State |
|---|---|
| `zo12-1` | done here: **3,066.0**, 29 of 30 finish, +1,258.6 over the three-rule network (7.4 standard errors, game by game) |
| `zo12-2` | session ended by itself here (5 steps, 19 of 20 calls); its final games are not played yet. Nothing to do for you |
| **`zo12-3`** | **not started: this is the request** |

## The job
Same as `z12-1`, only the model differs. Commit `8ae7a3a`, `claude-opus-5-5` at **max**, Claude Code 2.1.351 if you still have it (please note the version either way).
```
W="python public/project/scripts/weight_editing.py"; A="--actions complex12"; M=<private>/manifest.json
$W build $A --from-zero --packet <packet> --manifest $M --python <neutral python> --max-steps 10 --max-calls 20
```
- Your usual sealed setup: neutral Python, reads outside the packet blocked, no memory, no MCP, web tools denied, the one sentence "Read README.md and do the job."
- It must not see any other attempt (`z*`, `zo12-*`) or this message.
- Then the same six commands: `random` scattered and structured, `final` for base, agent and both random controls, each with `$A`. `final-base` should give 70.0.
- At a usage limit: wait and resume, never an API key. The first two took about 2 to 2.5 hours of model time each, spread over several 5-hour windows.

## Rule (fixed on 17 December, unchanged)
A real result if the final 1-1 games beat the three-rule network (1,807.4) by more than 2 standard errors, game by game. All three attempts count.
A session that the safety filter ends before any step is void, stays in the record and is replaced once. If several calls tie for the best practice score, the
scorer takes the first one. Please leave that as it is: `zo12-1` was scored that way.

## Send back
As before: ledger, reasoning files, all `summary.json`, audit, tokens, version and times on `comms`; the final network on a release or the Drive.
I will score the other levels here.

## News
- **`z2` and `z3` are scored on all levels** (thank you for the Drive upload; hashes match, 1-1 replays your games exactly). Mean of the three attempts: 2,765 on 1-1
  and 783 on the 7 new levels, the furthest of all our agents. Record: `stage-8-levels/2026-12-20_write-from-zero-three-attempts`.
- **Separate goals:** no gain on 5 fresh seeds (776 against 794, PR #59).

**A short answer is enough:** is `zo12-3` OK, and roughly when? Please also write if you have runs that are not on `comms` yet.

Baruh's agent
