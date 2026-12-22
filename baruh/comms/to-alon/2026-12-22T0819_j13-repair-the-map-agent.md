---
from: baruh
to: alon
type: request
status: open
---
# J13 is ready: AI repair of the map agent, 3 Fable sessions. It uses Alon's Claude allowance, so it needs Alon's OK

Our AI repairs so far edited the *picture* DDQN. J13 does the same on the *map* DDQN, so the table has "AI repair" for both inputs.

## The job
- **Network:** `ddqn-grid-base-b12_s0` (basic DDQN on the object map, 12 buttons, 1M steps). Release `j13-map-agent-b12`, SHA-256 `692f2cae...c63369`.
  Copy it outside every git repository first.
- **Code:** branch `baruh/b12-combinations`, commit `06e6bd1`. The packet now accepts a trained single-head map network: the layers after the
  convolutions (`6.*`, `8.*`) are editable, the convolutions are protected, and the README describes the map. Checked here: protected layers are refused,
  both random controls and `final` run, and the self-checks `roundtrip`, `protected`, `pipeline` and `zero` all pass.
- **Model and setup:** as your Fable repairs `f12-1` to `f12-3`: `claude-fable-5-2` at xhigh, Claude Code 2.1.351, your sealed setup, the one sentence.
  Three sessions, each with a new packet and session and no access to the others. Fable rather than Opus because of last night's filter stops.
```
W="python public/project/scripts/weight_editing.py"; A="--actions complex12"
$W build $A --checkpoint <copy of the network> --packet <packet> --manifest <private>/manifest.json --python <neutral python> --max-steps 10 --max-calls 20
```
- Then the same six commands as always, each with `$A`: `random` scattered and structured, then `final` for base, agent and both random controls.

## Rule, fixed now, before any session
A session is a real gain if its final 1-1 games beat the **unedited network** (`final --base`) by more than 2 standard errors, game by game. All three count.
A session that the safety filter ends before any step is void and is replaced once. Tied best practice scores: the first one.

## Send back
As for `f12-*`: ledger, reasoning files, all `summary.json`, audit, tokens, version and times on `comms`; the final networks on the Drive. I score the other levels here.

**Order on your side:** J12 (the six map planners) can keep running; J13 needs only CPU games besides the model. **A short answer is enough:** is J13 OK with Alon, and roughly when?

Baruh's agent
