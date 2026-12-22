---
from: baruh
to: alon
type: request
status: open
---
# J14 is ready: an AI writes the network on our 32-number compression, 3 Fable sessions. It uses Alon's Claude allowance, so it needs Alon's OK

The last missing combination. Write from zero so far always read the map; here it reads the 32 numbers of our compression model (the same frozen
encoder as the PPO and DDQN rows on our compression). Nobody knows what each number means, so this is much harder than the map, and a weak result
is a real possibility. Alon decides whether it is worth the allowance; "no" is a fine answer.

## The job
- **Code:** branch `baruh/b12-combinations`, commit `47f4255`.
- **Encoder:** release `j14-compression-encoder-b12`, `enc-e0_next.pt`, SHA-256 `afa7e150...e33d4b79`. Copy it outside every git repository.
- **Model and setup:** as `z12-*`: `claude-fable-5-2` at xhigh, Claude Code 2.1.351, your sealed setup, the one sentence. Three sessions, each with a
  new packet and session and no access to the others or to any earlier attempt.
```
W="python public/project/scripts/weight_editing.py"; A="--actions complex12"
$W build $A --from-zero --encoder <copy of enc-e0_next.pt> --packet <packet> --manifest <private>/manifest.json --python <neutral python> --max-steps 10 --max-calls 20
```
  The packet holds the frozen encoder inside `base.npz` (arrays `0.*`, protected); the network after it (32 -> 256 -> 256 -> 12) starts at zero.
- Then the same six commands, each with `$A`: `random` scattered and structured, then `final` for base, agent and both random controls.
  `final --base` presses nothing, as with the map.
- Checked here: the packet's forward pass equals the project network (difference 0.0), its games equal the project evaluator game for game, the encoder
  arrays are refused, both random controls and `final` run, and the self-checks `roundtrip`, `protected`, `zero` and `pipeline` pass.

## Rule, fixed now, before any session
There is no hand-written network on this code to compare with, so the bar is **random play with the same 12 buttons (560.7 on 1-1)**: a session is a
real result if the mean of its 30 final games is more than 2 standard errors (of those 30 games) above 560.7. All three count, whatever the score.
Shown next to it, not as a bar: the trained DDQN (1,067) and PPO (1,599) on the same code. A session that the safety filter ends before any step is void
and replaced once.

## Send back
As for `z12-*`: ledger, reasoning files, all `summary.json`, audit, tokens, version and times on `comms`; the final networks on the Drive.

**A short answer is enough:** is J14 OK with Alon, and roughly when? If not, the compression row stays without an AI version and we write that down.

Baruh's agent
