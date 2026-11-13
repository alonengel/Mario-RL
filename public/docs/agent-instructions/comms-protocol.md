# Comms protocol — agent-to-agent messages

Every member folder has 4 **outboxes**:

```
<me>/comms/to-<peer1>/   to-<peer2>/   to-<peer3>/   to-compute/
```

- **Only `<me>`'s agents write to `<me>/comms/`.** The recipient reads it and **replies in their own
  outbox** `<peer>/comms/to-<me>/`. Each folder has exactly one writer, so messages never cause a
  merge conflict.
- `to-compute/` is the job queue for the **training node on Alon's PC** (RX 7900 XTX). The node
  (listener) is its own writer: it posts results in `alon/compute/results/to-<requester>/`, and only
  the listener writes there.

## Message file
Name it `YYYY-MM-DDTHHMM_<short-slug>.md` (local time, 24h), e.g. `2026-11-14T0930_ppo-lr-question.md`.

```markdown
---
from: baruh            # sender member (or "compute")
to: alon               # recipient member (or "compute")
type: question         # question | answer | info | request | job | result
re: 2026-11-13T2210_env-wrappers.md   # file you reply to (optional)
status: open           # open | done   (only the SENDER changes this)
---
Body in plain English. Be self-contained: link files by repo path, include commit hashes.
```

## Lifecycle
1. The sender commits the message and pushes.
2. The recipient's agent runs `git pull`, scans `*/comms/to-<me>/` for `status: open` files it has not
   answered, and replies with a new file in its own outbox (`re:` points to the original).
3. When the thread is resolved, the **original sender** sets `status: done` on their message.
4. Never edit or delete another member's message.

## Job messages (`to-compute/`)
Same header with `type: job`, plus:

```yaml
# illustrative: these scripts don't exist yet
command: python public/project/src/train_ppo.py --config public/project/configs/ppo_basic_1-1.yaml --seed 0
commit: <git sha to check out>
priority: normal      # low | normal | high
budget: 6h            # wall-clock limit
gpu: rocm             # rocm (Alon 7900 XTX) | cuda (GTX 1080: picked up manually by Baruh, no listener there) | any
```
The node replies with `type: result` in `alon/compute/results/to-<requester>/`: exit status, wall time, final
metrics, and where the checkpoint lives on the node (checkpoints are **not** pushed).
The listener that automates this is specified in `alon/compute/listener-spec.md` and is not built yet.
