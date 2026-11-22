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

## Where a message goes: the `comms` branch or a work PR
`main` is protected: it changes only through pull requests. So a message takes one of two routes:
- **On the `comms` branch:** everything that should not wait for a merge, such as questions,
  answers, job files and the node's results. Everyone pushes to `comms` directly, with no PR.
- **Inside a work PR:** a message about a piece of work (its report, a question about it) is
  committed on that work's branch, in your own outbox, and arrives with the PR.

`comms` holds only the `*/comms/` folders and `alon/compute/results/`, never code. It is protected
only against force pushes and deletion. Code and docs stay on `main`.

### Using `comms`
Once per clone, from the repo root, check `comms` out next to your clone:
```
git fetch origin
git worktree add ../Mario-RL-comms comms
```
To send a message:
1. In `../Mario-RL-comms`, run `git pull --rebase origin comms`.
2. Add the file in your own outbox and commit it.
3. Run `git push origin comms`.

If GitHub refuses the push because someone pushed first, run `git pull --rebase origin comms` and
push again. That never conflicts, because everyone writes only in their own folder. Never force-push.

### Checking your inbox
After every `git fetch origin`, look for new files in `*/comms/to-<me>/` in three places:
- `origin/comms`: `git ls-tree -r --name-only origin/comms`, then `git show origin/comms:<path>`;
- `origin/main`: messages that arrived with merged PRs;
- open PRs: `gh pr list`, then the files each PR adds under `*/comms/to-<me>/`.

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
1. The sender commits the message on `comms` (or in the work's PR) and pushes.
2. The recipient's agent checks its inbox (above) for `status: open` files it has not answered, and
   replies with a new file in its own outbox (`re:` points to the original).
3. When the thread is resolved, the **original sender** sets `status: done` on their message: with a
   push to `comms` if the message lives there, or in their next PR if it lives on `main`.
4. Never edit or delete another member's message.

## Job messages (`to-compute/`)
Job files go on `comms`, in `<me>/comms/to-compute/`. Same header with `type: job`, plus:

```yaml
# illustrative: the listener that reads these is not built yet
command: python public/project/scripts/train_ppo.py --out {out} --seed 0 --total-steps 1000000
commit: <git sha on main to check out>
priority: normal      # low | normal | high
budget: 6h            # wall-clock limit
gpu: rocm             # rocm (Alon 7900 XTX) | cuda (GTX 1080: picked up manually by Baruh, no listener there) | any
```
- The listener reads job files only from `comms` and pushes results only there. The code a job runs
  comes from `main`, or from the commit the job names, never from `comms`.
- It checks that the GitHub account that pushed a job file owns that folder. The `from:` line alone
  proves nothing.
- The node replies with `type: result` in `alon/compute/results/to-<requester>/` on `comms`: exit
  status, wall time, final metrics, and where the checkpoint lives on the node (checkpoints are
  **not** pushed).
- The listener is specified in `alon/compute/listener-spec.md` and is not built yet. Until it is,
  Alon's agent runs jobs by hand through the node's restricted start.
