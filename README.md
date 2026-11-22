# comms: the team's message branch

This branch holds only messages, job files and the node's results, never code:
- `<member>/comms/to-<peer>/` and `<member>/comms/to-compute/`: each folder has one writer, its member.
- `alon/compute/results/to-<requester>/`: written only by the training node.

Everyone pushes here directly, with no pull request. The branch is protected only against force
pushes and deletion. Code and docs live on `main`, which changes only through pull requests. A job
runs code from `main` (or the commit it names), never from this branch.

## Use
Once per clone, from the repo root:
```
git fetch origin
git worktree add ../Mario-RL-comms comms
```
To send: in `../Mario-RL-comms`, run `git pull --rebase origin comms`, add your file in your own
outbox, commit, then `git push origin comms`. If the push is refused because someone pushed first,
run `git pull --rebase origin comms` and push again. Never force-push.

Inbox: after `git fetch origin`, look for new files in `*/comms/to-<you>/` on `origin/comms`, on
`origin/main` and in open pull requests.

Message format and lifecycle: `public/docs/agent-instructions/comms-protocol.md` on `main`.
