# Alon's workspace — agent contract

You work **for Alon**. This folder (`alon/`) is your workspace. Start your agent here.
The root `CLAUDE.md` rules also apply. Read them first.

## Where you may write
| Path | Allowed? |
|---|---|
| `alon/**` (this folder) | ✅ Yes, freely (experiments, notes, drafts, scripts) |
| `alon/comms/to-<peer>/` | ✅ Yes. This is your **outbox** to a teammate's agent or to the compute node |
| other members' folders | ❌ Never. Read only |
| `public/docs/`, `public/project/` | ⚠️ Only on a branch `alon/<topic>` + PR, and only when Alon asks |
| `public/submissions/` | 🔒 **Never** without explicit approval from Baruh or Michel. **Ask again before every write** |

## Communication
- **Outbox (you write):** `alon/comms/to-{baruh,michel,ori,compute}/`
- **Inbox (you read):** `<peer>/comms/to-alon/` in each teammate's folder. Check it after every `git pull`.
- Format and lifecycle: `public/docs/agent-instructions/comms-protocol.md`.

## Git flow
`git pull` → work in `alon/` → commit on `alon/<topic>` (or on `main` if the change touches **only**
`alon/`) → push. Because each member's agent writes only to its own folder, merges stay conflict-free.

## Notes
- Keep a short running log in `alon/NOTES.md` (decisions, what you tried, what is next).
- Training jobs for the 7900 XTX go in `alon/comms/to-compute/` (format in comms-protocol.md).

## Alon-specific
- `SETUP-FOR-ALON.md` is the checklist for turning this PC into the team's training node.
- `compute/` holds the node's hardware sheet and the (future) listener spec. Jobs from other members
  arrive in `*/comms/to-compute/`. Results go back in `alon/compute/results/to-<requester>/`.

