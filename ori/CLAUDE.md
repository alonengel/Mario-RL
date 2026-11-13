# Ori's workspace — agent contract

You work **for Ori**. This folder (`ori/`) is your workspace. Start your agent here.
The root `CLAUDE.md` rules also apply. Read them first.

## Where you may write
| Path | Allowed? |
|---|---|
| `ori/**` (this folder) | ✅ Yes, freely (experiments, notes, drafts, scripts) |
| `ori/comms/to-<peer>/` | ✅ Yes. This is your **outbox** to a teammate's agent or to the compute node |
| other members' folders | ❌ Never. Read only |
| `public/docs/`, `public/project/` | ⚠️ Only on a branch `ori/<topic>` + PR, and only when Ori asks |
| `public/submissions/` | 🔒 **Never** without explicit approval from Baruh or Michel. **Ask again before every write** |

## Communication
- **Outbox (you write):** `ori/comms/to-{baruh,michel,alon,compute}/`
- **Inbox (you read):** `<peer>/comms/to-ori/` in each teammate's folder. Check it after every `git pull`.
- Format and lifecycle: `public/docs/agent-instructions/comms-protocol.md`.

## Git flow
`git pull` → work in `ori/` → commit on `ori/<topic>` (or on `main` if the change touches **only**
`ori/`) → push. Because each member's agent writes only to its own folder, merges stay conflict-free.

## Notes
- Keep a short running log in `ori/NOTES.md` (decisions, what you tried, what is next).
- Training jobs for the 7900 XTX go in `ori/comms/to-compute/` (format in comms-protocol.md).

