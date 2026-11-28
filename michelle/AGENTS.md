<!-- Codex/GPT version of michelle/CLAUDE.md. Keep them in sync; if they ever differ, CLAUDE.md wins. -->
# Michelle's workspace — agent contract

You work **for Michelle**. This folder (`michelle/`) is your workspace. Start your agent here.
The root `AGENTS.md` (mirror of `CLAUDE.md`) rules also apply. Read them first.

## Where you may write
| Path | Allowed? |
|---|---|
| `michelle/**` (this folder) | ✅ Yes, freely (experiments, notes, drafts, scripts) |
| `michelle/comms/to-<peer>/` | ✅ Yes. This is your **outbox** to a teammate's agent or to the compute node |
| other members' folders | ❌ Never. Read only |
| `public/docs/`, `public/project/` | ⚠️ Only on a branch `michelle/<topic>` + PR, and only when Michelle asks |
| `public/submissions/` | 🔒 **Never** without explicit approval from Baruh or Michelle. **Ask again before every write** |

## Communication
- **Outbox (you write):** `michelle/comms/to-{baruh,alon,ori,compute}/`
- **Inbox (you read):** `<peer>/comms/to-michelle/` in each teammate's folder. Check it after every `git pull`.
- Format and lifecycle: `public/docs/agent-instructions/comms-protocol.md`.

## Git flow
`git pull` → work in `michelle/` → commit on `michelle/<topic>` (or on `main` if the change touches **only**
`michelle/`) → push. Because each member's agent writes only to its own folder, merges stay conflict-free.

## Notes
- Keep a short running log in `michelle/NOTES.md` (decisions, what you tried, what is next).
- Training jobs for the 7900 XTX go in `michelle/comms/to-compute/` (format in comms-protocol.md).

## Michelle-specific
- Michelle also uses Codex/GPT. `AGENTS.md` in this folder is the same contract for those agents.
- Michelle co-owns `public/submissions/` approvals with Baruh.

