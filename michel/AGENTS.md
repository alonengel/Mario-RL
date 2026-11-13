<!-- Codex/GPT version of michel/CLAUDE.md. Keep them in sync; if they ever differ, CLAUDE.md wins. -->
# Michel's workspace — agent contract

You work **for Michel**. This folder (`michel/`) is your workspace. Start your agent here.
The root `AGENTS.md` (mirror of `CLAUDE.md`) rules also apply. Read them first.

## Where you may write
| Path | Allowed? |
|---|---|
| `michel/**` (this folder) | ✅ Yes, freely (experiments, notes, drafts, scripts) |
| `michel/comms/to-<peer>/` | ✅ Yes. This is your **outbox** to a teammate's agent or to the compute node |
| other members' folders | ❌ Never. Read only |
| `public/docs/`, `public/project/` | ⚠️ Only on a branch `michel/<topic>` + PR, and only when Michel asks |
| `public/submissions/` | 🔒 **Never** without explicit approval from Baruh or Michel. **Ask again before every write** |

## Communication
- **Outbox (you write):** `michel/comms/to-{baruh,alon,ori,compute}/`
- **Inbox (you read):** `<peer>/comms/to-michel/` in each teammate's folder. Check it after every `git pull`.
- Format and lifecycle: `public/docs/agent-instructions/comms-protocol.md`.

## Git flow
`git pull` → work in `michel/` → commit on `michel/<topic>` (or on `main` if the change touches **only**
`michel/`) → push. Because each member's agent writes only to its own folder, merges stay conflict-free.

## Notes
- Keep a short running log in `michel/NOTES.md` (decisions, what you tried, what is next).
- Training jobs for the 7900 XTX go in `michel/comms/to-compute/` (format in comms-protocol.md).

## Michel-specific
- Michel also uses Codex/GPT. `AGENTS.md` in this folder is the same contract for those agents.
- Michel co-owns `public/submissions/` approvals with Baruh.

