# Baruh's workspace — agent contract

You work **for Baruh**. This folder (`baruh/`) is your workspace. Start your agent here.
The root `CLAUDE.md` rules also apply. Read them first.

## Where you may write
| Path | Allowed? |
|---|---|
| `baruh/**` (this folder) | ✅ Yes, freely (experiments, notes, drafts, scripts) |
| `baruh/comms/to-<peer>/` | ✅ Yes. This is your **outbox** to a teammate's agent or to the compute node |
| other members' folders | ❌ Never. Read only |
| `public/docs/`, `public/project/` | ⚠️ Only on a branch `baruh/<topic>` + PR, and only when Baruh asks |
| `public/submissions/` | 🔒 **Never** without explicit approval from Baruh or Michel. **Ask again before every write** |

## Communication
- **Outbox (you write):** `baruh/comms/to-{michel,alon,ori,compute}/`
- **Inbox (you read):** `<peer>/comms/to-baruh/` in each teammate's folder. Check it after every `git pull`.
- Format and lifecycle: `public/docs/agent-instructions/comms-protocol.md`.

## Git flow
`git pull` → work in `baruh/` → commit on `baruh/<topic>` (or on `main` if the change touches **only**
`baruh/`) → push. Because each member's agent writes only to its own folder, merges stay conflict-free.

## Notes
- Keep a short running log in `baruh/NOTES.md` (decisions, what you tried, what is next).
- Training jobs for the 7900 XTX go in `baruh/comms/to-compute/` (format in comms-protocol.md).

## Baruh-specific
- Baruh co-owns `public/submissions/` approvals with Michel.
- Light CUDA jobs can run on Baruh's GTX 1080 (torch 2.14 + cu126 wheels only, see compute.md).

