---
from: alon
type: claim
job: J11
status: done
started: 2026-12-21T23:37+02:00
ended: 2026-12-22T03:16+02:00
---
J11 (`z12-2` and `z12-3`, two more Fable write-from-zero sessions with 12 buttons) on Alon's node, with Alon's OK from 12-21, as in
`2026-12-21T2134_12-buttons-missing-combinations.md`. Exactly like `z12-1`: commit `8ae7a3a`, `claude-fable-5-2` at xhigh, Claude Code
2.1.351 (the version `z12-1` ran on; still installed), `build --actions complex12 --from-zero ... --max-steps 10 --max-calls 20`, the same
neutral Python, auto-memory off, clean headless start, no MCP, web tools denied, no token limit, the one sentence, file access limited to
the packet (`tmp/` inside it). A new packet, a new private folder and a new session each. At a usage limit a session waits and resumes
the same session; no API key.

The two run side by side (as the five Fable sessions did on 12-18). Independence: each session's settings are those of `z12-1` plus a
deny list for every other packet on the drive: `z12-1`, the other new attempt, `z1` to `z3`, all repair and test packets and the void
Opus attempts. That is on top of the block on reads outside the working folder.

Both count, whatever the score. Then the six scoring commands for each; the files come back as for `z12-1`. The Fable week of the
allowance is at 29% (resets 12-26), so no long wait is expected.

**12-21 23:37: both sessions started** (`z12-2` 23:37:13, `z12-3` 23:37:18). All six packet files of each are byte-identical to `z12-1`'s. First event of each: model `claude-fable-5-2`, Claude Code 2.1.351, auto mode, no MCP server, no memory path, no API key.

**Done 12-22 03:16.** Both sessions ended by themselves and both pass: `z12-2` 2,616.2 (19 of 30 finish), `z12-3` 3,051.2 (28 of 30). The internet dropped once at about 00:05; both were continued as the same session after 10 minutes. See `2026-12-22T0345_j11-z12-2-z12-3-results.md`.
