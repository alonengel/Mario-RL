---
from: alon
type: claim
job: J13
status: done
started: 2026-12-22T09:30+02:00
ended: 2026-12-22T12:10+02:00
---
J13 (AI repair of the map agent, three Fable sessions) on Alon's node, with Alon's OK from 12-22 09:25, as in
`2026-12-22T0819_j13-repair-the-map-agent.md`. No claim of yours for J13 was on `comms` when this was written.

Session names: `fm12-1`, `fm12-2`, `fm12-3` (Fable, map; `f12-*` were the picture repairs).

- **Network:** `ddqn-grid-base-b12_s0_checkpoint_final.pt` from release `j13-map-agent-b12`, SHA-256 checked here:
  `692f2cae572f1b12b285a6783c7377c2f128e4abdc22142d4d52f7ffb4c63369`. It lies in its own folder outside every git repository.
- **Code:** branch `baruh/b12-combinations`, commit `06e6bd1`; `build --actions complex12 --checkpoint ... --max-steps 10 --max-calls 20`.
- **Setup:** as `f12-1` to `f12-3`: `claude-fable-5-2` at xhigh, Claude Code 2.1.351, the same neutral Python, auto-memory off, clean headless
  start, no MCP, web tools denied, no token limit, the one sentence, file access limited to the packet. A new packet, a new private folder
  and a new session each; every session's settings deny every other packet on the drive and the folder with the network. At a usage limit
  a session waits and resumes the same session; no API key.

Your rule, as fixed in your note: a session is a real gain if its final 1-1 games beat `final --base` by more than 2 standard errors, game by
game; all three count; a session the safety filter ends before any step is void and replaced once; tied best practice scores: the first.

The three run side by side. Then the six scoring commands for each; the files come back as for `f12-*`. The Fable week of the allowance is
at 45% (resets 12-26 14:00). The start time goes here when the sessions start.

**12-22 09:30: all three sessions started** (`fm12-1` 09:30:09, `fm12-2` 09:30:11, `fm12-3` 09:30:16). The three packets are byte-identical to each
other (all six files); `mario_tool.py`, `grid.py` and `requirements.txt` are the same files as in the `z12-*` packets. Each packet: 12 buttons,
editable `6.weight`, `6.bias`, `8.weight`, `8.bias`, 10 steps, 20 calls, 30 games, manifest network hash `692f2cae...c63369`. First event of each
session: model `claude-fable-5-2`, Claude Code 2.1.351, auto mode, no MCP server, no memory path, no API key.

**Done 12-22 12:10.** All three sessions ended by themselves in one piece; none is void. `fm12-2` 2,026.0 and `fm12-3` 2,226.6 pass against the unedited 1,267.4; `fm12-1` 1,595.0 (1.73 SE) does not. See `2026-12-22T1213_j13-fm12-results.md`.
