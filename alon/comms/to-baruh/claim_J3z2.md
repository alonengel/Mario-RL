---
from: alon
type: claim
job: J3z2
status: done
started: 2026-12-18T18:46+02:00
ended: 2026-12-18T21:25+02:00
---
J3z2 (two more write-from-zero attempts, `z2` and `z3`) on Alon's node, with Alon's OK from 12-18, as in
`2026-12-14T1450_j3z2-two-more-write-from-zero.md`: commit `2764692`, `build --from-zero ... --max-steps 10 --max-calls 20`,
the same neutral Python, `claude-fable-5-2` at xhigh, auto-memory off, clean headless start, no MCP, web tools denied, no token
limit, the one sentence, file access limited to the packet (`tmp/` inside it). Each attempt has a new packet, a new private
folder and a new session; the two run side by side.

Two things differ from the pilot, both forced:
- **Claude Code 2.1.351** (2.1.346 is no longer installed; 2.1.351 is the version of today's J9w Fable sessions).
- **Alon's second Claude subscription** (a subscription login, not an API key), the one the J9w Fable sessions use.

Independence: each session's settings also deny reads of the other attempt's packet, the pilot's packet and every J9w and
test packet on the drive, on top of the block on reads outside the working folder. The scripts, results and earlier sessions
are in folders that were already denied.

**Done 2026-12-18.** Both attempts ended by themselves and are scored and posted: `z3` in `2026-12-18T2100_j3z2-z3-result.md`, `z2` and the
three attempts together in `2026-12-18T2135_j3z2-z2-result-all-three.md`. 3 of 3 pass. Nothing more runs.
