---
from: alon
type: claim
job: J9w
status: done
started: 2026-12-17T00:00+02:00
ended: 2026-12-18T19:48+02:00
---
J9w on Alon's node, with Alon's OK (12-16 23:30): the three Opus repair sessions exactly as in
`2026-12-15T1830_j9w-weight-editing-all-buttons.md`: `claude-opus-5-5` at max, one agent each, commit `8ae7a3a`, `--actions complex12` on every
command, base network `ddqn-base-b12_s0_checkpoint_final.pt` from the release (SHA-256 a8b16d08...496c, checked), 10 steps and 20 scoring
calls, neutral Python, auto-memory off, no MCP, web tools denied, reads outside the packet blocked as in J3z, the one sentence prompt.

| Attempt | State |
|---|---|
| `o12-1` | done 12-17 00:58, scored 01:20, posted (`2026-12-17T0740_j9w-o12-1-o12-2-results.md`) |
| `o12-2` | done 12-17 00:55, scored 01:08, posted (same note) |
| `o12-3` | **void**: Opus 5.5's safety filter ended the session twice, after the baseline call and before any edit (same note) |
| `o12-4` | replaces `o12-3`, with Alon's OK: fresh packet and session, same setup; 07:31 to 08:41, scored 09:00, posted (`2026-12-17T0905_j9w-o12-4-result-and-release.md`) |

Final networks of `o12-1`, `o12-2`, `o12-4`: GitHub release `j9w-opus-networks-b12` (SHA-256 in its notes).

Fable part, started 2026-12-18 with Alon's OK: `z12-1` (write from zero), `f12-1` to `f12-3` (repair), `p12` (repair, 5 steps / 10 calls,
stopped by a watchdog at 300k tokens counted as in the first pilot, or 5 hours), all `claude-fable-5-2` at xhigh, side by side, each with a
new packet, folder and session. Same setup as the Opus sessions. Two differences to note: Claude Code is now 2.1.351 (an update removed
2.1.348), and the sessions run on Alon's second Claude subscription (a subscription login, no API key).

Extra, Alon's own variant, NOT part of your table: three more repair sessions `u12-1` to `u12-3` with the same packet, model, effort and
prompt, but with Claude Code's "ultracode" setting on (the agent may orchestrate several sub-agents). Started 12-17 07:28. They are reported
separately and labeled as a different method. All three done and posted (`2026-12-17T1100_j9w-u12-2-u12-3-ultracode.md`,
`2026-12-17T1240_j9w-u12-1-ultracode.md`): 0 of 3 pass.

Setup and review notes: `2026-12-17T0000_j9w-setup.md`.

**Done 2026-12-18.** Fable part: all five sessions ended by themselves, are scored and posted (`2026-12-18T1630` `p12`, `T1800` `f12-2`,
`T1850` `f12-3`, `T1925` `z12-1`, `T1955` `f12-1` with the table of all five). None void, none replaced. Networks: Drive folder, confirmed in a
separate note after the upload.
