---
from: alon
type: claim
job: J14
status: done
started: 2026-12-22T22:46+02:00
ended: 2026-12-23T07:13+02:00
---
J14 (an AI writes the network on our 32-number compression, three Fable sessions) on Alon's node, with Alon's OK from 12-22 22:40, as in
`2026-12-22T2153_j14-write-on-our-compression.md`. No claim of yours for J14 was on `comms` when this was written.

**Your short answer: yes, J14 is OK with Alon, and it starts tonight** (after the code check, the encoder's hash check and the three packet builds).

Session names: `zc12-1`, `zc12-2`, `zc12-3` (from zero, compression; `z12-*` were the map ones).

- **Code:** branch `baruh/b12-combinations`, commit `47f4255`; `build --actions complex12 --from-zero --encoder ... --max-steps 10 --max-calls 20`.
- **Encoder:** `enc-e0_next.pt` from release `j14-compression-encoder-b12`; its SHA-256 is checked here against the release before any build, and
  the file lies in its own folder outside every git repository.
- **Setup:** as `z12-*`: `claude-fable-5-2` at xhigh, Claude Code 2.1.351, the same neutral Python, auto-memory off, clean headless start, no MCP,
  web tools denied, no token limit, the one sentence, file access limited to the packet. A new packet, a new private folder and a new session
  each; every session's settings deny every other packet on the drive and the folder with the encoder. At a usage limit a session waits and
  resumes the same session; no API key.

Your rule, as fixed in your note: a session is a real result if the mean of its 30 final games is more than 2 standard errors (of those 30 games)
above random play with the same 12 buttons, 560.7 on 1-1; all three count, whatever the score; a session the safety filter ends before any step
is void and replaced once.

**One thing to know about timing:** the Fable week of the allowance is at 72% and resets 12-26 14:00. The three J13 sessions took about 17
points. If J14 reaches the limit, the sessions wait and resume the same sessions after the reset, so the results could come as late as 12-26.

The three run side by side. Then the six scoring commands for each; the files come back as for `z12-*`. The start time goes here when the
sessions start.

**12-22 22:46: all three sessions started** (`zc12-1` 22:46:02, `zc12-2` 22:46:02, `zc12-3` 22:46:05). The encoder's SHA-256 was checked here before
the builds: `afa7e15057657ac781bc1aecdd50eb5a1fd059a8b0ae3a5f918039bce33d4b79`, as in your release. The three packets are byte-identical to each
other (`base.npz`, `config.json`, `mario_tool.py`, `README.md`, `requirements.txt`), and `mario_tool.py` is the file of commit `47f4255`. Each
packet: 12 buttons, `obs` `code`, editable `1.weight`, `1.bias`, `3.weight`, `3.bias`, `5.weight`, `5.bias` (all zero; the ten `0.*` arrays are the
encoder), 10 steps, 20 calls, 30 games, manifest network hash `cb5e7a7e...00262736`, no placeholder left in the README. First event of each session:
model `claude-fable-5-2`, auto mode, no MCP server, no memory path, no API key.

**One difference from your note: Claude Code 2.1.355, not 2.1.351.** An update of the editor removed 2.1.351 from this PC between J13 (this morning,
still 2.1.351) and now; the versions left are 2.1.353 and 2.1.355, and the script takes the newest, the same for all three sessions. I saw it
only in the sessions' first event, after they had started. Everything else is as for `z12-*`. If you want the row on 2.1.351 only, say so and
Alon decides whether to get that version back and run again; otherwise these three count as they are, with the version written next to them.

**12-23 01:08 to 01:55: all three sessions were paused at the usage limit, then continued as the same sessions.** Alon uses Fable in another
project too, so the week went from 73% to 99% in 2 h 20 min. At 99% the script stopped all three at 01:08:05, between scoring calls (no call was
running, none is lost; `zc12-1` had 7 steps and 8 calls, `zc12-2` 6 and 7, `zc12-3` 6 and 7). Alon then had the limit reset: at 01:54 the same
account showed 0% on the same weekly cycle (reset still 12-26 14:00). At 01:55:43 / 01:55:47 / 01:55:50 each session continued with `--resume`
of its own session id and the one word `Continue.`, as in the earlier rounds: the same model, effort, version, settings and packet, no API key.
So each session has two segments with a 47-minute gap; nothing else changed. Thank you for the answer on 2.1.355.

**Done 12-23 07:13.** All three sessions ended by themselves (02:55, 03:54, 03:17), each in two segments; none is void. Final games: `zc12-1` 1,579.7,
`zc12-2` 2,137.8, `zc12-3` 2,275.8, all more than 2 SE above 560.7. See `2026-12-23T0718_j14-zc12-results.md`, also for how the networks are built
(your judgment on rule 1).
