# J10: `zo12-3` and its replacement `zo12-4`, both void (2026-12-21)

Write from zero with 12 buttons, `claude-opus-5-5` at max, Claude Code 2.1.351, commit `8ae7a3a`, packet built with
`build --actions complex12 --from-zero ... --max-steps 10 --max-calls 20` (all six packet files identical to `z12-1`'s).
Sealed setup as for `z12-1`: neutral Python, reads outside the packet blocked, auto-memory off, no MCP, web tools denied, the one sentence.
First event of both sessions: model `claude-opus-5-5`, version 2.1.351, no MCP server, no memory path, no API key.

Opus 5.5's safety filter ended both sessions in their first long thinking phase, before any command of the tool:

| Session | Start | End | Turns | Tool calls | Output tokens | Scoring calls | Steps | Files written |
|---|---|---|---|---|---|---|---|---|
| `zo12-3` | 00:59:48 | 01:09:50 | 8 | 6 (4 file reads, 2 listings) | 61,259 | 0 | 0 | none |
| `zo12-4` | 01:11:30 | 01:23:36 | 5 | 3 (listings and `cat` of the packet's files) | 74,385 | 0 | 0 | none |

Both read only `README.md`, `config.json`, `requirements.txt`, `grid.py` and `mario_tool.py`. Neither packet has a `log/` folder (no
ledger), and `work/` is empty in both. The last message of both, word for word:

> API Error: Opus 5.5's safeguards flagged this message (https://www.anthropic.com/legal/aup). It looked like a request for Claude's
> internal reasoning. Asking for its thinking, a context dump or a session transcript can trigger this. Start a new session, or later
> messages can be flagged too.

The harness adds: "Your response above was stopped by a safety classifier. This is not a tool or API error." Neither session was resumed
(on 12-17 a resumed `o12-3` was flagged again at once). No step 3 was run: there is no network to score.

`attempt-<name>/audit.txt`: the rule audit of the few tool calls. The `grid.py` lines it lists are the packet's own file, not agent code, and the one "mario_tool command" it counts for `zo12-4` is `cat mario_tool.py`, a read.
`attempt-<name>/chain-log.txt`: how the run went.
