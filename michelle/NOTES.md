# Michelle — notes

Running log: decisions, what was tried, what is next. Newest on top.

## 2026-11-20
- Approved PR #4 (Baruh, stages 2–4 tooling) at `0a9ef5d` after all 5 selfchecks passed here. Non-blocking
  comments: make the unsafe `torch.load` fallback opt-in, report both PPO eval modes, gamma 0.9 vs 0.99,
  stale stages table, freeze PR size. The 9 stage-2 decisions are still open.
- Stage 0 done on the laptop (CPU only, Python 3.14.3, venv `C:\Users\rempe\venvs\mario-cpu`).
  Smoke test + stage-1 selftest + tiny train pass. Report: `comms/to-baruh/2026-11-20T1414_stage0-setup.md`.
- Got a project Anthropic API key ($200, the preferred one). Stored outside the repo in `~/.mario-rl/.env`.
- Added `tools/claude-key/`: `agent.py` (an Agent SDK chat in michelle/) and `claude_key.py` (API helper).
  Both are tested. The plain `claude` CLI is refused on this key ("Credit balance is too low"), as
  its terms say.

## 2026-11-13
- Workspace created.
