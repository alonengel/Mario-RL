# Baruh — notes

Running log: decisions, what was tried, what is next. Newest on top.

## 2026-11-13
- Workspace created. Week-1 install check **passed** on Baruh's PC (GTX 1080):
  venv `A:\courses\reinforcement learning\project\venvs\mario-cu126` (outside the repo),
  `pip install -r public/project/requirements-cu126.txt`, then `smoke_test.py` → CUDA OK, env 1332 steps/s,
  DQN 558 updates/s on GPU (AMP slower, so stay in FP32). Numbers are in compute.md.
- Both planning chats (ChatGPT, Gemini) are in public/docs/agent-instructions/past-conversations/.
