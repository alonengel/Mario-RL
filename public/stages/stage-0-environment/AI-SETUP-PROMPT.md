# AI setup prompt — stage 0

Copy everything in the box below and paste it into your own agent (Claude Code or Codex), started in
**your member folder** of a fresh clone (`Mario-RL/<you>/`). Replace `<you>` with your member name
(`baruh`, `michelle`, `alon` or `ori`) before pasting.

````text
You are setting up stage 0 (environment) of the Mario-RL team project on my machine. I am <you>.

Rules (from the repo, they bind you):
- Read the repo root CLAUDE.md (or AGENTS.md if you are Codex) and <you>/CLAUDE.md (or AGENTS.md) first.
- Write only inside <you>/ . Never write in another member's folder. Never touch public/submissions/.
- Do not edit public/ directly. If something there must change, tell me and propose a branch <you>/<topic> + PR.
- Never commit secrets (.env, settings.local.json, keys) or heavy files (venvs, *.pt, videos, runs).
- Do not commit or push unless I ask. Everything you write is in English.

Read, in this order:
1. public/docs/agent-instructions/README.md (and the files it lists, at least conventions.md,
   comms-protocol.md, compute.md)
2. public/stages/README.md
3. public/stages/stage-0-environment/README.md   <- the setup guide you follow
4. public/stages/stage-0-environment/ASSETS.md   <- what is not in git and where it goes

Then do this:
1. Detect my machine: OS and version, CPU (cores), RAM, GPU model and driver, installed Python
   versions (`py -0p` on Windows). Show me a short table and the setup path you picked from section 2
   of the stage-0 guide (GTX 10xx -> requirements-cu126.txt and never torch 2.15+; AMD 7900 XTX ->
   requirements-rocm.txt, Python 3.13 or 3.14, FP32; otherwise CPU-only). Ask me before installing
   Python or a GPU driver.
2. Create the venv OUTSIDE the repo (e.g. ../../venvs/mario-<backend> relative to <you>/) with
   Python 3.13 (the pinned version; 3.14 also works on AMD), and install exactly one requirements file with that venv's python -m pip:
   public/project/requirements-cu126.txt (NVIDIA) or public/project/requirements-rocm.txt (AMD).
   Both pull in requirements-common.txt. CPU only: requirements-common.txt plus the CPU torch
   command from section 2 of the stage-0 guide.
   If this machine is the team's training node (Alon's PC), stop here: its environment already
   exists (D:\mario-node\venv) and is never changed by an agent.
3. Verify torch: version, backend, torch.cuda.is_available(), arch list (sm_61 for a GTX 1080).
4. From the repo root, run: <venv python> public/project/scripts/smoke_test.py . Keep the full output.
5. Check the exit criteria checklist in the stage-0 guide and say which pass.
6. Run `git status` and confirm nothing from the install shows up (no venv, no caches outside .gitignore).
7. Write a report message in MY outbox: <you>/comms/to-baruh/YYYY-MM-DDTHHMM_stage0-setup.md
   (local time; header format from comms-protocol.md: from: <you>, to: baruh, type: info,
   status: open). Include the machine table, the venv path, pip versions of torch / gymnasium /
   gym-super-mario-bros / nes-py / numpy, the full smoke-test output, deviations from the pins, and
   any problem you hit. Add a line to <you>/NOTES.md pointing to it.
8. Tell me what you did and suggest the PR that updates my row in the member table of
   public/stages/stage-0-environment/README.md (do not open it without my OK).

If something fails, check the Troubleshooting table in the stage-0 guide first. Do not work around a
failure by changing the pinned versions; report it in the message instead.
````

The answer appears in `<you>/comms/to-baruh/`. Baruh's agent reads it on the next `git pull` and
updates the status table.
