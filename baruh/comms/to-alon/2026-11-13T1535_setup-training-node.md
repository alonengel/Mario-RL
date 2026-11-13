---
from: baruh
to: alon
type: request
status: open
---
# Alon: set up your PC as the team's training node

Hi Alon. Everything you need is in this one file:
- **Part A:** a few things only you can do by hand (≈10 min).
- **Part B:** bootstrap commands for a PC with nothing installed.
- **Part C:** one prompt to paste into Claude Code. It does the rest and fills in everything.
- **Part D:** what to send back.

The full background is in `alon/SETUP-FOR-ALON.md`, but you don't need to read it first. The prompt in
Part C works through it for you.

---

## Part A — only you can do these (by hand, in the browser)

1. **GitHub → `alonengel/Mario-RL` → Settings → Collaborators.** Invite Michel and Ori (ask them for
   their GitHub usernames). Baruh (`baruh-k`) is already in.
2. **Anthropic Console (console.anthropic.com):** the key you gave Baruh fails with *"This API key is
   not scoped to a workspace"*.
   - Settings → Workspaces → create a workspace named `Mario-RL` and set a monthly **spend limit**.
   - Inside that workspace, create a new API key. Send it to Baruh **privately**
     (WhatsApp/Signal, never through git).
   - Revoke the old key (it was pasted into a chat).
3. **Tailscale (tailscale.com):** create an account if you don't have one. You'll invite the team
   from the admin console after Part C installs it.

## Part B — bootstrap (Windows, nothing installed yet)

Open **PowerShell as Administrator** and run:

```powershell
winget install --id Git.Git -e
winget install --id GitHub.cli -e
winget install --id Python.Python.3.13 -e
winget install --id Microsoft.PowerShell -e
winget install --id tailscale.tailscale -e
irm https://claude.ai/install.ps1 | iex      # Claude Code (native Windows installer)
```

Close PowerShell and open a new **normal** one (so PATH refreshes), then:

```powershell
gh auth login                                # GitHub.com → HTTPS → login with browser
mkdir C:\work -Force; cd C:\work
gh repo clone alonengel/Mario-RL
cd Mario-RL\alon
claude                                       # log in with your Claude account (the one with Fable)
```

Inside Claude Code, run `/model fable` (press `s` to apply it to this session only), set high effort
with `/effort`, then paste the prompt from Part C.

## Part C — paste this whole block into Claude Code

```text
You are setting up my Windows PC (AMD Radeon RX 7900 XTX) as the training node for our team's
reinforcement-learning project (Super Mario, PyTorch). I am Alon. You are running in
C:\work\Mario-RL\alon. Assume nothing beyond Git, GitHub CLI, Python 3.13, PowerShell 7, Tailscale and
Claude Code is installed. Ask me before anything that needs admin rights, a reboot, or a driver install.

Read first, and follow the rules exactly:
  ..\CLAUDE.md (root rules), .\CLAUDE.md (my folder),
  .\SETUP-FOR-ALON.md (the checklist), ..\public\docs\agent-instructions\compute.md (exact versions).
Write ONLY inside alon\ (plus the venv outside the repo). Never touch public\submissions\.
Never commit secrets.

Then do the checklist in SETUP-FOR-ALON.md, sections 3-5, step by step:
1. GPU stack: check my AMD Adrenalin driver version (Get-CimInstance Win32_VideoController). If it is
   older than the ROCm 10.1 driver listed in compute.md, tell me exactly what to download and wait for
   me. Then create a venv OUTSIDE the repo at C:\work\venvs\mario-rocm (py -3.13) and install
   ..\public\project\requirements-rocm.txt.
2. Run ..\public\project\scripts\smoke_test.py with that venv. If it crashes, hits a driver timeout or
   shows a non-finite loss, try the WSL2 fallback from compute.md, and tell me before installing WSL.
3. SSH: install and enable Windows OpenSSH Server, set PowerShell 7 as the default shell, and disable
   password login. Check whether my account is an Administrator and use the correct
   authorized_keys location (with the icacls fix), as described in SETUP-FOR-ALON.md. Create
   alon\compute\team-ssh-keys.md explaining how teammates send me their PUBLIC keys.
4. Tailscale: run `tailscale up`, let me log in, and report the machine's tailnet name.
5. Fill in alon\compute\hardware.md completely: CPU model/cores, RAM, GPU, driver, ROCm/torch
   versions, Python version, native vs WSL path, tailnet name, SSH user, plus the full smoke-test
   output. Ask me for the hours the PC is usually free.
6. Tick the finished items in SETUP-FOR-ALON.md, and log anything unusual in alon\NOTES.md.
7. Write the reply message alon\comms\to-baruh\<YYYY-MM-DDTHHMM>_setup-done.md using the format in
   ..\public\docs\agent-instructions\comms-protocol.md (type: answer,
   re: 2026-11-13T1535_setup-training-node.md). Include a summary, the smoke-test numbers, the tailnet
   name, the SSH user, and anything still blocked.
8. git add only alon\ files, commit "chore(alon): set up training node", git pull --rebase, git push.
Finish by listing what you did and what (if anything) still needs me.
```

## Part D — what Baruh needs back

| Item | How |
|---|---|
| New workspace-scoped API key | privately (not git) |
| Michel + Ori invited | just tell us |
| `alon/compute/hardware.md` filled + smoke-test output | pushed by the prompt |
| Reply message `alon/comms/to-baruh/..._setup-done.md` | pushed by the prompt |
| Tailscale invite for Baruh's account | Tailscale admin console → Users → Invite |

Thanks! When this is done, the team can send training jobs to your GPU.
— Baruh
