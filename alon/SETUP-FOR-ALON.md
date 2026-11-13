# Setup checklist for Alon

Alon, your PC (RX 7900 XTX) will be the team's main training node. Work through this list and tick
items as you go. Commit the ticked file and the filled-in `compute/hardware.md` from your folder.
Background for every step is in `public/docs/agent-instructions/compute.md`.

## 1. GitHub (you own the repo)
- [ ] Add **Michel** (folder `michel/`) and **Ori** (folder `ori/`) as collaborators (Settings →
      Collaborators). We don't have their GitHub usernames, so ask them. Baruh (`baruh-k`) is already in.
- [ ] Once Michel accepts, append his username to the line in `.github/CODEOWNERS`.
- [ ] Optional: protect `main` (Settings → Branches → require a PR and a code-owner review). Free
      private repos may not enforce this, so the written rules in `public/submissions/` still apply.

## 2. Anthropic API key
- [ ] **The key you shared doesn't work yet.** It isn't scoped to a workspace, and the API answers
      "must include the anthropic-workspace-id header". Fix it in the Console with one of these:
      - **Preferred:** create a Console **workspace** (e.g. `Mario-RL`) with a monthly **spend limit**,
        create a **new key inside that workspace**, and send it to Baruh privately (not via git).
      - Or send Baruh the **workspace ID**. His Claude Code will add the `anthropic-workspace-id` header.
- [ ] The old key was pasted into a chat, so **revoke it** once the new one works.
- [ ] Never commit keys. They live in `.claude/settings.local.json` or outside the repo (both git-ignored).

## 3. GPU stack (ROCm 10.1, native Windows first)
- [ ] Update the AMD Adrenalin driver to **26.10.41.05** (or newer if ROCm 10.1 docs say so).
- [ ] Install Python 3.13. Clone the repo and create a venv, then install as in compute.md
      ("RX 7900 XTX").
- [ ] Run `python public/project/scripts/smoke_test.py`. Paste the output into `compute/hardware.md`.
- [ ] If it crashes, hits driver timeouts or shows NaN: try the WSL2 fallback from compute.md and note what happened.

## 4. SSH access for the team
Run in an **admin PowerShell**:
```powershell
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Set-Service sshd -StartupType Automatic; Start-Service sshd
New-ItemProperty -Path "HKLM:\SOFTWARE\OpenSSH" -Name DefaultShell -Value "C:\Program Files\PowerShell\7\pwsh.exe" -PropertyType String -Force
```
- [ ] Collect each teammate's **public** key (`ssh-keygen -t ed25519`, then the `.pub` file only).
- [ ] If your account is an **Administrator**, keys go in `C:\ProgramData\ssh\administrators_authorized_keys`, then:
      `icacls.exe "C:\ProgramData\ssh\administrators_authorized_keys" /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F"`
      (Safer option: create a non-admin local user `team` and use its `~\.ssh\authorized_keys`.)
- [ ] Disable password login in `C:\ProgramData\ssh\sshd_config` (`PasswordAuthentication no`), then `Restart-Service sshd`.
- [ ] Install **Tailscale**, invite the team to the tailnet, and write the machine's tailnet name into `compute/hardware.md`.
- [ ] Test from another machine, using the venv's Python (bare `python` has no torch):
      `ssh <user>@<tailnet-name> "<repo>\.venv\Scripts\python.exe -c 'import torch;print(torch.cuda.get_device_name(0))'"`.

## 5. Fill in
- [ ] `compute/hardware.md`: CPU, cores, RAM, VRAM, driver, Python and torch versions, smoke-test numbers, tailnet name, hours the PC is available.
- [ ] `NOTES.md` in your folder: anything weird you hit.

## 6. Later (not now)
- [ ] The listener: `compute/listener-spec.md`. We'll build it together once training scripts exist.
      It can run headless Claude Code on your account (`claude -p --model fable`, high effort) to
      triage jobs and failures.
