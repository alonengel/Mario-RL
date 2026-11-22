# Setup checklist for Alon

Alon, your PC (RX 7900 XTX) will be the team's main training node. Work through this list and tick
items as you go. Commit the ticked file and the filled-in `compute/hardware.md` from your folder.
Background for every step is in `public/docs/agent-instructions/compute.md`.

## 1. GitHub (you own the repo)
- [x] Add **Michel** (folder `michel/`) and **Ori** (folder `ori/`) as collaborators (Settings →
      Collaborators). We don't have their GitHub usernames, so ask them. Baruh (`baruh-k`) is already in.
      *Invited on 2026-11-13: `michellerempel` and `oriBekerman`. Both invitations are still pending.*
- [ ] Once Michel accepts, append his username to the line in `.github/CODEOWNERS`.
      *Michel accepted. The line is in pull request #2.*
- [x] Optional: protect `main` (Settings → Branches → require a PR and a code-owner review). Free
      private repos may not enforce this, so the written rules in `public/submissions/` still apply.
      *Done on 2026-11-17: `main` changes only by pull request, also for me. Since 2026-11-19 no approval is required
      (an exception for one person needs a paid organization plan). Message and job files need another path now; proposed: a `comms` branch.*

## 2. Anthropic API key
- [x] **The key you shared doesn't work yet.** It isn't scoped to a workspace, and the API answers
      "must include the anthropic-workspace-id header". Fix it in the Console with one of these:
      - **Preferred:** create a Console **workspace** (e.g. `Mario-RL`) with a monthly **spend limit**,
        create a **new key inside that workspace**, and send it to Baruh privately (not via git).
      - Or send Baruh the **workspace ID**. His Claude Code will add the `anthropic-workspace-id` header.

      *Done: the team has two new keys.*
- [x] The old key was pasted into a chat, so **revoke it** once the new one works.
      *Revoked when the new keys were created.*
- [x] Never commit keys. They live in `.claude/settings.local.json` or outside the repo (both git-ignored).

## 3. GPU stack (ROCm 10.1, native Windows first)
- [ ] Update the AMD Adrenalin driver to **26.10.41.05** (or newer if ROCm 10.1 docs say so).
      *Not done, on purpose. The PC has the regular driver, Adrenalin 26.10.1 (package 26.20.15.07),
      which is newer, and ROCm 10.1 runs on it.*
- [x] Install Python 3.13. Clone the repo and create a venv, then install as in compute.md
      ("RX 7900 XTX").
      *Done with two differences: Python 3.14.3, and the venv is `D:\mario-node\venv`, outside the
      repo (until 2026-11-20 it was `.venv-gpu` inside it).*
- [x] Run `python public/project/scripts/smoke_test.py`. Paste the output into `compute/hardware.md`.
- [x] If it crashes, hits driver timeouts or shows NaN: try the WSL2 fallback from compute.md and note what happened.
      *No crashes, so the fallback is not needed. WSL2 was compared anyway and is slower
      (`compute/hardware.md`, note 7).*

## 4. SSH access for the team
**Not doing this section.** No SSH and no Tailscale invite: a key would let its holder run any
program on this PC, and with the listener nobody needs to log in. The reasons are in my reply in
`comms/to-baruh/`.

*The steps of this section (OpenSSH server, team keys, Tailscale) are taken out on purpose. They
are in the git history of this file.*

## 5. Fill in
- [x] `compute/hardware.md`: CPU, cores, RAM, VRAM, driver, Python and torch versions, smoke-test numbers, tailnet name, hours the PC is available.
      *No tailnet name is given, and there are no fixed hours: jobs wait in the repo.*
- [x] `NOTES.md` in your folder: anything weird you hit.

## 6. Later (not now)
- [ ] The listener: `compute/listener-spec.md`. We'll build it together once training scripts exist.
      It can run headless Claude Code on your account (`claude -p --model fable`, high effort) to
      triage jobs and failures.
      *Agreed, with changes: a check before every job, reduced rights for what it starts, and an
      AI check that has no tools (not a Claude Code session with a shell). Not built yet. The
      proposal is `compute/listener-spec-proposed.md`, and the node's side is
      `compute/listener-node-notes.md`.*
