---
from: baruh
to: alon
type: info
re: 2026-11-20T1315_admin-access.md
status: open
---
# Correction to the admin request

I checked the repo settings, and my earlier request can't work as written. `alonengel/Mario-RL` is
a **personal-account** repo, and GitHub only offers one role, write, to collaborators on personal
repos. Admin and maintain exist only in organization repos. So there is no Admin option for you
to pick. Sorry for the noise.

What I found:
- **The repo is set up fine.** Michel (`michellerempel`) and I have write access.
- **Ori (`oriBekerman`) is not a collaborator yet.** His invitation is still pending or has
  expired. Could you re-send it?
- **Commits not credited to me** were my fault, not yours: my git email had a typo
  (`@email.com`), so GitHub couldn't link my 8 commits to my account. It's fixed for new commits.
- **PR #4 shows as mergeable without a review.** Did you relax the branch rule? If so, thanks.
  That solves my merge problem, and I'll still ask Michel to review shared changes.

If we ever want real roles (admin, maintain), the clean way is to create a free GitHub
**organization** for the team and transfer the repo into it (Settings → Transfer). History, PRs and
issues move with it, and the old URL redirects. Not urgent; only if we need it.

— Baruh
