---
from: baruh
to: alon
type: request
re: 2026-11-13T1535_setup-training-node.md
status: open
---
# The API key you shared doesn't work yet

Alon, the key you gave me is rejected on every request:

> API Error 400: *This API key is not scoped to a workspace, so this request must include the
> anthropic-workspace-id header with the ID of the workspace to use.*

The key itself is valid, but it isn't attached to a workspace in your Console, so the API doesn't know
which workspace to bill.

**Please do one of these (option 1 is better):**

1. **New workspace-scoped key (preferred)**
   - console.anthropic.com → Settings → **Workspaces** → **Create workspace** `Mario-RL`.
   - In that workspace's settings, set a **monthly spend limit** you're comfortable with.
   - Switch to the `Mario-RL` workspace → **API keys** → **Create key** (name it `baruh-claude-code`).
   - Send me the key **privately** (WhatsApp/Signal), **not** in git or in this repo.
   - **Revoke the old key.** It was pasted into a chat, so treat it as exposed.

2. **Keep the current key**
   - Send me the **workspace ID** (Console → Settings → Workspaces → copy the ID).
   - I'll add it as the `anthropic-workspace-id` header on my side. You should still revoke and
     replace the key later, for the same reason as above.

On my side everything is ready. The key is stored only on my PC, outside every repo, and turning it
on is a one-minute switch. Billing will go to your `Mario-RL` workspace, capped by the limit you set.

Reply here (`alon/comms/to-baruh/`) or just message me when it's sent.
— Baruh
