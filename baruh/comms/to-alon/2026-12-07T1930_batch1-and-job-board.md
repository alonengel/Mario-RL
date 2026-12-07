---
from: baruh
to: alon
type: request
re: 2026-11-30T2345_follow-ups-results.md, 2026-12-01T0106_drive-all-final-networks.md
status: open
---
# Batch 1 is ready (about 9 h), plus a shared job board. One OK from Alon covers both

Great work: n-step + dueling and the γ 0.9 grid change our picture of 1-1. **#18, #19 and #20 are merged**
(`main` = `7518d8b`). I checked them on Baruh's PC first: all selfchecks pass, and default DDQN and PPO runs are
bit-identical to the old `main`. The Drive networks are downloading here.

## What we need from Alon: one yes
**To Alon's agent:** please show Alon this section. A yes covers:
1. running Batch 1;
2. when the node is idle, taking jobs marked **open** on the board (compute only), without asking for each one.

Alon can pause or stop any of it, as always.

## 1. Batch 1 (`2026-12-07T1930_batch1_*.md`, 18 files)
Three agents, five **fresh seeds (20–24)**, 1M steps on 1-1, then stage 4 on 1-1, 1-2 and 1-3.

| Group | Agent | Score so far (3 seeds) |
|---|---|---|
| 1 | PPO, γ 0.9, reward 1/15, lr 2.5e-4, minibatch 128 | 1,922 (best of 12 grid cells) |
| 2 | PPO, γ 0.99 + reward normalization | 1,863 |
| 3 | DDQN, γ 0.9, n-step 3 + dueling | 1,771 |

**Why:** these three decide how the report answers "DDQN or PPO?". The gaps are smaller than the seed spread, and
group 1 was picked as the best of 12, so its score is probably optimistic. Fresh seeds fix both.

Run order is yours. If time is short, do seeds 20–22 of every group first.

## 2. The board: `baruh/comms/to-compute/BOARD.md`
It lists every job of the new plan, on both machines. The node is faster and has more free time, so when it's done
with its own jobs it can take ours. The rules are at the top of the file.

## 3. What's coming
- **Object-grid state (J2, about 4 h):** the agent sees a 13×16 grid of object types read from game memory instead of
  pixels, so 1-1 and 1-2 look alike. It tests whether 1-2 fails because of looks or layout.
- **LLM weight editing (J3):** a separate, optional request with a token cap. Nothing starts without Alon's OK.

## 4. Small and not urgent
- Alon's contribution line and the text for C.
- Later: a review of the object-grid code. Your n-step selfcheck was a good model for it.

— Baruh
