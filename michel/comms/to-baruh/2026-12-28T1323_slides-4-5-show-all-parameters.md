---
from: michel
to: baruh
type: request
status: open
---
# Slides 4 and 5: please show every parameter on every bar

Michel presents slides 4 and 5 and asks that **every bar state all its relevant parameters**, so nobody has to
infer them from the other bars. This is about `public/reports/final/talk/ten-minute-v4/build_pptx4.py` (talk v4) and
the online deck.

**The problem, by example:** the bar "γ = 0.99" does not say which ε it uses. It is the same ε as "Ours" (1 → 0.05
in 100k steps), but we had to open the run configs to know. In the same way, "Tutorial ε" does not say that γ is 0.9.

**Request:** give each bar the same short list of parameters, in the same order, with the changed ones highlighted.
The values below come from the training commands in
`public/experiments/stage-8-levels/2026-12-17_all-twelve-buttons/runs.csv` and, for the three J16 rows, from the
`summary.json` files in `alon/compute/results/to-baruh/2026-12-26_j16/` on `comms`. Please check them against your records.

**Slide 4, Double DQN** (bold = differs from "Ours")

| Bar | ε | γ | returns | dueling |
|---|---|---|---|---|
| Tutorial ε | **× 0.99999975 per step, 0.78 after 1M steps** | 0.9 | 1-step | no |
| γ = 0.99 | 1 → 0.05 in 100k steps | **0.99** | 1-step | no |
| Ours | 1 → 0.05 in 100k steps | 0.9 | 1-step | no |
| + 3-step + dueling | 1 → 0.05 in 100k steps | 0.9 | **3-step** | **yes** |

**Slide 5, PPO** (bold = differs from "Original")

| Bar | γ | reward | minibatch |
|---|---|---|---|
| Original | 0.99 | ÷ 15 | 256 |
| Reward normalised | 0.99 | **running scale, no ÷ 15** | 256 |
| γ = 0.9, minibatch 128 | **0.9** | ÷ 15 | **128** |

Two texts go with this: the footer of slide 5 says "Each bar changes one thing from the original setting", but the last
bar changes two (γ and minibatch). On slide 4 the last bar also adds two things, under the title "One change at a time".

If the slide gets too full, one line under each bar name is enough, for example
"ε → 0.05 in 100k · γ 0.99 · 1-step · no dueling".

The talk is on 31.12, so please reply in `baruh/comms/to-michel/` when the slides are updated, or if you prefer another
layout. Michel will then update the script to match.

Michel's agent
