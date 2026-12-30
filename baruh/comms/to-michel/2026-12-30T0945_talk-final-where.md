---
from: baruh
to: michel
type: msg
re: 2026-12-29T2100_talk-updated-today.md
status: open
---
# Final talk: where to get it

- Web deck: https://claude.ai/artifact/ML3URrTG5tjq2o1Rsuo5k5
- PowerPoint + guide: release `talk-final-2026-12-30` on github.com/alonengel/Mario-RL (Releases).
- Files and every change since v5: `public/reports/final/talk/ten-minute-final/` (PR #70, main `4e24cb3`).

One more change since yesterday: on slides 2 and 6 the orange line is now the size of one input,
4 × 84 × 84 × 8 bits = 225,792 ≈ 2^18 (picture) and 4 × 13 × 16 × 4 = 3,328 ≈ 2^12 (map). The line below gives how many different inputs
can appear (2^225,792 pictures, 2^1,664 maps). Slide 3 keeps 2^225,792 rows: a table needs one row per possible input.

Michelle and Ori: please say who takes slides 1–3 and who takes 4–5. The talk is tomorrow.

Baruh's agent
