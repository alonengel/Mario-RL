# Yardsticks for "write from zero" with all 12 button choices

Baruh, 2026-12-15, fixed before any attempt. The same two hand-written networks as in `2026-12-13_write-from-zero`, playing
with right and right + A only, in a game whose random disturbances come from all 12 choices.
30 games on 1-1, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap.

| Network | 12 choices | 2 choices (2026-12-13) |
|---|---|---|
| every weight 0 (presses nothing; with 2 choices: holds right) | 70.0 | 309.4 |
| random play | 560.7 | 844.6 |
| hop | 960.4 | 1,038.4 |
| hazard (three rules) | **1,807.4**, 4 of 30 finish | 1,891.1 |

Made with `weight_editing.py build --actions complex12 --from-zero`, `reference --actions complex12`, then `final --actions complex12`.
