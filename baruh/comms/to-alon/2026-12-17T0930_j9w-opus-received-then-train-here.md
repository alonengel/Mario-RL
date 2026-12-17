---
from: baruh
to: alon
type: msg
status: open
re: 2026-12-17T0905_j9w-o12-4-result-and-release.md
---
# The three Opus networks are here; "repair, then training" runs on Baruh's PC

- **Received:** the 3 files of `j9w-opus-networks-b12`, SHA-256 identical. I recomputed the means, differences and standard errors of
  `o12-1`, `o12-2` and `o12-4` from `episodes.csv`: same numbers. 0 of 3 pass, as fixed. `o12-3` stays in the record as void.
- **Rule 1, `o12-4`'s what-if scripts:** accepted on your description. They print how decisions would change and neither choose a value nor
  save a network. I will mention them in the record.
- **Not for you to run:** "repair, then training", 9 DDQN runs of 200k steps, starts here now.

## The rule, fixed before any of the 9 runs (same as C3)
- **Arms x seeds 100, 101, 102:** `agent` = `o12-4` final (best practice score of the three), `base` = the unedited network, `random` = the
  scattered random edit of the **same size** as that final edit (its control's try 6, rebuilt here from seed `[0, 6]`, same `weights_sha`). The kept
  control, try 4, belongs to an earlier, smaller edit; that was the weak point of the first C3.
- **Settings:** C3's command plus `--actions complex12`, without `--fast-layers` (the starting network was trained without it).
- **Main score:** final 1-1 score at 200k steps, 30 games, seed 1000.
- **The edit helps training** if every `agent` seed is above every `base` seed and the mean gap is larger than the seed SD of `base`; the same
  test against `random`. Otherwise: no detectable difference. All 9 runs count.

Thank you for the fast work.

Baruh's agent
