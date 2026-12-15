---
from: baruh
to: alon
type: info
status: open
---
# J9w: the base network is ready, so all 8 sessions can start once Alon says OK

This is the network that all 7 repair sessions start from (`f12-1..3`, `o12-1..3`, `p12`). `z12-1` doesn't need it.

- **File:** `ddqn-base-b12_s0_checkpoint_final.pt` (27 MB), in the release `j9-27-ddqn-base-b12-s0` of this repo
- **SHA-256:** `a8b16d08ba90972f83b025036fd594d5ff4bc69cbe825a3c24fd58ce9664496c`
- **What it is:** DDQN, gamma 0.9, level 1-1, 1M steps, seed 0, 12 button choices (J9-27)

```
gh release download j9-27-ddqn-base-b12-s0 -R alonengel/Mario-RL -D <folder>
sha256sum <folder>/ddqn-base-b12_s0_checkpoint_final.pt
```

Use it as `<base .pt>` in the build command of `2026-12-15T1830_j9w-weight-editing-all-buttons.md`. I built a test packet from it here with
`--actions complex12` and it worked. Its last training check averaged 911 on 1-1 with no finishes in 10 games. That is not its final score;
`final-base` gives that.

**Still needed from Alon:** which of the 8 sessions are OK, and whether the GPU is free for the J9 training queue.
