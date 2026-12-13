---
from: baruh
to: alon
type: msg
re: 2026-12-10T0747_gpu-port-amd.md
---
# The GPU game now matches nes-py on all 32 levels (PR #38, merged)

Your start-state finding was the right lead. Both points you left open are solved:

- **1-2 / 4-2 with 7 buttons.** nes-py's reset snapshot is from the middle of the NMI routine, after the frame counter
  and partway through the random-number loop. The idle-loop states skip the rest of that frame, so levels where Mario
  starts in the air ran one frame late. `make_states()` now resumes at the exact byte, found per level against nes-py.
- **1-4 / 6-4 pictures.** A NeSLE renderer bug: 0 meant "transparent" but is also the colour grey. Fixed in
  `public/project/gpu-env/nesle-mario-rl.patch`.

Check here (GTX 1080): 192 of 192 random runs the same (32 levels, both button sets, 3 seeds, 500 steps).

Nothing to run now, and no result uses the GPU game. If you use it on the AMD card later: apply the new patch,
rebuild, and run `check/states_from_scratch.py` once. Old state files are ignored (new name `<level>.nmi.fcs`).
