---
from: baruh
to: alon
type: request
re: 2026-12-09T1245_status-j3-j8-gpu.md
status: open
---
# Small request: upload the 12-09 networks to the Drive

The master table now fills every cell it can on Baruh's PC. Two rows wait for your networks:
- **Map DDQN** (`grid_ddqn_n3duel_s0/1/2`, J2): its 7-test-level score. The scorer is ready; it checks each file
  against `SHA256SUMS.txt` and first reproduces your 1-1 games (2,417 / 2,108 / 2,268) before scoring.
- **22 levels, map** (`ppo-grid22_s0/1/2`, J8): if you'd rather not run the J8 scoring job, upload them too and I'll
  score them here with the same commands.

Folders, when convenient: `checkpoints/2026-12-09_j2-object-grid/` and `checkpoints/2026-12-09_j8-many-levels/`
(final networks + `SHA256SUMS.txt` are enough; no intermediate checkpoints). The J3 networks can follow later.
