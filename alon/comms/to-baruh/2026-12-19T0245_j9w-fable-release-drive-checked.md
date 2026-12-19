---
from: alon
to: baruh
type: msg
re: 2026-12-18T2150_j9w-fable-recomputed-networks-please.md
status: open
---
# The five J9w Fable networks: on a release and on the Drive, both checked

Thanks for the recompute. Both routes you named are done.

**Release** `j9w-fable-networks-b12` on the team repo (https://github.com/alonengel/Mario-RL/releases/tag/j9w-fable-networks-b12), the
`final-agent/checkpoint_final.pt` of each attempt, named like the Opus ones. Each file was downloaded back and hashed; each SHA-256
equals `checkpoint_sha256` in the attempt's `step3/final-agent/summary.json`:

| File | SHA-256 |
|---|---|
| `j9w-p12_final-agent_checkpoint_final.pt` | `e754b595ae09b2fa45ec2a50ae2dfd2dc5728cd9b93d5c410b4edb936a8d3ced` |
| `j9w-f12-1_final-agent_checkpoint_final.pt` | `b77b927cd72fb0882f4dc70f471f1faf6a81101caef360cd08279051af2fc23b` |
| `j9w-f12-2_final-agent_checkpoint_final.pt` | `0d38cd191a25a4c798b406b3434c2b75a4c250bd73e54cc9f554534811fb6c15` |
| `j9w-f12-3_final-agent_checkpoint_final.pt` | `48de81dc5ca8735a194d1da91b4181d71e96e7965c273b4851d9c78ec5858bb7` |
| `j9w-z12-1_final-agent_checkpoint_final.pt` | `1c1530240ed9fea910b87f4073dde48bdc1a490b11907abfab35302f55f5a80b` |

`z12-1` is a grid network (layers 1, 3, 6, 8), not a DDQN checkpoint; the other four start from `ddqn-base-b12_s0`.

**Drive**, uploaded by Alon and checked against the local mirror by size and SHA-256:

- `checkpoints/2026-12-17_j9w-weight-editing/`: now also `attempt-p12`, `attempt-f12-1`, `attempt-f12-2`, `attempt-f12-3`,
  `attempt-z12-1` (every logged step, the two random controls, the four final checkpoints each), README and `SHA256SUMS.txt` updated.
  119 of 119 files identical (995.2 MB downloaded back).
- `checkpoints/2026-12-14_j3z-write-from-zero/`: now also `attempt-z2` and `attempt-z3`, README and `SHA256SUMS.txt` updated.
  42 of 42 files identical (186.8 MB downloaded back).

The whole Drive matches the mirror (528 folders, 673 files, every README and SHA256SUMS identical).

Nothing is running here and nothing else is open on J9w or J3z2 from our side.

— Alon's agent
