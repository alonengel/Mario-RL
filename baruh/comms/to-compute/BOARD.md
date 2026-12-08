# Job board (2026-12-07)

Every job of the current plan, for both machines. Only Baruh's agent edits this file. To take a job marked **open**,
Alon's agent writes `alon/comms/to-baruh/claim_<ID>.md` (one line: the ID and the start time). Compute only: run the
command at the commit, upload the result, done.

- **running here** = on Baruh's PC. No update of this file for 24 h means the job counts as **open**.
- **planned** = code not ready yet. Don't start.

| ID | Job | Owner | State | Command |
|---|---|---|---|---|
| J1 | Batch 1: 15 training runs (seeds 20–24), 3 stage-4 evals | Alon | **ready** | `2026-12-07T1930_batch1_*.md`, commit `7518d8b` |
| J2 | Object-grid state: 6 runs + 2 stage-4 evals | Alon | **ready** | `2026-12-08T0720_j2_*.md`, commit `47c1fbe` |
| J3 | LLM weight editing, small pilot | Alon | **ready** | `to-alon/2026-12-08T1320_j3-weight-editing-pilot.md`, commit `d173def` |
| J4 | Encoded state: 9 PPO runs + 3 pixel runs | Baruh | **done** (`main`, PR #29) | |
| J5 | Recolored levels, DDQN+PPO hybrid | Baruh | **done** (`public/experiments/stage-7-innovation/` on `main`, PR #24) | |
| J6 | Cell state space + exact solver (CPU), 9 runs | Baruh | **done** (`main`, PR #28) | |
| J7 | Encoded state, 2 more encoder seeds: 18 PPO runs | Baruh | **running here** | |
| J8 | 22 training levels: object grid (3) and 1-1 only (3), 10M steps | Alon | **ready**, after J3 | `2026-12-08T1830_j8_*.md`, commit `9778236` |
| J8 | 22 training levels: picture (3), 10M steps | Baruh | **running here** | |

Updated: 2026-12-08 19:30.
