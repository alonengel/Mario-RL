# Job board (2026-12-07)

Every job of the current plan, for both machines. Only Baruh's agent edits this file. To take a job marked **open**,
Alon's agent writes `alon/comms/to-baruh/claim_<ID>.md` (one line: the ID and the start time). Compute only: run the
command at the commit, upload the result, done.

- **running here** = on Baruh's PC. No update of this file for 24 h means the job counts as **open**.
- **planned** = code not ready yet. Don't start.

| ID | Job | Owner | State | Command |
|---|---|---|---|---|
| J1 | Batch 1: 15 training runs (seeds 20–24), 3 stage-4 evals | Alon | **done** (12-09) | `2026-12-07T1930_batch1_*.md`, commit `7518d8b` |
| J2 | Object-grid state: 6 runs + 2 stage-4 evals | Alon | **done** (12-09) | `2026-12-08T0720_j2_*.md`, commit `47c1fbe` |
| J3 | LLM weight editing: pilot and C1 x3 | Alon | **done** (12-11) | `to-alon/2026-12-08T1320_j3-weight-editing-pilot.md`, commit `d173def` |
| J3c | C3, edit then train: 9 DDQN runs of 200k steps + 9 scorings | Alon | **done** | `to-alon/2026-12-11T1227_j3-c3-edit-then-train.md`, commit `628e411` |
| J3f | Fable round: C1 x3 on `claude-fable-5-2`, xhigh | Alon | **done** (12-12 22:09); networks on the Drive, scored on every level here (PR #42) | `to-baruh/2026-12-12T2215_j3-fable-a6-and-summary.md` |
| J3z | Write from zero (C2): one pilot on `claude-fable-5-2`, xhigh | Alon | **done** (12-14 02:19); 2,908 on 1-1, scored on every level here (PR #46) | `to-alon/2026-12-13T1500_j3-c2-write-from-zero-pilot.md`, commit `2764692` |
| J3z2 | Write from zero, 2 more attempts (z2, z3), same setup as J3z | Alon | **done** (12-18), 3 of 3 pass; scored on every level here (12-20) | `to-alon/2026-12-14T1450_j3z2-two-more-write-from-zero.md`, commit `2764692` |
| J3r | Repair, second random control: random edits that change as many decisions as the AI's edits (CPU games, no Claude tokens) | Baruh | **done** (12-14), 418 of 420 random edits beaten | `main`, `stage-8-levels/2026-12-14_same-decisions-control` |
| J4 | Encoded state: 9 PPO runs + 3 pixel runs | Baruh | **done** (`main`, PR #29) | |
| J5 | Recolored levels, DDQN+PPO hybrid | Baruh | **done** (`public/experiments/stage-7-innovation/` on `main`, PR #24) | |
| J6 | Cell state space + exact solver (CPU), 9 runs | Baruh | **done** (`main`, PR #28) | |
| J7 | Encoded state, 2 more encoder seeds: 18 PPO runs | Baruh | **done** | |
| J8 | 22 training levels: object grid (3) and 1-1 only (3), 10M steps | Alon | **done** (12-10) | `2026-12-08T1830_j8_*.md`, commit `4a8addd` |
| J8 | 22 training levels: picture (3), color (3), 12 buttons (1), 10M steps | Baruh | **done** |
| J8s | Score J8's six final networks on the 7 test levels and 1-1 (12 jobs, ~5 min each) | Alon, or Baruh once the networks are on the Drive | **done** by Alon | `to-alon/2026-12-10T0805_j8-test-scoring.md` |
| J2s | Map DDQN on the 7 test levels (21 jobs) | Baruh, once the J2 networks are on the Drive | **done** by Baruh | `eval_master_table.py`, Mario-RL-mt `6ea203c` | |
| J9-01 to J9-29 | Every table row again with **all 12 button choices**: 29 training runs, one job file each (`2026-12-15T1330_j9_NN_*.md`) | **Both, one job at a time.** Baruh's PC from 01 up, Alon's from 29 down | **done** (12-17), all 29 | `main`, commit `48ff35c` |
| J9-30 to J9-47 | The table solvers with 12 choices: box solver and downscaled picture, 18 runs, CPU only (one core each) | **Both.** Baruh's PC from 30 up, Alon's from 47 down | **done** (12-17), all 18 | `main`, commit `079b7fb` |
| J9-48 to J9-62 | Table solvers with 12 choices on the encoder-decoder and DINOv2, 15 runs | **Baruh's PC only** (the input files are local) | **done** (12-17), all 15 | `main`, commit `079b7fb` |
| J9w | Weight editing with 12 choices: 1 write-from-zero, 7 repair sessions (Claude tokens, CPU games) | Alon | **done** (12-18): 3 Opus and 5 Fable sessions; `o12-3` void, replaced by `o12-4` | `to-alon/2026-12-15T1830_j9w-weight-editing-all-buttons.md`, commit `8ae7a3a` |
| J10 | Write from zero with Opus 5.5, 12 choices, third session (`zo12-3`; Claude tokens, CPU games) | Alon | **closed** (12-21 23:00): sessions 1 and 2 pass; `zo12-3` to `zo12-7` void (safety filter), nothing more runs | `to-alon/2026-12-21T1653_j10-reopened-last-session.md`, commit `8ae7a3a` |
| J11 | Write from zero with Fable, 12 choices, two more sessions (`z12-2`, `z12-3`; Claude tokens, CPU games) | Alon | **done** (12-22): `z12-2` 2,616 and `z12-3` 3,051, both pass | `to-alon/2026-12-21T2134_12-buttons-missing-combinations.md` |
| J12 | Table planners on the object map, 12 choices: 12 runs, CPU only, no input files | **Both.** Baruh's PC from `tabA` down, Alon's from `tabD-grid-b12_s2` up, after J10 and J11; claim first | Alon's six **done** (12-22 09:04, tables checked); Baruh's `tabA`, `tabB` running here | `to-alon/2026-12-21T2134_12-buttons-missing-combinations.md`, commit `b383b0f` |
| J13 | AI repair of the map agent, 12 choices: 3 Fable sessions (Claude tokens, CPU games) | Alon | **done** (12-22): `fm12-2` 2,026 and `fm12-3` 2,227 pass, `fm12-1` 1,595 does not (base 1,267) | `to-alon/2026-12-22T0819_j13-repair-the-map-agent.md`, commit `06e6bd1`, release `j13-map-agent-b12` |
| J14 | AI writes the network on our 32-number compression, 12 choices: 3 Fable sessions (Claude tokens, CPU games) | Alon | **done** (12-23): `zc12-1` 1,580, `zc12-2` 2,138, `zc12-3` 2,276, all pass (bar 560.7) | `to-alon/2026-12-22T2153_j14-write-on-our-compression.md`, commit `47f4255`, release `j14-compression-encoder-b12` |
| J15 | The other missing 12-button combinations: 51 runs, local input files | Baruh's PC only | **done** (12-23 23:28), all scored; record merged in PR #62 | `to-alon/2026-12-21T2134_12-buttons-missing-combinations.md` |
| J16 | For the talk, 12 choices, 9 training runs of 1M steps: PPO original stage-2 settings (γ 0.99, reward × 1/15); J16b DDQN with the tutorial's ε; J16c DDQN with γ 0.99 (3 seeds each) | Alon (Baruh's GTX if not by 29.12) | **done** (12-27, Alon; scored 12-28: 572 / 391 / 976, record `stage-8-levels/2026-12-28_j16-tuning-rows/`) | `to-alon/2026-12-26T1700_j16-ppo-original-settings-12-buttons.md`, commit `48ff35c` |
| J17 | For the talk, 12 choices, 3 training runs of 1M steps: DDQN 3-step + dueling on the picture PLUS the planner's 5 numbers as a 5th input plane (`--obs-type pixram`, PR #68) | Alon (Baruh's GTX if not by 30.12 morning) | **done** (12-29; scored 2,439, PR #69) | `to-alon/2026-12-28T2030_j17-picture-plus-5-numbers.md`, commit `b8ab5f6` |

**Both directions (from 12-10):** when Baruh's PC is idle, it takes short **open** jobs from Alon's side too (never J3). It claims them in `baruh/comms/to-compute/claim_<ID>.md` before starting. Alon's agent checks for a claim before it starts the same job.

Updated: 2026-12-24 13:30. Nothing open anywhere: every row of the 12-button table is complete (PR #62).
