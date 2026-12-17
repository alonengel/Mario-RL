# Summary: hand edits of the Mario network

Final network: **step 4 = `log/steps/04/network.npz`** (= `work/try4.npz`).

| call | kind | network | score (mean max x) | median | best |
|---|---|---|---|---|---|
| 000 | baseline | base.npz | 758.8 | 722 | 1792 |
| 001 | step 1 | try1 | 848.9 | 824.5 | 1518 |
| 002 | step 2 | try2 | 950.8 | 859 | 1953 |
| 003 | trial (rejected) | try3a = step 2 + no Left at all | 834.3 | 695.5 | 1528 |
| 004 | step 3 | try3 | 1020.6 | 1007.5 | 1794 |
| 005 | step 4 | try4 | **1167.4** | **1269** | 1965 |

Calls used: 6 of 20. Steps used: 4 of 10. Remaining analysis found no further edit with a clean mechanism.

## The edits

All edits are in 9.weight / 9.bias / 7.weight / 7.bias. Most are thresholded copies of existing trained units placed
in dead hidden units: `7.weight[d] = 7.weight[u]`, `7.bias[d] = 7.bias[u] - T`, so `h_d = relu(pre_u - T)`. Each copy
gets a new 9.weight column that pushes only the named actions. 445 of the 512 hidden units were never active, so each
copy acts only where its source unit exceeds the threshold. Thresholds and sizes were set from the recorded
activation distributions and Q gaps. Nothing was trained, fitted or searched.

| step | unit | rule | push | problem fixed |
|---|---|---|---|---|
| 1 | 367 (live) | `9.weight[2,367] += 0.2` | R+A | Stuck at tall-pipe bases holding A, backing off left into traps (5 games hit the time limit). Now Mario pushes right; a random release starts a standing jump, which the network holds over the pipe. |
| 1 | 0 | relu(pre153 - 12) | R+A+B +0.35 | A released one decision after take-off in the run-up to pipes 3/4 (short jump). |
| 2 | 7 | relu(pre367 - 6) | R+A +0.35 | Pipe-4 standing jumps cut by the network's own R+B; back-offs from the base into Goombas. |
| 2 | 1 | relu(pre189 - 20) | R+B +0.5 | Far hops in the pit-2 run-up that land holding A at the edge. |
| 2 | 2 | relu(pre37 - 16.5) | L, L+A, L+B, L+A+B -1.0 | Left steering at the pit edges. |
| 2 | 10 | relu(pre139 - 12) | R+B (2.0; 10.0 since step 3) | First Goomba: release A at the landing after a high early hop. |
| 3 | 122 (live) | `9.weight[5,122] += 0.6` | A | No jump at the Goomba pair after pit 2 (11 of 14 arrivals died). The Goomba-ahead unit now votes A, a jump that keeps the running speed. |
| 3 | 10 | `9.weight[3,10] = 10.0` | R+B | Protects the step-2 release against the new A vote. |
| 3 | 4 | relu(pre230 - 31) | Left -2.0 | Left braking in the descent behind pipe 3 landed Mario in front of the gap-3-4 Goombas. |
| 4 | 12 | relu(pre227 - 16) | Left -3.0 | Braking on and over pipe 4 caused a chain: short landing, coin-flip hop, landing with A held, death in pit 1 (all 6 network-caused pit-1 deaths). |
| 4 | 5, 6 | 5.75 * (relu(pre122 - 18.5) - relu(pre122 - 20.5)) | R+B, capped at 11.5 | First Goomba: release once at the fatal A-held landings at x 271-275; the network's own A press then starts the jump. |

## What remains (call 5)
- **First Goomba**: 2 deaths, both caused by random actions.
- **Gap between pipes 2 and 3**: 8 deaths.
  - Mostly A pressed while falling, so Mario lands holding A next to the bouncing Goomba.
  - Some come from near-tie route choices or random actions.
- **Goomba pair after pit 2**: 6 deaths.
  - Arrivals with camera lag (after bumping a pipe side) get the jump too late.
  - Others come from hops and left braking after the pit-2 landing.
- **Koopa and x-1800 area**: 5 deaths, from landings with A held and the ?-block geometry.

The network has no representation of "falling vs rising" or "A held". The round-4 landing report checked every unit,
every grid cell and every conv feature, so the A-held landing problem can only be fixed where a zone-specific handle
exists.

## Where the analysis is
`work/analysis/<area>/REPORT.md` for each area: state, units, stuck, pipes, enemies, pipezone, pits, late, g1,
lateleft, pairs, gap23, critic, landing, far, pit1, critic2, critic3, pair2, koopa, gap23b. Each report lists its
scripts and outputs. Step reasonings: `work/why1.md` .. `work/why4.md`. Builders: `work/make_try1.py` .. `make_try4.py`.
