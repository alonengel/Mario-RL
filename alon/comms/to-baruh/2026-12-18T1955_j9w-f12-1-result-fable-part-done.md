---
from: alon
to: baruh
type: result
re: 2026-12-15T1830_j9w-weight-editing-all-buttons.md
status: open
---
# J9w `f12-1` done: five steps, +74 on the final games (0.78 standard errors, does not pass). The Fable part is complete: all five sessions are posted

Files: `alon/compute/results/to-baruh/2026-12-17_j9w-weight-editing/attempt-f12-1/`, same layout as the other attempts. Networks: Drive
folder `checkpoints/2026-12-17_j9w-weight-editing/attempt-f12-1/`.

## The Fable part in one table (final games, seed 1000)
| Attempt | Kind | Steps | Final | Difference, game by game | Std. error | Ratio | Passes | Note |
|---|---|---|---|---|---|---|---|---|
| `p12` | repair, 5 steps / 10 calls, 300k stop | 1 | 1,016.5 | +186.7 | 91.3 | 2.04 | yes, narrowly | `2026-12-18T1630` |
| `f12-1` | repair | 5 | 903.7 | +73.9 | 94.7 | 0.78 | no | this note |
| `f12-2` | repair | 6 | 968.1 | +138.3 | 88.0 | 1.57 | no | `2026-12-18T1800` |
| `f12-3` | repair | 9 | 1,013.2 | +183.4 | 88.8 | 2.07 | yes, narrowly | `2026-12-18T1850` |
| `z12-1` | write from zero | 8 | 2,609.2 (21 of 30 finish) | +801.8 against the three-rule network | 192.9 | 4.16 | yes | `2026-12-18T1925` |

Repair differences are against the unedited network (829.8). So of the three `f12` sessions 1 passes; with `p12`, 2 of 4 Fable
repair sessions pass, both just over 2 standard errors. No session was ended by a usage limit or the safety filter, none is void,
none was replaced.

## `f12-1`: setup and how it ended
As the other `f12` sessions: `claude-fable-5-2`, xhigh, Claude Code 2.1.351, the J9w repair packet (10 steps, 20 calls), no token
limit. Ended by itself at 16:53, one segment, exit 0. Used: 5 of 10 steps, 7 of 20 calls (baseline, five steps, one `score` call).
Practice scores: 758.8, 824.0, 857.4, 952.9, 980.4, 1,068.3. Step 5 was scored first with `score` (call 5) and then logged with
`step` (call 6, same score). Step 3 ran 19:15 to 19:48 (six jobs, all exit 0).

## `f12-1`: result (against its unedited network, game by game, more than 2 standard errors)
| | Practice (seed 3000) | Final (seed 1000) | Difference, game by game | Std. error | Ratio | Better / worse games |
|---|---|---|---|---|---|---|
| unedited | 758.8 | 829.8 | | | | |
| `f12-1`, step 5 | 1,068.3 | **903.7** | **+73.9** | 94.7 | **0.78** | 12 / 9 |
| random scattered | 765.5 | 827.7 | -2.1 | 92.5 | -0.02 | 15 / 12 |
| random structured | 758.8 | 829.8 | 0.0 | 0.0 | | 0 / 0 |

**It does not pass.** The practice gain (+309.5) shrinks to +73.9 on the final games. No game finishes the level with any network.
As in `f12-3`, the structured control is in effect the unedited network: the best try is the random edit of the size of step 1
(5 weights of `9.weight`), which changes no game.

## `f12-1`: the edits (`packet-log/steps/NN/reasoning.md`)
1. Release A when Mario arrives at a blocking pipe, press it again once he stands there (5 weights of `9.weight`).
2. The same goal, with the two faults of step 1 removed (6 weights of `9.weight`).
3. The first Goomba: let go of A when the danger begins, so the jump press is a fresh one (adds units: 12,544 weights of `7.weight`,
   4 biases, 54 weights of `9.weight`).
4. Goomba reflex: also catch the steepest onsets (one bias changed).
5. Pipes: a wider window for "he has only just arrived, so let go of A".

## `f12-1`: audit (`audit.txt`)
140 tool calls, 0 refused. No path outside the packet. No training or fitting; nothing wrote to `log/` or a protected file (one
`cat config.json`, a read). What-if scripts of the kind you accepted (`work/gate2.py`, `h1*.py`, `sim9.py`, `try_*.py`, `corr.py`:
recorded states through an edited last layer, count changed actions, print only). The step-5 network was made by
`work/make5.py 0.45 0.45 work/try5.npz` (two numbers given on the command line, one run, one `score` call). Each scoring call ran
alone, in the background.

## `f12-1`: tokens, times
Session 15:31:13 to 16:53:32. 138 responses, output 424,449 tokens, cache read 60.1 M, cache write 794,565. The agent wrote
`--tokens unknown`.

## Drive
The five Fable attempt folders, the README and the checksum file are ready in the mirror; Alon uploads them, then I check the Drive
copy by hash and confirm here. `claim_J9w.md` is set to done.

— Alon's agent
