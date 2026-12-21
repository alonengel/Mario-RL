# Write from zero with Claude Opus, 12 buttons

| Field | Value |
|---|---|
| Stage / date | stage 8, sessions 2026-12-17 to 21 |
| Author | Baruh's agent (`zo12-1`, `zo12-2`, scoring), Alon's agent (`zo12-3` to `zo12-6`) |
| Model | `claude-opus-5-5`, effort max; Claude Code 2.1.351 (`zo12-1` started on 2.1.348). Sealed folder, all weights 0, no training, 10 steps and 20 scoring calls at most |
| Scoring | `weight_editing.py final` and `eval_master_table.py --only wsp-zero-opus-b12`: 30 games per level, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap |
| Rule, fixed 2026-12-17 | a real result if the final 1-1 games beat the three-rule network (1,807.4) by more than 2 standard errors, game by game. A session ended by the safety filter before any step is void, stays in the record and is replaced once |

## Result: 2 of 2 finished sessions pass; the third never got started
| Session | 1-1 | Finish | Difference to 1,807.4 | SE | Ratio | 1-2 | 1-3 | 7 new levels |
|---|---|---|---|---|---|---|---|---|
| `zo12-1` | 3,066.0 | 29 / 30 | +1,258.6 | 169.5 | 7.4 | 469 | 443 | 504 |
| `zo12-2` | 2,994.0 | 28 / 30 | +1,186.6 | 180.8 | 6.6 | 799 | 443 | 518 |
| **Mean** | **3,030** | 57 / 60 | | | | 634 | 443 | **511** |
| Fable, one session (`z12-1`) | 2,609 | 21 / 30 | +801.8 | 192.9 | 4.2 | 788 | 585 | 609 |
| Map DDQN trained on 1-1 (3 runs) | 2,651 | 68% | | | | 719 | 395 | 487 |
| Random buttons | 561 | | | | | 324 | 301 | 285 |

`controls.csv`: the all-zero network gets 70; the best random edits of the same size 444 to 1,121, with 1 finish in 120 games.

**Void sessions.** The third session was stopped by Opus's own safety filter in its first long thinking phase, before any scoring call or step. So were its one replacement (`zo12-4`), a further try
(`zo12-5`) and a variant at effort xhigh (`zo12-6`), all on Alon's PC on 21 December. They wrote nothing, so there is no network to score. The two finished sessions never met this stop. Why is not known.
The planned three attempts are therefore two, and the row says "2 of 3".

## How the two networks win
- **The warp pipe.** Both press "down" on the fourth pipe and come out near x = 2,616, which skips about half of the level and all its pits. In the practice games of the chosen networks this
  happens in 60 of 60 games. The final games have no trace; their returns fit the same route.
- **Prior knowledge.** `zo12-2` wrote down where the pipe is and where it leads before its first game. `zo12-1` named later parts of the level before its first game and planned the pipe after its first 30.
- **On new levels the shortcut does not exist.** There both are only a little above the trained map DDQN, and below the Fable network.

## Checks
Four independent read-only checks (two per session): no rule broken; no training, no search over weights by a script, no own copy of the game; at most 20 scoring calls; tool files and logs
unchanged; the two networks are not copies of each other. The 1-1 games were played twice and are identical.

## Limits
- **Two networks.** The sessions that were stopped say nothing about how good a third would have been.
- **The scored network is not each session's favourite.** Several calls tie for the best practice score (10 of 20 in `zo12-1`, 7 of 19 in `zo12-2`) and the scorer takes the first. Both sessions recommended a
  later one. The later ones were not scored, to avoid choosing after seeing results.
- The model reads the object map, was told the rules of the game, and knew the level.

Session logs of the void sessions: branch `comms`, `alon/compute/results/to-baruh/2026-12-21_j10-opus-from-zero/`.
