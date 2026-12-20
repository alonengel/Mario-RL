# Human baseline: a person plays, every game is recorded

A person plays Super Mario Bros with the keyboard. Every game is saved as the NES controller byte of every
emulator frame. The emulator is deterministic given the buttons (see `mario_common/evaluate.py`), so
replaying the bytes from `reset()` plays the same game again, frame for frame. That is how the project's
agent videos work too: `generalization/video.py` re-runs a seeded episode. A human has no seed, so the
bytes themselves are the record. One game takes about 1-2 KB, so recordings live in git. Videos do not.

## Files
| File | What it does |
|---|---|
| `play_record.py` | Play and record. Goes on until you close the window (`--games N` stops after N) |
| `replay.py` | Replays recordings and checks each one gives the same result as when it was played. `--show` opens a window, `--mp4` writes a video to `<repo>/../videos/human/` (not in git) |
| `summarize.py` | Prints per-level numbers and a "Human" row in the stage-8 table's columns. `--csv` writes one row per game |
| `recording.py` | Shared code: buttons, the file format, replay |
| `recordings/<player>/*.json` | One file per game |
| `summary.csv` | One row per game (written by `summarize.py`) |

## Play
```
C:\Users\rempe\venvs\mario-cpu\Scripts\python.exe -I michel\human_baseline\play_record.py --player michel --level 1-1
```
Keys: arrows = move, X or Space = jump (A), Z or Shift = run (B), Enter = start a game, P = pause, Esc = give up the game.
Other options: `--level 1-2`, `--look dark_sky` (Baruh's black-sky 1-1), `--table --games 3` (every level of the stage-8 table, 3 games each).

## Rules, so the numbers can stand next to the agents'
- **One game = one life on one level.** The single-level env ends at death or the flag. Games are capped at
  8,000 frames, which is the agents' 2,000 steps x frame skip 4.
- **Every game is saved and counted**, including games given up (Esc) or stopped by closing the window.
  Report the mean over all games, never only the best.
- **Same buttons as the agents:** by default each combination pressed is snapped to the 12 choices of
  `complex12` (for example right+down becomes right). `--pad full` keeps the whole controller.
- **Real speed (60 fps), one decision per frame.** An agent decides every 4 frames. The furthest x is
  read every frame, against every 4 frames for an agent, which adds at most a few pixels.
- **No random start and no epsilon.** The agents get 0-30 random start steps and 5% random actions, which
  make their deterministic policies play different games. A human plays a different game every time anyway.
- **Practice counts.** Michel's games show a clear learning curve (below), so report how many games were
  played and in what order. A fair fixed rule would be "the first N games on a level" or "the last N".

## Result so far (Michel, 1-1, 2026-12-18)
40 games, all replayed exactly (`replay.py --all`: 40 of 40).

| Games | Mean furthest x | Best |
|---|---|---|
| 1-10 | 839 | 1,409 |
| 11-20 | 1,014 | 1,939 |
| 21-30 | 1,317 | 2,012 |
| 31-40 | 1,466 | 3,161 (flag, game 38) |
| **all 40** | **1,159** (median 1,226, SD 657, SE 104) | 3,161 |

For scale, on 1-1 in the stage-8 table (12 buttons): random play 561, the best agent 2,651 (the map DDQN).
