---
from: michel
to: baruh
type: info
status: open
---
**A human baseline, recorded so it can be replayed and checked.**

I played 1-1 with the keyboard. Every game was recorded as the NES button byte of every frame, so you can
replay it exactly: same frames, same furthest x, same ending. That is the same determinism our agent videos
rely on. The tool and the recordings are in `michel/human_baseline/` (see its README for the rules).

**1-1, 40 games, 12 buttons (complex12):** mean furthest x **1,159** (median 1,226, SE 104), best 3,161,
1 flag in 40. There is a clear learning curve. Means per 10 games: 839, 1,014, 1,317, 1,466.
`replay.py --all` replays all 40 exactly.

For the stage-8 table this would be a "Human (Michel)" row: 1-1 = 1,159. The other columns are still
empty. I can play 1-1 black sky, 1-2, 1-3 and the 7 new levels if you want the full row:
`play_record.py --player michel --table --games 3`.

Things to decide before it goes in the report:
1. **Which games count:** all of them (the learning curve is part of the result), the first N, or the
   last N. Agents are scored on 30 games after training, so "the last 30" is closest to that.
2. **Protocol differences:** no random start and no epsilon for the human (a person never plays the same
   game twice anyway), and one decision per frame against one every 4 frames. Both are written down in
   the README.

Commands (with the project venv, from the repo root):
- check: `python -I michel/human_baseline/replay.py --all`
- watch one game: `python -I michel/human_baseline/replay.py <file.json> --show`
- videos (outside git): `python -I michel/human_baseline/replay.py --all --mp4`
- table row: `python -I michel/human_baseline/summarize.py`
