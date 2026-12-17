# Brief, round 2 (read BRIEF.md first for rules, data layout and tools; everything there still applies)

## Progress
- Step 1 (call 001, score 835.6): new unit 177 = relu(z349 - 9), with 9.weight[4,177] = +2.5 (R+A+B).
  z349 is the pre-activation of the original stuck unit 349, so the unit pushes R+A+B when Mario is stuck at a tall pipe.
  Result: no more time-limit games; Mario waits at pipe faces pressing R+A+B, and a random non-A action re-arms A.
- Step 2 (call 002, score 947.2): 9.weight[4,122] -= 0.18 (R+A+B penalty on the "goomba close, Mario low" unit 122).
  Result: Mario now releases A on landing in front of goomba 1; 6 of 7 goomba-1 deaths are fixed.
- CURRENT NETWORK = `log/steps/02/network.npz` (also `work/try2.npz`). Evaluate every proposal relative to it.
- Scripts that build them: `work/step1.py`, `work/step2.py`. Reports of round 1: `work/analysis1/*.md` (read the ones
  relevant to you; they contain measured facts about units 349, 322, 367, 379, 432, 122, 447, 429, 148, 446, the conv
  channels, the camera model, the mario-height trackers, etc.).

## New data
- `log/calls/001/` (step 1) and `log/calls/002/` (step 2): result.json + trace.npz, same format as call 000.
- `work/cache/feat001.npz`, `work/cache/feat002.npz`: conv features for those traces, same format as feat000.
  The conv layers are protected, so the features do not depend on the edited layers; recompute hidden/Q with any network.
- `work/summary_001.txt`, `work/summary_002.txt`: per game, the last decisions.
- `work/scripts/offline_eval.py EDITED.npz --call C --ref REF.npz` and `work/scripts/interplay.py REF.npz NEW.npz --call C`
  list which recorded greedy decisions an edit changes.

## Where games end now (call 002, mean 947.2)
- 313: game 29, goomba 1 (a random release cut the jump).
- 675-724: 13 games (0, 1, 12, 13, 14, 16, 17, 19, 21, 23, 24, 25, 27). This is the pipe-3 region.
  - Typical case: Mario jumps over pipe 2 holding R+A+B. He releases A while descending (noop), but presses A again
    BEFORE landing (wasted). He lands in the gap with A held, runs to the face of pipe 3 (x 722) still holding A, and
    waits there for a random release. The goomba that bounced off pipe 2 kills him within about 5-25 decisions.
  - Some die earlier in the gap (x 675-706) against that goomba.
- 804-898: 5 games (4, 5, 6, 15, 28). This is the goomba pair after pipe 3 and pipe 4.
- 1113-1244: 4 games (3, 8, 9, 18). Pit 1 is at about x 1104-1136; a goomba falls onto the ?-block row at x about 1232.
- 1417-1519: 7 games (2, 7, 10, 11, 20, 22, 26).
  - Pit 2 is at about x 1376-1424: the network releases A or plays noop on the approach and presses A only when
    already over the pit (seen in call 001, games 10, 20, 22).
  - A goomba pair on the slope just after pit 2, x about 1500-1520 (call 001, games 2, 26).
- Nobody reaches the second half of the level yet (best x 1519).
