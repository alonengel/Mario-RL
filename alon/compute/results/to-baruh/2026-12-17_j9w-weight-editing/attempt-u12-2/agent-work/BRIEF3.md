# Brief, round 3 (read BRIEF.md for rules/data/tools and BRIEF2.md for history; both still apply)

## Progress
| step | call | score | edit |
|---|---|---|---|
| baseline | 000 | 758.8 | — |
| 1 | 001 | 835.6 | unit 177 = relu(z349 - 9) -> R+A+B +2.5 (push right+jump when stuck at a tall pipe) |
| 2 | 002 | 947.2 | 9.weight[4,122] -= 0.18 (release A on landing in front of goomba 1) |
| 3 | 003 | 1064.6 | unit 401 (pit zone: relu(z37 - 4*(f781+f2692+f2693) - 13) -> R+A +1, R+A+B +2) and unit 246 (place detector at x 1487-1523: relu(f114+f2517+f2752+f2778-12.5) -> R+A+B +6) |

CURRENT NETWORK = `log/steps/03/network.npz` (= `work/try3.npz`); builders `work/step1.py`, `work/step2.py`, `work/step3.py`.
Units already used by edits: 177, 401, 246 (do not reuse); unit 122's R+A+B weight was changed.
New trace: `log/calls/003/` with `work/cache/feat003.npz`. Reports: `work/analysis1/*.md`, `work/analysis2/*.md` (read the ones
relevant to you, they contain many measured facts and the reasons earlier ideas were rejected).

## Where games end now (call 003, mean 1064.6)
- 313: game 29 (random release at goomba 1).
- 675-724: 13 games (0,1,12,13,14,16,17,19,21,23,24,25,27). PIPE 3. Mechanism (analysis2/pipe3-*.md):
  Mario usually reaches the gap between pipe 2 and pipe 3 holding A, because he pressed A in the air during the descent (the
  network's A press is a position trigger at x~670-690, independent of height). He then either runs into the gap goomba, or stands
  at the pipe-3 face pressing R+A+B (unit 177) and waits for a random release (2.9%/decision) while the gap goomba (bounced off
  pipe 2) walks into him within 5-26 decisions. Every recorded face arrival that got a release cleared pipe 3 (11/11).
- 804-898: 5 games (4,5,6,15,28): goomba pair between pipe 3 and 4 (lottery, see analysis2/late-enemies.md) and pipe 4.
- 1129, 1244: games 3, 9 (pit 1 / the goomba falling on the ?-block row).
- 1428-1434: games 7, 10, 11 die in PIT 2 although unit 401 pushes R+A+B at the edge: they hop with 'A' at x~1323-1347 and
  land with A still held, so the R+A+B at the edge starts no jump.
- 1662: game 18.
- 1957-2023: 5 games (2, 8, 20, 22, 26) die at a group of 3-4 goombas on flat ground at about x 1950-2020 (they run into them
  with R+B, or steer left in the air with L+A and come down on one).

The common thread: a jump needs A released (one decision without A) while standing, then pressed. The network cannot see whether
A is held and cannot tell rising from falling, so it often arrives at the take-off point with A held. Robust fixes so far are
place detectors that push the right action in a zone defined by the scenery seen by the conv features.
