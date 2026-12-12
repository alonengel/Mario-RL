# Step 1 — a hand-built "pit ahead but still too far: do not jump yet" unit

## What the baseline does wrong (call 000, score 1149.2)
12 of 30 games die in the first pit (x 1104–1136), 2 more in the second pit (x 1376–1424).
Reading the trace:

* A full jump covers about 84 px (12 decisions). To clear pit 1 Mario must leave the ground at x >= 1041.
* The network starts its jump as soon as the FAR edge of the pit is about 95 px ahead (far edge at picture
  column ~69), i.e. at the earliest position from which a perfect full jump just reaches the other side
  (x 1041 at pit 1, x 1329–1337 at pit 2). Q1-Q0 is already slightly positive a little before that point
  (0.0 … +0.5 at x 1026–1039), so many games take off 2–15 px too early and land in the hole
  (episodes 1, 2, 7, 10, 11, 14, 18, 25, 27).
* Because the take-off is the earliest possible one, the jump needs A held for ~8 decisions. One forced random
  release (5 % noise) or the network's own dip of Q1-Q0 a few decisions later (episodes 0, 9, pit 2: 4, 24)
  shortens the jump and Mario falls in.
* Synthetic probe (pictures in which I erased the flying Mario and pasted a walking Mario on the ground, forward
  pass only): when Mario WALKS close to the edge the network does want to jump, strongly:
  pit 1: Q1-Q0 = +1 … +10 when the left edge of the gap is at picture column 44–51 (x ~1064–1092);
  pit 2: +3 … +9 for columns 45–53. So a later take-off is already supported by the network, it just never
  gets there because it has jumped long before.

## What the conv layers offer
Conv-3 channel 43, bottom row of the 7x7 grid (row 6), is a clean gap-in-the-ground detector:
grid col 5 fires (0.4–0.8) when the far edge of a gap is at picture columns ~62–71, grid col 6 when it is at
~70–79; it is exactly 0 on all 4674 recorded pictures without a gap (channels 40 and 4 also see gaps but fire
at pipes too, so I do not use them).

## The edit
Hidden unit 59 was dead (never active in 5804 recorded decisions, row norm 0.58). I replace it:

* `7.weight[59, :] = 0`, then weight 1.0 on feature (channel 43, row 6, col 5) and on (channel 43, row 6, col 6);
  `7.bias[59] = 0`.
* `9.weight[0, 59] = +7`, `9.weight[1, 59] = -7`  → the unit adds -14 * activation to Q1-Q0.

So while a gap is ahead with its far edge right of picture column ~63 (Mario still more than ~70 px from the far
edge) Q1-Q0 gets -5 … -10: Mario stays on the ground with A released (or releases A if he is in the air, which
makes him land early). When the gap comes closer the unit goes back to exactly 0 and the network's own
"jump now" response takes over. Nothing else changes: on recorded frames the unit is 0 everywhere except
x 1000–1065 and x 1280–1340, and it flips 107 greedy decisions, all from jump to stay, all in those two zones.

## What I expect
* Pit 1: take-off moves from x ~1026–1054 to ~1064–1092; the jump then lands 25–50 px beyond the far edge instead
  of 0–10 px, and needs A for only ~3–5 decisions. Most of the 12 pit-1 deaths should disappear.
* Pit 2: take-off moves about 10 px later (x ~1342–1350), a little more margin.
* The games that now pass pit 1 will mostly die where the others die (goombas near x 1500, second pit), so I
  expect the mean to rise by roughly 100–150 (to about 1250–1300), with most games ending between 1400 and 1520.
* Risks: a random jump inside the waiting zone can make Mario land close to the edge with A still held;
  the unit may also fire at the gap between the staircases (x ~2450), which no game has reached yet.
