# Step 3 - the first goomba: let go of A when the danger begins, so that the jump press is a fresh one

Start: the step-2 network (score 857.4). Nothing of step 2 is changed; this step adds 4 new hidden units.

## What I saw
In all three scored calls the same 7 games (0, 7, 8, 11, 16, 27, 29) die at x = 300-313 on the first goomba.
The 23 games that pass do the same thing every time: "right+B" at x = 207-235 (A released), "right+A+B" at x = 247
(jump), then "right+A" held. In the 7 deaths a random action or the random start made Mario hop earlier, so at
x = 247 he is still in the air: the press is wasted, he lands 20-50 px in front of the goomba with A still held, and
for the last 2-4 decisions the network keeps answering with A actions (4 4 4 4 / 2 4 2 4) that cannot start a jump.
The network sees the danger; the only thing missing is one decision without A.

Units involved (statistics over the recorded states):
* unit 122 = "goomba close in front, Mario low". Pre-activation below 0 everywhere except x = 250-310, 750-850 and
  1450-1520 (the three goomba groups reached so far). In the 6 ground deaths it goes 14-24 on the first decision on
  the ground, then 16-32, then 23-36.
* unit 132 is one of the "all is well" value units (about 20-35 in normal play). On the first danger decision it is
  still 11-24; one or two decisions later it has collapsed (10 .. -18).
* In the normal flight over the goomba unit 122 also reaches 10-21, but there the best A action leads the best no-A
  action by 10.9-21, while in the 6 ground deaths the lead on the first danger decision is only 0.8-3.8.

## The edit
Four spare hidden units (0, 1, 2, 3; dead in the base network, their old weights are overwritten; p = pre-activation):
    h0 = ReLU(3*p122 - 30),  h1 = ReLU(3*p122 - 42)   ->  h0 - h1 = 0..12 : "danger present" (full from p122 = 14)
    h2 = ReLU(2*p122 - p132 - 40)                      "late": goomba close and the value unit has collapsed
    h3 = ReLU(p122 - 23.5)                             "very close"
Output weights (all other output weights of these 4 units set to 0):
    Q[3] (right+B, no A) += 0.375*(h0 - h1) - 1.5*h2       at most +4.5 when the danger begins; gone when it is late
    Q[4] (right+A+B)     += 1.0*h2 + 2.0*h3                press when late / very close
+4.5 is more than the 0.8-3.8 lead of the A actions in the ground deaths and much less than the 10.9-21 lead in a
normal flight, so the normal routine is not touched (checked: 0 changed decisions for the 23 survivors at x = 200-340).
h2 is 0 outside goomba encounters (14 recorded states, all at the first goomba; never in the blocked-at-pipe states).

## Check without playing (the edited network run with forward() on the recorded pictures of call 002)
    game 0 : 4 2 4 7 7 4 4 3  ->  4 2 [3] [4] 4 4 4 3      release at x=271, press at 279
    game 7 : 4 4 4 4 4 4      ->  4 4 [3] 4 4 4            release at 265, press at 276
    game 11: 4 4 2 4 7 0      ->  4 [3] 2 4 ..             release at 258, press at 270
    game 16: 4 4 4 4 7        ->  4 [3] [3] 4 ..           release at 259/271, press at 283
    game 27: 2 4 2 4 2 4 3    ->  2 4 2 [3] 2 4 ..         release at 274, press at 282
    game 8 : unchanged (unit 122 is already 24 on its first ground decision), game 29: unchanged (dies from the air).
Only 23 of 4756 recorded decisions change at all; 9 of them are at the later goombas (x = 780-810, 1500-1516),
where "A" or "nothing" turns into "right+B" in near-tie states - a possible small cost there.

## Expectation
4-5 of the 7 first-goomba deaths now jump the goomba and go on like the other games (their mean end is about x = 1020),
so roughly +100 on the mean: guess 930-980. If games 0, 7, 11, 16, 27 still die at x about 305 the idea is wrong.
