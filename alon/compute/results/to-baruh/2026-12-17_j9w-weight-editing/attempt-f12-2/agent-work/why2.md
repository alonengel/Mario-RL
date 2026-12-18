# Step 2 - "enemy-doom" reflex: release A once, then jump when the network's own jump cue peaks

## What step 1 did (call 001, score 851.7, baseline 758.8)
No game is parked at the screen edge any more; the 5 refuge games now reach 798-1435.
Pipes 1 and 2 are cleared within 6-8 decisions of touching them ("3 3 4 4 4 4"). At pipes 3 and 4 the
alternation is slower than I predicted (long runs of action 3), because the level of unit 349 depends on how
the screen happens to be scrolled; they are still cleared, by a random A press. I leave that for a later step.

## The failure addressed now: death at the first Goomba (7 of 30 games, x = 301-313, unchanged by step 1)
In every one of them Mario is in the air when the network gives its jump cue at x about 245 (an earlier hop,
its own or a random action). It presses right+A, keeps A held ("4 2 2 2"), lands with A held, and A held on
the ground does not jump. It then runs into the Goomba, still choosing A actions for 3 to 5 decisions,
while its own Q values fall from 100 to 40, 30, 10: it sees the danger but cannot know that A must be released.

Two existing units describe this state:
- unit 122 = "enemy very close ahead" (fires 5-21 for one decision in every clean pass over the Goomba,
  15-36 for several decisions in the fatal approaches);
- unit 432 = "trouble" (below 4 in clean passes, 7-21 in the fatal ones).
S = pre122 + pre432 is above 24 only in the 6 fatal approaches of the baseline trace (25 states); the
highest value in a clean pass is 21.5, and there the network is certain of its action (Q[2] leads by 38).

In the fatal approaches the network's own preference Q[4]-Q[3] is +1.3 to +4.3 on most decisions and
jumps to +5.3 ... +8.6 on one decision - its jump cue for the Goomba's distance (5 of 6 cases).

## The edit (two more spare units; nothing from step 1 or the original network is changed)
Units 149 and 16 never fire (largest pre-activation -5.7 and -4.6, |W9| about 0.1). New input row for both:
row122 + row432, so that pre = S + bias:
  m1 = ReLU(S - 14),  m2 = ReLU(S - 22),  gate g = (m1 - m2)/8   (0 below 14, 1 above 22).
Output: Q[3] += 12*g,  Q[4] += 8.3*g   (W9[3,m1] = 1.5, W9[4,m1] = 1.0375, m2 the negatives, other rows 0).

## Why these numbers
- +12 on action 3 (right+B, A released): larger than the lead of any other action in the doom states
  (at most 8.6), smaller than the lead of the chosen action in a clean jump (22-40), so clean passes are
  untouched even when the gate is partly on.
- Action 4 gets 3.7 less than action 3: Mario releases A while the network's wish to jump is ordinary
  (below +3.7) and presses right+A+B on the decision where the wish peaks. A released, then pressed on the
  ground = a real jump, 2 decisions (24 px) before the Goomba in episodes 7, 11, 16, 27; later in 0;
  never in 8 (no peak there).
- Checked on the recorded states of calls 000 and 001: the greedy action changes in 17 states, 15 of
  them inside the 6 fatal approaches.

## What I expect
3 or 4 of the 7 first-Goomba deaths survive and go on to the pipes; score about 900-950.
The other games should replay exactly as in step 1 unless the gate fires somewhere new.
