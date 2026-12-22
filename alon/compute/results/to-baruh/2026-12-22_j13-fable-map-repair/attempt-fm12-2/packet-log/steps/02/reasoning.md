# Step 2: keep A down while Mario rises (and take back step 1)

## What step 1 taught me (call 001, score 1182.3, baseline 1496.37)
Step 1 made `right+A+B` the default when unit 487 is on. Unit 487 is on not only in the fully silent states but
also (activation about 20) when Mario stands at the foot of a pipe after a jump that was too low. There the
baseline network backs off to the left, runs up and jumps again (for example baseline episode 24 at x 898).
My edit replaced that by `right+A` held forever: A is never released, so no jump starts, and the two Goombas
between pipes 3 and 4 kill him. 7 games ended at x 898 (3 in the baseline). The diagnosis of the silent states
was right, the default I chose was wrong. **This step starts again from `base.npz`; the edit of unit 487 is gone.**

## What I saw
The reason Mario lands at the foot of the pipe in the first place: his jumps are cut short. A jump goes higher
only while A stays down. In the baseline, in awake states, the policy presses an A-action in only 65 %, 69 %,
64 %, 39 % and 24 % of the 1st ... 5th decision in which Mario rises - so about 1 jump in 10 is held for four
decisions. Pipes 3 and 4 are 4 tiles high: a running jump needs A for about 4 decisions, a walking jump about 6.
The same cut jumps drop him into the pits (baseline episodes 0, 14, 22, 24 at x 1410: `down`, `right+B`, `noop`
while still rising). In the air the A-or-not choice is made by many small contributions (no unit above 1 Q point),
while on the ground a few gate units decide it (38, 288 against A; 482, 257, 511 for A), i.e. in the air the
choice is close to noise.

## Units used
Hidden units 277, 289, 254, 503, 469, 402, 318, 113, 141 are on when Mario moved up a row in the last decision
and seldom otherwise (on while rising / while falling in the air / while standing: 277 .49/.05/.02, 289
.44/.04/.05, 254 .44/.07/.02, 503 .30/.00/.00, 469 .40/.02/.11, 402 .43/.06/.07, 318 .61/.10/.08, 113
.26/.02/.00, 141 .36/.06/.09). Each covers only some rows; together their summed activation is above 3 in 98 %
of the rising states when Mario moves 8+ px per decision, 83-88 % at 4-8 px, and 50-66 % when he is slow.
Their output weights are flat: they raise the value of the state and say nothing about A.

Unit 426 is on in practically every awake state (activation about 20-28) and off in the silent ones.

## The edit (`8.weight` only, 32 numbers)
1. For each of the 9 rising units: `W8[right+A] += 0.6`, `W8[right+A+B] += 0.6`, `W8[A] += 0.6`
   (the three A-actions that do not turn back). Their summed activation is typically 10-35 while rising, so this
   is decisive; which of the three is taken stays the network's choice.
2. `W8[a, 426] -= 0.03` for the five A-actions (about -0.75 Q in awake states, nothing in silent ones). Reason:
   the rising units are still partly on for a decision or two after the top of the jump; without a counterweight
   A would be pressed more often while falling (49 % instead of 35 % in the last decision before landing), and
   landing with A down is what prevents the next jump. The counterweight brings these back to the baseline level.

## Check on the recorded baseline states (forward pass only, no game)
A pressed in rising decision 1 / 2 / 3 / 4 / 5+: 0.65 0.69 0.64 0.39 0.24 -> 0.95 0.97 0.98 0.90 0.98.
Last decision before landing: 0.35 -> 0.34. Standing: 0.24 -> 0.27; standing with an enemy within 2 cells:
0.79 -> 0.81; enemy at 3-4 cells: 0.60 -> 0.56. Silent states: unchanged (0.1 % of decisions change).
`left` actions in awake states: 9 % -> 6 %.

## What I expect
- Jumps are held to full height: more pipes cleared at the first attempt, fewer games that end at x 690-900
  (9 of 30 in the baseline), fewer falls into the pits at x 1130 and x 1410 (5 of 30).
- Risk: longer jumps land in other places than the ones the network is used to; it may land on or next to enemies
  more often. Slow jumps from a standstill are covered only about half of the time.
- I expect a clear gain over the baseline (around +200), and will check in the trace: hold rate while rising,
  number of deaths at x 690-900 and in the pits.
