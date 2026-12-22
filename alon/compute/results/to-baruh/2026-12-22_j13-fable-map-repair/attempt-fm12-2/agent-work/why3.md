# Step 3: hold A while rising only in the lower rows; let go higher up

## What step 2 did (call 002, score 1602.47; baseline 1496.37)
The hold works: in the step-2 trace A is pressed in 94 % of the rising decisions (baseline 59 %), nobody died at
the foot of pipe 4 (x 898; 3 in the baseline, 7 in step 1), and the valley between the stair pyramids is now
left again after a few tries. But two new places kill:

- **Pit 1 (x 1104-1136): 8 deaths (1 in the baseline).** 7 of them are the same flight: Mario lands on top of
  pipe 4 (x about 930, row 6), jumps at once and A stays down through rows 5, 4, 3, 2, 1 and even at the top of
  the jump (`right+A+B` four times in row 1). This longest possible jump comes down at x 1116-1122, in the pit.
  The games that walked off the pipe, or let go early, landed at x 990-1070 and then cleared the pit from the
  floor (13 of 14).
- **Pit 3 behind the second staircase (x 2448-2479): 6 deaths of 10 arrivals (1 of 6 in the baseline).**
  Good pattern (baseline episodes 4, 10, 19, 27): A held for 4 decisions (rows 9, 8, 7, 6), Mario comes down on
  the top step at x 2405-2417 with A released (the network is strongly against A there, margin -16), and the next
  decision jumps the pit with a fresh press (margin +25). Bad pattern (step 2, episodes 0, 20, 29): A held for a
  5th decision, he floats in row 5 until x 2417 and comes down at x 2424-2429, where the network already
  presses A for the pit (+16) while he is still in the air. The press is wasted, A stays down, and he walks off
  the edge.

Both come from holding A too high. One cause is my own mistake: unit 141, which I put in the "rising" group,
is really a height unit (on in 96 / 95 / 87 % of all states with Mario in rows 1 / 2 / 3, rising or not, with
activation about 10), so it forced A at the top of high jumps. Unit 469 is the group member that covers the
high rows (on in 65-78 % of rising states in rows 3-5, 7 % in row 9).

## The edit (from `base.npz`; compared with step 2)
1. Rising group without 141 and 469: units 277, 289, 254, 503, 402, 318, 113 keep
   `W8[right+A, right+A+B, A] += 0.6`.
2. Unit 141 now works the other way: `W8[a, 141] -= 0.3` for the five A-actions (about -3 Q when Mario is in
   rows 1-3, about -2 in half of the states in rows 4-5).
3. Unchanged: `W8[a, 426] -= 0.03` for the five A-actions.

## Check on recorded states (forward pass only, no game)
A pressed while rising, by Mario's row, on the step-2 states:
row 9 / 8 / 7 / 6 / 5 / 4 / 3 / 2 / 1 = 0.94 0.97 0.91 0.73 0.34 0.12 0.31 0.41 0.45
(step 2: 0.95 0.98 0.97 0.96 0.94 0.63 0.85 0.93 1.00; baseline network: 0.68 0.65 0.69 0.28 0.30 0.16 0.13 0.39 0.66).
Not rising in rows 1-3: 0.27 (step 2: 0.94). Standing states are as in the baseline (enemy within 2 cells 0.75-0.91).

So a jump from the floor is held for three decisions almost always and for the fourth in 3 of 4 cases (a running
jump needs four for a 4-tile pipe), the fifth is rare; from the top of pipe 4 the jump is now a short hop.

## What I expect
- Pit 1: back to the baseline level (0-2 deaths instead of 8).
- Pit 3: the 5-decision hold becomes rare (about 1 in 5 jumps instead of 4 in 5), so most games should arrive
  on the top step with A released; I expect 1-3 deaths instead of 6.
- Pipes: a little worse than step 2 (the fourth hold decision drops from 0.96 to 0.73), still far better than
  the baseline (0.28); maybe 1-2 deaths at x 898.
- Score: clearly above step 2; my guess is about 1900-2100.
