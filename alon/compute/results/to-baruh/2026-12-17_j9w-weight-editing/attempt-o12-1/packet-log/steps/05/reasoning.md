# Step 5: back to the step-3 network (identical weights to log/steps/03/network.npz)

## Result of step 4 (call 004, 815.9) compared with step 3 (call 003, 885.9)
Step 4 did what it was built for: pipe 3 was crossed much faster (median 17 decisions after reaching x = 715, longest 89;
step 3: median 60, longest 578), because jumps next to the pipe now go to full height.
But more games died at the pipes:
- pipe 3: 4 of 17 games died there (step 3: 2 of 18). Games 1, 13, 19, 23: Mario lands at the pipe with A held,
  keeps A held for 1-4 decisions (S is still below 70 right after landing), then releases, and the Goomba that followed him
  arrives before the new jump.
- pipe 4: games 10, 24, 26 chose right+B (A released) on every decision at x = 898 for 10+ decisions and never pressed A again:
  at pipe 4 the "blocked" signal S is higher than at pipe 3, so the second gate (RB bonus above S = 70) wins every time.
  A Goomba then reached Mario.
So releasing A only on the ground does not work reliably with this network, and the hops of step 3 (A released often,
also in the air) are what protects Mario from the Goombas that follow him to pipes 3 and 4 (the hop lands on them).
The same was seen in step 2 (A held at the pipe: 3 deaths at pipe 3).

Correction to the step-4 notes: "13 of 7255 normal decisions change" was counted on calls 000-001 only;
on calls 000-003 it is 21 of 9966.

## This step
The network of step 3 again (gated "blocked" unit 0, threshold S = 30, bonuses R +0.065, RA +0.055, RB +0.085, RAB +0.05 per unit of S,
scaled by 0.1): the base network's behaviour everywhere except when Mario is blocked at a pipe, where it moves right and hops.
It had the best score (885.9) and the best pass rates where my edits act (pipe 2 to pipe 3: 16 of 23, pipe 4 zone: 12 of 16).
I expect the same score as step 3 (the test games are fixed and the weights are identical).
