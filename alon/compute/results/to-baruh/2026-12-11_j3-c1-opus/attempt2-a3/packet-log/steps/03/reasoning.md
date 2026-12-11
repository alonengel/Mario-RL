# Step 3: break the "A still held" lock when Mario stands against pipe 2

Built on step 2 (log/steps/02/network.npz, score 1373.2; units 59 and 76 unchanged).

## What I saw (calls 000-002, identical for x < 1000 because steps 1-2 only act near pits)
- A jump starts only when A goes from released to pressed on the ground. When Mario's jump fails to clear a pipe
  (taken off too early, or cut by a random release) and the network keeps pressing A during the descent, he lands
  at the pipe base with A held. There the network outputs a small positive dq (+0.1..+0.4 at pipe 2) every
  decision, so A is never released and no new jump can start. Only a random action (2.5% per decision) frees him.
- In call 002, 9 of 30 games got stuck at pipe 2 (x 594) for 9, 12, 33, 38, 41, 43, 52, 78, 84 decisions; similar
  locks at pipe 3 (x 722, up to 88) and pipe 4 (x 898, up to 79). Being stuck at pipe 2 strongly predicts dying
  between pipes 2 and 3 (5 of 11 stuck games died there vs 1 of 19 that were not stuck): while Mario waits, the
  Goomba there walks back to pipe 2 and he lands next to it.
- Descent vs. ascent is not cleanly encoded in the conv features, so a general "release while falling" unit is not
  safe. But while Mario walks in place against the pipe his walking animation keeps cycling, and conv channel 8 at
  (r5,c4) follows it: at pipe 2 it reads ~0.5 most decisions and 0.8-1.1 every 3-4 decisions; it is 0.0 as soon as
  Mario rises. In-air states next to pipe 2 never exceed 0.68. Conv channel 7 at (r4,c3) marks the taller pipes 3/4
  and is used as a veto (without it some fast rises at pipe 3 would be cut).

## The edit
Dead hidden unit 418 (pre-activation -0.19 +- 0.05, tiny weights) becomes
R = ReLU(5*ch8(r5,c4) - 5*ch7(r4,c3) - 3.25)  (bias += 0.20 - 3.25),  `9.weight[0,418]` += 1, `9.weight[1,418]` -= 1,
i.e. dq -= 2R = 10*(ch8 - 0.65 - ch7) when positive. On an animation peak this forces one release; on the next
decision R is 0 again and the network's own small positive dq presses A, which now starts a jump.

Checks with the exact forward() on the 6731 recorded states of call 002: dq changes only at x 593-898, all at pipe
bases (pipe 2: 453 flips over the full recorded stuck runs, pipe 3: 30, pipe 4: 6), never elsewhere; 0 flips
during a fast rise. Replaying the recorded stuck runs at pipe 2, a release followed by a press would occur after
4-7 decisions in 7 of 9 runs (instead of 12-84); eps 8 and 19 are not covered (ch8 stays < 0.65 there).

## What I expect
- Much shorter stalls at pipe 2 (and some at pipes 3/4); games that got stuck now cross pipe 2 like the unstuck ones,
  which should remove some of the Goomba deaths between pipes 2 and 3 (e.g. ep 12, stuck 84 then died at 663).
- Everything after pipe 4 shifts in time for those games, so later outcomes reshuffle.
- Expected score: roughly +30..+100 over step 2, with noise.
