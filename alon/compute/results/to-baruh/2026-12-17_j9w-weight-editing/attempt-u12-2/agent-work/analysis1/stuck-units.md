# stuck-units

## summary
MEASURED on call 000 (13143 decisions). States: stuck (maxQ<5) 10526, intermediate (5-40) 420, normal (>40) 2197.

1) Where the stuck units fire. Units 322, 349, 367 and 379 are the most selective. They are active in 99.7-100% of stuck states (medians 15.0 / 13.6 / 8.1 / 9.7) and in only 5-11% of normal states (p99 9.9 / 6.4 / 4.8 / 5.3; max 18.4 / 11.8 / 8.3 / 11.0).
- 432, 137 and 463 also fire in 100% of stuck states, but in 32%, 15% and 18% of normal states. 432 also fires at x<200; 137 and 463 also fire at blocks and stairs (x 1220-1690) and at the pipe-1 front.
- 244, 335 and 129 are weak: active in 32-43% of normal states.
- 148 and 446 are always on and act like biases. 148 is higher when stuck (53 vs 35); 446 is lower (51 vs 62).
- By position, the group is about 0 at x<400, at x 760-800 (on or just past pipe 3) and at x>920. It is high at x 480-760 and 800-920.
- Correlation with maxQ is -0.70 to -0.93. Intermediate states are about half-on (S median 29).
- Normal states where they fire are approaches to pipe 3 (x 660-670) and pipe 4 (x 867-898), with maxQ 40-60.
- Visual situation: the 7.weight rows read the ground band of the conv map (rows 4-6, cols 1-5; channels c4, c38, c48, c56, c51, c8). The pictures (work/img/stuck-units_unitpics.png) show a tall pipe (pipe 3 or 4) in the middle of the view with Mario at ground level next to it, standing or rising along it. In stuck states the camera is frozen, so the pattern is saturated.
- S = H322+H349+H367+H379: stuck p1 24, p10 42.8, median 46.6. Normal p90 3.0, p99 20.2, max 36.8.
- Where the stuck states are (x ranges): 7633 on top of pipe 2 at the left screen edge (x 601-640; eps 3, 4, 15, 28, 17); 1811 at the left edge between pipes 3 and 4 (x 760-830; eps 24, 5, 17, 20); 219 at the pipe-3 front (712-725); 53 at the pipe-4 front (888-900); 548 between pipe 1 and pipe 2 (480-600).

2) What drives the bad choices.
- Against R+A+B (stuck mean of Q[R+A+B]-Q[A] = -2.59 from hidden units, +0.48 from bias): 349 -15.9, 322 -6.4, 367 -6.4, 432 -4.9, 379 -2.4, offset by 148 +14.1, 446 +7.2, 137 +6.2, 463 +4.1, 244 +1.9. The R+A+B column is a high-gain column (W9[R+A+B,349] = -1.306 while the other actions are -0.01 to -0.43).
- Against R+A, on top of pipe 2 (x 612): Q[R+A]-Q[L+A+B] = -0.23. Unit 432 gives -3.3, 349 -2.2, 322 -2.1, 379 -0.5, 129 -0.4; against them 148 +3.3, 446 +2.0, 137 +1.3, 244 +0.8; bias +0.15. Q[R+A]-Q[A] = -0.21, with 432 the main driver (-2.3).
- So the leftward/A/up choice wins by tiny margins (0.005-0.4) that flicker.

3) Which stuck action: R+A.
- Deficit max-Q[R+A] in stuck states: median 0.30, p90 0.83, p99 1.93. At the pipe-3 front R+A is already greedy in 143 of 219 states.
- Deficit for R+A+B: median 2.0, p90 3.4, p99 7.5; at the pipe-3 front p90 9.1, p99 17.8; at the pipe-4 front p90 18.7.
- Needed boost per unit of S (deficit/S), at the 95th percentile of stuck states: 0.023 for R+A vs 0.082 for R+A+B. At those values R+A flips 3 normal states; R+A+B flips 20, 10 of which are R+B release decisions.
- 9.bias alone is not selective: +1 on R+A flips 151 normal states, +2 flips 348.

Evidence from the base games that R+A works when stuck at a pipe: eps 5 (steps 128-157) and 24 (steps 125-198) stood at x 722 with greedy R+A (Q about 2) for 30-70 decisions. Each cleared pipe 3 right after a random R+B released A: x 722 to 739 within 9 decisions, Q 2 to 16-28 to 90. Ep 17 cleared pipe 4 the same way from a standstill at x 898.

4) Proposed edit V1: W9[R+A, {322, 349, 367, 379}] += 0.05 (4 weights). Checked with the features and again with forward() on the saved file:
- Stuck: 97.2% R+A plus 1.0% R+A+B. Lead of R+A over the next action: median 2.04, p10 1.34. Converted (R+A or R+A+B): top of pipe 2 100%, left edge at 812 99.9%, pipe-3 front 99.1%, pipe-4 front 87%. Between pipes 1 and 2 only 34%.
- Intermediate: 86 of 420 changed. Normal: 9 of 2195 changed. Every change is X to R+A.
- Variant with one new thresholded detector unit: normal states changed 1, stuck 97.6% rightward.

## mechanism
The units 322, 349, 367, 379 (with 432, 137 and 463) form a correlated group: r = 0.86-0.97 for 322/349/367/432 over all states. Together they say "Mario at ground level with a tall pipe in the middle of the screen, low future reward".
- Through W9 they push all Q values toward about 0 in stuck states.
- Their action-specific weights are anti-rightward. 349 has -1.306 for R+A+B against -0.01 to -0.43 for the other actions, and 432 has -0.39 for R+A against -0.09 for L+A+B.
- The always-on 148 and 446 and the units 137 and 463 push back toward R+A+B.
- The net margins left over are tiny (0.005-0.4). The greedy action therefore flickers between L+A+B, A and up (and R+A at the pipe front), driven by small visual changes such as the timer digits.
- On top of pipe 2 at the left screen edge (x 612), L+A+B, A and up cannot move Mario. Up releases A, so the next A press only makes an in-place jump. The same happens at the left edge at x 812. Five games sat like this for about 1900 decisions.

Jump rule with a constant greedy action in a static state:
- A jump starts only on the first A-press after a decision without A, while Mario stands on something.
- If the constant action holds A (R+A), the release must come from a random action. 7 of the 12 actions lack A, so the chance is 0.05 x 7/12 = 2.9% per decision. The mean wait is about 34 decisions, and the chance of a release within 100 decisions is 95%.
- The next greedy R+A then starts the jump. It reaches full height only if A stays held for about 8 decisions (32 frames). The chance that no random non-A action cuts it is about 0.97^8 = 0.79. So the expected time to clear is about 45-50 decisions, far below the about 1900 decisions these games sit stuck.
- The rising states after a press already choose an action with A in 95% of the 148 recorded cases (mostly R+A+B, with Q climbing). V1 can only raise this (measured 96%), because it only promotes R+A.
- If the constant action lacks A (R+B or R), a jump starts only on a random action with A (0.05 x 5/12 = 2.1%). The next greedy decision, also a stuck-like state, would release A after 4 frames: a hop of about 25 px, which is not enough for a 48-64 px pipe. So R+B is the wrong stuck action.
- R+A+B is the same as R+A against a wall, because speed is 0 so the jump category is the same. It is only better when running up from the left edge. It needs a 4-6x larger weight change (the R+A+B deficit at pipe fronts is up to about 20), and that change would turn normal R+B release decisions into R+A+B.
- Being stuck scores the same as dying, so leaving the safe top of pipe 2 toward the goombas costs nothing.

Physics note (game knowledge, not measured): standing jump about 66 px, running jump about 80 px, pipes 3 and 4 are 64 px. This matches the clearances from a standstill seen in eps 5, 17 and 24.

Two kinds of deaths at the pipe-3 front:
- Rising against the pipe, then L+A+B: ep 1 steps 83-85 and ep 23 step 85. V1 turns these into R+A, which should carry Mario over (inferred from the trajectories, not simulated).
- Already landed with A held: eps 13, 19 and 22. Here a goomba arrives before any release, and V1 does not help.

## edit 1: V1: stuck-gated R+A bonus (W9 only, 4 weights)  (confidence medium)
### exact_change
9.weight[2, h] += 0.05 (float32) for h in {322, 349, 367, 379}. New values: W9[2,322] -0.29421 -> -0.24421, W9[2,349] -0.17156 -> -0.12156, W9[2,367] 0.03439 -> 0.08439, W9[2,379] -0.21620 -> -0.16620. Nothing else changes. Saved as work/agents/stuck-units/v1_RA_delta0.05.npz.

### rationale
Q[R+A] gains 0.05*S, with S = H322+H349+H367+H379. S is about 47 when stuck (p10 42.8) and about 0 in normal play (p90 3.0, p99 20.2, max 36.8).

These four units were chosen because they have the lowest activity in normal states (5-11% active). 432, 137 and 463 are less selective, and 148 and 446 are always on.

How 0.05 was chosen: the boost needed per unit of S is (maxQ - Q[R+A]) / S. Its 99th percentile is:
- 0.015 on top of pipe 2 (x 601-640, 73% of stuck states);
- 0.025 at the left edge at 812 (17%);
- 0.045 at the pipe-3 front;
- 0.052 at x 831-887.
So 0.05 is 2-3x the need of the two big clusters and about 1x the 99th percentile at the pipe fronts. In Q units it gives +2.3 on top of pipe 2 (deficit p99 0.73), +2.2 at 812 (p99 1.22) and +2.8 at the pipe-3 front (p99 2.8).

In normal states the change in Q[R+A] is at most 1.84 (p99 1.0). The typical normal R+A gap is 3.9 (median), so only near-ties flip.

R+A rather than R+A+B: at a wall the two make the same jump, and R+A needs a 4x smaller boost, with far fewer normal flips (3 vs 20 at equal coverage).

### offline_check
Recomputed Q for all 13143 recorded states (features path); forward() on the saved file gives the same counts on exact rows.

Stuck (10526): greedy becomes R+A 97.2%, R+A+B 1.0%. R+A lead median 2.04, p10 1.34. By cluster:
- top of pipe 2: 100% R+A (lead median 2.10, p10 1.86);
- left edge at 812: 99.9% (lead median 1.40);
- pipe-3 front: 99.1%;
- pipe-4 front: 87%;
- x 483-560 (wandering between pipes 1 and 2, all six of those games cleared pipe 2 anyway in the base run): only 34%.
Not rightward: 189 states, 163 of them at x 480-561.

Intermediate: 86 of 420 changed: A->R+A 32, R+A+B->R+A 24, R+B->R+A 12, L+A->R+A 6, L+A+B->R+A 4, down->R+A 4, L->R+A 2, up->R+A 2. By x: 480-560: 3, 560-600: 34, 640-700: 8, 700-726: 18, 800-888: 17, 888-900: 6.

Normal: 9 of 2195 changed, all with base gap under 0.7:
- A->R+A at x 509, 539, 540, 541 (Mario in the air after pipe 1; harmless);
- R+B->R+A at ep 1 step 63, x 514. This is the one harmful change: it removes the release before the pipe-2 jump.
- L+A->R+A and L+B->R+A at x 876 and 880 (ep 24, hesitating at pipe 4);
- R+A+B->R+A at x 557;
- noop->R+A at x 959 (the second noop still releases).

Rising decisions after presses at pipe fronts: with A 95% in the base, 96% after V1.

Release decisions right before presses at pipe fronts: only 2 of 12 are kept; 10 R+B/L become R+A. Share of release decisions at the pipe fronts: 3.7% in the base, 0.9% after V1.

Last decisions of died games: L+A+B becomes R+A at ep 1 steps 83-85, ep 13 steps 82-83, ep 19 steps 80-82, ep 22 and ep 23 steps 85-86. Static A/L+A+B becomes R+A in the time-limit games (eps 3, 4, 15, 24, 28) and in ep 5 (x 818) and ep 21 (x 895).

### expected_effect
The five time-limit games (stuck on top of pipe 2 at x 612, or at the left edge at x 812) and the shorter stuck stretches in eps 5, 17, 20 and 21:
- Mario walks right with A held (off pipe 2 to the pipe-3 front, or from 812 to the pipe-4 front).
- He pushes against the pipe until a random action releases A (about 34 decisions on average).
- He jumps; the rising states keep A and push right, and he clears the pipe as eps 5 and 24 did in the base run. Expected time to clear is about 45-50 decisions.

Also likely to save the pipe-3 deaths where Mario reached the pipe while still rising (ep 1 and ep 23 type).

Guess: +100 to +400 x for most of the about 5 time-limit-like games, i.e. roughly +20 to +60 on the mean. This is not measured; it depends on goombas and on behavior after pipe 3.

### risks
- It removes the network's own release decisions (R+B) in states that look stuck, so jumps at pipe fronts must wait for a random release (expected wait about 26 instead of about 15 decisions). Goombas between the pipes get more time to kill Mario.
- It does not fix Mario landing at a pipe with A held while a goomba approaches (eps 13, 19, 22). That needs a release on landing.
- One recorded normal state loses its release before a jump (ep 1, x 514); about 1 in 2000 normal decisions may change like this in new games.
- Behavior in unrecorded states, such as walking from x 612 to 722, is predicted from similar recorded states (x 641-712, which become R+A in 155 of 159), not simulated.
- Coverage is weaker at the pipe-4 front (87%) and between pipes 1 and 2 (34%).

## edit 2: V1-detector: thresholded stuck-detector unit -> R+A (W7 row + bias + W9 column of one dead unit)  (confidence medium)
### exact_change
Use dead unit 177 (never active in the recorded states; max pre-activation -8.4).
- 7.weight[177,:] = 7.weight[322] + 7.weight[349] + 7.weight[367] + 7.weight[379]
- 7.bias[177] = (b7[322]+b7[349]+b7[367]+b7[379]) - 20 = -0.3456 - 20 = -20.3456
- 9.weight[:,177] = 0 for all 12 actions, except 9.weight[2,177] = 0.1 (old column was -0.044 to +0.019)
That is 3136 + 1 + 12 changed values. Saved as work/agents/stuck-units/detector_theta20_c0.1.npz.

### rationale
The ReLU sum S used by V1 cannot see negative pre-activations. In the normal states that V1 flips (x 509-541), unit 367's pre-activation is -8 to -16. Because of that, the sum of the four pre-activations P is much more selective than S: P is -5 to +5 in those states while S is 13-14. Over all states, normal P has median -38, p99 18.6, max 36.7; stuck P has p1 24 and p10 42.8, and is 41-45 at p1 in the static clusters.

How the numbers were chosen:
- Threshold 20: above the 99th percentile of normal P (18.6) and below the p1 of the static stuck clusters.
- c = 0.1: the boost is at least 2.1 in the static clusters (P-20 is at least about 21, and their deficit p99 is at most 1.22), and about 3.6-4 at the pipe fronts (P-20 median 36-40, deficit p99 2.8).
- In normal states the boost is at most 0.1*(36.7-20) = 1.67, and 0 in 99% of them.

### offline_check
Recomputed with hidden = relu(feat @ W7.T + b7).
- Stuck: greedy R+A 96.3%, R+A+B 1.3% (97.6% rightward); not rightward 255, of which 224 at x 480-561.
- Intermediate: 83 changed (A->R+A 28, R+A+B->R+A 20, R+B->R+A 13, L+A->R+A 9, L+A+B->R+A 5, down->R+A 4, L->R+A 2, up->R+A 2).
- Normal: 1 changed (ep 24 step 281, x 876, L+A->R+A, a hesitation in front of pipe 4).

### expected_effect
Same stuck-state behavior as V1, without the 8 extra normal-state changes, in particular without removing the pre-jump release at x 514.

### risks
Larger edit: a full W7 row. It is linear in the conv features, so in unseen parts of the level (stairs, flag) P could exceed 20 by chance (not observable in this trace; the recorded normal max is 36.7, near pipes 3 and 4 only). It keeps V1's loss of release decisions at pipe fronts (13 R+B->R+A intermediate changes). Coverage between pipes 1 and 2 is weak because P there is only about 26.

## open questions
1) Release on landing. V1 fixes the direction but not the timing. When Mario lands at a pipe with A held (eps 13, 19, 22), he waits for a random release and a goomba often arrives first. A complementary edit would make the descending/landing decisions just before the pipe front (Q 10-40, S 15-35 in the recorded data) choose R or R+B, and keep R+A once standing. With these units, rising and descending states are hard to tell apart; another analyst could look for units that encode vertical motion.

2) Variant V2: boost all four rightward actions (R, R+A, R+B, R+A+B) by +0.05 on the same 4 units. This keeps the network's own choice among rightward actions:
- 11 of the 12 recorded release decisions before presses are kept, and the release share at pipe fronts rises from 3.7% to 6.8%;
- stuck states become 99.7% rightward (R+A 83%, R 9%, R+B 4%, R+A+B 3%);
- normal states changed: 16;
- but in about 25 intermediate states an action with A (A, L+A, L+A+B) becomes R or R+B, which may cut a jump. Example: ep 23 step 85, rising against pipe 3, where V1 gives R+A and V2 gives R.
I judged V1 more robust, but a scoring call could tell which is better. I did not tune it further.

3) Pipe-4 front (87% covered) and the 483-560 wandering zone (34%) have larger deficits; a larger delta (about 0.075) would cover the pipe-4 front at 95% at the cost of more normal flips. I did not explore this, to avoid a parameter search.

4) Whether B in the air matters in this emulator (from my game knowledge: no), and the exact standing-jump height margin over 4-tile pipes (about 2 px). The observed clearances from a standstill (eps 5, 17, 24) suggest it is fine.

5) Not modeled: goombas between pipes 2-3 and 3-4 meeting Mario after he leaves the safe top of pipe 2. This costs nothing on score, since being stuck already scores the same as dying.

## files
<packet>\work\agents\stuck-units\common.py
<packet>\work\agents\stuck-units\evaltool.py
<packet>\work\agents\stuck-units\a1_units.py
<packet>\work\agents\stuck-units\a2_decomp.py
<packet>\work\agents\stuck-units\a3_where.py
<packet>\work\agents\stuck-units\a4_jumps.py
<packet>\work\agents\stuck-units\a5_w7.py
<packet>\work\agents\stuck-units\a6_loc.py
<packet>\work\agents\stuck-units\a7_select.py
<packet>\work\agents\stuck-units\a8_presum.py
<packet>\work\agents\stuck-units\a9_required.py
<packet>\work\agents\stuck-units\a10_decomp_ra.py
<packet>\work\agents\stuck-units\a11_bias.py
<packet>\work\agents\stuck-units\e1_ra.py
<packet>\work\agents\stuck-units\e2_variants.py
<packet>\work\agents\stuck-units\e3_v2detail.py
<packet>\work\agents\stuck-units\e4_acut.py
<packet>\work\agents\stuck-units\e5_endings.py
<packet>\work\agents\stuck-units\e6_detector.py
<packet>\work\agents\stuck-units\e7_v1_normal.py
<packet>\work\agents\stuck-units\make_v1.py
<packet>\work\agents\stuck-units\check_detector.py
<packet>\work\agents\stuck-units\r1_unitpics.py
<packet>\work\agents\stuck-units\v1_RA_delta0.05.npz
<packet>\work\agents\stuck-units\detector_theta20_c0.1.npz
<packet>\work\img\stuck-units_unitpics.png
<packet>\work\img\stuck-units_e03_68-115.png
<packet>\work\img\stuck-units_e03_zoom.png
<packet>\work\img\stuck-units_e03_300.png
<packet>\work\img\stuck-units_e24_150.png
<packet>\work\img\stuck-units_e20_118.png