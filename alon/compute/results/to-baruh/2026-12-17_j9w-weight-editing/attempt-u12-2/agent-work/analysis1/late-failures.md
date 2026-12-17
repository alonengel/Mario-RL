# late-failures

## summary
Scope: the 11 games after pipe 3. Causes come from pictures plus the Q/action sequences. Mario's height comes from action-prior's tracker (work/agents/action-prior/mario_track.npz), which I spot-checked by eye.

**Six games ending at x 800-899**
- **ep10 (800): goomba.** Steps 305-308: L+A in the air after the pipe-3 jump (L+A beat R+A+B by 0.8-2.7). Speed fell from 11 to 6 px/step, Mario came down short and hit the left goomba of the pair from the side.
- **ep18 (864): goomba.** A random 'down' at 115 allowed a second, very high jump from the top of pipe 3. Steps 118-122: L+A in the air (speed down to 5). Step 130: R+A+B pressed one step before landing (Mario about 23 px up), so A was still held at landing (131-134). He could not jump and touched the goomba.
- **ep20 (890): stuck at pipe 4, then goomba.** He stomped one goomba. Step 120 (x 865): L+A+B, with R+A+B 10.4 behind. Steps 122-131: walked left with L+A+B into the remaining goomba at the left screen edge (x 804).
- **ep21 (898): stuck at pipe 4, then goomba.** He stomped one goomba. Steps 123-131: L+A+B away from the pipe. Steps 153-171: 'A' held at x 895 (max Q about 3). The remaining goomba walked into him.
- **ep24 (898): stuck at pipe 4, time limit.** He stomped both goombas. Steps 219-222 (Lb, a, a, Lab) and 287-298 (Lab) walked him away from the pipe. He then stayed pinned at the left edge x=812 for about 1700 decisions pressing A / L+A+B.
- **ep5 (899): stuck at pipe 4, then goomba.** His one real pipe-4 jump (209-212) was cut by a random R+B at 213 (top of the jump about 52 px, 64 px needed). After that: L+A+B back to the edge (x 818), 'A' for 50 decisions, and the returning goomba killed him at step 296.

**Five games past x 1000**
- **ep26 (1122): fell into pit 1.** At step 217 he pressed R+A+B at the top of a small hop. A stayed held from landing (219) through the whole run-up (220-227, R+A+B ahead of R+B by 2.0-12.0), so there was no jump at the edge.
- **ep12 (1231): random bad luck.** A random 'up' at 266 released A, so the next greedy R+A+B (267) became a jump into the goomba that had fallen onto the ?-block row at x about 1232. Without it A stays held and Mario runs under the blocks, as ep17 and ep2 did.
- **ep9 (1244): same falling goomba.** A deliberate R+B at 132 then R+A+B at 133 (R+A+B ahead by 4.2) jumped him into it.
- **ep17 (1410): fell into pit 2.** Step 365 'A' jumped 53 px before the pit with no right. Steps 368-370 (L, L+A, L+A; margins 0.09-0.47 over the next action) released A and pushed left, so speed fell from 12 to 7 and he came down short. Note ep17 had also been stuck at pipe 4 for 68 decisions before escaping.
- **ep2 (1792): goomba pair at about x 1790.** He came down right in front of them. Step 416: 'L' (beat L+A by 0.02). Step 417: R+B, with R+A+B 8.6 behind, so no jump.

**Random actions:** only ep12 is purely random bad luck. ep5, ep18 and ep2 were helped along by a random action. ep10, 17, 20, 21, 24, 26 and 9 are policy failures.

**Which hidden units cause the pipe-4 stall (measured)**
- In "Mario slow or stalled near a pipe" the network switches to a separate set of hidden units, which I call stuck mode. Units 349, 322, 367, 379, 432, 463 and 137 are about 100% active there and 3-13% active in normal states. The normal-mode units (267, 132, 471, 313, 280, ...) switch off.
- Before pipe 4, at x 850-900 with Q<15 (144 states), R+A+B trails L+A+B by 5.5 on average. Unit contributions: 349 −23.6, 367 −10.4, 322 −9.4, 432 −6.9, 379 −3.4; against them 463 +9.7, 137 +7.3, plus the always-on units 148 +16.3 and 446 +9.3.
- Base choices when stalled at pipe 4 (95 states): L+A+B 39, A 34, R+A+B 11, R+A 4. At the left edge (1788 states): A 1301, L+A+B 448.
- Stuck mode (units 349+322+367+379 ≥ 15) appears only near pipes (x 400-750, 800-900) plus 8 decisions as ep26 fell into pit 1.

**How games escaped a pipe in the baseline:** 7 of 16 got past pipe 3 and 5 of 9 past pipe 4. Some did it with a run-up jump held on R+A+B. The rest stood at the pipe pressing R+A / R+A+B until one action without A (often random) released it, and the next R+A+B started a jump.

**EDIT A' (my main proposal), offline on 13143 recorded states**
- 9746 greedy decisions change, all to R+A+B, 99.6% of them in deep-stuck states.
- Normal states (Q>40, 2195 of them): 0 change. Decisions at x<400 or x≥900: 0 change. Ten episodes are completely untouched.
- R+A+B now wins in 100% of stalled-at-pipe-4, between-pipe, left-edge, stalled-at-pipe-3 and pipe-3-edge states. Its lead over the next action (p5 / median): 8.4 / 18.3 at pipe 4, 4.6 / 5.9 at the left edge, 11.5 / 20.4 at pipe 3.
- Checked through mario_tool.forward() on 11 states.

**EDIT A (3-number alternative):** same coverage, but it also changes 40 normal-state decisions. 24 of them are at x 500-600 on the approach to pipe 2. For example ep9 steps 64-65: a release (R+B) that made the pipe-2 jump possible becomes R+A+B.

**Not measured:** how much the score gains. My guess is that most of eps 5, 20, 21, 24 would get over pipe 4, and that the same unit also affects the 9 games that failed at pipe 3.

## mechanism
**1. Pipe 4 (and pipe 3) stall – the main problem after pipe 3**
- Once Mario is slow or blocked near a tall pipe, the network leaves its normal mode. The units that drive running (267, 132, 471, ...) go to 0 and the stuck cluster (349, 322, 367, 379, 432, 463, 137) switches on with activations of about 10-20. Max Q drops to about 0-5.
- Five of these units hold strongly negative R+A+B weights. W9[R+A+B,h] minus the mean over the other actions is −1.15, −0.79, −0.41, −0.41, −0.25 for 349, 367, 322, 432, 379. Their left actions get +0.08 to +0.24.
- Units 463 and 137 push R+A+B up (+0.41, +0.52), but at pipe 4 the net result is about −5.6 for R+A+B against L+A+B, and up to −22 in single states.
- So the stall resolves to L+A+B (walk back to the left screen edge, x 812/818 at pipe 4, 611 at pipe 3), 'A' (stand still holding A) or 'up'. None of these moves right, and because A is held they cannot start a jump.
- The same units, partly active (349 at about 13), already push R+A+B down by about 10 on the way in to pipe 4. That is why ep20, 21 and 24 turned left at x 857-886.
- Game rule that matters: a jump starts only when A goes from released to pressed while Mario is on the ground. A fixed state therefore gives a fixed action. If that action is R+A / R+A+B, Mario escapes as soon as any action without A occurs (random actions do this 2.9% of decisions) and he then holds A for about 8 decisions. This is how every baseline pipe escape worked. With L+A+B or A he never escapes, and eventually the leftover goomba from the pair kills him (eps 5, 20, 21) or the time runs out (ep24).

**2. A pressed in the air before landing**
- The network presses R+A+B at the top of a hop or while coming down (ep26 step 217 about 40 px up, ep18 step 130 about 23 px up).
- A is then still held at landing, so the R+A+B chosen on every decision of the run-up starts no jump: ep26 fell into pit 1, ep18 hit a goomba.
- R+A+B led R+B by only 0.3-3 at these decisions. No existing unit cleanly separates falling from rising (best AUC 0.63, unit 89), so this cannot be fixed by reweighting.

**3. Steering left in the air**
- In normal mode, 161 of 176 greedy left choices are L+A in the air, mostly right after clearing pipe 3 or pipe 4. They usually win by only 0.5 (p50) to 1.6 (p90) over the best non-left action.
- Speed drops from 11-12 to 4-7 px/step. Jumps come down short: ep17 into pit 2, ep10 and ep18 in front of the goombas. The slower run-up also weakens later jumps (ep26 jumped at 7 px/step).
- The preference is spread over many normal-mode units (447, 20, 230, 227, 429, 37), with 20/230/227/370/122 higher than in other in-air states.

**4. Hazards with no clean single-unit cause**
- The goomba that falls onto the ?-block row at x about 1232 (ep9 deliberate jump, ep12 random).
- Not jumping at the goomba pair at x about 1790 (ep2).

## edit 1: A' - thresholded 'stuck at a pipe -> push right and jump' unit (recommended)  (confidence high)
### exact_change
Build a new detector in dead hidden unit 177 (never active in call 000; any other dead unit works if 177 is taken):
- 7.weight[177,:] = 7.weight[349,:] (copy, 3136 values).
- 7.bias[177] = 7.bias[349] - 9.0, which is -0.0567 - 9 = -9.0567 (base value -0.0608).
- 9.weight[:,177] = 0 for all 12 actions, then 9.weight[4,177] = +2.5 (action 4 = R+A+B).
- Effect: Q[R+A+B] += 2.5 * max(0, h349 - 9).
- File: work/agents/late-failures/editA2_T9_K25.npz (script make_editA2.py 9 2.5).
- Size: 7.weight L2 8.78, 7.bias 9.0, 9.weight L2 2.55.
- Scale is free: multiplying the 7.weight row and 7.bias by s and dividing 2.5 by s gives the same network.

### rationale
Unit 349 is the strongest and cleanest stuck-near-pipe unit. It is the largest R+A+B penalty (W9 1.15 below the other actions' mean) and has 0 activation at x<400 and in Q>70 states.

Why threshold 9:
- Among recorded normal states (Q≥40) where the network chose an action without A (the releases that make jumps possible; 1077 states), 349 is never above 8.8.
- In stalls at pipes 3/4, its 10th percentile is 11.9 and its median 13.65.
- So T=9 leaves every recorded release untouched while firing in almost every stall.

Why weight 2.5:
- In stalls, R+A+B trails the best action by p50 2.05, p90 3.34, p99 7.08.
- At the 10th-percentile activation (11.9 - 9 = 2.9), 2.5 x 2.9 = 7.3, which beats the p99 shortfall.
- At the median (4.65 above threshold), +11.6.

Why R+A+B: at a blocked pipe, a right+A action is the only one that escapes. It waits for any release (random 2.9% per decision), then the next R+A+B jumps. It matches what the network already does in successful escapes and while rising beside a pipe, so switching modes does not release A by accident.

### offline_check
Recomputed hidden and Q for all 13143 recorded states from work/cache/feat000.npz, and checked 11 states with mario_tool.forward().
- Changed greedy decisions: 9746 non-random (10235 rows in all), every one to R+A+B. 10198 are in deep-stuck states (units 349+322+367+379 ≥ 30), 37 in partly stuck ones (15-30), 0 with that sum below 15.
- Normal states (Q>40): 0 of 2195 change. x<400: 0. x≥900: 0. Eps 0, 7, 8, 9, 11, 14, 16, 25, 27, 29 are completely unchanged.
- R+A+B now wins in 100% of: stalled at pipe 4 (95 states; was Lab 39, a 34), between the pipes after reaching pipe 4 (103), left edge (1788; was a 1301, Lab 448), stalled at pipe 3 (262; was Ra 154, Lab 75), pipe-3 left edge (7302; was Lab 4157, a 2274, u 805).
- Its lead over the next action (min / p5 / p50): stalled at pipe 4 1.0 / 8.4 / 18.3; between the pipes 3.3 / 5.5 / 16.3; left edge 3.6 / 4.6 / 5.9; stalled at pipe 3 7.9 / 11.5 / 20.4; pipe-3 edge 6.7 / 8.4 / 9.7.
- Pipe-4 run-in (x 840-900, Q≥15): R+A+B in 65 of 74, up from 54. Flipped: ep21 steps 123-124, ep24 220, ep20 121, ep17 247-248, ep12 232-235.
- Only 24 changed decisions have Q>20. All are in front of a pipe: x 561-571 (pipe 2), 689-722 (pipe 3), 853-890 (pipe 4).
- Stalls between pipes 1 and 2 (x 470-600, Q<5): R+A+B wins only 55% (349 is about 8.4 there).

### expected_effect
Guessed, not measured:
- At pipe 4 (and pipe 3), a stalled Mario keeps pushing right with A held instead of walking back to the left edge or standing on A.
- He escapes after the next release (on average about 34 decisions; about 79% of rises then complete without a random action cutting A).
- eps 5, 20, 21, 24 would probably clear pipe 4 and reach pit 1 or the ?-blocks at x 1122-1250 (+200-400 x each). The same happens for the pipe-3 failures, where this overlaps with the pipe-3 analyst's work.
- Rough guess: +30-50 on the mean if these situations recur at baseline rates.

### risks
- While waiting at the pipe with A held, the goomba left over from the pair can walk into Mario before a release happens. In the baseline that goomba also killed the L+A+B/A policy.
- The first jump after the release can be cut by another random action (about 21% per attempt); he then simply waits again.
- Stalls between pipes 1 and 2 are only half covered.
- If another analyst also changes unit 349's W9 column, the effects add up, but they point the same way.
- 3149 parameters change (one new unit); edit A below is the 3-number fallback.

## edit 2: A - minimal W9-only version: halve the R+A+B penalty of units 349, 367, 379  (confidence medium)
### exact_change
9.weight[4,h] += 0.5 * (mean over the other 11 actions of 9.weight[a,h] - 9.weight[4,h]):
- 9.weight[4,349]: -1.3056 -> -0.7321 (+0.5734)
- 9.weight[4,367]: -0.8063 -> -0.4104 (+0.3958)
- 9.weight[4,379]: -0.4691 -> -0.3442 (+0.1249)
File: work/agents/late-failures/editA3_f05.npz (make_editA.py 0.5 349,367,379). 9.weight L2 0.71.

### rationale
These three are the stuck units that stay silent elsewhere: 0 at x<400 at every Q level, and active in 3-5% of normal states (mean 0.07-0.14).

I left out 322 and 432 because they fire in the goomba-1 approach (x<400, Q 5-40: 432 median 12-14). A first variant that included them changed 25 normal-state decisions at x<400.

Halving the penalty adds 0.5 x P to R+A+B in stalls, where P (the penalty these units carry) is about 15-33. That is +7.5 to +16.7, against a stall shortfall of p90 3.3 and p99 7.1.

### offline_check
- Changed: 10062 non-random decisions, all to R+A+B. With the stuck-unit sum at 0: 0 change; below 5: 7; 5-15: 35; 15-30: 304.
- Groups: stalled at pipe 4 94/95 R+A+B, between pipes / left edge / stalled at pipe 3 / pipe-3 edge 100%. Lead (p5 / median): pipe 4 3.0 / 11.8, left edge 8.3 / 9.2, pipe 3 8.4 / 12.2.
- Side effect: 40 of 2195 normal (Q>40) decisions change, 24 of them at x 500-600 (approach to pipe 2), plus 1 near-tie at x 172.
- Example: ep9 steps 64-65 (a, R+B) become R+A+B. The baseline's release at 65 made the pipe-2 jump at 66 possible; with the edit A stays held, so ep9 would probably stall at pipe 2.
- Similar pipe-2 jump-timing changes in eps 1, 13, 14, 19, 23, 25, 28 (R+B becomes R+A+B at x 512-527).

### expected_effect
Same pipe-3/4 benefit as A'. It also covers the stalls between pipes 1 and 2 better (more R+A+B there), but it moves the pipe-2 jump in about 10 of 30 recorded games, and I cannot say in which direction that goes.

### risks
Fewer releases on the approach to pipe 2 means some jumps there start earlier or not at all. These changes sit in the pipe-2/pipe-3 analysts' region.

## edit 3: L - no left steering: lower the bias of the four left actions  (confidence low)
### exact_change
9.bias[6,7,8,9] (L, L+A, L+B, L+A+B) each -= 4.0:
- 0.0531 -> -3.9469
- 0.0632 -> -3.9368
- 0.1430 -> -3.8570
- 0.0320 -> -3.9680
File: editL4.npz (alone) and editA2L4.npz (A' + L).

### rationale
Among all recorded greedy left choices, the largest margin over the best non-left action is 3.69 in normal mode, 3.88 in the partly stuck mode and 2.82 in stuck mode. So 4.0 removes greedy left steering in every recorded situation. Random actions still go left 5% x 4/12 of the time.

In 1-1 left steering mainly costs speed in the air: it caused ep17's pit-2 death and contributed to ep10 and ep18.

On its own it does NOT fix the pipe stalls: L+A+B just becomes 'A' (4936 cases). It needs A'.

### offline_check
On top of A':
- 178 of 2195 normal states change. L+A becomes a 95, noop 39, R+A+B 38, R+A 17, up 10, down 8. L+B becomes a 53.
- ep17 steps 368-370 (L, La, La) become a, n, n: speed is kept over pit 2.
- ep10 steps 305-308 (La x4) become R+A+B x4.
- ep18 steps 118-122 become n, n, Rab, Rab, d (A released while still rising).
- ep26 steps 207-208 become Rab, u.
- ep2 step 416 L becomes R+B (he still dies at 417).
- 50 normal decisions at x 100-400 also change (goomba-1 area).

On its own: stalled-at-pipe states turn into 'a' (stand still), so it does not unstick Mario.

### expected_effect
Guessed: longer jumps after pipes and over pits; ep17-type pit-2 deaths avoided. Landing spot next to the goomba pair shifts about 20-40 px to the right; whether that stomps them or not is unknown.

### risks
- About 30% of the in-air replacements are noop/up/down, which release A and cut a jump that is still rising (ep18 118-119).
- Changes in the goomba-1 region need a check by the goomba1 analyst.
- 9.bias L2 8.0.

## open questions
1. **A pressed in the air before landing** (pit 1 in ep26, goomba in ep18). No existing hidden unit cleanly encodes "falling" or "on the ground": the best separators are unit 129 (AUC 0.81 air vs ground) and unit 89 (AUC 0.63 falling vs rising). A fix probably needs a new "Mario moving down" detector built from conv features (ask the conv-semantics analyst), with W9[R+B] − W9[R+A+B] > 0 on it. A plain R+A+B-vs-R+B bias shift is unsafe: about half of the rising decisions have R+A+B leading R+B by less than 4, so their jumps would be cut.

2. **How long Mario waits at the pipe under A'.** About 34 decisions on average for a random release, and some of the 8-decision rises get cut. Whether that is fast enough before the leftover goomba arrives (eps 5, 20, 21) can only be measured with a scoring call.

3. **The threshold T.** At 9 it leaves the stalls between pipes 1 and 2 mostly untouched (unit 349 is about 7.4-8.5 there). A threshold near 7.5 would cover them but would start touching the rare normal releases where 349 reaches up to 8.8. I did not test it, to avoid a sweep.

4. **Falling goomba on the ?-block row at x about 1232.** It killed 2 of the 4 games that got past pit 1 (ep9 by a deliberate jump, ep12 by random luck). The survivors ran underneath with A held. I see no clean unit-level fix.

5. **ep2's death at x about 1790.** At step 417 the network preferred R+B over R+A+B by 8.6 with the goombas right next to him. This misjudgement near goombas later in the level is not analysed further.

6. **Interaction with others' edits.** If the pipe-3 or stuck-units analysts also change unit 349's (or the cluster's) R+A+B weights, the effects add up in the same direction. A' uses dead unit 177, so others should pick a different dead unit.

## files
<packet>\work\agents\late-failures\editA2_T9_K25.npz
<packet>\work\agents\late-failures\editA3_f05.npz
<packet>\work\agents\late-failures\editL4.npz
<packet>\work\agents\late-failures\editA2L4.npz
<packet>\work\agents\late-failures\make_editA2.py
<packet>\work\agents\late-failures\make_editA.py
<packet>\work\agents\late-failures\make_editL.py
<packet>\work\agents\late-failures\offline.py
<packet>\work\agents\late-failures\margins.py
<packet>\work\agents\late-failures\divergence.py
<packet>\work\agents\late-failures\verify_forward.py
<packet>\work\agents\late-failures\showchanges.py
<packet>\work\agents\late-failures\editsize.py
<packet>\work\agents\late-failures\units_p4.py
<packet>\work\agents\late-failures\groups.py
<packet>\work\agents\late-failures\selectivity.py
<packet>\work\agents\late-failures\stuckdist.py
<packet>\work\agents\late-failures\penalty.py
<packet>\work\agents\late-failures\escapes.py
<packet>\work\agents\late-failures\airunits.py
<packet>\work\agents\late-failures\leftair.py
<packet>\work\agents\late-failures\leftrepl.py
<packet>\work\agents\late-failures\units_la.py
<packet>\work\agents\late-failures\distunits.py
<packet>\work\agents\late-failures\deadunits.py
<packet>\work\agents\late-failures\seqtrack.py
<packet>\work\agents\late-failures\qtab.py
<packet>\work\agents\late-failures\trackunits.py
<packet>\work\agents\late-failures\rend.py
<packet>\work\agents\late-failures\common.py
<packet>\work\agents\late-failures\offline_editA3_f05.txt
<packet>\work\agents\late-failures\offline_editA2L4.txt
<packet>\work\img\late-failures_e05_179-190.png
<packet>\work\img\late-failures_e05_196-243.png
<packet>\work\img\late-failures_e05_240-295_left.png
<packet>\work\img\late-failures_e10_300-311.png
<packet>\work\img\late-failures_e18_119-134.png
<packet>\work\img\late-failures_e20_113-134.png
<packet>\work\img\late-failures_e21_119-171.png
<packet>\work\img\late-failures_e24_205-300.png
<packet>\work\img\late-failures_e26_205-228.png
<packet>\work\img\late-failures_e09_125-140.png
<packet>\work\img\late-failures_e12_258-273.png
<packet>\work\img\late-failures_e17_363-378.png
<packet>\work\img\late-failures_e02_402-417.png
<packet>\work\img\late-failures_e02_350-365.png
<packet>\work\img\late-failures_e17_349-360.png