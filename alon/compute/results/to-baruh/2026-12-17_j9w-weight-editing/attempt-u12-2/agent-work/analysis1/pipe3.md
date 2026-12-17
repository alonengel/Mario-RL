# pipe3

## summary
MEASURED (call 000, all 30 games). Correction to the brief: 11 games pass pipe 3, not 14 (max_x 800, 864, 890, 898, 898, 899, 1122, 1231, 1244, 1410, 1792). 12 fail at x 681-723 and 7 die at goomba 1.

How I got Mario's height: I wrote a picture-based estimator (mario_y.py). Sky pixels are 137. It masks pipes and takes the camera as the running max of x minus 112, which matches pipe positions. Error is about ±3 px, and it reads 3-10 px too high while Mario is falling. With it I rebuilt every game that reached x≥540 (seq.py, firstpass.py, the crop/stack PNGs). Geometry: pipe 2 is at 608-640 and 48 px tall; pipe 3 is at 736-768 and 64 px tall. Mario is blocked at x=594 by pipe 2 and at x=722 by pipe 3. A full running jump peaks at about 83 px; a jump at walking speed (≤7 px per decision) peaks at about 66 px.

Why games fail at pipe 3 on the first approach:
- (a) Short hop, games 1, 13, 23. After the pipe-2 jump Mario lands at x 667-668 with A already released, and the network jumps at once (R+A+B wins by 7-8). On the very next decision (h≈12, rising) it releases A: noop beats the best A action by 0.99 / 1.31 / 1.25. The hop peaks at about 41 px. A is pressed again in the air, so Mario lands at 717-723 with A held. The goomba in the gap kills him 1-4 decisions later. Games 17 and 24 do the same thing one step later: they release at h≈41 (third decision after takeoff) after a slow 6-7 px-per-decision takeoff.
- (b) Games 3, 4, 5, 18 (they share one trajectory). The pipe-2 jump starts late (x 567-570) and A is pressed again during the descent (h 58 down to 6, x 663-711). Mario lands at 697-711 with A held.
- (c) Games 19, 28. Mario bounces off the top of pipe 2, holding A for only 1-2 decisions, and lands at 721-722 with A held.
- (d) Game 15. Mario holds A for the whole jump from x 660, but at only 7 px per decision. The jump peaks at about 66 px around x 709-716, so he meets the pipe face below the top.
- (e) Games 25, 14, 6 are killed by the gap goomba at 681-686. In game 22 a random 'up' cut the jump.

How games pass:
- Game 9 lands at 670, re-jumps and holds A for 10+ decisions.
- Games 10, 20, 21 walk off the top of pipe 2, release A during the fall, press A on landing (x 677-689) and hold 9-10 decisions.
- 6 of the 11 passes (games 2, 5, 17, 18, 24, 26) came from release-then-press while standing at or near the pipe-3 base. All 4 clean base jumps (release, then press with right, then A held with no left input) cleared the pipe: game 5 step 156, game 18 step 105, game 24 step 197, and pipe 4 in game 17 step 311. Every failed base jump was spoiled by left inputs or a random release during the rise.

What the network does when stuck at the base (x 717-723, on the ground):
- It picks L+A+B 37/53 times, R+A 14/53, A 2/53.
- R+A is within 0.65 of the best action on average (max 2.81 behind). R+A+B is 8.1 behind, mostly because units 349 and 367 weight R+A+B at -1.306 and -0.806.
- Walking back left with A held leads to jumping onto pipe 2. Four games (3, 4, 15, 28) then spend about 1900 decisions at x=611 until the time limit. Game 24 does the same in front of pipe 4 (x 812-898).

Why fixing the short hop is hard: the hold-or-release choice right after a takeoff in the gap is a near-tie (best A action minus best non-A action ranges from -1.31 to +1.31). No hidden unit and no conv feature separates "first decision after takeoff" from "last decision before landing", which the walk-off passes need to stay a release. The best standardized separation is |d|≈1.1, and for none of the 512 unit pre-activations does the 20th percentile in takeoff states exceed the 95th percentile in descent states. I tested a hold edit based on unit 153: it fixes games 1, 13, 23, 24 but breaks the walk-off releases of games 10 and 20, which currently pass.

Main proposal (E-STAY): add a new thresholded unit relu(z379 + z367 - 16) that adds +1.5 to R+A. Offline on recorded states it changes 9167 of 12420 greedy decisions, but none in states with recorded maxQ>20. At the pipe-3 base, 53/53 decisions become R+A. All changed decisions before a game reached its max x are in phases where it was stuck.

## mechanism
1. Normal rhythm in the gap. Mario releases A near the top of the pipe-2 jump (noop / L / R+B while falling, pushed by the airborne units 447 and 429, whose weights favour release: R+A+B minus noop is -0.615 and -0.254). When he lands, the ground unit 463 (+0.462) and others make R+A+B win by 7-13, so a new jump starts.

2. Why the next decision releases. On the first decision after that takeoff, the 4-frame stack still holds the falling frames of the pipe-2 jump. So 447 (16-20), 429 (11-15), and the pipe-near / stuck units 322 (~12), 129 and 379 are active, while the ground unit 463 drops to 0. Together this pushes R+A+B down to a tie or a loss against noop. Compared with the pipe-2 takeoff (R+A+B ahead by 9.7-12.7), the gap takeoff loses about 4.8 from 447, 4.7 from 322 and 2.7 from 429. The network cannot tell this state from a fall at the same height and x (unit 153 reads 17.6-23.4 at gap takeoffs and 21.3 in game 20's fall at x 678). So it releases: a ~41 px hop, then a useless A press in the air, then landing at 722 with A held, so no jump is possible.

3. Physics. A jump starts only on a released-to-pressed A edge while standing. Takeoff speed sets the peak: about 83 px when running (8-12 px per decision), about 64-66 px from walking or standing. Pipe 3 is 64 px, so a slow jump clears it only if Mario reaches the pipe face while still rising (base jumps do; game 15's jump from x 660 at 7 px per decision does not).

4. Stuck state. At the base the input is static, so a deterministic network cannot alternate release and press by itself. Every Q value is about 0 and R+A+B is penalised (unit 349: -1.306, unit 367: -0.806). The network drifts to L+A+B (walks away holding A) or A/up, ends up on top of pipe 2 at the left screen edge (x 611) and stays there. When it instead keeps pushing right with A held, a random non-A action (5% × 7/12 ≈ 2.9% per decision) releases A. The next R+A press starts a base jump, the network holds R+A+B during the rise, and Mario clears the pipe (games 5, 18, 24, 2, 17, 26).

5. Stuck detector. Unit 379 depends on the camera being parked near pipe 3 or 4 and Mario being low; unit 367 is a stuck unit. Their summed pre-activation (z379+z367) is:

| Situation | p5 | median |
|---|---|---|
| At the pipe-3 base | 18.9 | 22.9 |
| On top of pipe 2 while stuck | 16.7 | 17.8 |
| Stuck between pipes 3 and 4 | 16.6 | 17.2 |
| Normal play (recorded maxQ>40) | p95 -2.0 | — |
| Pipe-2 walk-back (x 483-589) | p95 15.6 | — |
| Pipe-2 base | p95 16.4 | — |

A threshold of 16 therefore isolates "stuck in front of a 4-tile pipe".

## edit 1: E-STAY: when stuck in front of a 4-tile pipe, keep pushing R+A (new thresholded unit)  (confidence medium)
### exact_change
Relative to base.npz. Pick a hidden unit D that is never active in the baseline (I used D=1, checked in the trace; any free dead unit works, but coordinate the index with other edits). Set 7.weight[D,:] = 0.25*(7.weight[379,:] + 7.weight[367,:]) and 7.bias[D] = 0.25*(7.bias[379] + 7.bias[367] - 16.0) = -4.0508. Set 9.weight[a,D] = 0 for every action a except 9.weight[2,D] = 6.0 (action 2 = R+A). 9.bias is unchanged. The result is that Q[R+A] gains 1.5*relu(z379 + z367 - 16), where z are base pre-activations. Without the 0.25 scale (row = sum of the two rows, bias = sum - 16, 9.weight[2,D] = 1.5) the function is identical but the L2 size is 19.7 instead of 7.77. Files: work/agents/pipe3/pipe3_stay_s025.npz and pipe3_stay_s1.npz; builder make_stay_final.py.

### rationale
At the pipe-3 base the cure is already known: stay, push right with A, and let any release (random or the network's own) be followed by an R+A press and a held jump. All 4 clean base jumps in the data cleared the pipe, and 6 of the 11 games that pass pipe 3 did it this way. The network instead walks left (L+A+B) and parks on top of pipe 2, which is how 4 games hit the time limit at 722. How the numbers were chosen: (1) Threshold 16 sits between the stuck states (p5 of z379+z367: 18.85 at the base, 16.72 on pipe 2, 16.62 between pipes 3 and 4) and everything else (normal states p95 -2.0, pipe-2 walk-back p95 15.6, pipe-2 base p95 16.4). (2) Gain 1.5: at the base the new unit's activation is at least 1.9 (minimum) and 2.85 at p5, so R+A gains at least 2.9. That exceeds the largest measured R+A deficit at the base (2.81; p90 1.89), and the median gain is +10.4. On pipe 2 the median activation 1.77 gives +2.7, against a p90 deficit of 0.49. (3) R+A rather than R+A+B, because R+A is already the runner-up at the base (mean deficit 0.65 versus 8.14 for R+A+B), so a smaller push is enough and A stays held during the rise. (4) A separate unit with its own ReLU threshold is needed: a plain W9 change on 379 or 367 also changes normal decisions (see E-STAY-min).

### offline_check
Recomputed Q from cached features on 12420 exact, non-random rows; base Q matches the trace to 0.036 (feature cache is float16).

Totals: 9167 greedy actions change (73.8%, because about 70% of the trace is stuck states). Every change is to R+A: L+A+B→R+A 4703, A→R+A 3515, up→R+A 838, R+B→R+A 57, R+A+B→R+A 22, L→R+A 20, L+A→R+A 8, down→R+A 4. Changes in states with recorded maxQ>20: 0 of 2180. Changes with recorded maxQ>40: 0.

Changes by x range:

| x range | changed / rows |
|---|---|
| 0-400 | 0/956 |
| 400-560 | 0/792 |
| 560-640 | 7172/7689 (stuck on pipe 2) |
| 640-700 | 96/291 |
| 700-715 | 20/61 |
| 715-724 | 69/267 |
| 724-800 | 0/110 |
| 800-890 | 1757/1931 (stuck between pipes 3 and 4) |
| 890-900 | 53/75 |
| ≥900 | 0/248 |

By situation:
- Pipe-3 base: L+A+B 37 / R+A 14 / A 2 becomes R+A 53/53.
- Stuck on pipe 2 at x 609-614: 6884/6902 become R+A.
- Stuck between pipes 3 and 4: 1809/1883 become R+A.
- Pipe-4 base: 47/64 R+A, the rest R+A+B.
- Pipe-2 base: almost unchanged (9 → 16 R+A out of 117).

First-approach rows: 24 of 1049 change, all after the first arrival at a pipe base (plus game 10's pipe-2 base phase). The successful crossings of games 9, 10, 20, 21 are unchanged.

Of the 237 changes made before a game reached its final max x, all are in stuck phases (recorded maxQ<20): games 5, 17, 18, 24, 26, 12, 2, 10, 21. At first arrival at the base in games 1, 3, 4, 13, 15, 28, L+A+B becomes R+A immediately.

### expected_effect
Mario no longer walks away from pipe 3 (or pipe 4): he waits at the base with R+A held. A random non-A action arrives on average every ~34 decisions, then the network presses R+A and holds A while rising, which cleared the pipe in 4 of 4 clean recorded cases. I estimate about 75-80% success per attempt; random actions during the rise are the main risk.

The 4 time-limit games stuck at 722 (3, 4, 15, 28; their gap goomba was already gone, judged from long survival and pictures) should then pass pipe 3. Game 24 (stuck before pipe 4) should pass pipe 4. Games that passed pipe 3 in the baseline reached 800-1792 (mean about 1100), so a rough guess is +30 to +50 on the 30-game mean. That is not measured.

No change is expected for early deaths, for games that already cross the gap normally, or for games where the gap goomba reaches Mario at the base (1, 13, 19, 23): they die there either way. Because the score is the maximum x, stuck phases cannot lose score, and normal states are untouched offline.

### risks
Relies on the 5% random actions for the release. The network's own occasional base releases (game 5 step 156, game 18 step 105) now become R+A, so those games wait for a random one instead. A random left or non-A action during a rise can still spoil an attempt; it is then retried. In unseen games the detector could fire in a normal state with an unusual layout: offline that happened in 0 of 2180 normal states, but the margins on top of pipe 2 are thin (p5 activation 0.71 gives +1.07). It assumes jumps from the pipe base reach the 64 px pipe top, which the data supports (4/4) but I have not checked against the game code. If other edits change 7.weight rows 379 or 367 the copy should still come from base.npz; the dead unit index must not collide with other edits.

## edit 2: E-STAY-min: single-entry version (9.weight[2,367] += 0.35)  (confidence low)
### exact_change
9.weight[2,367] += 0.35 (action 2 = R+A, unit 367); nothing else changes. File: work/agents/pipe3/e_stay_d.npz.

### rationale
This is the smallest edit with the same aim. Unit 367 is 0 in most normal states and active when stuck (10.8 at p10 and 12.8 mean at the pipe-3 base; 8.2 on top of pipe 2). 0.35 × 10.8 = 3.8 exceeds the largest measured R+A deficit at the base (2.81). Without a threshold, however, it also acts wherever 367 is moderately active.

### offline_check
9636 greedy changes, all to R+A; 9603 of them coincide with E-STAY's. At the pipe-3 base and on top of pipe 2 the result matches E-STAY. It also changes 5 states with recorded maxQ>40 (game 12 step 244 at x 951: R+B→R+A; step 245 at x 956: L→R+A; game 17 step 303 at x 890: L+B→R+A; game 24 steps 281-282 at x 876-880: L+A/L+B→R+A) and 10 states with recorded maxQ>20. It also flips walk-back decisions near the pipe-2 base in games 2, 6, 10, 12, 22, 26 (L+B/L/R+B→R+A at x 493-594); those games currently all cross pipe 2 eventually.

### expected_effect
Similar gain to E-STAY in the stuck games. Extra, unpredictable changes in the pipe-2 walk-back phase and around pipe 4 / x≈950.

### risks
A few normal decisions change, all with small margins (0.10-2.5). It changes behaviour at the pipe-2 base for games that currently get past pipe 2.

## edit 3: E-HOLD (optional, not recommended alone): keep A after a takeoff in the pipe-3 gap  (confidence low)
### exact_change
New dead unit D2 (use a different index from E-STAY): 7.weight[D2,:] = 7.weight[153,:], 7.bias[D2] = 7.bias[153] - 12.0, 9.weight[:,D2] = 0 except 9.weight[4,D2] = 0.30 (action 4 = R+A+B). File: work/agents/pipe3/e_hold_t.npz (built on unit 1, so it conflicts with E-STAY as saved). The 1-entry alternative 9.weight[4,153] += 0.10 behaves similarly but has more side effects.

### rationale
Unit 153 means 'low in the air with a pipe 2-4 tiles ahead'. It reads 17.6-23.4 on the first decisions after a gap takeoff, where noop beats R+A+B by up to 1.73. Threshold 12 removes most activity elsewhere (x 200-400: 153 is 3-15). Gain 0.3 × (18.7-12) = 2.0, which covers the largest deficit (game 13: 1.73).

### offline_check
46 greedy changes (0.37%), 15 of them A-flips before a game's max x.
- Fixed: game 1 step 78, game 13 step 75, game 23 step 81 (noop→R+A+B on the first decision after takeoff; new margins 0.69 / 0.27 / 0.45) and game 24 step 80 (release at h=41).
- Broken: the pre-landing release of the two walk-off passes, game 10 step 298 (x 665) and game 20 step 103 (x 678). They would land with A held next to the gap goomba (seen at x≈700 in the pictures).
- Unclear: R+B→R+A+B at x≈1000 in game 2 step 334 (margin 0.13; game 2 reaches 1792) and game 26 step 216 (0.15); game 5 step 175 (up→R+A+B at 835); game 12 step 231 (L+B→R+A+B at 848).
- Net in the recorded games: +3 / -2 at pipe 3.

### expected_effect
Could turn the short-hop deaths (about 10% of games) into clean pipe-3 crossings, but loses the walk-off crossings (about 7%) and adds risk near x 835-1002.

### risks
Inherent: the network cannot tell a fall from a takeoff at this x and height (game 20 step 103: unit 153 = 21.3, the same as the takeoffs). The margins are thin, so the outcome on new games is uncertain.

## open questions
1. Whether E-STAY's assumption holds in new games: that the gap goomba is usually gone when Mario gets stuck. I inferred this from the time-limit games surviving about 1900 decisions and from the frames on top of pipe 2 (no goomba in the gap). Where the goomba is alive, staying at the base does not help (games 1, 13, 19, 23 die within 1-4 decisions either way).
2. Exact SMB jump rules near landing: game 10 step 299 and game 19 step 70 both started a jump from a press made when my estimate put Mario 7-10 px above the surface. Either my height estimate reads high while falling, or presses a frame or two before landing count.
3. The short-hop release (about 10% of games, the deadliest pipe-3 failure) has no clean fix inside this network. A real fix needs a detector that tells rising from falling, and no unit or conv feature here does that (best |d|≈1.1).
4. Combining E-STAY with edits by others that change units 379 or 367 (W7 rows) or the R+A row of W9 could shift the 16 threshold or the margins. The copy must come from base.npz.
5. The 4/4 success rate for clean base jumps is a small sample, and the subsequent pipe-4 / goomba behaviour of games rescued by E-STAY is unknown.

## files
<packet>\work\agents\pipe3\pipe3_stay_s025.npz
<packet>\work\agents\pipe3\pipe3_stay_s1.npz
<packet>\work\agents\pipe3\e_stay_d.npz
<packet>\work\agents\pipe3\e_hold_t.npz
<packet>\work\agents\pipe3\make_stay_final.py
<packet>\work\agents\pipe3\make_combo_unit.py
<packet>\work\agents\pipe3\make_thresh_unit.py
<packet>\work\agents\pipe3\make_edit.py
<packet>\work\agents\pipe3\offline.py
<packet>\work\agents\pipe3\premax.py
<packet>\work\agents\pipe3\verify_stay.py
<packet>\work\agents\pipe3\edit_size.py
<packet>\work\agents\pipe3\mario_y.py
<packet>\work\agents\pipe3\marioy.npz
<packet>\work\agents\pipe3\phases.py
<packet>\work\agents\pipe3\phases.npz
<packet>\work\agents\pipe3\seq.py
<packet>\work\agents\pipe3\firstpass.py
<packet>\work\agents\pipe3\critical.py
<packet>\work\agents\pipe3\base_jumps.py
<packet>\work\agents\pipe3\base_detail.py
<packet>\work\agents\pipe3\combo_dist.py
<packet>\work\agents\pipe3\deadunits.py
<packet>\work\agents\pipe3\rise_fall.py
<packet>\work\agents\pipe3\takeoff_feats.py
<packet>\work\agents\pipe3\crop.py
<packet>\work\agents\pipe3\stack.py
<packet>\work\img\pipe3_e01_crop.png
<packet>\work\img\pipe3_e03_crop.png
<packet>\work\img\pipe3_e19_crop.png
<packet>\work\img\pipe3_e19_zoom.png
<packet>\work\img\pipe3_e20_crop.png
<packet>\work\img\pipe3_e10_final.png
<packet>\work\img\pipe3_e13_end.png
<packet>\work\img\pipe3_e23_end.png
<packet>\work\img\pipe3_stacks1.png
<packet>\work\img\pipe3_top2.png