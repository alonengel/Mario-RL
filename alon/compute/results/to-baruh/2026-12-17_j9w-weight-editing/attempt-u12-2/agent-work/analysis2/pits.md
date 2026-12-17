# pits

## summary
DATA: there are 32 different recorded pit approaches once duplicate trajectories are removed (calls 1/2 games 3, 9, 10, 18, 22 are identical, and c1e2/c2e2 are identical at pit 2).
- Pit 1: 19 approaches, 15 crossed, 4 died (c0e26, c1e3=c2e3, c1e18=c2e18, c2e8).
- Pit 2: 13 approaches, 6 crossed, 7 died (c0e17, c1e10=c2e10, c1e20, c1e22=c2e22, c2e7, c2e11, c2e26).
- I wrote a Mario tracker (background subtraction with camera compensation, checked by eye on 6 rendered sequences) to get the feet row: on the ground = row 71-73. The full per-decision tables come from table.py, jzone.py and gaps.py.

MEASURED JUMP PHYSICS
- With A held 7 decisions, a running jump rises 29 rows (~83 px) in 7-8 decisions. Airtime is 13 decisions, about 150 px at 12 px/decision.
- Holding A 1 decision gives about 6 decisions of airtime (~70 px). Holding 2 gives about 8 decisions (~90 px).
- The last decision on the ground is at about x <= edge-3: c1e18 was already falling at x 1104.
- To land, Mario needs x >= ~1124 at pit 1 and x >= ~1412 at pit 2.

HOW PIT 1 IS CROSSED
- 11 of the 15 crossings used the network's 'standard long jump': takeoff on the ground with A released at x 1008-1038 (66-96 px before the edge), A held 5-7 decisions (R+A), apex over the edge, landing at x 1136-1170. Two of them landed exactly on the far edge after a random release.
- 3 crossings were jumps at the edge (-7 to -13 px) with A released.

HOW PIT 2 IS CROSSED: takeoff 28-40 px before the edge with only 2-3 decisions of A, then L/La/n at the edge. One crossing (c2e20) took off at -69 and held A for 7 decisions.

CAUSES OF THE 11 DEATHS
1. A held at touchdown because A was pressed in the air during the descent of a hop (4 deaths):
   - c0e26 and c1e3: pressed at -97/-89, then R+A+B on all 7 ground decisions (it led R+B by 2.6-12), and ran off the edge.
   - c1e20: landed at -10 with A held.
   - c2e7: landed at -8 with A held, after an A-only hold with no right input.
2. On the ground with A released at the edge, but no jump (4 deaths):
   - c2e8: L at -9 and -1 (R+A+B was 0.6 and 2.5 behind), after a random release.
   - c1e18: Lb and L slowed Mario from 11 to 5 px/decision; L at -6 (R+A+B 1.5 behind); the R+A+B at 0 came too late.
   - c1e10: n at -2 (R+A+B 4.2 behind).
   - c1e22: n at -31 and -19, Rb at -1 (R+A+B 0.5-1.1 behind). In this game two random actions also replaced A presses the network wanted (+6.5 and +9.7).
3. Short hold and left steering in the air: c0e17 jumped at -53 with A alone, then L at -17 and La, La; speed fell from 12 to 7 and Mario came down at x 1401-1408.
4. Random actions cut the jump (c1e10, c2e26) or replaced the press (c1e22).
5. A pressed just before touchdown, so it was wasted (c2e11 at -5).

PIT SIGNALS IN THE NETWORK
- Unit 37 (alive) is the network's own 'pit close' unit. Its pre-activation is 13-23 within about 40 px of the pit-2 edge (in the air and on the ground). At pit 1 it is 13-18 in the air but only 1-14 on the ground. It is also 9-16 at the level start.
- Its W9 column pushes R+A+B down (-0.50, against +0.14..+0.26 for the other actions). At the critical edge decisions it is the largest term against R+A+B (-7.9 to -15.3), followed by unit 447 (-3.9 to -15.6).
- No existing unit separates 'on the ground 0-15 px before an edge' from everything else (checked all 512).
- Conv features:
  - Gap-edge channels (ch2, ch24, ch48 at row 6) respond to the pit gap with column-tuned peaks (synthetic probe and real data). They mainly see the far edge, so their peaks for pit 1 and pit 2 sit about 5 columns apart. They also fire at pipes and bricks (p99 2-3.4 at x 250-950).
  - Intact-ground features f781, f2692, f2693 (ch15/ch54, row 6) are exactly 0 in all 21 'on the ground at the edge' states and about 1 each on intact ground.
  - Ground vs air near the pits: f1213 gives AUC 0.84 and f430 gives 0.89 (air); this is only moderate separation.
- Mario's screen column near the edges varies from 37.6 to 43.2 (p5-p95). A detector based on the pit's screen position is therefore uncertain by about ±9 px. Example: c1e18 s175 (should jump) and c0e17 s344 (must not press) have the pit edge in the same picture column.

KEY Q PATTERN (current network): on the ground near an edge, R+A+B is 0-4.2 below the best action and R+A is 4-24 below. While rising it is the reverse: R+A is 0-2.2 below and R+A+B 6-21 below.

EDIT PIT-AB: new unit 401 = relu(z37 - 4*(f781+f2692+f2693) - 13), with weights +1.0 on R+A and +2.0 on R+A+B.
- Offline, 46 recorded greedy decisions change (5/19/22 in calls 0/1/2), all at x 1088-1402. There are 0 changes in stuck or mid-Q states and none at x<1088 or x 1102-1355.
- The unit fires in 87 of 20496 recorded states: 30% of states at x 1060-1104, 40-51% at x 1340-1424, and once elsewhere (x 451, activation 0.40, no flip).
- mario_tool.forward() gives the same results on 23 key states.

## mechanism
1. The network has learned that a pit is close (unit 37), but it uses that signal against jumping. Unit 37's W9 column makes R+A+B 0.67 worse than the average of the other actions and slightly favours L, L+A, noop and up. Unit 447 adds a further penalty on R+A+B. So on the last ground decision before an edge, the jump-start action R+A+B loses by 0.5-4.2 to L, noop or R+B whenever A happens to be released (c2e8, c1e18, c1e10, c1e22). Mario walks off the edge.

2. The network cannot see whether A is held, and it presses A at the top of hops or while descending; the margins there are small (+0.2..+0.9). It then lands near a pit with A still held. On the ground it keeps choosing R+A+B, which cannot start a jump (c0e26, c1e3 at pit 1; c1e20, c2e7 at pit 2). A deterministic network cannot alternate release and press in the same spot. A release/press pair keyed on distance would be needed, but the release part would cut the many rising jumps that pass through the same distances. I found no visual gate that separates those two cases.

3. At pit 2 the network takes off 28-55 px before the edge but holds A for only 2-3 decisions. While rising near the edge it then releases A with L, L+A or noop; there R+A is only 0.7-4.5 behind. Left steering costs 3-5 px/decision. The resulting short, slowed jumps are marginal for the 48-px pit: c0e17 came down at x 1401-1408, and the crossings landed with only 10-40 px to spare.

4. At pit 1, the network's own long jump (takeoff about 90 px before the edge, A held 5-7 decisions) crosses reliably (11/11) when Mario is on the ground with A released at x ~1000-1030. The deaths come from a hop just before that point followed by a press in the air.

5. Random actions (5%) cut jumps or replace presses at the decisive decision (c1e10, c1e22, c2e26).

Why the edit works: the network already sorts decisions into on-the-ground and in-the-air. On the ground near an edge, R+A+B is close to the top and R+A far below; while rising, R+A is close to the top and R+A+B far below. A unit that pushes both actions therefore acts as 'jump (R+A+B) if standing' and 'keep holding A and steer right (R+A) if rising', without a separate height detector. The weak point is the last decision before touchdown. There both actions are close to the top, so a descending Mario who had released A presses it in the air and then cannot jump on landing.

## edit 1: PIT-AB: pit-zone unit 401 (copy of pit unit 37, minus intact-ground features, threshold 13) pushing R+A and R+A+B  (confidence medium)
### exact_change
Edit on top of log/steps/02/network.npz. Dead unit 401 is used; it is never active in calls 0-2 (max pre-activation -2.06), and units 177 and 122 are not touched.
- 7.weight[401,:] = 7.weight[37,:] (copy of 3136 values), then 7.weight[401,781] -= 4.0, 7.weight[401,2692] -= 4.0, 7.weight[401,2693] -= 4.0. These are features ch15 r6 c4, ch54 r6 c4 and ch54 r6 c5.
- 7.bias[401] = 7.bias[37] - 13.0 = 0.00433 - 13 = -12.99567.
- 9.weight[:,401] = 0 for all 12 actions, then 9.weight[2,401] = +1.0 (R+A) and 9.weight[4,401] = +2.0 (R+A+B). The old random column (|w| <= 0.036) is removed.
- 9.bias is unchanged.
- Result: Q[R+A] += 1.0*h and Q[R+A+B] += 2.0*h, where h = relu(z37 - 4*(f781+f2692+f2693) - 13).
- Size versus step 2: 7.weight 3136 values (L2 9.72), 7.bias 1 value (12.99), 9.weight 12 values (L2 2.26).
- An equivalent smaller-W7 version: multiply the row and bias by 0.25 and use W9 values 4.0 and 8.0.
- Builder: work/agents2/pits/build.py v2 1.0 2.0.

### rationale
Unit 37 is the network's own pit-proximity unit: its pre-activation is 13-23 within about 40 px of the pit-2 edge and 13-18 in the air near pit 1. It is the largest term against R+A+B at the edge decisions. Copying its row gives a 'near a pit' gate without fitting.

Why subtract 4 x (f781+f2692+f2693):
- These intact-ground features are exactly 0 in all 21 recorded states where Mario stands at a pit edge, and have median 0.14 in the pit-2 zone.
- At the level start, where z37 reaches 16.3, they sum to 0.91.
- The factor 4 lowers intact-ground scenes by about 3.6-11.

Why threshold 13:
- Outside the pit zones the gate never exceeds 12.69 (level start), except one state at x 451 (13.40).
- At the two pit-1 ground decisions that need a jump the gate is 13.90 and 13.93; at pit-2 ground decisions it is 15.6-18.6; in the air over pit 2 it is 18-23.

Why R+A+B weight 2.0:
- Flipping a ground decision needs (R+A+B deficit)/activation of 0.63 (c2e8 s139: 0.59/0.93), 0.39 and 0.20 (c1e22 s202 and s204), and 1.66 (c1e18 s175: 1.49/0.90). 2.0 covers all four.
- Upper limit: it stays below 4.7, where c2e11's ground release at pit 1 (+16 px, activation 0.7, deficit 3.3) would flip.

Why R+A weight 1.0:
- The rising releases and left steers near pit 2 need 0.07-0.54 per unit of activation (largest: c0e17 s368, 1.47/2.72), so 1.0 gives at least 1.85x headroom.
- Ground decisions in the zone have R+A deficits of 5.7-8.7 at activations of 5.6 or less. A ground R+A flip would need more than 1.23 per unit, so 1.0 stays below it.
- In rising states R+A+B is 6-21 behind, so rising decisions resolve to R+A (keep A, steer right). On the ground R+A is 4-24 behind, so ground decisions resolve to R+A+B (a jump if A is released).

### offline_check
Method: hidden and Q recomputed from the feature caches for all 20496 recorded states, compared with the current network (log/steps/02). Confirmed with mario_tool.forward() on 23 key states.

Totals:
- 46 greedy decisions change: call 0: 5, call 1: 19, call 2: 22.
- All are at x 1088-1101 (pit 1) or x 1356-1402 (pit 2).
- 0 changes in stuck or mid-Q states, at x<1088, or at x 1102-1355 (the falling-goomba zone).
- Unit 401 is active in 87 states: x 1060-1104 30%, x 1340-1376 51%, x 1376-1424 39%, plus one state at x 451 (0.40, no flip).
- Robustness: outside the pit zones the gate would have to rise 1.21 (x 451) or 2.2-2.5 (level start) before any decision changes; p1 of that margin is 3.1.

Changed decisions by situation:
(a) On the ground at the edge with A released, now R+A+B (a jump):
   - c2e8 s139 (x 1095, -9 px, was L, new margin 1.27).
   - c1e18=c2e18 s175 (x 1098, -6 px, was L, margin 0.31).
   - c1e22=c2e22 s202 (x 1357, -19 px, was n, margin 4.78) and s204 (x 1375, was Rb).
(b) In the air near or over pit 2, now R+A instead of L, L+A, n or A (A held longer, steering right):
   - c0e17 s368-370 (L, La, La).
   - c0e2 s374-375, c1e2=c2e2 s193-195, c1e26 s216-219, c1e28 s193-194 (s192: A to R+A+B), c2e20 s194-196.
   - All of these games except c0e17 crossed pit 2 in the recordings.
(c) At the apex over pit 1, now R+A: c1e22/c2e22 s179 (was n), c2e20 s170 (n), c2e26 s217 (L, margin 0.06).
(d) Descending before touchdown near pit 2, now R+A+B (A pressed in the air):
   - c1e10=c2e10 s199 (was n, the release before touchdown at -2; c1e10 then also gets R+A+B at s200 but A is already held, so no jump).
   - c2e26 s241 (was n).
   - Both games died in the recordings anyway.
(e) At the edge or falling into the pit, no effect on the outcome: c2e7 s283, s285-286; c1e10 s201; c1e20 s163; c1e22 s205; c2e26 s243.

State-by-state judgement of the recorded games (reasoned, not simulated):
- Likely rescued: c2e8 (call 002 game 8) and c0e17 at pit 2.
- Uncertain: c1e18=c2e18 (jump at 6 px/decision with margin 0.31). c1e22=c2e22: a random noop is recorded at the next step; if it repeats, the hop from 1357 at about 9 px/decision comes down near 1411, about 1 px short.
- Not rescued: c0e26, c1e3=c2e3, c1e20, c2e7, c1e10=c2e10, c2e11, c2e26.
- No recorded crossing is turned into a decision that would fail: the c0e17 pit-1 descent at +20 px is not touched (activation 0, because z37 is only 6.9 there).

### expected_effect
Guesses, not measured.
- Near pit 2, Mario would keep A held and steer right for 1-3 more decisions in almost every approach (6 of the 13 recorded approaches change in the air). That gives longer, faster jumps, which removes the c0e17-type death and widens the 10-40 px landing margin of the current crossings.
- On the last ground decisions before either edge with A released, Mario would jump instead of walking off (3 recorded cases). The pit-1 cases rely on a gate excess of only about 0.9, so at pit 1 this will help only sometimes.
- In call-002 terms: game 8 is likely saved, and games 18 and 22 possibly. Each saved game gains roughly 100-300 x (up to the falling goomba at 1232, pit 2, or the goomba pair at ~1500-1520).
- My guess is +3 to +15 on the 30-game mean. Nothing changes before x 1060.
- Games lost to A held at touchdown (4 of 11 recorded pit deaths) and to random cuts are not addressed.

### risks
1. If a hop comes down within about 20 px before the pit-2 edge after releasing A, the edit makes Mario press A in the air (c1e10 s199). He then lands with A held and cannot jump. All 4 recorded pit-2 landings of this kind died without the edit too, but the release-then-press rescue becomes impossible there.
2. The pit-1 effect is fragile: the gate excess is about 0.9 and the c1e18 margin is 0.31. In unseen games it will fire only part of the time.
3. Mario lands beyond pit 2 with A held more often (at x ~1430-1460). The next jump, for the goomba pair at ~1500-1520, then needs a release first. In the recordings the network often pressed A in the air there anyway.
4. The gate depends on unit 37's learned row. Its values at camera offsets or Mario heights not seen in the 32 approaches are extrapolated. Pit 3 (x 2448-2480, between the stairs) is unrecorded.
5. Outside the pits the nearest recorded state is 1.2 gate units from a flip (x 451, near pipe 1) and the level start 2.2-2.5. A level-start flip would be an early jump.
6. If another edit changes unit 37's row or W9 rows 2/4 near the pits, these margins change. Copy unit 37's row from the step-2 network, which still has the original row.
7. 3149 parameters change, almost all of them a row copy.

## edit 2: PIT-AB-half (conservative variant): same unit 401, half the action weights  (confidence medium)
### exact_change
Same as PIT-AB: 7.weight[401,:] = 7.weight[37,:], with entries 781, 2692 and 2693 each lowered by 4.0; 7.bias[401] = 7.bias[37] - 13.0. The difference is the W9 column: 9.weight[:,401] = 0, then 9.weight[2,401] = +0.5 (R+A) and 9.weight[4,401] = +1.0 (R+A+B). The file is built on log/steps/02/network.npz (build.py v1 0.5 1.0).

### rationale
Use this if the lead wants fewer side effects. It keeps the ground jumps that need at most 0.63 per unit of activation: c2e8 s139 (0.63), c1e22 s202 (0.39) and s204 (0.20). It drops c1e18 s175, which needs 1.66. It keeps c2e26's descending release (it would need more than 1.6). It flips only those in-air releases near pit 2 that need at most 0.5 per unit.

### offline_check
26 greedy decisions change (calls 0/1/2: 3/10/13), all at x 1095-1402. There are 0 changes in stuck or mid-Q states and none elsewhere.
- Kept from PIT-AB: c2e8 s139 L to R+A+B; c1e22 s202 and s204 to R+A+B; c0e17 s369 La to R+A; c0e2 s374-375; c1e2 s193-194; c1e26 s217-218; c1e28 s192 and s194; c2e20 s194-196.
- Also still changed: c1e10 s199-200 (to R+A+B, so the descending release is still lost), c2e7 s283 and s286, c2e26 s243.
- Not changed: c0e17 s368 (L, which needs 0.54 per unit) and s370 (La), so c0e17 probably still dies; c1e18 s175 (L); the pit-1 apex decisions.

### expected_effect
About half of PIT-AB's benefit: likely c2e8, possibly c1e22, and longer holds in most pit-2 crossings. c0e17 and c1e18 are probably not saved. My guess is +2 to +8 on the mean.

### risks
The same structural risks as PIT-AB (descending press at pit 2, reliance on unit 37, landing with A held after pit 2), with smaller pushes. c1e10's descending release is still turned into a press, because it needs only 0.58 per unit.

## open questions
1. A held at touchdown near a pit (c0e26, c1e3, c1e20, c2e7: 4 of 11 pit deaths) is not addressed. At pit 1, the first ground decision after such a landing (c0e26 at +54 px, c1e3 at +57 px) has R+B only 2.6-2.9 behind. In the long-jump rising states at the same distance it is 9.8-13.6 behind. So an R+B push of about 4 in a band about 45-60 px before pit 1 would separate them: release, then the network's own R+A+B starts the long jump. I found no clean visual gate for that band: the gap-edge conv channels also fire at pipes and bricks, and unit 37 is low there. I did not build it.
2. Pressing too early before touchdown (c2e11) and pressing during the descent are general problems, not pit-specific. No unit encodes 'about to land' (descending states look like ground states in the Q pattern).
3. Random actions cutting the jump (c1e10, c2e26) or replacing a press (c1e22) cannot be fixed by weights. Longer holds (PIT-AB) only reduce how bad a late release is.
4. The falling goomba at x ~1232-1244 (call 002 game 9 = c0e9, one random-up case in c0e12) lies outside my edit (0 changes at x 1102-1355). Round 1's diagnosis still stands: a deliberate R+B then R+A+B jump into the goomba. Holding A there tends to keep Mario under the blocks.
5. PIT-AB needs a scoring call to tell whether the longer pit-2 holds change outcomes at the goomba pair at ~1500-1520. It is also unknown whether the gate fires at pit 3 (x 2448-2480, between the stairs), which no recorded game reached.
6. Mario's screen column near the edges varies by ±3 columns, which limits any camera-position pit detector to about ±9 px. A sharp 'standing at the edge' detector would need Mario's sprite. Ground and air features exist (f1213 AUC 0.84, f430 AUC 0.89), but they are too weak to use alone.
7. Unit 401 must not be reused by other edits. If another analyst edits unit 37 (row or W9), copy the row for 401 from log/steps/02/network.npz.

## files
<packet>\work\agents2\pits\v2.npz
<packet>\work\agents2\pits\v1.npz
<packet>\work\agents2\pits\build.py
<packet>\work\agents2\pits\common.py
<packet>\work\agents2\pits\track.py
<packet>\work\agents2\pits\track_0.npz
<packet>\work\agents2\pits\track_1.npz
<packet>\work\agents2\pits\track_2.npz
<packet>\work\agents2\pits\dataset.py
<packet>\work\agents2\pits\data.npz
<packet>\work\agents2\pits\dups.py
<packet>\work\agents2\pits\seqs.py
<packet>\work\agents2\pits\table.py
<packet>\work\agents2\pits\jzone.py
<packet>\work\agents2\pits\gaps.py
<packet>\work\agents2\pits\decomp.py
<packet>\work\agents2\pits\unit_profile.py
<packet>\work\agents2\pits\z37.py
<packet>\work\agents2\pits\z37_map.py
<packet>\work\agents2\pits\gate_eval.py
<packet>\work\agents2\pits\crit_units.py
<packet>\work\agents2\pits\critical.py
<packet>\work\agents2\pits\critical2.py
<packet>\work\agents2\pits\synth.py
<packet>\work\agents2\pits\synth_show.py
<packet>\work\agents2\pits\synth_curves.npz
<packet>\work\agents2\pits\row6_curves.py
<packet>\work\agents2\pits\pit2_fine.py
<packet>\work\agents2\pits\feat_sets.py
<packet>\work\agents2\pits\combo.py
<packet>\work\agents2\pits\edge_feats.py
<packet>\work\agents2\pits\unit_sets.py
<packet>\work\agents2\pits\ground_feats.py
<packet>\work\agents2\pits\height_feats.py
<packet>\work\agents2\pits\leftrepl.py
<packet>\work\agents2\pits\approach_eval.py
<packet>\work\agents2\pits\robust.py
<packet>\work\agents2\pits\nearmiss.py
<packet>\work\agents2\pits\unit401_profile.py
<packet>\work\agents2\pits\verify_forward.py
<packet>\work\agents2\pits\editsize.py
<packet>\work\agents2\pits\crop2.py
<packet>\work\img\pits_c2e08_128-144.png
<packet>\work\img\pits_trk_c1e10_190-204.png
<packet>\work\img\pits_c1e22_p2.png
<packet>\work\img\pits_c1e18_p1.png
<packet>\work\img\pits_c0e17_p2.png
<packet>\work\img\pits_c0e26_p1.png