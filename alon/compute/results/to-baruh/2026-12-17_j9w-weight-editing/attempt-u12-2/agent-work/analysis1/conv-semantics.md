# conv-semantics

## summary
Only offline analysis was run; no scoring calls were made, so the in-game effect is untested.

MEASURED FINDINGS
1) Conv features: only 17 of 64 channels are ever non-zero on the 13143 recorded states (channels 2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63). So 833 of the 3136 features carry anything; the other 2303 are always 0.
   - Geometry: feature (row r, col c) sees picture rows 8r..8r+35 and cols 8c..8c+35. Row 0 = HUD and clouds, rows 1-4 = sky and blocks, row 5 = objects standing on the ground (pipe bodies, Mario, goombas) plus the ground's top edge, row 6 = ground.
   - Synthetic probes (clean sky+ground background with sprites cut from real frames), checked against the strongest real activations (image work/img/conv-semantics_top_patches.png):
     a) "Flat/sky" channels 8, 15, 25, 26, 40, 46, 53, 54, 63: uniform 0.3-1.7 per position on empty sky, suppressed by any object. Their peaks (2-4) are on the ground row next to a pipe base.
     b) "Object/edge" channels 2, 4, 6, 24, 38, 48, 51, 56 (and 63): driven mostly by pipes. A 4-tile pipe gives ch51 up to 8.5-14, ch6 7.9-11.6, ch48 7.6, ch38 7.2, ch4 6.5, ch56 6.2, ch24 5.6, ch2 5.1. They also respond to ?-blocks and brick rows, and at row 0 to HUD text and clouds (ch4, 24, 38, 48). Their position tuning is sharp and aliased by the stride-8 grid (ch51 r5 c4: 14.0 for a pipe at picture col 38, 0.6 at col 44).
     c) Small Mario is nearly invisible: at most 3.6 on the ground and 1.5 in the air. A goomba gives at most 2.4.
     d) Camera scrolling consistently lowers edge channels at rows 4-6 by 1-1.8 per feature and raises flat channels on row 6 (same sign on 95-99% of 400 real backgrounds). Mario's own motion is nearly invisible: at most 0.8 change in probes, at most 0.4 at the left edge in real frames.
     e) Real pit approaches (only 50 states from 5 games) show no consistent signature.
2) Camera model correction: "camera = running max of (x − 112)" underestimates the camera by about 4 px typically and by up to 35 px. I corrected it with pipe-rim landmarks (camfix.py). In particular, ep 24's long stall at x≈812 really is Mario pinned at the left edge (camera ≈814, pipe 4 at picture col 32). Corrected count of pinned states (screen x ≤ 6): 9378, in exactly two scenes: camera≈614 (Mario on top of pipe 2 at the left edge, pipe 3 at picture col 40) and camera≈814.
3) Hidden units: 67 alive, 445 dead. Dead rows look untrained (row norm 0.58, which is the default-initialisation value; W9 columns 0.05-0.17; pre-activation mean ≈ −1, max between −0.05 and −8.4). So a detector can be added on top of a dead row without zeroing it.
   - Units 148 and 446 are always on (h≈50 and ≈53). They set the Q level near 100 and favour R+A+B (148 alone gives R+A+B about +14).
   - "Tall pipe at screen centre" units 349, 322, 432, 367, 379 (W9 negative for every action, most negative for R+A+B: −1.31, −0.70, −0.64, −0.81, −0.47) and 137, 463, 244, 335, 129 (W9 positive, largest for R+A+B).
     - Inputs: pipe features in feature cols 2-5 (ch48 r5 c3/c4, ch51 r5 c5, ch4 r5 c2, ch38 r5 c2, ch24 r3 c3, ch56 r3 c4) plus large negative weights on sky features exactly where a tall pipe stands (ch51 r3 c3 −1.9..−2.6, ch51 r3 c4 −1.2..−2.0).
     - Activity: on 96-100% at x 560-640, 700-730 and 800-860, and about 90% at x 860-920. They are on 88-95% of the time while Mario approaches pipes 2/3/4, even while the screen scrolls; 0-1% at x < 400.
     - Net effect: Q collapses to ≈0 and the ranking becomes L+A+B ≈ A ≈ up > R+A+B (in pinned states R+A+B trails the best action by a median of 2.0; p95 −0.81).
   - "Open field" units (e.g. 102, 267, 79, 92, 170, 179, 234, 248, 280, 310, 313, 389, 427, 471, 480) are on in about 98% of normal states and about 0% of stuck states. They have positive weights on flat channels and strongly negative weights on the same centre-pipe features. 447 and 429 suppress R+A+B in normal play (W9 −0.76 / −0.81).
   - In short, the hidden layer is a two-regime switch keyed on "tall pipe in the middle of the screen".
4) Detectors built by reasoning on dead units:
   - (a)+(b, blocked case) STUCK_AT_TALL_PIPE on unit 255, input S3 = f2538 + f2530 + f1214. S3 is 15.2-17.7 in pinned states and mostly 14-18 when Mario is blocked at pipe 3/4 with a static camera. It is low in normal running (median 2.1, p95 9.85) and at the level start (0.34).
     - Firing: 98.6% of pinned states, 1.7% of scrolling states (32 states, almost all at arrival at the pipe face or while passing over a pipe), 3% of normal-regime states, 0% at x < 595.
     - With W9[R+A+B] = +2: 9722 greedy changes, almost all inside the five time-limit games. R+A+B in pinned states goes from 0.6% to 99.2% (margin p5 +1.74). Only 7 of 2195 normal-regime states change.
   - (b, approach case) RELEASE2 on unit 3 (optional): f2392 is a clean "4-tile pipe 9-90 px ahead" signal (median 3.3-5.3 vs no-pipe p95 0.42), switched off by −0.25·S3 when the pipe is already at centre-left.
   - (c) Camera-static from ground-row flat channels is too weak: it fires in 73% of static states but also 26% of normal states, and misses the camera≈814 scene. A true "Mario static" detector is not feasible.
   - (d) Pit: not feasible with the data; the best hand-picked attempt hits 10% of pit-ahead states vs 9.5% of other scrolling states.
5) Dead units: everything except these 67 alive units: 15, 17, 20, 26, 37, 70, 79, 89, 92, 93, 102, 122, 129, 132, 137, 139, 148, 153, 159, 162, 166, 170, 179, 181, 189, 213, 227, 228, 230, 234, 244, 248, 258, 267, 273, 280, 298, 305, 307, 310, 313, 322, 329, 335, 339, 343, 349, 367, 370, 379, 382, 389, 397, 399, 411, 421, 427, 429, 432, 446, 447, 448, 463, 471, 480, 486, 510. The full list is in dead_units.npy. Good carriers: 255, 3, 413, 344, 475, 158, 369, 33 (smallest rows, |W9| 0.05-0.10).

## mechanism
The conv features mostly see the scene layout: pipes, blocks, ground, sky, HUD. Small grey Mario and goombas are almost invisible (sprite responses ≤3.6 vs 5-14 for pipes; Mario's own motion ≤0.4-0.8). Camera scrolling is visible through blurring of the ground texture.

The hidden layer splits into two regimes. Open-field units keep Q≈100. A group of "tall pipe in screen columns 2-5" units (349, 322, 432, 367, 379 with negative W9, plus 137, 463, 244, 335, 129) switches on whenever pipe 2, 3 or 4 sits near the centre: during the approach, while blocked, and when Mario has walked back and is pinned at the left edge. These units collapse every Q to ≈0. In that collapsed regime the small leftover differences rank L+A+B ≈ A ≈ up above R+A+B (median −2.0 for R+A+B).

Because the network cannot see Mario, the scenes "blocked at pipe 3" and "pinned at the left edge on top of pipe 2" (camera≈614: pipe 3 at picture col 40; camera≈814: pipe 4 at col 32) look the same. In both the policy holds A (L+A+B or A) and never presses right with a fresh A, so it stalls until the 2000-decision limit (the 5 time-limit games, max x 721-898).

A deterministic policy cannot alternate "release A / press A" in a frozen frame. "Always press A while stuck" is the better fixed choice: the 5% random actions supply the release (a non-A random action ≈2.9% per decision), and the next R+A+B starts a full jump. This is observed in ep 24 steps 197-208: after a random R+B, R+A+B held cleared pipe 3 from a standstill.

The STUCK detector uses three pipe features (ch51 r5 c4, ch51 r4 c3, ch24 r5 c3). Their sum is high only when a 4-tile pipe's left edge sits at picture cols ~28-43, which is where it is when Mario (screen x 80-112) is blocked by it or when the camera has stopped with it there. It is low for pipes further ahead (picture col ≥44, the normal approach) and for 3-tile pipes. All three features also drop by 1-1.7 under scrolling. That gives a clean, general "stuck at a tall pipe" signal, so R+A+B can be enforced there without touching the approach phase.

## edit 1: STUCK_AT_TALL_PIPE -> R+A+B (dead unit 255)  (confidence medium)
### exact_change
Relative to base.npz (float32):
- 7.weight[255, 2538] += 1.0 (ch51 r5 c4)
- 7.weight[255, 2530] += 1.0 (ch51 r4 c3)
- 7.weight[255, 1214] += 1.0 (ch24 r5 c3)
- 7.bias[255] = -12.0
- 9.weight[:, 255] = 0.0 for all 12 actions, then 9.weight[4, 255] = +2.0
- The old random row of unit 255 is kept; it contributes -0.95 ± 0.08 in stuck states.

This is 16 numbers. Built file: work/agents/conv-semantics/cs_stuck.npz. Edit size: 7.weight 3 changed (l2 1.73), 7.bias 1 changed (l2 11.98), 9.weight 12 changed (l2 2.02).

Equivalent smaller-L2 version (measured identical firing and Q push): weights +0.5 each, 7.bias[255] = -5.52, 9.weight[4, 255] = +4.0. General rule for scaling the weights by k: bias = -(12.96k - 0.96), W9 = 2/k.

### rationale
Measured S3 = f2538 + f2530 + f1214:
- High group: pinned camera≈614 p5 15.2, median 15.45; pinned camera≈814 17.74; blocked at pipe 3, static, median 16.1; blocked at pipe 4, static, p5 14.2.
- Low group: normal running median 2.1, p95 9.85; no pipe ahead p95 10.3; level start 0.34; approach to pipe 3/4 while scrolling median 0.94.

Threshold: 12, midway between the stuck lower bulk (~14) and the normal p95 (9.85). The old row (-0.95) pushes the effective threshold to ≈13.

Why the inputs are general: 1-px synthetic tuning shows S3 ≥ 12.5 only for a 4-tile pipe whose left edge is at picture cols 28-43 (screen x ≈85-131). That is where the pipe is when Mario (screen x 80-112) stands against it or the camera stopped there. S3 is ≤ 6 for pipes further ahead and ≤ 10 for 3-tile pipes. The three features also fall by 1.0-1.7 under synthetic scrolling. Weight 1 each keeps h in the scale of the existing units' activations (h ≈ 3.2 in pinned states).

Why W9[R+A+B] = 2: before the edit, R+A+B trails the best action in pinned states by a median of 2.02 (p5 3.52). 2·h ≈ 6.3 exceeds that with margin. Only R+A+B is set (other entries zeroed) to remove random action preferences of the dead column.

Why R+A+B rather than R+B: in a frozen frame a deterministic policy cannot alternate. Always pressing A lets the 5% random non-A actions release A, and the next R+A+B starts a full jump with right and run. Seen in ep 24: a random R+B, then R+A+B held, cleared pipe 3 from a standstill.

### offline_check
Recomputed Q with the edit on all 13143 recorded states; the baseline recomputation matches the trace greedy actions 99.8%.

Firing (h > 0.5):
- 98.6% of pinned states (mean h 3.15)
- 89% of camera-static states
- 1.7% of scrolling states: 32 states, nearly all Mario arriving at pipe 3/4 (pipe distance 1-2) or passing over a pipe
- 3.0% of normal-regime states (Qmax > 40)
- 0% for x < 595, 0% of pit-ahead states, ≈0% for x > 1000

Greedy changes: 9722.
- By x range: x 600-640: 7627/7738; 800-860: 1805/1934; 640-700: 127/301; 700-730: 129/359; 860-900: 30/174; elsewhere 4.
- By episode: eps 3/4/15/24/28 (the time-limit games) about 1800-1930 each; ep 17: 154; ep 5: 82; all others ≤ 14.
- Transitions: L+A+B→R+A+B 4858, A→R+A+B 3715, up→R+A+B 860, R+A→R+A+B 249, R+B→R+A+B 30.

Pinned states: R+A+B chosen 0.6% → 99.2%. Margin of R+A+B: p5 +1.74, p50 +3.48 (before: p5 -3.52, p50 -2.02).
At a 4-tile pipe (pipe distance -4..8, Mario at a normal screen position, n=368): R+A+B 27% → 61%.
Normal regime: 7 of 2195 changed.

Verified with mario_tool.forward() on 600 recorded 4-frame stacks: changed 197/200 at x 600-640, 0/200 at x < 600, 137/200 at x > 640.

### expected_effect
In the 5 time-limit games (pinned at x 612 or 812, or stuck at 722 or 898), Mario runs right instead of pressing L+A+B / A / up. After a random A-release (about every 34 decisions on average) he jumps over pipe 3/4 with A held, as in ep 24. These games should then reach at least the area after pipe 4, roughly x 950-1100+.

For games blocked at the pipe face while A is still held, the same mechanism applies. Normal running and the early level are unchanged. A guess (not measured): +20 to +60 on the mean score if 3-5 stuck games get past pipe 3/4.

### risks
- Running right exposes Mario to goombas between pipes 2-3 / 3-4. Dying after already reaching x≈722 does not lower max x, so this mostly costs nothing.
- If A stays held, Mario waits at the pipe face until a random release.
- Coverage gaps (measured): real static states with pipe 3 at picture cols 32-34 (S3≈10.6, n=75) or pipe 4 at cols 42-44 (S3≈7.3, n=61) do not fire. 3-tile pipe 2 never fires. A bias of about -9.5 would cover the first group but fires in about 4% of normal running states.
- When Mario moves and S3 drops, the base policy takes over and could walk him back.
- Stairs and end-of-level structures are unseen in the data (max x 1792); R+A+B there is probably harmless.
- Interaction: if other analysts also push R+A+B through the existing pipe units (349, 322, ...), note that those units are also on 50-95% of the time during normal approaches. STUCK is not.

## edit 2: RELEASE2 -> R+B before a tall pipe (dead unit 3), optional companion of STUCK  (confidence low)
### exact_change
Relative to base.npz:
- 7.weight[3, 2392] += 1.0 (ch48 r5 c5)
- 7.weight[3, 2538] -= 0.25; 7.weight[3, 2530] -= 0.25; 7.weight[3, 1214] -= 0.25 (S3 inhibition)
- 7.bias[3] = -2.0
- 9.weight[:, 3] = 0.0, then 9.weight[3, 3] = +2.0 (R+B)
- The old row of unit 3 contributes -0.79 ± 0.20.

Built together with STUCK in work/agents/conv-semantics/cs_stuck_release.npz.

### rationale
Measured on real data, f2392 is a clean "4-tile pipe 9-90 px ahead" signal (Mario at a normal screen position). Medians by pipe distance: 0.32 at -4..8, 3.3 at 9-20, 4.5 at 21-35, 5.3 at 36-50, 5.1 at 51-65, 3.1 at 66-90, 0 at 91-130. With no pipe within 130 px: p95 0.42, p99 1.68. Synthetic scrolling does not change it.

Threshold 2: above the no-pipe p99. Alone it would also fire in pinned states (pipe 3 at col 40), so -0.25·S3 (S3 ≈15-18 there, i.e. -3.8 to -4.5) switches it off whenever STUCK is on.

Purpose: release A for a decision or two before reaching the pipe, so that the R+A+B chosen by STUCK at the pipe face jumps immediately instead of waiting for a random release.

W9 = +2: the needed gap Q[best] - Q[R+B] in approach states has median 1.82 and p90 7.16. With h ≈1-4.8 the edit wins in about a third of the approach states (partial effect by design).

### offline_check
Firing (h > 0.5) in 226/13143 states:
- x 640-700: 42%; 700-723: 14%; 860-899: 15%
- 20.6% of "pipe 17-60 px ahead" states
- 0% of pinned and of camera-static states
- 4.6% of normal-regime states

On top of STUCK: +140 greedy changes (9862 total).
- Approach to 4-tile pipes (pipe distance 9-90, n=465): R+B 5% → 33%; actions containing A 70% → 52%.
- At the pipe face, R+A+B stays 60%.
- Normal regime: 55 of 2195 changed (51 at x 600-800).

### expected_effect
Arrivals at pipe 3/4 with A already released, so the jump at the pipe face happens without waiting for a random action. This would reduce time spent at the pipe and the resulting goomba deaths. The effect is uncertain.

### risks
- A jump only starts if A is pressed while standing. If RELEASE2 fires only while Mario is still in the air (coming from pipe 2) and the base policy presses A again before landing, there is no benefit.
- It suppresses some running jumps over pipes 3/4 that currently work.
- 55 normal-regime decisions change.

Test only after STUCK, as a separate step.

## edit 3: CAM_STATIC generic detector (request c) - NOT recommended  (confidence low)
### exact_change
Unit 413:
- 7.weight[413, f] -= 1.0 for f in {2689..2694 (ch54 r6 c1..c6), 778..783 (ch15 r6 c1..c6)}
- 7.bias[413] = +11.0
- No W9 proposed.

### rationale
Scrolling blurs the ground texture. In synthetic scrolls of 400 real frames, the row-6 flat channels 54 and 15 rise by +0.6 to +1.2 per feature (same sign 95-99%). The measured sum over these 12 features is about 8.4 for a static camera vs 15.7 for fast scrolling (medians).

The weight of -1 and bias 11 put the threshold between the static p75 (9.5) and the fast-scroll p5 (9.5)/median.

Mario's own motion cannot be detected: it changes features by at most 0.4 at the left edge and at most 0.8 in probes.

### offline_check
Fires in:
- 72.8% of camera-static states
- 71.9% of pinned states
- 12.3% of scrolling states
- 25.6% of normal-regime states
- 44% at x < 250
- only 3% at x 800-860: the ep-24 pinned scene has a row-6 flat sum of 12.25, so it is missed

The separation is too scene-dependent to be useful.

### expected_effect
None recommended. Inside pipe scenes, the STUCK detector already captures static vs moving much better: d' 3-4 for its inputs vs 1-2 here.

### risks
Many false positives in normal play, and the ep-24 pinned scene is missed.

## edit 4: PIT_AHEAD (request d) - not feasible with current data, NOT recommended  (confidence low)
### exact_change
Best hand-picked attempt, unit 344:
- 7.weight[344, 338] += 1.0 (ch6 r6 c2)
- 7.weight[344, 339] += 1.0 (ch6 r6 c3)
- 7.bias[344] = -2.5
- No W9 proposed.

### rationale
In the 50 real pit-approach states (5 games, pits at x 1104 and 1376), ch6 row 6 cols 1-3 rose to 1.3-1.7 versus about 0-0.7 elsewhere, and the synthetic pit raised ch6 on row 6 by about 1.0. Other synthetic pit signatures (ch2, ch24, ch38, ch56 on row 6) did not show up in the real frames.

### offline_check
Fires in:
- 10% of pit-ahead states
- 9.5% of other scrolling states
- 100% of states at x 430-450 (pipe 1)

The signal is no better than chance.

### expected_effect
None. A reliable pit detector would need more recorded pit approaches, e.g. from a later scoring call that gets further.

### risks
Would fire at pipe 1 and other edges.

## open questions
1) In-game effect is unverified because scoring calls are reserved for the lead. Open points:
   - Does running right from the pipe-2 top lead to clearing pipe 3, or mostly to goomba deaths? Deaths cost nothing after x 722 has been reached.
   - How long does Mario wait at the pipe face for a random A-release?
   - Is the expected wait of about 34 decisions acceptable given the goombas?
2) STUCK coverage gaps:
   - Some camera offsets leave a 4-tile pipe at picture cols 32-34 or 42-44, where S3 is about 10.6 or 7.3. New games may land there more often than the recorded ones.
   - A bias of -9.5 would add coverage at the cost of about 4% normal-running false positives.
3) Coordination with other analysts:
   - The existing pipe units (349, 322, 432, 367, 379, 137, 463, 244, 335, 129) are also on 50-95% of the time during normal approaches to pipes 2-4. W9 edits on those units change jump timing at the approach, not only the stuck behaviour.
   - STUCK is mostly off during approaches (1.7% of scrolling states).
4) RELEASE2 timing: A must be released while Mario is on the ground before the next press. I cannot check this offline because Mario's height and the button state are not recorded.
5) There is no data for the pit / stairs / end-of-level region (max recorded x is 1792). The behaviour of the pipe features on the staircase is unknown.
6) For the lead and the other analysts: the camera model cummax(x-112) is wrong by up to 35 px. In particular, the x≈812 stall in ep 24 is pinned at the left edge with camera ≈814. Corrected camera values per state are in work/agents/conv-semantics/camfix.npz (keys cam, sx).

## files
<packet>\work\agents\conv-semantics\cs_stuck.npz
<packet>\work\agents\conv-semantics\cs_stuck_release.npz
<packet>\work\agents\conv-semantics\make_edits.py
<packet>\work\agents\conv-semantics\eval_final.py
<packet>\work\agents\conv-semantics\eval_final_out.txt
<packet>\work\agents\conv-semantics\eval_recipes.py
<packet>\work\agents\conv-semantics\eval_pair.py
<packet>\work\agents\conv-semantics\final_checks.py
<packet>\work\agents\conv-semantics\deteval.py
<packet>\work\agents\conv-semantics\common.py
<packet>\work\agents\conv-semantics\camfix.py
<packet>\work\agents\conv-semantics\camfix.npz
<packet>\work\agents\conv-semantics\probe_lib.py
<packet>\work\agents\conv-semantics\probe_sweep.py
<packet>\work\agents\conv-semantics\tuning.py
<packet>\work\agents\conv-semantics\tuning_out.txt
<packet>\work\agents\conv-semantics\tuning1px.py
<packet>\work\agents\conv-semantics\approach_tuning.py
<packet>\work\agents\conv-semantics\scroll_probe.py
<packet>\work\agents\conv-semantics\motion.py
<packet>\work\agents\conv-semantics\mario_motion.py
<packet>\work\agents\conv-semantics\fixedcam.py
<packet>\work\agents\conv-semantics\left_vs_pipe.py
<packet>\work\agents\conv-semantics\units_an.py
<packet>\work\agents\conv-semantics\unit_decomp.py
<packet>\work\agents\conv-semantics\unit_decomp_normal.txt
<packet>\work\agents\conv-semantics\stuck_units.py
<packet>\work\agents\conv-semantics\situations.py
<packet>\work\agents\conv-semantics\recipe_inputs.py
<packet>\work\agents\conv-semantics\static_design.py
<packet>\work\agents\conv-semantics\static_check.py
<packet>\work\agents\conv-semantics\pipe_inputs.py
<packet>\work\agents\conv-semantics\pipe_static.py
<packet>\work\agents\conv-semantics\pit_maps.py
<packet>\work\agents\conv-semantics\pit_dist.py
<packet>\work\agents\conv-semantics\pit_dist_out.txt
<packet>\work\agents\conv-semantics\dead_units.py
<packet>\work\agents\conv-semantics\dead_units.npy
<packet>\work\agents\conv-semantics\chan_stats.py
<packet>\work\agents\conv-semantics\chan_maps.py
<packet>\work\agents\conv-semantics\top_patches.py
<packet>\work\img\conv-semantics_top_patches.png
<packet>\work\img\conv-semantics_probes.png
<packet>\work\img\conv-semantics_e03_70-125.png