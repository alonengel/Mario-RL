# pipe3-scroll-clock

## summary
VERDICT: the camera-clock release cannot be built reliably from this network's conv features. I recommend not spending a step on it. All work is offline on traces 000-002 (unique 4-picture stacks). No scoring calls were made.

1) What kills games in the pipe-3 region (trace 002, 13 deaths):
- 6 die at the pipe-3 face holding A: eps 0, 1, 13, 19 (arrive or land in the air at the arrival decision, h 18-29) and eps 12, 21 (on the ground). The goomba arrives 5, 5, 6, 5, 12 and 26 decisions after arrival.
- 7 die in the gap before reaching the face (eps 14, 16, 17, 23, 24, 25, 27). In 4 of them A was pressed in the air at h 15-38 (wasted), Mario landed with A held, and he ran into the goomba. A face-based clock cannot help these 7.
- 11 other A-held face arrivals survived. They waited 6-44 decisions for a random non-A action, then the face jump cleared pipe 3 every time.

2) Unit 177 (step 1) fires (h177>0):
- Pipe 3 / pipe 4: approach 2 decisions before arrival 69% / 79%; arrival decision 91% / 79%; static face 100% / 100%; rise at the face 82% / 75%; run-up pass rises 6.5% / 19% (max h177 3.5 / 7.7); normal states (maxQ>40) 0.5%.
- In the pipe-3 approach x 690-722 it is effectively a "Mario low near the pipe" signal: ground states 84-97%, low air 25-94%, high air 0-33%.
- At arrival it pushes R+A+B by 2.5*h177 ≈ 17 on average, and a release would have to beat that.

3) The clock exists but is graded: arrival → +1 → +2 → static.
- In S3, f2538, z463 and z153 the arrival decision still reads as scrolling (looks like run-up pass stacks), +1 is already mostly static, and +2 looks static.
- No conv feature has p10 at arrival (or at +1) above p90 of static / rise-at-face / pass-rise states; every feature fails.
- No alive unit separates these groups either (all separation scores negative).
- Best simple combination, z349 - z463 + 0.5*z382:
  - static max 0.8 and rise-at-face max 1.3 (pipe 3), versus arrival median 9.7;
  - but run-up pass rises reach 17.7 (p90) at x 694-721, h 32-49, so it would cut successful jumps;
  - weighting z349 more makes static faces overlap the arrivals.
- Before the face, z349 separates low Mario from pass rises only at pipe 3 (pass rises ≤ 12.5 vs low approach mostly 13-25). At pipe 4, slow jumps reach 16.7 at h 52.

4) S3 cannot serve as the static gate, because the camera position at the face varies.
- The pipe sits at picture col 39-42 for fast arrivals, but col 45 (pipe 3, slow walk) and col 43-47 (pipe 4) when the camera lags.
- The round-1 camera model cummax(x-112) misses this lag; I corrected it using the pipe rims, allowing the camera to sit behind x-112.
- S3 is about 2-4 at such static faces and rises (trace 002 ep 7 pipe 4: 4.1).
- A release relu(z349-9-2*S3) therefore stays on at static faces (R up to 4.3) and during rises at the face (R 6.6-8.2), and is on at 27% of pipe-2 static faces. That means R+B forever, or repeatedly cut standing jumps (an endless hop loop).

5) A ground-row static score (row 6: ch4 + ch38 - ch15 - ch54) separates static faces (4..26) from arrivals (-13..3). But rises at the face read -8..2, because Mario's sprite passes through row 6, so it would also cut standing jumps.

6) The existing RELEASE2 detector (round-1 conv-semantics analyst), rebuilt on the current net with gain 2:
- 0 changes in any face state (arrival, +1, +2, static, rise at the face).
- 184 unique changes, all at x 619-703 and 830-865.
- It changes the first deviating decision in 29 of 30 trace-002 games, mostly noop→R+B in the air.
- It removes the take-off press of every recorded pipe-3 run-up pass (e.g. x 670, h 1, R+A+B lead 5.33 → R+B).
- Air arrivals (eps 0, 1, 13, 19) still press in the air one decision before the face (R+A+B lead 6.9-13), so they are not fixed.
- Checked with mario_tool.forward() on 302 trace-002 stacks: greedy agreement 1.000, max |dQ| 0.024.

## mechanism
Mario ends up at the pipe-3 face with A held in two ways: he pressed A in the air before landing (the press is wasted), or he released A right after a take-off in the gap (short hop) and pressed again in the air. At the face the picture is static, so the policy is constant. Unit 177 makes that constant action R+A+B, so the jump waits for a random non-A action (about 2.9% per decision).

The only clock at the face is the camera settling over about 3 decisions after it stops. The conv features see this settling only weakly and in a position-dependent way:
- At the arrival decision the 4-picture stack is still mostly scrolling, so it looks like a run-up rise. Mario himself is nearly invisible, and his height is not encoded cleanly.
- One decision later the stack already reads almost static.
- The pipe-edge features that sense "static" (S3 and similar) are aliased by the stride-8 grid. The camera offset at the face varies (the camera lags after slow approaches), so these features fail at some real static faces.
- Ground-row features also react to Mario's own rise at the face.

Every one-unit or two-unit linear detector therefore has to choose. It can fire at real static faces or during standing jumps at the face, which risks R+B forever or cut jumps in a loop. It can cut successful run-up rises at h 32-49. Or it can cover only a few arrivals.

Because unit 177 is strong at the face, a release that only works before the face changes the policy in the whole gap. RELEASE2 shows this: it does turn wasted in-air presses into releases, which can fix A-held ground landings such as ep 21 and ep 17, where Mario then jumps at about x 697 through unit 177. But it also removes run-up take-offs, and it does nothing for arrivals that come in while still in the air.

## edit 1: R2-check: RELEASE2 rebuilt on the current network (best existing form of 'tall pipe ahead and scrolling → release'; NOT recommended as a step)  (confidence low)
### exact_change
On top of log/steps/02/network.npz, dead unit 3 (max pre-activation -0.31 over traces 000-002):
- 7.weight[3,2392] += 1.0 (ch48 r5 c5, '4-tile pipe 9-90 px ahead')
- 7.weight[3,2538] -= 0.25, 7.weight[3,2530] -= 0.25, 7.weight[3,1214] -= 0.25 (S3 inhibition)
- 7.bias[3] = -2.0
- 9.weight[:,3] = 0, then 9.weight[3,3] = +2.0 (action 3 = R+B)
- The old random row of unit 3 is kept.

### rationale
This is the round-1 conv-semantics recipe, unchanged:
- threshold 2 sits above the no-pipe p99 of f2392 (1.68);
- -0.25*S3 switches it off when the pipe is sharp at the face;
- gain 2 matches the median Q gap of 1.82 between the best action and R+B in approach states.
I rebuilt it only to test the scroll-clock idea on the current net, where unit 177 supplies the press at the face. I chose no new numbers, because every reasoned variant (S3- or z463-gated releases on z349, two-unit wedge designs) either fired at recorded static or rising face states or cut pass rises.

### offline_check
Unique exact states of traces 000-002, current net as reference:
- 0 changes at arrival/+1/+2, static face, rise at the face, or camera-moving face states (pipes 2-4).
- 184 changes, all at x 619-703 and 830-865: noop→R+B in the air ~60, R+A+B→R+B ~90, a→R+B ~25.
- Pipe-3 pass take-offs/early rises: 17 of 18 states with h<25 change, 5 of 31 rises with h≥25 change (e.g. x 699 h 49 cut).
- All recorded pipe-3 run-up passes change at or before take-off; 3 of about 10 pipe-4 passes change.
- Good flips: wasted in-air presses x 671-689 h 15-32 (eps 1, 13, 14, 17, 24 type) and A-held landings x 685 h 1 (eps 17, 21) become R+B. Unit 177 then presses at x ≈ 697 (lead 16-19), a running jump about 25 px from the face.
- Ground A-held runs: 'a'→R+B two decisions before arrival (x 697-700, h 6), then R+A+B one decision before (x 709-712, ground), a jump near the face.
- Air arrivals (eps 0, 1, 13, 19): the release happens at h 32-86, but R+A+B is still chosen in the air one decision before the face (lead 6.9-13), so no fix.
- Trace 002: first deviation in 29 of 30 games (ep 29 untouched).
- forward() check: 302 stacks, agreement 1.000.

### expected_effect
The policy becomes 'keep A released in the zone 9-90 px before a 4-tile pipe; jump when close (unit 177) or at the face'. Ground landings with A held (2 face deaths and some gap deaths, e.g. eps 17, 21, maybe 14, 16, 24) could turn into near-pipe jumps.

It does not help the 4 air-arrival face deaths. It converts all recorded run-up passes over pipe 3 into later jumps from x ≈ 697-712 or from the face, which keeps Mario longer in the gap with the goomba. The net effect is unknowable offline; my guess is between -40 and +40 on the mean.

### risks
- It breaks condition (a): run-up take-offs are removed.
- It perturbs every game in the gap: noop→R+B in the air changes landing spots.
- Weaker presses meant to jump the gap goomba may be overridden.
- The pipe-4 approach is also affected.
- In unseen layouts, f2392 might fire near other 4-tile pipes later in the level.
- If a scoring call is ever spent on it, it tests the policy 'always release before tall pipes', not a clean clock.

## open questions
1) Anything that guarantees the release has to tell "Mario rising" from "Mario descending or standing" near the pipe, or "camera just stopped" from "camera static". The conv stack does not provide either reliably; the per-feature, per-unit and simple-combination checks all overlap. The only lever left at the face is randomness.
2) It is unknown whether a run-up jump started about 10-25 px before the face clears pipe 3 as reliably as a face jump. Physics says yes (it hits the face while still rising, then keeps rising to about 80 px), but no recorded example starts exactly there.
3) Goomba positions in the gap are not recorded. The cost of replacing run-up passes with later jumps (as RELEASE2 does) depends on them and can only be measured with a scoring call.
4) Camera model: for everyone using camfix/cummax(x-112), the camera lags behind x-112 after slow approaches and after pipe-3 landings. At pipe 4 the face camera ranges over 769-790, putting the pipe at picture col 40-47. That breaks S3-type static detection. Corrected values are in my table_*.npz (key cam).
5) Unit 177 also fires during low approaches (h177 up to 15 at x 702-712) and in slow pipe-4 run-up rises (up to 7.7, where it helps hold A). Any future release before the face has to beat about 2.5*h177 there.

## files
<packet>\work\agents2\pipe3-scroll-clock\common.py
<packet>\work\agents2\pipe3-scroll-clock\build_table.py
<packet>\work\agents2\pipe3-scroll-clock\table_000.npz
<packet>\work\agents2\pipe3-scroll-clock\table_001.npz
<packet>\work\agents2\pipe3-scroll-clock\table_002.npz
<packet>\work\agents2\pipe3-scroll-clock\groups.py
<packet>\work\agents2\pipe3-scroll-clock\approaches.py
<packet>\work\agents2\pipe3-scroll-clock\approaches_000.txt
<packet>\work\agents2\pipe3-scroll-clock\approaches_001.txt
<packet>\work\agents2\pipe3-scroll-clock\approaches_002.txt
<packet>\work\agents2\pipe3-scroll-clock\arrivals.py
<packet>\work\agents2\pipe3-scroll-clock\arrivals.txt
<packet>\work\agents2\pipe3-scroll-clock\t0feat.py
<packet>\work\agents2\pipe3-scroll-clock\unitrank.py
<packet>\work\agents2\pipe3-scroll-clock\combo.py
<packet>\work\agents2\pipe3-scroll-clock\plane.py
<packet>\work\agents2\pipe3-scroll-clock\statreq.py
<packet>\work\agents2\pipe3-scroll-clock\gs_seq.py
<packet>\work\agents2\pipe3-scroll-clock\u177.py
<packet>\work\agents2\pipe3-scroll-clock\make_release2.py
<packet>\work\agents2\pipe3-scroll-clock\chk_release2_g2.npz
<packet>\work\agents2\pipe3-scroll-clock\evaledit.py
<packet>\work\agents2\pipe3-scroll-clock\changes.py
<packet>\work\agents2\pipe3-scroll-clock\passdetail.py
<packet>\work\agents2\pipe3-scroll-clock\firstdev.py
<packet>\work\agents2\pipe3-scroll-clock\verify.py
<packet>\work\img\pipe3-scroll-clock_zoom_c2_e0.png
<packet>\work\img\pipe3-scroll-clock_c2e7_face.png
<packet>\work\img\pipe3-scroll-clock_c2e3_face.png