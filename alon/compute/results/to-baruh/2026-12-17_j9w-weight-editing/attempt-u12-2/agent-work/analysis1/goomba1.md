# goomba1

## summary
GOOMBA 1 (x 150-330). All numbers are measured on call 000 unless marked as a guess.

Method: I built a pixel locator for x 40-430 (work/agents/goomba1/locate.py → loc.npz). It finds the exact camera offset (ground-texture phase mod 16 plus the ?-block position), subtracts a per-phase level panorama as background, and returns Mario's box and feet row (on the ground = feet row ≥71) and the goomba's columns. "Gap" below = pixels from Mario's right edge to the goomba's left edge.

1) What separates survivors from victims: the first A press near the goomba.
- The network has a jump trigger: the first A press after a no-A decision happens at gap 70-82 px (x 241-251).
- All 21 survivors where the trigger was detected pressed A while on the ground. That gives a real jump; A is then held 6-7 decisions and Mario flies over the goomba.
- ep 10 is a near-miss that survived: airborne at gap 70, it chose R+B (A margin −0.43), landed, and jumped at gap 45.7.
- 5 of 7 victims (ep 0, 8, 11, 16, 27) pressed A at the same trigger (gap 70-73) while still in the air from an earlier jump (feet 6-16 rows above ground, descending). A margins were +1.25 to +9.28. A press in mid-air does nothing, and the network then kept A held 5-7 decisions through the landing, so no jump could start. Mario walked into the goomba at x 305-310.
- ep 7: a random A in mid-air at gap 91, then a random L+A+B, then the network held R+A+B five times.
- ep 29: a correct ground jump at gap 76, but a random R at the next decision released A. The short hop came down on the goomba.
- So "airborne vs on the ground at the trigger" separates the network-caused cases perfectly (21/21 vs 5/5).

2) Why Mario is airborne at the trigger: earlier, pointless jumps.
- Long jumps with A held 4-5 decisions, started at x 123-139, land at x 243-259. Those landing at ≤245 survived (ep 1, 18, 20, 22). Those landing at 258-259 died (ep 11, 16).
- Re-jumps at x 182-183 (ep 8, 27; A held 2 decisions) land at x 274-275.
- Random jumps: ep 0 at x 202, ep 7 at x 90.
- The ?-block was not bumped in any game. Its brightness keeps cycling 136/103/62 in victims and survivors alike. The "early fall" is simply the end of an earlier jump.

3) The landing decision.
- At landing, Q drops from about 90-100 to 41-60, but the network still picks R+A+B over R+B by only +0.80 (ep 16), +1.30 (ep 7), +1.49 (ep 11), +2.84 (ep 0), +3.09 (ep 27), +3.83 (ep 8).
- The network uses R+A+B to start jumps (at the trigger Q[R+A] − Q[R+B] = −10.6) and R+A to hold them (while rising, Q[R+A] is about 10 above Q[R+A+B]).

4) Hidden units.
- At the trigger, the A-vs-no-A difference is a small net (+0.2 to +9) of large, always-on terms: units 148 (+7 to +11), 15, 132 and 79 push toward A; units 447 (−5 to −12), 102 and 339 push against.
- "Airborne" units (447, 15, 339, 343, 89) are about twice as high at the airborne trigger as at the ground trigger (for example 447: 20.6 vs 10.4; 89: 9.4 vs 1.7). They are just as high right after a real jump, and active at many jump starts elsewhere. Flipping the airborne trigger needs 0.08-0.7 per activation, but other jump starts flip at 0.007-0.02. No safe lever there.
- No hidden unit separates descending from rising (best AUC 0.655). The best single conv feature reaches only about 0.84. A "release A while descending" detector cannot be hand-built.
- Unit 37 could suppress early jumps (on ~100% at x<240, never at triggers), but it is also on at 69 jump starts beyond x 430 (pipes, first pit) that flip at 0.004-0.165. Unsafe.
- Unit 122 is a sparse "goomba close, ground level" unit:
  - active in 1.6% of rows (86-100% at x 260-300, 13% at x 700-800);
  - 0 at the airborne triggers, 0 at 14 of 21 ground triggers, ≤7.8 at the other 7;
  - 14.5-24.3 at all 6 victim landing decisions;
  - its W9 column is flat (about −0.6 for every action), so today it has no say in A vs no-A.

5) Proposed edit: 9.weight[4,122] −= 0.18 (only Q[R+A+B] changes).
- On all 13143 recorded states, 16 greedy actions change.
- All 6 victim landing decisions switch to releasing A (R+B, or noop in ep 16).
- At the next recorded decision, the network's own A action (R+A, L+A or R+A+B) would start a real jump at gap 22-49 px. That decision is physically identical to the recorded one: on the ground with A held, R+A+B and R+B move Mario the same way.
- 7 side changes at x 763-804 (goomba pair after pipe 3): mostly mid-air A presses dropped, which re-arms A for the landing.
- No change at any ground trigger (2.3x headroom), any rising hold, or anywhere else.
- Exact forward() on rebuilt inputs confirms all key states. My cached-feature Q matches the trace argmax on 99.86% of exact rows; the 18 mismatches are ties (gap < 0.003).

Honest bottom line: there is no safe edit for the root causes (the early jumps and the A press in mid-air). The proposed edit only rescues Mario after the wasted press, and whether the later jumps clear the goomba is untested.

## mechanism
Game mechanics: a jump starts only on an A press after a decision without A, and only while Mario is standing. Once Mario is falling, A has no physical effect, and re-pressing A in mid-air changes nothing. So an A press made while descending is wasted, and holding it through the landing makes a jump impossible until A is released for one decision.

What the network does: its goomba-1 trigger is driven by the goomba's screen distance. R+A+B wins once the gap is about 70-82 px. This comes from a small net of large, always-on opposing contributions (148, 15, 132, 79 toward A against 447, 102, 339). The "airborne" units (447, 15, 339, 343, 89) push against A but are far too weak to cancel the trigger when Mario is airborne. The network then holds A with R+A (driven by 429, 227, 448, 132) for 5-7 decisions. That is right after a real jump but fatal after a wasted press.

Victims get to the trigger still airborne because of the network's earlier, pointless jumps (from x 123-139 with A held 4-5 decisions, or from x 182-183), or because of random actions. At landing, Q falls to 41-60 (danger units 122, 139, 432 switch on). But because unit 122's W9 column is flat, nothing tips the choice toward releasing A, and R+A+B keeps winning by 0.8-3.8. Survivors only differ in timing: they landed at least one decision before the trigger.

Why the edit works: giving unit 122 a negative weight on R+A+B only turns "goomba close while Mario is low" into "do not repeat the jump-start action". That re-arms A at landing. The network already prefers R+A or L+A at the next decision (it treats them as hold actions), so its own next A press becomes a real jump. Survivors are untouched: 122 is about 0 at gap 70-82 and they hold with R+A, which the edit does not change.

## edit 1: Re-arm A on landing in front of goomba 1 (R+A+B penalty on goomba-proximity unit 122)  (confidence medium)
### exact_change
9.weight[4, 122]: -0.5955 -> -0.7755 (add -0.18, float32). Row 4 = R+A+B. No other array or entry changed. Ready file: <packet>\work\agents\goomba1\goomba1_rab122.npz.

### rationale
A single entry lowers Q[R+A+B] by 0.18 x hidden[122] and nothing else, so only decisions where R+A+B was greedy can change.

To flip each victim's landing decision, the penalty per unit of activation must exceed margin / h122: 0.053 (ep 16, 0.80/15.1), 0.082 (ep 7, 1.30/16.0), 0.103 (ep 11, 1.49/14.5), 0.122 (ep 0, 2.84/23.3), 0.150 (ep 27, 3.09/20.6), 0.158 (ep 8, 3.83/24.3). The value must be above 0.158.

Upper limits:
- The smallest need among ground triggers is 0.415 (ep 2: 3.24/7.8). Staying well below keeps every normal goomba jump.
- The network's own second-chance R+A+B one decision after landing (ep 7 s31) flips at 0.209. Two side-effect decisions flip at 0.202 (ep 18 s123) and 0.210 (ep 9 at pipe 4).

0.18 sits in the middle of the window 0.158-0.209: about 14% headroom each side, and 2.3x below the trigger limit.

The unit was chosen by statistics, not by trying weights. Among all 512 units, 122 is the only one active at all 6 landing decisions whose flip value would change only 6 protected R+A+B decisions (the next best, 139, changes 15). It is sparse (1.6% of rows), 0 at the airborne triggers and at 14 of 21 ground triggers. Penalizing only R+A+B leaves R+A, which the network uses to hold jumps (and to jump at the next decision here), intact.

### offline_check
Q recomputed for all 13143 recorded states (cached conv features, then the edited layers 7 and 9). 16 non-random greedy changes, all on exact rows.

Goomba-1 zone, x 258-292: 9 changes, all in victim games.
- Six releases at the landing decision:
  - ep 11 s35 x258: R+A+B -> R+B, new margin 1.11
  - ep 16 s46 x259: -> noop, 0.83 over R+B
  - ep 8 s41 x275: -> R+B, 0.54
  - ep 27 s41 x274: -> R+B, 0.61
  - ep 0 s44 x271: -> R+B; runner-up is noop, nearest A action 0.77 below
  - ep 7 s30 x265: -> R+B, 1.53
- At the next recorded decision (physically identical, see below), the edited network chooses an A action, so a real jump would start:
  - ep 11: R+A (+5.56), gap 45.7 px
  - ep 27: R+A (+2.05), gap 22.3
  - ep 0: L+A (+1.81), gap 28.4
  - ep 8: R+A (+0.99), gap 28.4
  - ep 7: R+A+B kept (+0.83), gap 39.6
  - ep 16: R+A (+0.09), gap ~49; this state will differ slightly because of the noop
- 3 later same-A changes (ep 8 s43 and ep 27 s43 -> L+A, ep 16 s47 -> R+A) come after that point.
- Why the next state is identical: on the ground with A already held, R+A+B and R+B move Mario the same way.

After pipe 3, x 763-804: 7 changes in ep 10, 17, 18, 20, 24, with two goombas ahead.
- 4 are A presses in mid-air while descending (pictures checked). They become no-A, which has no physical effect except re-arming A for the landing.
- ep 17 s231, standing on pipe 3 with A held -> down (re-arm).
- ep 17 s238 -> R+B.
- ep 18 s120 R+A+B -> L+A (mid-air direction change).

No change at: any of the 21 ground triggers, survivors' holds over the goomba, x<258, x 293-762, x>804. The 4 real R+A+B ground starts beyond x 970 with 122 active need 1.27 or more. ep 9 at pipe 4 (need 0.210) is unchanged.

Confirmation: mario_tool.forward() on rebuilt 4-frame inputs gives the same greedy actions for 18 key states (landings, next decisions, triggers, rising holds).

### expected_effect
The proximate cause of 6 of the 7 recorded goomba-1 deaths (A held on the ground in front of the goomba) is replaced by release then jump at gap 22-49 px. ep 29 (random release) is not addressed.

Guessed from SMB1 physics, not measured: a running jump started more than about 15-20 px before a 16-px goomba should clear it; ep 10 survived a jump at gap 45.7. If so, 4-6 of the 7 goomba-1 deaths would pass the goomba. If those games then behave like typical survivors (median about 722), that is about +50 to +80 mean x.

Possible bonus: A is re-armed before landing near the goomba pair after pipe 3, where ep 10, 18 and 20 died (x 800-890).

The network's normal goomba-1 jump is unchanged.

### risks
1. Jumps at gap 22-28 px (ep 0, 8, 27) never occur in the data. The brick row at x 320-400 (64 px up) may cut short a jump started at x 270-282, and ep 0's jump uses L+A.
2. Thin margins: ep 16's press at the next decision (+0.09) and ep 7's kept R+A+B (+0.83).
3. The window 0.158-0.209 is estimated from only 6 landings. A new landing with a need above 0.18 simply is not fixed (no worse than base). A close-range jump started with R+A+B from the ground with A released could be blocked if 0.18 x h122 exceeds its margin. Not observed (only mid-air presses were affected), but h122 rises up to about 36 as the goomba gets closer.
4. The 7 changes after pipe 3 have downstream effects that cannot be checked offline. Most are harmless re-arming; 2 change direction.
5. Does nothing for the root causes (early jumps, the press in mid-air) or for random-action deaths. Do not combine with the unit-139 variant: the combined penalty at ep 7 s31 (6.1) exceeds its margin (5.98) and blocks its jump.

## edit 2: Alternative, not recommended: R+A+B penalty on unit 139 (Mario low, goomba 55-75 px)  (confidence low)
### exact_change
9.weight[4, 139]: -0.533 -> -0.783 (add -0.25, float32). Use instead of, never together with, the unit-122 edit.

### rationale
Unit 139 is also sparse (1.2% of rows). It peaks when Mario is low with the goomba at a gap of 55-75 px: 13.3-14.0 at the ep 11 and ep 16 landings, then drops to 2-4 at the next decision, so the network's own R+A+B still fires there.

Needs per activation: ep 16 landing 0.060, ep 11 landing 0.107, ep 7 landing 0.236. The smallest ground-trigger need is 0.279. 0.25 sits between 0.236 and 0.279.

### offline_check
12 changes in total.

Goomba-1 zone, 5 changes:
- ep 11 s34: airborne press removed.
- ep 11 s35: landing -> R+B; next decision R+A gives a jump at gap 45.7.
- ep 16 s46: landing -> noop; next decision R+A+B kept with margin 1.81 gives a jump.
- ep 7 s30: landing -> R+B; next decision R+A+B (margin 5.98 vs penalty 0.95) gives a jump at gap 39.6.
- ep 27 s39: R+A+B -> R+A in mid-air (no effect).
- ep 0, 8 and 27 are not fixed.

Near the first pit, 7 changes at x 1007-1226 in the best games (ep 2: 1792, ep 12: 1231, ep 17: 1410, ep 26: 1122). These include jump starts and A presses near the pit edge. For example, ep 2 would start a jump at x 1028 instead of reaching the pit edge with A held.

### expected_effect
Would fix 3 of 7 recorded goomba-1 deaths (ep 7, 11, 16) with robust follow-up jumps, but disturbs the best games near the first pit.

### risks
The trigger headroom is only 1.1x (0.279 vs 0.25). The side effects fall in the highest-scoring games, right before a pit. It covers fewer cases than the unit-122 edit.

## open questions
1. Do the second-chance jumps (started at x 258-282, goomba 22-49 px away, brick row overhead at x 320-400) actually clear the goomba? Only a scoring call can tell; no jump started closer than 45.7 px occurs in the data.
2. The same failure (A pressed while descending and held through the landing) is the stated cause at pipe 3. The pipe3 team could look for a sparse "pipe close / just landed" unit and apply the same "penalize only R+A+B at landing" pattern.
3. The real fix, "never hold A while descending", needs a vertical-motion signal. The hidden layer has none (best unit AUC 0.655), and single conv features reach only AUC ≈ 0.84. A designed new unit would effectively be fitting.
4. The root cause is the network's pointless jumps before the goomba: from x 95-140 with A held 4-5 decisions, and re-jumps at x 182-202. I found no unit that isolates the start area without also touching pipe and pit jumps.
5. Locator limits: valid only for x 40-430. Feet rows labelled "air2-3" at x 270-295 are sometimes noise from the hill behind Mario. The goomba was not detected in ep 4 and 14 (normal survivors).

## files
<packet>\work\agents\goomba1\goomba1_rab122.npz
<packet>\work\agents\goomba1\locate.py
<packet>\work\agents\goomba1\loc.npz
<packet>\work\agents\goomba1\table.py
<packet>\work\agents\goomba1\trigger.py
<packet>\work\agents\goomba1\jumps.py
<packet>\work\agents\goomba1\decomp.py
<packet>\work\agents\goomba1\units_trig.py
<packet>\work\agents\goomba1\vstate.py
<packet>\work\agents\goomba1\convsep.py
<packet>\work\agents\goomba1\convsep2.py
<packet>\work\agents\goomba1\rab_lever.py
<packet>\work\agents\goomba1\land_search.py
<packet>\work\agents\goomba1\land_next.py
<packet>\work\agents\goomba1\u37.py
<packet>\work\agents\goomba1\early.py
<packet>\work\agents\goomba1\flips.py
<packet>\work\agents\goomba1\need122.py
<packet>\work\agents\goomba1\starts122.py
<packet>\work\agents\goomba1\verify_forward.py
<packet>\work\agents\goomba1\top4.py
<packet>\work\agents\goomba1\blockstate.py
<packet>\work\agents\goomba1\profile_unit.py
<packet>\work\agents\goomba1\list_unit.py
<packet>\work\agents\goomba1\viewloc.py
<packet>\work\agents\goomba1\zoom.py
<packet>\work\img\goomba1_loc_e11_victim.png
<packet>\work\img\goomba1_loc_e01_survivor.png
<packet>\work\img\goomba1_loc_e08.png
<packet>\work\img\goomba1_side1.png
<packet>\work\img\goomba1_side2.png
<packet>\work\img\goomba1_side_zoom.png
<packet>\work\img\goomba1_side139.png
<packet>\work\img\goomba1_block.png
<packet>\work\img\goomba1_e09pipe4.png