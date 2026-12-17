# late-zones: deaths after pipe 3 in call 001 (pipe-4 zone, brick rows, pit 2, Goomba pair)

Analyst: late-zones. Data: call 001 (step-1 network `work/try1.npz`, trace, `feat_001` not needed because Linear 7 is
unchanged) and call 000. Everything is offline: no `baseline/score/step/tokens`, no game play, no fitting, no search.
All scripts, text outputs and PNGs are in this folder (section 9). "pos" = decision index in the episode, "H" = A was
held by the previous action, G/U/D = ground / rising / falling from my locator. Q gaps are exact (float32 hidden
recomputed with `run_forward`: max |dQ| vs the record 4.6e-5, argmax agreement 100% on 4452 rebuilt rows).

## 0. Bottom line

1. **The 13 games die in four places by three A-timing mechanisms plus the pipe-4 stuck regime. Most deaths happen
   in the HIGH regime (Q 60-120) and are decided by small margins (0.07-4.8) between A and non-A actions; the net cannot
   get them right because it cannot see whether A is held:**
   - **M1 cut -> air press -> landing with A held** (eps 4, 8, 10, 15, 20, plus 26 and 28 landing with A held):
     a ground press is released at decision 2 (u447 is the largest term in all 8 cut rows), A is re-pressed in the
     air, Mario lands with A held and cannot jump at the pit edge / pipe / Goombas. Over both calls, 64 of 246 HIGH
     ground presses are cut at decision 2 and 62 of those 64 are followed by an air press (`s23_chain.txt`).
   - **M2 brick-row hop timing** (eps 9, 11, 24; ep 12 a variant): a press right after the pit-1 landing (x 1155-1193)
     held 3-5 decisions puts Mario at the lower-brick-top height at x 1214-1240 exactly when the first Goomba drops
     onto that row. The survivors (eps 3, 10, 26, 4) made the same press but released at decision 2 (1-decision hop,
     feet row ~57, lands under the bricks). The press rows of deaths and survivors are indistinguishable.
   - **M3 no press with A free in front of Goombas** (eps 3, 10, 12, 28): R+A+B is 0.3-13.6 behind R+B/noop.
     In ep 3 (x 1491) **the step-1 entry W9[4,122] removed the press**: without it R+A+B wins by 2.48 (u122 = 15.3).
   - Plus the pipe-4 stuck regime: ep 15 retreats (L+A, L+A+B) at the base, ep 21 holds R+A+B with A held for 45
     decisions until a Goomba arrives (same as the 5 pipe-3 base deaths of call 001).
2. **Ep 15 at pipe 4:** u367 is 10.2 / 17.6 / 18.0 / 19.2 at pos 124-127, so the step-1 entry adds +9.2 to +17.3 to
   R+A+B, but the four stuck units fire at 1.3x their level in ep 21's base stay and ~2x the call-000 LOW mean
   (u349 30-33.5, u322 30-32, u432 22-23, u379 20-21) and give L+A+B +76 over R+A+B; the counterweights
   (u463, u148, u137, u244, u446, u335) give -72.
   Net: L+A beats R+A+B by 2.53 (pos 124, airborne after a stomp, u463 only 0.5), L+A+B by 3.57 / 1.17 / 0.51.
   After step 1, u367's R+A+B weight is only +0.05 above its L+A+B weight, so it no longer opposes L+A+B; it just
   stopped pushing for it.
3. **No hidden unit marks early ascent, landing or A state** (best rank AUCs 0.58-0.70, `s12`, `s21`), and the base
   flicker is too small for a tie-based release (step change of Q[R+A+B]-Q[R+B] median 0.27 vs between-stay spread of
   about +-2). So M1/M2 and the base wait cannot be fixed by a W9 edit without hurting the same visual states with the
   other A state. I propose only two small, place-general edits (section 7); expected gains are modest.

## 1. Method

- **Scroll and Mario position for call 001** (`s1_scroll.py`, `s2_locate.py`): every call-001 picture registered
  against the call-000 level panorama of jump-phase (cost median 0.58, max 1.96 grey levels; gap to the second-best
  shift >= 0.6). Mario's screen x median 114 px. Feet row and G/U/D phase use the jump-phase locator and label rules
  unchanged (imported read-only). Validated by eye on all 13 end montages: the red box sits on Mario in every tile
  except ep 8 pos 168-172 (it followed a "100" score popup; those phases are wrong) and apexes next to the brick
  row are sometimes labelled G (support level 50 at x 1201-1228 comes from ep 12, which really stood there).
- **Montages** (`mont.py`, all viewed): header = pos, x, action (`*` random), Qmax, H, phase, runner-up and its gap.

## 2. The 13 games (call 001)

| ep | max x (x at death) | what killed him | critical decision(s): x, phase, A state, margin | what would have saved him |
|---|---|---|---|---|
| 15 | 898 (879) | 2nd Goomba of the pair, walked into it while retreating | press x 820 (pos 117, G, A free); **pos 118 x 831 U H: `up` cuts the jump** (R+A -0.10, R+A+B -1.43); air press pos 119 held into a stomp landing at the pipe-4 base x 891; pos 124-127 L+A / L+A+B (section 4) | holding A at pos 118: a running press at 820 is where call 000 cleared pipe 4 (819-860, held 11-13) |
| 20 | 881 (~828) | Goomba from the left while retreating | random R+A+B x 822; `up` cut pos 97; air presses pos 98 and pos 102 (x 870, D, `A` by 0.24); landed x 875 H; pos 103-115 `A`/L+A+B/L+A/R+A with R+A+B 7.3-17.8 behind | no air press at pos 102, then a ground press; or a release + R+A+B at the base |
| 21 | 899 (898) | Goomba from behind at the pipe-4 base | 45 decisions at the base (pos 110-154), every policy row from pos 111 R+A+B with A held (5.4-7.9 ahead of R+B at the end); the one release (random noop pos 117) gave a press that rose to the lip, but a random L+A at pos 123 let him fall back (`m_e21_basejump.png`) | a second release + press before the Goomba arrived |
| 28 | 813 | ran (R+B) into the Goomba pair | escaped the pipe-3 base (random R+B, then press), landed on its top x 723 with A held; an A-action wins all 8 rows on the top (R+A+B over R+B by 11-27 except one L+A row); walked off at x 769, L+A in the air, landed x 804 A free; R+B (R+A+B -3.13, of which E2 0.65; R+A -2.47) | a release on the pipe top and a running jump; or a press at x 804 |
| 9 | 1244 | side hit by the Goomba that dropped onto the left end of the lower brick row | press x 1156 (G, A free, +4.24); **pos 119 x 1168 R+A (+2.70 over R+B)**; random L+A+B; hold to pos 122; R+B at x 1214; apex feet 44 at x 1226; descends into the Goomba at x 1238 (identical to call 000 ep 9) | a 1-decision hop (R+B at pos 119, as survivors) or running under the bricks |
| 11 | 1244 | same | press x 1170 (+0.74); pos 361-362 R+A (+0.21, +8.58 over R+B); `up` at x 1206; air press L+A; apex feet 49-50 at x 1230-1239 | same |
| 24 | 1241 | same | press x 1155 (+3.05); pos 287-288 R+A (+3.53, +3.52); R at x 1191; feet 49-50 at x 1215-1237 | same |
| 12 | 1232 | Goomba walking along the bricks | landed x 1170 H; random L released; press x 1193; hit the brick corner (dx 12 -> 3); landed on the left end of the lower bricks (feet 49, x 1220-1226); R+B into the Goomba (R+A+B -4.98 / -2.32, u122 = 0) | a press at pos 241-242 (A free, standing) |
| 4 | 1430 | pit 2 | L+A press x 1283, **R+B cut pos 203** (4.84; u447 +15.2); `A` air press x 1317; landed x 1353 H (`A` beats noop by **0.07**); noop x 1363; press x 1372 at the edge, no rise | release at pos 208, press at x 1363 |
| 8 | 1405 | pit 2 | random `up` released; press x 1335 (+7.34); **R+B cut pos 176** (4.35; u447 +11.3, u339 +8.1, u70 +5.7, u37 +5.2); air press x 1356; landed at the edge x 1377 H; noop x4 | holding A at pos 176 |
| 26 | 1408 | pit 2 | `A` air press x 1322 (D, by 0.53 over noop); landed x 1342 H; A, A, R+A+B, L+A*, R+A+B on the ground; noop release at the edge x 1377 | release at pos 180/181 (`A` beats noop by **0.25 / 0.49**): the R+A+B at pos 182 (x 1357) would have been a press |
| 3 | 1527 | ran (R+B) into the Goomba pair in front of the 2nd hill | landed x 1443 after pit 2, R+B x7 with A free; R+A+B 4-7 behind except **pos 185 x 1491: -0.28, +2.48 without E2** (Goombas ~36-45 px ahead, `z_e3_gpair.png`) | a press at x 1491 |
| 10 | 1513 | Goomba pair | press x 1429, **R+B cut pos 208** (1.53; u447 +8.4); L+A air press (D); landed x 1497 H; noop x3 (release, then A free; 12 -> 1 px/decision; R+A+B 7.7-13.6 behind); R+B | holding A at pos 208, or a press at x 1504-1509 |

Survivors at the same places (`s7_brickzone.txt`): brick zone: eps 3, 10, 26 pressed at x 1162-1170 and cut with R+B
at decision 2 (R+A 1.27-6.17 behind R+B), ep 4 the same via a random R+B, eps 8 / c0 17 ran on the ground with A held;
pit 2: c1 eps 3, 10 and c0 ep 2 pressed from the ground at x 1303-1348 and kept A for >= 3 decisions including the
press; Goomba pair: only c0 ep 2 passed, by a random R+A+B at x 1499.

## 3. Mechanisms

**M1 cut -> air press -> landing with A held (eps 4, 8, 10, 15, 20; 26 and 28 land with A held).**
- Decision 2 after a ground press is the weak point. Over calls 000+001 (HIGH, `s15`, `s23`): 246 ground presses,
  64 cut at decision 2, **62 of the 64 then re-press A in the air**, 30 of those land with A held. 101/246 (41%)
  of all HIGH presses land with A held.
- Cut rows: the release action beats R+A+B mainly through **u447** (+8.4 to +17.3 in all 8 cut rows of section 2:
  eps 4, 8, 9, 10, 11, 12, 15, 24), helped by u339, u102, u70, u37, u20, u230, u421; for `up` also u429, u89.
- Air-press rows look like ground-press rows to the action layer: air presses (386) and ground presses (324) have
  the same action mix (R+A+B 230/238) and gaps (median 1.27 / 1.44) (`s19_airpress.txt`).

**M2 brick-row hop timing (eps 9, 11, 24; 12).** All 8 games press at x 1155-1193 after the pit-1 landing (R+A+B over
R+B: deaths +0.74 to +5.47, survivors +0.57 to +5.03; no unit separates them, `s9` contrast below +1.0). The fate is
decided at decision 2: deaths choose R+A (hold), survivors R+B (cut). Units that differ there (`s9_contrast.txt`):
u399 (survivors 3.9 vs deaths 0.2, centred R+A -0.62), u421 (9.9 vs 1.6), u429 (20 vs 27, R+A +0.11), u227 (3.2 vs
5.7, R+A +0.37). They track where the falling Goomba is at that moment (`m_brick_survivor_vs_death.png`: in ep 3 the
Goomba is already falling at x 1174; in ep 24 it leaves the upper row at x 1179). Here a cut saves and a hold kills,
the opposite of M1 at pits and pipes.

**M3 no press with A free near Goombas (eps 3, 10, 12, 28).** u447 is again the largest anti-press term (ep 3 pos 185:
+12.2 for R+B over R+A+B; u339 +5.9, u102 +4.6, u122 via E2 +2.7). u15, the first-Goomba take-off cue (R+A+B +0.48
centred), is 0 at x 1479-1491. E2 also decides 11 rows at x 770-804 in call 001 (`s10_e2_check.txt`): 5 A-free
presses removed (4 of them air presses, which is helpful; eps 3, 12, 24, 28), 2 releases added, 4 rows turned into
L+A (3 in the air; eps 10, 16, 20).

**M4 pipe-4 stuck balance (eps 15, 20) and base wait (ep 21).** Section 4. At settled bases (917 rows in call 001)
R+A+B leads R+B by a median 7.81 (p10 5.10, p90 11.76); escapes come only from random non-A actions.

## 4. Ep 15 at pipe 4: why R+A+B does not win (`s4_decomp.txt`, `s6_pipe4.txt`)

Sequence: stomp on the first Goomba at the base (score popup), bounce (pos 124 U), then L+A+B back into the second.

| pos | x | ph | chosen (gap to R+A+B) | u367 | step-1 bonus 0.90*u367 | u349 | u322 | u432 | u379 | u463 | u137 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 124 | 898 | U | L+A (+2.53) | 10.2 | +9.2 | 17.1 | 14.6 | 9.6 | 8.0 | 0.5 | 5.6 |
| 125 | 897 | U | L+A+B (+3.57) | 17.6 | +15.8 | 30.0 | 30.0 | 22.0 | 21.1 | 35.0 | 17.5 |
| 126 | 893 | G | L+A+B (+1.17) | 18.0 | +16.2 | 31.3 | 30.8 | 22.4 | 20.5 | 38.0 | 19.5 |
| 127 | 887 | G | L+A+B (+0.51) | 19.2 | +17.3 | 33.5 | 31.7 | 22.9 | 20.7 | 41.8 | 21.2 |
| ep 21, pos 135-154 (R+A+B wins by 4.73 over L+A+B) | 898 | G | - | 13.3 | +12.0 | 23.5 | 23.0 | 17.7 | 15.5 | 24.5 | 13.7 |

Q[L+A+B]-Q[R+A+B] at pos 125-127 (mean +1.75) = for L+A+B: u349 +40.9, u322 +16.6, u432 +12.3, u379 +6.4; for R+A+B:
u463 -20.1, u148 -16.8, u137 -12.9, u244 -9.2, u446 -7.8, u335 -4.9, u93 -1.2, **u367 -1.0**, bias -0.49.
At pos 124 (L+A +2.53): u349 +20.9, u322 +7.5, u432 +4.6, u379 +2.4, u20 +1.8 against u148 -15.1, u446 -10.0,
u137 -3.6, u244 -1.9; u463 is silent because Mario is in the air.
- u367 does fire, but its centred W9 after step 1 is R+A+B +0.10, L+A+B +0.05: **the +0.90 only removed u367's former
  pull towards L+A+B (it gave L+A+B +15.5 here before step 1), it adds almost nothing against the other stuck units.**
- Those units scale with the scene: with the Goomba touching Mario from behind and Mario 1-11 px left of the face
  they are 1.3x (vs ep 21) to 2x (vs the call-000 base means) higher, and the L+A+B side grows faster than the
  counterweights. Ep 20 (x 875-881, A held, 17-23 px from the face) is worse: A / L+A beat R+A+B by 10.6-15.2
  (u349 +29.6-31.1, u322 +10.4-10.9, **u26 +8.7-13.4** (a Goomba-nearby unit, R+A+B -0.56 centred), u432 +5.5-6.6;
  counterweights u148 -13, u244 -9.5, u446 -8, u463 -7.5, u137 -6 to -8).
- Even with R+A+B, ep 15 would most likely still die (A held at the base with the Goomba adjacent, like ep 21); the
  decision that lost ep 15 is the `up` cut at pos 118.

## 5. Units specific to the late zones (calls 000+001 pooled, HIGH rows; `s8_xprofile.txt`, `s13_u37.txt`, `s18`)

| unit | where it fires | centred W9 (R+A+B / R+A / R+B / other) | role in these deaths |
|---|---|---|---|
| 447 | everywhere in HIGH (4337 rows), 30-40 at the first Goomba, bricks, Goomba pair | -0.53 / +0.08 / -0.06 / +0.03..+0.09 | the jump cutter (M1) and main anti-press term (M3); not local enough to edit |
| 37 | ground near both pit edges (x 1350-1375: 16-18; pit 1: 9-15), start x 0-100 (7-14) | -0.61 / +0.05 / -0.19 / noop +0.13, L +0.12, LA +0.14 | pit-edge "brake": 7.7-11.5 of the L-over-R+A+B gap at the pit-1 braking rows (eps 6, 16, 18), 9-15 of the apex release over pit 1 |
| 137 | obstacle or Goomba a few tiles ahead at Mario's level (HIGH: first Goomba, pipes 2/3, x 1155-1223, pit 2, x 1451; `u137_high.png`); base counterweight in LOW | +0.52 / -0.03 / +0.15 / -0.06..-0.14 | drives the pit-2 ground presses (24.8 at ep 8's press); 9.5 at ep 3 pos 185 |
| 122 | Goomba within ~20-40 px ahead, mostly standing: x 250 (180 rows), 750-800 (120), 1450-1515 (12) | -0.16 (after E2) / -0.05 / +0.02 | blocks ep 3's press via E2 |
| 298, 510 | falling into pit 2 (x 1377-1405, D: up to 31 / 21); rare elsewhere (0.3 / 0.4) | 298: RA +0.31, RB -0.22 ; 510: RB -0.35, RAB -0.34 | too late to matter |
| 399, 421 | bricks x 1150-1250 (399: 11.1 at x 1200; 421: 4.5-10.4) and pit 2 (421: 5-8); 0.2-0.8 elsewhere | 399: RA -0.62, RB +0.18 ; 421: RA -0.23, RAB -0.27, LA +0.18 | decide the decision-2 cut in the brick zone (M2), following the falling Goomba |
| 228, 273, 93, 189 | "blocks overhead": x 250-450 and 1200-1550 (12-27) | small (<= 0.19) | context only |
| 26 | near Goombas: x 250 (43 rows), 650, 800-850, 1200, 1450-1650 | RAB -0.56, RB -0.17, A +0.10, LA +0.14 | pushes A / L+A in ep 20 |
| 349, 322, 432, 379 vs 463, 137, 244, 335 | pipe bases and approaches (LOW/MID) | section 4 | ep 15 / ep 20 retreats |

Per-unit terms at the other critical decisions (`s4_decomp.txt`): pit-2 landing rows (ep 26 pos 180/181, ep 4 pos 208)
are 3-way near-ties between `A`, noop and R+B made of many small terms (largest |term| 1.8 for `A` vs noop: u305,
u189, u132 for `A`; u280, u310, u93, u37 for noop); no single unit decides them.

## 6. Why the A-timing deaths have no W9 lever

- Landing (first G row after >= 2 D rows) vs later ground rows / early ascent: best AUC 0.70 / 0.64 (u153, u181);
  early ascent (decision 2, where A is always held) vs ground / descent: best AUC 0.65 / 0.60 (u471, u153)
  (`s12_landing_units.txt`, `s21_early_ascent.txt`). Units with large terms at cuts (u447, u339, u102) are running
  units active in most HIGH rows. Any W9 entry that releases A at a pit-2 landing also releases at the ground press
  rows a few px later, and any entry that holds A at decision 2 also holds it in the brick zone (M2) and at landings.
- Pit-1 example (`s16_pit_rows.txt`): in eps 6, 16, 18 the L that releases A (u37 12.1 / 13.4 / 13.1) must stay and
  the following L (A free; u37 15.7 / 10.5 / 13.8) must become R+A+B. With W9[4,37] += c: ep 6 needs c > 0.24 for
  the press but loses the release above 0.18 (no window), ep 16 needs 0.03-0.10, ep 18 needs 0.19-0.27.
- Base wait (`s17_base_flicker.txt`): Q[R+A+B]-Q[R+B] per unit of u367 has p10-p90 0.39-0.71 across stays while the
  step-to-step change is 0.27 (p75 0.46), so a W9[3,367] tie would fix each stay on one action rather than alternate.
- Retuning E2 to recover ep 3's press needs an E2 size between 0.158 (ep 8's first-Goomba release) and 0.162
  (ep 3 pos 185) instead of 0.18, i.e. W9[4,122] in (-0.7572, -0.7531). Not robust.

## 7. Proposed hand edits (on top of step 1) and their offline effect

Evaluator `s20_eval.py`: exact hidden, reference = try1 on the same states; regimes by try1 Qmax (LOW <= 5, MID 5-50,
HIGH > 50); A consequences use the recorded previous action as the A state. Offline argmax flips are not trajectory
predictions: games diverge after the first change.

### Edit 1 (recommended, small): `9.weight[4,137]` +0.7170 -> +0.8170 (+0.10)

- **Mechanism.** u137 reads "obstacle or Goomba just ahead at Mario's level" in HIGH and "Mario at a pipe face" in LOW;
  it already favours R+A+B (+0.52 centred). Strengthening it adds R+A+B exactly where a jump (press if A is free) or
  a forward push is the right answer. At the six first-Goomba release rows of E2 u137 is 0-6.1, and every release
  survives the edit (smallest remaining R+B lead 0.34, ep 27 pos 17).
- **Size.** Needed: ep 3 pos 185 > 0.030 (gap 0.28, u137 9.5); ep 15 pos 126 > 0.060, pos 127 > 0.024. With 0.10 the
  margins are +0.67, +0.78, +1.61. (Pos 124/125 would need 0.45 / 0.20.)
- **Call 001:** 57/4452 changed: LOW 35/458 (L+A+B->R+A+B 34: pipe-base retreats removed), MID 10/1425 (6 at the
  pipe-2 base x 561-585, `A`/L+A+B -> R+A+B mostly with A held; x 434, 707, 1119, 1122), HIGH 12/2569:

  | ep | pos | x | ph | A | old -> new | old gap | consequence |
  |---|---|---|---|---|---|---|---|
  | 3 | 185 | 1491 | G | free | R+B -> R+A+B | 0.28 | press before the Goomba pair (target) |
  | 3 | 169 | 1309 | G | free | R+B -> R+A+B | 0.40 | pit-2 press 23 px earlier (c1 ep 10 cleared from 1303) |
  | 10 | 19 | 172 | G | free | R+B -> R+A+B | 0.06 | own hop one decision earlier (recorded press at 182) |
  | 10 | 206 | 1420 | G | free | R+B -> R+A+B | 0.62 | press one decision earlier (recorded at 1429) |
  | 8 | 177 | 1349 | U | free | R+B -> R+A+B | 0.91 | air press after the cut (ep 8 lands with A held anyway) |
  | 8 | 50 | 538 | G | held | R+B -> R+A+B | 0.34 | release removed, pipe-2 approach |
  | 28 | 54 | 514 | D | held | R+B -> R+A+B | 0.03 | release removed, pipe-2 approach |
  | 7 | 262 | 1122 | D | held | R+B -> R+A+B | 0.42 | already falling into pit 1 |
  | 4, 11, 12, 22 | 208, 54, 53, 59 | 1353, 562, 551, 549 | G/U/G/D | held | `A`/R+A -> R+A+B | 0.01-0.97 | same A state |

  A consequences outside LOW: press added 5 (HIGH), release removed 3 (HIGH) + 1 (MID, ep 8 x 1119), same A state
  13 (4 HIGH, 9 MID).
- **Call 000:** 42/13053 changed: LOW 21, MID 16, HIGH 5 (ep 10 x 172 press, ep 17 x 1135 release removed in the
  pit-1 jump, ep 17 x 1408 air press while falling into pit 2, eps 22/28 x 549/514 pipe-2 approach).
- **Critical decisions:** ep 3 pos 185 -> press; ep 15 pos 126-127 -> R+A+B; everything else in section 2 unchanged.
- **Expected:** ep 3-like games get the press at the Goomba pair (only if they arrive with A free); fewer short
  retreats at bases. Risk: the 2 pipe-2 approach releases (gaps 0.03 / 0.34).

### Edit 2 (optional): `9.weight[4,349]` -1.3056 -> -1.0556 (+0.25)

- **Mechanism.** Continues step 1 on the strongest stuck unit: u349 (tall-pipe lip at screen centre, Mario below it)
  is the largest anti-R+A+B term at every pipe face and doubles at pipe 4 with Goombas around (section 4).
- **Size.** Ep 15 pos 124 needs > 0.148 (gap 2.53, u349 17.1); 0.25 gives margins +1.75 / +3.93 / +6.66 / +7.87 at
  pos 124-127. Ep 20 would need 0.4-0.7 (not attempted: it would still wait at the base with A held).
- **Call 001:** 120 changed: LOW 66 (L+A+B->R+A+B 65), MID 43 (A->R+A+B 19, L+A+B->R+A+B 17), HIGH 11: pipe-2
  approach x 514-551 (eps 14, 15, 19 A free: R+B -> R+A+B, press one decision earlier, gaps 0.27-1.13; eps 8, 12, 22,
  27, 28 A held: release removed or `A`->R+A+B, gaps 0.01-0.89), **ep 16 pos 136 x 1101 G A free: L -> R+A+B**
  (a press at the pit-1 edge where ep 16 died; c1 ep 8 survived a press at 1098), ep 7 x 1122 falling.
  A consequences outside LOW: press added 4, release removed 4, same A state 3 (HIGH); MID: 3 releases removed.
- **Call 000:** 96 changed: LOW 46, MID 43, HIGH 7 (x 514-549: eps 14, 15, 19 presses, eps 22, 28 releases removed;
  ep 12 x 848 D L+B->R+A+B; ep 26 x 1122 falling).
- **Critical:** ep 15 pos 124-127 all -> R+A+B.
- Alternative with different collateral: `9.weight[4,463]` +0.15 (fixes pos 125-127 only; 16 / 10 HIGH changes,
  incl. a press for ep 12 on the bricks at x 1226 and a removed release for ep 9 at x 1214; `s20_eval_D.txt`).
- **Edits 1+2 together:** call 001 146 changed (LOW 73, MID 53, HIGH 20); call 000 120 (56 / 52 / 12)
  (`s20_eval_EA.txt`).

### Evaluated, not recommended
- `9.weight[4,447]` +0.06 (fewer cuts): fixes ep 15 pos 118 and ep 3 pos 185 but changes 255/2569 HIGH rows in call
  001 and 199/1980 in call 000 (presses added 113 / 96, releases removed 75 / 60, many during descents; it also
  turns the pit-2 landing rows ep 26 pos 180 and ep 4 pos 208 into R+A+B holds).
- W9[4,37], an `up` penalty, an `A` penalty, a W9[3,367] base tie and E2 retuning: no common size (section 6) or
  mostly swaps between equivalent non-A actions (`s14_up_down.txt`: in HIGH call 001 only 11 of 53 `up` rows have
  an A-action runner-up).
- **No third edit:** M1 and M2 (9 of the 13 games) need an ascent / landing signal that the hidden layer does not
  have; a hand-made W7 detector would be needed and I found no conv-level pattern simple enough to specify by hand.

## 8. Caveats

- Offline only. Edit effects are argmax flips on recorded states; the first flip changes the rest of the game
  (ep 3 under edit 1 first diverges at x 1309, before x 1491).
- Phases for call 001 come from a locator built on the call-000 panorama; the late zones have few panorama samples
  (7-33 per level column) and the apexes near the brick row may be labelled G. Ep 8 pos 168-172 are mislocated.
- M2 is a timing coincidence (Goomba drop vs Mario's arrival); with other random starts the same hold may survive or
  a cut may die. Treat "cut at decision 2 saves in the brick zone" as specific to these 8 games.
- "What would have saved him" assumes the single changed decision and the physics in section 2 (one release before a
  press, a hold of >= 9 decisions to clear a tall pipe from a standstill, running presses at 819-860 clear pipe 4).

## 9. Files (all in `work/analysis/late-zones/`)

- Scripts (run from the packet folder): `lz_common.py`; `s0_overview.py`; `s1_scroll.py` -> `scroll_001.npz`;
  `s2_locate.py` -> `loc_001.npz`; `mont.py`, `make_ends.py`, `font.py` (copy of synthesis/font.py); `s3_tables.py`;
  `s4_decomp.py`; `s5_cols.py`; `s6_pipe4.py`; `s7_brickzone.py`; `s8_xprofile.py` (-> `pooled_hidden.npz`);
  `s9_contrast.py`; `s10_e2_check.py`; `s11_units_along.py`; `s12_landing_units.py`; `s13_u37.py`;
  `s14_up_down.py`; `s15_press_next.py`; `s16_pit_rows.py`; `s17_base_flicker.py`; `s18_unit_where.py`;
  `s19_airpress.py`; `s20_eval.py` (edits A_u349, B_u447, D_u463, E_u137; `+` combines); `s21_early_ascent.py`;
  `s22_unit_montage.py`; `s23_chain.py`. Cache: `hidden_exact_001.npz` (exact hidden/Q of call 001).
- Text outputs: `s0_overview.txt`, `s3_tables.txt` (last 20 decisions of every target game with Q gaps and units),
  `s4_decomp.txt`, `s6_pipe4.txt`, `s7_brickzone.txt`, `s8_xprofile.txt`, `s9_contrast.txt`, `s10_e2_check.txt`,
  `s12_landing_units.txt`, `s13_u37.txt`, `s14_up_down.txt`, `s15_press_next.txt`, `s16_pit_rows.txt`,
  `s17_base_flicker.txt`, `s19_airpress.txt`, `s20_eval_{A,B,D,E,EA}.txt`, `s21_early_ascent.txt`, `s23_chain.txt`.
- PNGs (all viewed): `m_e{15,20,21,28,9,11,12,24,4,8,26,3,10}_end.png` (last 15 decisions, red box = locator),
  `m_e21_basejump.png`, `m_brick_survivor_vs_death.png` (ep 3 vs ep 24), `z_e3_gpair.png` (Goomba pair, zoomed),
  `u137_high.png` (strongest HIGH activations of u137).
- Side note: importing the jump-phase locator once wrote two `.pyc` files into `work/analysis/jump-phase/__pycache__`;
  I deleted them and `s2_locate.py` now disables bytecode writing.
