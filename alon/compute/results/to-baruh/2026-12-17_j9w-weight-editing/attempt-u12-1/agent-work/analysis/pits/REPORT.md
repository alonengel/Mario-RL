# Pits: why Mario falls into pit 1 and pit 2, and which edit makes the pit jumps succeed

Area: `work/analysis/pits/`. Data:
* call 000 (base network, 13 143 decisions);
* call 001 (step-1 network `work/try1.npz`, 3 481 decisions);
* the state tables `state_000/001.npz`;
* exact offline forward passes of the step-1 network on all 16 444 rows that have 4 recorded pictures (`cache_000/001.npz`; call-1 check: max |dQ| 5e-5, argmax agreement 100 %).

`mario_tool.py` was never run. Nothing was fitted or searched. All candidates are thresholded copies of trained units in the reserved dead units 1 and 2, built on `work/try1.npz`.

Notation:
* d = last standing x − Mario's x (distance to the pit edge, in px).
* "hold k" = A held for k decisions from the take-off.
* a_pref = best Q over the A actions − best Q over the non-A actions.
* F2 = A held through a landing, so no new jump can start.

## 0. Short answer

* **Geometry (measured from pictures, `geometry.py`).**

  | pit | gap in level x | last standing x | landing beyond needs |
  |---|---|---|---|
  | pit 1 | [1104, 1136), 32 px | 1100 | x ≥ 1124 |
  | pit 2 | [1376, 1424), 48 px | 1372 | x ≥ 1412 |

  Small Mario's feet probes are at x+3 and x+12.
  * Deaths at 1119-1125: Mario is stopped by the far wall of pit 1.
  * Deaths at 1434-1435: Mario walked off the pit-2 edge at full speed. He was already below the collision zone when he reached the far wall, so he kept moving under the ground.
* **What a jump covers** (`jump_table.py`, run-up of 10 px or more per decision, no Left in the air).

  | hold | flight | distance | apex feet row |
  |---|---|---|---|
  | 1 | 6 decisions | 72 px | 58 |
  | 2 | 8 | 93 px (n 2) | 53 |
  | 3 | 9 | ~101 px | 49 |
  | 4 | 10 | 120 px | 46 |
  | 5 | 11 | 132 px | 44 |
  | 6 or more | 12-13 | 144-156 px | 43 |

  Holding A longer than about 6 decisions adds nothing. So:
  * **Pit 1** is cleared from d ≤ 48 with any hold, d ≤ 69 with hold 2, d ≤ 96 with hold 4, d ≤ 120-132 with a full hold.
  * **Pit 2** is cleared from d ≤ 32 with any hold, d ≤ 53 with hold 2, d ≤ 80 with hold 4, d ≤ 104-116 with a full hold.
* **Air control** (`air_physics.py`, 2 890 airborne decisions).
  * Only Left actions slow Mario in the air: −0.7 to −1.1 px per decision, every decision (L −0.69, L+A −1.08, L+A+B −0.64).
  * noop, A alone, up and down keep the speed (−0.04 / −0.03 / +0.10 / 0.00).
  * On the ground, noop and A do brake (−0.6 to −1.4).
  * *Correction to the task text:* "A alone / noop kill forward speed" is true on the ground but not in the air.
* **Re-pressing A after a release does not extend a jump.** Every hop cut at k1 peaked at feet row 57-58, whether or not A was re-pressed (c1 ep 3, 17, 24).
* **Every approach** (`approaches.py`, `dump_all.py`, pictures checked).

  | pit | approaches | crossed | died |
  |---|---|---|---|
  | pit 1 | 15 (5 in call 0, 10 in call 1) | 12 | 3 |
  | pit 2 | 7 (2 in call 0, 5 in call 1) | 2 | 5 |

  * **Pit 1 deaths.**
    * Two F2 deaths (c0 ep 26, c1 ep 1): a hop at the landing from the pipe-4 jump (x 965-975, d 125-135), cut at k2. A was re-pressed in the descent, Mario landed at d 41-72 with A held, and the network kept A for 4-8 ground decisions with a_pref +2 … +13.5. It wanted to jump but could not.
    * One mostly bad-luck death (c1 ep 17): a random L at k1 of a normal take-off. Mario then steered left and landed on the edge (d 4) with A released, but chose L there (a_pref −1.26) instead of jumping.
  * **Pit 2 deaths.**
    * Four F2 deaths (c1 ep 3, 6, 24, 26): a hop from d 81-108, cut at k1-k3 (twice by a random action). A was re-pressed in the descent, Mario landed at d 9-33 (or at the edge) with A held, and the network held A on the ground (a_pref +0.4 … +5.3) until it was too late.
    * One Left-steering death (c0 ep 17): take-off with **A only** at d 49, hold 3, then L, L+A, L+A in the air. Speed dropped from 12 to 7 and Mario fell short.
  * **Both pit-2 crossings** took off from the ground with A released at d 24-27.
* **Root cause.**
  * F2 in 6 of 8 pit deaths; Left steering in 2.
  * Random actions contributed to 4 (c1 ep 17 at k1, c1 ep 24 and 26 at k1 of the hop, c1 ep 6 in the hop).
  * The network *does* see the pits. On the ground before the edge it prefers A strongly (pit 1: +4 … +13.5 at d 14-52; pit 2: +2 … +5 at d 9-33), and qmax drops from about 110 to 50-90 in the last decisions. What it cannot see is that A is already held.
* **Units.**
  * No live unit is a clean "near a pit" detector.
  * The pit-2 run-up is marked by the overhead-brick/enemy units 189, 70, 267, 273, 93.
  * The pit edges are marked by unit 37 (pit-2 edge and pit-1 apex) and by the ground-obstacle units 432, 335, 244, 137, 370.
  * Over the gap (Mario already falling) the "start-screen" units 397, 298, 421, 510 fire.

  Two copies are clean enough:
  * **unit 37 above 16.5**: zero in all 16 109 rows outside the pit zones; active only at the pit-2 edge (15 rows) and the pit-1 apex (10 rows).
  * **unit 189 above 20**: active in 50 of 53 pit-2 outer run-up rows, and in 0.2 % of other rows (the G1 jump next to the ?-brick row, 3 rows at the pipe-4 base).
* **Edit (recommended): `cand_p2both.npz`**
  * **P2OUT** (unit 1 = relu(pre189 − 20), +0.5 on R+B): in the outer pit-2 run-up (d ≈ 35-110) Mario runs. He does not hop and does not re-press A, so he reaches d < 30 with A released. There the network's own strong A preference starts a jump that clears with any hold.
  * **EDGE** (unit 2 = relu(pre37 − 16.5), −1.0 on L, L+A, L+B, L+A+B): no Left steering at the pit edges. The second choice there is always A, noop or R+A, which keeps the speed.

  Offline effect:
  * 28 of 16 444 recorded decisions change. 22 of them are at pit 2: 15 A→non-A, 6 Left→non-Left (5 of them at the edge).
  * Elsewhere, 6 changes, all between non-A actions except one A release at the pipe-4 base:
    * 2 at G1, the same two states in both calls: ep 5 L→R+B while standing on the ?-brick row, ep 28 noop→R+B at the apex;
    * 1 at the pipe-4 base: an A release;
    * 1 in the pit-1 air: U→R+B.
  * 0 stuck, pipe-3/4 or G1-pivot changes. It flips the first fatal decision of 4 of the 5 pit-2 deaths (c1 ep 3, 6, 24; c0 ep 17). It does not fix c1 ep 26.
* **Not recommended: pushing R+A+B near the pits** (the "keep A" idea; control P2RAB). It turns 23 of the network's own releases in the pit-2 run-up into presses, which means more F2.
* **Pit 1: no clean handle.**
  * The long jump from d 71-101 (hold 6-8, landing at 1150-1166) works in 11 of 11 cases that are not cut by a random action. Step 1's C1 unit already supports its take-off (+1 … +3.4 on R+A+B).
  * The pit-1 deaths need the general F2 fix ("release once on the ground, then press"). For that, no unit separates the descent re-press from the long-jump ascent (best d' 1.5, ranges overlap), and no unit is high on the ground only before the pit-1 edge.
  * I leave unit 3 unused.
* **Beyond pit 2**: a pair of Goombas walks left on the ground at about x 1510-1560.
  * c1 ep 5 crossed pit 2, steered left in the air (L, L+A ×3) and came down against them at 1518.
  * c0 ep 2 jumped over them, then died at 1792: an A-held landing in front of two more Goombas.

## 1. Geometry and game mechanics

### 1.1 Pit edges (`geometry.py` → `pit_geometry.json`)

For every picture with the camera at 800-1450 (both calls), I averaged the ground rows 75-82 per level x.
* Ground: grey 94-120 with a brick pattern (sd 7-10).
* Gap: sky, grey 137 with sd 0-0.4.
* Sky columns span 1106-1134 and 1378-1421 (picture-column centres, ±1.5 px). On the 16-px block grid this gives the gaps [1104, 1136) and [1376, 1424).

The dotted lines in all pictures in `img/` are drawn from these values and sit exactly on the gap edges (`img/c1_ep1_pit1.png`, `img/c1_ep24_pit2.png`).

### 1.2 Horizontal speed (`air_physics.py`)

**Airborne decisions** (feet row ≤ 66, playing): change of dx against the previous decision.

| actions | n | mean Δdx | share slower |
|---|---|---|---|
| Right held (R, R+A, R+B, R+A+B) | 1942 | +0.20 | 8 % |
| no direction (noop, A, up, down) | 574 | −0.02 | 12 % |
| Left held (L, L+A, L+B, L+A+B) | 374 | −0.92 | 67 % |

Per action, airborne with previous dx ≥ 8:

| action | Δdx |
|---|---|
| noop | −0.04 |
| A | −0.03 |
| up | +0.10 |
| down | 0.00 |
| R+A | −0.03 |
| R+B | +0.14 |
| R+A+B | +0.07 |
| L | −0.69 |
| L+A | −1.08 |
| L+B | −0.18 |
| L+A+B | −0.64 |

**On the ground**: noop −0.65, A −0.97 / −1.38, L −1.25, R+B +0.4.

### 1.3 Jump length (`jump_table.py` → `jumps_all.npz`)

The table in section 0 uses 381 recorded take-offs. Full-hold numbers come from the 11 clean pit-1 long jumps:
* without Left: 144-156 px in 12-13 decisions;
* with 3 Left decisions: 131-144 px.

The take-off needs A released in the previous decision. A re-press after a release does not restore the slow-gravity ascent: every hop cut at k1 has its apex at feet row 57-58 (c1 ep 3 s211-216, c1 ep 17 s155-160, c1 ep 24 s309-315). This matches SMB, where the jump force is switched to the falling force at the release and is only reset at the next jump start.

I tried to check from the data that A has no effect on an ongoing fall (`descent_physics.py`). Stomp bounces, jumps from platforms and the timing of the apex dominate the comparison, so it is inconclusive. I rely on the game's rule here.

## 2. Every pit approach (both calls)

Sources: `approaches_out.txt`, `dumps_000.txt`, `dumps_001.txt`. "Lefts" = Left-holding decisions while airborne.

### 2.1 Pit 1 (last standing x 1100)

| call/ep | take-off x0 (d), run-up dx | hold, release (a_pref) | lefts / random in air | landing | outcome |
|---|---|---|---|---|---|
| c0/9 | 1000 (100), 10 | 7, noop (−0.09) | 0 / noop* | 1156 | crossed |
| c0/12 | 1008 (92), 12 | 7, noop (−1.26) | 3 (L+A, L+A, L*) | 1152 | crossed; landed with A held, released by a random U at 1176 |
| c0/2 | 975 (125), 7: hop at the pipe-4 landing | 2, R+B (−4.11) | L+A+B* (A pressed in the air) | 1028, A held | 6 ground decisions with A held (a_pref +1.5 … +12); a random R at x 1084 released A; take-off at 1096 (d 4) with hold 1 → landed 1168; **crossed by luck** |
| c0/17 | 1035 (65), 7 | 2, random R+B | 0 | 1091, A released | second take-off at 1091 (d 9), hold 4 → 1207; crossed |
| **c0/26** | 973 (127), 7: hop at the pipe-4 landing | 2, R+B (−4.28) | 0 | 1029, **A held** (re-pressed at 1007 / feet 57, a_pref +0.33) | R+A+B ×8 on the ground, a_pref +2.0, +2.9, +9.3, +12.0, +3.6, +3.2, +2.2; **died 1122** |
| **c1/1** | 965 (135), 6: hop at the pipe-4 landing | 2, R+B (−1.89) | 0 | 1052-1059, **A held** (re-pressed at 1019 / feet 56, a_pref +1.58, gap 0.86) | R+A+B ×5 on the ground (a_pref +13.5, +11.5, +4.0, +6.9, +4.3); **died 1125** |
| c1/3 | 1008 (92), 11 | 7, L | 1 (L), random U | 1160 | crossed |
| c1/5 | 1022 (78), 12 | 6, down | 0 | 1166 | crossed |
| c1/6 | 999 (101), 12 | 8, noop | 1 (L+A) | 1151 | crossed |
| c1/9 | 1002 (98), 9 | 7, noop | 0 | 1156 | crossed |
| c1/10 | 1022 (78), 12 | 6, noop | 0 | 1166 | crossed |
| c1/13 | 1011 (89), 11 | 6, noop | 0 | 1155 | crossed (`img/z_c1_ep13_pit1_ok.png`) |
| **c1/17** | 1029 (71), 12 | **1: random L at k1** (greedy was R+A, +3.55) | 3 (L*, L+B, L); R+A ×2 re-pressed in the ascent (no effect) | 1096 (d 4), A released, speed 8 | **L at the landing** (a_pref −1.26; R+B −0.51, R+A+B −1.65), R+B at 1104 → **died 1119** (`img/z_c1_ep17_pit1.png`) |
| c1/24 | 1014 (86), 12 | 7, L | 3 (L+A, L, L+A+B*) | 1150 | crossed |
| c1/26 | 966 (134) hop → 1003 (97), 8 | 1 (U), then 8 | 3 (L+A, L, L+A*) | 1003 (A released), then 1134 | crossed by 10 px |

**The network's pit-1 rule.**
* With A released on the ground it plays R+B (a_pref −0.1 … −5) until d ≈ 100, then takes off at d 71-101 (a_pref +0.4 … +7.5, 11 cases).
* It holds 6-8 decisions and releases at the apex (feet row 43, x 1083-1096), often with L / L+A / down / noop. The long jump lands 14-30 px beyond the far edge.

The failures start earlier, at the landing after the pipe-4 jump:
* landing at x 965-975 → coin-flip hop (a_pref +0.03 … +0.71; 4 cases, 2 deaths, 1 lucky survival);
* landing at x 986-993 → R+B (a_pref −0.1 … −3.4; 7 cases, none led to an A-held landing at pit 1).

The decomposition (`decomp.py`) shows the same running units at both landings (148, 132, 305, 446 for; 447, 230, 102, 20 against). There is no handle.

### 2.2 Pit 2 (last standing x 1372)

| call/ep | take-off x0 (d), run-up dx | hold, release | in the air | landing | outcome |
|---|---|---|---|---|---|
| c0/2 | 1348 (24), 11 | 3, noop | L+A at k2, then noop ×2 | 1439 | crossed (`img/c0_ep2_pit2.png`) |
| c1/5 | 1345 (27), 12 (R+B ×5 before, a_pref −0.01 … −3.4) | 2 (R+A+B, A), L | L, L | 1430 | crossed |
| **c0/17** | 1323 (49), 12, **A only** (a_pref +0.84) | 3 (A, A, R+A), L at k3 (L 0.09 over L+A, 0.24 over A) | **L, L+A, L+A**: dx 12→11→9→8→7 | short, against the far wall | **died 1410** (`img/z_c0_ep17_pit2.png`) |
| **c1/3** | 1291 (81), 11 (a_pref +1.17) | **1, R+B by the network** (−0.79, gap 0.79) | re-press R+A+B (+0.39), noop, A (+0.96), R+A+B (+1.49) | 1363 (d 9), **A held** | noop at 1375 (too late); **died 1435** |
| **c1/6** | 1268 (104), 12, **L+A** (+0.45) | 3 (L+A, R+A+B, R+A+B*), R+B (−2.58) | random A at 1338, then A, A (+1.27, +0.33) | 1374 (d −2), at the edge | **died 1434** |
| **c1/24** | 1273 (99), 8 (+2.18) | **1, random noop** | R+B (gap 0.05), re-press R+A+B (+1.32), R+B, re-press R+A+B at feet 65 (+1.29) | 1339 (d 33), **A held** | R+A+B ×2 on the ground (+3.81, +5.25), R+B at 1375 (too late); **died 1435** (`img/z_c1_ep24_pit2.png`) |
| **c1/26** | 1264 (108), 7 (+4.52) | 2 (R+A+B, **random L+A**), noop (gap 0.03) | R+B, R+B, A (+0.96), R+A (+0.90), A (+1.65) | 1348 (d 24), **A held** | R+A+B ×3 (+2.07, +1.49, +0.37), noop at 1383; **died 1434** (`img/c1_ep26_pit2.png`) |

**Why the hops at d 81-108.**
* Mario lands from the brick-?-brick group area at x 1240-1265, often with A held (L+A, L+A on the ground).
* One release follows, and the next A press (a_pref +0.45 … +4.5) starts a hop that is far too early: even a full jump from d 99-108 lands at 1408-1420.
* In all 7 approaches the only objects near Mario in this zone were Goombas on the upper brick row overhead (rows 24-28) or on the brick group behind him (`enemies_pit2.py`, `enemies_pit2_c0/c1.txt`). No ground enemy ahead forced these hops.

**Q values.** qmax stays at 100-117 in the run-up and falls to 82-97 in the last 2-3 decisions of the F2 runs. The network does not ignore the pit: it wants A (a_pref +2.1 … +5.3 at d 9-33). The deciding information, that A is already held, is invisible to it.

### 2.3 Beyond pit 2

* **c1 ep 5** (`img/c1_ep5_end.png`, `enemies_pit2.py 1 5 1420 1530`):
  * landed at 1430 and jumped again at 1442;
  * L, L+A, random R+A, L+A, L+A in the air (dx 12 → 8);
  * came down at 1505-1518 with Goombas on the ground 20-32 px ahead walking left, and died at 1518.
* **c0 ep 2**:
  * landed at 1451; a random R+A+B at 1499 carried it over the pair;
  * more Goombas at 1660-1700 and 1730-1790;
  * died at 1792 after an A-held landing (see the enemies report).

So the next obstacle after pit 2 is again Goombas, with the same F2 / Left-steering weaknesses.

## 3. Hidden units approaching and over the pits

Sources: `unit_zones.py`, `unit_profile_d.py`, `unit_rows.py`, `scan_units.py`, `pre_dist.py`. Mean activations, both calls. "Elsewhere" = playing rows outside the pit zones.

| zone | units clearly above their elsewhere level | centred 9.weight (what they push) |
|---|---|---|
| pit-1 run-up, ground (d 0-80) | 370 (9.1 vs 1.8), 432 (8.0 vs 2.1), 181 (18.7 vs 7.3), 213 (9.0 vs 4.6), 153 (7.0; 12-17 at d 72-108), 335, 244, 137 (3-9 at d < 72) | 432: L+A+B +0.17, L +0.12 / R+A+B −0.38; 370: L+A +0.14 / R+B −0.13; 153: R+A +0.21; 335/244/137: R+A+B +0.16 … +0.52 |
| pit-1 run-up, air | 153 (9.3; 10-15 at d 36-108), 70 (10.2), 213 (12.0), 307 (2-12), **37 at the apex** (feet 43-46, d 0-40: 12-19) | 37: L+A +0.14, noop +0.13 / R+A+B −0.61; 70: R+A +0.19 / R+A+B −0.39 |
| pit-2 run-up (d 12-130), ground and air | **189 (21.7 / 22.7 vs 3.5)**, 267 (50 vs 29), 70 (14 / 18.5 vs 3.5), 273 (20-29), 93 (15-27) | 189: L+A+B +0.17, L+A +0.16 / R+A −0.19, R+A+B −0.17; 273, 93: R+A+B +0.17 / +0.19 |
| pit-2 edge (d −15 … +24) | **37 (15-23)**, 137 (12-14 on the ground), 70 (falls off) | 37 as above; 137: R+A+B +0.52 |
| over the gap (Mario falling in) | 397 (up to 35), 298, 421, 510, 244, 382 | mostly L+A / L+A+B, against R+A+B |

* **189 is an "overhead bricks/enemies" unit, not a pit unit.**
  * It is above 20 at the G1 jump when Mario is at the ?-brick row (12 of 30 games, feet rows 43-55) and at the pipe-4 base. In the pit-2 run-up it reflects the upper brick row and its Goombas.
  * It decreases toward the edge: 25-32 at d 48-110, 20-25 at d 24-48, 11-15 at d < 24.
  * Its Left / L+A push (about +8 on L+A vs R+A at h = 25) explains part of the Left steering at pit 2.
* **37 is a "start-screen" unit (round-1 family M)** with a strong R+A+B veto (−0.61).
  * Its pre-activation exceeds 16.33 nowhere in the 16 109 rows outside the pit zones.
  * Inside them it reaches 22.8 at the pit-2 edge and 19.3 at the pit-1 apex.
  * It is the main voice for noop / L+A over R+A+B at the pit-2 edge in the air. There R+A+B is 9-21 below the greedy action.
* **No unit separates the states that need different actions.**
  * pit 1: descent re-press rows vs long-jump ascent rows at the same x and height. Best d' is 1.54 (unit 305, the running units are a bit lower in the descent) and the ranges overlap completely (`pit1_contrast.py`).
  * Ground near the pit edge vs everything else: no unit's top values fall in the pit ground rows (`scan_units.py`).
  * At the conv level, the features above their non-pit maximum in pit-ground rows are upper-screen scenery features (channels 4, 8, 40, 54 in grid rows 1-3), not a gap detector in the ground rows (`conv_scan.py`).

So a "release once on the ground, then press" edit for pit 1 has no trained handle, and building one from conv features would be a detector built from labels.

## 4. Candidate edits

The design follows from sections 1-2:
* at pit 2 the safe strategy is **run to d < 30 with A released, then jump** (any hold clears, 2 of 2 successes);
* the two killers there are hops from far away followed by an A-held landing, and Left steering over the gap.

### 4.1 Definitions (`cands.py`, `make_cands.py`; files in this folder)

| file | unit | 7.weight / 7.bias | 9.weight column |
|---|---|---|---|
| `cand_p2out.npz` | 1 | copy of row 189, bias b189 − 20 (= −19.865) | R+B +0.5, all other actions 0 |
| `cand_edge.npz` | 2 | copy of row 37, bias b37 − 16.5 (= −16.496) | L, L+A, L+B, L+A+B −1.0, others 0 |
| **`cand_p2both.npz`** | 1 + 2 | both | both |
| `cand_p2both_strong.npz` | 1 + 2 | both | R+B +1.0 on unit 1 |

All four files are built on `work/try1.npz`.
* float32, all arrays.
* Protected arrays 0.*, 2.*, 4.* are bit-identical to base.
* The only differences from try1 are the 7.weight row, the 7.bias entry and the 9.weight column of units 1 and 2.
* Units 1 and 2 were dead in every recorded row (max pre-activation −2.78 and −2.25).
* Exactness: forward() on all 16 444 rows of both calls equals the cached replay (max |dQ| 2.3e-5, argmax agreement 100 %; `replay.py X --npz`).

**Edit size** against base (`edit_size.py`). `cand_p2both` changes:
* 7.weight: 9 408 entries, L2 10.7 (rows 0, 1, 2; row 0 is step 1's C1);
* 7.bias: 3 entries, L2 28.4;
* 9.weight: 37 entries, L2 2.1.

The size is dominated by the copied rows and the threshold biases, as for C1. The scale is free: s·row, s·bias and push/s give the same function. For example, s = 0.25 gives bias shifts of −5 and −4.1 with pushes R+B +2.0 and Left −4.0, if a smaller 7.bias change is preferred.

### 4.2 Why these sizes (`thresholds.py`, `pre_dist.py`, `needed_delta.py`)

**189 copy, T = 20.**

| zone | pre-activation of unit 189 |
|---|---|
| pit-2 outer run-up (x 1262-1340, 53 rows) | median 26.4, q90 30.5; 50 of 53 above 20 |
| regular pit-2 take-offs (d 24-27) | 17.2 and 21.5 |
| outside the pit-2 run-up | above 20 in 33 of 16 317 rows: 24 at the G1 jump (12 games × 2 calls), 3 at the pipe-4 base, 4 at the brick group, 2 others |

Needed push δ to make R+B greedy (gap / copy):
* outer-zone A rows: quartiles 0.15 / 0.33 / 1.01;
* regular take-off c1 ep 5 s311: 1.07. Flipping it would only delay the take-off to d 15, which still clears;
* A-holding G1 ascent rows: ≥ 2.07.

**δ = 0.5** flips the majority of the outer-zone presses with a 2× margin to both.

**37 copy, T = 16.5.** This is above the maximum pre-activation outside the pit zones (16.33), so the copy is exactly zero there in all recorded data. It is active in 15 pit-2-edge rows and 10 pit-1-apex rows.

The Left margin divided by the copy, i.e. the δ needed to remove Left, is at most 0.14 in the pit-2 edge rows (c0 ep 2 s374), so **δ = 1.0** has a 7× margin. The pit-1 apex L+A rows have a copy of only 0.4-0.5 (needed 1.3-1.9) and stay unchanged.

### 4.3 Offline replay against the step-1 network, both calls (`replay.py`, outputs `replay_*.txt`)

All 16 444 rows. Columns: changed greedy decisions; A→nonA (release); nonA→A (press); Left→no-left.

| candidate | changed | A→nonA | nonA→A | L→nonL | pit-2 run-up / edge | G1 | pipes | pit 1 | stuck |
|---|---|---|---|---|---|---|---|---|---|
| P2OUT | 23 | 14 | 0 | 3 | 17 | 4 (2 states × 2 calls) | 1 | 1 | 0 |
| EDGE | 5 | 2 | **1** | 5 | 5 | 0 | 0 | 0 | 0 |
| **P2BOTH** | 28 | 16 | 1 | 8 | 22 | 4 | 1 | 1 | 0 |
| P2BOTHS (δ = 1) | 34 | 21 | 1 | 9 | 25 (+3 at the brick group) | 4 | 1 | 1 | 0 |
| P2RAB (control, R+A+B) | 27 | 0 | **23** | 4 | 20 (+2 at the brick group) | 4 | 1 | 0 | 0 |

**The other areas' tools on call 0, try1 vs P2BOTH:**
* pipes `replay.py`: identical counts in EPa, P34air, P34gnd, BASE and STUCK;
* enemies `replay.py`: identical G1 categories (early hops, take-offs, ascents, descents all 0 changes) and identical 21 G1 pivots.

**Pivotal decisions under P2BOTH.** The first change in each game; `first_change.py P2BOTH`.

| game | decision | step 1 → candidate | consequence |
|---|---|---|---|
| c1 ep 3 | s211, hop take-off at d 81 | R+A+B (+1.17) → R+B (−5.0) | no hop; Mario runs on with A released. The copy keeps R+B at d 45-80 and is ~0 at d < 24, where the network wants A (+1.5 … +5) → take-off at d ≈ 20-33. **Likely crosses.** |
| c1 ep 24 | s312 and s314, re-presses in the descent at d 69 and 45 | R+A+B → R+B | the trajectory is unchanged until the landing. At s315 (landing, d 33) the unchanged greedy R+A+B (+1.5) now **starts a jump** from x 1339. It clears if held ≥ 2 decisions (93 px; 1 decision would give 72 px, about 1 px short). The network held 2-3 after its other pit-2 take-offs. **Likely crosses.** |
| c1 ep 6 | s195, k1 of the L+A hop from d 104 | R+A+B (+1.10) → R+B | the hop is cut at k1 (72 px) and lands at d ≈ 32. R+B is kept in the descent → A released → jump at d ≈ 20-30. **Likely crosses.** |
| c0 ep 17 | s365, A-only take-off at d 49 | A (+0.84) → R+B (−4.9) | runs on; take-off at d ≈ 25. EDGE removes the Left steering (in the record s368-370 became A / noop / noop). **Likely crosses.** In this game the first change is earlier, at s332 (x 1000, U→R+B in the air). |
| c1 ep 26 | s203 (noop→R+B in the air) and s206 (A→R+B) | | **Not fixed**: the re-presses at s207 (R+A, needs δ 0.75) and s208 (A, needs 1.92) remain → A-held landing at d 24 → dies as before. |
| c1 ep 5 (crossed) | s314, L at d −8 over the gap | L → noop | keeps speed and lands further beyond pit 2. The Goomba timing at 1500-1560 changes, so the outcome is unknowable. |
| c0 ep 2 (crossed) | s366, hop at d 94 | R+A+B → R+B | no hop, later take-off; s374 L+A→R+A at the edge |

**Collateral outside pit 2:**
* **G1**: c0/c1 ep 5 s57 (x 322, standing on the ?-brick row): L→R+B, so Mario keeps running on the bricks instead of braking. c0/c1 ep 28 s33 (apex at full speed): noop→R+B, which is physically the same action. The 10 other G1 rows where unit 189 is above 20 are A holds with a needed δ ≥ 2.07 and are unchanged. Ep 5 is call 1's best game (1518), so this is a real divergence of a passing game; the direction ("keep moving right on the brick row") is not obviously worse.
* **pipe-4 base**: c1 ep 17 s109 (x 869, A held since a landing): A→R+B, i.e. one A release. That is the release step 1's E1 escape waits for: the next R+A starts a standing jump instead of waiting about 25 decisions for a random release, as happened in the record (s112-136). The game diverges before its recorded pit-1 death, which was caused by a random L.
* **pit-1 air**: c0 ep 17 s332 (x 1000, feet 36, falling from a high jump): U→R+B. Mario keeps accelerating right; this is a divergence before pit 1 in call 0 only.
* **stuck, pipes 3/4, start**: 0 changes.

**P2BOTHS** adds:
* c1 ep 24 s309: no hop at all;
* c1 ep 26 s207 (s208 still re-presses → ep 26 still not fixed);
* releases on the ground after A-held landings at the brick group (c0 ep 2 s363, c0 ep 17 s359);
* one air re-press at x 1203 (c1 ep 13 s128).

It is more thorough but has less margin.

**P2RAB (the "keep A near pits" direction)** turns 23 of the network's own releases in the pit-2 run-up into presses. Example: c0 ep 17 s361, an R+B release after an A-held landing, becomes R+A+B. That is exactly the F2 mechanism. I do not recommend pushing A at the pits; the step-1 C1 unit already does this at pit 1 where it helps (the long-jump take-off).

## 5. Expected effect, risks, and what is bad luck

* **Score in call-1 terms (rough).**
  * Pit 2 killed 4 of the 5 games that reached it (ep 3, 6, 24, 26 at 1434-1435).
  * P2BOTH should save about 3 of them (ep 3, 6, 24). Each then meets the Goomba pair at 1510-1560: c1 ep 5 died there at 1518, c0 ep 2 got to 1792. That is worth about +80 … +350 px per saved game, roughly +10 … +30 on the mean.
  * Ep 5 (1518) and ep 17 (1119) also play out differently from an early decision (see 4.3), which adds noise either way.
  * On unseen games the gain scales with how many games reach pit 2 (5 of 30 here).
* **Why it should generalise.**
  * The edit keys on trained visual context: the overhead brick row of the pit-2 run-up (unit 189) and the unit that fires only at the pit edges (37).
  * It acts through a mechanism, not through recorded timings:
    * do not hop or hold A in the far run-up, so A is released when the network's own jump trigger at d < 30 fires;
    * never steer left over a gap.
  * Its sizes come from the activation distributions and the decision gaps, with 2-7× margins.
* **Risks.**
  * (a) Unseen states in the pit-2 run-up where a jump is needed, such as a Goomba on the ground there or Mario on the brick group. None occurred in the 7 recorded approaches: Goombas were overhead or behind.
  * (b) Unit 189 above 20 at G1 in about 40 % of games. Only non-A choices next to the ?-brick row flip, to "keep right".
  * (c) T = 16.5 for unit 37 is only 0.17 above its maximum outside the pits (at the start screen). If it fires there in an unseen game, it only suppresses Left.
  * (d) A take-off at d 33 needs hold ≥ 2 (c1 ep 24 path).
* **Bad luck vs policy.**
  * Random actions decided c1 ep 17 at pit 1 (an L at k1) and contributed to c1 ep 24 and 26 (k1 cuts) and c1 ep 6 (an A pressed in the descent). c0 ep 2 survived pit 1 only because of a random release.
  * The systematic part is the policy: far hops plus re-press in the descent plus A held on the ground (6 of 8 deaths), and Left steering at the pit-2 edge (1 death, and slowing in 2 crossings).
  * The pit-1 deaths after the pipe-4 landing are a coin flip at the landing frame (a_pref +0.03 … +0.71): position-triggered, not edit-able with the available units.
* **Interactions with other areas.**
  * The candidates use only dead units 1 and 2, and leave step 1's E1 (unit 367) and C1 (unit 0) untouched.
  * They change no decision in the round-1 G1, pipe-3/4 or stuck categories (section 4.3).
  * Unit 37's *own* column should not be edited for G1. The G1 area found that `9.weight[R+B, 37] += 0.15 / 0.25` removes 12-16 % of later jump starts, including the pit take-offs, and rejected it. My EDGE unit is a separate copy, silent below 16.5, and pushes only Left down.
* **Pit 1 recommendation.** No pit-specific edit. A future general fix for F2 ("one non-A decision on the ground after an A-held landing, then press") would fix both pit-1 F2 deaths. Their ground runs are 4-8 decisions long, with a_pref so high (+2 … +13.5) that a single release would immediately be followed by a jump. Unit 3 is left free.

## 6. Scripts and outputs

All scripts are in `work/analysis/pits/`. Run them as `cd <packet> && <python> work/analysis/pits/NAME.py ARGS`.

| script | what it does / output |
|---|---|
| `pitlib.py` | shared helpers, pit geometry (from `pit_geometry.json`), action sets |
| `overview.py` | episodes that reach x 950 in both calls |
| `geometry.py` | pit edges from the pictures → `pit_geometry.json` |
| `dump.py CALL EP [XLO XHI]`, `dump_all.py` | per-decision dumps (state, Q, a_pref) → `dumps_000.txt`, `dumps_001.txt` |
| `air_physics.py`, `jump_table.py`, `descent_physics.py` | speed change per action; jump length vs hold (`jumps_all.npz`); fall vs A (inconclusive) |
| `ground_rows.py` | every ground-level decision in the pit run-ups (d, A state, action, a_pref, gap) |
| `approaches.py` | per-approach take-off / hold / release / air actions / landing table → `approaches_out.txt` |
| `qrows.py`, `decomp.py A B CALL:EP:STEP …` | full Q at chosen rows; Q[a] − Q[b] split into unit contributions |
| `unit_zones.py`, `unit_profile_d.py`, `unit_rows.py`, `scan_units.py`, `pit1_contrast.py`, `outside_rows.py` | unit activity by zone and distance, per-row traces, thresholded-copy search over units, local rise/fall contrast, where a unit is high outside the pits |
| `conv_scan.py` | conv features vs pit distance (`conv_feats.npz`) |
| `enemies_pit2.py CALL EP XLO XHI` | moving objects near Mario (re-implementation of the enemies-area detector) → `enemies_pit2_c0.txt`, `enemies_pit2_c1.txt` |
| `c1_at_pit1.py` | step-1 C1 unit activity in the pit-1 run-up |
| `make_cache.py` | exact step-1 Q and all 512 pre-activations for both calls → `cache_000.npz`, `cache_001.npz` |
| `needed_delta.py U T ACTION`, `pre_dist.py U`, `thresholds.py` | push size needed at pivotal rows; pre-activation distributions by zone |
| `cands.py`, `make_cands.py` | candidate definitions; writes and checks the `cand_*.npz` files |
| `replay.py CAND [--npz FILE]`, `first_change.py CAND` | replay on both calls by situation with change lists → `replay_*.txt`; first changed decision per game |
| `show.py`, `zoom.py` | full-frame and zoomed montages with the pit edges → `img/` |

**Pictures checked** (`img/`):

| file | what it shows |
|---|---|
| `c1_ep1_pit1.png` | A held on the ground into pit 1 |
| `c1_ep24_pit2.png`, `z_c1_ep24_pit2.png` | hop, A-held landing at d 33, walk-off |
| `c1_ep26_pit2.png` | Goombas on the brick group and the upper row, hop, A-held landing |
| `c0_ep2_pit2.png` | the successful d-24 take-off; the falling Goomba behind Mario (feet rows 29-30 there are a detector error) |
| `z_c0_ep17_pit2.png` | A-only take-off and Left drift into the far wall |
| `z_c1_ep17_pit1.png` | cut hop, landing on the edge, walk-off |
| `z_c1_ep13_pit1_ok.png` | the regular long jump |
| `c1_ep5_end.png` | beyond pit 2: the Goomba pair |
| `z_c1_ep5_g1.png` | the G1 brick-row state changed by P2OUT |

The state table's `on_ground` flag is often "?" beyond x 1000, so the tables use feet rows 70-74 as "ground level" and check them against the pictures.
