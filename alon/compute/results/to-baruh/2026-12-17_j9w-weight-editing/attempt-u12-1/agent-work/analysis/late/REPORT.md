# The late level (x > 1000): what kills Mario beyond pit 1, and is it fixable?

Area: `work/analysis/late/`. Data: calls 000 (baseline) and 001 (step 1 = `work/try1.npz`). Everything is offline:
traces, state tables, exact `forward()` on recorded observations (checked: max |q - recorded| 4.6e-5 on call 1, argmax
agreement 100%). `mario_tool.py` was never run. Nothing was fitted or searched. Scripts are listed in section 9.

## 0. Short answer

1. **Late deaths, both calls (15 deaths beyond x 1000):**

   | cause | deaths | games |
   |---|---|---|
   | F2 (A pressed while falling, Mario lands with A held and cannot jump at the hazard) | 7 | pit 1: c0 e26, c1 e1; pit 2: c1 e3, e6, e24, e26; Goombas at x 1800: c0 e2 (1792) |
   | Goomba on the mid-block group (x 1232-1279) | 5 | c0 e9 (1244), c0 e12 (1231), c1 e9 (1244), c1 e10 (1242), c1 e13 (1242) |
   | steering left in the air or no jump at the edge (with a random action in 2) | 3 | pit 1: c1 e17; pit 2: c0 e17; Goombas after pit 2: c1 e5 (1518) |

2. **The mid-block Goomba.** Right after landing from the pit-1 jump (x 1134-1166), the network jumps again
   (11 of 12 arrivals). What happens next depends only on how long it holds A:
   - **Hold of 3 or more decisions (5 games): all 5 died.** Mario rises to the top of the brick-?-brick group at
     x 1200-1240.
   - **Release at k1 or k2 (6 games): all 6 passed.** Mario stays low and runs on the ground under the group.
   - The Goomba timing is the same in every game. Goomba A appears on the left end of the high brick row when the camera
     reaches x 1025-1033 (Mario at x 1140-1154). It lands on the mid-block group exactly 5 decisions later (12 of 12
     games), when Mario is at x 1198-1214. A Mario who is at the height of the group's top then is hit within
     1-3 decisions, either on the blocks or at their side. A Mario on the ground passes under it.
3. **The pivotal decision is k1 (the first decision after the take-off), and it is a coin flip.**
   - a_pref at k1 is +0.19 to +3.13 in the 5 deaths. In the passes it is -0.85 to -0.33 (5 games released at k1);
     c1 e26 held at k1 (+2.71) and released at k2 (-3.73).
   - The 7 early-take-off k1 observations look the same: same x, same speed, same feet row, same Goomba position.
   - Shifting the whole picture by one column (3 screen px) changes a_pref at k1 by up to 4.8 and flips the decision
     in 6 of these 7 cases. Half a column changes it by up to 2.0 (shift test, section 4.5).
   - The Goomba's own effect at k1 is small and does not point the same way in every game (erasure test, section 4.4).
4. **The network sees the Goomba, but its responses do not help.**
   - At k2 the falling Goomba lowers R+A+B by 3.6-6.1 against R+B. The network then holds A with R+A instead. In the
     air the two have the same effect.
   - On the blocks, the Goomba makes it choose noop instead of a jump (c1 e10 s230).
   - Q stays at 91-117 from the take-off until contact, so the network does not foresee the death.
5. **Game 5 at x 1518 (call 1).**
   - After crossing pit 2, Mario jumped on the landing frame and then steered left in the air: L, LA, (random RA),
     LA, LA.
   - He came down 3-5 px in front of the first of two Goombas walking left in front of the big hill (x ~1535 and
     ~1560). Side contact.
   - The only other game that got there (c0 e2) chose R+B on the ground (a_pref about -4) as the same pair came closer,
     and passed only because a random R+A+B at x 1499 jumped it over them.
   - The network has no jump reflex for these Goombas.
6. **Game 2 at x 1792 (call 0).** This is F2.
   - Mario pressed A while falling at x 1713 (a_pref +2.63) and landed at 1727 holding it.
   - He then ran with R+A+B x4 (a_pref +0.2 to +1.6) into the two Goombas walking left at about 1805-1850.
7. **Is any of it fixable by a principled edit? No small one.**
   - No hidden unit is active at k0 or k1 of the mid-block jump without being as active at the first-Goomba or pit-1
     jumps, where a long hold is essential.
   - The only units specific to this place (399, 421) switch on 1-2 decisions too late.
   - Two exploratory candidates (built, replayed, both **do-not-use**) show the trade-off:
     - a thresholded copy of unit 399 (dead unit 4) leaves every pivotal k1 decision unchanged;
     - removing unit 227's R+A push flips one of the 4 fatal holds, but it also cuts the pit-1 flights in 10 games.
8. **Luck versus flaw.**
   - Mid-block: a systematic hazard (fixed Goomba timing) meets a decision the network makes at random (k1 hold). From
     the policy's point of view that is luck: about 45% death per arrival that jumps.
   - Random actions contributed to 2 of the 5 deaths (c1 e9: L+A+B at k5 re-pressed A just before landing on the
     blocks; c0 e12: a random `up` released A and allowed a late jump). The other 3 are the policy alone.
   - 1518 and 1792 are policy flaws (left steering with no enemy reflex; F2), but they have no clean handle either.

## 1. Data and method

- Call 0: 5 games got beyond x 1000 (2, 9, 12, 17, 26), with 190 late rows. Call 1: 10 games (1, 3, 5, 6, 9, 10, 13, 17,
  24, 26), with 293 late rows.
- In the late level, step 1 changes only 4 recorded greedy decisions in call 0 and 5 in call 1, all at x 952-1034
  (`l20_base_vs_try1.py`). So pooling the late data of both calls is valid.
- **Panorama.** I built a static panorama from both calls' pictures with camera >= 850 (`l02_panorama.py`, `latelib.py`),
  using the cameras of the state tables.
- **Object detector** (`l05_objects.py`). A mean panorama keeps "ghost" Goombas, because they spawn at the same camera
  in every game. So objects are found against a robust **sky map** instead:
  - share of samples within 8 grey levels of the sky value 137, per (row, level x);
  - object pixels = |picture - 137| > 22 on static sky, outside Mario's box;
  - fragments are merged per frame (`l06_tracks.py`).
  - It tracks Goombas on the bricks and in the sky reliably. It misses enemies in front of hills or bushes; there I read
    the pictures, plus the dark Goomba feet on row 72 (`l21_colpos.py`).
- **Erasure** (`l12_erase.py`, `l12_erase_lib.py`): object pixels on static sky are painted with the sky value in all 4
  frames, then Q is recomputed exactly.
  - Checked visually in `img/eraseview_e10.png`, `img/erasezoom_e10s230.png`: Goombas in the sky and on the bricks are
    removed; 1-2 pixel rows of feet at a block edge stay.
  - Goombas in front of the big hill (1518, 1792) cannot be erased this way, so those cases have no erasure test.
- **Hidden activations, pre-activations and Q** of `try1.npz` for all 16,444 valid rows: `l08_cache.py`
  (`cache_000.npz`, `cache_001.npz`).

## 2. Level map beyond x 900 (level x in screen px; 16 px = 1 block; rows = picture rows of the 84x84 picture)

Picture rows: ground top = row 72.8 (feet rows 71-73 when standing); mid-height blocks = rows 51-56 (top surface y 144, feet
row 49-50 when standing on them); high blocks = rows 28-33 (top surface y 80, feet row ~27). Small Mario is 5.6 rows tall.
Extents measured from the panorama (`l03_layout.py`, `l03b_background.py`; images `img/pano_all.png`,
`img/pano_0850.png`, `img/pano_1250.png`, `img/pano_1650.png`), matching the 16-px grid exactly.

| level x | what | notes |
|---|---|---|
| 912-943 | pipe 4 (4 blocks, top row 50) | blocking x 898 |
| 944-1103 | ground | bush 960-1007, small hill 1033-1062 (background) |
| **1104-1135** | **pit 1** (2 blocks) | take-off usually 990-1030; landing 1130-1166 |
| 1136-1375 | ground | small bush 1152-1167 (Mario lands next to it after pit 1) |
| **1232-1279** | **mid-block group**: brick 1232-1247, ? 1248-1263, brick 1264-1279 (rows 51-56) | standing on top = feet row 49-50; underneath there are 3 blocks of space (small Mario runs under it) |
| **1280-1407** | **high brick row**, 8 bricks (rows 28-33) | starts where the mid-block group ends; 2 Goombas spawn on it |
| **1376-1423** | **pit 2** (3 blocks) | under the right end of the high row; take-off has to be under the bricks (a full jump does not reach them) |
| 1424- | ground | bush 1440-1471 |
| 1456-1503 / 1504-1519 | 3 high bricks + a high ? block; a mid-height brick at 1504-1519 | |
| 1545-1606 | big hill (background) | the Goomba pair walks in front of it |
| 1600-1631 | 2 mid-height bricks | |
| 1696-1711 | mid-height ? block | c0 e2 bumped it |
| 1744-1759 | ? block mid-height + ? block high | |
| 1728-1775 / 1801-1827 | bush / small hill (background) | |
| 1792-1807 | mid-height ? block | |
| 1888-1903 | mid-height brick | about x 1907 is the furthest right any recorded picture shows |

**Enemies beyond pit 1 and where they move** (`l24_goomba_timing.py`, `l06_tracks.py`, `l21_colpos.py`; pictures listed in
section 8):

| enemy | first seen | movement | role |
|---|---|---|---|
| **Goomba A** (high row) | at the left end of the high row (x 1270-1283, standing on it, bottom row 28) when the camera reaches **1025-1033**, i.e. Mario at **x 1140-1154** (12/12 games) | walks left, drops off at x ~1265-1270, falls about 4 decisions, **lands on the mid-block group at x 1255-1262 exactly 5 decisions after first sighting (12/12)**; walks left on it at 2.45 px per decision; reaches its left end (1232) 14-16 decisions after first sighting, then drops to the ground and walks left towards pit 1 | killed all 5 Marios who were at the group's height 5-8 decisions after first sighting |
| **Goomba B** (high row) | x 1303-1315, 3-6 decisions after Goomba A | walks left on the high row at about 3 px per decision; drops onto the group about 11-12 decisions later | never involved: Mario is always past |
| **Goomba pair after pit 2** | on the ground at x ~1535 and ~1560 while Mario is at 1450-1510 (in front of the big hill) | walk left at about 2.5 px per decision | killed c1 e5 at 1518; c0 e2 cleared them only thanks to a random jump |
| **Koopa** | x ~1690-1700 while Mario is at 1600-1680 | walks left at about 2.5 px per decision | c0 e2 got past it |
| **Goomba pair at x ~1800** | on the ground at 1826 / 1847 (feet) while Mario is at 1727 | walk left | killed c0 e2 at 1792 |

## 3. Who gets where

| x reached | call 0 | call 1 |
|---|---|---|
| past pit 1 (x > 1136) | 4 (2, 9, 12, 17) | 8 (3, 5, 6, 9, 10, 13, 24, 26) |
| died at the mid-block group (1231-1244) | 2 (9, 12) | 3 (9, 10, 13) |
| died in pit 2 (1410-1435) | 1 (17) | 4 (3, 6, 24, 26) |
| past pit 2 | 1 (2: died at 1792) | 1 (5: died at 1518) |
| died in pit 1 (1119-1125) | 1 (26) | 2 (1, 17) |

## 4. The Goomba on the mid-block group (deaths at 1231-1244)

### 4.1 Every arrival, both calls (`l06_tracks.py`, `l07_jumps_mid.py`; `out_l07_jumps_mid.txt`)

k = decisions after the take-off. a_pref = best A action minus best non-A action (recorded). Feet row = state table.

| game | landing after pit 1 | take-off x (a_pref) | k1 | k2 | k3 | hold | where it went | outcome |
|---|---|---|---|---|---|---|---|---|
| c1 e9 | 1156, A released | 1156 (+4.45) | RA +3.13 | RA +4.84 | RAB +0.16 | 4 | feet 50 on top of the group at x 1227, random L+A+B at k5 so A was held at the landing | **died 1244** |
| c1 e10 | 1166 | 1166 (+5.07) | RA **+0.19** | RA +5.13 | `up` | 3 | landed on the group at 1226; noop, noop (a_pref -2.51, -1.27) | **died 1242** |
| c1 e13 | 1155 | 1155 (+2.33) | RA +2.32 | RA +5.85 | random L | 3 | landed on the group at 1214-1226; RB, noop (-0.11), L+A | **died 1242** |
| c0 e9 | 1156 | 1156 (+4.24) | RA +2.70 | random L+A+B | RAB, RAB | 5 | apex feet 44 above the group at 1226; mid-air side contact at 1238 | **died 1244** |
| c0 e12 | 1152, **A held** (F2); random `up` at 1176 released it | 1187 (+11.49) | RAB +2.14 | RAB +1.24 | RAB +1.14 | 4 | rose along the group's left side (x 1218-1226 stuck, Q fell to 61); Goomba at the corner | **died 1231** |
| c1 e3 | 1160 | 1160 (+5.05) | **RB -0.74** | (RA) | | 1 | apex feet 58; ground at 1232; ran under | passed |
| c1 e5 | 1166 | 1166 (+2.99) | **RB -0.85** | (RA) | | 1 | ground at 1238; under | passed |
| c1 e24 | 1162 | 1162 (+0.57) | **RB -0.33** | (RA) | | 1 | ground at 1234; under | passed |
| c1 e6 | 1151, A held; released at 1175 | 1187 (+6.99) | **RB -0.46** | | | 1 | ground at 1224; under | passed |
| c1 e26 | 1134, A held; random R released it | 1153 (+10.47) | RAB +2.71 | **RB -3.73** | | 2 | apex feet 53 at 1201; ground at 1237, just under the group's corner | passed |
| c0 e2 | 1168 | 1192 (+5.66) | **RB -0.44** | | | 1 | hit the group's left side at feet 58-59 (x 1216-1223), fell, ran under | passed |
| c0 e17 | 1207, A held (F2) | no jump | | | | - | ran under with A held | passed |

- Hold of 3 or more: 5 of 5 died. Release at k1 or k2: 6 of 6 passed. No jump: 1 of 1 passed.
- In the air R+A and R+A+B give the same rise. For example c1 e9 (RA, RA, RAB) and c0 e12 (RAB x3) both have feet rows
  68, 61, 54, 49-50.
- A re-press after a k1 release does not restore the rise. c1 e3 (RB, RA, RAB) peaks at feet 58.
- So the decisive input is A at k1 (and at k2).

### 4.2 Pictures

- `img/c1e10mid.png`: the Goomba drops from the high row while Mario rises; both arrive on the group at s229; contact at
  s230.
- `img/c0e12mid.png`: Mario pressed against the group's left side at the height of its top; the Goomba walks to the corner.
- `img/c1e9.png` and `img/c1e9z.png`: the same as c1 e10, with the random L+A+B at s135.
- `img/c1e3pass.png`: short hop, then Mario on the ground under the group while the Goomba walks on top.
- `img/k1_compare.png`: the 7 k1 observations (4 deaths, 3 passes) look the same. The only visible differences are the
  flash phase of the ? block and pixel-level alignment.

### 4.3 What the network sees (Q)

- Q stays at 91-117 from the take-off until contact. In the last 2 decisions it is c1 e9 107-110, c1 e10 100-108,
  c1 e13 106-110, c0 e9 106-112. The exception is c0 e12, where Q fell to 61-69 while Mario was blocked at the group's
  side.
- When passing under, Q is 107-117.
- The network does not foresee this death.

### 4.4 Enemy erasure test (`l12_erase.py`, `l14_erase_units.py`; `out_l12_erase.txt`, `out_l14_erase_units.txt`)

Values are a_pref, recorded → with the Goomba(s) erased:

| decision | deaths | passes |
|---|---|---|
| k1, a_pref recorded → erased | c1 e9 +3.13 → +2.89; c1 e10 +0.19 → 0.00; c1 e13 +2.32 → +2.10; c0 e9 +2.70 → +2.42 | c1 e3 -0.74 → **+0.26**; c1 e5 -0.85 → -0.25; c1 e24 -0.33 → **+0.53** |
| k2, RAB-RB recorded vs erased | c1 e9 -2.96 vs +0.65; c1 e10 -4.29 vs +1.37; c1 e13 -3.41 vs +0.83 | c1 e3 -2.13 vs +3.94; c1 e5 -0.73 vs +4.84 |
| on the blocks | c1 e10 s230: recorded **noop**, erased **R+A** (+0.45); c1 e13 s130: noop both | |

Erasure limit: a Goomba that touches Mario's box (c1 e13 s131, c1 e9 s137) is mostly left in place, because Mario's box is
never painted (`img/eraseview_e13.png`).

What this shows:
- At k1 the Goomba shifts a_pref by only 0.2-1.0. In two passes it was the push that made the network release (without
  it, e3 and e24 would have held). In the deaths it pushed slightly towards holding.
- At k2 the falling Goomba strongly lowers R+A+B (by 3.6-6.1 against R+B), but R+A stays the top action (R+A minus R+B
  changes by only -1.6 to +1.4). The response is carried by many units: 70 (rises by 5-6.6 and moves preference from RAB
  to RA), 448 (falls to 0), 421, 15 and 227. No single "Goomba" unit carries it.

### 4.5 The k1 decision is decided by pixel alignment (`l19_shift_test.py`; `out_l19_shift_test.txt`)

Every frame of the k1 observation was shifted horizontally by -1, -0.5, +0.5 and +1 picture column (linear interpolation,
edge repeated). a_pref at k1:

| game | -1 | -0.5 | 0 (recorded) | +0.5 | +1 |
|---|---|---|---|---|---|
| c1 e9 (died) | -1.62 | +1.29 | **+3.13** | +1.12 | -0.40 |
| c1 e10 (died) | -2.54 | -0.95 | **+0.19** | +0.53 | -1.27 |
| c1 e13 (died) | +2.95 | +3.81 | **+2.32** | +0.89 | -1.17 |
| c0 e9 (died) | -1.60 | +1.64 | **+2.70** | +0.83 | -1.32 |
| c1 e3 (passed) | +0.46 | -1.56 | **-0.74** | -0.77 | +1.92 |
| c1 e5 (passed) | +0.35 | +0.15 | **-0.85** | -1.17 | -0.41 |
| c1 e24 (passed) | -1.45 | -0.86 | **-0.33** | -0.87 | -0.06 |

- Within ±1 column (±3 screen px), 6 of 7 decisions change sign; ±0.5 column changes a_pref by up to 2.0.
- The recorded games themselves differ by about this much. At k1 the camera is 1052-1053 in the deaths and 1051 in
  the passes, and Mario's screen x is 115-125 against 121-127.
- So whether Mario hops low or high here is, for this network, decided by pixel-level alignment.
- Caveat: a shifted picture is not exactly what a different camera would render. The test measures sensitivity, not a
  replay.

### 4.6 Handles: which units carry it, and why no edit is principled

- **Units specific to this place** (`l09_context_units.py`, `l11_unit_profile.py`, `l13_preact.py`).
  - Unit **399** (column: R+A -0.62, noop and R+B up) is active on 100% of rows at x 1180-1240 (mean 10.3-10.7,
    pre-activation up to 19.4). Elsewhere its maximum is 10.6 (first-Goomba area x 200-330, p50 +3.0).
  - Unit **421** (L+A, L+A+B up; R+A, R+A+B down) is active at x 1180-1240 (mean 9-11), but also while falling into
    pit 2 (x 1380-1500, up to 32.6) and at the start screen.
  - Both are **almost silent at k0 and k1** of the typical take-off (x 1153-1166): activation 0-0.3 for 399 and 0-2.1
    for 421. Their pre-activations there are -4.3..+0.3 (399) and -15..+2 (421). They switch on at k2-k3, when the hop
    height is already decided.
  - A copy of 399 with a threshold low enough to fire at k1 would also fire on the first-Goomba take-off and ascent, where
    a long hold is essential.
- **What differs at k1 between deaths and passes** (`l10_case_units.py`, `l17_decomp.py`; `out_l10_case_units.txt`).
  - Unit **227** (R+A +0.54 over R+B) is 5.0-6.1 in the 4 early-take-off deaths and 0-2.7 in the 4 early-take-off
    passes. In the late take-offs it is 1.5 (c1 e6) and 4.2 (c0 e2), and both released anyway.
  - Units 429 and 15 are higher in the deaths; unit 137 is lower.
  - These are general "early ascent" units. At the first-Goomba and pit-1 jumps their values are equal or larger
    (`l15_unit_k1.py`: unit 429 at k1 p50 35 at the first Goomba vs 25.5 here; unit 15 at k1 p50 19.8 vs 13.6).
- **The take-off decision (k0)** is the usual balance of the big running units (148, 102, 447, 132, ...; `l17_decomp.py`).
  - Only two units are higher on the ground right after the pit-1 landing than anywhere else: 137 (9.1) and 244
    (7.4) (`l23_ground_units.py`).
  - Both are S-family stuck units that promote R+A+B. Each is nearly as high somewhere a jump is needed: 137 is 6.7 in
    the pit-2 run-up, and 244 is 5.7 between pipes 3 and 4.
- **Conclusion.**
  - A "release A early here" edit would need a feature that is on at k0/k1 only in this place. None exists.
  - Building one from conv features would be a detector fitted to these 11 cases, which the rules forbid. And the shift
    test shows that the cases differ only by pixel alignment.
  - A "jump when on top of the group" edit (keyed to unit 399) would also make Mario jump from the ground right next
    to the group's left side (x 1214-1231). That puts him on top of the blocks, which is the fatal state (section 6.3).

### 4.7 Sizes and interactions

- In call 1, 3 of 8 arrivals died here. In call 0, 2 of 4.
- If later steps bring 10-15 games per call past pit 1, expect about 4-6 deaths here per call.
- An avoided death would mostly move max x from about 1242 to pit 2 (about 1434, where 5 of 7 died). That is roughly
  +190..+250 px per game, or **+25..+45 mean score per call** at stake.
- **Interaction with an F2 fix.**
  - 4 of 12 arrivals landed after pit 1 with A held, which blocked or delayed the re-jump: c0 e17 ran under with A held,
    and c1 e6, c1 e26 and c0 e12 jumped later.
  - A fix that releases A before landing would turn those into immediate re-jumps, with a coin flip of about 45% death
    here.
  - It would still be a large net gain overall, because F2 causes 7 of the 15 late deaths.
- **Interaction with step 1.** C1 (unit 0) is 0 at every k1 of these jumps (`out_l10_case_units.txt`), so it does not
  push the fatal holds.
  - Any future edit that pushes A-holding in early ascents in general (for example a 447- or 153-based push) would add
    deaths here.
  - Check with `l30_replay.py` (section 7).

## 5. Game 5 (call 1), death at x 1518

Dump: `l06_tracks.py 1 5 275 330`. Pictures: `img/c1e5end.png`, `img/c1e5endz.png`, `img/c1e5hill.png`.

- **s311-s319.** Pit-2 jump. Take-off at 1345 (R+A+B), then A without right, then L, L in the air, so the jump was slowed.
  He still crossed, coming down at x ~1418-1430.
- **s318.** R+A on the landing frame starts a new jump at once (a_pref +1.69), held 3 decisions, released at s321 (R+B).
- **s322-s327.** In the air: **L** (a_pref -1.23, gap 0.86 over noop), **LA** (+0.72), RA (random), **LA** (+0.27),
  **LA** (+1.62), noop. Forward speed dropped from 12 to 8-9 px per decision.
- **Where the Goombas were.** The pair walked left in front of the big hill (dark feet on row 72: x ~1546-1553 and ~1571
  at s321; ~1534-1545 and ~1559-1570 at s326-s327).
- **Death.** Mario came down at x 1513 (right edge about 1529) with Goomba 1 at about 1532-1548. Side contact, max x 1518.
- **What the network saw.** Q fell from 100 (s321) to 84 (s322) and 74 (s327): it registered something bad, but its
  answer was to steer left.
- **What drives the left choice** (`l17_decomp.py 6 1 ...`): the balance of the big running units 166, 339, 427, 92,
  170, 429, 447. The same units drive the air-steering in the pit-2 death of c0 e17 and the pit-1 death of c1 e17. There
  is no single handle.
- **Counterpart.** c0 e2 met the same pair from the ground.
  - The network chose R+B at x 1463-1499 with a_pref -3.6..-4.2 (no jump).
  - A random R+A+B at x 1499 cleared both Goombas (feet row 72 at x 1528-1555 behind him from s390).
  - Without that random action, the greedy policy would most likely have run into them.
- **Verdict.** Systematic: there is no jump reflex for this pair, and the network adds left-steering in the air. Only 2
  games ever got here, so there is no data to design anything. Not fixable now.

## 6. Other late deaths

### 6.1 Game 2 (call 0), death at x 1792: F2

Pictures `img/c0e2end.png`; dump `l06_tracks.py 0 2 330 420`.

- **s396-s406.** Mario jumped at 1610, bumped the ? block at 1696 and got past the Koopa (object at 1693 → 1643
  walking left). Q fell to 57-63 there.
- **s406.** A random R+A+B jump at 1690.
- **s410.** **A pressed while falling** at x 1713 (feet 62, a_pref +2.63), held at s411. Landing at s412 (x 1727) with
  A held.
- **s412-s415.** R+A+B x4 on the ground (a_pref +1.57, +0.63, +0.20, +1.04), so no jump was possible.
- **s416-s417.** L, then R+B into the two Goombas at about 1803-1828 (dark feet on row 72). Died at 1792.
- If A had been released one decision before landing, the greedy R+A+B at 1727 would have started a running jump with the
  Goombas 100-120 px ahead.

### 6.2 Pits beyond x 1000 (not my question; listed because they are most of the late deaths)

| game | pit | what happened | class |
|---|---|---|---|
| c1 e1 | 1 (1125) | A pressed while falling at x 1019 (a_pref +1.58); landed at 1052 with A held; R+A+B on the ground x5 (a_pref +4..+13) into the pit | F2 |
| c0 e26 | 1 (1122) | same pattern (enemies report) | F2 |
| c1 e17 | 1 (1119) | random L at k1 cut the jump at 1029; then LB, L in the air; on the ground at the edge (x 1096, can jump) the network chose **L** (a_pref -1.26); R+B at 1104 | random + no jump at the edge |
| c1 e3 | 2 (1435) | hop at 1291 released at k1; A re-pressed while falling at 1339 (a_pref +0.95); landed at 1363 with A held; noop, noop at 1375/1387 | F2 |
| c1 e6 | 2 (1434) | random A at 1338, then greedy A, A while falling; landed at 1374 (edge) with A held; R+B | F2 (started at random) |
| c1 e24 | 2 (1435) | A pressed while falling at 1327; landed at 1339 with A held; R+A+B x3 on the ground (a_pref +2.7..+5.3: it "wants" to jump); released at 1375, one decision too late | F2 |
| c1 e26 | 2 (1434) | A pressed while falling at 1312-1336; landed at 1348 with A held; R+A+B x3; noop at 1383 | F2 |
| c0 e17 | 2 (1410) | jump at 1323 with A only (no right), then L, L+A, L+A in the air; fell short | air steering |

So 4 of the 5 pit-2 deaths in my reading are F2: Mario arrives at the edge with A held. That is in addition to the
"noop / A-without-right" choices the lead noted.

### 6.3 Why "jump when on top of the group" is not a fix either

- When Mario lands on the group at x 1214-1226, the Goomba is 12-30 px ahead and closing at about 14 px per decision
  (`l22_mid_rows.txt`).
- A jump on the landing frame would have to clear a 5.6-row Goomba within about 1 decision. Mario is still rising then,
  and touching an enemy while rising kills him. The high row starts at x 1280 just above.
- Survival is uncertain even with the ideal input.
- The same input on the ground at x 1214-1231 (the passes) would put Mario on top of the group, which is the fatal state.

## 7. Candidate edits (exploratory; both **do-not-use**)

Both files are full float32 weight files built on `work/try1.npz`. `check_cands.py` verifies them: same arrays as
`base.npz`, all finite, protected arrays bit-identical. Changed entries versus try1: `cand_mid399rb` has 3136 in
`7.weight`, 1 in `7.bias` and 12 in `9.weight`; `cand_u227ra` has 1 in `9.weight`. Replays use exact `forward()` on all
recorded observations of both calls against try1 (`l30_replay.py`; outputs `replay_cand_mid399rb.txt`,
`replay_cand_u227ra.txt`).

### 7.1 `cand_mid399rb.npz`: dead unit 4 = relu(pre399 - 12), pushes only R+B (+0.5)

Script: `make_cand_mid399rb.py`.

- **Edit:**
  - `7.weight[4,:] = 7.weight[399,:]`
  - `7.bias[4] = 7.bias[399] - 12`
  - `9.weight[:,4] = 0`, then `9.weight[3,4] = 0.5`
- **Threshold and size.**
  - pre399 is at most 10.6 on every recorded row outside x 1150-1250, so t = 12 leaves a margin of 1.4.
  - The size is set by the one fatal late hold it can reach: c0 e12 k2, RAB-RB +1.24 with h4 = 3.7 → needs 0.34; 0.5
    covers it.
- **Replay.**
  - Call 0: 2 changes (0.02%). Call 1: 6 changes (0.18%). All at x 1202-1226.
  - G1, pipe run-ups, stuck states, pit 1 and pit 2: 0 changes.
  - Changes in deaths:
    - c0 e12 k2 R+A+B → R+B, the only fatal hold it reaches;
    - c0 e9 k4 and c1 e13 k4 (apex already reached);
    - c1 e9 s135 and c1 e10 s229 noop → R+B (on or just above the blocks; same death).
  - In two passes (c1 e3 s203-204, c1 e24 s303) it releases an A that the network pressed while falling. That removes
    the "protective" A-held landing under the group, and a jump under the blocks could follow.
  - **All 11 pivotal k1 decisions are unchanged** (the unit is silent there).
- **Verdict.** At best 1 death in 5 (a late take-off). It adds new, untested trajectories under the blocks. Do not use.

### 7.2 `cand_u227ra.npz`: remove unit 227's R+A push

Script: `make_cand_u227.py`.

- **Edit:** `9.weight[2,227] = mean(9.weight[1,227], 9.weight[3,227])`, from 0.5744 to 0.1242.
- **Pivots.**
  - c1 e10 k1 (+0.19 → -1.93) and k2 flip to release.
  - c1 e9, c1 e13 and c0 e9 k1 drop to +0.66, +0.04 and +0.40, but still hold.
- **Collateral.**
  - Call 0: 127 changes (0.97%), 77 A→no-A. Call 1: 173 changes (5.1%), 110 A→no-A.
  - First-Goomba area: 28 changes (13 A→no-A) in each call.
  - **Pit-1 flight:** in call 1, R+A at x 1031-1085 becomes LB, LA or A in 10 games (e1, 3, 5, 6, 9, 10, 13, 17, 24,
    26). That cuts or slows the pit-1 jump.
  - Early-ascent cuts at the start (6) and the brick row (6).
- **Verdict.** It confirms that 227 is a general "hold A with R+A in the air" unit. Do not use.

## 8. Pictures checked (all in `img/`)

| image | content |
|---|---|
| `pano_all.png`, `pano_0850.png`, `pano_1250.png`, `pano_1650.png` | the level panorama with level-x ticks (16 px minor, 64 px labelled) |
| `c1e9.png`, `c1e9z.png` | c1 e9 from the pit-1 jump to the death (zoom) |
| `c1e10mid.png` | c1 e10 |
| `c0e12mid.png` | c0 e12 |
| `c1e3pass.png` | c1 e3, a short hop and the run under the group |
| `k1_compare.png` | the 7 k1 observations |
| `c1e5end.png`, `c1e5endz.png`, `c1e5hill.png` | 1518 |
| `c0e2end.png` | 1792 |
| `resid_c1e9.png` | why a mean panorama fails: ghost Goombas |
| `erase_mid.png`, `eraseview_e10.png`, `eraseview_e13.png`, `erasezoom_e10s230.png` | erasure checks |

## 9. Scripts (run as `cd <packet> && <python> work/analysis/late/NAME.py ARGS`)

| script | what it does |
|---|---|
| `latelib.py` | helpers (load call and state table, tiny digit font, late panorama cache `pano_late.npz`) |
| `l01_overview.py` | late rows per game |
| `l02_panorama.py`, `l03_layout.py`, `l03b_background.py` | panorama images; exact extents of ground, pits, blocks; hills and bushes |
| `l04_frames.py CALL EP FROM TO NAME [COLS SCALE C0 C1]` | labelled frame sheets (step, x, action, feet row, a_pref, Q) |
| `l05_objects.py` | sky map (`skymap.npz`) and object table (`objects_000.npz`, `objects_001.npz`) |
| `l05b_unst.py`, `l05c_resid.py`, `l05d_share.py` | panorama and sky-map diagnostics |
| `l06_tracks.py CALL EP [FROM TO]` | per-decision dump with merged objects |
| `l07_jumps_mid.py` | the 11 mid-block jumps, k1 decomposition |
| `l08_cache.py` | exact q, hidden, pre-activations and features of try1 for both calls (`cache_000.npz`, `cache_001.npz`) |
| `l09_context_units.py`, `l11_unit_profile.py U`, `l13_preact.py U`, `l15_unit_k1.py U`, `l23_ground_units.py` | unit selectivity by region and k; x profiles; pre-activation tails |
| `l10_case_units.py [U,...]` | unit values along the 11 jumps |
| `l12_erase.py`, `l12_erase_lib.py`, `l12b_erase_view.py`, `l12c_erase_zoom.py`, `l14_erase_units.py` | enemy erasure test and checks |
| `l16_left_air.py` | left-steering in the air by x region |
| `l17_decomp.py A B CALL EP STEP ...` | split Q[a]-Q[b] into unit contributions |
| `l18_k1_compare.py`, `l19_shift_test.py` | k1 observations side by side; shift sensitivity |
| `l20_base_vs_try1.py` | step-1 changes in the late level |
| `l21_colpos.py` | dark-pixel (Goomba feet) positions in front of hills |
| `l22_mid_rows.py` | every decision at x 1140-1290 with pre399 and pre421 (`l22_mid_rows.txt`) |
| `l24_goomba_timing.py` | Goomba A and B timing relative to Mario (`out_l24_goomba_timing.txt`) |
| **`l30_replay.py CAND.npz [REF.npz]`** | **late-level replay of any candidate against try1 (or REF)**: changes by situation, early-ascent cuts by take-off region, and about 50 pivotal late decisions (mid-block k1/k2, on-block, 1518, 1792, pit-2 edges) |
| `make_cand_mid399rb.py`, `make_cand_u227.py`, `check_cands.py` | the two exploratory candidates; file checks |

## 10. Recommendations for the lead

1. **Do not spend a step on the late enemies.**
   - The mid-block deaths come from a k1 hold decision that the network makes at random (pixel alignment) against a fixed
     Goomba timing. No unit gives a selective handle at k0/k1.
   - 1518 and 1792 are the general "no enemy reflex" and F2 problems, seen in 1-2 games.
2. **Check the late level whenever a candidate changes early-ascent holding.** Run
   `python work/analysis/late/l30_replay.py <candidate.npz>`.
   - A "hold" push that reaches the mid-block k1 (x 1165-1180, feet 68) will add mid-block deaths.
   - A general "release" push will cut the pit-1 flight.
   - Watch the "pit1 run-up/take-off" and "MID" lines and the pivotal list.
3. **The largest late lever is F2:** 7 of 15 late deaths, including 4 of the 5 pit-2 deaths.
   - An F2 fix would also slightly raise the mid-block risk, because the A-held landing after pit 1 currently keeps 4 of
     12 arrivals from an immediate re-jump.
4. **Plan for some late losses that look like luck:** roughly 45% death per arrival at the mid-block group that jumps.
