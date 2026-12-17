# Critic 3: adversarial review of step 4 (call 5 = its own play, plus calls 0-4)

Area: `work/analysis/critic3/`. Everything here is offline:
- exact `forward()` arithmetic on the recorded observations of calls 000-005 (my own cache, checked against the
  recordings);
- the state tables `state_000-005.npz`;
- the pair Goomba detector `pairs/goomba.py`;
- perturbed copies of recorded observations (HUD swaps, scene shifts, `?`-block flash transplants).

`mario_tool.py` was never run. Nothing was fitted or searched. No candidate weight file was built (section 6 says why).
Scripts and outputs are listed in section 8.

Step 4 = step 3 (`work/try3.npz`) + two thresholded-copy edits (`work/try4.npz` = `log/steps/04/network.npz`):

| name | units | rule | push |
|---|---|---|---|
| **U12** | 12 | relu(pre227 − 16) | L, L+A, L+B, L+A+B −3.0 per unit ("no braking on/over a tall pipe") |
| **G1R** | 5, 6 | relu(pre122 − 18.5) − relu(pre122 − 20.5) | R+B +5.75 per unit, i.e. 0 below 18.5, capped at 11.5 from 20.5 up (first-Goomba release at A-held landings) |

"Decides" on a row means that removing that edit alone from try4 changes try4's greedy action (non-random rows only).
In call 5 this is what actually happened; in calls 0-4 it is counterfactual.

## 0. Short answer

**Verdict: keep both edits unchanged. Neither should be resized or reverted. No corrected candidate is proposed.**
- I found one systematic side effect: G1R fires at the post-pit-2 pair when Mario arrives slowly, and there it cancels
  step 3's E122 jump.
- It is rare (1 removed jump in 32 recorded pair arrivals) and small: about −2 to −4 on the 30-game mean.
- It cannot be removed within the allowed edit forms without giving up G1R's first-Goomba rescues, which are worth
  about +63 on the mean in call 5.

**Where the +4402 px (30 × 146.7) of call 5 over call 4 came from** (first divergence per game, `q07`):

| source | games | px |
|---|---|---|
| G1R, designed first-Goomba releases | 0, 8, 27 (game 7 unchanged) | **+1888** |
| U12, designed pit-1 fix (first change = first brake on pipe 4) | 1, 5, 12 (+1188); 13 (−4) | **+1184** |
| U12 at the pipe-3 edge, systematic (no-brake speed): game 28 rescued in gap 3-4 | 28 | **+975** |
| chance re-rolls after a U12 change | 4 up (3, 6, 11, 26: +1132), 7 down (4, 9, 10, 16, 17, 18, 24: −777) | **+355** |
| identical games | 2, 14, 15, 19, 20, 21, 22, 23, 25, 29 | 0 |

**(a) U12 works as designed, is robust and is not harmful.**
- **Where it acted in call 5:** 34 decisions, all Left → non-Left: 28 on/over pipe 4 and 6 at the pipe-3 edge. It never
  turned a non-Left action into Left, and never turned a release into an A press.
- **Before pipe 3:** it was active on 53 rows (start-screen hops and first-Goomba jumps) but decided nothing. There
  the greedy action is never Left: on greedy-Left rows before x 736, pre227 is at most 15.19 in all six calls.
- **Pit 1:**
  - Pipe-4 crossings with 2 or more greedy brakes fell from 7/15 to 0/17 (Fisher p = 0.002).
  - All 17 landings were at x 989-1011 at 11-12 px per decision (call 4: 11/15 landings at x ≥ 985).
  - Network-made "brake → short landing → hop → F2" deaths fell from 4/15 to 0/17 (p = 0.038).
  - The two remaining pit-1 deaths both start with a random action, then F2:
    - **game 9**: the network's own take-off on the landing frame (x 996) was cut at k1 by a random L+B. The same random
      L+B occurred at the same step in call 4, where it fell harmlessly on the ground;
    - **game 13**: a random L+A in the last falling decision gave an A-held landing at 1011.
- **Pipe-3 edge:** U12 removed one brake in each of 6 games. All 6 landed faster in the gap 3-4 (9-12 px per decision
  against 7-10) and passed. Game 28, which died there in call 4, was rescued. Gap 3-4 overall: 15/19 → 17/20.
- **Robustness:**
  - Under 3 HUD swaps and 6 camera shifts, 0 of 2734 perturbed pre-pipe-3 Left decisions are removed (94 of the
    observations are pipe-2 air/apex rows), and 0 of 1401 late ones.
  - Its call-5 vetoes survive 94-100% of the perturbations, against 8-39% without it.
  - The `?`-block flash phase cannot affect it: no `?` block is on screen in its zones.

**(b) G1R did exactly what it was built for, with one misfire at the post-pit-2 pair.**
- Games 0, 8 and 27 released A at their A-held landings (x 271-275). They jumped on the next decision at x 279-282,
  with the Goomba 40-41 px ahead, and all three cleared it (`img/c5_g1r_releases.png`).
  - Afterwards: 0 → 699 and 8 → 681 (gap 2-3: falling A presses and F2; game 8 after two random Left actions);
    27 → 1409 (pit 2).
- No take-off was delayed at the first Goomba. No K1-K3 hold was cut. pre122 never exceeds 18.5 at the gap-2-3 Goomba,
  the gap-3-4 pair, the Koopa or the x-1800 pair (zone maxima −5.8 / 16.2 / 15.4 / 12.1).
- **New in call 5: the ramp fired at the post-pit-2 pair** (pre122 24.1 and 26.4; calls 0-4 never exceeded 16.3 there).
  Both cases followed slow, Left-steered arrivals with an A-held landing close to the pair:
  - **game 1, s151, x 1507, its last decision.** A released, Goomba 1 at dc1 = 20 px, speed 6. Step 3's E122 vote
    wanted A (a late jump); G1R turned it into R+B. Recorded ground take-offs at dc1 20-44 passed 9/9, and c4 e3 passed
    from exactly dc1 20 at full speed, with less time to rise. So this jump would probably have passed. **This is the
    one probable step-4 loss in call 5.**
    - A pass would have been worth about +150 … +450 px. With a pass probability of 0.5-0.75, the expected loss is
      about 100-250 px.
    - It happened inside a game that U12 had raised by +384.
  - **game 5, s164, x 1511.** A was held, so no jump was possible on this decision anyway. G1R released it, and on the
    next decision the network chose R+B by itself. Neutral.

**(c) The losses are chance, not systematic harm.** No call-5 death has a step-4 decision in its death chain, except
game 1's last decision (above).

| game | max x c4 → c5 | step-4 divergence | why it died in call 5 |
|---|---|---|---|
| 9 | 1232 → 1129 (−103) | U12 at pipe 4 → fast landing at 996 | random L+B at k1 (same step as in call 4) → F2 |
| 10 | 1794 → 1647 (−147) | U12 at pipe 4 | own L+A hop at 1605 → A-held landing → F2 at the Koopa |
| 18 | 1782 → 1512 (−270) | U12 at the pipe-3 edge (one brake removed) | own early hop at 1466 (dc1 77) into the mid brick, then a late jump at dc1 13 |
| 24 | 1673 → 1435 (−238) | U12 at pipe 4 | random noop at k1 → own falling A press → F2 into pit 2 |
| 4, 13, 16, 17 | −15, −4, −2, −2 | | died at the same stage as in call 4 (Koopa, pit 1, pit 2, pair). Game 13 now dies by a random L+A + F2 instead of brake → hop → F2 |

**(d) Robustness probes** (`q08`, `q09`; section 5)
- **U12:** see (a).
- **G1R:**
  - Its targets release in 75% of HUD variants (0% without the edit).
  - e0's release depends partly on the flash phase, as predicted (one flash transplant gives pre122 18.5-20.0, no
    release).
  - The designed jumps one decision later keep A in 15/15 variants.
  - Pair take-offs (23 rows, incl. every window take-off at dc1 28-44) never reach the ramp (pre122 ≤ 18.56 in 217
    variants; no delay).
  - The pair misfire is robust (released in 18/20 variants), so it will recur in similar unseen states.
  - One first-Goomba take-off right next to the Goomba (c3 e12 s48, x 307) is delayed in 2 of 9 flash variants.

## 1. Data, tools, exactness (`q01_cache.py` → `cache_000..005.npz`, `out_q01_cache.txt`)

**Cache.**
- Valid rows (4 recorded pictures): 13,053 / 3,391 / 3,864 / 2,621 / 4,024 / **4,460** (call 5 has 4,550 rows).
- Contents: try4 pre-activations of all 512 Linear-7 units, plus the exact Q of try3 and try4.
- Conv features are computed once per chunk; Linear 7/9 are applied in torch float32, exactly as in
  `mario_tool.forward`.

**Checks.**
- Q of the network that played each call vs the recorded q: max |dQ| ≤ 5.7e-5, argmax agreement **100%** in all six
  calls.
- try4 hidden = the call-5 recording within 0.031 (float16).
- try3 rebuilt from the try4 pre-activations with units 5, 6 and 12 switched off: max |dQ| ≤ 2.1e-5. So those units
  were dead under try3 on every recorded row.
- try3 + both step-4 terms reproduces try4's greedy on 100% of call-5 rows.

**Zones** (`q00_lib.py`): critic2's zones (START < 200, G1 200-330, RUN1, P2, GAP23 640-736, GAP34 736-898, P4 898-990,
PIT1RUN 990-1104, PIT1, MID, PIT2RUN, PIT2, PAIR 1440-1560), with the late level split into KOOPA 1560-1700,
X1800 1700-1900 and FAR ≥ 1900.

## 2. (a) Unit 12 (U12)

### 2.1 Where it fired and decided (`q02_fire.py` → `out_q02_fire.txt`, `out_q02_list_U12_c5.txt`)

| call | active rows | decided | by zone (decided) | flips among decided rows |
|---|---|---|---|---|
| 0 | 159 | 17 | GAP34 2, P4 15 | all L→non-L; A→noA 5, noA→A 1 (c0 e9 s109, landing frame) |
| 1 | 208 | 23 | GAP34 4, P4 19 | all L→non-L |
| 2 | 240 | 29 | GAP34 6, P4 23 | all L→non-L |
| 3 | 148 | 19 | GAP34 7, P4 12 | all L→non-L |
| 4 | 255 | 33 | GAP34 6, P4 27 | all L→non-L |
| **5** | **265** | **34** | **GAP34 6, P4 28** | **all L→non-L; A→noA 12; noA→A 0; noL→L 0** |

**Active rows that decide nothing (call 5).**
- START 7 and G1 46: start-screen hops at x 106-125 and first-Goomba jumps at x 266-310. The greedy action there is
  RA / A / RAB.
- PIT1RUN 17: the pipe-4 landing frames at x 991-1008, where greedy is RB / U.
- KOOPA 1: e26 s254, x 1681, ascending, greedy U.

**What the 34 call-5 decisions replaced the brake with:**
- RA 9, A 7, RAB 6: A kept, speed kept;
- U 10, noop 1, D 1: A released.

**Where the 12 A releases are:**
- 11 are past the pipe-4 edge (x ≥ 944), at the apex or in the descent, or walking off the pipe top at feet 49;
- 1 is at the pipe-3 edge (e18 s128, x 766, feet 49, walking off the pipe top with A already held).
- None cuts a rising jump. No Down was pressed on the pipe-4 top (x 905-944) in call 5, so there is no bonus-pipe
  entry risk.

**Interference with earlier steps** (`q14_pivots.py`): every pivot of E1, C1, T1, T2, T3, T4/E10 and E4 is kept by
try4 in all six calls. U12 overrides no earlier pivot.

### 2.2 Pit 1 (`q04_pit1.py` → `out_q04_pit1.txt`, `q04_pit1.json`; own copy of `pit1/p04_approaches.py`)

| call | pipe-4 crossings → pit 1 | ≥ 2 greedy brakes | landing x median | landings ≥ 985 | network hops (d > 101) | pit-1 deaths |
|---|---|---|---|---|---|---|
| 3 (no Left at all) | 8 | 0 | 996 | 8 | 0 | 1 (random) |
| 4 (step 3) | 15 | 7 | 987 | 11 | 4 | **4** (1, 5, 12, 13: all brake → short landing → hop → F2) |
| **5 (step 4)** | **17** | **0** | **996** | **17** | **1** (game 9 at d 104) | **2** (9, 13: both random-initiated) |

- In call 5 only one greedy brake survived: game 9, s100, x 914, pre227 15.4. This is one of the "early first brakes"
  below T that the pit1 report listed. Game 9 still landed at 996 at speed 12.
- Fisher one-sided tests (`q10_deaths.py`):

  | comparison, call 4 → call 5 | p |
  |---|---|
  | ≥ 2 brakes, 7/15 → 0/17 | 0.0019 |
  | landings below 985, 4/15 → 0/17 | 0.038 |
  | network-made pit-1 deaths, 4/15 → 0/17 | 0.038 |
  | all pit-1 deaths, 4/15 → 2/17 | 0.27 |

**The two remaining deaths** (`out_q03_pit1_e9_c5.txt`, `out_q03_pit1_e13_c5.txt`, `img/c4c5_e28_pipe3_and_c5e9_pit1.png`
rows 3-4):

| game | chain |
|---|---|
| **9** | U12 vetoed the brakes at s102/s103 → landing at x 996, dx 12 → own take-off on the landing frame (s107, RAB, a_pref +0.16, d 104) → **random L+B at s108 (k1)** cut the jump → own RAB re-press while still rising (s109, +4.51) → A held to the landing at 1066 → F2 (RAB ×5, a_pref up to +8.4) → pit. |
| **13** | U12 vetoed the brakes at s96/s97 → **random L+A at s102 (x 1000, falling)** → A-held landing at 1011 → F2 (RAB/RA ×8, a_pref up to +14.5) → pit. |

- **Game 9.** The random schedule is fixed per decision index. In call 4 the same random L+B came at s108 too, but
  there Mario was on the ground at x 999, after the 3-brake landing at 987, and it did nothing.
- A full jump from x 996 would have landed at about 1150 and crossed: recorded long jumps from x 999-1038 land at
  1134-1175. So game 9's loss is the random cut, not the early take-off.
- A take-off on the landing frame happened in 1 of 17 approaches. That matches the base rate of the pit1 report (1 hop
  in 22 approaches with 0-1 brakes).

**Mechanism verdict.** The upstream chain the edit targets (braking → slow, short landing → coin-flip hop → re-press
→ F2) did not occur once in call 5. What is left at pit 1 is F2 after random actions, which has no handle (round 4,
`landing/REPORT.md`).

### 2.3 The pipe-3 edge and the gap 3-4 (`q11_gap34.py` → `out_q11_gap34.txt`; `img/c4c5_e28_pipe3_and_c5e9_pit1.png` rows 1-2)

| game | U12 decision at the pipe-3 edge | landing x / speed, call 4 → call 5 | gap 3-4, call 4 → call 5 |
|---|---|---|---|
| 3 | s122, x 766: L+A → A | 803 / 7 → 811 / 9 | passed → passed |
| 6 | s138, x 766: L+A → A | 827 / 8 → 818 / 11 | passed → passed |
| 16 | s144, x 776: L+A → RAB | 813 / 9 → 823 / 12 | passed → passed |
| 18 | s128, x 766: L+A → noop | 803 / 7 → 811 / 9 | passed → passed |
| 26 | s158, x 774 (on the ground behind the pipe): L+A → RAB | 784 / 10 → 786 / 12 | passed → passed |
| **28** | s117, x 766: L+A → RAB | **804 / 7, Goomba at dc 12 → 843 / 12** | **died 807 → passed** (reached 1782) |

- Gap 3-4 overall: 15/19 passed in call 4, 17/20 in call 5.
- The three gap-3-4/pipe-4 deaths of call 5 (games 15, 21, 23) are identical games in both calls; step 4 did not touch
  them.
- The pictures show the mechanism:
  - call 4, game 28: the camera stalls while Mario brakes on pipe 3, and he lands right beside the Goomba pair;
  - call 5, game 28: the screen keeps scrolling, and he releases and jumps over the pair.
- This is step 3's own speed mechanism ("no braking behind a tall pipe"), now for the first edge brakes, which pre230
  (step 3's unit 4) did not reach.

### 2.4 Firing outside pipes 3/4 (`out_q02_fire.txt`, `out_q10_deaths.txt` per-zone table)

**Maximum pre227 on rows whose greedy action without U12 is Left, calls 0-5:**

| zone | max pre227 | n |
|---|---|---|
| START | 15.19 (the x-180 early-hop state, the same in every call) | 60 |
| G1 | 14.20 | 14 |
| RUN1 | 14.02 | 594 |
| P2 (pipe-2 apex brakes) | 13.56 | 239 |
| GAP23 | 12.58 | 62 |
| MID | 15.08 | 79 |
| PAIR | 14.34 | 28 |
| KOOPA | 13.20 | 19 |
| X1800 | 11.25 | 8 |

- pre227 exceeds 16 on Left rows only at GAP34 (34 rows) and P4 (127 rows).
- So in the recordings U12 can only act at pipes 3/4. Section 5 shows that perturbations do not change this.

## 3. (b) Units 5/6 (G1R)

### 3.1 Where it fired and decided (`out_q02_fire.txt`, `out_q02_list_G1R_c5.txt`, `q13_margins.py`)

| call | active rows | decided | zones |
|---|---|---|---|
| 0-4 | 24 / 24 / 18 / 19 / 18 | 8 / 8 / 5 / 7 / 4 | G1 only, all A-held F2 holds → R+B |
| **5** | **17** | **6** | **G1 4** (the 3 designed landings + game 7's last decision) and **PAIR 2** (games 1 and 5) |

- pre122 > 18.5 occurs only in G1 (117 rows over calls 0-5) and PAIR (3 rows, all in call 5).
- Zone maxima of pre122:

  | GAP23 | GAP34 | P4 | MID | KOOPA | X1800 |
  |---|---|---|---|---|---|
  | −5.79 | 16.22 | 8.37 | 11.78 | 15.40 | 12.05 |

  So G1R cannot act at the gap-2-3 Goomba, the gap-3-4 pair, the Koopa or the x-1800 pair.

### 3.2 The designed releases (games 0, 8, 27) (`out_q03_g1r_e0e8_c5.txt`, `img/c5_g1r_releases.png`)

| game | release (A-held landing) | needed push / applied | jump on the next decision | needed to block the jump (G1R push 11.5) | outcome |
|---|---|---|---|---|---|
| 0 | s44, x 271, dc1 54 | 10.36 / 11.5 | s45, x 279, dc1 41 (A) | 16.51 | cleared the Goomba; died at 699 in gap 2-3 (own falling press → A-held landing at 663 → F2 → Goomba) |
| 8 | s41, x 275, dc1 50 | 8.42 / 11.5 | s42, x 282, dc1 40 (A) | 13.69 | cleared it; the jump met the brick row's left face at x 307 (as the landing report feared) and Mario climbed onto it; died at 681 in gap 2-3 (random L and random L+B on the pipe-2 top, own L+B, falling press, F2) |
| 27 | s41, x 274 | 6.31 / 11.5 | s42, x 282 (A) | 14.30 | cleared it; died at 1409 in pit 2 (falling presses → A-held landing at 1356 → release → random L at the edge) |

- First-Goomba deaths: 5/30 → 2/30. The remaining two are games 7 and 29: random actions, the same in both calls.
- Game 7: G1R changed only its final decision (s35, RAB → RB, x 300). The pictures are identical and it died at 303 in
  both calls.

### 3.3 The misfire at the post-pit-2 pair (`q05_pair.py`, `q06_late_jumps.py`; `out_q05_pair_c5.txt`, `out_q05_pair_table.txt`, `out_q06_late_jumps.txt`; `img/c5e1_pair_vs_c4e3.png`, `img/zoom_c5e1_pair_vs_c4e3.png`)

**What happened (call 5, network decisions only):**

| game | approach | decisive rows |
|---|---|---|
| 1 | own hop at the pit-2 landing (x 1427, a_pref +5.64) → L at 1463 → L+A at 1474/1484 (braking in the air) → A-held landing at 1491 (s148, A; F2) → R+B release s149 (x 1497, dc1 32) → R+B s150 (x 1501, dc1 26, a_pref −0.37: almost a jump; pre122 16.3, ramp off) | **s151, x 1507, dc1 20, A released, speed 6, pre122 24.1: try3 → A (the E122 jump), try4 → R+B** (needed push 5.30; G1R gives 11.5). It was the last decision; Mario died at 1515. |
| 5 | own hop at the pit-2 landing (x 1438) → L+A at 1474-1495 → A-held landing at 1503 (s162 A, s163 A; F2) | **s164, x 1511, dc1 20, A held, pre122 26.4: try3 → A (held: no jump possible), try4 → R+B** (a release). s165: the network chose R+B by itself (a_pref −16.3 without G1R). Died at 1516. |

**What a jump at dc1 20 is worth.** Every recorded ground take-off at the pair (x 1440-1540, calls 0-5, `out_q06_late_jumps.txt`):

| dc1 at take-off | take-offs | rose | passed |
|---|---|---|---|
| 13-18 | 3 (c5 e18, c4 e17, c5 e11; all at speed 7-12) | 0 | 0 |
| **20** | 1 (c4 e3 s228, speed 12) | 1 | **1** |
| 28-44 | 8 | 8 | 8 |
| 70-108 (early hops) | 7 | 7 | 4 (brick / bonk zone) |

- At dc1 20 and speed 6, game 1 closed on Goomba 1 at about 8.5 px per decision (6 + 2.5). c4 e3 closed at 14.5, so
  game 1 had about 1.7 times as long to rise before reaching the Goomba, and c4 e3 still rose over it.
- The zoomed sheet shows the same geometry, Goomba 1 about 7 columns ahead: c5 e1 s151 and c4 e3 s228.
- So game 1 would probably have cleared the pair. I count it as a probable G1R loss: P(pass) roughly 0.5-0.75. A pass
  would have been worth about +150 … +450 px (the Koopa, the x-1800 pair).

**Why it happened now.** pre122 at the pair, ground rows with a detected Goomba, calls 0-5:

| dc1 | n | median | max |
|---|---|---|---|
| 16-20 | 4 | 12.7 | **26.4** |
| 20-24 | 9 | 6.8 | **24.1** |
| 24-28 | 10 | 5.5 | 16.3 |
| 28-32 | 4 | 8.1 | 17.1 |
| 32-40 | 15 | 4.6 | 22.0 (c5 e5 s165: the detector saw only Goomba 2 there) |

- Every value above 16 comes from call-5 games 1 and 5 (6 rows). Both were slow (dx_prev 1-8) after an A-held landing
  close to the pair.
- At full speed, pre122 stays at or below 15.4 even at dc1 10-16. That is why calls 0-4 never fired here.

**Arithmetic.** At the pair, E122 adds 0.6·pre122 to A, and G1R adds 5.75·clip(pre122 − 18.5, 0, 2) to R+B.
- At pre122 24.1 the net A advantage of the two is +14.5 − 11.5 = +3.0, i.e. G1R removes about 80% of E122's vote.
- This is exactly the designed behaviour at the first Goomba (release once, E122 wins on the next decision). At the
  pair, though, there is no next decision.

**Frequency and expected cost.**
- 2 of 32 recorded pair arrivals (calls 0-5) had pre122 > 18.5 on the ground, and only 1 of them had a removable jump.
- Expected cost: 30 games × P(reach the pair) ≈ 0.4 × 1/32 × P(pass) 0.6-0.75 × 250-450 px ≈ 55-130 px per 30 games,
  i.e. **−2 to −4 on the mean**.
- G1R's first-Goomba gain in call 5 was +1888 px (+63 on the mean).

**Robustness** (`q09`). The misfire survives perturbation:
- e1 s151 is released in 8 of 10 variants, e5 s164 in 10 of 10 (HUD and shifts of ±1/3 … ±1 column);
- 0% are released without G1R.

So it will recur in similar unseen states (slow, close, A released or held).

### 3.4 Take-offs, holds, other Goombas

- **Take-offs with pre122 > 18.5 in call 5: 4.**
  - The three designed jumps: not delayed. Their margins are 2.19 (e8), 2.80 (e27) and 5.01 (e0) above the 11.5 cap.
  - Game 1's pair take-off: removed (section 3.3).
  - In calls 0-4, no recorded take-off reached 18.5 (max 18.36).
- **K1-K3 holds with G1R active:** e14 s33 and e25 s33 (rising at feet 55). They are 26.8 and 27.8 away from a flip.
- **Take-off from a landing frame:** e16 s47 (x 271, pre122 18.94, push 2.51) is 5.59 away from a delay.
- **Pivots** (`q14`):
  - G1R overrides E122 pivots only at the intended first-Goomba F2 holds (calls 0-5) and at the two call-5 pair rows.
  - In both pair rows, try3 without E122 would also choose R+B. The removed action is E122's late pair jump.

## 4. (c) First divergences, call 4 → call 5 (`q07_divergence.py` → `out_q07_divergence.txt`; `q10_deaths.py`; dumps `out_q03_*`)

Both calls share the random start and the random schedule per decision index. So a game is identical up to its first
differing action, which is decided on an identical observation. "Edit" is the step-4 edit that decides that action.

| game | first differing action (step, x, change, edit) | 1st picture diff | max x c4 → c5 | call-5 death | class |
|---|---|---|---|---|---|
| 0 | s44 x 271 gnd A→RB, G1R | s45 | 299 → 699 (+400) | gap 2-3: falling press, A-held landing at 663, Goomba | **designed gain** |
| 1 | s100 x 934 pipe-4 top LA→RA, U12 | s101 | 1131 → 1515 (+384) | pair: own hop, L+A steering, A-held landing at 1491; **G1R removed the dc1-20 jump (s151)** | **designed gain**, minus a probable G1R loss at the pair |
| 3 | s122 x 766 pipe-3 edge LA→A, U12 | s123 | 1794 → 1965 (+171) | x 1965 (new best) | chance re-roll |
| 4 | s134 x 921 LA→RA, U12 | s135 | 1674 → 1659 (−15) | Koopa: own L+A hop at 1607, random L+A while falling at 1634, F2 | chance (died at the Koopa in both calls) |
| 5 | s112 x 915 LA→RA, U12 | s114 | 1122 → 1516 (+394) | pair: own hop, L+A steering, A-held landing at 1503, G1R release (no effect), own R+B | **designed gain** |
| 6 | s138 x 766 LA→A, U12 | s140 | 1234 → 1756 (+522) | x-1800 pair: 5 random actions in its last 12 decisions | chance re-roll |
| 7 | s35 x 300 RAB→RB, G1R (last decision) | none | 303 → 303 | first Goomba (random) | neutral |
| 8 | s41 x 275 gnd A→RB, G1R | s43 | 304 → 681 (+377) | gap 2-3: random L and L+B on the pipe-2 top, own L+B, falling press, F2 | **designed gain** |
| 9 | s102 x 936 LA→RA, U12 | s103 | 1232 → 1129 (−103) | pit 1: take-off on the landing frame (996) cut at k1 by the random L+B that is in both calls → F2 | **chance** |
| 10 | s154 x 946 LA→A, U12 | s156 | 1794 → 1647 (−147) | Koopa: own L+A hop at 1605 → A-held landing at 1643 → F2 (`out_q03_e10_koopa_c5.txt`) | **chance** |
| 11 | s351 x 959 LA→RA, U12 | s353 | 1435 → 1525 (+90) | pair: no reflex (R+B, then A at dc1 18) | chance re-roll |
| 12 | s239 x 946 LA→RAB, U12 | s241 | 1116 → 1526 (+410) | pair: no reflex (R+B, then noop at dc1 25) | **designed gain** |
| 13 | s96 x 928 LA→RAB, U12 | s98 | 1128 → 1124 (−4) | pit 1: random L+A while falling → F2 | neutral: the network's chain was removed, a random chain killed it |
| 16 | s144 x 776 LA→RAB, U12 | s146 | 1435 → 1433 (−2) | pit 2: random L+A at 1265, own take-off one decision late at the edge (1373) | neutral |
| 17 | s116 x 961 LA→U, U12 | s118 | 1527 → 1525 (−2) | pair: no reflex | neutral (the same death) |
| 18 | s128 x 766 LA→noop, U12 | s129 | 1782 → 1512 (−270) | pair: own early RAB hop at 1466 (dc1 77) into the mid brick, late jump at dc1 13 (`out_q03_e18_c4/c5.txt`) | **chance** |
| 24 | s279 x 943 LA→RA, U12 | s281 | 1673 → 1435 (−238) | pit 2: random noop at k1 of the take-off at 1285 → own falling press at 1339 → A-held landing at 1351 → F2 (`out_q03_e24_pit2_c5.txt`) | **chance** |
| 26 | s158 x 774 gnd LA→RAB, U12 | s159 | 1433 → 1782 (+349) | x-1800 pair | chance re-roll |
| 27 | s41 x 274 gnd A→RB, G1R | s42 | 298 → 1409 (+1111) | pit 2: falling presses → A-held landing → random L at the edge | **designed gain** |
| 28 | s117 x 766 LA→RAB, U12 | s118 | 807 → 1782 (+975) | x-1800 pair | **systematic gain** (no-brake speed in gap 3-4) |
| 2, 14, 15, 19, 20, 21, 22, 23, 25, 29 | identical | | unchanged | | |

**Losses.**
- Games 9, 10, 18 and 24 (−758 px together) and 4, 13, 16, 17 (−23 px) diverged at a U12 decision. Each then died by a
  random action and/or the network's own hop + F2, or by its own early jump into the brick.
- Within the last 20 decisions before each call-5 death, the only step-4 decisions are (`out_q10_deaths.txt`):
  - games 9 and 13: the U12 vetoes that produced the intended fast landings (18-20 decisions before death);
  - game 1: G1R's pair misfire, its last decision;
  - game 5: G1R's pair release, with no effect;
  - game 7: G1R on its last decision, with no effect.
- So the eight losses are **chance**.
- The chance re-rolls are balanced, as chance should be: 11 games, +355 px in total (4 up, 7 down).

**Death stages, call 4 → call 5** (`out_k12_stages_4v5.txt`, from `critic2/k12_stages.py`):

| stage | died in call 4 | died in call 5 | call-5 death games |
|---|---|---|---|
| first Goomba | 5/30 | 2/30 | 7, 29: random |
| gap 2-3 | 6/25 | 8/28 | 0, 2, 8, 14, 19, 20, 22, 25 |
| gap 3-4 + pipe 4 | 4/19 | 3/20 | 15, 21, 23: unchanged games |
| pit 1 | 4/15 | 2/17 | 9, 13: random + F2 |
| block group | 2/11 | 0/15 | |
| pit 2 | 3/9 | 3/15 | 16, 24, 27 |
| post-pit-2 pair | 1/6 | 6/12 | 11, 12, 17: no reflex; 18: brick; 1, 5: hop + F2 + G1R |
| Koopa | 2/5 | 2/6 | |
| x-1800 pair | 3/3 | 3/4 | |
| beyond | | 1/1 | 3 at 1965 |

- The pair's death rate rose (one-sided Fisher p = 0.20), because more and slower games now arrive. The pairs report
  established this as a systematic "no reflex" death that step 4 does not address (11/14 died in calls 0-3).

## 5. (d) Robustness probes (`q08_probe_u12.py`, `q09_probe_g1r.py`; outputs `out_q08_*`, `out_q09_*`)

**Perturbations** (as in `critic/REPORT.md` and `critic2/k14_probe.py`):
- 3 HUD swaps: picture rows 0-11 from other recorded observations;
- scene shifts of ±1/3, ±2/3 and ±1 column (rows ≥ 12, the HUD fixed);
- `?`-block flash transplants: static pixels copied from partner observations in other games with identical cameras in
  all 4 frames, outside the HUD, Mario's boxes and the Goomba corner.

At the first Goomba the camera is locked to Mario, so only ±1/3-column shifts are used there.

**U12**

| set | rows | result |
|---|---|---|
| pre-pipe-3 greedy-Left observations, calls 0-5 (incl. 94 pipe-2 air/apex rows) | 416 unique | pre227 max 15.19 original, ≤ 15.98 in any variant; **0 of 2734** Left-greedy variants lose Left |
| greedy-Left observations at x ≥ 990 | 207 unique | max 17.32 (scene +2/3, 2 variants above 16); **0 of 1401** lose Left |
| call-5 U12 decisions, GAP34 (6 rows) | HUD / shift | no-Left kept 94.4% / 100% with U12; 22.2% / 38.9% without |
| call-5 U12 decisions, P4 (28 rows) | HUD / shift | 100% / 97.0% with U12; 8.3% / 33.9% without. Weakest rows: the first brakes (e4 s134 7/9, e5 s112 8/9) |

The flash phase does not apply to U12. Its decision frames show at most x ≈ 650-1150, and the `?` blocks are at
x ≤ 400 and at x ≥ 1248 (late report map).

**G1R** (share of variants with the intended outcome, with G1R / without it)

| set | rows | HUD | flash | shift |
|---|---|---|---|---|
| TARGET: call-5 first-Goomba releases (e0, e8, e27, e7) | 4 | 75% / 0% | 50% / 0% (2 variants) | 50% / 0% |
| NEXT: the designed jumps one decision later (A kept) | 3 | 100% / 100% | (no partner) | 100% / 100% |
| PAIRMIS: the two pair misfires (released) | 2 | 100% / 0% | (no partner) | 83% / 0% |
| TO_G1: first-Goomba take-offs (A kept) | 28 | 100% / 100% | 94.6% / 98.2% | 98.2% / 98.2% |
| TO_PAIR: pair take-offs (A kept) | 23 | 92.8% / 92.8% | 100% / 100% | 76.8% / 76.8% |
| KHOLD: K1-K3 holds at the first Goomba | 14 | 100% / 100% | 100% / 100% | 100% / 100% |

**Per target row:**
- e8 s41: released 6/6;
- e27 s41: 5/6 (one −1/3 shift fails);
- e0 s44: 6/8 (one flash transplant gives pre122 18.5-20.0; this reproduces the landing report's finding that e0's
  release depends on the flash phase);
- e7 s35: 1/6 (pre122 19.9, at the foot of the ramp; game 7 was lost anyway).

**Other G1R findings:**
- **Take-offs:**
  - Pair take-offs never reach the ramp (pre122 ≤ 18.56 in 217 variants). Their misses under shifts are the network's
    own changes, the same with and without G1R.
  - At the first Goomba, the only G1R-caused delay in 196 variants is c3 e12 s48 (x 307): a last-moment take-off next to
    the Goomba (pre122 17.6, up to 21.6 under 2 flash transplants). That game died at 313 anyway.
- **Pair misfire:** released in 18 of 20 variants (section 3.3).

## 6. Recommendation and why no candidate

**Keep U12 as is** (T 16, −3.0 per unit).
- Pit 1: 2+-brake approaches 7/15 → 0/17 (p = 0.002); network-made deaths 4/15 → 0/17 (p = 0.038); landings ≥ 985
  in 17/17.
- Gap 3-4: 6/6 pipe-3-edge games passed, game 28 rescued.
- No misfire, recorded or under perturbation.
- **Size** (`q13`):
  - The needed veto per unit on its call-5 decisions has quartiles 0.10 / 0.24 / 0.38, max 2.85.
  - −2.0 would lose 1 of the 34 decisions (e18 s128, the pipe-3 edge). −4.0 would add 1 (e27 s100, a pipe-3 brake,
    which needs 3.01).
  - There is no reason to change it.

**Keep G1R as is** (T 18.5 / 20.5, cap 11.5).
- 3/3 designed releases led to jumps that cleared the first Goomba: +1888 px, +63 on the mean.
- **Resizing cannot remove the pair misfire.** At the first Goomba the cap must exceed the release needs (6.31 / 8.42 /
  10.36) and stay below the next-decision jump margins (13.69-16.51). Game 1's jump survives only with a cap below 5.30.
- **The thresholds cannot separate the two cases.** The first-Goomba targets have pre122 20.6-24.3, the pair misfires
  24.1 and 26.4.
- **Reverting** would give back +1888 px to save an expected 55-130.

**Why no corrected candidate.** The one systematic side effect has no clean handle within the allowed forms:
- The observation does not show whether A is held: the pair misfire had A released, the targets A held.
- Every Goomba-proximity unit is stronger at the first Goomba. Scenery units that peak at the pair also peak in the
  pit-2 run-up, the block group or after pipe 4 (`pairs/REPORT.md` §0.3).
- A gate built from two units' rows is not a thresholded copy.
- A separate R+B veto at the pair would change the network's default pair approach (R+B). That would be a new pair edit
  with its own risks, not a correction of step 4.

## 7. Residual risks and the next frontier

**Risks to watch**
- **G1R at the pair.**
  - Any slow pair arrival on the ground with the Goomba at dc1 ≤ 23 has pre122 > 18.5. There G1R cancels about 80% of
    E122's late jump.
  - **If a later step changes the pair approach** (e.g. removes the airborne L+A steering at x 1463-1495, or adds a
    jump vote), replay it with G1R in place.
  - Faster arrivals make the misfire rarer. Votes tied to unit 122 lose up to 11.5 against R+B once pre122 > 20.5.
- **G1R and the flash phase.** The release at e0-like landings (pre122 ≈ 23) fails under some `?`-block phases. In
  the probes the three designed targets released in 17 of 20 variants, so expect roughly 3 of 4 such landings to
  release in unseen games.
- **U12.**
  - The early first brakes at x 914-939 with pre227 15.4-16.4 are still not covered (game 9 s100 in call 5; it was
    harmless).
  - It is active, with large vetoes, on the pipe-4 landing frames (x 991-1008). A Left there would be replaced. Only one
    recorded replacement was an A press (c0 e9 s109); there were none in call 5.

**Where call 5 still dies** (frontier, by stage):
- **gap 2-3: 8 of 28 arrivals.** Now the largest killer: F2 with the gap-2-3 Goomba, often after random actions. It
  includes the two first-Goomba rescues.
- **post-pit-2 pair: 6 of 12:**
  - 3 "no reflex" (unit 122 silent until dc1 ≈ 25);
  - 2 hop + L+A steering + F2, with the G1R misfire in one of them;
  - 1 early hop into the mid brick.
- **pit 2: 3 of 15** (a late take-off; random k1 cut + F2; F2 + random L).
- **Koopa: 2 of 6** (own L+A hop + F2).
- **x-1800 pair: 3 of 4.**
- **gap 3-4: 3 of 20** (unchanged games).
- **pit 1: 2 of 17** (random + F2).

## 8. Scripts, outputs, pictures

Run as `cd <packet> && <python> work/analysis/critic3/NAME.py ARGS`.

| script | what it does → output |
|---|---|
| `q00_lib.py` | helpers: nets, zones, `load(call)` (trace + state + cache), step-4 edit terms, `shift_cols` |
| `q01_cache.py [CALLS]` | exact caches for calls 0-5 with checks → `cache_00N.npz`, `out_q01_cache.txt` |
| `q02_fire.py [--list CALL EDIT]` | where U12 / G1R are active and decide, by zone and flip; pre227 / pre122 maxima → `out_q02_fire.txt`, `out_q02_list_*_c5.txt` |
| `q03_dump.py CALL EPS [S0 S1] [--goomba]` | per-decision dumps with try4 / without-U12 / without-G1R / try3 greedy and Goomba distances → `out_q03_*.txt` |
| `q04_pit1.py` | every pipe-4 → pit-1 approach, calls 0-5 (brakes, U12 vetoes, landing, take-offs, F2, randoms) → `out_q04_pit1.txt`, `q04_pit1.json` |
| `q05_pair.py CALL [--table]` | post-pit-2 pair arrivals with step-4 / E122 deciders; pre122 vs dc1 → `out_q05_pair_c4/c5.txt`, `out_q05_pair_table.txt` |
| `q06_late_jumps.py` | every ground take-off at the pair with dc1 and outcome → `out_q06_late_jumps.txt` |
| `q07_divergence.py` | first differing action and picture per game, call 4 → 5, with the deciding edit → `out_q07_divergence.txt` |
| `q08_probe_u12.py` | U12 under HUD swaps and scene shifts: protected Left rows and targets → `out_q08_probe_u12.txt` |
| `q09_probe_g1r.py` | G1R under HUD swaps, flash transplants and shifts: targets, jumps, take-offs, holds, pair misfires → `out_q09_probe_g1r.txt` |
| `q10_deaths.py [N]` | step-4 decisions near each call-5 death; per-zone maxima; Down on pipe 4; Fisher tests → `out_q10_deaths.txt` |
| `q11_gap34.py` | gap-3-4 traversals, calls 4-5 → `out_q11_gap34.txt` |
| `q12_sheets.py NAME SEGS [--scale K] [--crop R0:R1:C0:C1]` | picture sheets → `img/*.png` |
| `q13_margins.py` | needed / applied sizes of both edits, flip margins → `out_q13_margins.txt` |
| `q14_pivots.py` | earlier-step pivots kept by try4, calls 0-5 → `out_q14_pivots.txt` |
| (other area) `critic2/k12_stages.py 4 5` | stage table → `out_k12_stages_4v5.txt` |

**Pictures checked** (`img/`). Top bar: white = the action holds A, grey = Left without A, black = other. The bottom
tick marks Mario's predicted column.

| file | what it shows |
|---|---|
| `c5_g1r_releases.png` | games 0, 8 and 27: the A-held landing, the R+B release (black bar), the A jump one decision later, and Mario rising while the Goomba passes underneath. Game 8 then reaches the brick row's left face. The `?` blocks flash between frames |
| `c5e1_pair_vs_c4e3.png`, `zoom_c5e1_pair_vs_c4e3.png` | call-5 game 1 (L+A steering, A-held landing, slow R+B into the pair at dc1 20) and game 5, against call-4 game 3 (E122 jump at dc1 20, over the pair) and game 18 (jump at dc1 28). Goomba 1 is about 7 columns ahead in both c5 e1 s151 and c4 e3 s228 |
| `c4c5_e28_pipe3_and_c5e9_pit1.png` | game 28, call 4 (pipe-3 brake, stalled camera, landing next to the pair) against call 5 (no brake, release and jump over the pair); game 9 (take-off at the landing frame, random L+B, A-held landing); game 13 (random L+A while falling, A-held landing) |
