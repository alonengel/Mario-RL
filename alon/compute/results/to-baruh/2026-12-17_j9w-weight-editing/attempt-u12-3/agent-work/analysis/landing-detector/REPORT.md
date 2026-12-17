# landing-detector: is there a hand-buildable "just landed" unit?

Analyst: landing-detector. Data: call 000 (13053 rebuilt rows, base.npz) and call 001 (4452 rebuilt rows, try1.npz).
Everything is offline. No game play, no scoring calls, no fitting and no weight search. All scripts and outputs are in
this folder (`s*.py` / `s*.txt`); run them from `<packet>` in numeric order.

## Answer in brief

1. **No usable general landing detector exists among the conv features.** The best signal is one feature,
   **c24(4,2)** (cell rows 32-67 x cols 16-51, i.e. the air just above the ground line at the scroll column). It
   peaks on the LAST airborne decision before a ground touchdown.
   - Combined with the dip of c63 in the same cell, it reaches rank AUC **LAND vs ascent (UP1-4) 0.79 / 0.80**,
     vs late ascent (UP5+) 0.88 / 0.88 and vs settled ground (G3+) 0.83 / 0.90, in call 000 / call 001.
   - The first-ground row (FG) is weaker: 0.67 / 0.67, 0.75 / 0.76 and 0.72 / 0.81.
   - No single feature, and no small set, gets beyond about 0.8 out of sample at the scroll column.
2. **Why it fails.** Mario is a faint 5x5 grey sprite (95-175 on sky 137). At his cell, the conv features are
   dominated by the scenery: pipe lips, hills, bushes.
   - c24(4,2) fires on pipe 1's lip (x 420-438), on the hill at x 795, and constantly at ep 24's x 812 edge.
   - It is silent exactly at the landings that matter. All call-001 pipe-3 base landings have pre-activation
     -1.7 to -4.4, and the ep 6 pit landing has -0.56. The unit fires on 0 of 31 / 0 of 32 first-Goomba-area landings
     (x < 400) in calls 000 / 001 (`s26_firstgoomba.txt`).
3. **The conv output does carry vertical direction.** In a time-reversal probe (same scene, frames reversed), five
   features at cells (2,2)/(3,2)/(2,3) of channels 15, 26 and 54 are about +0.5 to +1.0 SD higher in real LAND/FG
   stacks and -0.5 to -0.7 SD lower in real ascent stacks. Across scenes, however, this signal is swamped: the 5-feature
   sum gives FG vs G3+ AUC 0.63 (call 000) and 0.71 (call 001).
4. **The 67 active units and hand sums of them carry nothing general.**
   - Best LAND/FG-vs-rest AUC in the HIGH regime: 0.56-0.61.
   - The round-1 "stuck" set 349+367+322+432+137 is *higher while standing* than at the landing (MID LAND>G3+ AUC
     0.18 / 0.07). It is a value-drop / near-pipe code, not a landing code.
5. **I built the best candidate anyway (unit LD = hidden unit 116; arrays saved) and evaluated a release column.**
   It is **not recommended**. On call 001 it:
   - releases 16 of 109 A-held landings, and the next decision presses A in only 8 of them;
   - cuts 21 early ascents (k1 12, k2 5, k3 4);
   - changes 12 settled-ground rows;
   - misses every pipe-3 base landing.
6. **The release mechanism itself is sound (oracle).** A perfect LAND unit with the same column at c = 3 would release
   90 of 109 A-held call-001 landings, and the next decision would press A (an immediate jump) in 63. Call-001 landings
   need a twin shift of about 2.5-3 (median A-advantage 2.54, p75 5.07), so a real detector would have to be both
   strong and precise. Nothing in the conv features allows that by hand.

## 1. Definitions and data

**Labels.** I used jump-phase's `labels.npz` and `loc.npz` (call 000). I ported the same locator and labels to
call 001 (`loc001.py`; copied code, nothing imported from other folders):
- registration against the call-000 panorama;
- the same evidence / Viterbi / label rules;
- support levels from the call-000 support map plus call-001 resting runs.

Call-001 physics check: 246 on-ground presses -> 224 UP next (91%; call 000 97.4%), and A held on the ground -> UP in
13 of 1595 (0.8%; call 000 0.25%). The validation montage `m_val001.png` (eps 0, 6, 13, viewed) shows the feet tick
on Mario in every tile: arcs into the pipe-3 base and ep 6's landing and braking before the pit.

**Sets** (per rebuilt row; the label is that of the newest picture):
- TARGET:
  - LAND = DOWN row followed by a GROUND picture, i.e. the last decision before touchdown;
  - FG = first GROUND row after a DOWN row.
- Must not fire:
  - UP1-4 = ascent decisions 1-4 (k = index in the UP run);
  - UP5+;
  - G3+ = GROUND with >= 2 previous GROUND rows.
- Don't care: G2 (second ground row) and DOWNmid (other descent rows).

**Conditions.**
- Position (Mario's screen x m): SC = scroll column, m 100-140 (picture col ~33-46); EDGE = m <= 8; LEFT = 8 < m < 100.
- Support level: GND (feet 68-74) vs ELEV (<= 66: pipe tops, block row).
- Regime: LOW Qmax <= 5, MID 5-50, HIGH > 50.

Call-000 counts (`s1_counts.txt`):

| condition | LAND | FG | G2 | DOWNmid | UP1-4 | UP5+ | G3+ |
|---|---|---|---|---|---|---|---|
| SC-GND (LAND: 74 HIGH / 31 MID / 10 LOW) | 115 | 116 | 92 | 255 | 426 | 220 | 256 |
| SC-ELEV (all HIGH) | 46 | 47 | 42 | 36 | 160 | 33 | 48 |
| LEFT-GND | 59 | 62 | 72 | 65 | 293 | 79 | 880 |
| EDGE (time-out hop loops, 384 of 387 LAND LOW) | 387 | 387 | 368 | 618 | 1486 | 749 | 5374 |
| call 001 SC-GND | 170 | 171 | 128 | 329 | 682 | 317 | 1404 |

**Picture geometry** (median feet row of the 4 stacked pictures, oldest to newest, SC-GND):

| set | feet rows |
|---|---|
| LAND | 49, 54, 59, **66** |
| FG | 54, 59, 66, **72** |
| G2 | 60, 66, 72, 72 |
| G3+ | 72, 72, 72, 72 |
| UP k=1 | 66, 72, 72, 68 |
| UP k=2 | 72, 72, 68, 61 |
| UP k=3 | 72, 68, 61, 54 (the time reverse of FG) |
| UP k=4 | 68, 61, 54, 49 (the time reverse of LAND) |

So the only differences between the target and the ascent are the temporal order and the newest height.

## 2. Conv features (statistics only)

**2.1 Rank AUCs per condition** (`s2_auc.py/.txt`). Each entry is the best feature's minimum AUC over UP1-4, UP5+ and
G3+, for "target higher" (and in brackets for "target lower").

| condition | LAND | FG | LAND+FG | best feature(s) |
|---|---|---|---|---|
| SC-GND | **0.79** (0.71) | 0.72 (0.68) | 0.70 | LAND: c24(4,2) 0.79/0.91/0.81; FG: c51(4,1) 0.73/0.72/0.72 |
| SC-ELEV (n 46/47) | 0.82 (0.81) | 0.80 | 0.81 | c48(1,3) 0.96/0.97/0.82, c4(2,2) 0.93/0.87/0.82, c54(5,4) |
| LEFT-GND | 0.62 | 0.64 | 0.63 | - |
| EDGE-ELEV (one static scene) | 0.88 (0.93) | 0.66 | 0.73 | col-0 cells: Mario's position, not a general code |
| EDGE-GND | 0.71 | 0.79 | 0.65 | - |

- No SC-GND feature reaches 0.8 against all three must-not-fire sets.
- Elevated landings use other cells (rows 0-2), so one unit cannot serve both levels with the same features.

**2.2 Mean maps and the c24(4,2) transient** (`s3_maps.txt`, `s6_eta.txt`, `s7_channel24.txt`). Landing-aligned
average over 85 SC-GND landings, with LAND at offset 0:

| offset | -2 | -1 | LAND | FG | +2 | +3 |
|---|---|---|---|---|---|---|
| c24(4,2) | 0.45 | 0.45 | **1.47** | 0.83 | 0.96 | 0.85 |
| c63(4,2) | 0.66 | 0.82 | **0.30** | **0.38** | 0.61 | 0.88 |

- Take-off-aligned (90 events): c24(4,2) is 0.77 on the press row, 0.98 on UP1 and 0.75 on UP2. It is elevated at
  take-off too, because the newest picture again shows Mario just above the ground (feet 68).
- The direction matters at equal heights: LAND (feet 49->66) gives c24(4,2) 1.4, UP4 (66->49, the same heights
  reversed) gives 0.3. But most of the response comes from the newest-frame sprite position at the bottom of the cell.

**2.3 Within-jump pairs** (`s5_paired.txt`, 49 SC ground-to-ground jumps).
- The most consistent features reach only 0.84-0.89 sign consistency (c6(4,3), c48(4,2), c56(3,3), c63(5,2)).
- Several of them reverse direction unpaired. For example, c6(4,2) is higher at LAND than at UP1 in 80% of jumps, yet
  its mean is lower at LAND than over UP1-4 and G3+, because the scene effect is larger than the landing effect.

**2.4 Time-reversal probe** (`s11_reverse_probe.txt`; a forward pass of the protected conv layers on the reversed
stack, same scene).
- The conv output *does* encode Mario's vertical direction near the ground. Features with real > reversed in LAND/FG and
  real < reversed in UP1-4 (mean difference in SC SD, LAND / FG / UP):

  | feature | LAND | FG | UP |
  |---|---|---|---|
  | c54(3,2) | +0.73 | +0.80 | -0.72 |
  | c15(2,2) | +1.00 | +1.06 | -0.63 |
  | c54(2,2) | +0.87 | +1.04 | -0.52 |
  | c26(2,3) | +0.98 | +1.00 | -0.47 |
  | c15(3,2) | +0.47 | +1.05 | -0.47 |

- The reversal also moves many row-0 / row-6 features in every category, by up to about -4 SD (G3+ too, e.g.
  c8(0,2) -3.95 and c51(0,5) -3.50 SD). That is the scroll direction, not Mario.
- As a detector, D1 = the sum of these five (each divided by its SD) is good against the ascent but poor against
  settled ground:
  - call 000: FG > UP1-4 0.75, > UP5+ 0.95, > G3+ 0.63;
  - call 001: 0.71 / 0.90 / 0.71.
  - It fires on HIGH-regime running rows at x < 400 (29 of 65 G3+ at its p90; `s13_fp_where.txt`).

**2.5 More features do not help out of sample** (`s10_split_check.txt`). I ran one fixed recipe once per half of the
episodes: the top 5 "target higher" and top 5 "target lower" features from half A, at most one per channel,
weighted +-1/SD. On half B it gives LAND>UP1-4 0.77-0.79 and >G3+ 0.77-0.78. The single c24(4,2) gives 0.79-0.80 and
0.78-0.85 on the same halves.

**2.6 What the misses and false alarms look like** (all viewed):
- `m_stack_land_vs_fp.png`: 4-frame stacks with cell (4,2) outlined.
  - The top false alarms are UP1 / G3+ at x 431-434 (eps 28, 21, 6). Pipe 1's lip sits in the cell's lower right, and
    c24(4,2) = 3.2-3.9 there, against 0.3-2.0 on real landings.
  - Another top false alarm is G3+ at x 795 (ep 17), where the hill is in that corner.
- `m_stack001_base_landings.png`: call-001 landings at the pipe-3 base (ep 13 pos 63, ep 23 pos 75). The sprite visibly
  descends through the cell, but the pipe body in the cell's right part sets c63(4,2) = 2.8 and c24(4,2) = 0.2-0.3.
- `m_crop_e8.png`, `m_seq_examples.png`: Mario is a faint sprite. At the first-Goomba landing he comes down in front of
  the white bush.
- Pipe-base zone only (x within 30 px left of 594/722/898; `s21_base_both.txt`): best LAND feature again c24(4,2), at
  0.80 / 0.80 (call 000) and 0.78 / 0.79 (call 001) vs UP1-4 / G3+. Best FG feature about 0.70.

## 3. Existing units (`s9_units.txt`, `s23_unit_sums.txt`)

- **Single units**, by min AUC over the three must-not-fire sets in SC-GND:
  - HIGH: best LAND-higher u335 0.56; best FG-higher u379 0.61, u463 0.60, u335 0.58.
  - MID: running/value units (u280, u267, u480, u79) reach 0.64-0.72. They code the value drop on landing near pipes,
    not the landing itself.
  - SC-ELEV: u343 0.60-0.68.
  - LOW: everything about 0.5-0.66.
- **Hand sums**, fixed in advance (call 000 / call 001, SC-GND, LAND > UP1-4 / > G3+):

  | sum | regime | call 000 | call 001 |
  |---|---|---|---|
  | H1 = 349+367+322+432+137 | HIGH | 0.63 / 0.52 | 0.60 / 0.43 |
  | | MID | 0.44 / **0.18** | 0.39 / **0.07** |
  | H2 = 379+463+335 | HIGH | 0.61 / 0.57 | 0.58 / 0.51 |
  | H3 = 89+181+153+70 | HIGH | 0.36 / 0.39 | 0.31 / 0.34 |

- The stuck units switch on at the landing near tall pipes (round 1) but are higher still while Mario stands at the
  base. Nothing general.

## 4. The hand-assembled unit LD (best candidate; not recommended)

**Construction.** Every rule was applied once (`s18_build_unit.py`, `ld_unit.json`).
- Features: f1 = c24(4,2) (index 1206), f2 = c63(4,2) (index 3117). Both sit in the cell holding Mario's last
  airborne position above the ground at the scroll column. f1 peaks there and f2 dips.
- Weights: +1/SD(f1) = **+1.2778** at index 1206 and -1/SD(f2) = **-1.0538** at index 3117. SDs (0.7826 and 0.9489)
  are taken over the call-000 SC rows. All other entries of the row are 0.
- Bias: **-1.7060** = minus the 90th percentile of w.f over the call-000 SC-GND UP1-4 + G3+ rows. The unit is silent on
  90% of them by construction.
- Unit: **116**, dead in both calls (no unit fires in call 001 that was dead in call 000). Its whole row and bias are
  replaced.
  - Old row: L2 0.61, bias -0.023. Edit size: 7.weight row L2 1.78, 7.bias -1.68, 9.weight column L2 3.69.
- 9.weight column: **+1.1634** on actions 0, 1, 3, 6, 8 (noop, R, R+B, L, L+B) and **-1.1634** on 2, 4, 5, 7, 9
  (the A versions); 0 on down/up.
  - c = 1/median(h) over the firing call-000 SC-GND LAND rows (40 of 115, median h 0.86). A typical firing landing
    therefore loses about 2 Q of A-advantage (HIGH-regime LAND median 1.59).
- Files: `ld_w7_row.npy`, `ld_b7.npy`, `ld_w9_col.npy`, `ld_unit.npz`, and `cand_ld_on_try1.npz` (= work/try1.npz
  plus this unit).
- Exact check with `forward()` on all call-001 rows (`s25_verify_cand.txt`): h_116 matches the offline value to 0.0024,
  Q to 0.0028, argmax agreement 100%, 97 argmax changes.

**Firing** (h > 0, fraction of rows; n in brackets; `s24_table.txt`):

| call, SC-GND | LAND | FG | G2 | DOWNmid | UP1-4 | UP5+ | G3+ |
|---|---|---|---|---|---|---|---|
| 000 HIGH | 0.24 (74) | 0.19 (67) | 0.08 | 0.09 | 0.08 (338) | 0.01 | 0.09 (115) |
| 000 MID | 0.65 (31) | 0.35 (37) | 0.34 | 0.24 | 0.26 (77) | 0.20 | 0.15 (61) |
| 000 LOW | 0.20 (10) | 0.00 (12) | 0.00 | 0.00 | 0.09 (11) | 0.00 | 0.01 (80) |
| 001 HIGH | 0.33 (117) | 0.25 (105) | 0.07 | 0.06 | 0.09 (469) | 0.01 | 0.03 (141) |
| 001 MID | 0.52 (46) | 0.27 (52) | 0.20 | 0.14 | 0.14 (201) | 0.03 | 0.01 (885) |
| 001 LOW | 0.14 (7) | 0.14 (14) | 0.06 | 0.50 (n 2) | 0.00 (12) | - | 0.00 (378) |

- By ascent index (SC-GND), k1 / k2 / k3 / k4: 0.17 / 0.12 / 0.10 / 0.05 (call 000) and 0.20 / 0.10 / 0.07 / 0.04
  (call 001). The unit fires most where a release does the most harm.
- Outside SC, in call 000:
  - EDGE-GND: it fires in 80-98% of all categories, because ep 24's x 812 edge loop has pipe 4 at screen centre and
    c24(4,2) sits at about 4.3 (5.5 SD) there;
  - LEFT-GND G3+: 14%.
- In the pipe-base zone it fires on 11 of 32 (call 000) and 9 of 34 (call 001) ground landings, but on none of the
  call-001 pipe-3 base landings (x 713-724). In the first-Goomba area (x < 400) it fires on 0 of 31 and 0 of 32.

**Release column, offline** (`s19_eval_release.txt`, `s20_timeline001.py`).
- **Call 001** (step-1 network; the relevant one):
  - The unit fires in 350 rows; argmax changes 97 (77 A -> non-A).
  - LAND with A held: 109; released 16.
    - At the next decision (first ground row), A is pressed in 8 of 16. The unit still fires there in 10, which delays
      the press.
    - Released landings are at x 429-503 (pipe 1: eps 6, 19, 23, 27, 28), 564 (eps 17, 20, 24: R+A+B -> up), 803-827,
      954-975 and 1487.
    - **None at the pipe-3 base (x 713-724)**: ep 0 pos 64 pre -1.66, ep 13 pos 63 -4.38, ep 23 pos 75 -4.36. Those
      rows also have A-advantage 5-6, so they would need h of about 2.5 even if the unit fired.
    - The ep 6 pit landing (x 1049, pre -0.56, A-advantage 4.9) is missed too.
  - Ascent cuts (an A-choice turned into non-A on UP rows): k1 12 of 202, k2 5 of 199, k3 4 of 167, k >= 4 0.
  - FG: 3 held-A releases, 5 fresh presses suppressed.
  - G3+: 12 changed (9 held-A releases, 3 suppressed presses).
  - By zone: x 400-560 30 changes (pipe 1), x 780-940 41 (15 of them UP), x 650-780 9, x 940-1200 9.
- **Call 000:** 1997 argmax changes, almost all in ep 24's EDGE-GND loop (1318 G3+ rows; this state no longer occurs
  after step 1) and in LEFT-GND (116).
  - SC-GND only: 19 LAND, 8 FG, 16 UP1-4 and 10 G3+ rows changed.
  - Of the 56 released LAND rows, the next decision presses A in only 9; the unit is still on there in 49.
  - Ascent cuts overall: k1 49, k2 47, k3 43, k4 43 (mostly the edge loop).
- **Verdict.** On call 001, one release costs more than one early-ascent cut, and the target that matters (pipe-3 base,
  pit) is not hit. Do not add this unit. Its threshold and c are not worth tuning: the ranking quality (AUC about 0.8)
  is the limit, not the scaling.

## 5. Upper bound: oracle LAND unit (`s22_oracle.txt`)

h = 1 on exactly the LAND rows, with the LD column shape. "Next press" = the first ground row chooses an A-action
with the unit silent there.

| | A-held landings | A-advantage p25 / p50 / p75 / p90 | released (c = 1.16) | released (c = 3) |
|---|---|---|---|---|
| call 001 | 109 | 1.04 / 2.54 / 5.07 / 7.54 | 51 (next press 28) | 90 (next press 63) |
| call 000 | 477 (LOW-dominated) | median 0.36 | 453 (next press 369) | - |

- Call-001 A-held landings by zone (n / median A-advantage):

  | x | <400 | 400-560 | 560-650 | 650-780 | 780-940 | 940-1200 |
  |---|---|---|---|---|---|---|
  | n / median A-adv | 10 / 1.2 | 26 / 1.0 | 15 / 2.6 | 24 / 3.8 | 16 / 4.9 | 11 / 3.6 |

- So "release at touchdown, press on the first ground decision" would work for most landings. The network's own
  preference on the first ground row is A in 78 of 109.
- It needs a detector that is about 3 Q-units strong on the pipe-3 and pipe-4 landings, and that is silent on ascent
  decisions 1-3, whose A-advantage is often smaller.

## 6. Conclusions for the lead

1. **Do not spend a step on a hand-built landing unit.**
   - The best two-feature unit has LAND AUC about 0.8 in both calls; FG and settled ground are worse.
   - It is driven by scenery (pipe lips, hills) and is blind at the pipe-3 base, where call 001 loses 5 games to A held
     after landing.
   - Its release column cuts more ascents (21) than it frees landings (16) on call 001.
2. **The information exists but is entangled.** Direction-coding conv features exist (2.4), so a precise detector would
   need many features weighted together, i.e. a fitted readout. This agrees with round 1 and the synthesis.
3. **Elevated landings** (pipe tops, block row) show higher single-feature AUCs (0.82, n 46). They use different cells
   (rows 0-2), have small samples, and are not where the A-trap kills.
4. **Fallbacks for the A-trap at the pipe-3 base** must therefore come from situation units, for example the u463/u379
   base-standing codes (synthesis R3), and not from a landing signal.

## Caveats

- **Labels.** They inherit the locator's errors: feet 1-3 rows high on hills; stomps count as landings; a one-frame
  picture lag can shift LAND by one decision. The call-001 labels come from my port and are slightly noisier (press ->
  UP 91% vs 97.4%).
- **Small samples.** SC-ELEV has 46 LAND rows and the base zone 19-33. The AUC standard error is about 0.03-0.05 there.
- **Offline only.** Argmax changes are counted on recorded states. Real games diverge after the first change. Using the
  recorded next row as "the decision after a release" assumes A does not change the descent physics.
- **The time-reversal probe** uses synthetic stacks (reversed recorded frames). It is a diagnostic of the protected
  layers, not part of the unit.
- **Choices made.** Four hand sets (S1, S2, D1, D2; `s12_handsets.txt`, `s17_call001_check.txt`) were fixed before
  evaluation; LD = S2. One threshold rule (p90) and one c rule were applied. No searching.

## Files

- **Shared loader:** `ld_common.py` (calls 000/001: categories, positions, levels, AUC).
- **Call-001 labels:** `loc001.py` -> `loc001.npz`, `labels001.npz`.
- **Statistics:**

  | scripts | what they do |
  |---|---|
  | `s1_counts` | category counts |
  | `s2_auc` | per-feature AUCs by condition |
  | `s3_maps` | channel mean maps |
  | `s4_layer0` | temporal structure of the first conv layer: every filter weights the 4 frames differently |
  | `s5_paired`, `s5b_list` | within-jump pairs |
  | `s6_eta` | event-aligned averages |
  | `s7_channel` | one channel in detail |
  | `s8_feature_rows` | feature distributions, top rows |
  | `s9_units` | single existing units |
  | `s10_split_check` | split-half check |
  | `s11_reverse_probe` | time-reversal probe |
  | `s12_handsets` | the four hand sets |
  | `s13_fp_where` | where the false positives are |
  | `s14_base_zone`, `s21_base_both` | pipe-base zone |
  | `s15_timeline`, `s20_timeline001` | per-decision timelines |
  | `s16_list001` | call-001 landings |
  | `s17_call001_check` | hand sets on call 001 |
  | `s22_oracle` | oracle bound |
  | `s23_unit_sums` | hand sums of existing units |
  | `s24_table` | firing tables |
  | `s26_firstgoomba` | LD firing at the first Goomba and the pipe bases |

- **Unit:** `s18_build_unit.py`, `s19_eval_release.py`, `s25_verify_cand.py`, `ld_unit.npz` / `ld_unit.json`,
  `ld_w7_row.npy`, `ld_b7.npy`, `ld_w9_col.npy`, `cand_ld_on_try1.npz`.
- **Montages (all viewed):** `m_seq_examples.png`, `m_crop_e8.png`, `m_stack_land_vs_fp.png`, `m_val001.png`,
  `m_stack001_base_landings.png`. Tools: `mont.py`, `mont_crop.py`, `mont_stack.py`, and `font.py` (copied).
