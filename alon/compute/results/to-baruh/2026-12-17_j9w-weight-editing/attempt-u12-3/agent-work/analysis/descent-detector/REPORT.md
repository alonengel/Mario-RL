# descent-detector: can a hand-built hidden unit tell DESCENDING from RISING and STANDING?

Analyst: descent-detector. Data: call 000 (phase labels from jump-phase), call 001 (step-1 network `work/try1.npz`).
Everything is offline. I made no scoring calls and played no game. Nothing was fitted, and no weights or thresholds
were searched. All scripts, outputs and PNGs are in this folder; run them from `<packet>` as
`work/analysis/descent-detector/sNN_*.py`. I viewed every PNG named below.

## 0. Answer in brief

1. **No usable descent detector exists in the conv features.** Conditioning on Mario's screen x and height does not
   fix round 1's negative result.
   - Rows near the scroll column (screen x m 100..125, 1996 rows) were split into feet-row bands.
   - In each well-populated band, the best single feature has AUC(DOWN>UP) of 0.71-0.78.
   - No channel stays above 0.68 in every band, and the most selective cell jumps around instead of following Mario.
   - A paired test (DOWN vs UP rows of the same jump at the same height, 329 pairs) gives a best sign consistency of
     only 0.71.
   - For the contrast that matters (late descent / landing vs ascent decisions 1-4), the best feature has AUC 0.70.
2. **Why: the protected conv stack hardly sees Mario's vertical motion.** Synthetic probes (real backgrounds, a real
   Mario sprite, conv layers only) show three things:
   - **Mario is faint.** He changes 3136 features by at most 0.41 of their real p95, on average 0.008.
   - **The newest picture dominates.** Of Mario's total effect, 67% comes from the newest picture and 24% from the
     previous one. The two oldest pictures, which carry the direction cue, contribute 9%.
   - **The direction signal is small and shifting.** DOWN vs UP on an identical background differs by at most about
     0.2-0.5 of p95 (0.20 for the landing contrast), in different features at each height.
3. **I hand-built one detector anyway, to measure the best achievable.**
   - Construction (fixed rule, section 3): unit 3, 12 features, weights +-1/p95, bias at the 97.5th percentile of
     early-ascent rows.
   - HIGH regime: it fires on 7.8% of DOWN rows, 14% of LAND rows, 3.6% of ascent decisions 1-4 and 0.4% of GROUND
     rows.
   - Its AUC for late descent vs early ascent is 0.75 (near-scroll). No threshold makes it usable: letting 10% of
     early-ascent rows through still catches only 34-38% of late descents.
4. **The W9 column (c = 3.86, twin +c / A-action -c) must not be used.**
   - Call 000: it flips 14/274 HIGH DOWN A-choices and 9/69 LAND, with 2/500 early-UP flips and 21 non-twin changes.
   - Call 001: it changes 297 rows, 249 of them at tall-pipe bases. There the unit sees the pipe face and fires, and
     225 rows turn step 1's R+A+B push into **L**, a retreat (ep 6 at x 898 over steps 249-348, ep 7 at x 594 over
     steps 70-171).
   - In 6 airborne 'up' rows before pipe 2 it also makes Mario move left.
5. **Lessons for any release-while-falling edit:**
   - Do not raise the L / L+B twins. L is the best non-A action at the pipe bases (197 of 285 rows) and in some air rows.
   - Expect any "Mario's cells near the scroll column" reader to fire on pipe-base scenes as well.

## 1. Height-conditioned AUCs near the scroll column (task step 1)

**Setup.**
- Rebuilt call-000 rows; phase labels and Mario location from jump-phase (`labels.npz`, `loc.npz`).
- m is in screen pixels (picture column = m·84/256). Steady scrolling puts m at 112-118 (1602 rows); I used 100..125.
- Mario's sprite covers picture columns ~37.7-43, i.e. grid cols 1-4, best centred in col 3 (picture cols 24-59).
- Only 17 of the 64 conv channels ever fire: 2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63
  (`s3_conv1.txt`).

**1.1 Per-band best features** (`s2_band_auc.py/.txt`; rank AUC, ties averaged; f = c·49 + r·7 + k)

| feet band | D / U / G | best AUC(D>U) | worst | best AUC(D>G) | worst |
|---|---|---|---|---|---|
| 16-31 | 17 / 42 / 0 | 0.903 (c15,r2,k3) | 0.130 | - | - |
| 32-39 | 31 / 57 / 0 | 0.911 (c40,r2,k4) | 0.115 | - | - |
| 40-47 | 83 / 241 / 6 | 0.744 (c38,r2,k1) | 0.212 | - | - |
| 48-55 | 120 / 215 / 101 | 0.778 (c51,r4,k3) | 0.243 | 0.846 (c53,r2,k3) | 0.126 |
| 56-63 | 139 / 159 / 42 | 0.712 (c53,r1,k4) | 0.279 | 0.975 (c25,r0,k3) | 0.044 |
| 64-71 | 122 / 124 / 98 | 0.713 (c46,r5,k2) | 0.272 | 0.791 (c40,r6,k3) | 0.251 |
| 72+ | 11 / 0 / 374 | - | - | 0.993 (c48,r0,k0) | 0.024 |
| pooled near-scroll | 523 / 838 / 621 | 0.661 | 0.309 | 0.754 | 0.259 |

- **Small top bands.** The ~0.9 values come from 17 and 31 DOWN rows; with 3136 features the null SD of one AUC is
  about 0.08, so these maxima are inflated by chance and place.
- **Extreme D-vs-G values are scenery.** In bands 56-63 and 72+ the best features sit in grid row 0 (the top of the
  screen, not Mario). The GROUND rows there are pipe tops, and the 11 "DOWN" rows at 72+ are pit falls.

**1.2 Channel consistency across bands** (bands with >= 10 D and U rows; score = the worst band's best-cell AUC)

| ch | direction | score | best cell (r,k) per band 16-31 / 32-39 / 40-47 / 48-55 / 56-63 / 64-71 |
|---|---|---|---|
| 53 | U>D | 0.675 | (6,1) (6,2) (6,2) (5,0) (3,3) (6,3) |
| 24 | D>U | 0.673 | (6,3) (6,4) (3,0) (3,0) (1,1) (4,3) |
| 46 | D>U | 0.663 | (3,3) (3,4) (2,3) (1,4) (0,5) (5,2) |
| 8 | D>U | 0.663 | (1,2) (1,4) (3,3) (3,4) (0,5) (0,5) |

If a channel coded Mario's direction, its best cell row would rise from about 1 to 6 with the band. None does.

**1.3 Mario-relative cells and position-invariant sums** (`s4_mario_rel.txt`). I indexed each row's feature by Mario's
own cell row rM (nearest cell centre to his body centre) plus an offset dr, and pooled over heights.
- **Mario-relative cells.** The best is ch 53 at dr = -3, k = 4, with AUC 0.704. That cell is three rows above Mario,
  i.e. background.
- **Trail pattern in ch 56.** It has 0.618 at dr = -2 and 0.359 at dr = +1: more activity above Mario when falling,
  below him when rising. This fits the physics but is weak.
- **Column sums** over all rows of grid cols 2+3 (invariant to height):
  - pooled AUC is 0.39-0.57;
  - the sign flips between bands, e.g. ch 2 goes 0.09 (band 32-39) to 0.62 (band 64-71), and ch 51 goes 0.16 to 0.68.

**1.4 Paired within-jump test** (`s6_paired.txt`).
- 604 jumps give 329 DOWN/UP pairs from 30 episodes (same jump, feet within 3 rows, near scroll).
- Best P(F_down > F_up) is 0.711, for f3099 (c63,r1,k5) at the top right of the grid. This is most likely the
  DOWN row coming later in the jump (more scroll, HUD changes), not Mario.
- Per channel, the best cell reaches 0.60-0.71.
- The last DOWN row vs the following GROUND row (141 pairs) reaches 0.80 (c40,r6,k3). That signal is Mario reaching
  the ground row, not his direction.

**1.5 The contrast that matters** (`s11_landing_zone.txt`). Near scroll:
- groups: late DOWN (feet >= 58; 258 rows, 119 of them LAND); early UP = ascent decisions 1-4 (585 rows; median feet
  68 / 61 / 54 / 49); GROUND on the main ground (455 rows);
- best AUC(late D > early U) is 0.701 (c53,r1,k4), or 0.703 inverse (c25,r5,k2);
- best AUC(late D > G) is 0.818;
- **no feature reaches 0.70 against both early UP and GROUND.**

Over all rows with m > 0 the figures are 0.683 and 0.755.

## 2. Why: what the conv stack sees of Mario

**2.1 First conv layer** (`s3_conv1.txt`, `conv1_filters.png`, viewed). The 32 filters look noisy, but their
per-frame weight sums carry clear temporal structure.
- **Newest picture strongly negative:**
  - f9 has sums +1.5 / +0.3 / -1.4 / -7.3 (oldest first);
  - f20 has +2.2 / +0.8 / 0.0 / -7.8;
  - f23 and f28 have -6.1 and -6.3 on the newest picture;
  - f3 and f13 are similar.
- **Oldest picture negative, newest positive:** f1 (-6.7 ... +1.3), f22 (-3.7 ... +3.6), f24 (-5.2 ... +0.6).
- **Newest vs oldest kernels anti-correlated (r < -0.3):** f3, f12 (-0.71), f15, f18, f21, f24.
- **Static share is low.** The frame-mean ("static") part holds only 17-72% of each filter's energy.

So layer 1 does compute temporal differences. Most of that is spent on the scrolling scene, as the probes below show.

**2.2 Probe method** (`s7`-`s13`).
- **Sprite.** Mario's jump-pose template is the median of 36 real sky patches minus the panorama background. It is
  about 6x5 pixels, -40..+18 grey levels against sky 137 (`sprite_examples.png`).
- **Backgrounds.** I used the jump-phase panorama at each real frame's scroll, with HUD rows taken from the real
  frames.
- **Realism check.** Synthetic rebuilds of 120 real UP/DOWN rows match the real features with median correlation
  0.985 (p10 0.949). The synthetic Mario effect correlates 0.60 with the real "picture minus no-Mario background"
  effect.

**2.3 Results.**
- **Mario is nearly invisible to the features** (`s8_probe.txt`). Pasting a static Mario changes a feature by at
  most 0.41 of its real p95. Only 70 of 3136 features change by more than 0.10, and the mean change (0.008) is below
  the background-model error (0.014).
- **Direction barely registers.** Same background, same newest position, DOWN vs UP trail: the largest mean effect
  over heights is +0.11 of p95 (c56,r1,k2, consistency 0.71).
- **Per-height effects are consistent but small, and in different features at each height.** Examples:
  - y 36: c25,r3,k3 +0.26 (consistency 0.98);
  - y 54: c48,r3,k2 +0.23 (0.96) and c6,r3,k3 +0.15 (1.00);
  - y 60: c25,r6,k3 +0.17 (0.96).
- **The newest picture dominates** (`s12_temporal_probe.txt`). With Mario pasted into one picture only, the total
  |effect| is 1.1 / 2.6 / 9.3 / 26.1 for oldest -> newest. Every channel's newest-picture share is 0.58-0.79; none
  weights the past over the present. Only ch 25 is opponent (newest Mario excites it, previous Mario suppresses it).
- **The landing probe is small too** (`s13_landing_probe.txt`; 200 backgrounds). Late-descent trajectories vs ascent
  decisions 1-4 differ by at most 0.20 of p95; 24 features exceed 0.10.
- **Probe features transfer to real data only weakly** (`s9_realism.txt`). The probe's top-6 features per height
  give real within-band AUCs of 0.41 / 0.57 / 0.61 / 0.71 / 0.51 / 0.78 / 0.62.
- **The maps confirm it** (`probe_maps.png`, viewed). The right panel shows the "Mario effect" moving with his height:
  - ch 2, 6, 38, 48, 51, 56 are excited by Mario;
  - ch 8, 15, 25, 26, 40, 46, 54 are suppressed by him.

  The left panel (DOWN - UP) is faint and changes sign from height to height, except ch 56's weak "more above Mario
  when falling" pattern.

**Interpretation.** The direction cue would have to come from where the older Mario copies are relative to the newest
one. Those copies are mostly lost by layer 3: Mario moves 5-7 rows per decision, less than one 8-row cell stride,
inside 36-row receptive fields that the background dominates. A linear unit over at most ~20 features cannot recover
a cue that small.

## 3. The hand-built detector (unit 3): the best achievable, not a recommendation

**Construction** (`s15_build.py`; rule fixed before evaluation, applied once):
1. **Candidate cells:** grid rows 2-6, cols 1-4.
2. **Sign:** taken from the causal landing probe (late descent minus early ascent).
3. **Filter:** keep a feature if the probe sign is consistent on >= 85% of backgrounds vs early UP and >= 60% vs
   ground, and the real near-scroll AUCs in that direction are >= 0.55 (vs early UP) and >= 0.50 (vs GROUND).
4. **Cap:** at most 20 features, ordered by real AUC.
5. **Weights:** sign / p95.
6. **Bias:** minus the 97.5th percentile of the weighted sum over early-UP rows (ascent 1-4, m > 0).

Twelve features passed:
- **Positive weight:** c56 (r5,k2) and (r4,k3); c53 (r4,k4) and (r3,k4); c24 (r4,k2); c8 (r6,k3).
- **Negative weight:** c8 (r4,k3); c2 (r3,k4) and (r4,k4); c46 (r6,k2); c56 (r5,k1); c53 (r2,k1).

Bias = -2.7009. `det_info.txt` lists them with their statistics.

Unit 3 was dead in both calls and has the smallest W7 row norm (0.577) of the 445 dead units. Its old row, bias and
W9 column are replaced. Saved arrays (float32):
- `det_w7row.npy` (3136): the new `7.weight[3]`, 12 nonzero entries;
- `det_b7.npy`: the new `7.bias[3]`;
- `det_w9col.npy` (12): the new `9.weight[:,3]`.

**Offline separation, call 000, exact float32 conv features** (`s16_eval_det.txt`; float16 cache differs by <= 0.002).
Firing rate / mean activation:

| | GROUND | UP | DOWN | LAND |
|---|---|---|---|---|
| HIGH (Qmax > 20) | 0.4% / 0.001 (759) | 2.7% / 0.012 (977) | 7.8% / 0.060 (541) | 14.0% / 0.137 (172) |
| LOW (Qmax <= 20) | 0.3% / 0.001 (7106) | 0.2% / 0.001 (2522) | 0.4% / 0.005 (1132) | 1.1% / 0.014 (445) |

- **By feet band** (m > 0): it fires mainly when feet are 56-71. DOWN 6.6% / 15.3% and LAND 18.8% / 14.7% in bands
  56-63 / 64-71, against UP 4.1% / 5.8% there. Feet 40-55: DOWN <= 0.7%, UP <= 0.2%. Feet 16-39: DOWN 6.2% (of 65),
  UP 1.5%.
- **By screen x:** silent at the left edge (m = 0: 0 of 8451 rows); at the scroll column DOWN 8.6%, UP 3.2%.
- **Ascent decisions 1-4** (m > 0): 2.0 / 4.0 / 2.0 / 1.8%; HIGH 3.0 / 5.9 / 2.3 / 3.0%; overall HIGH 3.6% (of 693).
  Decisions 6-8: 0%.
- **Descent decisions 1-5:** 2.3 / 2.6 / 5.8 / 21.7 / 19.2%. It only sees the last part of a fall.
- **Activation when firing (HIGH):** DOWN median 0.52 (p75 1.11); LAND 0.83 (p75 1.50); UP 0.32.
- **Pre-activation AUC** (near scroll | m > 0):

  | contrast | near scroll | m > 0 |
  |---|---|---|
  | DOWN vs UP | 0.678 | 0.625 |
  | DOWN vs GROUND | 0.691 | 0.612 |
  | late DOWN vs early UP | 0.753 | 0.692 |
  | LAND vs early UP | 0.664 | 0.585 |
  | late DOWN vs GROUND | 0.797 | 0.696 |

  Per band (near scroll), DOWN vs UP is 0.59 / 0.54 / 0.64 / 0.70 / 0.75.

**Every threshold, descriptively** (`s20_roc.txt`; near scroll; share of each group above the threshold that lets x% of
early-UP rows through):

| early UP let through | late DOWN | LAND | all DOWN | GROUND |
|---|---|---|---|---|
| 2.5% | 9.7% | 11.9% | 5.4% | 0.6% |
| 10% | 34% | 38% | 21% | 7.7% |
| 20% | 57% | 54% | 41% | 14% |

The best single feature (c25,r5,k2, mostly zeros) catches nothing below 10%. Combining 12 features beats one
feature, but stays far from what is needed: most landings caught with about 0 early-ascent firing.

## 4. W9 column and offline effect (task step 3)

**Column.** +c on the twins 1, 3, 0, 6, 8 and -c on the A-actions 2, 4, 5, 7, 9; 0 on down and up.
- I chose c = 4.0 / (2 x 0.518) = 3.861. Here 0.518 is the median activation of firing HIGH DOWN rows, so such a row
  loses 4.0 of A-advantage (the HIGH DOWN p75; the median is 2.0).
- The small activations force a large c. Scaling the W7 row by k and c by 1/k is equivalent.
- `cand_det_NOT_RECOMMENDED.npz` = try1 + unit 3. Against try1 it changes 3136 + 1 + 12 entries (L2: 7.weight 1.43,
  7.bias 2.69, 9.weight 12.23).

**Call 000** (exact hidden from `low-regime/hidden_exact.npz`, W9/b9 of try1, plus unit 3; `s17_w9_eval.txt`). The
unit fires in 102 rows and changes 40 greedy actions: 19 A->twin and 21 others.

| A-choices flipped to the twin | DOWN | LAND | UP | UP asc 1-4 | GROUND |
|---|---|---|---|---|---|
| HIGH | 14/274 (5%) | 9/69 (13%) | 2/672 | 2/500 | 1/317 |
| LOW | 1/1129 | 1/444 | 0/2520 | 0/1708 | 1/7101 |

- **Oracle for comparison** (round 1, ±1 on exactly the DOWN rows): 59% of HIGH DOWN A-choices flip.
- **Non-twin changes (21; `s21_checks.py`):**
  - in DOWN rows: up -> L (5), up -> noop (5), R+A+B -> up (3, near-ties at h3 0.08), A -> L+B (1, ep 28 x 429);
  - in UP rows: L+A+B -> L (2, LOW regime), up -> R+B (2), and R+A+B -> R at the ep 5 x 423 take-off (a fresh press
    removed);
  - in GROUND rows: R+A+B -> L (ep 12 x 434) and L+A+B -> L (1).

**Call 001** (exact forward with try1, matching the record to 4.6e-5 with argmax 100%, plus unit 3). The unit fires in
398 rows and changes 297: 49 A->twin and 248 others.
- **Pipe bases: 249 changes.** These are rows within 6 px of x 594, 722 or 898; 225 of them become R+A+B -> L:
  - ep 6 at x 898, steps 249-348;
  - ep 7 at x 594, steps 70-171;
  - ep 16 at x 898; ep 8 at x 718-721 and 897-898; ep 11 at x 897-898.
- **Why L wins there.** In the 285 pipe-base rows where unit 3 fires (18.2% of pipe-base rows, vs 3.9% of other
  rows), try1's best non-A action is L in 197, R+B in 50 and up in 37. R+A+B leads it by a median 7.1. The column
  shrinks that gap by 2c·h, which is 10 at h = 1.29. The unit reads Mario's cells next to a tall pipe face, a scene
  that call 000 rarely had at the scroll column (there Mario retreated to m = 0).
- **Visual spot-check** (`spot001.png`, `spot001_A.png`, `spot001_C.png`, `spot001_new.png`, viewed; close-ups of all 4
  input pictures). 22 of the 297 changed rows are identical to call-000 rows (same episode, step, x and Q). Call 000
  labels them DOWN 19, UP 2, GROUND 1.
  - **Twin flips away from pipe bases (26, 16 inspected):**
    - 8 are call-000 rows labelled DOWN: E3 S45, E6 S69, E9 S117, E19 S58, E21 S69/119, E23 S49/50.
    - E0 S68 and E15 S127 are clear new descents.
    - E6 S233/234, E16 S104 and E26 S154 are Goomba stomps on the hill at x 820-828 (score pop-ups visible); their
      direction is unclear.
    - E9 S93 is a rise (UP in call 000).
    - E5 S72 is the first ground row after a landing (GROUND in call 000); its next row, the take-off, also changes
      (R+A+B -> R).
  - **'up' -> other (11):** 6 become L in the air at x 502-568, the approach to pipe 2. Five of them are call-000 rows
    labelled DOWN; E16 S75 is new and also descending.
  - **Pipe-base rows** (`spot001.png`, rows B): Mario stands against pipe 4 or pipe 2.

## 5. Conclusions for the lead

1. **Drop the general "release A while falling" W7 unit.** The protected conv layers encode Mario's vertical direction
   too weakly and too height-specifically for an interpretable <= 20-feature unit. The best hand-built unit catches
   about 10% of landings at 2.5% early-ascent leakage. The mechanism (section 2) is fixed by the frozen layers, not by
   my feature choice.
2. **Any edit that releases A must not raise L / L+B.** Wherever L is the runner-up to R+A+B (pipe bases after step 1,
   some in-air rows before pipe 2), adding +c to all twins produces retreats. A release edit should only subtract from
   the A-actions, or only add to R+B. It also needs a gate against pipe-base scenes.
3. **The detector's precision on airborne rows is decent; its recall and generalization are not.** Of 16 inspected
   firing rows away from pipes, 10 are clear late descents, 4 are Goomba stomps, 1 is a rise and 1 is a first ground
   row. So the failure is mostly missing descents and firing on new scenes, not misreading the air. If the lead ever wants a narrow, place-specific release (e.g. landing
   before pipe 3), a unit like this would need a scene gate. That would be a situation-specific lever like u122 /
   u349 / u367, not a general detector.

## 6. Caveats

- **Labels.** Phase labels come from the jump-phase locator: about 95% fully right, feet sometimes 1-3 rows high on
  hills, and a one-frame picture lag. The call-001 checks are visual only (no labels).
- **Sample sizes.** The top bands (feet < 40) hold only 17-31 DOWN rows near scroll. The paired test has 329 pairs.
- **Probe fidelity.** The probe uses one median sprite on panorama backgrounds. Its error (0.014 of p95 per feature)
  exceeds Mario's own effect (0.008), so it is good for direction of effects, not for fine magnitudes.
- **The feature-selection rule used call-000 real AUCs.** The call-000 separation figures in section 3 are therefore
  optimistic. Call 001 is the out-of-sample check, and there the unit fails.
- **Offline only.** Argmax changes on recorded states are not score predictions; games diverge after the first change.

## 7. Files (this folder)

- **Library:** `auclib.py` (loaders, vectorized tie-aware AUC), `probelib.py` (conv-only forward, sprite pasting,
  panorama backgrounds), `font.py` (copy of the synthesis font).
- **Scripts and outputs:**

  | script | what it does | output |
  |---|---|---|
  | `s0_inspect.py`, `s1_counts.py` | data layout; row counts by phase, screen x and band | |
  | `s2_band_auc.py` | per-band feature AUCs | `.txt`, `band_auc.npz` |
  | `s3_conv1.py` | conv1 temporal structure | `.txt`, `conv1_filters.png` |
  | `s4_mario_rel.py` | Mario-relative cells, column sums | `.txt` |
  | `s5_stacks.py` | input-stack montage | `stacks_56_64.png` |
  | `s6_paired.py` | within-jump pairs | `.txt`, `paired.npz` |
  | `s7_sprite.py` | sprite template | `sprite.npz`, `sprite_examples.png` |
  | `s8_probe.py` | DOWN/UP/STATIC/NONE probe | `.txt`, `probe.npz` |
  | `s9_realism.py` | probe realism and transfer | `.txt` |
  | `s10_probe_maps.py` | probe maps | `probe_maps.png` |
  | `s11_landing_zone.py` | late-D vs early-U on real rows | `.txt`, `landing_zone.npz`, `phase_index.npz` |
  | `s12_temporal_probe.py` | per-picture sensitivity | `.txt`, `temporal_probe.npz` |
  | `s13_landing_probe.py` | landing probe | `.txt`, `landing_probe.npz` |
  | `s14_deadunits.py` | dead-unit check | |
  | `s15_build.py` | detector construction | `det_*.npy`, `det_info.txt` |
  | `s16_eval_det.py` | detector separation | `.txt`, `det_act_000.npz` |
  | `s17_w9_eval.py` | W9 column, calls 000/001 | `.txt`, `det_w9col.npy`, `cand_det_NOT_RECOMMENDED.npz`, `flips_001.npz` |
  | `s18_spot001.py`, `s19_spot001_crop.py` | visual checks | `spot001*.png` |
  | `s20_roc.py` | ROC points, pipe-base runner-up | `.txt` |
  | `s21_checks.py` | non-twin tally, call-000 labels of call-001 rows | `spot001_new.png` |

- `probe.npz`, `temporal_probe.npz` and `landing_probe.npz` (~130 MB together) can be regenerated by their scripts.
